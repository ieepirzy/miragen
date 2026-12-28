"""Sequenced event envelope + cursor replay (issue #33 Phase C) — per-run
monotonic sequence, schema-versioned envelope, legacy-file compatibility,
continuation across turns, page boundaries, and the HTTP cursor contract
(events-cursor/v1, miragen/run-event/v1).
"""

import json
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

import miragen.app  # noqa: F401 — ensure module is registered in sys.modules

app_module = sys.modules["miragen.app"]
from miragen import events as run_events
from miragen.app import app
from miragen.events import EVENT_SCHEMA, EventWriter
from miragen.models import AgentProfile, RunUsage, ToolCallRecord
from miragen.runs import RunStore


@pytest.fixture(autouse=True)
def reset_app_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None


def _tool_calls(count: int) -> list[ToolCallRecord]:
    return [
        ToolCallRecord(tool_name=f"tool_{i}", args=json.dumps({"n": i}), ok=True)
        for i in range(count)
    ]


def _write_turn(root, run_id, *, tool_calls=3, error=None):
    """One model-tier turn, written the way run_agent writes it."""
    run_events.write_model_turn_events(
        run_events.events_path(root, run_id),
        tool_calls=_tool_calls(tool_calls),
        usage=RunUsage(requests=1, input_tokens=3, output_tokens=2),
        output=None if error else "done",
        error=error,
    )


def _read(root, run_id, limit=200):
    return run_events.read_events(run_events.events_path(root, run_id), limit=limit)


def _page(root, run_id, *, after, limit):
    return run_events.read_events_page(
        run_events.events_path(root, run_id), after=after, limit=limit
    )


# ── Envelope ─────────────────────────────────────────────────────────────────


def test_every_event_carries_envelope_fields(tmp_path):
    _write_turn(tmp_path, "run-env")
    events = _read(tmp_path, "run-env")
    assert events, "expected events"
    for event in events:
        assert isinstance(event["seq"], int)
        assert event["schema"] == EVENT_SCHEMA
        assert "ts" in event and "type" in event
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_a_turn_writes_tool_calls_then_its_message_then_turn_completed(tmp_path):
    _write_turn(tmp_path, "run-shape", tool_calls=2)
    types = [e["type"] for e in _read(tmp_path, "run-shape")]
    assert types == ["item.completed"] * 3 + ["turn.completed"]


def test_a_failed_turn_ends_with_turn_failed(tmp_path):
    _write_turn(tmp_path, "run-fail", tool_calls=1, error="boom")
    events = _read(tmp_path, "run-fail")
    assert events[-1]["type"] == "turn.failed"
    assert events[-1]["error"] == {"message": "boom"}


def test_a_second_turn_continues_the_same_sequence(tmp_path):
    _write_turn(tmp_path, "run-turns")
    first_count = len(_read(tmp_path, "run-turns"))
    _write_turn(tmp_path, "run-turns")
    events = _read(tmp_path, "run-turns", limit=1000)
    # one uninterrupted monotonic stream across turns — no restart at 1
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert len(events) > first_count


# ── Legacy compatibility ─────────────────────────────────────────────────────


def _write_legacy_events(runs_root, run_id, count=5):
    """Pre-envelope events.jsonl: no seq, no schema — how existing runs on
    disk look."""
    path = runs_root / f"{run_id}.events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({"type": "thread.started", "thread_id": "thr_old", "ts": "t0"}) + "\n")
        for i in range(count - 2):
            f.write(json.dumps({"type": "item.completed", "item": {"n": i}, "ts": f"t{i + 1}"}) + "\n")
        f.write(json.dumps({"type": "turn.completed", "usage": {}, "ts": "tN"}) + "\n")
    return path


def test_legacy_files_get_line_derived_sequences(tmp_path):
    _write_legacy_events(tmp_path, "run-legacy", count=5)
    events = _read(tmp_path, "run-legacy")
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]
    page = _page(tmp_path, "run-legacy", after=2, limit=10)
    assert [e["seq"] for e in page.events] == [3, 4, 5]


def test_writer_continues_after_legacy_lines(tmp_path):
    _write_legacy_events(tmp_path, "run-mixed", count=5)
    _write_turn(tmp_path, "run-mixed")
    events = _read(tmp_path, "run-mixed", limit=1000)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    # the new envelope-era events carry explicit seqs continuing the stream
    assert events[5]["schema"] == EVENT_SCHEMA and events[5]["seq"] == 6


_OLD_SCHEMA = "miragen/executor-event/v1"


def _write_old_schema_events(runs_root, run_id, count=3):
    """Envelope-era lines stamped with the schema name used before the rename:
    how runs created before the upgrade look on disk."""
    path = runs_root / f"{run_id}.events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i in range(count):
            f.write(json.dumps({
                "type": "item.completed", "item": {"n": i}, "ts": f"t{i}",
                "seq": i + 1, "schema": _OLD_SCHEMA,
            }) + "\n")
    return path


def test_old_schema_lines_are_served_under_the_current_name(tmp_path):
    path = _write_old_schema_events(tmp_path, "run-old", count=3)
    events = _read(tmp_path, "run-old")
    assert [e["schema"] for e in events] == [EVENT_SCHEMA] * 3
    # payload and sequence unchanged; only the schema name is normalised
    assert [e["item"] for e in events] == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert [e["seq"] for e in events] == [1, 2, 3]
    page = _page(tmp_path, "run-old", after=1, limit=10)
    assert [e["schema"] for e in page.events] == [EVENT_SCHEMA] * 2
    # normalised on read: the durable file is never rewritten
    assert all(json.loads(line)["schema"] == _OLD_SCHEMA for line in path.read_text().splitlines())


def test_a_stream_spanning_the_rename_serves_one_schema(tmp_path):
    path = _write_old_schema_events(tmp_path, "run-span", count=3)
    _write_turn(tmp_path, "run-span")
    on_disk = {json.loads(line)["schema"] for line in path.read_text().splitlines()}
    assert on_disk == {_OLD_SCHEMA, EVENT_SCHEMA}  # a genuinely mixed file
    events = _read(tmp_path, "run-span", limit=1000)
    assert len(events) > 3
    assert {e["schema"] for e in events} == {EVENT_SCHEMA}
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_target_provenance_model_contract():
    from pydantic import ValidationError

    from miragen.models import TargetOperationProvenance

    target = TargetOperationProvenance.model_validate({
        "target_id": "tgt_1",
        "target_name": "staging-db",
        "operation_class": "write",
        "credential_grant_ref": "grant_9",
        "approval_ref": "appr_3",
        "adapter_specific": "kept",
    })
    assert target.operation_class == "write"
    assert target.model_dump()["adapter_specific"] == "kept"
    with pytest.raises(ValidationError):
        TargetOperationProvenance.model_validate({"target_id": "t", "operation_class": "yolo"})


def test_events_carry_target_provenance_through_the_envelope(tmp_path):
    """Target provenance fields ride the flat envelope without requiring
    targets to exist: any event MAY carry `target`."""
    from miragen.models import TargetOperationProvenance

    path = tmp_path / "t.events.jsonl"
    with EventWriter(path) as sink:
        sink.write({
            "type": "item.completed",
            "item": {"type": "command_execution", "command": "psql ..."},
            "target": {
                "target_id": "tgt_1",
                "operation_class": "read",
                "credential_grant_ref": "grant_9",
            },
        })
    (line,) = path.read_text().splitlines()
    event = json.loads(line)
    assert event["seq"] == 1 and event["schema"] == EVENT_SCHEMA
    parsed = TargetOperationProvenance.model_validate(event["target"])
    assert parsed.target_id == "tgt_1" and parsed.operation_class == "read"


def test_unparsable_lines_occupy_a_sequence_slot(tmp_path):
    path = tmp_path / "x.events.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({"type": "a"}) + "\n")
        f.write("NOT JSON{{{\n")
        f.write(json.dumps({"type": "b"}) + "\n")
    writer = EventWriter(path)
    try:
        writer.write({"type": "c"})
    finally:
        writer._fh.close()
    lines = [json.loads(l) for l in path.read_text().splitlines() if not l.startswith("NOT")]
    assert lines[-1]["seq"] == 4  # a=1, garbage=2, b=3, c=4


# ── Cursor paging ────────────────────────────────────────────────────────────


def test_cursor_replay_pages_and_is_idempotent(tmp_path):
    _write_turn(tmp_path, "run-page", tool_calls=4)
    all_events = _read(tmp_path, "run-page", limit=1000)
    assert len(all_events) >= 5

    replayed, after = [], 0
    for _ in range(50):
        page = _page(tmp_path, "run-page", after=after, limit=2)
        if not page.events:
            assert page.has_more is False
            break
        assert len(page.events) <= 2
        replayed.extend(page.events)
        # replaying the SAME cursor returns the same page — (run_id, seq) dedup
        again = _page(tmp_path, "run-page", after=after, limit=2)
        assert [e["seq"] for e in again.events] == [e["seq"] for e in page.events]
        after = page.next_after
    assert [e["seq"] for e in replayed] == [e["seq"] for e in all_events]


def test_cursor_past_end_and_boundaries(tmp_path):
    _write_turn(tmp_path, "run-bound")
    total = len(_read(tmp_path, "run-bound", limit=1000))

    exact = _page(tmp_path, "run-bound", after=0, limit=total)
    assert len(exact.events) == total and exact.has_more is False
    assert exact.next_after == total

    past = _page(tmp_path, "run-bound", after=total + 100, limit=10)
    assert past.events == [] and past.has_more is False
    assert past.next_after == total + 100  # cursor is stable, not rewound

    empty = _page(tmp_path, "run-none", after=0, limit=10)
    assert empty.events == [] and empty.has_more is False and empty.next_after == 0


# ── HTTP contract ────────────────────────────────────────────────────────────


@pytest.fixture
async def model_client(tmp_path):
    app_module._profile = AgentProfile.model_validate({
        "name": "scribe",
        "mode": "interactive",
        "triggers": [{"type": "http"}],
        "spec": {"model": "anthropic:claude-sonnet-4-6", "instructions": "Write."},
    })
    result = MagicMock()
    result.output = "ok"
    result.usage = MagicMock(input_tokens=1, output_tokens=1)
    result.all_messages.return_value = []
    result.new_messages.return_value = []
    agent = MagicMock()
    agent.run = AsyncMock(return_value=result)
    app_module._agent = agent
    app_module._run_store = RunStore(root=tmp_path / "runs", retention=50)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def _run_with_events(client, *, extra_turns=2) -> str:
    """A real model-tier /run, then more turns appended to its stream so the
    pages below have something to page over."""
    resp = await client.post("/run", json={"prompt": "go"})
    assert resp.status_code == 200, resp.text
    run_id = resp.json()["run_id"]
    for _ in range(extra_turns):
        _write_turn(app_module._run_store.root, run_id)
    return run_id


async def test_a_model_tier_run_writes_its_stream(model_client):
    resp = await model_client.post("/run", json={"prompt": "go"})
    run_id = resp.json()["run_id"]
    body = (await model_client.get(f"/runs/{run_id}/events")).json()
    assert [e["type"] for e in body["events"]] == ["item.completed", "turn.completed"]
    assert {e["schema"] for e in body["events"]} == {EVENT_SCHEMA}


async def test_events_endpoint_cursor_mode(model_client):
    run_id = await _run_with_events(model_client)

    replayed, after = [], 0
    for _ in range(50):
        body = (await model_client.get(
            f"/runs/{run_id}/events", params={"after": after, "limit": 3}
        )).json()
        if not body["events"]:
            assert body["has_more"] is False
            break
        replayed.extend(body["events"])
        after = body["next_after"]

    tail = (await model_client.get(f"/runs/{run_id}/events")).json()
    # cursor replay reconstructs exactly the stream the tail read shows
    assert [e["seq"] for e in replayed] == [e["seq"] for e in tail["events"]]
    # tail mode keeps the original shape (no cursor fields)
    assert "next_after" not in tail and "count" in tail


async def test_events_endpoint_serves_a_mixed_file_under_one_schema(model_client):
    run_id = await _run_with_events(model_client)
    path = run_events.events_path(app_module._run_store.root, run_id)
    lines = path.read_text().splitlines()
    # the first half as a pre-upgrade writer stamped it
    half = len(lines) // 2
    rewritten = [
        json.dumps({**json.loads(line), "schema": _OLD_SCHEMA}) if i < half else line
        for i, line in enumerate(lines)
    ]
    path.write_text("\n".join(rewritten) + "\n")

    for params in ({}, {"after": 0, "limit": 1000}):
        body = (await model_client.get(f"/runs/{run_id}/events", params=params)).json()
        assert body["events"]
        assert {e["schema"] for e in body["events"]} == {EVENT_SCHEMA}


async def test_events_endpoint_after_restart_replays_from_any_cursor(model_client):
    """A projector that lost its state can rebuild from after=0; one that
    kept a checkpoint resumes mid-stream — same durable file serves both."""
    run_id = await _run_with_events(model_client)
    full = (await model_client.get(f"/runs/{run_id}/events", params={"after": 0, "limit": 1000})).json()

    # simulate projector restart: new read from a mid-stream checkpoint
    checkpoint = full["events"][2]["seq"]
    resumed = (await model_client.get(
        f"/runs/{run_id}/events", params={"after": checkpoint, "limit": 1000}
    )).json()
    assert [e["seq"] for e in resumed["events"]] == [e["seq"] for e in full["events"][3:]]


async def test_half_a_surrogate_pair_leaves_the_run_readable(model_client):
    """Tool output and model text hold one now and then. It has no UTF-8
    form, so the answer that carried it could not be sent."""
    app_module._agent.run.return_value.output = "before \ud83d after \U0001f600"
    resp = await model_client.post("/run", json={"prompt": "go"})
    (summary,) = app_module._run_store.list()
    run_id = summary.run_id
    root = app_module._run_store.root
    with EventWriter(run_events.events_path(root, run_id)) as sink:
        sink.write({"type": "tool.output", "\udc00key": ["x\ud83d", {"n": 1}]})
    # A line an earlier version wrote.
    with run_events.events_path(root, run_id).open("a") as stream:
        stream.write(json.dumps({"type": "old", "seq": 99, "text": "y\ud83d"}) + "\n")

    page = await model_client.get(f"/runs/{run_id}/events", params={"after": 0})
    assert page.status_code == 200
    events = page.json()["events"]
    assert events[-2]["\ufffdkey"] == ["x\ufffd", {"n": 1}]
    assert events[-1]["text"] == "y\ufffd"
    record = await model_client.get(f"/runs/{run_id}")
    assert record.status_code == 200
    assert record.json()["status"] == "succeeded"
    assert record.json()["output"] == "before \ufffd after \U0001f600"
    assert resp.status_code == 200
    assert "\\ud83d\"" not in run_events.events_path(root, run_id).read_text().splitlines()[-2]
