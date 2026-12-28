"""A run that ends with an error keeps what it had spent and done: usage, tool
calls, the text so far and why it ended, whichever way it was started. What
nobody can say stays unknown, never 0."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage

import miragen.app as app_module
from miragen.events import events_path
from miragen.factory import build_agent
from miragen.harness import pydantic_ai as pydantic_ai_harness
from miragen.harness.base import HarnessResult
from miragen.models import AgentProfile, ToolCallRecord
from miragen.run_control import ENDING_UNKNOWN, NOT_STOPPED, STOPPED_ERROR
from miragen.runs import RunStore

BOOM = "provider went away"


def look(path: str) -> str:
    """Look at a file."""
    if path == "/broken":
        raise OSError("disk error")
    return f"contents of {path}"


async def drops(path: str) -> str:
    """Look at a file, over a connection that gets dropped."""
    await dropped()


async def dropped(**_kw):
    """Waits for something that gets cancelled. Nobody stopped the run."""
    answer = asyncio.get_running_loop().create_future()
    answer.cancel()
    await answer


class Steps:
    """A scripted model: one step per request. An exception is raised, a
    response is given (streamed in two pieces when the run streams)."""

    def __init__(self, *steps):
        self.steps = list(steps)

    def _next(self):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def answer(self, _messages, _info):
        return self._next()

    async def stream(self, _messages, _info):
        for part in self._next().parts:
            if isinstance(part, TextPart):
                half = len(part.content) // 2
                yield part.content[:half]
                yield part.content[half:]
            else:
                yield {1: DeltaToolCall(part.tool_name, json.dumps(part.args), tool_call_id="c1")}


def says(*parts, tokens=(100, 10)) -> ModelResponse:
    return ModelResponse(parts=list(parts), usage=RequestUsage(
        input_tokens=tokens[0], output_tokens=tokens[1]))


LOOK = ToolCallPart("look", {"path": "/a"}, tool_call_id="c1")
DROPS = ToolCallPart("drops", {"path": "/a"}, tool_call_id="c1")


@pytest.fixture
async def world(tmp_path, monkeypatch):
    def use(*steps, **profile):
        prof = AgentProfile.model_validate({
            "name": "a", "mode": "interactive", "inject_timestamp": False,
            "triggers": [{"type": "http"}],
            "spec": {"model": "test", "instructions": "hi"}, **profile})
        agent, limits = build_agent(prof, extra_tools=[look, drops])
        model = Steps(*steps)
        agent.model = FunctionModel(model.answer, stream_function=model.stream)
        monkeypatch.setattr(app_module, "_profile", prof)
        monkeypatch.setattr(app_module, "_agent", agent)
        monkeypatch.setattr(app_module, "_limits", limits)

    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    async with AsyncClient(transport=ASGITransport(app=app_module.app, raise_app_exceptions=False),
                           base_url="http://t") as c:
        yield c, use


async def by_route(c, path: str) -> None:
    body = {"prompt": "go"}
    if path == "/runs":
        body["idempotency_key"] = "k"
    await c.post(path, json=body)


async def by_schedule(_c, _path) -> None:
    await app_module.run_agent_scheduled("go")


async def ending(c):
    """The run's record and events, once it has ended."""
    async with asyncio.timeout(10):
        while (record := app_module._run_store.list(limit=1)[0]).status == "running":
            await asyncio.sleep(0.01)
    record = app_module._run_store.get(record.run_id)
    path = events_path(app_module._run_store.root, record.run_id)
    return record, [json.loads(line) for line in path.read_text().splitlines()]


STARTS = pytest.mark.parametrize("start, path", [
    pytest.param(by_route, "/run", id="run"),
    pytest.param(by_route, "/run/async", id="async"),
    pytest.param(by_route, "/runs", id="launch"),
    pytest.param(by_schedule, None, id="scheduled"),
])


@STARTS
async def test_a_failed_run_keeps_what_it_spent_and_did(world, start, path):
    c, use = world
    use(says(TextPart("Looking."), LOOK), RuntimeError(BOOM))
    await start(c, path)
    record, events = await ending(c)
    assert (record.status, record.error, record.exit_reason) == ("failed", BOOM, "error")
    assert (record.usage.requests, record.usage.input_tokens, record.usage.output_tokens) == (
        1, 100, 10)
    assert record.output == "Looking."
    assert [(t.tool_name, t.ok, t.outcome) for t in record.tool_calls] == [("look", True, None)]
    assert (record.tool_call_count, record.tool_call_failures) == (1, 0)

    call, text, end = [{k: v for k, v in e.items() if k in ("type", "item", "error", "usage")}
                       for e in events]
    assert (call["item"]["type"], call["item"]["name"]) == ("tool_call", "look")
    assert text["item"] == {"type": "agent_message", "text": "Looking.", "partial": True}
    assert (end["type"], end["error"]) == ("turn.failed", {"message": BOOM})
    assert end["usage"]["input_tokens"] == 100


async def test_a_failed_stream_keeps_what_it_spent_and_did(world):
    c, use = world
    use(says(LOOK), RuntimeError(BOOM))
    await by_route(c, "/run/stream")
    record, events = await ending(c)
    assert (record.status, record.error, record.exit_reason) == ("failed", BOOM, "error")
    # One answered request, counted and listed once.
    assert record.usage.requests == len(record.usage.calls) == 1
    assert record.usage.input_tokens and record.usage.output_tokens
    assert [(t.tool_name, t.ok) for t in record.tool_calls] == [("look", True)]
    assert events[-1]["type"] == "turn.failed" and events[-1]["usage"]["input_tokens"]


async def test_a_tool_that_breaks_the_run_is_in_the_record(world):
    c, use = world
    use(says(ToolCallPart("look", {"path": "/broken"})))
    await by_route(c, "/run")
    record, _events = await ending(c)
    (call,) = record.tool_calls
    # It raised half way: it may have done something.
    assert (call.tool_name, call.ok, call.outcome) == ("look", False, "unknown")
    assert (record.tool_call_count, record.tool_call_failures) == (1, 1)
    assert record.usage.input_tokens == 100


async def test_the_response_that_breaks_the_token_limit_is_counted(world):
    """PydanticAI drops that response from the messages. It was paid for."""
    c, use = world
    use(says(LOOK), says(TextPart("long"), tokens=(5000, 700)), limits={"tokens_per_run": 1000})
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.status, record.exit_reason) == ("failed", "usage_limit")
    assert (record.usage.requests, record.usage.input_tokens, record.usage.output_tokens) == (
        2, 5100, 710)
    assert record.usage.calls is None  # one of the two is known only from the total
    assert record.tool_call_count == 1


async def test_a_stream_that_breaks_the_token_limit_is_counted(world):
    c, use = world
    reply = "word " * 40
    use(says(TextPart(reply)), limits={"tokens_per_run": 60})
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert (record.status, record.exit_reason) == ("failed", "usage_limit")
    assert record.usage.requests == 1
    assert record.usage.input_tokens + record.usage.output_tokens > 60
    assert record.output and reply.startswith(record.output)
    assert [call.output_tokens for call in record.usage.calls] == [record.usage.output_tokens]


async def test_a_stream_that_breaks_off_counts_the_open_response(world, monkeypatch):
    c, use = world

    async def breaks_off(_messages, _info):
        yield "half an "
        raise RuntimeError(BOOM)

    use()
    app_module._agent.model = FunctionModel(stream_function=breaks_off)
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert (record.status, record.error, record.output) == ("failed", BOOM, "half an ")
    assert record.usage.requests == 1 and record.usage.input_tokens
    assert (record.tool_call_count, record.tool_call_failures) == (0, 0)


async def test_a_stream_that_breaks_off_in_a_tool_call_counts_it_too(world):
    """The app never saw that stream: the turn was still at its tools."""
    c, use = world
    rounds = iter([0, 1])

    async def breaks_off(_messages, _info):
        n = next(rounds)
        yield {1: DeltaToolCall("look", json.dumps({"path": "/a"}), tool_call_id=f"c{n}")}
        if n == 1:
            raise RuntimeError(BOOM)

    use()
    app_module._agent.model = FunctionModel(stream_function=breaks_off)
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    first, second = record.usage.calls
    assert record.usage.requests == 2 and second.input_tokens
    assert record.usage.input_tokens == first.input_tokens + second.input_tokens
    # The second call was never handed out.
    assert [(t.tool_name, t.ok) for t in record.tool_calls] == [("look", True)]


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
async def test_what_earlier_turns_did_is_not_this_runs(world, path):
    c, use = world
    use(says(LOOK), says(TextPart("fine")), RuntimeError(BOOM))
    for _ in range(2):
        await c.post(path, json={"prompt": "go", "use_history": True})
    records = [app_module._run_store.get(r.run_id) for r in app_module._run_store.list()]
    failed, before = sorted(records, key=lambda r: r.status)
    assert (before.status, before.tool_call_count) == ("succeeded", 1)
    assert (failed.status, failed.usage, failed.output) == ("failed", None, None)
    assert (failed.tool_calls, failed.tool_call_count) == ([], 0)


async def test_a_failed_run_counts_once_against_the_daily_budget(world):
    c, use = world
    use(says(LOOK), RuntimeError(BOOM), limits={"tokens_per_day": 105, "tokens_per_run": 100000})
    assert app_module._daily_budget_status() == (0, 105)
    await by_route(c, "/run")
    await ending(c)
    # What it spent, and nothing still held back for it.
    assert app_module._daily_budget_status() == (110, 105)
    refused = await c.post("/run", json={"prompt": "again"})
    assert refused.status_code == 429


async def test_unknown_stays_unknown(world):
    c, use = world
    use(RuntimeError(BOOM))
    await by_route(c, "/run")
    record, _events = await ending(c)
    # No request was answered: nothing is known of tokens, and no tool ran.
    assert record.usage is None and record.tool_call_count == 0


async def test_not_knowing_what_it_did_does_not_hide_why_it_failed(world, monkeypatch):
    c, use = world
    use(says(LOOK), RuntimeError(BOOM))

    def broken(*_a):
        raise KeyError("a message nobody expected")

    monkeypatch.setattr(pydantic_ai_harness, "extract_partial_details", broken)
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.status, record.error) == ("failed", BOOM)
    assert (record.usage, record.tool_call_count) == (None, None)


class SilentHarness:
    """A harness that fails and says nothing of what it had done."""

    name = "silent"
    partial = None

    async def run(self, turn):
        turn.partial.result = self.partial
        raise RuntimeError(BOOM)


async def test_a_harness_that_says_nothing_leaves_it_unknown(world, monkeypatch):
    c, use = world
    use()
    monkeypatch.setattr(app_module, "_harness", SilentHarness())
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.usage, record.output, record.tool_calls) == (None, None, [])
    assert (record.tool_call_count, record.tool_call_failures) == (None, None)


async def test_a_harness_can_say_why_it_failed(world, monkeypatch):
    c, use = world
    use()
    harness = SilentHarness()
    harness.partial = HarnessResult(output="so far", tool_calls=[
        ToolCallRecord(tool_name="x", args="{}", ok=False, outcome="unknown")])

    async def run(turn):
        turn.partial.result = replace(harness.partial)
        error = RuntimeError(BOOM)
        error.exit_reason = "timeout"
        raise error

    harness.run = run
    monkeypatch.setattr(app_module, "_harness", harness)
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.exit_reason, record.output, record.usage) == ("timeout", "so far", None)
    assert (record.tool_call_count, record.tool_call_failures) == (1, 1)


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
async def test_a_run_that_fails_before_its_turn_has_an_ending_too(world, monkeypatch, path):
    """It stayed `running` for good, and held back its share of the budget."""
    c, use = world
    use(says(TextPart("never asked")), limits={"tokens_per_day": 1000, "tokens_per_run": 100})

    async def broken(**_kw):
        raise KeyError("memory")

    monkeypatch.setattr(app_module, "_memory_context", broken)
    await by_route(c, path)
    record, _events = await ending(c)
    assert (record.status, record.exit_reason, record.usage) == ("failed", "error", None)
    assert app_module._daily_budget_status() == (0, 1000)


EVERY_START = pytest.mark.parametrize("start, path", [
    *STARTS.args[1], pytest.param(by_route, "/run/stream", id="stream")])


@EVERY_START
async def test_a_cancellation_nobody_asked_for_fails_the_run(world, start, path):
    """It stayed `running` for good."""
    c, use = world
    use(says(DROPS), says(TextPart("back")))
    await start(c, path)
    record, events = await ending(c)
    assert (record.status, record.error, record.exit_reason) == ("failed", NOT_STOPPED, "error")
    assert record.usage.requests == 1 and record.usage.input_tokens
    assert [(t.tool_name, t.ok, t.outcome) for t in record.tool_calls] == [
        ("drops", False, "unknown")]
    assert record.timings and record.timing
    assert events[-1]["type"] == "turn.failed" and events[-1]["error"] == {"message": NOT_STOPPED}
    # Its slot is free, and so is the instance.
    assert not app_module._live_runs and app_module._active_runs == 0
    assert (await c.post("/run", json={"prompt": "go"})).json()["output"] == "back"


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
async def test_a_memory_step_that_is_cancelled_fails_the_run(world, monkeypatch, path):
    c, use = world
    use(says(TextPart("never asked")))
    monkeypatch.setattr(app_module, "_memory_context", dropped)
    await by_route(c, path)
    record, _events = await ending(c)
    assert (record.status, record.error) == ("failed", NOT_STOPPED)
    assert not app_module._live_runs and app_module._active_runs == 0


def disk_full(*_a, **_kw):
    raise OSError("disk full")


@pytest.fixture
def launch(world, monkeypatch):
    """Launch with a snapshot that can't be stored."""
    c, use = world
    use(says(TextPart("never asked")))
    monkeypatch.setattr(app_module, "resolve_edf", lambda *_a, **_kw: type("R", (), {
        "sha256": "0" * 64, "api_version": "v1", "secret_bindings": []})())
    monkeypatch.setattr(app_module, "_edf_compatibility", lambda _r: None)
    monkeypatch.setattr(app_module, "build_run_snapshot", disk_full)
    return lambda: c.post("/runs", json={"prompt": "go", "idempotency_key": "k", "edf": {}})


async def test_a_launch_that_cannot_be_stored_does_not_read_as_running(launch):
    response = await launch()
    assert response.status_code == 500
    (record,) = app_module._run_store.list()
    assert (record.status, record.error) == ("failed", "disk full")
    assert not app_module._live_runs and app_module._active_runs == 0
    again = await launch()
    assert (again.json()["status"], again.json()["duplicate"]) == ("failed", True)


async def test_a_launch_whose_ending_cannot_be_stored_does_not_answer_running(
        launch, monkeypatch, caplog):
    """The disk is full: neither the snapshot nor the ending can be written."""
    with monkeypatch.context() as patch:
        patch.setattr(app_module._run_store, "finish", disk_full)
        assert (await launch()).status_code == 500
        assert [r.exc_info[1].args for r in caplog.records if "how run" in r.getMessage()] == [
            ("disk full",)]
        assert (await launch()).status_code == 500  # still full
    again = await launch()
    (record,) = app_module._run_store.list()
    assert again.status_code == 200 and again.json() == {
        "run_id": record.run_id, "status": "interrupted", "snapshot_sha256": "0" * 64,
        "duplicate": True}
    assert (record.status, record.error) == ("interrupted", ENDING_UNKNOWN)


async def test_a_launch_that_still_runs_answers_running(world, monkeypatch):
    c, use = world
    use()
    harness = Closing(settled=False)
    monkeypatch.setattr(app_module, "_harness", harness)
    await by_route(c, "/runs")
    again = await c.post("/runs", json={"prompt": "go", "idempotency_key": "k"})
    assert (again.json()["status"], again.json()["duplicate"]) == ("running", True)
    harness.closed.set()
    record, _events = await ending(c)
    assert (record.status, record.error) == ("failed", BOOM)


class Recorder:
    """Stands in for the memory lifecycle and the memory bridge."""

    def __init__(self, error: Exception | None = None):
        self.finished: list[dict] = []
        self.error = error

    async def finish(self, **kw):
        self.finished.append(kw)
        if self.error is not None:
            raise self.error

    finish_turn = finish


@pytest.mark.parametrize("path, step, said", [
    ("/run", says(TextPart("Looking."), LOOK), "Looking."),
    ("/run/stream", says(LOOK), None),
])
async def test_both_memories_hear_of_a_failed_run(world, monkeypatch, path, step, said):
    """The bridge was never told of a failed stream."""
    c, use = world
    use(step, RuntimeError(BOOM))
    memory, bridge = Recorder(), Recorder()

    async def no_context(**_kw):
        return None

    monkeypatch.setattr(app_module, "_memory_context", no_context)
    monkeypatch.setattr(app_module, "_memory", memory)
    monkeypatch.setattr(app_module, "_bridge_memory", bridge)
    await by_route(c, path)
    await ending(c)
    assert [(k["status"], k["error"], k["summary"]) for k in memory.finished] == [
        ("failed", BOOM, None)]
    assert [(k["status"], k["output"]) for k in bridge.finished] == [("failed", said)]


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
@pytest.mark.parametrize("breaks", ["turn", "memory step"])
async def test_trouble_with_the_ending_does_not_hide_why_the_run_failed(
        world, monkeypatch, caplog, path, breaks):
    """The record can't be written and the memory is down: the error is still
    the run's own, and both memories are asked."""
    c, use = world
    use(RuntimeError(BOOM))
    memory, bridge = Recorder(OSError("memory is down")), Recorder(OSError("bridge is down"))

    async def context(**_kw):
        if breaks == "memory step":
            raise RuntimeError(BOOM)

    monkeypatch.setattr(app_module, "_memory_context", context)
    monkeypatch.setattr(app_module, "_memory", memory)
    monkeypatch.setattr(app_module, "_bridge_memory", bridge)
    monkeypatch.setattr(app_module._run_store, "finish", disk_full)
    seen = []
    live_run = app_module._live_run
    monkeypatch.setattr(app_module, "_live_run", lambda r: seen.append(live_run(r)) or seen[0])
    record_failed = app_module._record_failed

    async def watched(record, live, exc, **kw):
        await record_failed(record, live, exc, **kw)  # raises nothing
        seen.append(str(exc))

    monkeypatch.setattr(app_module, "_record_failed", watched)
    await by_route(c, path)
    async with asyncio.timeout(10):
        await seen[0].finished.wait()
    assert seen[1:] == [BOOM]
    assert [k["error"] for k in memory.finished] == [BOOM]
    assert [k["status"] for k in bridge.finished] == ["failed"]
    logged = [caplog.handler.format(r) for r in caplog.records if "how run" in r.getMessage()]
    assert [next(e for e in ("disk full", "memory is down", "bridge is down") if e in line)
            for line in logged] == ["disk full", "memory is down", "bridge is down"]
    assert app_module._active_runs == 0


class Closing:
    """A harness whose turn may already have its ending when it is asked to
    stop, and that takes a while to close its process."""

    name = "closing"

    def __init__(self, settled: bool):
        self.settled = settled
        self.closing, self.closed = asyncio.Event(), asyncio.Event()

    async def run(self, turn):
        turn.partial.settled = self.settled
        self.closing.set()
        await self.closed.wait()
        raise RuntimeError(BOOM)


@pytest.mark.parametrize("settled, status, error, last", [
    # Failed already: the stop came too late to end it.
    (True, "failed", BOOM, {"type": "turn.failed", "error": {"message": BOOM}, "usage": None}),
    (False, "abandoned", STOPPED_ERROR, {"type": "turn.cancelled", "usage": None}),
])
async def test_the_last_event_says_what_the_record_says(
        world, monkeypatch, settled, status, error, last):
    c, use = world
    use()
    harness = Closing(settled)
    monkeypatch.setattr(app_module, "_harness", harness)
    run_id = (await c.post("/run/async", json={"prompt": "go"})).json()["run_id"]
    await harness.closing.wait()
    stop = asyncio.create_task(c.post(f"/runs/{run_id}/abandon"))
    async with asyncio.timeout(10):
        while not app_module._run_store.get(run_id).cancel_requested_at:
            await asyncio.sleep(0.01)
    harness.closed.set()
    record, events = await ending(c)
    answer = await stop
    assert (record.status, record.error) == (status, error)
    assert {k: v for k, v in events[-1].items() if k in ("type", "error", "usage")} == last
    assert answer.status_code == (409 if settled else 200)


@pytest.mark.parametrize("steps, status", [
    ([says(TextPart("done"))], "succeeded"), ([RuntimeError(BOOM)], "failed")])
async def test_a_streamed_runs_audio_is_on_its_record(world, monkeypatch, tmp_path, steps, status):
    c, use = world
    use(*steps)
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "1.mp3").write_bytes(b"x")
    monkeypatch.setattr(app_module, "_audio_dir", lambda _run_id: tmp_path / "audio")
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert record.status == status
    assert record.audio_artifacts == [str(tmp_path / "audio" / "1.mp3")]
