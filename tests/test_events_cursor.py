"""Sequenced event envelope + cursor replay (issue #33 Phase C) — per-run
monotonic sequence, schema-versioned envelope, legacy-file compatibility,
resume continuation, page boundaries, and the HTTP cursor contract.
"""

import json
import sys

import pytest

import miragen.app  # noqa: F401 — ensure module is registered in sys.modules

app_module = sys.modules["miragen.app"]
from miragen.events import EventWriter



@pytest.fixture(autouse=True)
def reset_app_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None
    app_module._executor = None


# ── Envelope ─────────────────────────────────────────────────────────────────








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






# ── HTTP contract ────────────────────────────────────────────────────────────






