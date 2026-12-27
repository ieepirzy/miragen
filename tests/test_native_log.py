"""A native session as a directory: resuming after a crash, one writer at a
time, and a log that something else changed."""

from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from miragen.factory import register_approval_handler
from miragen.harness.base import InstanceBusyError, TurnStopped
from miragen.harness.native import log as logs
from miragen.harness.native import loop
from miragen.harness.native.api import Answer
from miragen.harness.native.log import Log
from tests.native_fakes import Agent, Approver, call, registering, reply


@pytest.fixture
def agent(tmp_path, monkeypatch):
    made = Agent(tmp_path, monkeypatch)
    made.ended = []

    def pay(amount: int) -> str:
        """Pay."""
        made.ran.append(amount)
        return f"paid {amount}"
    made.tools = [pay]
    made.hook("tool.finished", lambda s, e: made.ended.append((e.call_id, e.outcome)))
    yield made
    register_approval_handler(None)


async def refused(agent, reason, **over):
    with pytest.raises(TurnStopped) as stopped:
        await agent.run(reply("never"), **over)
    assert stopped.value.exit_reason == reason, stopped.value


# ── crashes ──────────────────────────────────────────────────────────────────

def cut_after(agent, fits):
    """What a killed process leaves: the log up to the first line that fits."""
    path = agent.folder / "log-0001.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    last = next(i for i, line in enumerate(lines) if fits(json.loads(line)))
    path.write_bytes(b"".join(lines[:last + 1]))
    return path


@pytest.mark.parametrize("kind, says, outcome", [
    ("entry", "Not run: the turn ended first.", None),
    ("asked", "Not run: it was called off before it was allowed.", "cancelled"),
    ("started", "Whether it took effect is not known", "unknown"),
    ("ended", "This call ended (ok), but its result is lost.", "ok")])
@pytest.mark.parametrize("torn", [b"", b'{"n":12,"k":"ended","id":"c'])
async def test_a_turn_that_died_is_closed_and_nothing_is_run_again(agent, kind, says, outcome, torn):
    await agent.run(reply("", call("pay", amount=5)), reply("done"))
    path = cut_after(agent, lambda r: r["k"] == kind and (
        kind != "entry" or r["role"] == "assistant"))
    path.write_bytes(path.read_bytes() + torn)
    agent.restart()
    agent.ran.clear()
    agent.ended.clear()
    await agent.run(reply("on we go"))
    assert agent.ran == [] and agent.ended == ([("c1", outcome)] if outcome else [])
    [result] = [m for m in agent.requests[-1].messages if m.role == "tool"]
    assert result.call_id == "c1" and says in result.text and not result.ok
    assert [r["n"] for r in agent.lines()] == list(range(1, len(agent.lines()) + 1))
    await agent.run(reply("once more"))  # closed once
    assert len(agent.ended) == (1 if outcome else 0)


def bench(limit, **how):
    """Reserve a place for each call, by its id, and give back those not used."""
    def reserve(state, event):
        used = state or []
        return Answer(deny="full") if len(used) >= limit else Answer(state=[*used, event.call_id])

    def give_back(state, event):
        if event.outcome in ("denied", "cancelled"):
            return Answer(state=[c for c in state or [] if c != event.call_id])
    return registering(
        ("hook", ("tool.starting", reserve), {"kind": "decide", "scope": "session"}),
        ("hook", ("tool.finished", give_back), {"scope": "session"} | how))


def used(agent):
    return agent.harness.session_info("a")["plugins"].get("bench")


async def test_a_crash_after_the_end_of_a_call_does_not_lose_the_give_back(agent):
    agent.plugin("bench", bench(3))
    agent.over = {"approval_required": ["pay"], "approval_mode": "strict"}
    Approver(False)
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    assert used(agent) == []
    cut_after(agent, lambda r: r["k"] == "ended")
    agent.restart()
    assert used(agent) == ["c1"]
    await agent.run(reply("ok"))
    assert used(agent) == []


async def test_after_a_crash_only_hooks_without_an_answer_hear_it_again(agent):
    heard = []

    def first(state, event):
        heard.append("first")
        return Answer(state=(state or 0) + 1)
    agent.hook("tool.finished", first, name="a-first", scope="session")
    agent.hook("tool.finished", lambda s, e: heard.append("second"), name="b-second")
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    cut_after(agent, lambda r: r.get("hook") == "a-first")
    agent.restart()
    heard.clear()
    await agent.run(reply("ok"))
    assert heard == ["second"]


async def test_a_hook_that_failed_to_hear_an_end_hears_it_with_the_next_turn(agent):
    heard, fails = [], [True]

    async def give_back(state, event):
        if fails:
            fails.pop()
            await asyncio.sleep(9)
        heard.append((event.call_id, event.run_id, event.outcome, event.args))
    agent.hook("tool.finished", give_back, name="slow", timeout_s=0.05)
    await agent.run(reply("", call("pay", "c1", amount=1), call("pay", "c2", amount=2)), reply("ok"))
    assert heard == []  # it hung once, and is not asked again in this turn
    agent.restart()
    await agent.run(reply("ok"))
    assert heard == [("c1", "r1", "ok", {"amount": 1}), ("c2", "r1", "ok", {"amount": 2})]
    await agent.run(reply("ok"))
    assert len(heard) == 2


async def test_a_hook_for_which_no_time_was_left_hears_it_with_the_next_turn(agent, monkeypatch):
    agent.plugin("bench", bench(3))
    started = asyncio.Event()

    async def ponder(state, event):
        started.set()
        await asyncio.sleep(4)
    agent.hook("tool.starting", ponder, name="z-slow", kind="decide")
    monkeypatch.setattr(loop, "ENDING_S", 0.0)
    task = asyncio.create_task(agent.run(reply("", call("pay", amount=5))))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert used(agent) == ["c1"]
    await agent.run(reply("ok"))
    assert used(agent) == []


async def test_a_hook_that_always_fails_is_told_twice_and_not_for_ever(agent):
    told = []

    def fail(state, event):
        told.append(event.call_id)
        raise ValueError("no")
    agent.hook("tool.finished", fail, name="broken")
    await agent.run(reply("", call("pay", "c1", amount=1), call("pay", "c2", amount=2)), reply("ok"))
    for _ in range(3):
        await agent.run(reply("ok"))
    assert told == ["c1", "c2", "c1", "c2"]


async def test_the_end_of_a_turn_that_died_is_told_by_the_next_one(agent):
    heard = []
    agent.hook("turn.finished", lambda s, e: heard.append(
        (e.reason, e.run_id, e.text, e.spent_tokens)), name="watch")
    await agent.run(reply("Let me pay.", call("pay", amount=5)), reply("ok"))
    cut_after(agent, lambda r: r["k"] == "started")
    agent.restart()
    heard.clear()
    await agent.run(reply("fine"))
    assert heard == [("interrupted", "r1", "Let me pay.", 105), ("answer", "r2", "fine", 105)]
    assert [r["reason"] for r in agent.lines("end")] == ["interrupted", "answer"]


async def test_calls_that_a_provider_numbers_anew_each_time_are_told_apart(agent):
    """Hooks count by call id. What is sent keeps the provider's."""
    agent.plugin("bench", bench(2))
    for _ in range(2):
        await agent.run(reply("", call("pay", "call_0", amount=1)), reply("ok"))
    await agent.run(reply("", call("pay", "call_0", amount=1)), reply("ok"))
    assert len(agent.ran) == 2 and len(set(used(agent))) == 2
    sent = agent.requests[-1].messages
    assert {m.call_id for m in sent if m.role == "tool"} == {"call_0"}
    assert {c.id for m in sent for c in m.calls} == {"call_0"}


KILLED = """
import asyncio, sys
from pathlib import Path
from tests.native_fakes import Agent, call, reply

class Patch:
    syspath_prepend = staticmethod(lambda path: sys.path.insert(0, path))

async def main():
    agent = Agent(Path(sys.argv[1]), Patch())
    async def pay(amount: int) -> str:
        print("paying", flush=True)
        await asyncio.sleep(60)
    agent.tools = [pay]
    await agent.run(reply("", call("pay", amount=5)))
asyncio.run(main())
"""


async def test_a_killed_process_leaves_a_session_that_goes_on(tmp_path, monkeypatch):
    victim = tmp_path / "x"
    victim.mkdir()
    process = subprocess.Popen([sys.executable, "-c", KILLED, str(victim)], text=True,
                               stdout=subprocess.PIPE, cwd=Path(__file__).parent.parent)
    try:
        assert process.stdout.readline() == "paying\n"
        (victim / "site").rename(victim / "site-1")
        agent = Agent(victim, monkeypatch)
        with pytest.raises(TurnStopped) as stopped:  # still held by the other process
            await agent.run(reply("never"))
        assert stopped.value.exit_reason == "in_use"
        with pytest.raises(InstanceBusyError):
            await agent.harness.rotate("a")
        with pytest.raises(InstanceBusyError):
            await agent.harness.forget("a")
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait()
    assert agent.lines()[-1]["k"] == "started"
    await agent.run(reply("ok"))
    assert "not known" in agent.sent()[2]


# ── one writer ───────────────────────────────────────────────────────────────

async def test_the_process_that_started_last_wins_for_good(agent, tmp_path, monkeypatch):
    await agent.run(reply("one"))
    old, agent._harness = agent.harness, None
    await agent.run(reply("two"))
    before = agent.lines()
    for _ in range(2):
        with pytest.raises(TurnStopped) as stopped:
            await old.run(agent.turn())
        assert stopped.value.exit_reason == "taken_over"
    assert agent.lines() == before
    assert (await agent.run(reply("three"))).output == "three"


async def test_an_older_process_never_takes_a_session_back(agent):
    """A rolling restart: the old process still gets a message for a session it
    had not touched before the new one worked on it."""
    old = agent.harness  # started first, and has not seen the session
    agent.restart()
    await agent.run(reply("one"))
    before = agent.lines()
    with pytest.raises(TurnStopped) as stopped:
        await old.run(agent.turn())
    assert stopped.value.exit_reason == "taken_over"
    with pytest.raises(InstanceBusyError, match="started later"):
        await old.rotate("a")
    assert agent.lines() == before
    assert (await agent.run(reply("two"))).output == "two"


async def test_who_owns_it_comes_before_whether_it_was_changed(agent):
    await agent.run(reply("one"))
    old = agent.harness
    agent.restart()
    await agent.run(reply("two"))  # to the old process, a log it did not write
    with pytest.raises(TurnStopped) as stopped:
        await old.run(agent.turn())
    assert stopped.value.exit_reason == "taken_over"
    assert (await agent.run(reply("three"))).output == "three"


def test_each_process_starts_with_a_higher_number_even_if_the_counter_is_lost(tmp_path):
    first, second = logs.next_start(tmp_path), logs.next_start(tmp_path)
    assert first < second
    (tmp_path / "starts").write_text(f"{second + 1000}\n")  # a clock that ran ahead
    assert logs.next_start(tmp_path) == second + 1001
    (tmp_path / "starts").unlink()
    assert logs.next_start(tmp_path) >= first
    (tmp_path / "starts").write_text("junk")
    assert logs.next_start(tmp_path) >= first


async def test_a_rotation_goes_on_with_the_owner_and_the_count(agent):
    await agent.run(reply("one"))
    agent.restart()
    await agent.run(reply("two"))
    await agent.harness.rotate("a")
    [owner] = agent.lines("owner")
    assert owner["generation"] == 3 and owner["start"] == agent.harness._start


async def test_a_session_that_moved_away_takes_nothing(agent):
    """Nobody writes the line yet (#177). A process that reads it must obey."""
    await agent.run(reply("one"))
    log = Log(agent.folder, agent.harness._start)
    log.append("closed", generation=log.generation)
    log.close()
    agent.restart()
    await refused(agent, "closed")
    with pytest.raises(InstanceBusyError, match="moved away"):
        await agent.harness.rotate("a")


async def test_mirarun_ids_stay_with_the_instance(agent):
    ids = {"run_id": "m-1"}
    await agent.run(reply("one"), turn=agent.turn(mirarun=ids))
    await agent.harness.rotate("a")
    await agent.run(reply("two"))
    assert logs.read(logs.log_files(agent.folder)[-1]).mirarun == ids


# ── a log that was changed ───────────────────────────────────────────────────

@pytest.mark.parametrize("change", [
    lambda data: data.replace(b'"go"', b'"no"'),
    lambda data: data + b'{"n":99,"at":1,"k":"entry","role":"user","text":"x"}\n',
    lambda data: data[:data.rfind(b"\n", 0, -1) + 1],
    lambda data: b"nonsense\n" + data])
async def test_a_changed_log_stops_the_session_until_it_is_rotated(agent, change):
    await agent.run(reply("one"))
    path = agent.folder / "log-0001.jsonl"
    path.write_bytes(change(path.read_bytes()))
    changed = path.read_bytes()
    await refused(agent, "log_changed")
    agent.restart()  # what the process knew is gone, and the mark is not
    await refused(agent, "log_changed")
    assert path.read_bytes() == changed
    await agent.harness.rotate("a")
    assert (await agent.run(reply("fresh"))).output == "fresh"
    assert path.read_bytes() == changed


async def test_a_log_changed_during_a_turn_stops_it(agent):
    def vandal() -> str:
        """Write into the log."""
        with (agent.folder / "log-0001.jsonl").open("a") as file:
            file.write("{}\n")
        return "ok"
    agent.tools = [vandal]
    with pytest.raises(TurnStopped) as stopped:
        await agent.run(reply("", call("vandal")), reply("never"))
    assert stopped.value.exit_reason == "log_changed" and len(agent.requests) == 1
    agent.restart()
    await refused(agent, "log_changed")


async def test_a_log_of_another_format_is_left_alone(agent):
    await agent.run(reply("one"))
    path = agent.folder / "log-0001.jsonl"
    path.write_text(path.read_text().replace('"format":1', '"format":2', 1))
    agent.restart()
    await refused(agent, "log_format")
    assert agent.harness.session_info("a")["error"]


def test_a_log_is_read_back_as_it_was_written(tmp_path):
    log = Log(tmp_path / "s", 7)
    log.append("setup", system="x", tools=[], plugins={})
    log.append("turn", run_id="r1")
    first = log.entry("user", "höpö \u2028 \x85 \n höpö")  # characters some call line ends
    log.append("hook", plugin="p", hook="p", event="e", state="p/x", version=3, value=None)
    log.append("view", ids=[first], by="p")
    log.close()
    story = logs.read(log.path)
    for name in ("n", "generation", "start", "entries", "view", "states", "setup", "open", "turns"):
        assert getattr(story, name) == getattr(log, name), name
    assert story.states == {"p/x": (3, None)}
    assert logs.read(log.path, stop=lambda s, r: r["n"] > first).view == [first]
