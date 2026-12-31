"""A native session as a directory: resuming after a crash, one writer at a
time, and a log that something else changed."""

from __future__ import annotations

import asyncio
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from apscheduler.schedulers.asyncio import AsyncIOScheduler

import miragen.app as app_module
from miragen.factory import register_approval_handler
from miragen.harness.base import InstanceBusyError, TurnStopped
from miragen.harness.native import harness as harness_module
from miragen.harness.native import log as logs
from miragen.harness.native import loop
from miragen.harness.native.api import Answer, Call
from miragen.harness.native.log import Log
from miragen.runs import RunStore
from tests.native_fakes import Agent, Approver, call, registering, reply
from tests.test_native_log_file import fail, full_disk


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
    assert stopped.value.reason == reason, stopped.value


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
        assert stopped.value.reason == "in_use"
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
        assert stopped.value.reason == "taken_over"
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
    assert stopped.value.reason == "taken_over"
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
    assert stopped.value.reason == "taken_over"
    assert (await agent.run(reply("three"))).output == "three"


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
    lambda data: b"nonsense\n" + data,
    lambda data: b""])  # a guard that counts for the session would start at zero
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
    assert stopped.value.reason == "log_changed" and len(agent.requests) == 1
    agent.restart()
    await refused(agent, "log_changed")


@pytest.mark.parametrize("when", ["a tool runs", "a step ends"])
async def test_a_session_deleted_during_a_turn_ends_it(agent, when):
    def gone(*about) -> None:
        shutil.rmtree(agent.folder, ignore_errors=True)
    if when == "a tool runs":
        def remove() -> str:
            """Remove it all."""
            gone()
            return "ok"
        agent.tools = [remove]
    else:  # and the next to touch the folder is a view
        agent.hook("step.finished", gone, name="zz")
        agent.plugin("shorter", lambda r: r.view(lambda view: None))
        agent.ran.clear()
    with pytest.raises(TurnStopped, match="deleted while a turn was running") as stopped:
        await agent.run(reply("", call("remove" if when == "a tool runs" else "pay",
                                       **({} if when == "a tool runs" else {"amount": 5}))),
                        reply("never"))
    assert stopped.value.reason == "log_changed" and not agent.folder.exists()
    await agent.run(reply("fresh"))
    assert agent.sent() == ["go"]


async def test_a_log_of_another_format_is_left_alone(agent):
    with pytest.MonkeyPatch.context() as another_miragen:
        another_miragen.setattr(logs, "FORMAT", 2)
        await agent.run(reply("one"))
    agent.restart()
    await refused(agent, "log_format")
    assert agent.harness.session_info("a")["error"]


# ── the harness is no stranger to its own log ────────────────────────────────

@pytest.mark.parametrize("room", range(0, 700, 70))
@pytest.mark.parametrize("cut_back", [True, False])
async def test_a_full_disk_does_not_close_the_session(agent, monkeypatch, room, cut_back):
    """Also when what was written of a line cannot be taken back at once."""
    await agent.run(reply("one"))
    with full_disk(agent.folder / "log-0001.jsonl", room), monkeypatch.context() as patch:
        if not cut_back:
            patch.setattr(logs.os, "ftruncate", lambda fd, size: fail(OSError(5, "I/O error")))
        with pytest.raises(TurnStopped, match="File too large|not open for writing") as stopped:
            await agent.run(reply("two" * 400))
    assert stopped.value.reason == "log_unwritable"
    assert not [*agent.folder.glob("*.changed")]
    assert (await agent.run(reply("three"))).output == "three"
    agent.restart()
    assert (await agent.run(reply("four"))).output == "four"


@pytest.mark.parametrize("cut_back", [True, False])
async def test_a_line_that_could_not_be_made_safe_is_taken_back(agent, monkeypatch, cut_back):
    await agent.run(reply("one"))
    with monkeypatch.context() as patch:
        patch.setattr(logs.os, "fdatasync", lambda fd: fail(OSError(5, "I/O error")))
        if not cut_back:
            patch.setattr(logs.os, "ftruncate", lambda fd, size: fail(OSError(5, "I/O error")))
        with pytest.raises(TurnStopped) as stopped:
            await agent.run(reply("", call("pay", amount=5)))
    assert stopped.value.reason == "log_unwritable" and agent.ran == []
    assert len(agent.lines("started")) == (0 if cut_back else 1)
    assert (await agent.run(reply("two"))).output == "two"
    [result] = [m for m in agent.requests[-1].messages if m.role == "tool"]
    assert ("called off before" if cut_back else "not known") in result.text


async def test_a_call_whose_guard_cannot_be_logged_is_on_the_record(agent, monkeypatch):
    agent.hook("tool.starting", lambda s, e: Answer(state=1), kind="decide",
               scope="session")
    real, turn = Log.append, agent.turn()

    def append(self, kind, **fields):
        if kind in ("hook", "failed"):
            raise logs.Stopped("log_unwritable", "no room")
        return real(self, kind, **fields)
    monkeypatch.setattr(Log, "append", append)
    with pytest.raises(TurnStopped, match="no room"):
        await agent.run(reply("", call("pay", amount=5)), turn=turn)
    assert agent.ran == []
    assert [c.outcome for c in turn.partial.result.tool_calls] == ["not_run"]


async def test_a_rotation_that_fails_changes_nothing(agent, monkeypatch):
    await agent.run(reply("one"))
    with monkeypatch.context() as patch:
        patch.setattr(logs.os, "fsync", lambda fd: fail(OSError(28, "No space left on device")))
        with pytest.raises(OSError):
            await agent.harness.rotate("a")
    await agent.run(reply("two"))
    assert agent.sent() == ["go", "one", "go"]
    assert (await agent.harness.rotate("a"))["seq"] == 2


@pytest.mark.parametrize("wait", [0.0, 0.2])
async def test_what_a_tool_left_behind_cannot_change_the_state(agent, wait):
    """Neither between two turns nor during the next one."""
    left = []

    async def start(call: Call) -> str:
        """Start."""
        async def later():
            await asyncio.sleep(0.1)
            await call.update("session", lambda s: "late")
        left.append(asyncio.create_task(later()))
        return "started"

    async def slow(request):
        await asyncio.sleep(wait)
        return reply("two")
    agent.tool(start)
    await agent.run(reply("", call("start")), reply("one"))
    await agent.run(slow)
    with pytest.raises(RuntimeError, match="has ended"):
        await left[0]
    assert (await agent.run(reply("three"))).output == "three"
    assert agent.lines("state") == []


async def test_a_turn_cancelled_while_its_log_is_read_leaves_the_session_free(agent, monkeypatch):
    await agent.run(reply("one"))
    agent.restart()  # so that opening the log writes a line
    opening, real = threading.Event(), logs.lines

    def slowly(data, name):
        opening.set()
        time.sleep(0.2)
        return real(data, name)
    with monkeypatch.context() as patch:
        patch.setattr(logs, "lines", slowly)
        turn = asyncio.create_task(agent.run(reply("never")))
        while not opening.is_set():
            await asyncio.sleep(0)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
    assert (await agent.run(reply("two"))).output == "two"


async def test_what_is_known_of_a_session_is_not_read_again(agent, monkeypatch):
    await agent.run(reply("one"))
    monkeypatch.setattr(logs, "read", lambda path: fail(AssertionError("read again")))
    assert agent.harness.session_info("a")["turns"] == 1


def slow_to_read(monkeypatch, opening: threading.Event, seconds: float = 0.4) -> None:
    real = logs.lines

    def slowly(data, name):
        opening.set()
        time.sleep(seconds)
        return real(data, name)
    monkeypatch.setattr(logs, "lines", slowly)


async def test_a_long_log_does_not_hold_up_the_others(agent, monkeypatch):
    """The event loop serves them all, and they ask about this session meanwhile."""
    agent.hook("input.received", lambda s, e: Answer(state=(s or 0) + 1), name="count",
               scope="session")
    await agent.run(reply("one"))
    before, opening, standstill = agent.harness.session_info("a"), threading.Event(), 0.0
    agent.harness.served.mark("a", "native", 1)
    slow_to_read(monkeypatch, opening)
    during = []

    async def think(request):
        during.append(agent.harness.session_info("a"))
        return reply("two")
    turn, asked = asyncio.create_task(agent.run(think)), []
    while not turn.done():
        began = time.monotonic()
        if opening.is_set():
            asked.append((agent.harness.session_info("a"), agent.harness.session_seq("a")))
        await asyncio.sleep(0.005)
        standstill = max(standstill, time.monotonic() - began)
    assert standstill < 0.2 and len(asked) > 20
    assert asked[0] == (before, 1) and before["turns"] == 1
    [now] = during  # from the log that is open, not from a file that is as it was before
    assert (now["turns"], now["plugins"]["count"]) == (2, 2)
    assert agent.harness.session_info("a")["turns"] == 2


async def test_a_log_that_is_not_known_yet_is_read_once_and_in_a_thread(agent, monkeypatch):
    """After a restart. What a file beside the log says is not believed: a tool can
    have a shell."""
    agent.hook("input.received", lambda s, e: Answer(state=50), name="spent", scope="session")
    await agent.run(reply("one"))
    agent.restart()
    monkeypatch.setattr(app_module, "_harness", agent.harness)
    for path in agent.folder.glob("*.json"):
        path.unlink()
    read, real = [], logs.read
    monkeypatch.setattr(logs, "read", lambda path: read.append(threading.current_thread()) or
                        real(path))
    for _ in range(2):
        info = await app_module._session_of("a")
        assert (info["turns"], info["plugins"]) == (1, {"spent": 50})
    assert len(read) == 1 and read[0] is not threading.main_thread()
    assert sorted(p.name for p in agent.folder.iterdir()) == [
        "files", "lock", "log-0001.jsonl", "plugins"]


async def test_a_session_that_is_being_read_for_the_first_time_says_so(agent, monkeypatch):
    await agent.run(reply("one"))
    agent.restart()
    agent.harness
    opening = threading.Event()
    slow_to_read(monkeypatch, opening)
    turn = asyncio.create_task(agent.run(reply("two")))
    while not opening.is_set():
        await asyncio.sleep(0.005)
    began = time.monotonic()
    assert agent.harness.session_info("a")["error"] == "the session's log is being read"
    assert time.monotonic() - began < 0.2
    await turn
    assert "error" not in agent.harness.session_info("a")


async def test_the_number_of_a_session_is_not_read_from_its_log(agent, monkeypatch):
    """An upstream with `bridge_session` asks for it at each call."""
    assert agent.harness.session_seq("a") == 1
    await agent.run(reply("one"))
    await agent.harness.rotate("a")
    monkeypatch.setattr(logs, "lines", lambda data, name: fail(AssertionError("read")))
    assert agent.harness.session_seq("a") == 2
    agent.harness.served.mark("a", "another", 5)
    assert agent.harness.session_seq("a") == 6


async def test_the_app_asks_for_the_number_in_that_way(agent, monkeypatch):
    agent.over = {"memory": {"backend": "bridge", "project": "example/docs"}}
    path = agent.root / "agent.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(agent.document))
    monkeypatch.setenv("LOIMI_MEMORY_URL", "http://bridge.invalid")
    monkeypatch.setenv("AGENT_PROFILE", str(path))
    monkeypatch.setattr(app_module, "RunStore", lambda **kw: RunStore(root=agent.root))
    for name in ("_harness", "_profile", "_gateway", "_run_store", "_bridge_memory"):
        monkeypatch.setattr(app_module, name, None)
    monkeypatch.setattr(app_module, "_scheduler", AsyncIOScheduler())
    async with app_module.lifespan(app_module.app):
        assert app_module._bridge_memory.session_seq == app_module._harness.session_seq


async def test_a_rotation_first_ends_what_a_crash_left_open(agent):
    """The new log knows nothing of a reservation the old one still holds."""
    ends = []
    agent.hook("turn.finished", lambda s, e: ends.append((e.run_id, e.reason)), name="end")
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    old = cut_after(agent, lambda r: r["k"] == "started")
    agent.restart()
    agent.ended.clear(), ends.clear()
    assert (await agent.harness.rotate("a"))["seq"] == 2
    assert agent.ended == [("c1", "unknown")] and ends == [("r1", "interrupted")]
    assert "end" in old.read_text().splitlines()[-1] and agent.ran == [5]
    await agent.run(reply("new"))
    assert agent.sent() == ["go"] and agent.ended == [("c1", "unknown")]


async def test_a_rotation_waits_only_so_long_for_the_hooks(agent, monkeypatch):
    monkeypatch.setattr(harness_module, "ENDING_S", 0.2)
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    cut_after(agent, lambda r: r["k"] == "started")
    agent.hook("tool.finished", lambda s, e: time.sleep(3), timeout_s=5)
    agent.restart()
    agent.harness
    async with asyncio.timeout(1.5):
        assert (await agent.harness.rotate("a"))["seq"] == 2


@pytest.mark.parametrize("line, field, value", [
    ("ended", "id", 0), ("hook", "state", 5), ("view", "ids", [1])])
async def test_a_log_that_nobody_can_work_on_is_rotated_all_the_same(agent, line, field, value, caplog):
    """It can be read, and only what is done with it fails."""
    agent.hook("tool.starting", lambda s, e: Answer(state=1), name="held", kind="decide",
               scope="session")
    agent.plugin("shorter", lambda r: r.view(lambda view: [{"id": view.entries[0].id}]))
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    path = cut_after(agent, lambda r: r["k"] == "ended" if line != "view" else r["k"] == "view")
    records = [json.loads(text) for text in path.read_text().splitlines()]
    [*_, damaged] = [r for r in records if r["k"] == line and field in r]
    damaged[field] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    agent.restart()
    assert (await agent.harness.rotate("a"))["seq"] == 2
    assert "what its log left open stays so" in caplog.text
    assert (await agent.run(reply("fresh"))).output == "fresh"


async def test_a_hook_that_was_never_asked_has_not_heard(agent, monkeypatch):
    """The log would say of a reservation that it was given back."""
    monkeypatch.setattr(harness_module, "ENDING_S", 1.0)
    fails = [True]

    def later(state, event):
        if fails:
            raise RuntimeError
        time.sleep(3)
    agent.hook("tool.finished", later, name="aa")
    agent.hook("tool.finished", later, name="bb")
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    assert {r["plugin"] for r in agent.lines("failed")} == {"aa", "bb"}
    fails.clear()
    agent.restart()
    await agent.harness.rotate("a")
    old = (agent.folder / "log-0001.jsonl").read_text().splitlines()
    assert [r["hook"] for r in map(json.loads, old) if r["k"] == "heard"] == ["aa"]


async def test_a_message_during_a_rotation_waits_for_its_end(agent):
    """It opens the new session. Refused, it would be a run that failed."""
    asked = asyncio.Event()

    async def slow(state, event):
        asked.set()
        await asyncio.sleep(0.2)
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    cut_after(agent, lambda r: r["k"] == "started")
    agent.hook("tool.finished", slow)
    agent.restart()
    rotation = asyncio.create_task(agent.harness.rotate("a"))
    async with asyncio.timeout(5):
        await asked.wait()
        answer = await agent.run(reply("new"))
    assert rotation.done() and answer.output == "new" and agent.sent() == ["go"]
    assert agent.harness.session_info("a")["seq"] == 2


async def test_a_text_saved_before_a_power_loss_does_not_stop_the_next_turn(agent):
    """The file was on the disk, the lines that name it were not."""
    agent.hook("tool.finished", lambda s, e: Answer(text="short", keep=True), kind="change",
               name="cut")
    await agent.run(reply("", call("pay", amount=5)), reply("ok"))
    lost = [*(agent.folder / "files").iterdir()]
    cut_after(agent, lambda r: r["k"] == "started")
    agent.restart()
    assert (await agent.run(reply("on"))).output == "on"  # the call ends in a line of that number
    assert lost and len([*(agent.folder / "files").iterdir()]) == 2 * len(lost)
    assert [line["reason"] for line in agent.lines("end")] == ["interrupted", "answer"]


async def test_a_session_another_process_deleted_starts_again(agent):
    """What this one knew of its log was about another log."""
    await agent.run(reply("one"))
    shutil.rmtree(agent.folder)
    assert (await agent.run(reply("two"))).output == "two"
    assert agent.sent() == ["go"]
