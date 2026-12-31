"""Nothing a plugin provides, and no tool of the profile's own that catches the
stop, holds a turn of the native harness against its time limit or a person."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from miragen.broker import get_broker
from miragen.factory import register_approval_handler
from miragen.harness.base import TurnStopped
from miragen.harness.native import calls, clock
from miragen.harness.native.api import Call
from miragen.harness.threads import TrackedPool
from tests.native_fakes import Agent, Approver, call, reply


@pytest.fixture
def agent(tmp_path, monkeypatch):
    made = Agent(tmp_path, monkeypatch)
    monkeypatch.setattr(calls, "STOP_S", 0.3)
    made.started = asyncio.Event()

    def note(text: str) -> str:
        """Note."""
        made.ran.append(text)
        return "noted"
    made.tools = [note]
    yield made
    register_approval_handler(None)


HOW = ["its time is over", "it is cancelled", "it is cancelled twice", "the app stops it"]


async def stop(agent: Agent, how: str, *script) -> float:
    """Run a turn, stop it once `agent.started` is set, and say how long it still took."""
    turn = agent.turn()
    if how == HOW[0]:
        agent.harness._limits = clock.Limits(turn_s=0.2, approval_s=0)  # waiting counts
    task = asyncio.create_task(agent.run(*script, turn=turn))
    async with asyncio.timeout(5):
        await agent.started.wait()
        began = time.monotonic()
        if how == "the app stops it":
            agent.gateway.cut_run(turn.run_id)
        if how != HOW[0]:
            task.cancel()
        if how == HOW[2]:
            await asyncio.sleep(0.05)
            task.cancel()
        with pytest.raises(TurnStopped if how == HOW[0] else asyncio.CancelledError):
            await task
    agent.harness._limits = clock.Limits(turn_s=60)
    agent.result = turn.partial.result
    assert agent.lines("end")[-1]["reason"] == ("turn_timeout" if how == HOW[0] else "cancelled")
    return time.monotonic() - began


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("own", [True, False])
async def test_a_tool_that_catches_the_stop_ends_the_turn_all_the_same(agent, how, own):
    async def stubborn() -> str:
        """Catch it."""
        agent.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            return "part of it"
    if own:
        agent.tool(stubborn)
    else:
        agent.tools.append(stubborn)
    await stop(agent, how, reply("", call("stubborn"), call("note", "c2", text="after")))
    assert agent.ran == [] and len(agent.requests) == 1
    assert (await agent.run(reply("ok"))).output == "ok"
    assert agent.sent()[-2] == "Not run: the turn ended first."


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("kind", ["async", "plain", "async with a thread"])
async def test_a_tool_that_does_not_end_is_left_behind(agent, how, kind):
    over, late = threading.Event(), []

    async def update(call: Call) -> None:
        try:
            await call.update("session", lambda state: "late")
        except RuntimeError as exc:
            late.append(str(exc))

    async def endless(call: Call) -> str:
        """Never end."""
        agent.started.set()
        while not over.is_set():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass
        await update(call)

    def plain() -> str:
        """Never end."""
        agent.loop.call_soon_threadsafe(agent.started.set)
        over.wait(20)

    async def threaded() -> str:
        """Never end."""
        await asyncio.to_thread(plain)
    agent.loop = asyncio.get_running_loop()
    agent.loop.set_default_executor(TrackedPool())  # as the app does
    tool = {"async": endless, "plain": plain}.get(kind, threaded)
    heard = []
    agent.hook("tool.finished", lambda s, e: heard.append(e.outcome))
    agent.tool(tool)
    try:
        took = await stop(agent, how, reply("", call(tool.__name__), call("note", "c2", text="b")))
        assert 0.25 < took < 1.5
        assert [line["id"] for line in agent.lines("left")] == ["c1"]
        assert heard == ["unknown"] and [
            (c.outcome, c.reason) for c in agent.result.tool_calls] == [
                ("unknown", calls.STILL_THERE)]
        await agent.run(reply("ok"))
        assert "It did not stop when it was told to, and may still be running." in agent.sent()[2]
        assert agent.ran == []
    finally:
        over.set()
    if kind == "async":
        async with asyncio.timeout(3):
            while not late:
                await asyncio.sleep(0.02)
        assert "this call has ended" in late[0] and not agent.lines("state")


@pytest.mark.parametrize("how", HOW)
async def test_a_tool_has_a_little_time_to_clean_up(agent, how):
    async def careful() -> str:
        """Clean up."""
        agent.started.set()
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.1)
            await asyncio.to_thread(time.sleep, 0.1)
            agent.ran.append("cleaned up")
    ended = []
    agent.hook("tool.finished", lambda s, e: ended.append([*agent.ran, e.outcome]))
    agent.tool(careful)
    await stop(agent, how, reply("", call("careful")))
    assert ended == [["cleaned up", "unknown"]] and not agent.lines("left")


async def test_what_a_cancelled_tool_left_to_a_thread_is_waited_for(agent):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(TrackedPool())  # as the app does

    def work() -> None:
        loop.call_soon_threadsafe(agent.started.set)
        time.sleep(0.2)
        agent.ran.append("written")

    async def writes() -> str:
        """Write."""
        await asyncio.to_thread(work)
    agent.tool(writes)
    await stop(agent, HOW[1], reply("", call("writes")))
    assert agent.ran == ["written"] and not agent.lines("left")


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("ends", [True, False])
async def test_a_model_part_does_not_hold_the_turn(agent, how, ends):
    async def think(request):
        agent.started.set()
        until = time.monotonic() + (0 if ends else 2)
        while True:
            try:
                await asyncio.sleep(0.3 if ends else 0.05)
            except asyncio.CancelledError:
                pass
            if time.monotonic() > until:
                return reply("", call("note", text="after"))
    assert await stop(agent, how, think) < 0.3
    assert agent.ran == [] and len(agent.requests) == 1
    assert (await agent.run(reply("ok"))).output == "ok"


@pytest.mark.parametrize("how", HOW)
async def test_an_approval_that_comes_after_the_stop_runs_nothing(agent, how):
    async def answer(request):
        agent.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            return True
    agent.over = {"approval_required": ["note"], "approval_mode": "strict", "approval_timeout_s": 1}
    Approver(answer)
    await stop(agent, how, reply("", call("note", text="a")))
    assert agent.ran == [] and not agent.lines("started")
    assert [c.outcome for c in agent.result.tool_calls] == ["not_run"]


@pytest.mark.parametrize("how", HOW)
async def test_a_stopped_turn_leaves_nothing_in_the_queue(agent, how):
    """A person would be asked about a call that can no longer run."""
    agent.over = {"approval_required": ["note"], "approval_mode": "queue"}
    asked = []

    async def watch():
        while not (waiting := get_broker().pending()):
            await asyncio.sleep(0.005)
        asked.extend(p.request.tool_name for p in waiting)
        agent.started.set()
    watching = asyncio.create_task(watch())
    await stop(agent, how, reply("", call("note", text="a")))
    await watching
    assert asked == ["note"] and get_broker().pending() == [] and agent.ran == []


async def test_a_stop_that_was_caught_before_the_first_request_asks_no_model(agent, monkeypatch):
    agent.harness
    listing = agent.gateway.tools_for

    async def lists(instance):
        agent.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            return await listing(instance)
    monkeypatch.setattr(agent.gateway, "tools_for", lists)
    await stop(agent, HOW[1])
    assert agent.requests == []
