"""Calling a plugin's function: what it does to its caller, whatever it does."""

from __future__ import annotations

import asyncio
import contextvars
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from miragen.harness.native import running
from miragen.harness.native.running import (
    Escaped,
    Junk,
    NoAnswer,
    call_plugin,
    contained,
    fault,
)
from miragen.harness.threads import TrackedPool, own_thread, tracked_threads

SECRET = "the text of a secret"


class Panic(BaseException):
    """As a library that is not Python raises them."""


async def settled() -> None:
    async with asyncio.timeout(3):
        while running._left:
            await asyncio.sleep(0.01)


# ── what it returns and raises ───────────────────────────────────────────────

async def test_an_async_and_a_plain_function_are_called_the_same_way():
    who = contextvars.ContextVar("who", default="nobody")
    who.set("the caller")

    async def one(a, b):
        return a, b, who.get(), threading.current_thread() is threading.main_thread()

    def two(a, b):
        return a, b, who.get(), threading.current_thread() is threading.main_thread()

    def three(a, b):  # a plain function that gives back something to wait for
        return one(a, b)
    assert await call_plugin(one, 1, 2, timeout_s=5) == (1, 2, "the caller", True)
    assert await call_plugin(two, 1, 2, timeout_s=5) == (1, 2, "the caller", False)
    assert await call_plugin(three, 1, 2, timeout_s=None) == (1, 2, "the caller", True)


@pytest.mark.parametrize("plain", [True, False])
async def test_an_error_comes_out_as_it_is_and_is_written_down_without_its_text(plain):
    def fail():
        raise ValueError(SECRET)

    async def fail_later():
        raise ValueError(SECRET)
    with pytest.raises(ValueError, match=SECRET) as caught:
        await call_plugin(fail if plain else fail_later, timeout_s=5)
    assert "ValueError" in fault(caught.value) and SECRET not in fault(caught.value)


@pytest.mark.parametrize("plain", [True, False])
@pytest.mark.parametrize("error", [SystemExit, KeyboardInterrupt, GeneratorExit, Panic,
                                   asyncio.CancelledError])
async def test_what_would_end_the_process_or_the_turn_is_a_failure_of_the_plugin(error, plain):
    def fail():
        raise error(SECRET)

    async def fail_later():
        raise error(SECRET)
    with pytest.raises(Escaped) as caught:
        await call_plugin(fail if plain else fail_later, timeout_s=5)
    assert error.__name__ in fault(caught.value) and SECRET not in fault(caught.value)
    assert asyncio.current_task().cancelling() == 0


async def test_a_plugin_that_cancels_its_own_task_does_not_cancel_the_caller():
    async def cancel():
        asyncio.current_task().cancel()
        await asyncio.sleep(1)
    with pytest.raises(Escaped):
        await call_plugin(cancel, timeout_s=5)
    assert asyncio.current_task().cancelling() == 0


async def test_a_plain_function_may_raise_what_no_future_can_hold():
    def stop():
        raise StopIteration
    with pytest.raises(RuntimeError, match="StopIteration"):
        await call_plugin(stop, timeout_s=5)


def test_our_own_words_about_a_plugin_are_written_down_whole():
    assert fault(Junk("no such field")) == "Junk: no such field"
    assert fault(NoAnswer("no answer within 5 s")) == "NoAnswer: no answer within 5 s"


# ── contained, for what is called in the caller's own task ───────────────────

@pytest.mark.parametrize("error, gives", [
    (ValueError, ValueError), (SystemExit, Escaped), (Panic, Escaped),
    (asyncio.CancelledError, Escaped), (GeneratorExit, GeneratorExit)])
async def test_contained_turns_only_what_is_no_error_into_one(error, gives):
    with pytest.raises(gives), contained():
        raise error


async def test_contained_lets_a_real_cancellation_through():
    async def work():
        with contained():
            await asyncio.sleep(5)
    task = asyncio.create_task(work())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# ── what does not end ────────────────────────────────────────────────────────

@pytest.fixture(params=["async", "plain", "async with a thread"])
async def endless(request):
    """A function that no cancellation ends, until the test is over."""
    over, started = threading.Event(), threading.Event()
    asyncio.get_running_loop().set_default_executor(TrackedPool())  # as the app does

    async def stubborn():
        started.set()
        while not over.is_set():
            try:
                await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                pass

    def plain():
        started.set()
        over.wait(20)

    async def threaded():
        await asyncio.to_thread(plain)
    fn = {"async": stubborn, "plain": plain}.get(request.param, threaded)
    fn.started = started
    yield fn
    over.set()
    await settled()


async def test_one_that_does_not_end_is_left_behind_after_its_time_and_the_wait(endless):
    left, began = [], time.monotonic()
    with pytest.raises(NoAnswer, match="no answer within 0.1 s"):
        await call_plugin(endless, timeout_s=0.1, stopping_s=0.3, left=lambda: left.append(1))
    assert 0.35 < time.monotonic() - began < 1.5
    assert left == [1] and len(running._left) == 1


@pytest.mark.parametrize("times", [1, 3])
async def test_the_caller_can_be_cancelled_and_more_than_once(endless, times):
    left = []
    task = asyncio.create_task(call_plugin(endless, timeout_s=None, stopping_s=0.3,
                                           left=lambda: left.append(1)))
    while not endless.started.is_set():
        await asyncio.sleep(0.01)
    began = time.monotonic()
    for _ in range(times):
        task.cancel()
        await asyncio.sleep(0.05)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 0.25 < time.monotonic() - began < 1.5 and left == [1]


async def test_without_a_wait_it_is_left_at_once(endless):
    began = time.monotonic()
    with pytest.raises(NoAnswer):
        await call_plugin(endless, timeout_s=0.1)
    assert time.monotonic() - began < 0.3


@pytest.mark.parametrize("kind", ["async", "async with a thread"])
async def test_one_that_ends_when_it_is_told_to_is_not_left_behind(kind):
    asyncio.get_running_loop().set_default_executor(TrackedPool())
    left, ended = [], []

    async def tidy():
        try:
            if kind == "async":
                await asyncio.sleep(5)
            else:
                await asyncio.to_thread(time.sleep, 0.3)
        finally:
            ended.append(1)
    began = time.monotonic()
    with pytest.raises(NoAnswer):
        await call_plugin(tidy, timeout_s=0.1, stopping_s=3, left=lambda: left.append(1))
    assert ended == [1] and left == []
    # The thread that a cancelled wait leaves running is waited for as well.
    assert (0.25 if "thread" in kind else 0) < time.monotonic() - began < 2


async def test_an_answer_after_the_time_is_up_is_none():
    """An async function that blocks everything ends before anybody can stop it."""
    async def block():
        time.sleep(0.2)
        return "late"
    with pytest.raises(NoAnswer):
        await call_plugin(block, timeout_s=0.05)


async def test_what_was_left_behind_can_fail_without_anybody_hearing_it(caplog):
    async def fail_late():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            raise ValueError(SECRET) from None
    with pytest.raises(NoAnswer):
        await call_plugin(fail_late, timeout_s=0.05)
    await settled()
    assert caplog.text == ""


def test_a_process_ends_while_a_plugin_still_runs():
    script = """
import asyncio, time
from miragen.harness.native.running import NoAnswer, call_plugin
async def main():
    try:
        await call_plugin(time.sleep, 60, timeout_s=0.1)
    except NoAnswer:
        print("left")
asyncio.run(main())
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=30, cwd=Path(__file__).parent.parent)
    assert (done.returncode, done.stdout, done.stderr) == (0, "left\n", "")


def test_a_function_that_returns_when_nobody_is_there_any_more_disturbs_nobody(monkeypatch):
    heard, over = [], threading.Event()
    monkeypatch.setattr(threading, "excepthook", heard.append)

    async def leave():
        with pytest.raises(NoAnswer):
            await call_plugin(over.wait, 20, timeout_s=0.05)
    asyncio.run(leave())
    [thread] = [t for t in threading.enumerate() if t.name == "miragen-native-plugin"]
    over.set()
    thread.join(5)
    assert not thread.is_alive() and heard == []


# ── a thread of its own is known to who waits (harness/threads.py) ────────────

async def test_who_tracks_threads_waits_for_one_of_its_own_too():
    with tracked_threads() as threads:
        over = own_thread()
    waiting = asyncio.create_task(threads.quiet())
    idle = asyncio.create_task(threads.idle())
    await asyncio.sleep(0.02)
    waiting.cancel()  # ends the first way of waiting, not the second
    idle.cancel()
    await asyncio.sleep(0.02)
    assert waiting.cancelled() and not idle.done()
    over.set_result(None)
    with pytest.raises(asyncio.CancelledError):
        await idle
    async with asyncio.timeout(1):
        await threads.quiet()


async def test_nobody_has_to_track_it():
    assert not own_thread().done()
