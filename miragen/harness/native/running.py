"""Calling what a plugin provides: a tool, a hook, a view, the model.

Whatever it does is contained here. What it raises is a failure of the plugin:
it cannot end the process, nor pass for a cancellation nobody asked for. And it
holds nobody up: one that does not end when it is told to is left behind."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from miragen.harness.procs import uncancelled
from miragen.harness.threads import Work, own_thread, tracked_threads
from miragen.plugins import blame


class Junk(TypeError):
    """What a plugin's function gave back cannot be used. The text is ours."""


class NoAnswer(TimeoutError):
    """A plugin's function did not return in time."""


def fault(exc: BaseException) -> str:
    """What went wrong in a plugin, without repeating what it raised."""
    if isinstance(exc, (Junk, NoAnswer)):
        return f"{type(exc).__name__}: {exc}"
    return blame(exc.__cause__ if isinstance(exc, Escaped) and exc.__cause__ else exc)


class Escaped(Exception):
    """Raised for what a plugin raised, its cause, that is no Exception: it would have
    ended the process or the turn, or passed for a cancellation nobody asked for."""


@contextlib.contextmanager
def contained() -> Iterator[None]:
    """Whatever is raised in here is a failure of the plugin, unless this task really
    is being cancelled."""
    task = asyncio.current_task()
    assert task is not None
    before = task.cancelling()
    try:
        yield
    except (Exception, GeneratorExit):  # the latter closes a coroutine nobody waits for
        raise
    except BaseException as exc:  # sys.exit, say, or a panic in a library that is not Python
        if isinstance(exc, asyncio.CancelledError) and task.cancelling() > before:
            raise
        raise Escaped from exc


_left: set[asyncio.Task] = set()  # what was given up and has not ended yet


async def call_plugin(fn: Callable[..., Any], *args: Any, timeout_s: float | None,
                      stopping_s: float = 0.0, left: Callable[[], None] = lambda: None) -> Any:
    """Call a plugin's function, async or plain, within a time limit. An async one
    runs in a task of its own, a plain one in a thread of its own.

    When its time is over, or the caller is cancelled, it is told to stop. It has
    `stopping_s` to do so, and is then left behind: `left` is called. An answer
    that comes too late, because the function blocked everything, is none."""
    began = time.monotonic()
    with tracked_threads() as threads:  # its own: nobody else waits for them
        # Its first step is made at once, so nothing comes between the last check of a
        # call (calls.py, `_starts`) and its tool.
        task = asyncio.Task(_called(fn, args), loop=asyncio.get_running_loop(), eager_start=True)
    try:
        await asyncio.wait({task}, timeout=timeout_s)
    except asyncio.CancelledError:
        await _give_up(task, threads, stopping_s, left)
        raise
    if not task.done() or timeout_s is not None and time.monotonic() - began > timeout_s:
        await _give_up(task, threads, stopping_s, left)
        raise NoAnswer(f"no answer within {timeout_s:g} s")
    if task.cancelled():
        raise Escaped from asyncio.CancelledError()
    if isinstance(error := task.exception(), GeneratorExit):
        raise Escaped from error
    return task.result()


async def _give_up(task: asyncio.Task, threads: Work, stopping_s: float,
                   left: Callable[[], None]) -> None:
    task.cancel()
    rest = asyncio.create_task(_rest(task, threads))
    _left.add(rest)
    rest.add_done_callback(_left.discard)
    if stopping_s:
        try:  # the whole time, however often the caller is cancelled
            await uncancelled(asyncio.wait({rest}, timeout=stopping_s))
        finally:
            if not rest.done():
                left()


async def _rest(task: asyncio.Task, threads: Work) -> None:
    """Return when nothing of a call runs any more."""
    await asyncio.wait({task})
    if not task.cancelled():
        task.exception()  # looked at, so that asyncio does not report it
    await threads.quiet()


async def _called(fn: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    loop, context = asyncio.get_running_loop(), contextvars.copy_context()
    done: asyncio.Future = loop.create_future()

    def settle(value: Any, error: BaseException | None) -> None:
        if done.done():
            return
        if isinstance(error, StopIteration):  # cannot be raised into a future
            error = RuntimeError("StopIteration").with_traceback(error.__traceback__)
        if error is None:
            done.set_result(value)
        else:
            done.set_exception(error)

    def work() -> None:
        value, error = None, None
        try:
            value = context.run(fn, *args)
        except BaseException as exc:
            error = exc
        with contextlib.suppress(RuntimeError):  # the loop is gone, and nobody waits
            loop.call_soon_threadsafe(settle, value, error)
        over.set_result(None)

    with contained():
        if inspect.iscoroutinefunction(fn):
            return await fn(*args)
        # Not one of a pool: those are few, and the process waits for them when it ends.
        over = own_thread()
        threading.Thread(target=work, daemon=True, name="miragen-native-plugin").start()
        value = await done
        return await value if inspect.isawaitable(value) else value
