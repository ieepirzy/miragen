"""Calling what a plugin provides: a tool, a hook, a view, the model."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import threading
from collections.abc import Callable, Iterator
from typing import Any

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
    """Raised for what a plugin raised, its cause, that would have ended the process
    or passed for a cancellation nobody asked for."""


@contextlib.contextmanager
def contained() -> Iterator[None]:
    """Around every call of a plugin's function: whatever it raises is a failure of
    the plugin, unless this task really is being cancelled."""
    task = asyncio.current_task()
    assert task is not None
    before = task.cancelling()
    try:
        yield
    except (SystemExit, KeyboardInterrupt, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError) and task.cancelling() > before:
            raise
        raise Escaped from exc


_left: set[asyncio.Task] = set()  # what was given up and has not ended yet


async def call_plugin(fn: Callable[..., Any], *args: Any, timeout_s: float | None) -> Any:
    """Call a plugin's function, async or plain, within a time limit. An async one
    runs in a task of its own, a plain one in a thread of its own. So one that
    hangs, or cancels its own task, holds up neither the turn nor the process."""
    task = asyncio.create_task(_called(fn, args))
    try:
        await asyncio.wait({task}, timeout=timeout_s)
    finally:
        if not task.done():
            task.cancel()
            _left.add(task)
            task.add_done_callback(_forget)
    if not task.done():
        raise NoAnswer(f"no answer within {timeout_s:g} s")
    if task.cancelled():
        raise Escaped from asyncio.CancelledError()
    return task.result()


def _forget(task: asyncio.Task) -> None:
    _left.discard(task)
    if not task.cancelled():
        task.exception()  # looked at, so that asyncio does not report it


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
        try:
            loop.call_soon_threadsafe(settle, value, error)
        except RuntimeError:
            pass  # the loop is gone; nobody waits for this any more

    with contained():
        if inspect.iscoroutinefunction(fn):
            return await fn(*args)
        threading.Thread(target=work, daemon=True, name="miragen-native-plugin").start()
        value = await done
        return await value if inspect.isawaitable(value) else value
