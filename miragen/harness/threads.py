"""Knowing which threads a turn's tools still work in.

Cancelling the await of a function running in a thread returns at once and
leaves the function running. These pools remember, per tracked block, what was
submitted from it, so that whoever stops a tool can wait for the thread too."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import socket
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

from miragen.harness.procs import uncancelled


class Work:
    def __init__(self) -> None:
        self._futures: set[Future] = set()

    def add(self, future: Future) -> None:
        self._futures.add(future)
        future.add_done_callback(self._futures.discard)

    async def idle(self) -> None:
        """Return once none of it runs, cancelled or not."""
        await uncancelled(self.quiet())

    async def quiet(self) -> None:
        """The same, but a cancellation ends the waiting."""
        while running := [asyncio.wrap_future(f) for f in list(self._futures)]:
            await asyncio.wait(running)


_current: contextvars.ContextVar[Work | None] = contextvars.ContextVar(
    "miragen_tool_threads", default=None)


def own_thread() -> Future:
    """For work in a thread of its own instead of a pool's: what to resolve when it
    is done."""
    future: Future = Future()
    if (work := _current.get()) is not None:
        work.add(future)
    return future


class TrackedPool(ThreadPoolExecutor):
    """Submitting reads the caller's context, which asyncio.to_thread and
    pydantic-ai's synchronous tools both call from."""

    def submit(self, fn, /, *args, **kwargs) -> Future:
        future = super().submit(fn, *args, **kwargs)
        work = _current.get()
        if work is not None and fn is not socket.getaddrinfo:  # a name lookup is no work
            work.add(future)
        return future


# Where synchronous pydantic-ai tools run: as many at once as its own default.
TOOL_THREADS = TrackedPool(max_workers=40, thread_name_prefix="miragen-tool")


@contextlib.contextmanager
def tracked_threads() -> Iterator[Work]:
    work = Work()
    token = _current.set(work)
    try:
        yield work
    finally:
        _current.reset(token)
