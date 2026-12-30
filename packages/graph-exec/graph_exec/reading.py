"""The one place where outputs are read.

An output can be a million characters of anything, and whatever goes through it
on the event loop holds up the whole process: every other graph, and the agent
around it. So filters, `each`, references and the result text are worked out by
`Reader.read`, in a thread, one at a time for each graph. Python lets the loop
have its turn in between, except inside one call into C: that is why nothing
there may go over several outputs joined together.

A thread cannot be stopped from outside. What works in one says how much it is
about to do (`spend`), and that ends it when the graph has read too much, or
when nobody waits for it any more. It is counted, not timed: how far a graph
gets does not depend on how busy the machine is.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

TOO_MUCH = "too much to read for one graph"

# What it costs, in units of about 0.1 µs of work. Odd outputs decided the
# prices (a million characters of `[],`, or of `a` for a pattern that is nearly
# that); others take less.
STEP = 4  # an item of a list, or a step of a path
SCAN = 20  # so many characters that are searched, split, or written another way

# A budget of its own for a node that takes nothing from an output: it can still
# run when the graph has read too much. Far more than it needs.
AS_WRITTEN = 2_000_000

# For all graphs of the process together, and not the threads of the host. It is
# also how many children can match patterns at the same time.
_threads = ThreadPoolExecutor(4, "graph-exec")


class TooMuch(Exception):
    """The graph has used up its budget."""


class Stopped(Exception):
    """Nobody waits for this any more."""


class _Here(threading.local):
    reader: Reader | None = None


_here = _Here()


class Reader:
    def __init__(self, budget: int) -> None:
        self.left = budget
        self.stopped = False
        self.kill: Callable[[], None] | None = None  # ends what the thread waits for
        self._turn = asyncio.Lock()

    async def read[T](self, work: Callable[[], T], own: int = 0) -> T:
        """`work()`, in a thread, on the graph's budget or on one of its `own`.
        If we are cancelled, it is over before this raises: some hundredths of a
        second."""

        def there() -> T:
            _here.reader, left = self, self.left
            self.left = own or left
            try:
                return work()
            finally:
                self.left = left if own else self.left
                _here.reader = None

        async with self._turn:
            self.stopped = False
            running = _threads.submit(there)
            waiting = asyncio.wrap_future(running)
            try:
                return await asyncio.shield(waiting)
            except asyncio.CancelledError:
                self.stopped = True
                running.cancel()  # if it has no thread yet
                if kill := self.kill:
                    kill()
                while not waiting.done():
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.wait({waiting})
                if not waiting.cancelled():
                    waiting.exception()  # `Stopped`, say. Looked at, so asyncio does not log it
                raise


def spend(units: int = STEP, chars: int = 0) -> None:
    """Say what comes next: what its items cost, and so many characters."""
    if (reader := _here.reader) is None:
        return
    if reader.stopped:
        raise Stopped
    reader.left -= units + chars // SCAN
    if reader.left < 0:
        raise TooMuch(TOO_MUCH)


def spend_json(text: str) -> None:
    """For a text that is read or was written as JSON: most of the work is in
    its values, and most of all in numbers like 0.3333333333333333, or with
    thousands of digits."""
    long = sum(text[at:at + 250].isdigit() for at in range(0, len(text), 250)) if len(text) > 500 else 0
    spend(2 * (text.count(",") + text.count("[") + text.count("{")) + 3 * text.count(".") + 150 * long, len(text))


@contextlib.contextmanager
def ended_by(kill: Callable[[], None]) -> Iterator[None]:
    """For the time the thread waits for something else: how to end that."""
    if (reader := _here.reader) is None:
        yield
        return
    reader.kill = kill
    try:
        spend(0)  # if it was stopped just before, nobody has called `kill`
        yield
    finally:
        reader.kill = None


def size(value: Any, most: int) -> int:
    """About how many characters `value` has as JSON. It stops looking when
    they are over `most`."""
    found, left = 0, [value]
    while left and found <= most:
        one = left.pop()
        if isinstance(one, str):
            found += len(one) + 3
        elif isinstance(one, (dict, list)):
            found += len(one) + 2
            spend(STEP * (len(one) + 1))
            left += one
            left += one.values() if isinstance(one, dict) else ()
        else:
            found += 2 + (one.bit_length() // 4 if isinstance(one, int) else 2)
    return found
