"""A turn's limits, and what makes it keep them."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any

from miragen.harness.native.log import Stopped

STOP_S = 5.0  # for a tool to end after it was told to


@dataclass(frozen=True)
class Limits:
    turn_s: float
    steps: int | None = None
    tokens: int | None = None
    metered: bool = False  # there is a budget, for the run or for the day
    calls: int = 64  # run in one reply
    approval_s: float = 3600  # of waiting for people in a turn that its clock leaves out
    log_bytes: int = 64_000_000  # of the session's log


class Clock:
    """`waits`: when somebody was asked for an approval, each for at most `wait_s`."""

    def __init__(self, limits: Limits, waits: list[dict[str, Any]], wait_s: float):
        self._limits, self._waits, self._wait_s = limits, waits, wait_s
        self._started = time.monotonic()

    def elapsed(self) -> float:
        """Seconds this turn has worked: without the time somebody was asked for an
        approval, as long as the profile lets them take, and all of it within a limit."""
        now, waited, until = time.monotonic(), 0.0, self._started
        for wait in sorted(self._waits, key=lambda w: w["start"]):
            end = min(wait.get("end", now), wait["start"] + self._wait_s)
            waited += max(0.0, end - max(wait["start"], until))
            until = max(until, end)
        return now - self._started - min(waited, self._limits.approval_s)

    async def in_time(self, work: Awaitable[str]) -> str:
        """`work`, for at most the turn's time. Waiting for a person is not
        part of it, so the clock is looked at again when it seems to be over."""
        loop, timer = asyncio.get_running_loop(), None

        def look() -> None:
            nonlocal timer
            if (left := self._limits.turn_s - self.elapsed()) <= 0:
                limit.reschedule(loop.time())
            else:
                timer = loop.call_later(max(left, 0.05), look)
        try:
            async with asyncio.timeout(None) as limit:
                look()
                return await work
        except TimeoutError as exc:
            if not limit.expired():
                raise
            raise Stopped("turn_timeout",
                          f"the turn took longer than {self._limits.turn_s:g} s") from exc
        finally:
            if timer is not None:
                timer.cancel()


def not_stopped() -> None:
    """Raise the cancellation of this task again if somebody has swallowed it: a
    tool of the profile's own can catch it and return a result."""
    if (task := asyncio.current_task()) is not None and task.cancelling():
        raise asyncio.CancelledError
