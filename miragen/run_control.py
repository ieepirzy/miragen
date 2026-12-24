"""Stopping a run (POST /runs/{id}/abandon, capability run-cancel/v1).

A LiveRun is the handle on a run this process is executing. Everything here
runs on the one event loop, so "exactly one ending wins" needs no lock: a
request that arrives while the turn's task is still going cuts it, one that
arrives after the task has ended changes nothing, and only the code that
awaited the task writes the run's terminal status.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from typing import Any

from miragen.models import RunRecord

# How a stopped run ends. `abandoned` is the status, not a new word, because
# a MiraRun or spoke deployed before run-cancel/v1 knows it as terminal
# everywhere; `cancelled` is missing from MiraRun's chat-turn statuses and
# from the spoke's stopped statuses, where a run would look alive forever.
# No model-tier run ends `abandoned` any other way.
STOPPED_STATUS = "abandoned"
STOPPED_EXIT_REASON = "cancelled"
STOPPED_ERROR = "the run was stopped on request"
# How long the endpoint waits for the turn to wind down before it answers
# "requested, still running". Below the spoke's 30 s client timeout.
STOP_WAIT_S = 5.0


class RunCancelled(Exception):
    """The run was stopped on request."""

    def __init__(self, run_id: str, cut: BaseException | None = None) -> None:
        super().__init__(f"run {run_id} was stopped on request")
        self.run_id = run_id
        # Where the turn's time went, which a harness puts on whatever ends
        # its turn (as on a failed turn's error).
        self.timings: dict | None = getattr(cut, "timings", None)


class LiveRun:
    def __init__(self, record: RunRecord) -> None:
        self.record = record
        self.requested = False
        self.finished = asyncio.Event()
        self._task: asyncio.Task | None = None

    def request(self, cut: Callable[[], None]) -> bool:
        """Ask the run to stop. Once only: a second cancel would interrupt
        the harness while it is ending its child process. `cut` stops what
        runs outside the turn's own task (gateway tool calls)."""
        if self.requested:
            return False
        self.requested = True
        self.record.cancel_requested_at = datetime.now(timezone.utc)
        if self._task is not None and not self._task.done():
            cut()
            self._task.cancel()
        return True

    async def step(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Await one part of the run. Raises RunCancelled if a stop was
        requested before it began or cut it short; a part that completed
        anyway returns its result (the natural ending won)."""
        if self.requested:
            coro.close()
            raise RunCancelled(self.record.run_id)
        task = self._task = asyncio.create_task(coro)
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            # Our own caller went away (shutdown, a dropped connection). A
            # turn already asked to stop is left to finish doing so.
            if not self.requested:
                task.cancel()
            await asyncio.wait({task})
            raise
        try:
            return task.result()
        except asyncio.CancelledError as exc:
            if self.requested:
                raise RunCancelled(self.record.run_id, exc) from None
            raise
        except Exception as exc:
            if self.requested:  # the harness reported being cut as its own error
                raise RunCancelled(self.record.run_id, exc) from exc
            raise
