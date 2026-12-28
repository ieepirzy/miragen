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

from miragen.harness.base import HarnessTurn
from miragen.harness.procs import ended, report_alive
from miragen.models import RunRecord

# How a stopped run ends. `abandoned` has always been in RunStatus as a final
# state, so a client from before run-cancel/v1 reads it as one; a new word
# could read as still running to it. No model-tier run ends `abandoned` any
# other way.
STOPPED_STATUS = "abandoned"
STOPPED_EXIT_REASON = "cancelled"
STOPPED_ERROR = "the run was stopped on request"
# Errors of runs nobody stopped.
NOT_STOPPED = "something the run was waiting for was cancelled"
ENDING_UNKNOWN = "the run is over, but how it ended could not be written down"
# How long the endpoint waits for the turn to wind down before it answers
# "requested, still running". Below the spoke's 30 s client timeout.
STOP_WAIT_S = 5.0


class RunCancelled(Exception):
    """The run was cut short: stopped on request, or its client went away."""

    def __init__(self, run_id: str | None, cut: BaseException | None = None) -> None:
        super().__init__(f"run {run_id} was stopped on request")
        self.run_id = run_id
        # Where the turn's time went, which a harness puts on whatever ends
        # its turn (as on a failed turn's error).
        self.timings: dict | None = getattr(cut, "timings", None)


class LiveRun:
    def __init__(self, record: RunRecord | None,
                 save: Callable[[RunRecord], None] = lambda _record: None) -> None:
        self.record = record
        self._save = save
        self.turn: HarnessTurn | None = None
        self.requested = False
        self.finished = asyncio.Event()
        self.cut = False
        self._task: asyncio.Task | None = None

    def request(self) -> bool:
        """Ask the run to stop; False when it was asked before."""
        if self.requested:
            return False
        self.requested = True
        if self.record is not None:
            self.record.cancel_requested_at = datetime.now(timezone.utc)
        self.cut_short()
        return True

    def cut_short(self) -> bool:
        """End the run now, if its turn has no ending yet (else False). Once only: a second
        cancel would interrupt the harness while it ends its child process."""
        settled = self.turn is not None and self.turn.partial.settled
        if self.cut or settled or (self._task is not None and self._task.done()):
            return False
        self.cut = True
        if self._task is not None:
            self._task.cancel()
        return True

    def _still_alive(self, processes: list[str]) -> bool:
        """What SIGKILL did not end goes on the record. True: keep waiting,
        for a run that was cut may only read as ended when it has."""
        if self.finished.is_set():
            return False
        if self.record is not None and self.record.still_alive != (processes or None):
            self.record.still_alive = processes or None
            self._save(self.record)
        return self.cut

    async def step(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Await one part of the run. Raises RunCancelled if the run was cut
        before it began or during it; a part that completed anyway returns its
        result (the natural ending won). A CancelledError from it is only ever
        our own caller's. Never returns while it still runs."""
        run_id = self.record.run_id if self.record is not None else None
        if self.cut or self.requested:
            coro.close()
            raise RunCancelled(run_id)
        token = report_alive.set(self._still_alive)
        try:
            task = self._task = asyncio.create_task(coro)
        finally:
            report_alive.reset(token)
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            # Our own caller went away (shutdown). A turn already cut is left
            # to finish ending.
            if not self.cut:
                self.cut = True
                task.cancel()
            await ended(task)
            raise
        try:
            return task.result()
        except asyncio.CancelledError as exc:
            if self.cut:
                raise RunCancelled(run_id, exc) from None
            # Nobody stopped it: what it waited for was cancelled, a tool's own
            # future say. Passed on as it is, no one would write an ending.
            error = RuntimeError(NOT_STOPPED)
            error.timings = getattr(exc, "timings", None)  # type: ignore[attr-defined]
            raise error from exc
        except Exception as exc:
            if self.cut:  # the harness reported being cut as its own error
                raise RunCancelled(run_id, exc) from exc
            raise
