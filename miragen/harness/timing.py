"""Where a turn's time goes (Mira#86): spans relative to the turn's start.

Measurement only. A harness builds one ``TurnTimer`` per turn and hands
``as_dict()`` to the run record (``RunRecord.timings``):

    {"started_at": "2026-10-18T00:26:38.535Z",   # wall clock of the turn start
     "cold": true,                               # the agent process was started for it
     "total_ms": 57528.2,
     "spans": [{"name": "spawn", "start_ms": 3.1, "duration_ms": 812.0, "detail": {}}, ...],
     "summary": {"spawn_ms": 812.0, "first_update_ms": 4120.4, ...}}

A span with ``duration_ms: null`` is a point event (e.g. one model response
completing). ``summary`` sums spans by kind, so a reader sees the split at a
glance; the spans are the waterfall.

``turn`` in the same dict is the turn's ``TurnTiming`` (miragen/models.py):
the measurements that compare across harnesses. ``RunStore.finish`` takes it
out and folds it into ``RunRecord.timing``. It is computed from every span,
kept or not, and only from spans on this process's monotonic clock; a duration
a provider reports is passed through, never merged with them.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import os
import time
import uuid
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from miragen.models import TurnTiming

# A turn with hundreds of tool calls must still be a bounded record.
SPANS_CAP = 400

MODEL, TOOL, APPROVAL, QUEUE = "model", "tool", "approval", "queue"
LISTING = "listing"
# Which spans make up each measured kind of time.
KINDS = {"model_request": MODEL, "tool_call": TOOL, "approval_wait": APPROVAL,
         "lock_wait": QUEUE, "lifecycle_wait": QUEUE, "spawn_wait": QUEUE,
         "overflow_recovery": QUEUE, "list_tools": LISTING}
_METRICS = {MODEL: ("model_request_count", "model_request_ms", "model_active_ms"),
            TOOL: ("tool_ms", "tool_active_ms"),
            APPROVAL: ("approval_wait_ms",), QUEUE: ("queue_wait_ms",)}


@functools.cache
def clock_id() -> str:
    """Names the clock ``time.monotonic()`` reads: equal for two processes
    only when their readings share a timeline. On Linux that is one boot of
    one kernel (and one time namespace), hashed since the boot id identifies a
    machine; anywhere else, this process alone."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.stat("/proc/self/ns/time").st_ino
    except OSError:
        return uuid.uuid4().hex[:16]
    return hashlib.sha256(f"miragen-clock:{boot}:{namespace}".encode()).hexdigest()[:16]


def union_s(intervals: Iterable[tuple[float, float]]) -> float:
    """Length of the union of intervals on ONE clock."""
    total, reach = 0.0, float("-inf")
    for start, end in sorted(intervals):
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


# The timer of the turn this task runs, for code below the harness (the
# pydantic-ai capability, the approval gate).
current_timer: contextvars.ContextVar[TurnTimer | None] = contextvars.ContextVar(
    "miragen_turn_timer", default=None)


class TurnTimer:
    def __init__(self, harness: str | None = None, *, spans_cap: int | None = None) -> None:
        self.t0 = time.monotonic()
        self.turn_id = uuid.uuid4().hex
        self.harness = harness
        self.harness_revision: str | None = None
        self.model: str | None = None
        self.effort: str | None = None
        self._spans_cap = spans_cap
        # Every measured interval by kind, on this process's monotonic clock.
        self._intervals: dict[str, list[tuple[float, float]]] = {}
        self._open: dict[int, tuple[str, float, dict[str, Any]]] = {}
        self._opened = 0
        self._observed: set[str] = set()
        self._partial: set[str] = set()
        self._provider_partial = False
        self.started_at = datetime.now(UTC)
        self.cold: bool | None = None
        self.instance: str | None = None   # whose turn: listings are claimed by it
        self.spans: list[dict[str, Any]] = []
        self.truncated = False
        # Per-name totals and first starts over EVERY span, kept or not: the
        # summary stays whole when the span list hits SPANS_CAP.
        self._totals: dict[str, float] = {}
        self._firsts: dict[str, float] = {}

    def ms(self, t: float | None = None) -> float:
        return round(((time.monotonic() if t is None else t) - self.t0) * 1000, 1)

    def add(self, name: str, start: float, end: float | None = None, **detail: Any) -> None:
        duration = None if end is None else round((end - start) * 1000, 1)
        at = self.ms(start)
        self._firsts[name] = min(self._firsts.get(name, at), at)   # spans can arrive late
        if duration is not None:
            self._totals[name] = self._totals.get(name, 0.0) + duration
            if name in KINDS:
                self._intervals.setdefault(KINDS[name], []).append((start, end))  # type: ignore[arg-type]
        if len(self.spans) >= (SPANS_CAP if self._spans_cap is None else self._spans_cap):
            self.truncated = True
            return
        self.spans.append({
            "name": name,
            "start_ms": at,
            "duration_ms": duration,
            "detail": {k: v for k, v in detail.items() if v is not None},
        })

    def event(self, name: str, **detail: Any) -> None:
        self.add(name, time.monotonic(), None, **detail)

    @contextlib.contextmanager
    def span(self, name: str, **detail: Any) -> Iterator[dict[str, Any]]:
        """Times the block; the yielded dict's entries join the detail."""
        start = time.monotonic()
        extra: dict[str, Any] = {}
        try:
            yield extra
        finally:
            self.add(name, start, time.monotonic(), **detail, **extra)

    def observe(self, *kinds: str) -> None:
        """This turn sees every interval of these kinds: none then means 0,
        not unknown."""
        self._observed.update(kinds)

    def mark_partial(self, *kinds: str) -> None:
        """Some intervals of these kinds are out of sight."""
        self._partial.update(kinds)

    def mark_provider_partial(self) -> None:
        """The provider's reported API time leaves out part of the turn."""
        self._provider_partial = True

    def begin(self, name: str, **detail: Any) -> int:
        """Open an interval; `end` closes it. One still open when the turn is
        reported counts up to then, as a lower bound."""
        self._opened += 1
        self._open[self._opened] = (name, time.monotonic(), detail)
        return self._opened

    def end(self, token: int, **detail: Any) -> None:
        """Idempotent: an interval ends once."""
        opened = self._open.pop(token, None)
        if opened is not None:
            name, start, first = opened
            self.add(name, start, time.monotonic(), **{**first, **detail})

    def end_all(self, name: str, **detail: Any) -> None:
        for token in [t for t, (n, _, _) in self._open.items() if n == name]:
            self.end(token, **detail)

    def turn(self, *, provider_api_ms: int | None = None) -> TurnTiming:
        for token, (name, _, _) in list(self._open.items()):
            if name in KINDS:
                self.mark_partial(KINDS[name])
            self.end(token, unfinished=True)
        fields: dict[str, int] = {}
        partial = []
        for kind, names in _METRICS.items():
            intervals = self._intervals.get(kind, [])
            if not intervals and kind not in self._observed:
                continue
            summed = round(sum(end - start for start, end in intervals) * 1000)
            active = round(union_s(intervals) * 1000)
            fields |= dict(zip(names, {MODEL: (len(intervals), summed, active),
                                       TOOL: (summed, active)}.get(kind, (active,)),
                               strict=True))
            if kind in self._partial:
                partial += names
        if provider_api_ms is not None and self._provider_partial:
            partial.append("provider_api_ms")
        return TurnTiming(
            **fields, partial=partial, provider_api_ms=provider_api_ms, turn_id=self.turn_id,
            started_at=self.started_at, turn_ms=round((time.monotonic() - self.t0) * 1000),
            clock_id=clock_id(), clock_start_ms=round(self.t0 * 1000), harness=self.harness,
            harness_revision=self.harness_revision, model=self.model, effort=self.effort)

    def _sum(self, *names: str) -> float | None:
        vals = [self._totals[n] for n in names if n in self._totals]
        return round(sum(vals), 1) if vals else None

    def _first(self, name: str) -> float | None:
        return self._firsts.get(name)

    def reset_first(self, name: str) -> None:
        """Measure the summary's first-of-`name` from the next such span on
        (a turn tried again: its first update is the answering try's). The
        earlier spans stay in the waterfall."""
        self._firsts.pop(name, None)

    def as_dict(self, *, model_api_ms: float | None = None) -> dict[str, Any]:
        turn = self.turn(provider_api_ms=(
            None if model_api_ms is None else round(model_api_ms)))
        total = self.ms()
        summary = {
            "lifecycle_wait_ms": self._sum("lifecycle_wait"),
            # A session replaced mid-turn (it outgrew the model's window).
            "overflow_recovery_ms": self._sum("overflow_recovery"),
            "agent_ms": self._sum("agent"),
            "spawn_ms": self._sum("spawn"),
            "initialize_ms": self._sum("initialize"),
            "session_open_ms": self._sum("session_open"),
            # The gateway asks its servers at the same time.
            "list_tools_ms": (round(union_s(self._intervals[LISTING]) * 1000, 1)
                              if LISTING in self._intervals else None),
            "lock_wait_ms": self._sum("lock_wait"),
            "compose_ms": self._sum("compose"),
            # Changing the session's reasoning effort for this turn.
            "effort_ms": self._sum("effort"),
            # Turn start to the first update of the try that answered (after
            # an overflow recovery, the second try's; see reset_first).
            "first_update_ms": self._first("first_update"),
            "model_api_ms": model_api_ms,
            "tools_ms": self._sum("tool_call"),
            "total_ms": total,
        }
        out = {"started_at": self.started_at.isoformat().replace("+00:00", "Z"),
               "cold": self.cold, "total_ms": total, "spans": self.spans,
               "summary": {k: v for k, v in summary.items() if v is not None},
               "turn": turn.model_dump(mode="json")}
        if self.truncated:
            out["spans_truncated"] = True
        return out

    def summary_line(self, summary: dict[str, Any]) -> str:
        def f(key: str) -> str:
            v = summary.get(key)
            return "-" if v is None else f"{v:.0f}"
        return (f"{'cold' if self.cold else 'warm'} spawn={f('spawn_ms')} "
                f"init={f('initialize_ms')} session={f('session_open_ms')} "
                f"list_tools={f('list_tools_ms')} lock={f('lock_wait_ms')} "
                f"first_update={f('first_update_ms')} model_api={f('model_api_ms')} "
                f"tools={f('tools_ms')} overflow_recovery={f('overflow_recovery_ms')} "
                f"total={f('total_ms')} (ms)")
