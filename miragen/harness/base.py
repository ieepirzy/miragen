"""The base tier's harness seam (docs/design/harnesses.md).

A *harness* is whatever runs the model loop for a base-tier (``spec:``)
profile. PydanticAI is the default one; a self-contained agent CLI such as
Grok Build is another, even when it only drives one model family. The app
tier — instances, admission, run records, memory boundary, telemetry run
spans, triggers — stays the same regardless of the harness; only the turn
itself goes through this interface.

Selection is by model prefix, mirroring the ``claude-code:<model>`` selector
convention: ``spec.model: grok-build:grok-4.6`` picks the Grok Build
harness, ``claude-code:sonnet`` the Claude Code harness, ``codex:gpt-5.5`` the
Codex harness, ``native:<provider>:<model>`` miragen's own
(docs/design/native-harness.md); any other string is a pydantic-ai model string.

(The retired executor tier, one-off worker jobs with a workspace, diff
harvest and resumable threads, never went through here.)
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from miragen.models import RunUsage, ToolCallRecord, mirarun_env

PYDANTIC_AI = "pydantic-ai"
# Reasoning-effort levels a turn may ask for (TurnRequest.effort).
Effort = Literal["low", "medium", "high", "xhigh"]
# How the id of a run begins that is a harness's own work between two turns, with the name
# of the instance. The run store never has it.
MAINTENANCE = "maintenance-"
# Harness model prefixes. The part after the colon is the harness's own model
# id (may be empty: "use the harness default").
HARNESS_PREFIXES: dict[str, str] = {
    "grok-build:": "grok-build",
    "claude-code:": "claude-code",
    "codex:": "codex",
    "native:": "native",
}


def parse_harness_model(model: str) -> tuple[str, str]:
    """``"grok-build:grok-4.6"`` → ``("grok-build", "grok-4.6")``; any other
    string → ``("pydantic-ai", model)`` unchanged."""
    for prefix, name in HARNESS_PREFIXES.items():
        if model.startswith(prefix):
            return name, model[len(prefix):]
    return PYDANTIC_AI, model


@dataclass
class TurnPartial:
    """What a turn that ends without a result had done by then: it failed, ran
    out of time or was cancelled. A harness fills it before it raises, as far
    as it knows; a cancelled one ends its child process first."""

    result: "HarnessResult | None" = None
    # The turn has its ending; only tidying up is left. A cancellation from
    # here on neither interrupts the tidying nor loses the result.
    settled: bool = False


@dataclass(frozen=True)
class HarnessTurn:
    """One turn, as the app tier hands it to a harness."""

    prompt: str
    # The state scope the turn converses with; None = ephemeral run.
    instance: str | None
    # Continue the instance's conversation (instances/v1 use_history).
    use_history: bool = False
    run_id: str | None = None
    # This launch's ephemeral MCP credential values (never persisted, never
    # in repr, so never in a log line that prints a turn).
    secret_env: dict[str, str] | None = field(default=None, repr=False)
    # Per-run system context (the memory packet): transient by contract.
    extra_instructions: str | None = None
    # MiraRun's ids for the run or session (execution-refs/v1). A harness
    # sets them as MIRARUN_* in the agent process's environment; for a
    # named instance it keeps them in the instance's state so a restarted
    # process gets them too.
    mirarun: dict[str, str] | None = None
    # How hard the model should think on this turn: a cheaper turn or a
    # deeper one, without restarting the agent. None = the harness's
    # configured level. Only harnesses that can change it per turn honour it
    # (Grok); the others run at their configured level.
    effort: Effort | None = None
    partial: TurnPartial = field(default_factory=TurnPartial, repr=False, compare=False)


@dataclass
class HarnessResult:
    output: str
    usage: RunUsage | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    # Where the turn's time went (miragen/harness/timing.py), when the harness
    # measures it; lands on RunRecord.timings.
    timings: dict | None = None
    # Why the instance moved to a new session during this turn (Grok:
    # "context_overflow"), or None; lands on RunRecord.session_rotated. A
    # failed turn's exception carries it as an attribute of the same name.
    session_rotated: str | None = None


# Why a run failed (RunRecord.exit_reason), where the harness can say; it puts
# it on the error as `exit_reason`. Anything else is EXIT_ERROR.
EXIT_ERROR = "error"
EXIT_TIMEOUT = "timeout"
EXIT_USAGE_LIMIT = "usage_limit"
# Nothing was sent to the model (miragen/harness/preflight.py).
EXIT_PREFLIGHT = "preflight_failed"


def turn_timed_out(error: type[Exception], limit_s: float) -> Exception:
    """A harness's own error for a turn it stopped for taking too long."""
    exc = error(f"turn exceeded {limit_s:.0f}s; cancelled")
    exc.exit_reason = EXIT_TIMEOUT  # type: ignore[attr-defined]
    return exc


class TurnStopped(RuntimeError):
    """A turn that ended without an answer, for a reason the harness can name.
    What it did until then is in `HarnessTurn.partial`."""

    def __init__(self, reason: str, message: str, *, exit_reason: str,
                 timings: dict | None = None):
        super().__init__(f"{reason}: {message}")
        self.reason = reason  # the harness's own word
        self.exit_reason = exit_reason  # lands on RunRecord.exit_reason
        self.timings = timings


def usage_so_far(responses: list[dict], **extra) -> RunUsage | None:
    """The usage of a turn that never reported its total: the sum of its
    answered model requests (RunUsage token fields each). None without any."""
    if not responses:
        return None
    totals = {}
    for key in ("input_tokens", "output_tokens", "cached_input_tokens", "cache_write_tokens",
                "cache_write_1h_tokens"):
        known = [r[key] for r in responses if r.get(key) is not None]
        totals[key] = sum(known) if known else None
    return RunUsage(requests=len(responses), **totals, **extra)


class HarnessStream(Protocol):
    """Text deltas while the turn runs; ``result`` once iteration ends."""

    def __aiter__(self) -> AsyncIterator[str]: ...

    @property
    def result(self) -> HarnessResult: ...


class TaskStream:
    """A HarnessStream over a turn task that pushes text as it arrives."""

    def __init__(self):
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._result: HarnessResult | None = None

    def attach(self, task: asyncio.Task) -> None:
        self._task = task
        task.add_done_callback(lambda _t: self._queue.put_nowait(None))

    def push(self, text: str) -> None:
        self._queue.put_nowait(text)

    async def __aiter__(self):
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item
        assert self._task is not None
        self._result = await self._task  # re-raises a failed turn

    @property
    def result(self) -> HarnessResult:
        if self._result is None:
            raise RuntimeError("stream not finished")
        return self._result


async def cuttable(turn: HarnessTurn, coro: Coroutine[Any, Any, "HarnessResult"]) -> "HarnessResult":
    """Run a turn so that cancelling it is safe at any moment: the turn is cut
    at most once (a second cancellation would interrupt the ending of its
    process), not at all once it has settled, and this returns only when the
    turn has really ended."""
    task = asyncio.create_task(coro)
    cancelled = 0
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            if not cancelled and not turn.partial.settled:
                task.cancel()
            cancelled += 1
    result = task.result()  # raises what ended the turn, a cut included
    if (current := asyncio.current_task()) is not None:
        for _ in range(cancelled):
            current.uncancel()
    return result


class InstanceBusyError(RuntimeError):
    """The instance has a turn in flight; its state can't be discarded now."""


@runtime_checkable
class Harness(Protocol):
    name: str

    async def run(self, turn: HarnessTurn) -> HarnessResult: ...

    def stream(self, turn: HarnessTurn) -> AbstractAsyncContextManager[HarnessStream]:
        """An async context manager yielding a HarnessStream, so a harness can
        hold its process or connection open for exactly the stream's life."""
        ...

    async def aclose(self) -> None: ...


# History persistence hooks for harnesses whose conversation state the app
# tier stores (pydantic-ai). A harness that owns its conversation natively
# (Grok Build sessions) doesn't use them.
LoadHistory = Callable[[str, "str | None"], list]
SaveHistory = Callable[[str, list, "str | None"], None]


class MiraRunEnv:
    """MIRARUN_* in a harness's agent processes (execution-refs/v1).

    For the CLI harnesses, which start one process per instance (or per
    one-off run) and keep it across turns. A named instance's refs live in
    its state entry (``mirarun``), so a process started after a restart — or
    after a crash — gets the same ones; a one-off run's are held in memory
    only for as long as its process is being started. A live process keeps
    the environment it started with: refs that change apply from the next
    process (rotate the instance to apply them at once).

    The harness supplies ``_load_state`` and ``_update_instance``."""

    async def _remember_mirarun(self, instance: str, ephemeral: bool,
                                refs: dict[str, str] | None) -> None:
        if not refs:
            return
        if ephemeral:
            self.__dict__.setdefault("_mirarun_ephemeral", {})[instance] = dict(refs)
            return
        if (self._load_state().get(instance) or {}).get("mirarun") != refs:
            await self._update_instance(instance, mirarun=dict(refs))

    def _forget_mirarun(self, instance: str) -> None:
        self.__dict__.get("_mirarun_ephemeral", {}).pop(instance, None)

    def _mirarun_env(self, instance: str) -> dict[str, str]:
        refs = self.__dict__.get("_mirarun_ephemeral", {}).get(instance)
        if refs is None:
            refs = (self._load_state().get(instance) or {}).get("mirarun")
        return mirarun_env(refs)
