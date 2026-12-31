from __future__ import annotations

import asyncio
import contextvars
import hmac
import json
import logging
import os
import random
import re
import shutil
import uuid
from collections.abc import Callable, Iterator
from contextlib import (
    AbstractContextManager, asynccontextmanager, contextmanager, nullcontext, suppress,
)
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import httpx

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger as APIntervalTrigger
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.usage import UsageLimits

from miragen import access_log
from miragen import events as run_events
from miragen.broker import PendingApproval, get_broker
from miragen.edf import (
    EDFValidationError,
    ResolutionContext,
    ResolvedEDF,
    build_run_snapshot,
    resolve_edf,
)
from miragen.factory import build_agent, registered_handlers, registered_tools
from miragen.file_secrets import load_file_secrets
from miragen.model_token import ModelToken, ModelTokenInvalid
from miragen.model_token import holder as model_token_holder
from miragen.harness import (
    PYDANTIC_AI, Effort, Harness, HarnessTurn, InstanceBusyError, PydanticAIHarness, TaskStream,
    build_model_harness, forget_inactive_harnesses, profile_harness,
    pydantic_ai_model,
)
from miragen.harness import procs
from miragen.harness.base import EXIT_ERROR, MAINTENANCE
from miragen.harness.threads import TrackedPool
from miragen.load import load_profile
from miragen.migration import gate, handover, status
from miragen.migration.errors import NotHere, Unclear
from miragen.migration.volume import Volume
from miragen.profile_contract import SUPPORTED_PROFILE_CONTRACTS
from miragen.models import (
    DEFAULT_INSTANCE,
    INSTANCE_NAME_PATTERN,
    AgentProfile,
    ApprovalResponse,
    CronTrigger as ProfileCronTrigger,
    IntervalTrigger as ProfileIntervalTrigger,
    LoadedHistory,
    MiraRunRefs,
    RunProvenance,
    RunRecord,
    RunSummary,
    StartupTrigger as ProfileStartupTrigger,
    budget_model,
)
from miragen import model_rates
from miragen.runs import (
    AmbiguousRunIdError,
    RunStore,
    reserved_tokens_in_flight,
    run_retention_from_env,
    simplify_history_messages,
    tokens_used_since,
)
from miragen.run_control import (
    ENDING_UNKNOWN,
    STOP_WAIT_S,
    STOPPED_ERROR,
    STOPPED_EXIT_REASON,
    STOPPED_STATUS,
    LiveRun,
    RunCancelled,
)
from miragen.schedules import (
    BindingConflictError,
    ScheduleBinding,
    ScheduleSpec,
    ScheduleStore,
)
from miragen.snapshot import HistoryUnreadable, has_start, read_history, read_saves
from miragen.telemetry import MiragenTelemetry, telemetry_from_env
from miragen.memory import MemoryClient, MemoryLifecycle
from miragen.runtime_tools.scheduling import (
    SchedulingBackend,
    build_scheduling_mcp,
    build_scheduling_tools,
)
from miragen.memory.tools import build_memory_tools
from miragen.memory_mcp import build_memory_mcp
from miragen.voice import (
    SpeechAudio, VoiceBackend, build_voice_backend, load_speak_guidance,
)
from miragen.voice_mcp import build_voice_mcp

logger = logging.getLogger(__name__)

# ── State ────────────────────────────────────────────────────────────────────────────

_profile: AgentProfile | None = None
_agent: Agent | None = None
_limits: UsageLimits | None = None
# A long-lived non-PydanticAI harness (e.g. Grok Build) for base-tier
# profiles whose spec.model names one. None for pydantic-ai profiles: their
# harness wraps the _agent/_limits globals above (see _model_harness).
_harness: Harness | None = None
# memory.backend: bridge — the hosted session plane this agent reports to.
_bridge_memory = None
# The tool gateway a non-PydanticAI harness acts through (served at
# /mcp/gateway with its own per-instance credentials).
_gateway = None
# The inbox (profile `watch`): host-side polling of read-only tools, served
# at /inbox. None when the profile watches nothing or has no gateway.
_inbox = None
# voice.instructions_file contents: renderer guidance appended to the
# system instructions (base tier, every harness).
_speak_guidance: str | None = None
_scheduler: AsyncIOScheduler = AsyncIOScheduler()
_run_store: RunStore | None = None
_schedule_store: ScheduleStore | None = None
_telemetry: MiragenTelemetry | None = None
_voice: "VoiceBackend | None" = None
_memory: "MemoryLifecycle | None" = None
_scheduling: "SchedulingBackend | None" = None

# The run/instance a model-tier tool call belongs to (speak's artifact
# storage, memory's state scope) — set around agent.run() so closures see
# their own run even with several concurrent (different-instance) turns.
_current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "miragen_current_run_id", default=None
)
_current_instance: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "miragen_current_instance", default=None
)

# Per-instance conversation state (instance model ADR: docs/design/
# instance-model.md). One history file per named instance; the pre-instance
# singleton paths remain only as the migration source — lifespan adopts them
# as the `default` instance's files on first boot.
HISTORIES_DIR = Path("/agent/histories")
LEGACY_HISTORY_FILE = Path("/agent/history.json")
LEGACY_HISTORY_SIDECAR = Path("/agent/history.runs.jsonl")

_INSTANCE_RE = re.compile(INSTANCE_NAME_PATTERN)

# Keeps references to fire-and-forget /run/async tasks so they aren't
# garbage-collected mid-run (a well-known asyncio.create_task gotcha).
_background_tasks: set[asyncio.Task] = set()


def _spawn_background(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


# ── Admission control (instances/v1) ─────────────────────────────────────────
#
# Two bounds, both non-blocking by decision (overflow answers 429 / skips a
# scheduled fire; queueing is deliberately out of scope — see the ADR):
#   - a container-wide cap on concurrently running turns, and
#   - at most one running turn per named instance, which is what makes
#     per-instance history writes safe by construction.
# And one question, for a named instance: may it run here at all, or has it
# moved to another runtime (docs/design/instance-migration.md)?
# Plain counter + set, no locks: every acquire/release runs synchronously on
# the single event loop (all handlers here are `async def`, so none are moved
# to a threadpool).

DEFAULT_MAX_CONCURRENT_RUNS = 4

_active_runs = 0
_busy_instances: set[str] = set()


class RunBusy(Exception):
    """Admission refused. `retry_after_s` sizes the Retry-After header."""

    def __init__(self, detail: str, retry_after_s: int = 15) -> None:
        super().__init__(detail)
        self.retry_after_s = retry_after_s


def _max_concurrent_runs() -> int:
    env = os.environ.get("MIRAGEN_MAX_CONCURRENT")
    if env:
        return int(env)
    if _profile is not None and _profile.limits is not None and _profile.limits.max_concurrent_runs:
        return _profile.limits.max_concurrent_runs
    return DEFAULT_MAX_CONCURRENT_RUNS


def _check_instance_name(instance: str) -> str:
    if not _INSTANCE_RE.fullmatch(instance):
        raise HTTPException(
            status_code=422,
            detail=f"invalid instance name '{instance}': must match {INSTANCE_NAME_PATTERN}",
        )
    return instance


def _acquire_run_slot(instance: str | None) -> Callable[[], None]:
    """Claim one run slot (and the instance's turn, when named). Returns an
    idempotent release callable; raises RunBusy when either bound is hit, and
    NotHere when the instance has moved away or is being moved.
    The busy-instance answer comes first — "this conversation is mid-turn"
    is more actionable than "the container is full" when both are true."""
    global _active_runs
    if instance is not None and instance in _busy_instances:
        raise RunBusy(
            f"instance '{instance}' already has a running turn — one turn per "
            "instance; retry after it finishes",
        )
    limit = _max_concurrent_runs()
    if _active_runs >= limit:
        raise RunBusy(
            f"container is at max_concurrent_runs ({_active_runs}/{limit}) — "
            "retry later or raise limits.max_concurrent_runs / MIRAGEN_MAX_CONCURRENT",
            retry_after_s=30,
        )
    leave = gate.enter(Volume(HISTORIES_DIR), instance) if instance is not None else None
    _active_runs += 1
    if instance is not None:
        _busy_instances.add(instance)
    released = False

    def release() -> None:
        nonlocal released
        global _active_runs
        if released:
            return
        released = True
        _active_runs -= 1
        if instance is not None:
            _busy_instances.discard(instance)
        if leave is not None:
            leave()

    return release


def _admit_or_429(instance: str | None) -> Callable[[], None]:
    try:
        return _acquire_run_slot(instance)
    except RunBusy as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_s)},
        ) from exc
    except NotHere as exc:
        raise _not_here_http(exc) from exc


def _not_here_http(exc: NotHere) -> HTTPException:
    """503: nothing ran, try again. 409: trying again changes nothing."""
    logger.warning(f"refused: {exc}")
    if exc.retry_after_s is None:
        return HTTPException(status_code=409, detail=exc.answer)
    return HTTPException(status_code=503, detail=exc.answer,
                         headers={"Retry-After": str(exc.retry_after_s)})


@contextmanager
def _at_home(instance: str) -> Iterator[None]:
    """For work on an instance that is no turn and takes no slot."""
    try:
        leave = gate.enter(Volume(HISTORIES_DIR), instance)
    except NotHere as exc:
        raise _not_here_http(exc) from exc
    try:
        yield
    finally:
        leave()


# ── Helpers ─────────────────────────────────────────────────────────────────────────────

def _stamp_prompt(prompt: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"[{ts}]\n{prompt}"


def _cap_history(messages: list) -> list:
    """Trim to the newest `history_max_messages` if the profile sets a cap (oldest dropped)."""
    cap = _profile.history_max_messages if _profile else None
    if cap is not None and len(messages) > cap:
        return messages[-cap:]
    return messages


def _history_file(instance: str) -> Path:
    return HISTORIES_DIR / f"{instance}.json"


def _history_sidecar(instance: str) -> Path:
    return HISTORIES_DIR / f"{instance}.runs.jsonl"


def _load_history_messages(instance: str) -> list:
    """Read + validate the instance's history; missing or unparsable = empty."""
    path = _history_file(instance)
    if not path.exists():
        return []
    try:
        return ModelMessagesTypeAdapter.validate_json(path.read_bytes())
    except Exception:
        logger.warning(f"Failed to parse {path.name}")
        return []


def _load_run_history(instance: str, run_id: str | None) -> list:
    """The history a run continues from, noted on its record: only a run that
    succeeds saves a history that shows it."""
    messages = _cap_history(_load_history_messages(instance))
    try:
        live = _live_runs.get(run_id) if run_id else None
        if live is not None and live.record is not None and _run_store is not None:
            live.record.loaded_history = LoadedHistory(
                messages_run_id=messages[-1].run_id if messages else None,
                message_count=len(messages))
            _run_store.save(live.record)
    except Exception:
        # Raised further, it would cost the run its conversation.
        logger.warning("Failed to note a run's history on its record", exc_info=True)
    return messages


def _save_history_messages(instance: str, messages: list, run_id: str | None) -> None:
    path = _history_file(instance)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The line first: after a crash in between, a line without messages is
    # harmless, and messages without a line belong to no known run.
    _append_history_sidecar(instance, run_id, messages)
    path.write_bytes(ModelMessagesTypeAdapter.dump_json(messages))


def _guidance_kwargs() -> dict:
    """build_agent's system_guidance, passed only when there is some."""
    return {"system_guidance": _speak_guidance} if _speak_guidance else {}


@contextmanager
def _bind_run_context(run_id: str | None, instance: str | None):
    """Run/instance context for a runtime tool called through the gateway
    (the same contextvars run_agent sets around a PydanticAI run)."""
    run_token = _current_run_id.set(run_id)
    instance_token = _current_instance.set(instance)
    try:
        yield
    finally:
        _current_run_id.reset(run_token)
        _current_instance.reset(instance_token)


def _model_ready() -> bool:
    """A base-tier harness is available for turns."""
    return _harness is not None or _agent is not None


def _model_harness() -> Harness:
    """The harness running this profile's base-tier turns.

    A dedicated harness (Grok Build, …) is long-lived and owns its own
    state. The PydanticAI harness is a thin wrapper around the startup
    agent, rebuilt on each call so it always sees the current `_agent`."""
    if _harness is not None:
        return _harness
    assert _agent is not None, "Agent not initialized"
    return PydanticAIHarness(
        _agent,
        _limits,
        build_run_agent=lambda secret_env, extra_instructions: build_agent(
            _profile,
            telemetry=_telemetry,
            secret_env=secret_env,
            extra_tools=_runtime_extra_tools(),
            extra_instructions=extra_instructions,
            **_guidance_kwargs(),
        ),
        load_history=_load_run_history,
        save_history=_save_history_messages,
    )


def _sidecar_entry(instance: str, run_id: str) -> dict | None:
    """
    The line the instance's sidecar got the last time `run_id` saved history,
    or None if that run never appears there. History only ever grows by
    appending, so its message_count is also the prefix length of the current
    history at save time.
    """
    sidecar = _history_sidecar(instance)
    if not sidecar.exists():
        return None
    found = None
    for line in sidecar.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("run_id") == run_id:
            found = entry
    return found


def _migrate_legacy_history() -> None:
    """Adopt the pre-instance singleton history as the `default` instance's
    files. One-shot and best-effort: an already-migrated (or absent) legacy
    file is a no-op, and a failure only warns — the run path treats
    unreadable history as empty either way."""
    try:
        target = _history_file(DEFAULT_INSTANCE)
        if not LEGACY_HISTORY_FILE.exists() or target.exists():
            return
        HISTORIES_DIR.mkdir(parents=True, exist_ok=True)
        leave = gate.enter(Volume(HISTORIES_DIR), DEFAULT_INSTANCE)  # it can have moved away
        try:
            shutil.move(str(LEGACY_HISTORY_FILE), str(target))
            if LEGACY_HISTORY_SIDECAR.exists():
                shutil.move(str(LEGACY_HISTORY_SIDECAR), str(_history_sidecar(DEFAULT_INSTANCE)))
        finally:
            leave()
        logger.info(
            f"Migrated {LEGACY_HISTORY_FILE} to {target} (the 'default' instance)"
        )
    except Exception:
        logger.warning("Failed to migrate legacy history.json", exc_info=True)


# ── Voice (docs/design/voice.md) ─────────────────────────────────────────────


def _audio_dir(run_id: str) -> Path:
    assert _run_store is not None
    return _run_store.root / run_id / "audio"


def _store_speech_audio(run_id: str | None, audio: SpeechAudio) -> str | None:
    """Write synthesized audio into the run's audio/ directory. None run (or
    no run store) = nowhere to keep it; the caller reports that honestly."""
    if run_id is None or _run_store is None:
        return None
    directory = _audio_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    ordinal = sum(1 for p in directory.iterdir() if p.is_file()) + 1
    path = directory / f"{ordinal:03d}.{audio.extension}"
    path.write_bytes(audio.data)
    return str(path)


def _resolve_and_store_audio(run_id: str | None, audio: SpeechAudio) -> str | None:
    """The /mcp/voice store callable: an explicit run_id wins; otherwise the
    single running run (the common one-agent-one-turn case, same resolution
    rule as ask_human). Ambiguous or none = not stored."""
    if _run_store is None:
        return None
    if run_id is None:
        running = _run_store.list(limit=100, status="running")
        if len(running) == 1:
            run_id = running[0].run_id
    if run_id is None:
        return None
    return _store_speech_audio(run_id, audio)


def _record_audio_artifacts(run_id: str | None) -> None:
    """Annotate a finished record with the audio files its run produced.
    Reads the record fresh from the store — never a stale in-memory copy,
    which a concurrent finish() would clobber. Best effort: the files on
    disk stay authoritative."""
    if run_id is None or _run_store is None:
        return
    try:
        directory = _audio_dir(run_id)
        if not directory.exists():
            return
        files = sorted(str(p) for p in directory.iterdir() if p.is_file())
        if not files:
            return
        record = _run_store.get(run_id)
        if record is not None:
            _run_store.annotate(record, audio_artifacts=files)
    except Exception:
        logger.warning("Failed to annotate audio artifacts", exc_info=True)


def _make_speak_tool(backend: "VoiceBackend") -> Callable:
    async def speak(text: str, voice: str | None = None) -> str:
        """Speak text aloud through this agent's configured voice provider.

        Args:
            text: What to say.
            voice: Provider-defined voice id; the profile's default when omitted.
        """
        audio = await backend.speak(text, voice=voice)
        if audio is None:
            return "Spoken."
        saved = _store_speech_audio(_current_run_id.get(), audio)
        if saved is not None:
            return f"Audio synthesized and stored at {saved}."
        return "Audio synthesized (no run to store it against; discarded)."

    return speak


def _voice_extra_tools() -> list[Callable] | None:
    """The runtime tools a `voice:` profile grants — what build_agent
    receives as extra_tools (both the startup agent and per-run rebuilds)."""
    return [_make_speak_tool(_voice)] if _voice is not None else None


def _build_memory_lifecycle(profile: AgentProfile) -> "MemoryLifecycle | None":
    """The lifespan's memory construction, including the §18.7 honesty
    gate: an unsupported REQUIRED hook mode is an explicit boot failure,
    never a silent wrapper downgrade. Model-tier boundary injection IS the
    native seam (miragen owns every turn); executor-tier native hooks land
    with the hook-bridge PR, so a profile demanding them today must refuse
    to start."""
    if profile.memory is None or profile.memory.backend == "bridge":
        return None  # the bridge backend is BridgeMemory, not a local lifecycle
    selector = None
    if profile.memory.recall.enabled:
        selector_model = (
            profile.memory.recall.model
            or profile.memory.extraction.model
            # A harness model (grok-build:…) is not a PydanticAI model the
            # selector could call: such profiles name memory.recall.model.
            or pydantic_ai_model(profile)
        )
        if selector_model:
            from miragen.memory.selection import build_model_selector

            selector = build_model_selector(selector_model)
    if profile.memory.backend == "ephemeral":
        from miragen.memory.ephemeral import provision_profile, shared_service

        service = shared_service()
        token = provision_profile(service, profile.name, profile.memory.scopes)
        client = MemoryClient(
            profile.memory,
            transport=service.transport(),
            base_url="http://ephemeral.local",
            token=token,
        )
        logger.warning(
            f"Agent '{profile.name}' uses backend: ephemeral — memory is "
            "IN-PROCESS and NON-DURABLE (dies with this process); dev/demo only"
        )
    else:
        client = MemoryClient(profile.memory)
    return MemoryLifecycle(
        profile.memory,
        profile.name,
        client,
        tools_available=True,
        selector=selector,
    )


def _runtime_extra_tools() -> list[Callable] | None:
    """Every runtime-granted tool for build_agent: voice's speak plus the
    memory surface (§18.8) when the profile enables them."""
    tools: list[Callable] = list(_voice_extra_tools() or [])
    if _memory is not None:
        tools.extend(
            build_memory_tools(_memory, _current_run_id.get, _current_instance.get)
        )
    if _scheduling is not None:
        tools.extend(
            build_scheduling_tools(_scheduling, _current_run_id.get, _current_instance.get)
        )
    return tools or None


# ── Agent runner ──────────────────────────────────────────────────────────────────

def _append_history_sidecar(instance: str, run_id: str | None, messages: list) -> None:
    """Correlate a history save with the run that produced it (best effort —
    a failed sidecar write logs a warning, never fails the run)."""
    try:
        line = json.dumps({
            "run_id": run_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "message_count": len(messages),
            # The run_id PydanticAI put on this turn's messages; the last one
            # is always the turn's own. Counts move when old messages are
            # dropped, this does not.
            "messages_run_id": messages[-1].run_id if messages else None,
        })
        sidecar = _history_sidecar(instance)
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with open(sidecar, "ab+") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # a line that a crash cut short
                    line = "\n" + line
            f.write((line + "\n").encode())
    except Exception:
        logger.warning("Failed to append history sidecar entry")


def _mirarun_refs(record: RunRecord | None) -> dict[str, str] | None:
    """The run's MiraRun ids (execution-refs/v1), as its provenance holds
    them — so a resumed or retried turn gets the same ones."""
    provenance = record.provenance if record is not None else None
    refs = getattr(provenance, "mirarun", None) if provenance is not None else None
    if isinstance(provenance, dict):
        refs = provenance.get("mirarun")
    return refs if isinstance(refs, dict) and refs else None


# ── Live runs: what a stop request acts on (miragen/run_control.py) ──────────

_live_runs: dict[str, LiveRun] = {}


def _start_run(**fields) -> RunRecord:
    """Persist a new run, with the profile it starts with, and make it
    stoppable from that moment on."""
    record = _run_store.start(
        model=budget_model(_profile),
        profile_canonical_sha256=_profile.canonical_sha256, **fields)
    _live_runs[record.run_id] = LiveRun(record, _run_store.save)
    return record


def _live_run(record: RunRecord | None) -> LiveRun:
    """The run's handle; a run without a record has one nobody can reach."""
    if record is None:
        return LiveRun(None)
    save = _run_store.save if _run_store is not None else lambda _record: None
    return _live_runs.setdefault(record.run_id, LiveRun(record, save))


SHUTDOWN_WAIT_S = 10.0


async def _shut_down_runs() -> None:
    """Give the runs being stopped a last chance to end properly. One that
    has not by then is cancelled with everything else: its record stays
    `running`, and the next start calls it `interrupted`."""
    ending = [asyncio.create_task(live.finished.wait())
              for live in _live_runs.values() if live.cut]
    if ending:
        _, late = await asyncio.wait(ending, timeout=SHUTDOWN_WAIT_S)
        for task in late:
            task.cancel()
        if late:
            logger.warning("shutting down with %d run(s) still being stopped", len(late))
    procs.shutting_down = True


def _retire_run(run_id: str) -> None:
    live = _live_runs.pop(run_id, None)
    if live is not None:
        live.finished.set()


def _finish_run(record: RunRecord, **outcome) -> None:
    """Write the run's one ending."""
    _run_store.finish(record, **outcome)
    _retire_run(record.run_id)


def _cut_run(run_id: str) -> None:
    """Stop what acts for a run outside its turn's own task: tool calls
    being served and approvals it queued, now and from now on."""
    gateway = getattr(_harness, "gateway", None)
    if gateway is not None:
        gateway.cut_run(run_id)
    get_broker().withdraw_run(run_id)


@contextmanager
def _logging_errors(run_id: str | None) -> Iterator[None]:
    """For a step of ending a failed run: an error in it is logged, and
    neither stops the other steps nor hides why the run failed."""
    try:
        yield
    except Exception:
        logger.error("could not write down all of how run %s ended", run_id, exc_info=True)


async def _record_unfinished(
    record: RunRecord, live: LiveRun, *, ending: dict[str, str], outcome: str,
    output: str | None, step: Callable[[], AbstractContextManager] = nullcontext, **finish: Any,
) -> str | None:
    """End a run that has no result, keeping what it had done as far as its
    harness knows: output, usage and tool calls. What the harness does not say
    stays unknown (None), never 0. `outcome` is the memory's word for the
    ending. Each step is done inside `step()`. Returns the output kept."""
    partial = live.turn.partial.result if live.turn is not None else None
    calls = partial.tool_calls if partial is not None else []
    output = output or (partial.output if partial is not None else None) or None
    usage = partial.usage if partial is not None else None
    if _run_store is not None:
        with step():
            _finish_run(
                record, **ending, output=output, usage=usage, tool_calls=calls,
                tool_call_count=len(calls) if partial is not None else None,
                tool_call_failures=(sum(1 for c in calls if not c.ok)
                                    if partial is not None else None),
                **finish,
            )
            # The last event says what the record says. A stop asked for too
            # late to cut the turn has not ended it.
            _write_model_run_events(record.run_id, tool_calls=calls, usage=usage, output=output,
                                    error=ending["error"],
                                    cancelled=ending["status"] == STOPPED_STATUS)
            _record_audio_artifacts(record.run_id)
    if _memory is not None:
        with step():
            await _memory.finish_turn(
                instance=record.instance, run_id=record.run_id, trigger=record.trigger,
                status=outcome, error=ending["error"],
                # A failure is remembered as its error.
                summary=output if outcome != "failed" else None,
            )
    return output


async def _record_failed(
    record: RunRecord | None, live: LiveRun, exc: Exception, *,
    instance: str | None, output: str | None = None,
) -> None:
    """End a run that ended with an error. Raises none of its own: the caller
    raises `exc`."""
    run_id = record.run_id if record is not None else None
    if record is not None:
        output = await _record_unfinished(
            record, live, outcome="failed", output=output,
            step=lambda: _logging_errors(run_id),
            ending={"status": "failed", "error": str(exc),
                    "exit_reason": getattr(exc, "exit_reason", None) or EXIT_ERROR},
            timings=getattr(exc, "timings", None),
            session_rotated=getattr(exc, "session_rotated", None))
    if _bridge_memory is not None:
        with _logging_errors(run_id):
            await _bridge_memory.finish(instance=instance, run_id=run_id,
                                        output=output, status="failed")


async def _record_cut(
    record: RunRecord | None, live: LiveRun, *, output: str | None = None,
    timings: dict | None = None,
) -> None:
    """End a run that was cut short, keeping what it had done. Called once
    the turn's task is over, so its child process is too; its tool calls are
    waited for here."""
    if record is None:
        return
    gateway = getattr(_harness, "gateway", None)
    if gateway is not None:
        await gateway.drained(record.run_id)
    if record.still_alive:
        # Only when shutting down cut the wait short: it has not stopped.
        return
    if live.requested:
        ending = {"status": STOPPED_STATUS, "exit_reason": STOPPED_EXIT_REASON,
                  "error": STOPPED_ERROR}
    else:
        ending = {"status": "interrupted", "exit_reason": "client_disconnected",
                  "error": "the client this run was streaming to went away"}
    status = "cancelled" if live.requested else "interrupted"
    output = await _record_unfinished(record, live, ending=ending, outcome=status,
                                      output=output, timings=timings)
    if _bridge_memory is not None:
        await _bridge_memory.finish(instance=record.instance, run_id=record.run_id,
                                    output=output, status=status)


async def _memory_context(
    *, instance: str | None, run_id: str | None, trigger: str, prompt: str,
) -> str | None:
    """The run boundary's memory packet, if this agent has a memory."""
    if _memory is not None:
        packet = await _memory.prepare_context(
            instance=instance, run_id=run_id, trigger=trigger, prompt_hint=prompt)
        return packet.text
    if _bridge_memory is not None:
        return await _bridge_memory.prepare(instance=instance, run_id=run_id, prompt=prompt)
    return None


async def run_agent(
    prompt: str,
    use_history: bool = False,
    record: RunRecord | None = None,
    repositories: list | None = None,
    mcp_secret_env: dict[str, str] | None = None,
    instance: str | None = None,
    effort: Effort | None = None,
) -> str:
    """
    Core agent execution. Called by cron/interval/startup and HTTP triggers.

    If `record` is given (from _run_store.start()), the run's outcome — success
    with usage/tool-calls, or failure with the error — is written back to it via
    _run_store.finish() before returning (or before the exception propagates).

    `instance` names the state scope a history-using run converses with
    (instances/v1); callers that set use_history without an instance get
    `default`. Admission (the per-instance mutex, the container cap) is the
    CALLER's job — this function assumes its slot is already held.

    `mcp_secret_env` is this launch's ephemeral MCP bearer-token values, keyed
    by the declared secret's environment_variable name — never persisted.
    `repositories` is not supported by the model tier (no workspace checkout).

    Raises RunCancelled when the run was stopped on request; the record then
    holds that ending and what the run had done.
    """
    assert _model_ready(), "Agent not initialized"

    # Same rule as use_history above, in the other direction. Workspace
    # checkout is executor-tier machinery that the model tier does not have
    # yet, so accepting a plan nothing acts on would produce a run that looks
    # successful while the agent never saw the code.
    if repositories:
        raise ValueError(
            "model-tier runs do not support repositories — miragen owns "
            "the loop and prepares no workspace checkout"
        )

    # Per-run MCP credentials, on the other hand, ARE carried: capabilities
    # are constructed in build_agent, so a launch supplying ephemeral token
    # values gets its own agent rather than the one built at startup with the
    # deployment-level environment baked in. The startup agent is reused
    # whenever a run supplies none, which is the common case.
    # Memory boundary (§17.3): restore working state + guidance and carry
    # it as per-run extra_instructions — transient by construction (it is
    # regenerated each run, never saved into history). Memory failures
    # degrade explicitly; they never fail the run.
    live = _live_run(record)
    try:
        return await _run_live(
            live, prompt, use_history=use_history, record=record,
            mcp_secret_env=mcp_secret_env, instance=instance, effort=effort)
    finally:
        # However it ended (its own ending is written by then, unless the
        # process is shutting down), nothing of it runs any more.
        if record is not None:
            _retire_run(record.run_id)


async def _run_live(
    live: LiveRun,
    prompt: str,
    *,
    use_history: bool,
    record: RunRecord | None,
    mcp_secret_env: dict[str, str] | None,
    instance: str | None,
    effort: Effort | None,
) -> str:
    """run_agent's turn, stoppable at every step."""
    try:
        memory_text = await live.step(_memory_context(
            instance=instance,
            run_id=record.run_id if record is not None else None,
            trigger=record.trigger if record is not None else "direct",
            prompt=prompt,
        ))
    except RunCancelled:
        await _record_cut(record, live)
        raise
    except Exception as e:
        await _record_failed(record, live, e, instance=instance)
        raise

    history_instance = instance or DEFAULT_INSTANCE
    turn = HarnessTurn(
        prompt=prompt,
        instance=history_instance,
        use_history=use_history,
        run_id=record.run_id if record is not None else None,
        secret_env=mcp_secret_env or None,
        extra_instructions=memory_text,
        mirarun=_mirarun_refs(record),
        effort=effort,
    )
    live.turn = turn
    harness = _model_harness()

    run_ctx = (
        _telemetry.run_span(
            "agent run",
            run_id=record.run_id if record is not None else uuid.uuid4().hex,
            trigger=record.trigger if record is not None else None,
            tier="model",
        )
        if _telemetry is not None
        else nullcontext()
    )
    run_id_token = _current_run_id.set(record.run_id if record is not None else None)
    instance_token = _current_instance.set(instance)
    try:
        with run_ctx as run_span:
            result = await live.step(harness.run(turn))
            if run_span is not None and result.usage is not None:
                if result.usage.input_tokens:
                    run_span.set_attribute("gen_ai.usage.input_tokens", result.usage.input_tokens)
                if result.usage.output_tokens:
                    run_span.set_attribute("gen_ai.usage.output_tokens", result.usage.output_tokens)
                if result.usage.cached_input_tokens is not None:
                    run_span.set_attribute("gen_ai.usage.cached_input_tokens",
                                           result.usage.cached_input_tokens)
                if result.usage.cache_write_tokens is not None:
                    run_span.set_attribute("gen_ai.usage.cache_creation.input_tokens",
                                           result.usage.cache_write_tokens)
    except RunCancelled as e:
        await _record_cut(record, live, timings=e.timings)
        raise
    except Exception as e:
        await _record_failed(record, live, e, instance=instance)
        raise
    finally:
        _current_run_id.reset(run_id_token)
        _current_instance.reset(instance_token)

    output = result.output

    if record is not None and _run_store is not None:
        usage, tool_calls = result.usage, result.tool_calls
        _finish_run(
            record,
            status="succeeded",
            output=output,
            usage=usage,
            tool_calls=tool_calls,
            # Aggregates derived from the same trace, so both tiers report
            # them — a consumer of tool_call_count no longer needs to know
            # which backend ran the agent.
            tool_call_count=len(tool_calls),
            tool_call_failures=sum(1 for c in tool_calls if not c.ok),
            timings=getattr(result, "timings", None),
            session_rotated=getattr(result, "session_rotated", None),
        )
        _write_model_run_events(record.run_id, tool_calls=tool_calls, usage=usage, output=output)
        _record_audio_artifacts(record.run_id)
        if _memory is not None:
            await _memory.finish_turn(
                instance=instance, run_id=record.run_id, trigger=record.trigger,
                status="succeeded", summary=output,
            )
    if _bridge_memory is not None:
        await _bridge_memory.finish(instance=instance, run_id=record.run_id if record else None,
                                    output=output, status="succeeded")

    return output


def _write_model_run_events(run_id: str, **kw) -> None:
    """Model-tier half of the unified event log: one post-hoc turn write into
    the same stream the executor tier appends live. Best effort — the run
    record stays authoritative; a failed event write never fails the run."""
    if _run_store is None:
        return
    try:
        run_events.write_model_turn_events(
            run_events.events_path(_run_store.root, run_id), **kw
        )
    except Exception:
        logger.warning("Failed to write model-tier run events", exc_info=True)


def _append_run_event(run_id: str, event: dict) -> None:
    """Best effort, like _write_model_run_events."""
    try:
        run_events.append_event(run_events.events_path(_run_store.root, run_id), event)
    except Exception:
        logger.warning("Failed to write a run event", exc_info=True)


def _connect_run_events(harness: Any) -> None:
    """Let a harness that reports events of its own add them to the run's stream."""
    if hasattr(harness, "on_run_event"):
        harness.on_run_event = _append_run_event


def _daily_budget() -> tuple[int, int, int] | None:
    """(spent, held, limit) today (UTC) if profile.limits.tokens_per_day is configured, else None.

    `held` is a reservation for runs still `running`, on top of the usage
    already recorded by `finish()` — otherwise concurrent run requests issued
    before any of them complete each see the same total and all pass. See
    reserved_tokens_in_flight and miragen#58."""
    if _profile is None or _profile.limits is None or _profile.limits.tokens_per_day is None:
        return None
    if _run_store is None:
        return None
    midnight_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    limit = _profile.limits.tokens_per_day
    model = budget_model(_profile)
    spent = tokens_used_since(_run_store, midnight_utc, model)
    held = reserved_tokens_in_flight(
        _run_store, midnight_utc, _profile.limits.tokens_per_run, limit - spent, model)
    return spent, held, limit


async def _notify_budget_exceeded(why: str) -> None:
    """Dispatch through on_complete.notify only — this isn't a run output, just a heads-up."""
    if not _profile or not _profile.on_complete or not _profile.on_complete.notify:
        return
    handlers = registered_handlers()
    handler = handlers.get(_profile.on_complete.notify)
    if handler is not None:
        await handler(_profile.name, f"[{_profile.name}] scheduled run skipped: {why}.")


class SkippedRun(Enum):
    """Why a scheduled run was not started."""

    OVER_BUDGET = "daily budget spent"
    BUDGET_HELD = "daily budget held for running runs"
    BUSY = "instance busy or no free run slot"
    NOT_HERE = "instance may not run here"


async def run_agent_scheduled(
    prompt: str,
    *,
    trigger: str = "cron",
    provenance: RunProvenance | None = None,
    stamp: bool = True,
    instance: str | None = None,
    notify_held: bool = True,
) -> SkippedRun | None:
    """Scheduler-triggered run (cron, interval, startup, or a managed
    binding). Handles on_complete side effects — for managed fires too, by
    decision: uniform with profile fires. The daily budget applies to every
    trigger source; `stamp=False` (managed fires) keeps completed prompts
    verbatim.

    `instance` (a trigger's / binding's opt-in) makes the fire a turn of that
    named instance — serialized on it, and conversing with its history on the
    model tier. Admission overflow skips the fire with a warning, exactly like
    a budget-exceeded skip: the next fire will try again.

    Returns why the run was skipped, or None when it was started, however it
    ended. `notify_held=False`: that running runs hold the budget was already
    reported today."""
    assert _profile is not None
    logger.info(f"[{_profile.name}] scheduled run triggered ({trigger})")

    budget = _daily_budget()
    if budget is not None and budget[0] + budget[1] >= budget[2]:
        spent, held, limit = budget
        only_held = spent < limit
        why = (
            f"the daily token budget is held for running runs ({spent} spent and "
            f"{held} held, of {limit}); a later try can start once they have ended"
            if only_held
            else f"daily token budget exceeded ({spent + held}/{limit})"
        )
        logger.warning(f"[{_profile.name}] {why} — skipping scheduled run")
        if _profile.limits.on_exceeded == "notify" and (notify_held or not only_held):
            try:
                await _notify_budget_exceeded(why)
            except Exception as e:
                logger.error(f"[{_profile.name}] budget-exceeded notify failed: {e}", exc_info=True)
        return SkippedRun.BUDGET_HELD if only_held else SkippedRun.OVER_BUDGET

    try:
        release = _acquire_run_slot(instance)
    except (RunBusy, NotHere) as e:
        logger.warning(f"[{_profile.name}] scheduled run skipped: {e}")
        return SkippedRun.NOT_HERE if isinstance(e, NotHere) else SkippedRun.BUSY

    if stamp and _profile.inject_timestamp:
        prompt = _stamp_prompt(prompt)

    # A named instance's fires are a conversation on the model tier; the
    # executor tier has no history mechanism (the thread is the state), so
    # there the name only scopes serialization and run records.
    use_history = instance is not None

    record = (
        _start_run(
            agent_name=_profile.name,
            trigger=trigger,
            prompt=prompt,
            use_history=use_history,
            instance=instance,
            provenance=provenance,
        )
        if _run_store is not None
        else None
    )

    try:
        output = await run_agent(prompt, use_history=use_history, record=record, instance=instance)
        logger.info(f"[{_profile.name}] scheduled run complete")
    except RunCancelled:
        logger.info(f"[{_profile.name}] scheduled run stopped on request")
        return None
    except Exception as e:
        logger.error(f"[{_profile.name}] scheduled run failed: {e}", exc_info=True)
        return None
    finally:
        release()

    if record is not None and _run_store is not None:
        # Executor-tier suspended runs (budget) return normally from
        # run_agent instead of raising, so a status check is the only way
        # to tell "truly done" from "one resumable turn completed" — an
        # unconditional on_complete would fire notifications/webhooks as if
        # a still-unfinished autonomous job had succeeded.
        final = _run_store.get(record.run_id)
        if final is not None and final.status != "succeeded":
            logger.info(
                f"[{_profile.name}] scheduled run ended in status '{final.status}', "
                "not 'succeeded' — skipping on_complete"
            )
            return None

    try:
        await _handle_on_complete(output, run_id=record.run_id if record else None)
    except Exception as e:
        logger.error(f"[{_profile.name}] on_complete failed: {e}", exc_info=True)
    return None


# Alias — kept so existing imports of `run_agent_cron` (e.g. in tests) don't break.
run_agent_cron = run_agent_scheduled


# ── Managed schedules (issue #33 Phase F) ────────────────────────────────────
#
# API-owned schedule bindings, reconciled by a control plane. Distinct
# APScheduler job namespace (managed:<name>) so profile-trigger jobs can
# never collide. Design record: docs/design/managed-schedules.md.


# A one-shot whose run is skipped is put off: no later fire makes up for it.
ONE_SHOT_RETRY = timedelta(minutes=5)  # on average; a run in the way ends by itself
ONE_SHOT_RESET_SPREAD_S = 300  # so that not every agent starts at 00:00 sharp
ONE_SHOT_GIVES_UP = timedelta(days=7)  # after the first try

# (name, booked time) of the one-shots being fired. A change through the API
# books the job anew, but the same wake-up must not start twice.
_firing: set[tuple[str, datetime]] = set()


def _managed_job_id(name: str) -> str:
    return f"managed:{name}"


def _booked_for(spec: ScheduleSpec) -> datetime:
    """A one-shot's own time; one without a zone is UTC."""
    return spec.at if spec.at.tzinfo else spec.at.replace(tzinfo=timezone.utc)


def _apscheduler_trigger(spec: ScheduleSpec):
    if spec.cron is not None:
        # Managed cron is UTC by contract — timezone rendering is the
        # control plane's problem, not a per-binding knob.
        return CronTrigger.from_crontab(spec.cron, timezone=timezone.utc)
    if spec.at is not None:
        # One-shot: a past `at` fires promptly rather than being silently
        # dropped by a misfire window.
        floor = datetime.now(timezone.utc) + timedelta(seconds=2)
        return DateTrigger(run_date=max(_booked_for(spec), floor))
    return APIntervalTrigger(seconds=spec.every_s)


async def _run_managed_schedule(
    name: str, first_try: datetime | None = None, told_on: date | None = None,
) -> None:
    """One fire of a managed binding. Reads the binding fresh so a
    just-disabled or just-deleted binding never fires stale.

    For a one-shot that was put off: when it was first tried, and the day
    its owner was last told that running runs hold the budget."""
    if _schedule_store is None:
        return
    binding = _schedule_store.get(name)
    if binding is None or not binding.fires_here:
        # Includes a binding handed to the control plane since this job was
        # scheduled: firing it here too would launch the same fire twice.
        return
    prov = binding.provenance.model_dump() if binding.provenance is not None else {}
    prov["schedule_name"] = name
    prov["fired_at"] = datetime.now(timezone.utc).isoformat()
    if binding.metadata:
        prov["schedule_metadata"] = dict(binding.metadata)
    if binding.schedule.one_shot:
        # Next to fired_at, this shows a wake-up that came late.
        booked_for = _booked_for(binding.schedule)
        prov["scheduled_for"] = booked_for.isoformat()
        wakeup = (name, booked_for)
        if wakeup in _firing:
            return
        _firing.add(wakeup)
    today = datetime.now(timezone.utc).date()
    try:
        skipped = await run_agent_scheduled(
            binding.prompt,
            trigger="managed",
            provenance=RunProvenance.model_validate(prov),
            stamp=False,  # completed prompt, dispatched verbatim
            instance=binding.instance,
            notify_held=told_on != today,
        )
    finally:
        if binding.schedule.one_shot:
            _firing.discard(wakeup)
    if not binding.schedule.one_shot:
        return
    current = _schedule_store.get(name)
    if (
        current is None
        or not current.schedule.one_shot
        or _booked_for(current.schedule) != booked_for
    ):
        # Cancelled, or booked again under its name for another time: that
        # is another wake-up, with a job of its own.
        return
    if isinstance(skipped, SkippedRun):
        if current.fires_here:
            if skipped is SkippedRun.BUDGET_HELD:
                told_on = today
            _put_off_one_shot(current, skipped, first_try, told_on)
    else:
        # Fired once: the binding removes itself, mirroring the tool
        # contract ("fires once, then deletes"). Best-effort — a crash
        # between fire and delete re-fires promptly on restart, which the
        # run-side idempotency (instance serialization, memory keys)
        # tolerates better than a silently-lost wakeup.
        try:
            _schedule_store.delete(name)
        except KeyError:
            pass
        _drop_managed_job(name)


def _next_try(skipped: SkippedRun, now: datetime) -> datetime:
    """When a skipped one-shot is worth trying again."""
    if skipped is SkippedRun.OVER_BUDGET:
        spent, _held, limit = _daily_budget()  # asked again: a new day may have begun since
        if spent >= limit:
            today = now.replace(hour=0, minute=0, second=0, microsecond=0)
            return today + timedelta(days=1, seconds=random.uniform(0, ONE_SHOT_RESET_SPREAD_S))
    # A run is in the way. Spread, or every try could meet the same point of
    # a recurring run.
    return now + ONE_SHOT_RETRY * random.uniform(0.5, 1.5)


def _put_off_one_shot(
    binding: ScheduleBinding, skipped: SkippedRun, first_try: datetime | None,
    told_on: date | None,
) -> None:
    """Try a skipped one-shot again later. Only its job moves: the file keeps
    the time it was booked for, so after a restart it is tried at once."""
    now = datetime.now(timezone.utc)
    again = _next_try(skipped, now)
    # Not counted from the booked time: after a long stop every wake-up is
    # overdue, and all but the first may find the agent busy.
    first_try = first_try or now
    if again > first_try + ONE_SHOT_GIVES_UP:
        logger.error(
            f"wake-up '{binding.name}' was due {_booked_for(binding.schedule).isoformat()} and "
            f"its run could still not start ({skipped.value}) — giving up; the binding is "
            "kept, disabled"
        )
        _schedule_store.save(
            binding.model_copy(update={"enabled": False, "version": binding.version + 1})
        )
        _drop_managed_job(binding.name)
        return
    logger.warning(
        f"wake-up '{binding.name}' put off to {again.isoformat()} ({skipped.value})"
    )
    _add_managed_job(binding, DateTrigger(run_date=again), first_try=first_try, told_on=told_on)


def _add_managed_job(binding: ScheduleBinding, trigger, **put_off) -> None:
    options = {}
    if binding.schedule.one_shot:
        # By default the scheduler drops a fire that is a second late, or that
        # comes while an earlier run under the same name is still going.
        options = {"misfire_grace_time": None, "max_instances": 100}
    _scheduler.add_job(
        _run_managed_schedule,
        trigger,
        args=[binding.name],
        kwargs=put_off,
        id=_managed_job_id(binding.name),
        replace_existing=True,
        **options,
    )


def _reconcile_managed_job(binding: ScheduleBinding) -> None:
    """Make the scheduler match one binding: enabled → (re)registered job,
    disabled or externally fired → no job. Raises on scheduler failure
    (callers roll back)."""
    if binding.fires_here:
        _add_managed_job(binding, _apscheduler_trigger(binding.schedule))
    else:
        _drop_managed_job(binding.name)


def _drop_managed_job(name: str) -> None:
    if _scheduler.get_job(_managed_job_id(name)) is not None:
        _scheduler.remove_job(_managed_job_id(name))


def _register_managed_schedules() -> int:
    """Startup reconciliation: register every enabled binding from disk.
    Unparsable files were already skipped (loudly) by the store."""
    if _schedule_store is None:
        return 0
    if _profile is not None and _profile.mode == "interactive":
        # The live PUT /schedules path rejects interactive agents, but a stale
        # schedules volume could still carry bindings from a prior deployment.
        # Honor the mode contract on startup too: an interactive agent must not
        # self-activate. Bindings are left on disk (not deleted), just not run.
        pending = [b.name for b in _schedule_store.list() if b.fires_here]
        if pending:
            logger.warning(
                f"[{_profile.name}] mode is interactive — not registering "
                f"{len(pending)} managed schedule binding(s): {pending}. "
                "Redeploy as hybrid to run them."
            )
        return 0
    count = 0
    for binding in _schedule_store.list():
        try:
            _reconcile_managed_job(binding)
            count += binding.fires_here
        except Exception as e:
            logger.error(f"failed to register managed schedule '{binding.name}': {e}", exc_info=True)
    return count


def _next_fire_at(name: str) -> str | None:
    job = _scheduler.get_job(_managed_job_id(name))
    next_run = getattr(job, "next_run_time", None) if job is not None else None
    return next_run.isoformat() if next_run else None


def _assert_on_complete_handlers_registered(profile) -> None:
    """Refuse to start when on_complete names a handler nobody registered.

    Dispatch below is `if oc.notify and oc.notify in handlers` — a name that
    was never registered is skipped in silence. miragen ships no handlers of
    its own, so `notify: telegram` in a profile whose tools.py never calls
    `@register_handler("telegram")` produces no notification, no warning and no
    error, while the run itself succeeds. "Delivered" and "silently dropped"
    then look identical from every angle an operator can see, and an autonomous
    agent's entire output path can be dead for weeks.

    A named handler that does not exist is a configuration error, so it fails
    here the way `_inject_tools` already fails on unknown tool names.

    This lives in the lifespan rather than in `load_profile` on purpose: the
    daemon's `validate_profile_text` validates YAML without ever importing an
    agent's tools.py, so a check there would reject every profile carrying an
    on_complete block. By the time this runs, `_import_tools` has executed
    (cli.run imports tools before starting uvicorn) and the registry is
    populated.
    """
    if not profile.on_complete:
        return

    handlers = registered_handlers()
    missing = [
        (field, name)
        for field, name in (
            ("log_to", profile.on_complete.log_to),
            ("notify", profile.on_complete.notify),
        )
        if name and name not in handlers
    ]
    if missing:
        described = ", ".join(f"{field}: '{name}'" for field, name in missing)
        raise ValueError(
            f"Agent '{profile.name}' on_complete references unregistered "
            f"handler(s) — {described}. Registered: {sorted(handlers) or 'none'}. "
            "Register it in the agent's tools.py with @register_handler, or "
            "remove it from the profile; leaving it configured would silently "
            "deliver nothing."
        )


async def _handle_on_complete(output: str, run_id: str | None = None) -> None:
    """Dispatch on_complete side effects after an autonomous run."""
    if not _profile or not _profile.on_complete:
        return

    oc = _profile.on_complete
    handlers = registered_handlers()

    if oc.log_to and oc.log_to in handlers:
        await handlers[oc.log_to](_profile.name, output)
        logger.info(f"[{_profile.name}] logged output via '{oc.log_to}'")

    if oc.notify and oc.notify in handlers:
        await handlers[oc.notify](_profile.name, output)
        logger.info(f"[{_profile.name}] notified via '{oc.notify}'")

    if oc.post_to:
        async with httpx.AsyncClient() as client:
            resp = await client.post(str(oc.post_to), json={"output": output})
            resp.raise_for_status()
            logger.info(f"[{_profile.name}] posted output to {oc.post_to}")

    if oc.speak and _voice is not None:
        audio = await _voice.speak(output)
        if audio is not None:
            saved = _store_speech_audio(run_id, audio)
            _record_audio_artifacts(run_id)
            logger.info(
                f"[{_profile.name}] output synthesized to "
                f"{saved or 'nowhere (no run to store against)'}"
            )
        else:
            logger.info(f"[{_profile.name}] output spoken")


# ── Secrets loader ───────────────────────────────────────────────────────────────────

def _load_file_secrets() -> None:
    """
    Resolve *_FILE env vars into their plain counterparts.

    Example: ANTHROPIC_API_KEY_FILE=/run/secrets/anthropic_key
             → os.environ["ANTHROPIC_API_KEY"] = <file contents>

    The _FILE var is removed so it is not visible to the agent process going
    forward. Standard path variables (SSL_CERT_FILE, …) and files too large
    to be a secret are left alone; see miragen.file_secrets.
    """
    load_file_secrets()


# ── Lifespan ────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _profile, _agent, _limits, _harness, _gateway, _inbox, _bridge_memory, _speak_guidance, _run_store, _schedule_store, \
        _telemetry, _voice, _memory, _scheduling
    procs.shutting_down = False

    _load_file_secrets()

    profile_path = os.environ.get("AGENT_PROFILE", "agent.yaml")
    logger.info(f"Loading agent profile: {profile_path}")

    _profile = load_profile(profile_path)

    _telemetry = telemetry_from_env(_profile)
    if _telemetry is not None:
        logger.info("OTLP telemetry enabled")

    # Before anything can run: what a move left behind that was cut short.
    handover.recover(Volume(HISTORIES_DIR))

    # asyncio.to_thread in a tool: a stopped run waits for it (harness/threads.py).
    asyncio.get_running_loop().set_default_executor(TrackedPool(thread_name_prefix="miragen"))

    _migrate_legacy_history()

    _run_store = RunStore(retention=run_retention_from_env())
    interrupted = _run_store.sweep_interrupted()
    if interrupted:
        logger.warning(f"Marked {interrupted} stale 'running' record(s) as interrupted")

    # Model rates weight cache tokens in budgets (miragen/model_rates.py).
    # A subdirectory: the runs root itself holds only run records.
    rates_source = model_rates.source_from_env(os.environ, _run_store.root / "model-rates")
    model_rates.configure(rates_source)
    if isinstance(rates_source, model_rates.HttpRatesSource):
        # With no copy on disk, one bounded synchronous fetch (off the loop)
        # so the first budget check already has rates.
        await asyncio.to_thread(rates_source.start)
        logger.info(f"Model rates from {rates_source.url}, refreshed every {rates_source.refresh_s:.0f}s")
    elif rates_source is not None:
        logger.info(f"Model rates from {os.environ.get(model_rates.PATH_ENV)}")
    else:
        logger.info("No model rates source configured: budgets count as before rates "
                    "(cache reads left out, cache writes 1:1)")

    # The schedule store exists before the agent is built: the scheduling
    # tools close over it (and managed-schedule registration reuses it
    # further down, unchanged).
    _schedule_store = ScheduleStore()
    if _profile.mode != "interactive" and _profile.runtime_tools.schedule:
        _scheduling = SchedulingBackend(
            _schedule_store, _reconcile_managed_job, _drop_managed_job, _next_fire_at
        )
        logger.info("Runtime tools enabled: scheduling")
    else:
        _scheduling = None

    # Built before the agent: the memory tools close over the lifecycle.
    _memory = _build_memory_lifecycle(_profile)
    if _profile.memory is not None and _profile.memory.backend == "bridge":
        from miragen.memory.bridge import BridgeMemory

        _bridge_memory = BridgeMemory.from_env(_profile.memory, _profile.name, dict(os.environ))
        logger.info(f"Memory through the session plane at {_bridge_memory.base_url} "
                    f"(project {_profile.memory.project})")
    if _memory is not None:
        logger.info(f"Memory enabled (backend: {_profile.memory.backend})")

    # Built before the agent: the model tier's speak tool closes over it.
    _voice = (
        build_voice_backend(_profile.voice, _profile.name)
        if _profile.voice is not None
        else None
    )
    _speak_guidance = (
        load_speak_guidance(_profile.voice, profile_path) if _profile.voice is not None else None
    )
    if _voice is not None:
        logger.info(f"Voice enabled (provider: {_profile.voice.provider})")

    if profile_harness(_profile) != PYDANTIC_AI:
        _harness, _gateway = build_model_harness(
            _profile,
            runs_root=_run_store.root,
            runtime_tools=_runtime_extra_tools(),
            registered_tools=registered_tools(),
            bind_context=_bind_run_context,
            system_guidance=_speak_guidance,
            session_key_for=_bridge_memory.session_key if _bridge_memory is not None else None,
        )
        _connect_run_events(_harness)
        _gateway_mount.inner = _gateway.asgi
        if _profile.watch:
            from miragen.watch import Inbox
            _inbox = Inbox(_profile.watch, _gateway.read_tool, _run_store.root / "inbox.json")
            logger.info("Inbox watching %s", ", ".join(s.name for s in _profile.watch))
        if _bridge_memory is not None and hasattr(_harness, "session_info"):
            # Rotated sessions are separate plane sessions; compactions and
            # rotations reach the plane as compacting / closed.
            harness = _harness
            _bridge_memory.session_seq = lambda name: (harness.session_info(name) or {}).get("seq", 1)
            harness.on_lifecycle = _bridge_memory.lifecycle
        logger.info(
            f"Agent '{_profile.name}' built in {_profile.mode} mode (harness: {_harness.name})"
        )
    else:
        _agent, _limits = build_agent(
            _profile, telemetry=_telemetry, extra_tools=_runtime_extra_tools(),
            **_guidance_kwargs(),
        )
        logger.info(f"Agent '{_profile.name}' built in {_profile.mode} mode")

    _assert_on_complete_handlers_registered(_profile)

    # Register self-activating triggers (cron, interval, startup)
    interval_i = 0
    startup_i = 0
    for trigger in _profile.triggers:
        if isinstance(trigger, ProfileCronTrigger):
            prompt = trigger.default_prompt or "Run."
            _scheduler.add_job(
                run_agent_scheduled,
                # UTC by contract, like managed schedules above: the scheduler
                # has no zone of its own, so without this the container's
                # local zone decided when a profile's cron fired.
                CronTrigger.from_crontab(trigger.schedule, timezone=timezone.utc),
                args=[prompt],
                kwargs={"instance": trigger.instance},
                id=f"{_profile.name}:cron",
                replace_existing=True,
            )
            logger.info(f"Registered cron trigger: {trigger.schedule}")
        elif isinstance(trigger, ProfileIntervalTrigger):
            prompt = trigger.default_prompt or "Run."
            _scheduler.add_job(
                run_agent_scheduled,
                APIntervalTrigger(seconds=trigger.every_s),
                args=[prompt],
                kwargs={"instance": trigger.instance},
                id=f"{_profile.name}:interval:{interval_i}",
                replace_existing=True,
            )
            logger.info(f"Registered interval trigger: every {trigger.every_s}s")
            interval_i += 1
        elif isinstance(trigger, ProfileStartupTrigger):
            prompt = trigger.default_prompt or "Run."
            run_date = datetime.now(timezone.utc) + timedelta(seconds=trigger.delay_s)
            _scheduler.add_job(
                run_agent_scheduled,
                DateTrigger(run_date=run_date),
                args=[prompt],
                kwargs={"instance": trigger.instance},
                id=f"{_profile.name}:startup:{startup_i}",
                replace_existing=True,
            )
            logger.info(f"Registered startup trigger: delay {trigger.delay_s}s")
            startup_i += 1

    managed = _register_managed_schedules()
    if managed:
        logger.info(f"Registered {managed} managed schedule binding(s)")

    # The mounted MCP sub-apps don't get their own lifespan from FastAPI;
    # each session manager must be running for its endpoint to serve — and
    # it's once-per-instance, so each lifespan builds fresh servers.
    # Entered BEFORE the scheduler starts: their startup awaits must not open
    # a window in which an immediate startup trigger fires ahead of `yield`.
    voice_mcp = build_voice_mcp(lambda: (_voice, _resolve_and_store_audio))
    _voice_mcp_guard.inner = voice_mcp.streamable_http_app()
    memory_mcp = build_memory_mcp(lambda: (_memory, _run_store))
    _memory_mcp_guard.inner = memory_mcp.streamable_http_app()
    schedule_mcp = build_scheduling_mcp(lambda: (_scheduling, _run_store))
    _schedule_mcp_guard.inner = schedule_mcp.streamable_http_app()
    try:
        async with (
            voice_mcp.session_manager.run(),
            memory_mcp.session_manager.run(),
            schedule_mcp.session_manager.run(),
            _gateway.running() if _gateway is not None else nullcontext(),
        ):
            _scheduler.start()
            logger.info("Scheduler started")
            inbox_stop = asyncio.Event()
            inbox_task = (asyncio.create_task(_inbox.run(inbox_stop), name="inbox")
                          if _inbox is not None else None)
            # Harness processes started ahead of their first turn (Grok:
            # MIRAGEN_GROK_PREWARM); it runs while the server starts serving.
            prewarm = getattr(_harness, "prewarm", None)
            prewarm_task = (asyncio.create_task(prewarm(), name="harness-prewarm")
                            if prewarm is not None else None)
            try:
                yield
            finally:
                await _shut_down_runs()
                if prewarm_task is not None and not prewarm_task.done():
                    prewarm_task.cancel()
                    with suppress(BaseException):
                        await prewarm_task
                inbox_stop.set()
                if inbox_task is not None:
                    with suppress(Exception):
                        await asyncio.wait_for(inbox_task, timeout=10)
    finally:
        # The workload's model token ends with the process (ADR-045 §5).
        model_token_holder().clear()
        _voice_mcp_guard.inner = _mcp_not_ready
        _memory_mcp_guard.inner = _mcp_not_ready
        _schedule_mcp_guard.inner = _mcp_not_ready

    _scheduler.shutdown(wait=False)
    logger.info("Scheduler stopped")
    if isinstance(rates_source, model_rates.HttpRatesSource):
        rates_source.stop()
    model_rates.configure(None)
    if _harness is not None:
        # Long-lived harnesses hold processes (e.g. one grok agent per
        # instance); stop them with the container.
        await _harness.aclose()
        _harness = None
    _gateway_mount.inner = _mcp_not_ready
    _gateway = None
    _inbox = None

    if _telemetry is not None:
        _telemetry.shutdown()
        _telemetry = None
        logger.info("Telemetry flushed")


# ── App ────────────────────────────────────────────────────────────────────────────────

app = FastAPI(lifespan=lifespan)

# Routine health / approval / run polling stays out of the access log.
access_log.install()


# ── MCP mounts (/mcp/voice, /mcp/memory, /mcp/schedule, /mcp/gateway) ─────


def _internal_token_required() -> bool:
    """miragend sets MIRAGEN_INTERNAL_AUTH=required on isolated agents (the
    agents host): an empty token is then an error, never "no auth"."""
    return os.environ.get("MIRAGEN_INTERNAL_AUTH", "").strip().lower() == "required"


class _TokenGuardASGI:
    """Route-level `_internal_auth` doesn't reach a mounted sub-app, so the
    same MIRAGEN_INTERNAL_TOKEN contract is enforced here: unset means no
    enforcement (single-container zero-config), set means the header (or a
    bearer token, which is how an MCP client's bearer_token_env arrives)
    must match."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        expected = os.environ.get("MIRAGEN_INTERNAL_TOKEN")
        if scope["type"] == "http" and not expected and _internal_token_required():
            await send({
                "type": "http.response.start",
                "status": 503,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body",
                        "body": b'{"error": "internal token required but not configured"}'})
            return
        if scope["type"] == "http" and expected:
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers") or []
            }
            supplied = headers.get("x-miragen-token") or ""
            auth = headers.get("authorization", "")
            if not supplied and auth.startswith("Bearer "):
                supplied = auth[len("Bearer "):].strip()
            if not hmac.compare_digest(supplied, expected):
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({
                    "type": "http.response.body",
                    "body": b'{"error": "unauthorized"}',
                })
                return
        await self.inner(scope, receive, send)


async def _mcp_not_ready(scope, receive, send):
    if scope["type"] != "http":  # pragma: no cover - lifespan probes
        return
    await send({
        "type": "http.response.start",
        "status": 503,
        "headers": [(b"content-type", b"application/json")],
    })
    await send({
        "type": "http.response.body",
        "body": b'{"error": "MCP mount not started (app lifespan not running)"}',
    })


# The guard's inner app is swapped in by the lifespan: the MCP session manager
# is once-per-instance, so each lifespan run (restarts, tests) builds a fresh
# FastMCP rather than re-running a module-level one.
# Voice front door (docs/design/voice.md).
_voice_mcp_guard = _TokenGuardASGI(_mcp_not_ready)
app.mount("/mcp/voice", _voice_mcp_guard)

# Memory tools for the executor tier (§18.8) — same guard/lifespan pattern.
_memory_mcp_guard = _TokenGuardASGI(_mcp_not_ready)
app.mount("/mcp/memory", _memory_mcp_guard)

# Runtime tool library: scheduling, executor tier — same pattern.
_schedule_mcp_guard = _TokenGuardASGI(_mcp_not_ready)
app.mount("/mcp/schedule", _schedule_mcp_guard)


class _SwappableASGI:
    """A mount whose app is set by the lifespan. The tool gateway does its
    own auth (per-instance credentials), so no internal-token guard here."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        await self.inner(scope, receive, send)


_gateway_mount = _SwappableASGI(_mcp_not_ready)
app.mount("/mcp/gateway", _gateway_mount)


# ── HTTP trigger schemas ────────────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    prompt: str
    use_history: bool = False
    instance: Optional[str] = Field(
        default=None,
        pattern=INSTANCE_NAME_PATTERN,
        description=(
            "Named instance this run belongs to (instances/v1). Omitted: "
            "history-using runs converse with 'default'; stateless runs stay "
            "ephemeral (unserialized), exactly as before instances existed."
        ),
    )

    def effective_instance(self) -> Optional[str]:
        return self.instance or (DEFAULT_INSTANCE if self.use_history else None)


class RunResponse(BaseModel):
    output: str
    run_id: Optional[str] = None


class RunListResponse(BaseModel):
    count: int
    runs: list[RunSummary]


class HistoryResponse(BaseModel):
    message_count: int
    messages: list[dict]
    run_id: Optional[str] = None
    # With run_id: whether the messages go back to the start of the
    # conversation. None: it cannot be told.
    from_start: Optional[bool] = None


def _apply_trigger_prompt(prompt: str) -> str:
    """Stamp the timestamp and prepend a header_prompt, exactly as /run always has."""
    if _profile and _profile.inject_timestamp:
        prompt = _stamp_prompt(prompt)
    for trigger in (_profile.triggers if _profile else []):
        if hasattr(trigger, "header_prompt") and trigger.header_prompt:
            prompt = f"{trigger.header_prompt.strip()}\n\n{prompt}"
            break
    return prompt


def _require_internal_token(x_miragen_token: Optional[str] = Header(default=None, alias="X-Miragen-Token")) -> None:
    """Guard for /run* and /approvals*: when MIRAGEN_INTERNAL_TOKEN is set, require
    a matching X-Miragen-Token header. Unset (the default) means no enforcement,
    keeping single-container deployments zero-config."""
    expected = os.environ.get("MIRAGEN_INTERNAL_TOKEN")
    if not expected and _internal_token_required():
        raise HTTPException(status_code=503,
                            detail={"error": "internal token required but not configured"})
    if expected and not hmac.compare_digest(x_miragen_token or "", expected):
        raise HTTPException(status_code=401, detail={"error": "unauthorized"})


_internal_auth = Depends(_require_internal_token)


# ── Routes ───────────────────────────────────────────────────────────────────────────

# Contract capabilities this build serves, for client feature detection
# (miragen-mcp / MiraRun): each entry is a versioned surface a caller may
# rely on. Additions are backwards-compatible; removals/renames are breaking.
#
# reviewed-publication/v1 means the HTTP endpoint exists in this build. With
# the executor tier retired no profile configures a publication backend, so
# the endpoint answers 400 (as it always did for a model-tier agent) and
# health["publication"] reports backend_configured: false. It stays
# advertised because MiraRun requires it among its MiraGen control
# capabilities (readiness); see publish_run.
CONTRACT_CAPABILITIES = [
    "edf-resolve/mirarun.io-v1alpha1",   # POST /profiles/resolve
    "run-launch/v1",                     # POST /runs (idempotent, provenance-carrying run launch)
    "run-snapshot/v1",                   # GET /runs/{id}/snapshot
    "events-cursor/v1",                  # GET /runs/{id}/events?after=
    "run-events-unified/v1",             # /runs/{id}/events serves BOTH tiers
    "managed-schedules/v1",              # GET/PUT/DELETE /schedules (CAS reconciliation)
    "managed-schedules-external-fire/v1",  # bindings with externally_fired: recorded, never fired here
    "reviewed-publication/v1",           # POST /runs/{id}/publications (endpoint; no backend on the model tier)
    "instances/v1",                      # named instances: per-instance history + admission control
    "voice/v1",                          # speak tool + /mcp/voice mount + on_complete.speak
    "memory/v1",                         # memory lifecycle: boundary injection + tools + /mcp/memory
    "runtime-tools/v1",                  # default tool library: scheduling (+ /mcp/schedule)
    # `effort` (low|medium|high|xhigh, else 422) on POST /instances/{name}/turns
    # and POST /runs. A build without it ignores the field, since the request
    # models allow unknown keys, so a client checks for this first. Honoured
    # by the Grok harness; the others accept it and run at their own level.
    "turn-effort/v1",
    # POST /runs/{id}/abandon stops a running run (before: always 400).
    "run-cancel/v1",
]


def _installed_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("miragen")
    except Exception:
        return None


@app.get("/health")
async def health():
    last_run = None
    if _run_store is not None:
        recent = _run_store.list(limit=1)
        last_run = recent[0] if recent else None
    return {
        "status": "ok",
        "agent": _profile.name if _profile else None,
        "last_run": last_run,
        "pending_approvals": len(get_broker().pending()),
        "version": _installed_version(),
        "capabilities": CONTRACT_CAPABILITIES,
        # Profile contract levels this runtime executes (#75) — the same
        # declaration the image label and `miragen contract` carry.
        "profile_contracts": list(SUPPORTED_PROFILE_CONTRACTS),
        "publication": _publication_health(),
        # Honest readiness, same pattern as publication: configured ≠ healthy,
        # but a False here explains an empty backend before anyone debugs it.
        "telemetry": {
            "otlp_configured": _telemetry is not None,
            # §18.2: export failure/drop visibility — "configured" never
            # implied "delivered", and now the gap is measurable.
            "export": {
                "attempted_batches": _telemetry.export_stats.attempted_batches,
                "failed_batches": _telemetry.export_stats.failed_batches,
                "failed_spans": _telemetry.export_stats.failed_spans,
            } if _telemetry is not None else None,
        },
        # Capability ≠ configured, same pattern as publication: voice/v1 is
        # always advertised; this says whether THIS profile can actually speak.
        "voice": {
            "configured": _voice is not None,
            "provider": _profile.voice.provider
            if _profile is not None and _profile.voice is not None
            else None,
        },
        # Memory lifecycle readiness (capability != configured, as with
        # voice) plus the honest degradation counters (§18.8): a nonzero
        # degraded_count explains missing memories before anyone debugs.
        "memory": {
            "configured": _memory is not None,
            "backend": _profile.memory.backend
            if _profile is not None and _profile.memory is not None
            else None,
            "boundary_injection": _memory is not None,
            # Model tier: miragen owns every turn, so the boundary IS the
            # native seam. Executor tier: the adapter's honest report.
            "native_hooks": (
                None if _memory is None
                else {"native_hooks": True, "mechanism": "model_tier_boundary"}
            ),
            "degraded_count": _memory.degraded_count if _memory else 0,
            "last_degraded": _memory.last_degraded if _memory else None,
        },
        # Live admission state (instances/v1): what's running now against the
        # effective cap, so "why am I getting 429" is answerable from /health.
        "concurrency": {
            "active_runs": _active_runs,
            "max_concurrent_runs": _max_concurrent_runs(),
            "busy_instances": sorted(_busy_instances),
        },
    }


def _raise_if_daily_budget_exceeded() -> None:
    budget = _daily_budget()
    if budget is None:
        return
    spent, held, limit = budget
    if spent + held < limit:
        return
    in_the_way = ""
    if spent < limit:
        in_the_way = (f", {held} of them held for running runs: "
                      "a retry can work once they have ended")
    raise HTTPException(
        status_code=429,
        detail=f"daily token budget exceeded ({spent + held}/{limit} tokens{in_the_way}), "
        "resets at 00:00 UTC",
    )


@app.post("/run", response_model=RunResponse, dependencies=[_internal_auth])
async def run(request: RunRequest):
    """
    HTTP trigger endpoint. Available for interactive and hybrid agents,
    and for manually triggering autonomous agents outside their cron schedule.
    """
    if not _model_ready():
        raise HTTPException(status_code=503, detail="Agent not ready")
    _raise_if_daily_budget_exceeded()

    instance = request.effective_instance()
    release = _admit_or_429(instance)
    try:
        prompt = _apply_trigger_prompt(request.prompt)

        record = (
            _start_run(
                agent_name=_profile.name,
                trigger="http",
                prompt=prompt,
                use_history=request.use_history,
                instance=instance,
            )
            if _run_store is not None and _profile is not None
            else None
        )

        try:
            output = await run_agent(
                prompt, use_history=request.use_history, record=record, instance=instance
            )
            return RunResponse(output=run_events.well_formed(output),
                               run_id=record.run_id if record else None)
        except RunCancelled as e:
            raise _stopped_409(e) from None
        except Exception as e:
            logger.error(f"[{_profile.name if _profile else '?'}] run failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
    finally:
        release()


@app.post("/run/async", status_code=202, dependencies=[_internal_auth])
async def run_async(request: RunRequest):
    """
    Non-blocking variant of /run: starts the run in the background and returns
    immediately with a run_id. Poll GET /runs/{run_id} for the outcome.
    """
    if not _model_ready():
        raise HTTPException(status_code=503, detail="Agent not ready")
    if _run_store is None or _profile is None:
        raise HTTPException(status_code=503, detail="Run store not ready")
    _raise_if_daily_budget_exceeded()

    # The slot is claimed HERE, not in the background task: 429 must be the
    # synchronous answer to an over-capacity request, never a task that was
    # accepted with a run_id and then silently refused.
    instance = request.effective_instance()
    release = _admit_or_429(instance)

    try:
        prompt = _apply_trigger_prompt(request.prompt)
        record = _start_run(
            agent_name=_profile.name,
            trigger="http_async",
            prompt=prompt,
            use_history=request.use_history,
            instance=instance,
        )
    except Exception:
        release()
        raise

    async def _background_run() -> None:
        try:
            await run_agent(
                prompt, use_history=request.use_history, record=record, instance=instance
            )
        except RunCancelled:
            logger.info(f"[{_profile.name}] async run stopped on request")
        except Exception as e:
            # run_agent already wrote the failure to the record; this is just
            # so an async-run exception never propagates into a bare task error.
            logger.error(f"[{_profile.name}] async run failed: {e}", exc_info=True)
        finally:
            release()

    _spawn_background(_background_run())

    return {"run_id": record.run_id, "status": "running"}


@app.get("/runs", response_model=RunListResponse, dependencies=[_internal_auth])
async def list_runs(
    limit: int = 20,
    status: Optional[str] = None,
    trigger: Optional[str] = None,
):
    if _run_store is None:
        raise HTTPException(status_code=503, detail="Run store not ready")
    runs = _run_store.list(
        limit=min(limit, 100),
        status=status,
        trigger=trigger,
    )
    return RunListResponse(count=len(runs), runs=runs)


@app.get("/runs/{run_id}", response_model=RunRecord, dependencies=[_internal_auth])
async def get_run(run_id: str):
    if _run_store is None:
        raise HTTPException(status_code=503, detail="Run store not ready")

    try:
        record = _run_store.get(run_id)
    except AmbiguousRunIdError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": f"ambiguous run_id prefix '{run_id}'", "candidates": e.candidates},
        )

    if record is None:
        recent = [s.run_id for s in _run_store.list(limit=10)]
        raise HTTPException(
            status_code=404,
            detail={"error": f"unknown run_id '{run_id}'", "recent": recent},
        )

    return record


# ── Stopping a run ──────────────────────────────────────────────────────────

def _stopped_409(stopped: RunCancelled) -> HTTPException:
    return HTTPException(status_code=409, detail={"error": STOPPED_ERROR,
                                                  "run_id": stopped.run_id})


@app.post("/runs/{run_id}/abandon", response_model=RunRecord, dependencies=[_internal_auth])
async def abandon_run(run_id: str):
    """Stop a run (capability run-cancel/v1). 200 carries the run's record:

    - status `abandoned`, exit_reason `cancelled`: it has stopped. Its child
      process and tool calls are over; output, tool calls and usage up to
      then are kept.
    - status `running` with cancel_requested_at: it was asked to stop and has
      not yet (waited STOP_WAIT_S). Follow it with GET /runs/{id}; its
      ending can still be the natural one, if it completed first.

    409 when it had already ended by itself, 404 when unknown. The approvals
    the run queued are withdrawn in every case, the 409 included. Asking again
    is safe and never interrupts the winding down. A tool call in progress is
    cut and recorded with outcome `unknown`: nothing it did is undone. The
    `discard_workspace` parameter MiraRun sends has no effect: the model tier
    has no run workspace."""
    record = _get_run_record(run_id)
    # Whatever becomes of the run itself: nothing may act for it after this,
    # also when it has ended, or is only being tidied up.
    _cut_run(record.run_id)
    live = _live_runs.get(record.run_id)
    if record.status == "running":
        if live is None:
            # A live run is forgotten only once nothing of it runs. So nothing
            # does; its ending was never written (the disk was full, say).
            stale = LiveRun(record)
            stale.request()
            await _record_cut(record, stale)
        else:
            if live.request():
                _run_store.save(live.record)
                _append_run_event(record.run_id, {"type": "run.cancel_requested"})
            with suppress(TimeoutError):
                await asyncio.wait_for(live.finished.wait(), STOP_WAIT_S)
        record = _get_run_record(record.run_id)
    if record.status not in ("running", STOPPED_STATUS):
        raise HTTPException(status_code=409, detail=(
            f"run '{record.run_id}' already ended ({record.status}); there is nothing to stop"))
    return record


# ── Run control the model tier does not have (inert) ─────────────────────────
#
# Resume, the harvested diff and reviewed publication belonged to
# the executor tier: a suspended run resumed on its executor thread, and a
# succeeded run's workspace diff could be graduated to a publication backend.
# The model tier has none of that, and on a model-tier agent these routes
# have always answered 400. MiraRun still calls them (its MiraGen client,
# adapters/miragen/client.py) and maps a 400 to a rejected control, whereas a
# 404 would read as "the backend no longer has the run"; it also requires
# reviewed-publication/v1 among its MiraGen control capabilities. So the
# routes stay, inert, with that same answer until the capabilities are
# ported to the model tier or MiraRun stops calling them.


def _no_run_control(what: str) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=f"this agent runs on the model tier, which has no {what} "
        "(the executor tier that had it is retired)",
    )


@app.post("/runs/{run_id}/resume", dependencies=[_internal_auth])
async def resume_run(run_id: str):
    """Inert: no model-tier run suspends on a thread it could resume."""
    raise _no_run_control("resumable runs")


@app.get("/runs/{run_id}/diff", dependencies=[_internal_auth])
async def get_run_diff(run_id: str):
    """Inert: the model tier prepares no workspace, so it harvests no diff."""
    raise _no_run_control("harvested diffs")


@app.post("/runs/{run_id}/publications", dependencies=[_internal_auth])
async def publish_run(run_id: str):
    """Reviewed publication (capability reviewed-publication/v1), inert: the
    endpoint exists, but no profile can configure a publication backend, so
    every request answers 400, exactly like an executor agent without an
    artifact_sink did. health["publication"] says so."""
    if _run_store is None:
        raise HTTPException(status_code=503, detail="Run store not ready")
    raise _no_run_control("reviewed-publication backend")


def _publication_health() -> dict:
    """Capability is not configuration: the endpoint is served, no backend
    ever is (see publish_run)."""
    return {"endpoint_supported": True, "backend_configured": False, "backend_kind": None}


def _get_run_record(run_id: str) -> RunRecord:
    if _run_store is None:
        raise HTTPException(status_code=503, detail="Run store not ready")
    try:
        record = _run_store.get(run_id)
    except AmbiguousRunIdError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": f"ambiguous run_id prefix '{run_id}'", "candidates": e.candidates},
        )
    if record is None:
        raise HTTPException(status_code=404, detail={"error": f"unknown run_id '{run_id}'"})
    return record


@app.get("/runs/{run_id}/events", dependencies=[_internal_auth])
async def get_run_events(run_id: str, limit: int = 200, after: Optional[int] = None):
    """The run's durable event stream — BOTH tiers (capability
    run-events-unified/v1). Executor runs stream turn/item/lifecycle events
    live; model-tier runs write their turn's events (tool calls, usage,
    outcome) after the fact from the same run details that fill the record.
    One envelope, one sequence, one cursor contract — a projector never
    branches on tier.

    Two read modes over the same durable sequenced stream:
    - without `after`: tail read (newest `limit` events), original contract;
    - with `after`: cursor replay — events with seq > after, oldest first,
      plus `next_after`/`has_more` for paging. (run_id, seq) is the
      deduplication key; replaying any cursor is idempotent, so a projector
      can rebuild its projection from after=0 at any time.
    """
    if _run_store is None:
        raise HTTPException(status_code=503, detail="Run store not ready")
    try:
        record = _run_store.get(run_id)
    except AmbiguousRunIdError as e:
        raise HTTPException(
            status_code=404,
            detail={"error": f"ambiguous run_id prefix '{run_id}'", "candidates": e.candidates},
        )
    if record is None:
        raise HTTPException(status_code=404, detail={"error": f"unknown run_id '{run_id}'"})

    # The executor knows its own runs_root (they can differ in tests/embeds);
    # model-tier streams live beside the run store.
    path = run_events.events_path(_run_store.root, record.run_id)
    limit = min(limit, 1000)
    if after is not None:
        page = run_events.read_events_page(path, after=after, limit=limit)
        return {
            "run_id": record.run_id,
            "count": len(page.events),
            "events": page.events,
            "next_after": page.next_after,
            "has_more": page.has_more,
        }
    events = run_events.read_events(path, limit=limit)
    return {"run_id": record.run_id, "count": len(events), "events": events}


@app.get("/runs/{run_id}/snapshot", dependencies=[_internal_auth])
async def get_run_snapshot(run_id: str):
    """The immutable resolved-EDF snapshot persisted when the run was
    launched via POST /runs — canonical document, hash, resolved
    profile, and repository/secret plans. 404 for runs launched without an
    EDF."""
    record = _get_run_record(run_id)
    snapshot = _run_store.read_snapshot(record.run_id)
    if snapshot is None:
        raise HTTPException(
            status_code=404,
            detail=f"run '{record.run_id}' has no resolved snapshot (launched without an EDF)",
        )
    return snapshot


# ── EDF resolution + provenance-carrying launch (issue #33 Phases A/B) ───────


class ResolveRequest(BaseModel):
    edf: dict
    context: Optional[ResolutionContext] = None


class RunLaunchRequest(BaseModel):
    prompt: str = Field(
        description="COMPLETED prompt — persisted and dispatched verbatim: no "
        "timestamp stamping, no header_prompt. Prompt rendering is a "
        "control-plane concern.",
    )
    idempotency_key: str = Field(min_length=1, max_length=200)
    # Base-tier launches only: the named instance the run converses with,
    # and whether it continues that instance's conversation (instances/v1).
    # A durable, idempotent launch *into a conversation* — what a control
    # plane driving a persistent agent needs (Mira). With use_history and no
    # name, that conversation is `default`, as on /run.
    instance: Optional[str] = Field(default=None, pattern=INSTANCE_NAME_PATTERN)
    use_history: bool = False
    edf: Optional[dict] = None
    context: Optional[ResolutionContext] = None
    expected_sha256: Optional[str] = Field(
        default=None,
        description="Caller's previously resolved canonical hash; launch is "
        "refused (409) if re-resolution at this trust boundary disagrees.",
    )
    provenance: Optional[RunProvenance] = None
    # MiraRun's ids for this run or session (execution-refs/v1): persisted in
    # the run's provenance and set as MIRARUN_* in the agent's environment.
    mirarun: Optional[MiraRunRefs] = None
    # This run's reasoning effort (see TurnRequest.effort). Not persisted:
    # it shapes the one dispatch, like the prompt's rendering does.
    effort: Effort | None = None

    def effective_instance(self) -> Optional[str]:
        return self.instance or (DEFAULT_INSTANCE if self.use_history else None)


def _edf_compatibility(resolved: ResolvedEDF) -> dict | None:
    """Compare a resolved EDF against the agent this service actually runs.
    Informational on /profiles/resolve; enforced (409) on /runs —
    Stage 1 keeps the current one-agent-per-service topology, so a launch
    executes with the CONFIGURED executor spec and an EDF that resolves to a
    different executor/model/sandbox belongs to a different deployment."""
    if _profile is None:
        return None
    issues: list[str] = []
    # resolved_profile is AgentProfile.model_dump(), which carries BOTH tier
    # keys with the unused one set to None — so presence of the key proves
    # nothing and the value is what distinguishes the tiers.
    wants_model_tier = resolved.resolved_profile.get("spec") is not None
    if not wants_model_tier:
        issues.append(
            "this agent is model-tier but the EDF does not resolve to a `spec` backend"
        )
    elif _profile.spec is None:
        issues.append("this agent has no model-tier `spec`")
    else:
        want_model = resolved.resolved_profile["spec"]["model"]
        if want_model != _profile.spec.model:
            issues.append(
                f"EDF resolves to model '{want_model}' but this agent is "
                f"configured for '{_profile.spec.model}'"
            )
    return {"compatible": not issues, "issues": issues}


@app.post("/profiles/resolve", dependencies=[_internal_auth])
async def resolve_profile(request: ResolveRequest):
    """Validate and resolve an EDF WITHOUT starting a run: strict validation,
    deterministic default/preset expansion, canonical document + SHA-256, the
    resolved executable profile, and repository/secret binding plans. Pure and
    deterministic — safe to call repeatedly to reproduce a hash."""
    try:
        resolved = resolve_edf(request.edf, context=request.context)
    except EDFValidationError as e:
        raise HTTPException(status_code=422, detail={"error": "invalid EDF", "errors": e.errors})
    body = resolved.model_dump(mode="json")
    body["agent_compatibility"] = _edf_compatibility(resolved)
    return body


class TurnCredentials(BaseModel):
    """A run's scoped credentials for one base-tier turn (MiraRun ADR-021,
    ADR-045 §5), handed over by the control plane when the turn is launched.

    `secret_env` is keyed by the environment variable a capability names in
    `bearer_token_env`: a pydantic-ai profile resolves it in-process; a CLI
    harness's tool gateway uses it for that upstream during this turn only.
    Values are SecretStr so they never print. They are held in memory for
    the one turn, never written to the run record, the workspace or the
    conversation, and dropped when the turn ends.

    `repositories` exists so a control plane's checkout bindings are refused
    loudly rather than ignored: the base tier prepares no checkout (see
    `run_agent`)."""

    model_config = ConfigDict(extra="forbid")

    # Checked in `start_turn`, not by a validator here: a validation error
    # echoes its input in the 422 body, and the input is the secret.
    secret_env: dict[str, SecretStr] = Field(default_factory=dict)
    repositories: dict[str, Any] = Field(default_factory=dict)
    # The workload's model token {env, token, expires_at} (ADR-045 §5). Not a
    # run's: it is held for the whole workload (`miragen.model_token`), and
    # replaced by newer ones from turns or `PUT /credentials/model`.
    model: dict[str, SecretStr] | None = None


def _validated(model: type[BaseModel], data: Any, *, where: str | None = None):
    """Validate without echoing: an error keeps where and what, never the input."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=_errors_without_input(exc.errors(), where)) \
            from None


def _errors_without_input(errors: Any, where: str | None = None) -> list[dict[str, Any]]:
    prefix = [where] if where else []
    return [{"loc": [*prefix, *(e.get("loc") or ())], "msg": e.get("msg"), "type": e.get("type")}
            for e in errors]


def _take_model_token(value: dict[str, SecretStr] | dict[str, Any]) -> None:
    plain = {k: (v.get_secret_value() if isinstance(v, SecretStr) else v)
             for k, v in value.items()}
    try:
        model_token_holder().set(ModelToken.parse(plain))
    except ModelTokenInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


_SECRET_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]{0,127}")


def _turn_secret_env(credentials: TurnCredentials) -> dict[str, str] | None:
    """A turn's credentials as plain values, checked without ever putting a
    value into an error."""
    if credentials.repositories:
        raise HTTPException(status_code=422, detail="base-tier turns prepare no repository "
                            "checkout; repository bindings are not accepted here")
    if len(credentials.secret_env) > 32:
        raise HTTPException(status_code=422, detail="secret_env: at most 32 entries")
    out: dict[str, str] = {}
    for name, value in credentials.secret_env.items():
        if not _SECRET_ENV_NAME.fullmatch(name):
            raise HTTPException(status_code=422, detail="secret_env: a name is not an "
                                "environment variable name")
        plain = value.get_secret_value()
        if len(plain) > 8192:
            raise HTTPException(status_code=422, detail=f"secret_env.{name}: value too long")
        out[name] = plain
    return out or None


class TurnRequest(BaseModel):
    """One turn in a conversation instance (base tier)."""

    prompt: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1, max_length=200)
    provenance: RunProvenance | None = None
    # The instance's MiraRun ids (execution-refs/v1). A long-lived instance's
    # process keeps the refs it was started with; new ones apply from its
    # next process (rotate the instance to apply them at once).
    mirarun: MiraRunRefs | None = None
    # This turn's run-scoped credentials (base tier only).
    credentials: TurnCredentials | None = None
    # This turn's reasoning effort, for a cheaper or a deeper turn without
    # restarting the agent. Omitted = the instance's configured level. Only a
    # harness that can change it per turn honours it (Grok); the others run
    # at their configured level.
    effort: Effort | None = None


@app.post("/instances/{name}/turns", status_code=202, dependencies=[_internal_auth])
async def start_turn(name: str, raw: Request, response: Response):
    """Start a turn in a conversation instance, with its history.

    The base tier's name for what /runs does for it: the same
    durable, idempotent acceptance (a retried idempotency_key returns the
    original turn with 200 and duplicate: true), the same admission, and the
    turn's record is readable at GET /instances/{name}/turns/{turn_id} (or
    /runs/{turn_id}). A turn is asynchronous: it can take minutes (tools,
    approvals), so this answers at once with the turn's id."""
    _check_instance_name(name)
    # Read raw: `credentials` is taken off before the rest is validated, and
    # validated on its own, so no error about any field ever carries a secret.
    try:
        body = json.loads(await raw.body())
    except ValueError:
        raise HTTPException(status_code=422, detail="body is not JSON") from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="body must be an object")
    raw_credentials = body.pop("credentials", None)
    request = _validated(TurnRequest, body)
    credentials = (_validated(TurnCredentials, raw_credentials, where="credentials")
                   if raw_credentials is not None else None)
    turn_secret_env = _turn_secret_env(credentials) if credentials is not None else None
    if credentials is not None and credentials.model is not None:
        _take_model_token(credentials.model)
    result = await _launch_run(
        RunLaunchRequest(prompt=request.prompt, idempotency_key=request.idempotency_key,
                              provenance=request.provenance, instance=name, use_history=True,
                              mirarun=request.mirarun, effort=request.effort),
        response,
        turn_secret_env=turn_secret_env)
    return {"turn_id": result["run_id"], "instance": name,
            **{k: v for k, v in result.items() if k in ("status", "duplicate")}}


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Every 422 keeps each error's location, message and type, and drops
    `input` and `ctx`: a body can carry a credential (a turn's, a model
    token), and an error about a sibling field would otherwise echo it."""
    return JSONResponse(status_code=422, content={"detail": _errors_without_input(exc.errors())})


@app.put("/credentials/model", status_code=204, dependencies=[_internal_auth])
async def put_model_credential(request: Request):
    """The workload's refreshed model token, from its spoke (ADR-045 §5).
    Read raw and checked here, so an error never echoes the token."""
    try:
        body = json.loads(await request.body())
    except ValueError:
        raise HTTPException(status_code=422, detail="body is not JSON") from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="body must be an object")
    _take_model_token(body)
    return Response(status_code=204)


@app.get("/instances/{name}/turns/{turn_id}", response_model=RunRecord, dependencies=[_internal_auth])
async def get_turn(name: str, turn_id: str):
    """A turn's record (status, output, tool calls, usage), if it belongs to
    this instance."""
    _check_instance_name(name)
    record = await get_run(turn_id)
    instance = record.get("instance") if isinstance(record, dict) else getattr(record, "instance", None)
    if instance != name:
        raise HTTPException(status_code=404, detail=f"no turn {turn_id} in instance '{name}'")
    return record


@app.post("/runs", status_code=202, dependencies=[_internal_auth])
async def launch_run(request: RunLaunchRequest, response: Response):
    """Idempotent, provenance-carrying run launch (see `_launch_run`).
    Run-scoped credentials reach this route only through the EDF's secret
    bindings (`context.secrets`); the base tier's turn credentials do not."""
    return await _launch_run(request, response)


async def _launch_run(
    request: RunLaunchRequest,
    response: Response,
    *,
    turn_secret_env: dict[str, str] | None = None,
):
    """Idempotent, provenance-carrying run launch.

    `turn_secret_env` is a base-tier turn's run-scoped credentials
    (`TurnCredentials`), already keyed by environment variable name. It joins
    `mcp_secret_env` for this one run, is never persisted, and is cleared
    when the run ends.

    Acceptance is DURABLE-FIRST: the run record (with provenance and, when an
    EDF is supplied, the resolved snapshot + hash) is persisted before this
    endpoint acknowledges — and before dispatch. Recovery contract for the
    ambiguity window: if the process dies after acceptance but before/while
    dispatching, the startup sweep marks the record 'interrupted'; retrying
    the same idempotency_key then returns that original run (200, duplicate:
    true) instead of launching twice, and the caller decides how to proceed
    with full knowledge of its status.
    """
    # Every run launches here (capability run-launch/v1): a durable,
    # idempotent, provenance-carrying launch. A profile whose model tier is
    # not ready cannot run at all.
    if not _model_ready():
        raise HTTPException(
            status_code=400,
            detail="this agent has no backend configured; /runs requires "
            "a model-tier profile",
        )
    if _run_store is None or _profile is None:
        raise HTTPException(status_code=503, detail="Run store not ready")

    existing = _run_store.find_by_idempotency_key(request.idempotency_key)
    if existing is not None:
        if existing.status == "running" and existing.run_id not in _live_runs:
            # Nothing of it runs; its ending could not be written. Raises while
            # it still can't be: the key must not answer `running`.
            existing = _run_store.finish(existing, status="interrupted", error=ENDING_UNKNOWN)
        response.status_code = 200
        return {
            "run_id": existing.run_id,
            "status": existing.status,
            "snapshot_sha256": existing.snapshot_sha256,
            "duplicate": True,
        }

    _raise_if_daily_budget_exceeded()

    resolved: ResolvedEDF | None = None
    if request.edf is not None:
        try:
            resolved = resolve_edf(request.edf, context=request.context)
        except EDFValidationError as e:
            raise HTTPException(status_code=422, detail={"error": "invalid EDF", "errors": e.errors})
        if request.expected_sha256 is not None and resolved.sha256 != request.expected_sha256:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "canonical snapshot hash mismatch",
                    "expected_sha256": request.expected_sha256,
                    "resolved_sha256": resolved.sha256,
                },
            )
        compatibility = _edf_compatibility(resolved)
        if compatibility is not None and not compatibility["compatible"]:
            raise HTTPException(
                status_code=409,
                detail={"error": "EDF incompatible with the configured agent", "issues": compatibility["issues"]},
            )
    elif request.expected_sha256 is not None:
        raise HTTPException(status_code=422, detail="expected_sha256 requires an edf to resolve")

    provenance = (request.provenance or RunProvenance()).model_copy(
        update={
            "idempotency_key": request.idempotency_key,
            **(
                {"edf_api_version": resolved.api_version}
                if resolved is not None
                else {}
            ),
            **({"mirarun": refs} if (refs := (request.mirarun.present()
                                               if request.mirarun else None)) else {}),
        }
    )

    # The run slot, and the turn of the conversation this run uses, claimed
    # synchronously so a launch that cannot run now answers 429 BEFORE the durable
    # acceptance point — a 429 must never leave a record behind. Claimed after
    # validation on purpose: an invalid EDF deserves its 4xx even at capacity.
    instance = request.effective_instance()
    release = _admit_or_429(instance)

    # Durable acceptance point — no awaits between the idempotency lookup
    # above and this write, so a same-key race cannot slip between them
    # (the admission claim is synchronous too).
    record = None
    try:
        record = _start_run(
            agent_name=_profile.name,
            trigger="launch",
            prompt=request.prompt,
            snapshot_sha256=resolved.sha256 if resolved is not None else None,
            provenance=provenance,
            use_history=request.use_history,
            instance=instance,
        )
        if resolved is not None:
            _run_store.write_snapshot(
                record.run_id,
                build_run_snapshot(resolved, run_id=record.run_id, created_at=record.started_at.isoformat()),
            )
    except Exception as e:
        release()
        if record is not None:
            # Accepted and never started: it must not read as running.
            with _logging_errors(record.run_id):
                _finish_run(record, status="failed", error=str(e), exit_reason=EXIT_ERROR,
                            tool_call_count=0, tool_call_failures=0)
            _retire_run(record.run_id)
        raise

    # Ephemeral per-launch secret values (e.g. a MiraRun-minted MCP bearer
    # token) map onto the declared secret_bindings' environment_variable
    # names, exactly like repository bindings map onto connectionRefs. A
    # secret with no supplied value here is left to whatever the adapter's
    # existing static os.environ fallback provides — this channel is
    # additive, not a new required-binding gate.
    mcp_secret_env: dict[str, str] = {}
    if resolved is not None and request.context is not None:
        for binding in resolved.secret_bindings:
            if not binding.environment_variable:
                continue
            value = request.context.secrets.get(binding.name)
            if value:
                mcp_secret_env[binding.environment_variable] = value
    if turn_secret_env:
        mcp_secret_env.update(turn_secret_env)

    async def _background_run() -> None:
        try:
            await run_agent(
                request.prompt,
                record=record,
                mcp_secret_env=mcp_secret_env or None,
                use_history=request.use_history,
                instance=instance,
                effort=request.effort,
            )
        except RunCancelled:
            logger.info(f"[{_profile.name}] launched run stopped on request")
        except Exception as e:
            # run_agent already wrote the failure to the record; this is just
            # so a launch exception never propagates into a bare task error.
            logger.error(f"[{_profile.name}] launched run failed: {e}", exc_info=True)
        finally:
            # This run's credentials end with it.
            mcp_secret_env.clear()
            release()

    _spawn_background(_background_run())

    return {
        "run_id": record.run_id,
        "status": "running",
        "snapshot_sha256": record.snapshot_sha256,
        "duplicate": False,
    }


# ── Managed schedule reconciliation API (issue #33 Phase F) ──────────────────


class ScheduleBindingRequest(BaseModel):
    schedule: ScheduleSpec
    prompt: str = Field(min_length=1)
    enabled: bool = True
    instance: Optional[str] = Field(
        default=None,
        pattern=INSTANCE_NAME_PATTERN,
        description="Named instance the binding's fires belong to; None = ephemeral fires.",
    )
    provenance: Optional[RunProvenance] = None
    metadata: dict[str, str] = Field(default_factory=dict)
    externally_fired: bool = Field(
        default=False,
        description="The control plane fires this binding; MiraGen records it "
        "but registers no job (managed-schedules-external-fire/v1).",
    )
    expected_version: Optional[int] = Field(
        default=None,
        ge=1,
        description="Omit to CREATE (409 if the binding exists); pass the last-read "
        "version to UPDATE (409 on mismatch, carrying current state).",
    )


def _binding_response(binding: ScheduleBinding) -> dict:
    body = binding.model_dump(mode="json")
    body["next_fire_at"] = _next_fire_at(binding.name)
    return body


def _require_schedule_store() -> ScheduleStore:
    if _schedule_store is None:
        raise HTTPException(status_code=503, detail="Schedule store not ready")
    return _schedule_store


@app.get("/schedules", dependencies=[_internal_auth])
async def list_schedules():
    store = _require_schedule_store()
    bindings = [_binding_response(b) for b in store.list()]
    return {"count": len(bindings), "schedules": bindings}


@app.get("/schedules/{name}", dependencies=[_internal_auth])
async def get_schedule(name: str):
    store = _require_schedule_store()
    binding = store.get(name)
    if binding is None:
        raise HTTPException(status_code=404, detail=f"unknown schedule binding '{name}'")
    return _binding_response(binding)


@app.put("/schedules/{name}", dependencies=[_internal_auth])
async def put_schedule(name: str, request: ScheduleBindingRequest, response: Response):
    """Create (no expected_version) or update (compare-and-swap) one managed
    schedule binding, then reconcile the scheduler job. File first, scheduler
    second — a scheduler failure rolls the file back so the store never
    claims a binding the scheduler doesn't hold."""
    store = _require_schedule_store()
    if _profile is not None and _profile.mode == "interactive":
        # Same rule as profile triggers: a managed binding is still
        # self-activation. Hybrid mode is the intended shape.
        raise HTTPException(
            status_code=409,
            detail="interactive agents cannot have schedule bindings; run the agent in hybrid mode",
        )

    prior = store.get(name)
    try:
        binding = store.upsert(
            name,
            schedule=request.schedule,
            prompt=request.prompt,
            enabled=request.enabled,
            instance=request.instance,
            provenance=request.provenance,
            metadata=request.metadata,
            externally_fired=request.externally_fired,
            expected_version=request.expected_version,
        )
    except BindingConflictError as e:
        raise HTTPException(
            status_code=409,
            detail={
                "error": str(e),
                "current": e.current.model_dump(mode="json") if e.current else None,
            },
        )
    except ValueError as e:  # binding name pattern violations etc.
        raise HTTPException(status_code=422, detail=str(e))

    try:
        _reconcile_managed_job(binding)
    except Exception as e:
        # roll the store back to what the scheduler still holds
        if prior is not None:
            store.save(prior)
        else:
            try:
                store.delete(name)
            except KeyError:
                pass
        logger.error(f"scheduler reconciliation failed for '{name}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"scheduler rejected the binding: {e}")

    response.status_code = 200 if prior is not None else 201
    return _binding_response(binding)


@app.delete("/schedules/{name}", dependencies=[_internal_auth])
async def delete_schedule(name: str, expected_version: Optional[int] = None):
    """Remove a binding and unregister its job. In-flight runs it fired are
    untouched — deletion only stops future firings."""
    store = _require_schedule_store()
    try:
        removed = store.delete(name, expected_version=expected_version)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown schedule binding '{name}'")
    except BindingConflictError as e:
        raise HTTPException(
            status_code=409,
            detail={
                "error": str(e),
                "current": e.current.model_dump(mode="json") if e.current else None,
            },
        )
    _drop_managed_job(name)
    return {"deleted": removed.model_dump(mode="json")}


def _history_has_start(instance: str) -> bool | None:
    try:
        return has_start(
            read_history(_history_file(instance)),
            _run_store.of_instance(instance) if _run_store is not None else [],
            read_saves(_history_sidecar(instance)))
    except HistoryUnreadable:
        return None


@app.get("/history", response_model=HistoryResponse, dependencies=[_internal_auth])
async def get_history(
    limit: int = 20, run_id: Optional[str] = None, instance: str = DEFAULT_INSTANCE
):
    """
    Read-only view of one instance's persisted conversation history
    (default: the `default` instance — the pre-instance contract).

    Without run_id: newest `limit` messages (default 20, max 200).
    With run_id: the history up to that run's last message, recovered via the
    instance's sidecar, and whether its start is still there. 404 if that run
    never saved history there, or its messages are not in it.
    409 as for a turn, if the instance has moved to another runtime.
    """
    _check_instance_name(instance)
    try:
        gate.check_readable(Volume(HISTORIES_DIR), instance)
    except NotHere as exc:
        raise _not_here_http(exc) from exc
    messages = _load_history_messages(instance)

    if run_id is not None:
        entry = _sidecar_entry(instance, run_id)
        if entry is None or entry.get("message_count") is None:
            raise HTTPException(status_code=404, detail={"error": f"no history entry for run_id '{run_id}'"})
        # The count is only for a line that names no messages: it moves when
        # older ones are dropped or two requests are joined.
        mark = entry.get("messages_run_id")
        ends = [i for i, message in enumerate(messages, 1) if message.run_id == mark] \
            if mark else [entry["message_count"]]
        if not ends:  # dropped or overwritten since, or never written after their line
            raise HTTPException(status_code=404, detail={
                "error": f"the messages of run_id '{run_id}' are not in the history"})
        sliced = messages[:ends[-1]]
        return HistoryResponse(
            message_count=len(sliced),
            messages=simplify_history_messages(sliced),
            run_id=run_id,
            from_start=_history_has_start(instance) if mark else None,
        )

    capped = max(0, min(limit, 200))
    sliced = messages[-capped:] if capped else []
    return HistoryResponse(
        message_count=len(sliced),
        messages=simplify_history_messages(sliced),
        run_id=None,
    )


# ── Instances (instances/v1) ─────────────────────────────────────────────────


@app.get("/instances", dependencies=[_internal_auth])
async def list_instances():
    """Known instances: the union of persisted histories, instances named on
    retained run records, and instances currently holding a running turn.
    `history_message_count` is None for a history file that exists but does
    not parse — distinct from 0 (no messages). `migration` is there for one that
    has moved: its state, and why it does not run here, if it does not."""
    infos: dict[str, dict] = {}

    def info(name: str) -> dict:
        return infos.setdefault(name, {
            "name": name,
            "history_message_count": 0,
            "running": name in _busy_instances,
            "last_run": None,
        })

    if HISTORIES_DIR.exists():
        for path in sorted(HISTORIES_DIR.glob("*.json")):
            name = path.stem
            if not _INSTANCE_RE.fullmatch(name):
                continue
            entry = info(name)
            try:
                entry["history_message_count"] = len(
                    ModelMessagesTypeAdapter.validate_json(path.read_bytes())
                )
            except Exception:
                entry["history_message_count"] = None

    if _run_store is not None:
        # Newest-first, so the first record seen per instance is its latest.
        for summary in _run_store.list(limit=200):
            if summary.instance is None:
                continue
            entry = info(summary.instance)
            if entry["last_run"] is None:
                entry["last_run"] = {
                    "run_id": summary.run_id,
                    "status": summary.status,
                    "started_at": summary.started_at.isoformat(),
                }

    for name in sorted(_busy_instances):
        info(name)

    volume = Volume(HISTORIES_DIR)
    with suppress(OSError):  # then nothing here runs, and each turn says why
        for name in volume.known():
            if _INSTANCE_RE.fullmatch(name):
                info(name)
    for name, entry in infos.items():
        if (moved := status.in_short(volume, name)) is not None:
            entry["migration"] = moved
            if moved["state"] not in ("active", "suspended"):
                entry["history_message_count"] = None

    session_info = getattr(_harness, "session_info", None)
    if session_info is not None:
        for entry in infos.values():
            entry["session"] = session_info(entry["name"])

    instances = sorted(infos.values(), key=lambda entry: entry["name"])
    return {"count": len(instances), "instances": instances}


@app.get("/instances/{name}/session", dependencies=[_internal_auth])
async def instance_session(name: str):
    """The harness's session state for an instance (Grok lifecycle): its
    sequence, context size, and whether the next turn opens a rotated
    session (`fresh`), so a client can add its own recent transcript."""
    _check_instance_name(name)
    session_info = getattr(_harness, "session_info", None)
    info = session_info(name) if session_info is not None else None
    if info is None:
        raise HTTPException(status_code=404, detail=f"instance '{name}' has no harness session")
    return {"instance": name, **info}


@app.post("/instances/{name}/rotate", dependencies=[_internal_auth])
async def rotate_instance(name: str):
    """Start the instance's next session now (e.g. the user asked for a fresh
    start): memory save + handoff note, then a new session. The instance
    name, and so the client's conversation, stays the same."""
    _check_instance_name(name)
    rotate = getattr(_harness, "rotate", None)
    if rotate is None:
        raise HTTPException(status_code=409, detail="this agent's harness has no sessions to rotate")
    if name in _busy_instances:
        raise HTTPException(status_code=409, detail=f"instance '{name}' has a running turn")
    try:
        with _at_home(name):
            info = await rotate(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"instance '{name}' has no session") from None
    return {"instance": name, **info}


@app.delete("/instances/{name}", dependencies=[_internal_auth])
async def delete_instance(name: str):
    """Discard an instance's conversation state (history + sidecar). Run
    records are untouched — they are run telemetry, not instance state."""
    _check_instance_name(name)
    if name in _busy_instances:
        raise HTTPException(
            status_code=409,
            detail=f"instance '{name}' has a running turn; retry after it finishes",
        )
    with _at_home(name):
        deleted = await _discard_conversation(name)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"instance '{name}' has no persisted state"
        )
    return {"instance": name, "deleted": deleted}


async def _discard_conversation(name: str) -> list[str]:
    deleted: list[str] = []
    # A harness that owns its conversation natively (Grok Build) holds the
    # real state: its process, session files and working directory.
    forget = getattr(_harness, "forget", None)
    if forget is not None:
        try:
            deleted += await forget(name)
        except InstanceBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if _profile is not None and _profile.spec is not None and _run_store is not None:
        # spec.model can swap harnesses, each keeping its own conversation:
        # the ones not running now hold state for this instance too, and
        # swapping back must not resume a deleted conversation.
        deleted += await asyncio.to_thread(
            forget_inactive_harnesses, name, active=getattr(_harness, "name", None),
            runs_root=_run_store.root)
    for path in (_history_file(name), _history_sidecar(name)):
        if path.exists():
            path.unlink()
            deleted.append(path.name)
    return deleted


class ApprovalListResponse(BaseModel):
    count: int
    approvals: list[PendingApproval]
    version: int = 0   # changes whenever the pending set does (long-poll `since`)


class ResolveApprovalResponse(BaseModel):
    resolved: bool
    # approval_delivery: async only — what happened: executed (bool), ok,
    # outcome ("unknown": the call may have run), result_text (truncated),
    # approved/expired/reason, tool_name, tool_args, run_id, instance. None for
    # blocking approvals (the waiting turn goes on).
    outcome: Optional[dict] = None


class InboxAckRequest(BaseModel):
    through: int = Field(ge=0, description="Acknowledge entries with seq <= this.")


@app.get("/inbox", dependencies=[_internal_auth])
async def get_inbox():
    """What is new or changed in the profile's watched sources (miragen/watch.py).
    A source whose status isn't 'ok', or with overflow set, may hold more than
    its entries show: treat it as 'look', never as 'nothing new'."""
    if _inbox is None:
        return {"enabled": False, "seq": 0, "sources": {}, "entries": []}
    return _inbox.view()


@app.post("/inbox/ack", dependencies=[_internal_auth])
async def ack_inbox(body: InboxAckRequest):
    if _inbox is None:
        return {"acked": 0}
    return {"acked": _inbox.ack(body.through)}


@app.get("/approvals", response_model=ApprovalListResponse, dependencies=[_internal_auth])
async def list_approvals(
    since: Optional[int] = Query(default=None, description=(
        "Long-poll: the `version` from your last answer. With `wait`, the call "
        "returns as soon as the pending set changes, or after `wait` seconds.")),
    wait: float = Query(default=0, ge=0, le=60),
):
    broker = get_broker()
    if since is not None and wait > 0:
        await broker.wait_for_change(since, wait)
    pending = broker.pending()
    return ApprovalListResponse(count=len(pending), approvals=pending, version=broker.version)


@app.post("/approvals/{request_id}", response_model=ResolveApprovalResponse,
          response_model_exclude_none=True, dependencies=[_internal_auth])
async def resolve_approval(request_id: str, response: ApprovalResponse):
    """Answer a queued approval. A blocking one resumes the turn that waits
    on it. An async one (approval_delivery: async) runs now when approved —
    this call returns once it has, with its outcome — and never runs when
    denied; answering it again is a 404, so it can't run twice."""
    broker = get_broker()
    if broker.is_async(request_id):
        # The call runs now, for an instance that may have left since it asked. Then
        # this answers 503 or 409, and the request stays in the queue.
        instance = _instance_that_asked(request_id) if response.approved else None
        with _at_home(instance) if instance is not None else nullcontext():
            outcome = await broker.resolve_async(request_id, response)
        if outcome is not None:
            return ResolveApprovalResponse(resolved=True, outcome=outcome)
    if not broker.resolve(request_id, response):
        pending_ids = [p.request.request_id for p in broker.pending()]
        raise HTTPException(
            status_code=404,
            detail={"error": f"unknown, already resolved, or expired approval '{request_id}'", "pending": pending_ids},
        )
    return ResolveApprovalResponse(resolved=True)


def _instance_that_asked(request_id: str) -> str | None:
    """For an async approval. When nobody can tell, that is all the same only where nothing
    has ever moved."""
    run_id, named = get_broker().asked_by(request_id)
    known, instance = _instance_of_a_call(run_id, named)
    if not known and not Volume(HISTORIES_DIR).nothing_moved():
        raise _not_here_http(Unclear(
            f"the approved call does not run: the record of run {gate.short(run_id)} is gone, so nobody "
            "can tell which instance asked, and if that one may run here. Deny it and start the run again",
            run_id=run_id))
    return instance if instance is not None and _INSTANCE_RE.fullmatch(instance) else None


def _instance_of_a_call(run_id: str | None, named: str | None) -> tuple[bool, str | None]:
    """And if that is certain. The run's record says it: a harness names a run without
    history after itself, also when it is one of a named instance. The store keeps only so
    many records."""
    if not run_id or run_id.startswith(MAINTENANCE):
        return True, named
    record = _run_store.get(run_id) if _run_store is not None else None
    return record is not None, record.instance if record is not None else named


def approved_calls_in_the_way(instance: str) -> list[str]:
    """Of a move of the instance: async approvals that wait, and approved calls that run.
    One without the record of its run can be for any instance, and holds the lock of none."""
    found = []
    for request_id, (run_id, named) in get_broker().open_calls().items():
        known, asked = _instance_of_a_call(run_id, named)
        if not known:
            found.append(f"approval {gate.short(request_id)} waits or runs, and nobody can tell which instance asked")
        elif asked == instance:
            found.append(f"approval {gate.short(request_id)} of this instance waits or runs")
    return found


@app.get("/approvals/{request_id}/outcome", dependencies=[_internal_auth])
async def approval_outcome(request_id: str):
    """A resolved async approval's outcome (e.g. for a client whose POST timed
    out while the approved call ran). The last few hundred are kept, in
    memory: a restart forgets them."""
    outcome = get_broker().outcome(request_id)
    if outcome is None:
        raise HTTPException(status_code=404, detail=f"no outcome for approval '{request_id}'")
    return outcome


@app.post("/run/stream", dependencies=[_internal_auth])
async def run_stream(request: RunRequest):
    """
    Streaming variant of /run for interactive and hybrid agents.
    Returns a text/event-stream response.
    """
    if not _model_ready():
        raise HTTPException(status_code=503, detail="Agent not ready")
    _raise_if_daily_budget_exceeded()

    instance = request.effective_instance()
    # Held for the life of the stream: the generator below releases it, and
    # its finally runs on client disconnect too (GeneratorExit).
    release = _admit_or_429(instance)
    record = None

    try:
        prompt = _apply_trigger_prompt(request.prompt)
        history_instance = instance or DEFAULT_INSTANCE

        record = (
            _start_run(
                agent_name=_profile.name,
                trigger="http",
                prompt=prompt,
                use_history=request.use_history,
                instance=instance,
            )
            if _run_store is not None and _profile is not None
            else None
        )

        live = _live_run(record)
        try:
            memory_text = await live.step(_memory_context(
                instance=instance, run_id=record.run_id if record is not None else None,
                trigger="http", prompt=prompt))
        except RunCancelled as e:
            await _record_cut(record, live)
            raise _stopped_409(e) from None
        except Exception as e:
            await _record_failed(record, live, e, instance=instance)
            raise
        turn = HarnessTurn(
            prompt=prompt,
            instance=history_instance,
            use_history=request.use_history,
            run_id=record.run_id if record is not None else None,
            extra_instructions=memory_text,
        )
        live.turn = turn
        harness = _model_harness()
    except BaseException:
        release()
        if record is not None:
            _retire_run(record.run_id)
        raise

    chunks: list[str] = []
    stream = TaskStream()

    async def _drive():
        async with harness.stream(turn) as deltas:
            async for chunk in deltas:
                chunks.append(chunk)
                stream.push(chunk)
            return deltas.result

    async def _run_stream():
        """The turn, in a task of its own: it owns the run until everything
        of it has ended, whatever becomes of the response that reads it."""
        # §18.2: streaming runs get the same run-span/context wrapper as
        # ordinary runs — identity stamped on every child span.
        run_ctx = (
            _telemetry.run_span(
                "agent run",
                run_id=record.run_id if record is not None else uuid.uuid4().hex,
                trigger="http",
                tier="model",
            )
            if _telemetry is not None
            else nullcontext()
        )
        try:
            with run_ctx as run_span:
                try:
                    result = await live.step(_drive())
                except RunCancelled as e:
                    await _record_cut(record, live, output="".join(chunks), timings=e.timings)
                    raise
                except Exception as e:
                    await _record_failed(record, live, e, instance=instance,
                                         output="".join(chunks))
                    raise
                output = "".join(chunks)
                if record is not None and _run_store is not None:
                    usage, tool_calls = result.usage, result.tool_calls
                    _finish_run(
                        record,
                        status="succeeded",
                        output=output,
                        usage=usage,
                        tool_calls=tool_calls,
                        tool_call_count=len(tool_calls),
                        tool_call_failures=sum(1 for c in tool_calls if not c.ok),
                        timings=getattr(result, "timings", None),
                        session_rotated=getattr(result, "session_rotated", None),
                    )
                    _write_model_run_events(
                        record.run_id, tool_calls=tool_calls, usage=usage, output=output
                    )
                    _record_audio_artifacts(record.run_id)
                    if _memory is not None:
                        await _memory.finish_turn(
                            instance=instance, run_id=record.run_id,
                            trigger="http", status="succeeded", summary=output,
                        )
                    if _bridge_memory is not None:
                        await _bridge_memory.finish(instance=instance, run_id=record.run_id,
                                                    output=output, status="succeeded")
                    if run_span is not None and usage is not None:
                        if usage.input_tokens:
                            run_span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
                        if usage.output_tokens:
                            run_span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
                return result
        finally:
            if record is not None:
                _retire_run(record.run_id)
            release()

    task = _spawn_background(_run_stream())
    # Retrieved here too: after a disconnect nobody reads how it ended.
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    stream.attach(task)

    async def event_stream():
        try:
            async for chunk in stream:
                yield f"data: {chunk}\n\n"
        except RunCancelled:
            # No [DONE]: the reply is not complete.
            yield "event: cancelled\ndata:\n\n"
        else:
            yield "data: [DONE]\n\n"
        finally:
            # The client went away: end the turn. Its task sees it through.
            if not task.done() and live.cut_short() and record is not None:
                _cut_run(record.run_id)

    headers = {"X-Miragen-Run-Id": record.run_id} if record is not None else None
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)
