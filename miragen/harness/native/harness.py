"""The native harness as the app tier sees it: turns, sessions, their files.

One session per instance (or per one-off run) is one directory; the loop works
on it (loop.py) and everything it needs to go on is in there (log.py)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from miragen.harness.base import (
    EXIT_ERROR, EXIT_TIMEOUT, EXIT_USAGE_LIMIT, HarnessResult, HarnessTurn, InstanceBusyError,
    TaskStream, TurnStopped, cuttable,
)
from miragen.harness.gateway import ToolGateway, TurnLog
from miragen.harness import preflight
from miragen.harness.native import log as logs
from miragen.harness.native import parts
from miragen.harness.native.calls import check_defaults, serve
from miragen.harness.native.clock import Limits
from miragen.harness.native.log import Log, Stopped, Story
from miragen.harness.native.loop import ENDING_S, Turn
from miragen.harness.native.parts import NAME
from miragen.harness.native.running import call_plugin, fault
from miragen.harness.procs import ended
from miragen.harness.served import ServedLedger
from miragen.harness.timing import APPROVAL, MODEL, TOOL, TurnTimer
from miragen.models import AgentProfile
from miragen.voice import with_voice_guidance

logger = logging.getLogger("miragen.native")

CLOSE_TIMEOUT_S = 10.0
TOOLS_LISTED_MAX, TOOL_NAME_MAX = 200, 80  # of one event, as in Claude Code's harness
# The run record has a few words that all harnesses share; the session's log and
# the message say it more exactly.
EXIT_REASONS = {"budget": EXIT_USAGE_LIMIT, "max_steps": EXIT_USAGE_LIMIT,
                "turn_timeout": EXIT_TIMEOUT}


_CAPS = {"calls": "MIRAGEN_NATIVE_MAX_CALLS_PER_REPLY",
         "approval_s": "MIRAGEN_NATIVE_MAX_APPROVAL_WAIT_S",
         "log_bytes": "MIRAGEN_NATIVE_LOG_MAX_BYTES"}


@dataclass
class NativeSettings:
    home: Path
    records: Path  # the run store's directory
    turn_timeout_s: float = 600.0
    files_max_bytes: int = logs.FILES_MAX_BYTES  # of one session's saved texts
    # Limits.calls, .approval_s and .log_bytes, where they are not the default.
    caps: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_env(cls, *, runs_root: Path) -> NativeSettings:
        env = os.environ
        return cls(home=Path(env.get("MIRAGEN_NATIVE_HOME") or runs_root / "harness" / NAME),
                   records=runs_root,
                   turn_timeout_s=float(env.get("MIRAGEN_NATIVE_TURN_TIMEOUT_S", "600")),
                   files_max_bytes=int(env.get("MIRAGEN_NATIVE_FILES_MAX_BYTES")
                                       or logs.FILES_MAX_BYTES),
                   caps={name: int(env[variable]) for name, variable in _CAPS.items()
                         if env.get(variable)})

    def session(self, instance: str) -> Path:
        return self.home / "sessions" / instance

    def one_off(self, run_id: str) -> Path:
        return self.home / "runs" / run_id


class NativeHarness:
    name = NAME
    native_capabilities: frozenset[str] = frozenset()

    def __init__(self, profile: AgentProfile, gateway: ToolGateway, settings: NativeSettings, *,
                 profile_dir: Path | None = None, system_guidance: str | None = None,
                 served: ServedLedger | None = None):
        assert profile.spec is not None
        self.profile, self.gateway, self.settings, self.served = profile, gateway, settings, served
        harness, limits = profile.spec.harness, profile.limits
        self.parts = parts.load(profile, profile_dir or Path.cwd())
        for tool in self.parts.tools.values():
            gateway._add_local(tool.name, serve(tool), runtime=True)
        check_defaults(gateway)
        if open_tools := parts.ungated(profile, self.parts):
            logger.warning("no approval_required rule matches these tools of plugins: %s",
                           ", ".join(open_tools))
        self._system = self.parts.system(
            with_voice_guidance(profile.spec.instructions or "", system_guidance))
        self._limits = Limits(
            turn_s=(harness.turn_timeout_s if harness is not None else None)
            or settings.turn_timeout_s,
            steps=profile.spec.max_steps, tokens=limits.tokens_per_run if limits else None,
            metered=bool(limits and (limits.tokens_per_run or limits.tokens_per_day)),
            **settings.caps)
        self._start = logs.next_start(settings.home)
        self._digests: dict[str, str | None] = {}  # of each session's log, after its last turn here
        # What session_info says of a log: its name and size, and that. In memory only:
        # a file could be changed by a tool that has a shell.
        self._known: dict[str, tuple[str, int, dict[str, Any]]] = {}
        self._busy: set[str] = set()
        self._rotating: dict[str, asyncio.Event] = {}  # set when it is over
        self._logs: dict[str, Log] = {}  # of the sessions with a turn, once they are open
        self.on_lifecycle: Callable[..., Any] | None = None
        self.on_run_event: Callable[[str, dict[str, Any]], None] | None = None  # set by the app

    # ── turns ────────────────────────────────────────────────────────────
    async def run(self, turn: HarnessTurn) -> HarnessResult:
        return await cuttable(turn, self._turn(turn, None))

    @contextlib.asynccontextmanager
    async def stream(self, turn: HarnessTurn) -> AsyncIterator[TaskStream]:
        stream = TaskStream()
        task = asyncio.create_task(cuttable(turn, self._turn(turn, stream.push)))
        stream.attach(task)
        try:
            yield stream
        finally:
            if not task.done():
                task.cancel()
                await ended(task)

    async def _turn(self, turn: HarnessTurn, on_text: Callable[[str], None] | None) -> HarnessResult:
        kept = turn.instance if turn.use_history and turn.instance else None
        key = kept or f"run-{turn.run_id or uuid.uuid4().hex}"
        folder = self.settings.session(kept) if kept else self.settings.one_off(key)
        while key in self._rotating:  # its hooks may need a while, and it is soon over
            await self._rotating[key].wait()
        self._not_busy(key)
        timer = TurnTimer(NAME)
        timer.instance, timer.model = key, self.parts.facts.model
        timer.effort = turn.effort or self.parts.effort
        timer.observe(MODEL, TOOL, APPROVAL)
        self._busy.add(key)
        try:
            if kept is None:
                await asyncio.to_thread(self._sweep)
            with self.gateway.turn(key, turn.run_id, secret_env=turn.secret_env) as served:
                output = await self._on_session(turn, key, folder, served, timer)
        except Stopped as exc:
            raise TurnStopped(exc.reason, str(exc), timings=timer.as_dict(),
                              exit_reason=EXIT_REASONS.get(exc.reason, EXIT_ERROR)) from exc
        except Exception as exc:
            exc.timings = timer.as_dict()  # type: ignore[attr-defined]
            raise
        finally:
            self._busy.discard(key)
        if kept and self.served is not None:
            self.served.mark(kept, NAME, self._seq(kept, folder))
        if on_text is not None:
            on_text(output)
        assert turn.partial.result is not None
        return turn.partial.result

    def _sweep(self) -> None:
        """Delete what one-off runs left whose run record is gone."""
        runs = {path.stem.rpartition("-")[2] for path in self.settings.records.glob("*.json")}
        for folder in self.settings.one_off("run-x").parent.glob("run-*"):
            if folder.name not in self._busy and folder.name[4:12] not in runs:
                shutil.rmtree(folder, ignore_errors=True)

    async def _on_session(self, turn: HarnessTurn, key: str, folder: Path, served: TurnLog,
                          timer: TurnTimer) -> str:
        work: Turn | None = None
        output = ""

        def settled() -> None:
            turn.partial.settled = True  # a cancellation comes too late now

        def listed(names: list[str], silent: list[str]) -> None:
            if turn.run_id is not None and self.on_run_event is not None:
                self.on_run_event(turn.run_id, {
                    "type": "tools.listed", "count": len(names),
                    "tools": [name[:TOOL_NAME_MAX] for name in names[:TOOLS_LISTED_MAX]],
                    "omitted": max(0, len(names) - TOOLS_LISTED_MAX), "unavailable": silent})

        def checked(started: bool, took_s: float) -> None:
            """Here a turn starts as long as there is any tool. What is missing
            is a failed check all the same."""
            if turn.run_id is not None and self.on_run_event is not None:
                self.on_run_event(turn.run_id, preflight.event(
                    self.gateway.server_checks(key), took_s, started=started))
        try:
            async with self._session(key, folder, keep=folder == self.settings.session(key)) as log:
                work = self._work(key, log, served, timer, effort=turn.effort, on_answer=settled,
                                  on_tools=listed, on_checked=checked)
                output = await work.run(turn.prompt, turn.extra_instructions, turn.mirarun)
            return output
        finally:
            _harvest(served, timer)
            if work is not None:  # also when it was cancelled or stopped
                turn.partial.result = HarnessResult(
                    output=output or work.last_text, usage=work.run_usage(),
                    tool_calls=list(served.calls), timings=timer.as_dict())

    def _work(self, key: str, log: Log, served: TurnLog, timer: TurnTimer, **more: Any) -> Turn:
        return Turn(profile=self.profile, parts=self.parts, system=self._system, log=log,
                    gateway=self.gateway, served=served, limits=self._limits, instance=key,
                    timer=timer, **more)

    @contextlib.asynccontextmanager
    async def _session(self, key: str, folder: Path, *, keep: bool) -> AsyncIterator[Log]:
        """The session's log, held for this turn. Read in a thread, because a long
        one takes a while; and to the end even if the turn is cancelled meanwhile,
        so that nobody is left holding the session."""
        opening = asyncio.create_task(asyncio.to_thread(
            Log, folder, self._start, digest=self._digests.get(key),
            files_max=self.settings.files_max_bytes))
        try:
            await ended(opening)
            self._logs[key] = opening.result()
            yield opening.result()
        finally:
            self._logs.pop(key, None)
            if opening.exception() is None:
                log = opening.result()
                digest = log.close()
                if keep:
                    self._digests[key] = digest
                    self._known[key] = (log.path.name, log.size, _says(log))

    async def aclose(self) -> None:
        for name, close in self.parts.closers:
            try:
                await call_plugin(close, timeout_s=CLOSE_TIMEOUT_S)
            except Exception as exc:
                logger.warning("plugin '%s' did not close: %s", name, fault(exc))

    def status(self) -> dict[str, Any]:
        return {"running": sorted(self._busy), "plugins": {
            found.plugin.name: f"{found.package} {found.version}" for found in self.parts.plugins}}

    # ── sessions ─────────────────────────────────────────────────────────
    def _seq(self, instance: str, folder: Path) -> int:
        """The number of the conversation, never one another harness had."""
        files = logs.log_files(folder)
        own = logs.number(files[-1]) if files else 1
        return self.served.seq_for(instance, NAME, own) if self.served is not None else own

    def session_seq(self, instance: str) -> int:
        """For what only needs the number, and may ask at each call of a tool."""
        return self._seq(instance, self.settings.session(instance))

    def session_info(self, instance: str) -> dict | None:
        folder = self.settings.session(instance)
        files = logs.log_files(folder)
        switched = self.served is not None and self.served.switched(instance, NAME)
        if not files:
            return {"seq": self._seq(instance, folder), "turns": 0, "compactions": 0,
                    "context_tokens": 0, "rotation_pending": False, "fresh": True,
                    "maintenance_running": False, "harness": NAME} if switched else None
        return {"seq": self._seq(instance, folder), **self._story(instance, files[-1]),
                "compactions": 0, "rotation_pending": False, "maintenance_running": False,
                "harness": NAME} | ({"fresh": True} if switched else {})

    async def read_session(self, instance: str) -> None:
        """Before session_info: read a log that this process does not know yet, or that
        a turn did not bring to its end, in a thread. It can be long."""
        files = logs.log_files(self.settings.session(instance))
        if files and instance not in self._busy and not self._is_known(instance, files[-1]):
            said = await asyncio.to_thread(_read, files[-1])
            if instance not in self._busy:
                self._known[instance] = said

    def _is_known(self, instance: str, path: Path) -> bool:
        return self._known.get(instance, ())[:2] == (path.name, path.stat().st_size)

    def _story(self, instance: str, path: Path) -> dict[str, Any]:
        if (log := self._logs.get(instance)) is not None:
            return _says(log)
        if instance not in self._busy and not self._is_known(instance, path):
            self._known[instance] = _read(path)
        name, _, says = self._known.get(instance, ("", 0, {}))
        # A turn is just reading it, and then this is as it was before.
        return says if name == path.name else _says(
            Story(), error="the session's log is being read")

    async def rotate(self, instance: str, reason: str = "requested") -> dict:
        """The next message starts a new conversation, with empty plugin
        states. The old log stays, with an ending for each call and turn that had
        none: the new one knows nothing of them."""
        folder = self.settings.session(instance)
        if not logs.log_files(folder):
            raise KeyError(instance)
        self._not_busy(instance)
        self._busy.add(instance)
        self._rotating[instance] = over = asyncio.Event()
        try:
            try:
                async with self._session(instance, folder, keep=False) as log:
                    if log.open or log.running or log.owed:
                        await self._work(instance, log, TurnLog(run_id=None), TurnTimer(NAME)
                                         ).catch_up(time.monotonic() + ENDING_S)
            except Exception as exc:  # what cannot be read or worked on is left as it is
                logger.warning("rotating a session: what its log left open stays so: %s",
                               exc if isinstance(exc, Stopped) else fault(exc))
            await asyncio.to_thread(logs.rotate, folder, self._start)
        except Stopped as exc:
            raise InstanceBusyError(str(exc)) from exc
        finally:
            self._busy.discard(instance)
            del self._rotating[instance]
            over.set()
        self._digests.pop(instance, None)
        self._known.pop(instance, None)
        if self.on_lifecycle is not None:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "closed", {"reason": reason})
        return self.session_info(instance) or {}

    async def forget(self, instance: str) -> list[str]:
        self._not_busy(instance)
        self._digests.pop(instance, None)
        self._known.pop(instance, None)
        if self.served is not None:
            self.served.forget(instance)
        return await asyncio.to_thread(purge_instance, self.settings, instance)

    def _not_busy(self, instance: str) -> None:
        if instance in self._busy:
            raise InstanceBusyError(f"instance '{instance}' has a running turn")


def _read(path: Path) -> tuple[str, int, dict[str, Any]]:
    size = path.stat().st_size
    try:
        return path.name, size, _says(logs.read(path))
    except Stopped as exc:
        return path.name, size, _says(Story(), error=str(exc))


def _says(story: Story, **more: Any) -> dict[str, Any]:
    return {"turns": story.turns, "context_tokens": story.context_tokens,
            "fresh": not story.turns, "plugins": {
                name: value for name, (_, value) in sorted(story.states.items())}, **more}


def purge_instance(settings: NativeSettings, instance: str) -> list[str]:
    folder = settings.session(instance)
    if not folder.is_dir():
        return []
    try:
        with logs.locked(folder):
            if folder.is_symlink():  # somebody put it elsewhere, and keeps what is there
                folder.unlink()
            else:
                shutil.rmtree(folder)
    except Stopped as exc:
        raise InstanceBusyError(str(exc)) from exc
    return ["session"]


def _harvest(served: TurnLog, timer: TurnTimer) -> None:
    """The tool and approval times the gateway measured."""
    for wait in served.approval_waits:
        timer.add("approval_wait", wait["start"], wait.get("end") or time.monotonic(),
                  tool=wait["tool"], unfinished=None if "end" in wait else True)
    for t in served.timings:
        timer.add("tool_call", t["start"], t.get("end") or time.monotonic(), tool=t["tool"],
                  upstream=t["upstream"], ok=t.get("ok"), connect_ms=t.get("connect_ms"),
                  call_ms=t.get("call_ms"), unfinished=None if t.get("end") else True)
