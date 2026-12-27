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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miragen.harness.base import (
    HarnessResult, HarnessTurn, InstanceBusyError, TaskStream, TurnStopped, cuttable,
)
from miragen.harness.gateway import ToolGateway, TurnLog
from miragen.harness.native import log as logs
from miragen.harness.native import parts
from miragen.harness.native.calls import serve
from miragen.harness.native.hooks import call_plugin
from miragen.harness.native.log import Log, Stopped
from miragen.harness.native.loop import Limits, Turn
from miragen.harness.procs import ended
from miragen.harness.served import ServedLedger
from miragen.harness.timing import APPROVAL, MODEL, TOOL, TurnTimer
from miragen.models import AgentProfile
from miragen.voice import with_voice_guidance

logger = logging.getLogger("miragen.native")

NAME = "native"
CLOSE_TIMEOUT_S = 10.0


@dataclass
class NativeSettings:
    home: Path
    records: Path  # the run store's directory
    turn_timeout_s: float = 600.0

    @classmethod
    def from_env(cls, *, runs_root: Path) -> NativeSettings:
        env = os.environ
        return cls(home=Path(env.get("MIRAGEN_NATIVE_HOME") or runs_root / "harness" / NAME),
                   records=runs_root,
                   turn_timeout_s=float(env.get("MIRAGEN_NATIVE_TURN_TIMEOUT_S", "600")))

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
        harness = profile.spec.harness
        self.parts = parts.load(profile, profile_dir or Path.cwd())
        for tool in self.parts.tools.values():
            gateway._add_local(tool.name, serve(tool), runtime=True)
        if open_tools := parts.ungated(profile, self.parts):
            logger.warning("no approval_required rule matches these tools of plugins: %s",
                           ", ".join(open_tools))
        self._system = self.parts.system(
            with_voice_guidance(profile.spec.instructions or "", system_guidance))
        self._limits = Limits(
            turn_s=(harness.turn_timeout_s if harness is not None else None)
            or settings.turn_timeout_s,
            steps=profile.spec.max_steps,
            tokens=profile.limits.tokens_per_run if profile.limits is not None else None)
        self._start = logs.next_start(settings.home)
        self._digests: dict[str, str] = {}  # of each session's log, after its last turn here
        self._busy: set[str] = set()
        self._infos: dict[str, tuple[Path, int, dict[str, Any]]] = {}
        self.on_lifecycle: Callable[..., Any] | None = None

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
        if key in self._busy:
            raise InstanceBusyError(f"instance '{key}' has a running turn")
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
            raise TurnStopped(exc.reason, str(exc), timings=timer.as_dict()) from exc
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
        log = Log(folder, self._start, digest=self._digests.get(key))
        work: Turn | None = None
        output = ""
        try:
            work = Turn(profile=self.profile, parts=self.parts, system=self._system, log=log,
                        gateway=self.gateway, served=served, limits=self._limits,
                        instance=key, timer=timer, effort=turn.effort)
            output = await work.run(turn.prompt, turn.extra_instructions, turn.mirarun)
            return output
        finally:
            digest = log.close()
            if turn.use_history and turn.instance:
                self._digests[key] = digest
            _harvest(served, timer)
            if work is not None:  # also when it was cancelled or stopped
                turn.partial.result = HarnessResult(
                    output=output or work.last_text, usage=work.run_usage(),
                    tool_calls=list(served.calls), timings=timer.as_dict())

    async def aclose(self) -> None:
        for name, close in self.parts.closers:
            try:
                await call_plugin(close, timeout_s=CLOSE_TIMEOUT_S)
            except Exception as exc:
                logger.warning("plugin '%s' did not close: %s", name, exc)

    def status(self) -> dict[str, Any]:
        return {"running": sorted(self._busy), "plugins": {
            found.plugin.name: found.version for found in self.parts.plugins}}

    # ── sessions ─────────────────────────────────────────────────────────
    def _seq(self, instance: str, folder: Path) -> int:
        """The number of the conversation, never one another harness had."""
        files = logs.log_files(folder)
        own = logs.number(files[-1]) if files else 1
        return self.served.seq_for(instance, NAME, own) if self.served is not None else own

    def session_info(self, instance: str) -> dict | None:
        folder = self.settings.session(instance)
        files = logs.log_files(folder)
        switched = self.served is not None and self.served.switched(instance, NAME)
        if not files:
            return {"seq": self._seq(instance, folder), "turns": 0, "compactions": 0,
                    "context_tokens": 0, "rotation_pending": False, "fresh": True,
                    "maintenance_running": False, "harness": NAME} if switched else None
        return {"seq": self._seq(instance, folder), **self._summary(instance, files[-1]),
                "compactions": 0, "rotation_pending": False, "maintenance_running": False,
                "harness": NAME} | ({"fresh": True} if switched else {})

    def _summary(self, instance: str, path: Path) -> dict[str, Any]:
        """What the log says about the session; read again only when it grew."""
        size = path.stat().st_size
        known = self._infos.get(instance)
        if known is None or known[:2] != (path, size):
            try:
                story = logs.read(path)
                info = {"turns": story.turns, "context_tokens": story.context_tokens,
                        "fresh": not story.turns, "plugins": {
                            name: value for name, (_, value) in sorted(story.states.items())}}
            except Stopped as exc:
                info = {"turns": 0, "context_tokens": 0, "fresh": True, "error": str(exc)}
            known = self._infos[instance] = (path, size, info)
        return known[2]

    async def rotate(self, instance: str, reason: str = "requested") -> dict:
        """The next message starts a new conversation, with empty plugin
        states. The old log stays."""
        folder = self.settings.session(instance)
        if not logs.log_files(folder):
            raise KeyError(instance)
        self._not_busy(instance)
        try:
            logs.rotate(folder, self._start)
        except Stopped as exc:
            raise InstanceBusyError(str(exc)) from exc
        self._digests.pop(instance, None)
        if self.on_lifecycle is not None:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "closed", {"reason": reason})
        return self.session_info(instance) or {}

    async def forget(self, instance: str) -> list[str]:
        self._not_busy(instance)
        self._digests.pop(instance, None)
        self._infos.pop(instance, None)
        if self.served is not None:
            self.served.forget(instance)
        try:
            return await asyncio.to_thread(purge_instance, self.settings, instance)
        except Stopped as exc:
            raise InstanceBusyError(str(exc)) from exc

    def _not_busy(self, instance: str) -> None:
        if instance in self._busy:
            raise InstanceBusyError(f"instance '{instance}' has a running turn")


def purge_instance(settings: NativeSettings, instance: str) -> list[str]:
    folder = settings.session(instance)
    if not folder.is_dir():
        return []
    with logs.locked(folder):
        shutil.rmtree(folder)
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
