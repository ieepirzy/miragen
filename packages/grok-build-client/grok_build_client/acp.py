"""ACP stdio transport: long-lived `grok agent stdio` JSON-RPC client.

Zero third-party deps. Implements the subset miragen needs:
initialize → authenticate → session/new → session/prompt, plus
session/update notifications and session/request_permission for host gates.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import os
import re
import signal
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from grok_build_client.normalize import normalize_acp_update
from grok_build_client.util import resolve_grok_bin

PermissionDecision = Literal["allow", "deny"]

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# How long a dead agent's stderr / exit status may take to land after stdout EOF.
_DEATH_GRACE_S = 1.0
# JSON-RPC "invalid params": the answer to a request whose params have the
# wrong shape.
_INVALID_PARAMS = -32602


class AcpRequestError(RuntimeError):
    """The agent answered a request with a JSON-RPC error (as opposed to going
    away, which is a ConnectionError). `code` is the JSON-RPC error code."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class AcpAuthError(RuntimeError):
    """The agent is not logged in (strict_auth)."""


def permission_outcome(params: dict[str, Any], decision: str) -> dict[str, Any]:
    """ACP RequestPermissionOutcome for a decision.

    The agent offers `options` ({optionId, kind}); the client answers
    {"outcome": "selected", "optionId": ...} with an option of the matching
    kind, preferring the once-only variant, or {"outcome": "cancelled"} when
    no option fits — never a bare allow/reject string (grok rejects those as
    "unknown permission option")."""
    want = ("allow_once", "allow_always") if decision == "allow" else ("reject_once", "reject_always")
    options = [o for o in (params.get("options") or []) if isinstance(o, dict)]
    for kind in want:
        for option in options:
            if option.get("kind") == kind and option.get("optionId"):
                return {"outcome": "selected", "optionId": option["optionId"]}
    return {"outcome": "cancelled"}
PermissionHandler = Callable[[dict[str, Any]], PermissionDecision | Awaitable[PermissionDecision]]


@dataclass
class AcpSession:
    """One ACP agent process (stdio). Use as an async context manager."""

    grok_bin: str | None = None
    grok_home: str | None = None
    always_approve: bool = True
    model: str | None = None
    env: Mapping[str, str] | None = None
    permission_handler: PermissionHandler | None = None
    # Extra `grok agent` options (before the mode), e.g. ["--agent-profile", path].
    extra_args: list[str] = field(default_factory=list)
    # Working directory of the agent process.
    cwd: str | None = None
    # Raise AcpAuthError when authentication fails instead of carrying on and
    # failing later at session/new (the historical, lenient behaviour).
    strict_auth: bool = False
    # Test seam: inject a pre-built (reader, writer, kill) triple instead of spawning.
    _transport_factory: Callable[[], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter, Callable[[], None]]]] | None = None

    _proc: asyncio.subprocess.Process | None = field(default=None, init=False, repr=False)
    _reader: asyncio.StreamReader | None = field(default=None, init=False, repr=False)
    _writer: asyncio.StreamWriter | None = field(default=None, init=False, repr=False)
    _kill: Callable[[], None] | None = field(default=None, init=False, repr=False)
    _next_id: int = field(default=1, init=False, repr=False)
    _pending: dict[int, asyncio.Future[Any]] = field(default_factory=dict, init=False, repr=False)
    _updates: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue, init=False, repr=False)
    _reader_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    # The session/prompt request in flight per session, until the agent ends it.
    _prompts: dict[str, asyncio.Task[Any]] = field(default_factory=dict, init=False, repr=False)
    _stderr_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _stderr_tail: collections.deque = field(default_factory=lambda: collections.deque(maxlen=50), init=False, repr=False)
    # Every stderr line ever read (the tail keeps only the last 50): a mark
    # taken from it says which tail lines came later, repeats included.
    _stderr_count: int = field(default=0, init=False, repr=False)
    # Why the agent went away ("ACP agent closed (exit N); stderr: ..."), once it has.
    close_reason: str | None = field(default=None, init=False)
    # How long start() took: process spawn, then the ACP initialize handshake (ms).
    start_timings: dict = field(default_factory=dict, init=False)
    # Each session's live options as the agent last listed them (ACP
    # `configOptions`: from session/new, session/load, a set_config_option
    # answer or a `config_option_update` notification), by session id. A
    # session the agent listed none for is absent.
    config_options: dict[str, list[dict[str, Any]]] = field(default_factory=dict, init=False)
    # The `value` shape this agent took in session/set_config_option: False
    # = the bare id (ACP's schema), True = wrapped as {"value": id} (grok's
    # user guide example). None until a change has been answered.
    _config_value_wrapped: bool | None = field(default=None, init=False, repr=False)

    async def __aenter__(self) -> "AcpSession":
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def start(self) -> None:
        if self._reader is not None:
            return
        t0 = time.monotonic()
        if self._transport_factory is not None:
            self._reader, self._writer, self._kill = await self._transport_factory()
        else:
            await self._spawn()
        t1 = time.monotonic()
        self.start_timings["spawn_ms"] = round((t1 - t0) * 1000, 1)
        self._reader_task = asyncio.create_task(self._read_loop(), name="grok-acp-reader")
        await self._handshake()
        self.start_timings["initialize_ms"] = round((time.monotonic() - t1) * 1000, 1)

    async def _spawn(self) -> None:
        grok = resolve_grok_bin(self.grok_bin)
        if not grok:
            raise FileNotFoundError(
                "grok CLI not found on PATH (set GROK_BIN or install Grok Build)"
            )
        argv = [grok, "agent"]
        if self.always_approve:
            argv.append("--always-approve")
        if self.model:
            argv.extend(["-m", self.model])
        argv.extend(self.extra_args)
        argv.extend(["--no-leader", "stdio"])

        env = dict(self.env) if self.env is not None else os.environ.copy()
        if self.grok_home:
            env["GROK_HOME"] = self.grok_home

        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self.cwd,
            start_new_session=True,
            limit=16 * 1024 * 1024,
        )
        assert proc.stdin and proc.stdout and proc.stderr
        self._proc = proc
        self._reader = proc.stdout
        # StreamWriter-like wrapper around stdin
        self._writer = proc.stdin  # type: ignore[assignment]

        def _kill() -> None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)

        self._kill = _kill
        # stderr must be drained: a chatty agent filling the pipe blocks.
        self._stderr_task = asyncio.create_task(self._drain_stderr(proc.stderr))

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        with contextlib.suppress(Exception):
            while True:
                line = await stream.readline()
                if not line:
                    return
                self._stderr_tail.append(line.decode(errors="replace").rstrip())
                self._stderr_count += 1

    def stderr_tail(self) -> list[str]:
        """The agent's last stderr lines, for diagnostics."""
        return list(self._stderr_tail)

    def stderr_mark(self) -> int:
        """A position in the agent's stderr, for stderr_since()."""
        return self._stderr_count

    def stderr_since(self, mark: int) -> list[str]:
        """The stderr lines read after `mark` was taken, as far as the bounded
        tail still holds them (the oldest go first when more than 50 came)."""
        new = self._stderr_count - mark
        if new <= 0:
            return []
        tail = list(self._stderr_tail)
        return tail[-new:] if new < len(tail) else tail

    @property
    def alive(self) -> bool:
        return (self._reader_task is not None and not self._reader_task.done()
                and not self._closed)

    async def _handshake(self) -> None:
        init = await self.request("initialize", {
            "protocolVersion": 1,
            # No client-side filesystem or terminal: this client implements
            # neither, and an agent told otherwise would send requests that
            # never get an answer.
            "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            },
            "clientInfo": {"name": "grok-build-client", "version": "0.2.0"},
        })
        methods = {
            (m.get("id") if isinstance(m, dict) else None)
            for m in (init.get("authMethods") or [])
            if isinstance(m, dict)
        }
        # Prefer cached subscription token; fall back to API key auth method id.
        # Read the child's effective env, not ours: a caller that stripped
        # XAI_API_KEY from `env` (subscription-only) must not be switched to
        # the metered API-key method because the parent still has it set.
        effective_env = self.env if self.env is not None else os.environ
        if effective_env.get("XAI_API_KEY") and "xai.api_key" in methods:
            method_id = "xai.api_key"
        elif "cached_token" in methods:
            method_id = "cached_token"
        elif methods:
            method_id = next(iter(x for x in methods if x))
        else:
            method_id = "cached_token"
        self.auth_method = method_id
        try:
            await self.request("authenticate", {
                "methodId": method_id,
                "_meta": {"headless": True},
            })
        except Exception as exc:
            if self.strict_auth:
                raise AcpAuthError(
                    f"grok agent authentication ({method_id}) failed: {exc}. "
                    "Log in once into this GROK_HOME (grok login --device-code)."
                ) from exc
            # Lenient mode: some agent builds auto-auth from GROK_HOME.

    async def session_new(
        self,
        cwd: str,
        *,
        mcp_servers: list[dict[str, Any]] | None = None,
        yolo: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "cwd": cwd,
            "mcpServers": mcp_servers or [],
        }
        _meta = dict(meta or {})
        if yolo is None:
            yolo = self.always_approve
        if yolo:
            _meta.setdefault("yoloMode", True)
        if _meta:
            body["_meta"] = _meta
        result = await self.request("session/new", body)
        session_id = result.get("sessionId") or result.get("session_id")
        if not session_id:
            raise RuntimeError(f"session/new missing sessionId: {result!r}")
        self._remember_options(str(session_id), result)
        return str(session_id)

    async def session_load(
        self,
        session_id: str,
        cwd: str | None = None,
        *,
        mcp_servers: list[dict[str, Any]] | None = None,
    ) -> str:
        """Resume a stored session. ACP's session/load takes the working
        directory and MCP servers again — a load without them resumes a
        session with no client-provided tools."""
        params: dict[str, Any] = {"sessionId": session_id, "mcpServers": mcp_servers or []}
        if cwd:
            params["cwd"] = cwd
        result = await self.request("session/load", params)
        loaded = str((result or {}).get("sessionId") or session_id)
        self._remember_options(loaded, result)
        return loaded

    async def set_config_option(self, session_id: str, config_id: str, value: str, *,
                                timeout: float = 30) -> list[dict[str, Any]] | None:
        """Change one of a session's live options (ACP
        `session/set_config_option`, e.g. `reasoning_effort`). Returns the
        option list the agent answers with (the complete, updated one), or
        None when it answers without one.

        The value's shape is not settled: ACP's schema has the bare id
        (`"value": "high"`) and so does the table in grok's user guide
        ("Value must be a string id"), while the guide's example wraps it
        (`"value": {"value": "high"}`). So the bare id goes first, and an
        invalid-params answer (-32602) is retried once with the other shape,
        within the same `timeout`. The shape the agent took is kept, so later
        changes send it first. Any other error, or invalid params for both
        shapes, raises AcpRequestError."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        first = bool(self._config_value_wrapped)

        async def send(wrapped: bool) -> list[dict[str, Any]] | None:
            result = await self.request("session/set_config_option", {
                "sessionId": session_id, "configId": config_id,
                "value": {"value": value} if wrapped else value},
                timeout=max(deadline - loop.time(), 0.001))
            self._config_value_wrapped = wrapped
            return self._remember_options(session_id, result)

        try:
            return await send(first)
        except AcpRequestError as exc:
            if exc.code != _INVALID_PARAMS:
                raise
        return await send(not first)

    def _remember_options(self, session_id: str, result: Any) -> list[dict[str, Any]] | None:
        """Keep the option list an answer carries: `configOptions` in an
        object, or the list itself."""
        options = result.get("configOptions") if isinstance(result, dict) else result
        if not isinstance(options, list):
            return None
        options = [o for o in options if isinstance(o, dict)]
        self.config_options[session_id] = options
        return options

    async def cancel(self, session_id: str, *, settle_s: float = 0.0) -> bool:
        """Ask the agent to stop the in-flight turn (ACP session/cancel
        notification); the pending session/prompt then ends 'cancelled'.

        With `settle_s`, also wait up to that long for that ending, which the
        agent sends once it has wound the turn down. A caller about to kill
        the process waits for it: a kill while the agent is still writing the
        session can leave the file half-written, and the next process then
        cannot load it. True when no prompt is left in flight for the
        session."""
        await self._send({"jsonrpc": "2.0", "method": "session/cancel",
                          "params": {"sessionId": session_id}})
        task = self._prompts.get(session_id)
        if task is not None and not task.done() and settle_s > 0:
            await asyncio.wait({task}, timeout=settle_s)
        return task is None or task.done()

    async def prompt(self, session_id: str, text: str) -> AsyncIterator[dict[str, Any]]:
        """Send a prompt; yield normalized updates until the request completes.

        A caller may stop reading early (a turn timeout): the request then
        stays in flight until the agent answers it ('cancelled' after
        cancel()) or goes away, and cancel(settle_s=...) can wait for that."""
        # Drain any stale updates
        while not self._updates.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._updates.get_nowait()

        req_task = asyncio.create_task(self.request("session/prompt", {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": text}],
        }))
        self._prompts[session_id] = req_task

        def _ended(task: asyncio.Task[Any]) -> None:
            if self._prompts.get(session_id) is task:
                del self._prompts[session_id]
            # Retrieved here as well: after an early stop nobody awaits the
            # request, which can still fail (the agent closed), and asyncio
            # would log "Task exception was never retrieved".
            if not task.cancelled():
                task.exception()

        req_task.add_done_callback(_ended)

        while True:
            get_update = asyncio.create_task(self._updates.get())
            try:
                done, _ = await asyncio.wait(
                    {req_task, get_update},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                # Never leave a queue reader behind when the wait is cancelled
                # (a turn timeout): it would swallow a later update.
                if not get_update.done():
                    get_update.cancel()
            if get_update in done:
                item = get_update.result()
                if item is None:
                    # The agent went away: the request is about to say why.
                    await asyncio.wait({req_task})
                else:
                    yield item
            if req_task.done():
                # Flush remaining updates briefly
                while True:
                    try:
                        item = self._updates.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if item is not None:
                        yield item
                try:
                    result = req_task.result()
                except Exception as e:
                    # `code`: the JSON-RPC error code when the agent answered
                    # the prompt with an error; None when it went away.
                    yield {"type": "error", "message": str(e), "code": getattr(e, "code", None)}
                    return
                # Terminal end event with optional usage from result/_meta
                usage = {}
                meta = result.get("_meta") if isinstance(result, dict) else None
                if isinstance(meta, dict) and isinstance(meta.get("usage"), dict):
                    usage = meta["usage"]
                yield {
                    "type": "end",
                    "sessionId": session_id,
                    "stopReason": (result or {}).get("stopReason") if isinstance(result, dict) else None,
                    "usage": usage,
                    "raw": result,
                }
                return

    async def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 3600) -> Any:
        if self._writer is None:
            raise RuntimeError("AcpSession not started")
        if self._reader_task is not None and self._reader_task.done():
            # Nobody is left to read an answer.
            raise ConnectionError(self.close_reason or "ACP agent closed")
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        payload = (json.dumps(msg) + "\n").encode()
        # Process.stdin is a StreamWriter in create_subprocess_exec
        writer = self._writer
        if hasattr(writer, "write"):
            try:
                writer.write(payload)  # type: ignore[union-attr]
                await self._drained(writer)
            except ConnectionError:
                # The agent went away before it read this. The pipe only says
                # "Connection lost"; the read loop finds out why.
                self._pending.pop(req_id, None)
                await asyncio.wait({self._reader_task}, timeout=3 * _DEATH_GRACE_S)  # type: ignore[arg-type]
                raise ConnectionError(self.close_reason or "ACP agent closed") from None
        else:
            raise RuntimeError("ACP writer does not support write()")
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            self._pending.pop(req_id, None)
            raise

    async def _drained(self, writer: Any) -> None:
        """Wait until the agent has read it, or until nobody reads its answers."""
        drain = asyncio.ensure_future(writer.drain())
        try:
            await asyncio.wait({drain, self._reader_task},  # type: ignore[type-var]
                               return_when=asyncio.FIRST_COMPLETED)
            if not drain.done():
                raise ConnectionError
            drain.result()
        finally:
            drain.cancel()

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                raw = await self._reader.readline()
                if not raw:
                    break
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                await self._dispatch(msg)
        finally:
            # Unblock waiters. An agent that died on its own (not close()) gets
            # its exit status and last stderr lines into the error: without
            # them a startup failure is just "ACP agent closed".
            reason = "ACP agent closed"
            try:
                if not self._closed:
                    with contextlib.suppress(Exception):
                        reason = await self._death_reason()
                    self.close_reason = reason
            finally:
                # Always runs, even when a close() cancels the reason-gathering
                # above (CancelledError): waiters must never be left hanging.
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError(reason))
                self._pending.clear()
                self._updates.put_nowait(None)

    async def _death_reason(self) -> str:
        # stdout hit EOF; the stderr drain and the exit status trail it a little.
        if self._stderr_task is not None:
            await asyncio.wait({self._stderr_task}, timeout=_DEATH_GRACE_S)
        code = None
        if self._proc is not None:
            with contextlib.suppress(Exception):
                code = await asyncio.wait_for(self._proc.wait(), timeout=_DEATH_GRACE_S)
        reason = "ACP agent closed" if code is None else f"ACP agent closed (exit {code})"
        tail = [_ANSI.sub("", line).strip() for line in self.stderr_tail()[-5:]]
        tail = [line for line in tail if line]
        if tail:
            reason += f"; stderr: {' | '.join(tail)}"
        return reason

    async def _dispatch(self, msg: dict[str, Any]) -> None:
        # Response to our request
        if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
            fut = self._pending.pop(msg["id"], None)
            if fut is None or fut.done():
                return
            if "error" in msg:
                err = msg["error"]
                detail = err.get("message") if isinstance(err, dict) else str(err)
                code = err.get("code") if isinstance(err, dict) else None
                fut.set_exception(AcpRequestError(
                    detail or "ACP error", code=code if isinstance(code, int) else None,
                    data=err.get("data") if isinstance(err, dict) else None))
            else:
                fut.set_result(msg.get("result") or {})
            return

        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        # Permission request (server → client request with id)
        if method in ("session/request_permission", "request_permission") and "id" in msg:
            decision = await self._decide_permission(params)
            await self._respond(msg["id"], {"outcome": permission_outcome(params, decision)})
            await self._updates.put({
                "type": "permission_request",
                "decision": decision,
                "raw": params,
            })
            return

        # grok 1.0.41 sends usage (response_completed) and compaction
        # (auto_compact_completed) as its own _x.ai/session_notification,
        # same params shape as session/update (observed live).
        if method in ("session/update", "_x.ai/session_notification"):
            update = params.get("update") if isinstance(params.get("update"), dict) else params
            if update.get("sessionUpdate") == "config_option_update" and params.get("sessionId"):
                # Another client (or the agent itself) changed an option.
                self._remember_options(str(params["sessionId"]), update)
                return
            for norm in normalize_acp_update(params):
                await self._updates.put(norm)
            return

        if "id" in msg and method:
            # A request this client doesn't implement: answer it. Dropping it
            # would leave the agent waiting forever.
            await self._send({"jsonrpc": "2.0", "id": msg["id"], "error": {
                "code": -32601, "message": f"method not supported by this client: {method}"}})
            return

        # Other notifications are ignored

    async def _decide_permission(self, params: dict[str, Any]) -> str:
        # Map allow/deny onto ACP outcome strings used by Grok (allow | reject)
        if self.always_approve or self.permission_handler is None:
            return "allow"
        result = self.permission_handler(params)
        if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
            result = await result  # type: ignore[assignment]
        return "allow" if result == "allow" else "reject"

    async def _respond(self, req_id: Any, result: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "id": req_id, "result": result})

    async def _send(self, msg: dict[str, Any]) -> None:
        if self._writer is None:
            return
        self._writer.write((json.dumps(msg) + "\n").encode())  # type: ignore[union-attr]
        await self._writer.drain()  # type: ignore[union-attr]

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._stderr_task is not None:
            self._stderr_task.cancel()
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
        if self._writer is not None and hasattr(self._writer, "close"):
            with contextlib.suppress(Exception):
                self._writer.close()  # type: ignore[union-attr]
        if self._kill is not None:
            self._kill()
        if self._proc is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._proc.wait(), timeout=5)
        self._reader = None
        self._writer = None
        self._proc = None
