"""The tool gateway: one MCP endpoint serving an agent's whole tool set to a
harness that can't run miragen's tools in-process (docs/design/harnesses.md).

A foreign harness (Grok Build) can't call Python functions and doesn't go
through PydanticAI's hooks. So the gateway gives it, over MCP:

* the profile's ``MCP`` capabilities, proxied — named ``<capability>_<tool>``,
  honouring ``allowed_tools``; miragen holds the upstream credentials;
* runtime tools (``speak``, memory, scheduling) — the same closures the
  PydanticAI tier gets, run with the app's run/instance context bound;
* ``@register``-ed local tools, called with a small run-context shim.

Every call passes through ``call_tool`` here, which is where the host keeps
authority, exactly as in the PydanticAI tier: ``approval_required`` globs go
through the shared approval decision, and each call is recorded against the
active run. It fails closed: an unknown credential is a 401, and a known one
with no turn in progress is refused.

Identity: one bearer credential per *instance* (a harness session binds its
MCP servers once, so a per-run token could not rotate). The instance's active
run is the one turn admission allows at a time.

Per-run upstream credentials: a base-tier turn may carry its run's scoped
credentials (MiraRun ADR-021, a run-scoped MCP bearer), keyed by the
environment variable a capability names in `bearer_token_env`. They live on
the turn's `TurnLog`, in memory only. While that turn is in progress the
gateway authenticates to the matching upstream with the run's value instead
of the deployment-level one, which is the same precedence `resolve_capabilities`
uses in-process. They are cleared when the turn ends, and never logged,
recorded or forwarded anywhere else.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import copy
import functools
import hashlib
import inspect
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import anyio
import httpx
import mcp.types as types
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools.base import Tool as FnTool
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings

from miragen.approval import (
    ApprovalDenied,
    ApprovalFailed,
    approval_gated,
    decide_approval,
    with_approver_note,
)
from miragen.harness.preflight import Check
from miragen.harness.threads import tracked_threads
from miragen.harness.upstream_auth import OAuthUpstream, UpstreamAuthError
from miragen.models import AgentProfile, ToolCallRecord

logger = logging.getLogger("miragen.gateway")

_ARGS_MAX = 2_000
_OUTCOME_MAX = 4_000  # characters of an approved async call's result kept/returned
_UPSTREAM_TOOLS_TTL_S = 300.0
# A server that failed to list its tools isn't asked again for this long, so
# an unreachable (e.g. not yet deployed) server doesn't slow every turn.
_UPSTREAM_BACKOFF_S = 120.0
# Per server: listings kept for turn credentials, and instances whose tool
# names are remembered.
_LISTINGS_MAX = 64
# How long a server may take to list its tools. A harness waits only so long for
# the whole list (30 s), so one that never answers must not cost it the others.
# Twice this fits in there: before a turn fails for want of tools, the servers
# that failed are asked again (list_again).
_LISTING_S = 10.0
_OPTIONAL_LISTING_S = 5.0
# After that the client may still say goodbye to the server, for this long.
_GOODBYE_S = 1.0
# There was no connection yet, so nothing was sent.
_NEVER_CONNECTED = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# What the MCP client answers itself, in place of a server that is gone or says 404.
_CLIENTS_OWN_ERRORS = ("Connection closed", "Session terminated")
# Capabilities a gateway harness can carry. Others (WebSearch, Thinking, Peer,
# custom PydanticAI capabilities) configure PydanticAI itself and mean
# nothing to a foreign harness, unless it names them as its own
# (`native_capabilities`); a profile naming them fails loudly.
GATEWAY_CAPABILITIES = frozenset({"MCP"})

# A tool list may come in pages. This many are read, in the time of one listing.
_PAGES_MAX = 50
# Of how many instances it is known what their processes were given. One that
# is forgotten fetches its list again, so this is well above what runs at once.
_GIVEN_MAX = 1000

BindContext = Callable[[str | None, str | None], contextlib.AbstractContextManager]

# (run_id, instance) of the gateway call in progress — read by the
# @register RunContext shim.
_CURRENT: contextvars.ContextVar[tuple[str | None, str | None]] = contextvars.ContextVar(
    "miragen_gateway_current", default=(None, None))


def current_call() -> tuple[str | None, str | None]:
    """(run_id, instance) of the gateway tool call in progress, for runtime
    tools that need to know who is calling (e.g. ask_human)."""
    return _CURRENT.get()


class GatewayConfigError(ValueError):
    pass


class UpstreamCallError(RuntimeError):
    """A tool call that got no result from its server, in words for the model.
    `not_run`: it certainly did nothing. `failed`: its server answered with an
    error. `unknown`: it was sent, and may or may not have taken effect."""

    def __init__(self, message: str, how: Literal["not_run", "failed", "unknown"]):
        super().__init__(message)
        self.how = how


@dataclass
class _Listing:
    """What an upstream last listed for one credential."""

    tools: list[types.Tool] = field(default_factory=list)  # kept when a later listing fails
    listed: bool = False
    fresh_until: float = 0.0
    failed_until: float = 0.0
    refused: bool = False  # the server has said 401 or 403, and nothing better since
    asked_at: float = 0.0  # when list_again was last done
    # list_again and check_servers: one attempt at a time.
    asking: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    listed_at: float = 0.0
    failed_at: float = 0.0
    failure: str = "unreachable"  # why, as preflight.REASONS has it
    took_s: float = 0.0  # the last attempt
    complete: bool = True  # every page of it was read

    @property
    def fresh(self) -> bool:
        return time.monotonic() < self.fresh_until

    @property
    def down(self) -> bool:
        """It failed the last time it was asked."""
        return self.failed_at > self.listed_at


@dataclass
class _Upstream:
    name: str
    url: str
    token: str | None
    allowed: set[str] | None
    auth: OAuthUpstream | None = None
    # The capability's `bearer_token_env`: a turn's run-scoped value for this
    # name, when it carries one, is used instead of `token`.
    token_env: str | None = None
    # Send X-Harness-Session for the calling instance (miragen's memory
    # bridge binds its memory_*/store_* tools to a session this way).
    bridge_session: bool = False
    optional: bool = False
    # An upstream may show each credential other tools, or refuse one: a
    # listing holds only for the credential it was made with. `shared` is for
    # turns without one of their own, `own` for the others, by digest, until
    # the turn ends.
    shared: _Listing = field(default_factory=_Listing)
    own: dict[str, _Listing] = field(default_factory=dict)
    # instance -> the tool names it was last given from `own`. They outlive
    # the turn: its process still goes by them in the next one.
    shown: dict[str, frozenset[str]] = field(default_factory=dict)


@dataclass
class _LocalTool:
    name: str
    fn_tool: FnTool
    runtime: bool

    async def run(self, arguments: dict, read: Any) -> Any:
        if read is None:
            # A copy: a tool that changes it in place would change the record.
            return await self.fn_tool.run(copy.deepcopy(arguments))
        given = read.model_dump_one_level()
        if self.fn_tool.context_kwarg is not None:
            given[self.fn_tool.context_kwarg] = None  # as `run` does without a request
        try:
            value = self.fn_tool.fn(**given)
            return await value if self.fn_tool.is_async else value
        except Exception as exc:
            raise ToolError(f"Error executing tool {self.name}: {exc}") from exc


@dataclass(eq=False)
class _InFlight:
    """A tool call being served: running, or still waiting for approval."""

    log: "TurnLog"
    name: str
    arguments: dict
    defaults: dict | None = None  # what they leave out, for the person who approves
    read: Any = None  # see call_tool
    running: bool = False
    task: "asyncio.Task | None" = None


def _unfinished(call: _InFlight) -> ToolCallRecord:
    """The record of a call that has no result and will get none."""
    return ToolCallRecord(tool_name=call.name, args=_args_json(call.arguments), ok=False,
                          outcome="unknown" if call.running else "not_run")


@dataclass
class TurnLog:
    run_id: str | None
    calls: list[ToolCallRecord] = field(default_factory=list)
    # One per tool call, for the turn's timings (Mira#86): monotonic start/end,
    # and for an upstream call the session open (auth + initialize) apart from
    # the call itself.
    # An entry is here from the call's start, without `end` while it runs.
    timings: list[dict] = field(default_factory=list)
    # The same for each wait on an approval decision.
    approval_waits: list[dict] = field(default_factory=list)
    # This turn's run-scoped upstream credentials, by environment variable
    # name. In memory only, never in repr, cleared when the turn ends.
    secret_env: dict[str, str] | None = field(default=None, repr=False)
    stopped: bool = False  # the run was stopped: no call may start
    opened: float = field(default_factory=time.monotonic)
    # Set by a harness that runs its loop in this process: told, in the task of
    # the call, that the call is about to run, with the approver's note. Raising
    # keeps it from running. Such a harness tells the model the note and the time
    # itself, so its results come back as the tool gave them.
    on_start: Callable[[str | None], None] | None = None


def _capability_entries(profile: AgentProfile) -> list[tuple[str, dict]]:
    out = []
    for entry in (profile.spec.capabilities or []) if profile.spec else []:
        if isinstance(entry, str):
            out.append((entry, {}))
        else:
            name, cfg = next(iter(entry.items()))
            out.append((name, dict(cfg or {})))
    return out


def unsupported_capabilities(profile: AgentProfile, native: frozenset[str] = frozenset()) -> list[str]:
    """Capabilities neither the gateway nor the harness itself can carry."""
    return [name for name, _ in _capability_entries(profile)
            if name not in GATEWAY_CAPABILITIES and name not in native]


def _plain_signature_tool(fn: Callable, name: str, shim: Callable[[], Any]) -> Callable:
    """A ctx-first ``@register`` tool as a plain function: the first
    parameter (PydanticAI's RunContext) is filled from ``shim`` per call and
    hidden from the schema."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if not params:
        return fn
    rest = params[1:]

    async def call(**kwargs):
        result = fn(shim(), **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    call.__name__ = name
    call.__doc__ = fn.__doc__
    call.__signature__ = sig.replace(parameters=rest)  # type: ignore[attr-defined]
    call.__annotations__ = {k: v for k, v in getattr(fn, "__annotations__", {}).items()
                            if k != params[0].name}
    return call


@dataclass
class GatewayRunContext:
    """What a ``@register`` tool gets for PydanticAI's RunContext on a gateway
    harness. Tools that only read ``ctx.deps`` / run identity work; tools that
    need PydanticAI internals (model, messages, usage) are PydanticAI-only."""

    deps: Any = None
    run_id: str | None = None
    instance: str | None = None
    tool_name: str | None = None


class ToolGateway:
    def __init__(
        self,
        profile: AgentProfile,
        *,
        runtime_tools: list[Callable] | None = None,
        registered_tools: dict[str, Callable] | None = None,
        bind_context: BindContext | None = None,
        env: dict[str, str] | None = None,
        upstream_client: Callable[..., Any] | None = None,
        native_capabilities: frozenset[str] = frozenset(),
        session_key_for: Callable[[str], str | None] | None = None,
        oauth_transport: Any = None,
    ):
        import os

        self.profile = profile
        self._env = env if env is not None else dict(os.environ)
        self._bind = bind_context or (lambda run_id, instance: contextlib.nullcontext())
        self._client_factory = upstream_client or streamablehttp_client
        self._session_key_for = session_key_for or (lambda instance: None)
        self._credentials: dict[str, str] = {}   # token -> instance
        self._by_instance: dict[str, str] = {}   # instance -> token
        self._active: dict[str, TurnLog] = {}    # instance -> the turn in progress
        self._in_flight: set[_InFlight] = set()  # whichever turn they are of, ended ones too
        self._cut: dict[str, set[asyncio.Task]] = {}   # run_id -> calls a stop cancelled
        self._upstreams: dict[str, _Upstream] = {}
        self._not_configured: list[str] = []  # optional ones without a credential
        self._local: dict[str, _LocalTool] = {}
        self._tz = ZoneInfo(profile.timezone) if profile.timezone else None

        unsupported = unsupported_capabilities(profile, native_capabilities)
        if unsupported:
            raise GatewayConfigError(
                f"Agent '{profile.name}' uses capabilities {unsupported} that this harness "
                "can't carry (the gateway serves MCP capabilities; the harness itself "
                f"provides only {sorted(native_capabilities) or 'nothing else'})"
            )
        for cap_name, cfg in _capability_entries(profile):
            if cap_name not in GATEWAY_CAPABILITIES:
                continue  # harness-native (e.g. Grok's own web tools)
            name = cfg.get("name")
            if not name:
                raise GatewayConfigError("gateway MCP capabilities need a 'name' (the tool prefix)")
            if name in self._upstreams:
                raise GatewayConfigError(f"duplicate MCP capability name '{name}'")
            optional = bool(cfg.get("optional", False))
            token = None
            if cfg.get("bearer_token_env"):
                token = self._env.get(cfg["bearer_token_env"])
                if not token and optional:
                    logger.warning("gateway: optional MCP '%s' skipped (%s is not set)",
                                   name, cfg["bearer_token_env"])
                    self._not_configured.append(name)
                    continue
            auth = None
            if cfg.get("oauth"):
                if cfg.get("bearer_token_env"):
                    raise GatewayConfigError(f"MCP '{name}': use bearer_token_env or oauth, not both")
                try:
                    auth = OAuthUpstream.from_config(cfg["url"], cfg["oauth"], self._env,
                                                     transport=oauth_transport)
                except ValueError as exc:
                    if optional:
                        logger.warning("gateway: optional MCP '%s' skipped (%s)", name, exc)
                        self._not_configured.append(name)
                        continue
                    raise GatewayConfigError(f"MCP '{name}': {exc}") from exc
            allowed = cfg.get("allowed_tools")
            self._upstreams[name] = _Upstream(name=name, url=cfg["url"], token=token,
                                              allowed=set(allowed) if allowed else None,
                                              auth=auth,
                                              token_env=cfg.get("bearer_token_env"),
                                              bridge_session=bool(cfg.get("bridge_session")),
                                              optional=optional)
        for fn in runtime_tools or ():
            self._add_local(fn.__name__, fn, runtime=True)
        for tool_name in profile.tools or ():
            if tool_name not in (registered_tools or {}):
                raise GatewayConfigError(
                    f"Agent '{profile.name}' references unknown tools: ['{tool_name}']")
            self._add_local(tool_name, _plain_signature_tool(
                registered_tools[tool_name], tool_name, self._shim_for(tool_name)), runtime=False)

        self._by_prefix_length = sorted(self._upstreams.values(),
                                        key=lambda u: len(u.name), reverse=True)
        self._shadow_warned: set[tuple[str, str]] = set()
        # Recent tool listings, per upstream (Mira#86): a harness attaches the
        # ones that happened during a turn (an agent's tools/list on spawn).
        self.listings: collections.deque[dict] = collections.deque(maxlen=200)
        # instance -> what each server had in the last list its process fetched.
        # One that failed then is not in it.
        self._given: dict[str, dict[str, frozenset[str]]] = {}
        self.server = Server("miragen-gateway")
        self.server.list_tools()(self._list_tools)
        self.server.call_tool(validate_input=True)(self._call_tool_handler)
        self._manager = StreamableHTTPSessionManager(
            app=self.server, stateless=True, json_response=True,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    # ── identity and turns ───────────────────────────────────────────────
    def credential(self, instance: str) -> str:
        """The bearer a harness session for `instance` uses (stable for this
        process; a restarted container issues new ones, and resumed harness
        sessions are handed the new credential)."""
        token = self._by_instance.get(instance)
        if token is None:
            token = secrets.token_urlsafe(32)
            self._by_instance[instance] = token
            self._credentials[token] = instance
        return token

    def instance_for(self, token: str | None) -> str | None:
        return self._credentials.get(token or "")

    @contextlib.contextmanager
    def turn(
        self, instance: str, run_id: str | None, *, secret_env: dict[str, str] | None = None
    ) -> Iterator[TurnLog]:
        if instance in self._active:
            raise RuntimeError(f"instance '{instance}' already has a turn in progress")
        log = TurnLog(run_id=run_id, secret_env=dict(secret_env) if secret_env else None)
        self._active[instance] = log
        try:
            yield log
        finally:
            self._active.pop(instance, None)
            for up in self._upstreams.values():
                if token := (log.secret_env or {}).get(up.token_env or ""):
                    up.own.pop(_digest(token), None)
            if log.secret_env:
                log.secret_env.clear()
            log.secret_env = None

    # ── stopping a run ───────────────────────────────────────────────────
    def cut_run(self, run_id: str) -> None:
        """Stop the tool calls of a run that is being stopped, and refuse new
        ones. Harness processes call in over HTTP, so a call is not part of
        the turn's task and would otherwise carry on after it. Each is
        recorded without a result: miragen cannot tell whether one that was
        running took effect, and undoes nothing."""
        calls = [call for call in self._in_flight if call.log.run_id == run_id]
        for call in calls:
            if call.log.stopped or call.task is None or (
                    call.task.done() and not call.task.cancelled()):  # recorded already
                continue
            call.log.calls.append(_unfinished(call))
            call.task.cancel()
            self._cut.setdefault(run_id, set()).add(call.task)
            call.task.add_done_callback(functools.partial(self._cut_ended, run_id))
        for log in [*self._active.values(), *(call.log for call in calls)]:
            if log.run_id == run_id:
                log.stopped = True

    def calls_so_far(self, log: TurnLog) -> list[ToolCallRecord]:
        """The turn's tool calls for a turn that ends without a result: the
        served ones, and those still in progress as calls without one."""
        if log.stopped:
            return list(log.calls)  # cut_run has recorded the rest
        return log.calls + [_unfinished(call) for call in self._in_flight
                            if call.log is log and call.task is not None and not call.task.done()]

    async def drained(self, run_id: str) -> None:
        """Return once every call cut_run() cancelled has really ended."""
        while tasks := self._cut.get(run_id):
            await asyncio.wait(set(tasks))

    def _cut_ended(self, run_id: str, task: asyncio.Task) -> None:
        tasks = self._cut.get(run_id, set())
        tasks.discard(task)
        if not tasks:
            self._cut.pop(run_id, None)

    # ── tool table ───────────────────────────────────────────────────────
    def _shim_for(self, tool_name: str) -> Callable[[], GatewayRunContext]:
        def shim() -> GatewayRunContext:
            run_id, instance = _CURRENT.get()
            return GatewayRunContext(run_id=run_id, instance=instance, tool_name=tool_name)
        return shim

    def _add_local(self, name: str, fn: Callable, *, runtime: bool) -> None:
        if name in self._local:
            raise GatewayConfigError(f"duplicate gateway tool '{name}'")
        self._local[name] = _LocalTool(name=name, fn_tool=FnTool.from_function(fn, name=name),
                                       runtime=runtime)

    @property
    def needs_tools(self) -> bool:
        """Whether an agent of this profile must get tools from here: it has a
        local tool or an MCP server that isn't `optional`."""
        return bool(self._local) or any(not up.optional for up in self._upstreams.values())

    def upstreams_without_tools(self, instance: str) -> list[str]:
        """The MCP servers with no tools for this instance's turn now."""
        with self._listing_for(instance):
            listings = {up.name: self._listing(up) for up in self._upstreams.values()}
        return [name for name, listing in listings.items()
                if not (listing.fresh and listing.tools)]

    def _listing(self, up: _Upstream) -> _Listing:
        """The listing that goes with the calling turn's credential."""
        token = self._turn_token(up)
        if token is None:
            return up.shared
        digest = _digest(token)
        return _remember(up.own, digest, up.own.get(digest) or _Listing())

    async def list_again(self, instance: str) -> bool:
        """Ask the required upstreams whose listing failed once more, without
        waiting for the backoff to pass: the turn of ``instance`` is about to
        fail for want of tools. True if there are tools now. Turns with the
        same credential that ask meanwhile share one attempt."""
        began = time.monotonic()

        async def ask(up: _Upstream) -> None:
            listing = self._listing(up)
            async with listing.asking:
                # Fresh, not merely there: old tools stay after a failure.
                if listing.fresh or listing.asked_at >= began:
                    return
                try:
                    await self._upstream_tools(up, again=True)
                except Exception as exc:  # the caller says what is missing
                    logger.warning("gateway: listing %s again failed: %s",
                                   up.name, type(exc).__name__)
                listing.asked_at = time.monotonic()

        with self._listing_for(instance):
            await asyncio.gather(*(ask(up) for up in self._upstreams.values() if not up.optional))
        return len(self.upstreams_without_tools(instance)) < len(self._upstreams)

    def forget_given(self, instance: str) -> None:
        """A new process starts for ``instance``, and has fetched no list yet:
        what the one before it was given says nothing about it."""
        self._given.pop(instance, None)

    def lacks(self, instance: str) -> bool:
        """Whether the list that the process of ``instance`` fetched last is
        another than the servers' lists now, by the names in them. The process
        goes by its own until it fetches another, so a check of the servers
        says nothing about it while the two differ: its list can be from a
        cache, or from before a server was down, updated or asked with another
        credential. A server that is down now has no list to compare."""
        given = self._given.get(instance)
        if given is None:
            return True
        with self._listing_for(instance):
            listings = [(up.name, self._listing(up)) for up in self._upstreams.values()]
        return any(given.get(name) != frozenset(t.name for t in listing.tools)
                   for name, listing in listings if listing.fresh and not listing.down)

    async def check_servers(self, instance: str) -> None:
        """Ask the servers for their tools with the credential of this turn,
        which must be open. ``server_checks`` says what came of it.

        A required server that has answered since the turn began isn't asked
        again. One that fails is asked once more, its failure to the agent's
        own process included. Turns that share a credential share an attempt.
        An optional one is not worth a wait in every turn: it is asked only if
        it has neither answered nor failed in the last minutes."""
        since = self._active[instance].opened

        async def ask(up: _Upstream) -> None:
            listing = self._listing(up)
            if up.optional and (listing.fresh or time.monotonic() < listing.failed_until):
                return
            for _ in range(1 if up.optional or listing.failed_at >= since else 2):
                began = time.monotonic()
                async with listing.asking:
                    if listing.listed_at >= since and not listing.down:
                        return
                    if listing.failed_at >= began:
                        continue  # another turn has just tried
                    try:
                        await self._upstream_tools(up, anew=True)
                        return
                    except Exception as exc:
                        logger.warning("gateway: checking %s failed: %s",
                                       up.name, type(exc).__name__)

        with self._listing_for(instance):
            await asyncio.gather(*map(ask, self._upstreams.values()))

    def server_checks(self, instance: str) -> list[Check]:
        """What is known of each server in this turn, which must be open."""
        since, now = self._active[instance].opened, time.monotonic()
        with self._listing_for(instance):
            listings = [(up, self._listing(up)) for up in self._upstreams.values()]

        def owned(up: _Upstream, tool: str) -> bool:
            """Whether a local tool or a server with a longer name has this
            tool's name here, so that it isn't offered (see _resolve)."""
            name = f"{up.name}_{tool}"
            return name in self._local or any(
                len(other.name) > len(up.name) and name.startswith(f"{other.name}_")
                and name[len(other.name) + 1:] in {t.name for t in listing.tools}
                for other, listing in listings)

        def check(up: _Upstream, listing: _Listing) -> Check:
            result, reason, missing = "unknown", "not_checked", ()
            asked = max(listing.listed_at, listing.failed_at) >= since
            if listing.down and (asked or now < listing.failed_until):
                result, reason = "failed", listing.failure
            elif asked:
                allowed = up.allowed or set()
                missing = tuple(sorted(allowed - {t.name for t in listing.tools}))
                taken = tuple(sorted(n for n in allowed if owned(up, n)))
                if not listing.complete and (missing or up.allowed is None):
                    result, reason = "failed", "list_incomplete"
                elif not listing.tools:
                    result, reason = "failed", "no_tools"
                elif missing:
                    result, reason = "failed", "tools_missing"
                elif taken:
                    result, reason, missing = "failed", "name_taken", taken
                else:
                    result, reason = "passed", None
            elif listing.tools and listing.fresh:
                # Not in this turn, so a required one is not said to be there.
                result, reason = "skipped" if up.optional else "unknown", "listed_recently"
            return Check("tool_server", result, reason, server=up.name, required=not up.optional,
                         duration_ms=round(listing.took_s * 1000) if asked else None,
                         missing=missing)

        return [check(up, listing) for up, listing in listings] + [
            Check("tool_server", "skipped", "not_configured", server=name, required=False)
            for name in self._not_configured]

    async def _upstream_tools(self, up: _Upstream, *, again: bool = False,
                              anew: bool = False) -> list[types.Tool]:
        """The server's tools. ``again``: whatever its backoff. ``anew``: also
        when a list is there, and only to check it: the calling instance's
        process still goes by the list it has."""
        # Read together: a turn may open or end while the server is asked, and
        # what one credential was shown is not for the others.
        listing, turn_token = self._listing(up), self._turn_token(up)
        if listing.tools and listing.fresh and not anew:
            self._show(up, listing)
            return listing.tools
        if not (again or anew) and time.monotonic() < listing.failed_until:
            raise RuntimeError(f"{up.name} unreachable recently; backing off")
        began = time.monotonic()
        try:
            listed, complete = await self._ask(
                up, turn_token, _every_page, _OPTIONAL_LISTING_S if up.optional else _LISTING_S)
        except Exception as exc:
            listing.failed_at = time.monotonic()
            listing.failure, listing.took_s = _why(exc), listing.failed_at - began
            listing.failed_until = listing.failed_at + _UPSTREAM_BACKOFF_S
            listing.refused = listing.refused or any(
                _status(cause) in (401, 403) for cause in _causes(exc))
            # That the server is slow says nothing about the sign-in.
            if up.auth is not None and not isinstance(exc, TimeoutError):
                up.auth.invalidate()
            raise
        tools = [t for t in listed if up.allowed is None or t.name in up.allowed]
        if not complete:
            logger.warning("gateway: %s's tool list doesn't end; %d tools were read",
                           up.name, len(listed))
        listing.tools, listing.listed, listing.refused = tools, True, False
        listing.complete = complete
        listing.listed_at = time.monotonic()
        listing.took_s = listing.listed_at - began
        listing.fresh_until = listing.listed_at + _UPSTREAM_TOOLS_TTL_S
        if not anew:
            self._show(up, listing)
        return tools

    async def _ask(self, up: _Upstream, turn_token: str | None,
                   ask: Callable[[ClientSession], Awaitable[Any]],
                   limit_s: float | None = None) -> Any:
        """What ``ask`` gets from the server. Raises TimeoutError at the limit.

        Whoever waits here waits for the answer only. The client says goodbye
        after it, and also when it is cancelled, and a server that went silent
        doesn't answer that: it gets _GOODBYE_S for it, behind our back."""
        loop = asyncio.get_running_loop()
        answer = loop.create_future()

        async def talk() -> None:
            async with self._session(up, turn_token) as session:
                try:
                    answer.set_result(await ask(session))
                except Exception as exc:
                    answer.set_exception(exc)

        task = asyncio.create_task(talk())
        for future in (task, answer):  # by the time one fails, perhaps nobody waits for it
            future.add_done_callback(lambda f: f.cancelled() or f.exception())
        try:
            await asyncio.wait({task, answer}, timeout=limit_s,
                               return_when=asyncio.FIRST_COMPLETED)
            if answer.done():
                return answer.result()
            if not task.done():
                raise TimeoutError
            return task.result()
        finally:
            if not task.done():
                if not answer.done():
                    task.cancel()
                loop.call_later(_GOODBYE_S, task.cancel)

    def kept_tools(self, upstream: str, instance: str) -> list[types.Tool]:
        """What this server listed the last time for the credential of the instance's
        turn. Nothing once it has refused that credential."""
        up = self._upstreams[upstream]
        with self._listing_for(instance):
            listing = self._listing(up)
        return [] if listing.refused else [
            t.model_copy(update={"name": f"{up.name}_{t.name}"}) for t in listing.tools]

    def _show(self, up: _Upstream, listing: _Listing) -> None:
        """Remember which tools the calling instance gets, for _resolve."""
        instance = _CURRENT.get()[1]
        if instance is None:
            return
        if listing is up.shared:
            up.shown.pop(instance, None)
        else:
            _remember(up.shown, instance, frozenset(t.name for t in listing.tools))

    def _turn_token(self, up: _Upstream) -> str | None:
        """The calling turn's own credential for this upstream, if it has one."""
        instance = _CURRENT.get()[1]
        active = self._active.get(instance) if instance else None
        if active is None or not active.secret_env or not up.token_env:
            return None
        return active.secret_env.get(up.token_env)

    @contextlib.contextmanager
    def _listing_for(self, instance: str | None) -> Iterator[None]:
        """List upstream tools as this instance's turn, so with its
        credential: an upstream may accept no other."""
        active = self._active.get(instance) if instance else None
        token = _CURRENT.set((active.run_id if active else None, instance))
        try:
            yield
        finally:
            _CURRENT.reset(token)

    @contextlib.asynccontextmanager
    async def _session(self, up: _Upstream, turn_token: str | None) -> AsyncIterator[ClientSession]:
        # miragen authenticates to the upstream with its own credential; the
        # caller's Authorization (the gateway bearer) is never forwarded.
        token = up.token
        if up.auth is not None:
            token = await up.auth.token()
        run_id, instance = _CURRENT.get()
        # The calling turn's run-scoped credential for this upstream, if it
        # carries one, wins over the deployment-level value.
        token = turn_token or token
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        # Which agent/run/instance is calling, for upstream attribution (a
        # harness session binds its MCP credentials once, so identity can't
        # ride a per-run token). Informational: upstream authorization is
        # miragen's own credential above, or the turn's run-scoped one.
        headers["X-Miragen-Agent"] = self.profile.name
        if run_id:
            headers["X-Miragen-Run-Id"] = run_id
        if instance:
            headers["X-Miragen-Instance"] = instance
            if up.bridge_session:
                key = self._session_key_for(instance)
                if key:
                    headers["X-Harness-Session"] = key
        async with self._client_factory(up.url, headers=headers) as (read, write, _):
            async with _Session(read, write, token) as session:
                await session.initialize()
                yield session

    async def _list_tools(self) -> list[types.Tool]:
        caller = self._caller_instance()
        with self._listing_for(caller):
            return (await self._list_tools_for(caller))[0]

    async def tools_for(self, instance: str | None) -> tuple[list[types.Tool], frozenset[str]]:
        """The tools this instance's turn gets, listed with its credential, and the
        servers that did not answer. A harness in this process asks here, because it
        makes no MCP request."""
        with self._listing_for(instance):
            return await self._list_tools_for(instance)

    async def _list_tools_for(self, caller: str | None) -> tuple[list[types.Tool], frozenset[str]]:
        out: list[types.Tool] = []
        failed: set[str] = set()
        for local in self._local.values():
            t = local.fn_tool
            out.append(types.Tool(name=t.name, description=t.description or "",
                                  inputSchema=t.parameters))

        async def ask(up: _Upstream) -> list[types.Tool]:
            start = time.monotonic()
            listing = self._listing(up)
            cached = bool(listing.tools) and listing.fresh
            backing_off = not cached and start < listing.failed_until
            entry = {"upstream": up.name, "instance": caller, "start": start, "cached": cached,
                     "backing_off": backing_off}
            tools: list[types.Tool] = []
            try:
                tools = await self._upstream_tools(up)
                entry["ok"] = True
            except Exception as exc:  # one dead upstream must not hide the rest
                failed.add(up.name)
                entry.update(ok=False, error=type(exc).__name__)
                logger.warning("gateway: listing %s failed: %s", up.name, type(exc).__name__)
            entry["end"] = time.monotonic()
            self.listings.append(entry)
            return tools

        # Fetch every upstream first: whether a name is shadowed depends on
        # what the other upstreams actually serve (see _resolve).
        ups = list(self._upstreams.values())
        listed = list(zip(ups, await asyncio.gather(*map(ask, ups)), strict=True))
        if caller is not None:
            _remember(self._given, caller, {
                up.name: frozenset(t.name for t in tools)
                for up, tools in listed if up.name not in failed}, limit=_GIVEN_MAX)
        for up, tools in listed:
            for t in tools:
                name = f"{up.name}_{t.name}"
                if self._resolve(name, caller)[1] is not up:
                    # Shadowed: a local tool or a longer upstream prefix that
                    # serves this name owns it; a call would never get here.
                    if (up.name, t.name) not in self._shadow_warned:
                        self._shadow_warned.add((up.name, t.name))
                        logger.warning("gateway: %s's tool '%s' is shadowed as '%s'; not listed",
                                       up.name, t.name, name)
                    continue
                out.append(t.model_copy(update={"name": name}))
        return out, frozenset(failed)

    def _resolve(self, name: str, instance: str | None = None) -> tuple[str, Any, str]:
        """(kind, target, raw_name) for a gateway tool name, going by the
        tools that ``instance`` was given."""
        if name in self._local:
            return "local", self._local[name], name
        # Longest prefix first: with upstreams 'github' and 'github_issues',
        # 'github_issues_add_comment' belongs to 'github_issues', whatever
        # order the capabilities were declared in. An upstream whose listing
        # is known and lacks the tool is passed over, so 'github_issues_list'
        # still reaches 'github' when only 'github' serves 'issues_list'.
        for up in self._by_prefix_length:
            prefix = f"{up.name}_"
            if name.startswith(prefix):
                raw = name[len(prefix):]
                if up.allowed is not None and raw not in up.allowed:
                    continue
                names = up.shown.get(instance) if instance else None
                if names is None and up.shared.listed:
                    names = {t.name for t in up.shared.tools}
                if names is not None and raw not in names:
                    continue
                return "upstream", up, raw
        raise KeyError(name)

    # ── calls ────────────────────────────────────────────────────────────
    def _caller_instance(self) -> str | None:
        """The instance whose harness session made this MCP request (by its
        gateway bearer); None outside an MCP request (direct calls, tests)."""
        try:
            request = getattr(self.server.request_context, "request", None)
        except LookupError:
            return None
        header = request.headers.get("authorization", "") if request is not None else ""
        token = header[7:] if header.lower().startswith("bearer ") else None
        return self.instance_for(token)

    async def _call_tool_handler(self, name: str, arguments: dict) -> types.CallToolResult:
        ctx = self.server.request_context
        request = getattr(ctx, "request", None)
        header = request.headers.get("authorization", "") if request is not None else ""
        token = header[7:] if header.lower().startswith("bearer ") else None
        return await self.call_tool(name, arguments, instance=self.instance_for(token))

    async def call_tool(self, name: str, arguments: dict, *, instance: str | None,
                        defaults: dict | None = None, read: Any = None) -> types.CallToolResult:
        """`read`: the arguments of a local tool as its own model, when the caller has
        read them already. The tool then gets just those: read once more, a default or
        a validator could give another value than a person was shown. `defaults`: what
        that person is shown of what they leave out."""
        if instance is None:
            return _error("unknown gateway credential")
        log = self._active.get(instance)
        if log is None:
            # Fail closed: a tool call outside a turn has no run to answer to.
            return _error(f"no turn in progress for instance '{instance}'")
        if log.stopped:
            return _error(f"this run was stopped; '{name}' was not run")
        # Its own task, so that stopping the run can end the call without
        # touching the MCP request (or codex reader) that carries it.
        call = _InFlight(log, name, arguments, defaults, read)
        call.task = asyncio.create_task(self._serve_call(log, call, instance))
        self._in_flight.add(call)
        try:
            return await call.task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if log.stopped and not (current is not None and current.cancelling()):
                return _error(f"this run was stopped while '{name}' was in progress")
            if call.task.cancelled() and not log.stopped:
                # Whoever carried the call is gone (the agent's process ended, say).
                log.calls.append(_unfinished(call))
            raise
        finally:
            self._in_flight.discard(call)

    async def _serve_call(self, log: TurnLog, call: _InFlight, instance: str) -> types.CallToolResult:
        name, arguments = call.name, call.arguments
        try:
            kind, target, raw = self._resolve(name, instance)
        except KeyError:
            return self._record(log, name, arguments, ok=False,
                                result=_error(f"unknown tool '{name}'"))
        response = None
        if approval_gated(self.profile, name, raw, args=arguments):
            if self.profile.approval_delivery == "async" and not _approval_handler_registered():
                return self._defer(log, name, arguments, kind, target, raw, instance)
            wait: dict = {"tool": name, "start": time.monotonic()}
            log.approval_waits.append(wait)
            try:
                # Copies: a handler may mask a value in them before it shows them.
                response = await decide_approval(
                    self.profile, name, *copy.deepcopy((arguments, call.defaults)))
            except ApprovalFailed as exc:
                return self._record(log, name, arguments, ok=False, result=_error(str(exc)),
                                    gate_failure=exc.reason)
            except ApprovalDenied as exc:
                return self._record(log, name, arguments, ok=False, result=_error(str(exc)))
            finally:
                wait["end"] = time.monotonic()
            if self._active.get(instance) is not log:
                # The turn that asked ended (timeout, cancel) while the approval
                # waited: nothing may run on behalf of a turn that is gone.
                logger.warning("gateway: %s approved after its turn ended; not executed", name)
                return self._record(log, name, arguments, ok=False, result=_error(
                    f"'{name}' was approved only after this turn had ended; it was not run"))
        if log.on_start is not None:
            log.on_start(response.prompt if response is not None else None)
        call.running = True
        timing: dict = {"tool": name, "upstream": target.name if kind == "upstream" else None,
                        "start": time.monotonic()}
        log.timings.append(timing)
        try:
            with tracked_threads() as threads:
                try:
                    result = await self._execute(kind, target, raw, arguments, log.run_id,
                                                 instance, timing=timing, read=call.read)
                except asyncio.CancelledError:
                    await threads.idle()  # a thread it started works on until it is done
                    raise
        except Exception as exc:
            logger.warning("gateway tool %s failed: %s", name, exc)
            timing.update(end=time.monotonic(), ok=False)
            return self._record(log, name, arguments, ok=False, result=_error(_failure(exc)),
                                unknown=isinstance(exc, UpstreamCallError) and exc.how == "unknown")
        timing.update(end=time.monotonic(), ok=not result.isError)
        if response is not None and response.prompt and log.on_start is None:
            result = result.model_copy(update={"content": [
                types.TextContent(type="text", text=with_approver_note(response, "").rstrip())
            ] + list(result.content)})
        return self._record(log, name, arguments, ok=not result.isError, result=result)

    async def _execute(self, kind: str, target: Any, raw: str, arguments: dict,
                       run_id: str | None, instance: str | None, *,
                       timing: dict | None = None, read: Any = None) -> types.CallToolResult:
        token = _CURRENT.set((run_id, instance))
        try:
            with self._bind(run_id, instance):
                if kind == "local":
                    return _text_result(await target.run(arguments, read))
                return await self._call_upstream(target, raw, arguments, timing)
        except asyncio.CancelledError as exc:
            if asyncio.current_task().cancelling():
                raise  # the run was stopped, or whoever wants the result is gone
            # Only what the tool waited for was cancelled. Passed on as it is,
            # the call would never be answered.
            raise RuntimeError("something the tool was waiting for was cancelled") from exc
        finally:
            _CURRENT.reset(token)

    async def _call_upstream(self, up: _Upstream, raw: str, arguments: dict,
                             timing: dict | None = None, *,
                             read_only: bool = False) -> types.CallToolResult:
        """Call a tool at its server. Raises UpstreamCallError.

        With OAuth a call that failed is made once more after a new sign-in,
        but only if it can't have run: a server that ran it and then went
        wrong must not run it twice. A read may always be repeated."""
        timing = {} if timing is None else timing

        async def call() -> types.CallToolResult:
            opened, sent = time.monotonic(), False

            async def ask(session: ClientSession) -> types.CallToolResult:
                nonlocal sent
                ready = time.monotonic()
                timing["connect_ms"] = round(timing.get("connect_ms", 0) + (ready - opened) * 1000, 1)
                sent = True
                try:
                    return await _call(session, raw, arguments)
                except (anyio.BrokenResourceError, anyio.ClosedResourceError) as exc:
                    # The client's own queue was closed, so it never took the call.
                    sent = False
                    raise ConnectionError("the session had ended") from exc
                finally:
                    timing["call_ms"] = round((time.monotonic() - ready) * 1000, 1)

            try:
                return await self._ask(up, self._turn_token(up), ask)
            except (Exception, asyncio.CancelledError) as exc:
                if asyncio.current_task().cancelling():
                    raise  # the run was stopped, or whoever wants the result is gone
                raise _no_result(f"{up.name}_{raw}", exc, sent) from exc

        try:
            return await call()
        except UpstreamCallError as exc:
            if up.auth is None:
                raise
            # Perhaps an expired or revoked token: the next session signs in anew.
            up.auth.invalidate()
            if exc.how != "not_run" and not read_only:
                raise
            timing["reauthorized"] = True
            return await call()

    def _defer(self, log: TurnLog, name: str, arguments: dict, kind: str, target: Any,
               raw: str, instance: str) -> types.CallToolResult:
        """approval_delivery: async. Queue the call and answer at once; the
        approval (POST /approvals/{id}) runs it later with these arguments,
        frozen now, under the asking turn's run id and instance."""
        import uuid

        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        frozen = copy.deepcopy(arguments)
        request = ApprovalRequest(agent_name=self.profile.name, tool_name=name,
                                  tool_args=copy.deepcopy(arguments), request_id=str(uuid.uuid4()))
        code = approval_code(request.request_id)
        run_id = log.run_id

        async def execute(response) -> dict:
            try:
                result = await self._execute(kind, target, raw, frozen, run_id, instance)
            except Exception as exc:
                logger.warning("gateway: approved %s failed: %s", name, exc)
                how = exc.how if isinstance(exc, UpstreamCallError) else "failed"
                return {"executed": how != "not_run", "ok": False, "run_id": run_id,
                        "outcome": "unknown" if how == "unknown" else None,  # as in a run's record
                        "instance": instance, "result_text": _failure(exc)}
            text = "".join(c.text for c in result.content if isinstance(c, types.TextContent))
            if not text and result.structuredContent is not None:
                text = json.dumps(result.structuredContent, default=str)
            return {"executed": True, "ok": not result.isError, "run_id": run_id,
                    "outcome": None, "instance": instance, "approver_note": response.prompt,
                    "result_text": text[:_OUTCOME_MAX], "truncated": len(text) > _OUTCOME_MAX}

        get_broker().submit_async(request, self.profile.approval_timeout_s, execute,
                                  run_id=run_id, instance=instance)
        logger.info("gateway: %s waits for approval %s (async)", name, code)
        return self._record(log, name, arguments, ok=True, result=_text_result({
            "status": "approval_pending", "code": code,
            "message": (f"Approval requested (code {code}). '{name}' has NOT run yet. A person "
                        "decides; if approved it runs then, and its result arrives in a later "
                        "message. Don't wait for it or ask again now.")}))

    async def read_tool(self, name: str, arguments: dict) -> types.CallToolResult:
        """Call a read-only upstream tool outside any turn (the host's inbox
        watchers, miragen/watch.py). Same upstream, credential and allowed_tools
        as the model's call, but narrower: only upstream MCP tools the server
        annotates readOnlyHint, never one approval_required gates, and never
        recorded as a turn. Raises PermissionError for anything else."""
        try:
            kind, target, raw = self._resolve(name)
        except KeyError:
            raise PermissionError(f"unknown tool '{name}'") from None
        if kind != "upstream":
            raise PermissionError(f"'{name}' is not an upstream MCP tool")
        if approval_gated(self.profile, name, raw, args=arguments):
            raise PermissionError(f"'{name}' needs approval; it can't be watched")
        listed = {t.name: t for t in await self._upstream_tools(target)}
        tool = listed.get(raw)
        if tool is None:
            raise PermissionError(f"unknown tool '{name}'")
        hints = getattr(tool, "annotations", None)
        if not getattr(hints, "readOnlyHint", False):
            raise PermissionError(f"'{name}' is not annotated read-only by its server")

        token = _CURRENT.set((None, None))
        try:
            return await self._call_upstream(target, raw, arguments, read_only=True)
        finally:
            _CURRENT.reset(token)

    def _record(self, log: TurnLog, name: str, arguments: dict, *, ok: bool,
                result: types.CallToolResult, gate_failure: str | None = None,
                unknown: bool = False) -> types.CallToolResult:
        if not log.stopped:  # else cut_run has recorded it
            log.calls.append(ToolCallRecord(
                tool_name=name, args=_args_json(arguments), ok=ok,
                result_status=_result_status(result),
                outcome="not_run" if gate_failure else "unknown" if unknown else None,
                reason=gate_failure))
        if self._tz is not None and log.on_start is None:
            result = with_local_time(result, datetime.now(self._tz))
        return result

    # ── serving ──────────────────────────────────────────────────────────
    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        async with self._manager.run():
            yield

    async def asgi(self, scope, receive, send) -> None:
        """The endpoint (mount at /mcp/gateway). Unknown credential = 401."""
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            header = headers.get(b"authorization", b"").decode(errors="replace")
            token = header[7:] if header.lower().startswith("bearer ") else None
            if self.instance_for(token) is None:
                body = b'{"error":"unauthorized"}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": body})
                return
        await self._manager.handle_request(scope, receive, send)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class _Session(ClientSession):
    """A session whose errors don't hold our token, if the server repeats it in
    one: they reach the model and the log."""

    def __init__(self, read: Any, write: Any, token: str | None):
        super().__init__(read, write)
        self._token = token

    async def send_request(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await super().send_request(*args, **kwargs)
        except McpError as exc:
            if not self._token or str(exc) in _CLIENTS_OWN_ERRORS:
                raise
            raise McpError(exc.error.model_copy(update={
                "message": exc.error.message.replace(self._token, "[the token]")})) from None


async def _call(session: ClientSession, name: str, arguments: dict) -> types.CallToolResult:
    """One tool call. Not session.call_tool(): after the tool has run, that asks
    for the server's list to check the result against its schema, and if this
    fails, the result of a call that ran is lost."""
    return await session.send_request(
        types.ClientRequest(types.CallToolRequest(
            params=types.CallToolRequestParams(name=name, arguments=arguments))),
        types.CallToolResult)


def _causes(exc: BaseException) -> list[BaseException]:
    """What went wrong: the client packs it into groups."""
    if isinstance(exc, BaseExceptionGroup):
        return [cause for inner in exc.exceptions for cause in _causes(inner)]
    return [exc]


def _status(exc: BaseException) -> int | None:
    return exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None


def _why(exc: BaseException) -> str:
    """Why a server didn't list its tools, as a word from preflight.REASONS:
    the error's own text can name an address."""
    causes = _causes(exc)
    if any(isinstance(cause, UpstreamAuthError) for cause in causes):
        return "no_credential"
    if any(_status(cause) in (401, 403) for cause in causes):
        return "refused"
    if any(isinstance(cause, (TimeoutError, httpx.TimeoutException)) for cause in causes):
        return "timeout"
    return "unreachable"


def _refused(exc: BaseException) -> bool:
    """A 401 says that the request was not applied, and has to come with this
    header (RFC 9110, 15.5.2). One without it can be another server's, passed on
    by a tool that ran."""
    return _status(exc) == 401 and "www-authenticate" in exc.response.headers


def _no_result(name: str, exc: BaseException, sent: bool) -> UpstreamCallError:
    """Why a call has no result, and whether it can have run. ``sent``: the
    client had taken the call when it failed."""
    causes = _causes(exc)
    why = "; ".join(dict.fromkeys(_in_words(cause) for cause in causes))
    # No other status is as clear: a proxy also sends 403, 404 or 502 after the
    # server has run the call.
    if not sent or all(isinstance(cause, _NEVER_CONNECTED) or _refused(cause)
                       for cause in causes):
        return UpstreamCallError(f"'{name}' was not run: {why}", "not_run")
    if _servers_own(exc):
        return UpstreamCallError(f"'{name}' has no result: {why}", "failed")
    return UpstreamCallError(f"It is not known whether '{name}' ran: {why}. It may have taken "
                             "effect, so look before you call it again.", "unknown")


def _servers_own(exc: BaseException) -> bool:
    return isinstance(exc, McpError) and str(exc) not in _CLIENTS_OWN_ERRORS


def _in_words(cause: BaseException) -> str:
    """Only the kind of most failures: their text can hold a secret (a header
    that isn't valid is quoted) or the server's address."""
    if _servers_own(cause):
        return f"its server answered with an error: {cause}"
    if isinstance(cause, (McpError, UpstreamAuthError)):
        return str(cause)
    if _refused(cause):
        return "the server refused the sign-in (HTTP 401)"
    status = _status(cause)
    return f"the server answered HTTP {status}" if status else type(cause).__name__


def _failure(exc: Exception) -> str:
    """The text of a failed call."""
    return str(exc) if isinstance(exc, UpstreamCallError) else f"{type(exc).__name__}: {exc}"


async def _every_page(session: ClientSession) -> tuple[list[types.Tool], bool]:
    """The tools on every page of a server's list, and whether it came to an
    end: one that is too long, or goes round, is given up with what it had."""
    tools: dict[str, types.Tool] = {}
    cursors: set[str] = set()
    params = None
    for _ in range(_PAGES_MAX):
        page = await session.list_tools(params=params)
        for tool in page.tools:
            tools.setdefault(tool.name, tool)
        if not page.nextCursor:
            return list(tools.values()), True
        if page.nextCursor in cursors:
            break
        cursors.add(page.nextCursor)
        params = types.PaginatedRequestParams(cursor=page.nextCursor)
    return list(tools.values()), False


def _remember(entries: dict, key: str, value: Any, *, limit: int | None = None) -> Any:
    """Store it as the newest entry, and drop the oldest beyond the limit."""
    entries.pop(key, None)
    entries[key] = value
    while len(entries) > (limit or _LISTINGS_MAX):
        del entries[next(iter(entries))]
    return value


def _args_json(arguments: dict) -> str:
    try:
        return json.dumps(arguments, default=str)[:_ARGS_MAX]
    except Exception as exc:  # the call belongs on the record all the same
        return json.dumps(f"could not be written down ({type(exc).__name__})")


def approval_code(request_id: str) -> str:
    """The short code a person approves with (Mira's relay uses the same)."""
    return request_id.replace("-", "")[:6]


def _approval_handler_registered() -> bool:
    """A registered approval handler decides in-process, and blocks: async
    delivery applies to the /approvals queue only."""
    from miragen.factory import get_approval_handler

    return get_approval_handler() is not None


def with_local_time(result: types.CallToolResult, now: datetime) -> types.CallToolResult:
    """The result, led by the time it was produced (minute resolution, the
    agent's zone). Structured content is left as it is."""
    stamp = types.TextContent(type="text", text=f"[{now:%Y-%m-%d %H:%M %Z}]")
    return result.model_copy(update={"content": [stamp, *result.content]})


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)], isError=True)


def _text_result(value: Any) -> types.CallToolResult:
    if isinstance(value, types.CallToolResult):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, types.TextContent) for v in value):
        return types.CallToolResult(content=list(value))
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)])


def _result_status(result: types.CallToolResult) -> str | None:
    """A JSON result's top-level "status" string, else None."""
    if result.isError:
        return None
    text = "".join(c.text for c in result.content if isinstance(c, types.TextContent))
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):  # not JSON, or nested too deep to read
        return None
    status = value.get("status") if isinstance(value, dict) else None
    return status[:40] if isinstance(status, str) else None
