"""The Grok Build harness: base-tier turns on the Grok subscription, over
ACP, with one long-lived ``grok agent`` process per instance.

Design record: docs/design/harnesses.md. In short:

* **Conversation state is Grok's.** Each instance maps to a Grok session,
  resumed with ``session/load`` whenever its process is (re)started. The
  mapping (session id + a hash of the instructions it was created with) is
  persisted beside GROK_HOME, so a container restart continues the same
  conversations.
* **Tools come only from the miragen tool gateway.** The hermetic GROK_HOME
  (config.toml + fail_closed requirements.toml, isolated HOME) declares the
  gateway as the one MCP server; each process gets its instance's gateway
  credential in its environment (``${MIRAGEN_GATEWAY_TOKEN}`` in the config,
  never on disk). An agent profile removes the built-in tools
  (``tools: search_tool, use_tool``), and permission requests for anything
  but a gateway tool are rejected host-side. The gateway enforces approvals
  and fails closed on its own.
* **Subscription only.** The process environment is an allowlist: no
  XAI_API_KEY, no GROK_* overrides, nothing from the operator's shell.
* **Instructions are stable per session.** ``spec.instructions`` goes in
  once as the session's ``rules``. If they change, the next turn forks the
  session so history is kept and the fork carries the new text.
* **Per-turn context rides the prompt.** The memory packet is prepended to
  the turn's prompt (decision 6); it persists in Grok's transcript.

What is verified only against a live, logged-in grok (see the PR): that the
agent profile really removes built-ins, that permission requests carry the
gateway tool names this module keys on, that fork accepts new rules.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

from grok_build_client import AcpRequestError, AcpSession, resolve_grok_bin

from miragen.harness.grok_hermetic import hermetic_home_dir, write_hermetic_home
from miragen.harness.base import (
    HarnessResult, HarnessTurn, InstanceBusyError, MiraRunEnv, TaskStream, cuttable,
    parse_harness_model,
    turn_timed_out, usage_so_far,
)
from miragen.harness.gateway import ToolGateway
from miragen.harness.procs import (
    Proc, adopting_script, end_process, ended, spawned, uncancelled, watching,
)
from miragen.harness.served import ServedLedger
from miragen.harness.timing import APPROVAL, QUEUE, TOOL, TurnTimer
from miragen.harness.grok_lifecycle import (
    OVERFLOW_REASON, Decision, Handoff, Ledger, LifecyclePolicy, SessionStats, ThresholdPolicy,
    accepted_memory_writes, load_policy, memory_save_prompt, rotation_prompt,
)
from miragen.models import AgentProfile, RunUsage, anthropic_usage_fields

logger = logging.getLogger("miragen.harness.grok")

NAME = "grok-build"
GATEWAY_SERVER = "gateway"
GATEWAY_TOKEN_ENV = "MIRAGEN_GATEWAY_TOKEN"
STATE_FILE = "miragen-instances.json"
PROFILE_FILE = "miragen-agent-profile.md"
WRAPPER_FILE = "miragen-grok"
# The only environment a grok process inherits from the container.
ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR",
                 "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
# Tool names that are dispatchers, not tools: allowed only when they carry a
# gateway tool (checked via the call's content).
DISPATCHERS = ("use_tool", "search_tool")
# grok's reasoning-effort levels (grok 1.0.62: low, medium, high, xhigh).
EFFORTS = ("low", "medium", "high", "xhigh")
# The live session option that carries it (ACP configOptions; grok's user
# guide, "Agent mode: session config options").
EFFORT_OPTION = "reasoning_effort"
# How long a turn waits for grok to change it before running at the level
# the session is at.
EFFORT_SET_TIMEOUT_S = 10.0
# How long a timed-out turn may take to end 'cancelled' after session/cancel,
# before its process is killed anyway.
CANCEL_SETTLE_S = 5.0
# How grok says a session no longer fits the model (observed live on
# 2026-10-05, grok 1.0.41). The ACP answer to the prompt is only the JSON-RPC
# "Internal error" (-32603); the detail is a block on stderr:
#   ERROR error=Internal error: {
#     "message": "API error (status 400 Bad Request): invalid-argument: Failed to start
#       sampling: [input_too_large] The prompt is too long for this model's context
#       window (1379801 tokens > 500000 tokens)",            (one line on stderr)
#     "http_status": 400
#   }
# Both must hold. "input_too_large" anywhere else (an echoed prompt or tool
# result), and an earlier overflow quoted in a death message ("ACP agent
# closed ...; stderr: ..."), are not an overflow.
INTERNAL_ERROR_CODE = -32603
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ERROR_BLOCK = re.compile(r"\berror=Internal error: \{\s*$")
_OVERFLOW_MESSAGE = re.compile(
    r'^\s*"message":\s*".*\bFailed to start sampling: \[input_too_large\]')
_OVERFLOW_TOKENS = re.compile(r"\((\d+) tokens > (\d+) tokens\)")
# How long the stderr detail may trail the "Internal error" it explains
# (stderr is drained separately from the ACP stream).
STDERR_LAG_S = 0.2
# Updates that mean a turn has done something: a model response, text sent
# on to the client, a tool call (or a request to make one).
_PROGRESS = frozenset({"usage", "text", "tool_call", "permission_request", "compacted"})


class GrokHarnessError(RuntimeError):
    pass


class GrokContextOverflowError(GrokHarnessError):
    """The session has outgrown the model's context window: every turn in it
    fails before sampling, so the lifecycle policy (which runs after a turn
    that succeeded) never gets to compact or rotate it."""

    def __init__(self, message: str, *, session_id: str | None = None,
                 progressed: bool = False, tokens: int | None = None,
                 window: int | None = None):
        super().__init__(message)
        self.session_id = session_id  # the session that no longer fits
        # The turn had already acted (a model response, text, a tool call)
        # when a later model request in it was refused: retrying would act twice.
        self.progressed = progressed
        self.tokens = tokens          # grok's count of the refused prompt
        self.window = window          # and the model's window, when it says
        # The session's context before this turn, when known (from the
        # instance's state: the last turn's size, 0 in a fresh session).
        self.context_before: int | None = None
        # Set once the instance has been moved to a new session.
        self.session_rotated: str | None = None

    def prompt_alone_too_large(self) -> bool:
        """The turn's own prompt, without the session before it, is past
        the window: a new session would refuse it too."""
        if None in (self.tokens, self.window, self.context_before):
            return False
        return self.tokens - self.context_before > self.window


class GrokPromptTooLargeError(GrokHarnessError):
    """The turn's prompt alone is past the model's context window. The
    session is left as it is: replacing it would not make the prompt fit."""


def is_internal_error(update: dict[str, Any]) -> bool:
    """The agent answered the prompt with JSON-RPC "Internal error" (not: it
    went away, which is a ConnectionError with no code)."""
    return (update.get("code") == INTERNAL_ERROR_CODE
            and str(update.get("message") or "").strip() == "Internal error")


def context_overflow(lines: list[str]) -> dict[str, int | None] | None:
    """grok's input_too_large block among `lines` (see INTERNAL_ERROR_CODE):
    {"tokens": prompt size, "window": model window} (None where it doesn't
    say), or None when the lines hold no such block."""
    clean = [_ANSI.sub("", line) for line in lines]
    for i, line in enumerate(clean):
        if not _ERROR_BLOCK.search(line):
            continue
        for body in clean[i + 1:i + 8]:
            if body.strip().startswith("}"):
                break
            if _OVERFLOW_MESSAGE.search(body):
                size = _OVERFLOW_TOKENS.search(body)
                return {"tokens": int(size[1]) if size else None,
                        "window": int(size[2]) if size else None}
    return None


@dataclass
class GrokSettings:
    grok_home: Path
    workdirs: Path
    gateway_url: str
    grok_bin: str | None = None
    max_processes: int = 3
    idle_s: float = 900.0
    turn_timeout_s: float = 600.0
    # Session lifecycle (grok_lifecycle.py): compaction, rotation, handoff.
    lifecycle: bool = True
    policy: LifecyclePolicy = field(default_factory=ThresholdPolicy)
    handoff_max_chars: int = 4000
    session_retention_days: float = 30.0
    # grok's own auto-compaction, as a safety net above the policy (percent
    # of the model's window; grok-4.7: 500k). None leaves grok's default.
    native_compact_percent: int | None = 90
    # Reasoning effort per process (`--reasoning-effort`): `effort` for every
    # instance, `instance_effort` overriding it by instance name. None leaves
    # grok's default for the model (grok-4.6: high).
    effort: str | None = None
    instance_effort: dict[str, str] = field(default_factory=dict)
    # Instances (glob patterns) started in the background when miragen
    # starts, most recently used first, at most `prewarm_max`: the first turn
    # after a restart finds its process running (grok's start + session/load
    # is ~15 s). No model call is made. Empty: none.
    prewarm: tuple[str, ...] = ()
    prewarm_max: int = 1
    # Idle limit by instance name, overriding `idle_s`: a chat kept warm for
    # days next to background lanes that stop as soon as their turn is done.
    instance_idle_s: dict[str, float] = field(default_factory=dict)

    def effort_for(self, instance: str) -> str | None:
        return self.instance_effort.get(instance, self.effort)

    def idle_for(self, instance: str) -> float:
        return self.instance_idle_s.get(instance, self.idle_s)

    @classmethod
    def from_env(cls, *, gateway_url: str) -> "GrokSettings":
        env = os.environ
        return cls(
            grok_home=Path(env.get("MIRAGEN_GROK_HOME", "/agent/grok-home")),
            workdirs=Path(env.get("MIRAGEN_GROK_WORKDIRS", "/agent/workspaces")),
            gateway_url=gateway_url,
            grok_bin=env.get("GROK_BIN") or None,
            max_processes=int(env.get("MIRAGEN_GROK_MAX_PROCESSES", "3")),
            idle_s=float(env.get("MIRAGEN_GROK_IDLE_S", "900")),
            turn_timeout_s=float(env.get("MIRAGEN_GROK_TURN_TIMEOUT_S", "600")),
            lifecycle=env.get("MIRAGEN_GROK_LIFECYCLE", "on").lower() not in ("off", "0", "false"),
            policy=load_policy(dict(env)),
            handoff_max_chars=int(env.get("MIRAGEN_GROK_HANDOFF_MAX_CHARS", "4000")),
            session_retention_days=float(env.get("MIRAGEN_GROK_SESSION_RETENTION_DAYS", "30")),
            native_compact_percent=(int(env["MIRAGEN_GROK_NATIVE_COMPACT_PERCENT"])
                                    if env.get("MIRAGEN_GROK_NATIVE_COMPACT_PERCENT") else 90),
            effort=_effort(env.get("MIRAGEN_GROK_EFFORT") or None, "MIRAGEN_GROK_EFFORT"),
            instance_effort=_instance_efforts(env.get("MIRAGEN_GROK_INSTANCE_EFFORT", "")),
            prewarm=tuple(p.strip() for p in env.get("MIRAGEN_GROK_PREWARM", "").split(",")
                          if p.strip()),
            prewarm_max=int(env.get("MIRAGEN_GROK_PREWARM_MAX", "1")),
            instance_idle_s=_instance_idles(env.get("MIRAGEN_GROK_INSTANCE_IDLE_S", "")),
        )


def _effort(value: str | None, source: str) -> str | None:
    """A known effort level or None; a typo fails at startup, not as an agent
    that dies on every spawn."""
    if value is None:
        return None
    value = value.strip().lower()
    if value not in EFFORTS:
        raise ValueError(f"{source}: unknown reasoning effort '{value}' (one of {', '.join(EFFORTS)})")
    return value


def _instance_efforts(raw: str) -> dict[str, str]:
    """``MIRAGEN_GROK_INSTANCE_EFFORT=mira-heartbeat=low,other=medium``."""
    efforts: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        name, sep, level = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"MIRAGEN_GROK_INSTANCE_EFFORT: expected instance=level, got '{item}'")
        efforts[name.strip()] = _effort(level, f"MIRAGEN_GROK_INSTANCE_EFFORT ({name.strip()})")
    return efforts


def _instance_idles(raw: str) -> dict[str, float]:
    """``MIRAGEN_GROK_INSTANCE_IDLE_S=mira-heartbeat=120,mira-events=1800``."""
    idles: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        name, sep, seconds = item.partition("=")
        try:
            value = float(seconds) if sep and name.strip() else -1.0
        except ValueError:
            value = -1.0
        if not value >= 0:  # also NaN, which would never compare as idle
            raise ValueError(f"MIRAGEN_GROK_INSTANCE_IDLE_S: expected instance=seconds, got '{item}'")
        idles[name.strip()] = value
    return idles


@dataclass
class _Agent:
    instance: str
    acp: AcpSession
    session_id: str
    ephemeral: bool
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.monotonic)
    proc: Proc | None = None  # grok, as it was started
    seen: set[Proc] = field(default_factory=set)  # what it had started when it was cut
    dead: bool = False  # a turn in it was cut: its process is ended with the turn
    # Turns that hold this agent (reserved under the spawn lock, before the
    # turn takes `lock`): eviction and the reaper never touch a reserved agent.
    reserved: int = 0
    # How starting it went (spawn / initialize / session_open, ms; the
    # session mode), until the turn it was started for records it.
    startup: dict | None = None
    # Reasoning effort, by session id: the level this process last saw a
    # session take (set_config_option), or None once a change's outcome is
    # unknown (it timed out, and grok may still apply it), so the next prompt
    # sets its level again. Kept by session id, so a rotated or forked
    # session is read afresh instead of assumed.
    effort_now: dict[str, str | None] = field(default_factory=dict)
    # An ephemeral run's baseline: the level its session started at. A named
    # instance keeps its baseline in the harness state instead (see
    # GrokHarness._effort_baseline), so it survives a restart.
    effort_baseline: dict[str, str | None] = field(default_factory=dict)

    @property
    def busy(self) -> bool:
        return self.reserved > 0 or self.lock.locked()


def effort_option(options: Any) -> tuple[str | None, list[str] | None] | None:
    """A session's reasoning-effort option as (the level it is at, the levels
    it offers), or None when the session lists no such option. ACP lists an
    option as `{id, currentValue, options: [{value, name}, ...]}`, the
    values possibly in groups (`{group, options: [...]}`). Read tolerantly:
    a part the agent leaves out is None ("not said"), never an error."""
    for opt in options if isinstance(options, list) else []:
        if not isinstance(opt, dict) or (opt.get("id") or opt.get("configId")) != EFFORT_OPTION:
            continue
        current = opt.get("currentValue", opt.get("value"))
        if isinstance(current, dict):
            current = current.get("value")
        values: list[str] = []
        for entry in opt.get("options") or []:
            if not isinstance(entry, dict):
                continue
            nested = entry.get("options")
            for item in nested if isinstance(nested, list) else [entry]:
                if isinstance(item, dict) and isinstance(item.get("value"), str):
                    values.append(item["value"])
        return (current if isinstance(current, str) else None), (values or None)
    return None


def _capability_names(profile: AgentProfile) -> list[tuple[str, dict]]:
    out = []
    for entry in profile.spec.capabilities or [] if profile.spec else []:
        if isinstance(entry, str):
            out.append((entry, {}))
        elif isinstance(entry, dict) and len(entry) == 1:
            name, cfg = next(iter(entry.items()))
            out.append((name, cfg or {}))
    return out


def instructions_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


_GATEWAY_TOOL = re.compile(rf"^{GATEWAY_SERVER}__[A-Za-z0-9_.-]+$")
# Fields that name the tool being called — never its (model-written) input.
_IDENTITY_FIELDS = ("toolName", "tool_name", "name", "title")
_DISPATCH_SERVER = ("server", "server_name", "serverName", "mcp_server")
_DISPATCH_TOOL = ("tool", "tool_name", "toolName", "name")


def _identity(params: dict[str, Any]) -> tuple[list[str], dict | None]:
    call = params.get("toolCall")
    if not isinstance(call, dict):
        return [], None
    names = [call.get(k) for k in _IDENTITY_FIELDS if isinstance(call.get(k), str)]
    meta = call.get("_meta") if isinstance(call.get("_meta"), dict) else {}
    tool_meta = meta.get("x.ai/tool") if isinstance(meta.get("x.ai/tool"), dict) else {}
    if isinstance(tool_meta.get("name"), str):
        names.append(tool_meta["name"])  # grok's own tool identity (seen live)
    raw = call.get("rawInput") if isinstance(call.get("rawInput"), dict) else None
    return names, raw


def is_gateway_tool_call(params: dict[str, Any]) -> bool:
    """Does a permission request concern a gateway tool?

    Only the call's *identity* is examined: a tool-name field that is
    exactly ``gateway__<tool>``, or a use_tool/search_tool dispatch whose
    target server is exactly ``gateway``. Arguments are never searched —
    they are model-written, and a built-in whose input merely mentions a
    gateway tool must still be refused.

    This layer only sees tools that ask permission. Grok auto-runs some
    read-only built-ins without asking, so removing built-ins through the
    agent profile remains the primary barrier; the gateway is the last."""
    names, raw = _identity(params)
    if any(_GATEWAY_TOOL.fullmatch(n) for n in names):
        return True
    if any(n in DISPATCHERS for n in names) and raw is not None:
        server = next((raw[k] for k in _DISPATCH_SERVER if isinstance(raw.get(k), str)), None)
        tool = next((raw[k] for k in _DISPATCH_TOOL if isinstance(raw.get(k), str)), None)
        if server is not None:
            return server == GATEWAY_SERVER and bool(tool)
        return bool(tool and _GATEWAY_TOOL.fullmatch(tool))
    return False


def builtin_tool_call(params: dict[str, Any], enabled: frozenset[str]) -> str | None:
    """The enabled grok built-in this permission request is for, or None.
    Identity fields only, exact names."""
    names, _raw = _identity(params)
    return next((n for n in names if n in enabled), None)


# miragen capability name -> the grok built-in it enables. Everything else
# about these tools stays grok's (web_fetch's SSRF block on private,
# link-local, metadata and loopback addresses is on by default).
NATIVE_CAPABILITIES: dict[str, str] = {"WebSearch": "web_search", "WebFetch": "web_fetch"}


class GrokHarness(MiraRunEnv):
    name = NAME
    native_capabilities = frozenset(NATIVE_CAPABILITIES)

    def __init__(
        self,
        profile: AgentProfile,
        gateway: ToolGateway,
        settings: GrokSettings,
        *,
        session_factory: Callable[..., AcpSession] | None = None,
        system_guidance: str | None = None,
        served: ServedLedger | None = None,
    ):
        if profile.spec is None:
            raise GrokHarnessError("the grok-build harness runs base-tier (spec:) profiles")
        self.profile = profile
        self.gateway = gateway
        self.settings = settings
        self.model = parse_harness_model(profile.spec.model)[1] or None
        caps = {name for name, _ in _capability_names(profile)}
        self.builtins = frozenset(NATIVE_CAPABILITIES[c] for c in caps if c in NATIVE_CAPABILITIES)
        # System instructions = identity + stable profile-level guidance
        # (the voice renderer's 'Speaking aloud' section). Part of the
        # session's rules, so a change forks the session (decision 7).
        from miragen.voice import with_voice_guidance

        self.instructions = with_voice_guidance(profile.spec.instructions or "", system_guidance)
        self._session_factory = session_factory or AcpSession
        self.served = served
        # Clock order (outer waits for inner): approval wait < grok's MCP
        # tool-call timeout < this harness's turn timeout. A gated call can
        # wait approval_timeout_s in the gateway; grok must not give up on
        # that call first, and the turn must not end under it.
        # (Without gated tools grok's own default applies, and the turn
        # timeout stays exactly as configured.)
        self.tool_timeout_s: int | None = (
            profile.approval_timeout_s + 120 if profile.approval_required else None)
        if self.tool_timeout_s and settings.turn_timeout_s < self.tool_timeout_s + 60:
            logger.warning("grok harness: raising the turn timeout from %.0fs to %ds so it "
                           "outlasts gated tool calls", settings.turn_timeout_s,
                           self.tool_timeout_s + 60)
            settings.turn_timeout_s = self.tool_timeout_s + 60
        self._agents: dict[str, _Agent] = {}
        self._maintenance: dict[str, asyncio.Task] = {}
        self.ledger = Ledger(settings.grok_home / "lifecycle")
        # Set by the app: session events for the memory plane
        # (instance, "compacting" | "closed", info).
        self.on_lifecycle: Callable[[str, str, dict], Awaitable[None]] | None = None
        self._spawn_lock = asyncio.Lock()
        self._state_lock = asyncio.Lock()
        self._reaper: asyncio.Task | None = None
        # (instance, reason) pairs already logged for a turn effort that could
        # not be applied: said once per process, then only in the timings.
        self._effort_noted: set[tuple[str, str]] = set()
        self.prepare()

    # ── home, profile, state ─────────────────────────────────────────────
    def prepare(self) -> None:
        home = self.settings.grok_home
        spec = SimpleNamespace(
            web_search="web_search" in self.builtins, web_fetch="web_fetch" in self.builtins,
            auto_compact_percent=(self.settings.native_compact_percent
                                  if self.settings.lifecycle else None),
            mcp_servers=[SimpleNamespace(name=GATEWAY_SERVER, url=self.settings.gateway_url,
                                         bearer_token_env=GATEWAY_TOKEN_ENV,
                                         tool_timeout_sec=self.tool_timeout_s)])
        write_hermetic_home(home, self.profile.name, spec)
        # Built-in tools removed: the MCP dispatchers are all that's left.
        (home / PROFILE_FILE).write_text(
            "---\n"
            f"name: miragen-{self.profile.name}\n"
            "description: miragen base-tier agent; acts only through the miragen tool gateway\n"
            f"tools: {', '.join(['search_tool', 'use_tool', *sorted(self.builtins)])}\n"
            "---\n"
        )
        self.settings.workdirs.mkdir(parents=True, exist_ok=True)

    def _grok_bin(self) -> str | None:
        """grok, started so that it adopts its orphans (procs.ADOPT_ORPHANS).
        Looked for at each start, as the client does; when there is none to
        run, the client gets to say so."""
        real = resolve_grok_bin(self.settings.grok_bin)
        if real is None or not os.access(real, os.X_OK):
            return self.settings.grok_bin
        wrapper, script = self.settings.grok_home / WRAPPER_FILE, adopting_script(real)
        if not wrapper.is_file() or wrapper.read_text() != script:
            fresh = wrapper.with_suffix(".new")  # never write to one that is being run
            fresh.write_text(script)
            fresh.chmod(0o700)
            os.replace(fresh, wrapper)
        return str(wrapper)

    def _state_path(self) -> Path:
        return self.settings.grok_home / STATE_FILE

    def _load_state(self) -> dict[str, dict]:
        try:
            return json.loads(self._state_path().read_text())
        except (FileNotFoundError, ValueError):
            return {}

    async def _save_instance(self, instance: str, session_id: str, *,
                             update_pending: bool = False) -> None:
        await self._update_instance(instance, session_id=session_id,
                                    instructions_sha=instructions_hash(self.instructions),
                                    instructions_update_pending=update_pending)

    async def _update_instance(self, instance: str, **fields: Any) -> dict:
        """Merge fields into the instance's state (lifecycle counters survive
        a session_id change)."""
        async with self._state_lock:
            state = self._load_state()
            entry = {**state.get(instance, {}), **fields, "updated_at": time.time()}
            state[instance] = entry
            tmp = self._state_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
            os.replace(tmp, self._state_path())
            return entry

    def _env(self, instance: str) -> dict[str, str]:
        env = {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
        env.update({
            "HOME": str(hermetic_home_dir(self.settings.grok_home)),
            "GROK_HOME": str(self.settings.grok_home),
            GATEWAY_TOKEN_ENV: self.gateway.credential(instance),
        })
        env.update(self._mirarun_env(instance))
        return env

    # ── processes ────────────────────────────────────────────────────────
    async def _permission(self, params: dict[str, Any]) -> str:
        if is_gateway_tool_call(params) or builtin_tool_call(params, self.builtins):
            return "allow"
        logger.warning("grok harness: refused a non-gateway tool permission request")
        return "deny"

    async def _spawn(self, instance: str, *, ephemeral: bool) -> _Agent:
        workdir = self.settings.workdirs / instance
        workdir.mkdir(parents=True, exist_ok=True)
        effort = self.settings.effort_for(instance)
        acp = self._session_factory(
            grok_bin=self._grok_bin(),
            grok_home=str(self.settings.grok_home),
            always_approve=False,
            model=self.model,
            env=self._env(instance),
            permission_handler=self._permission,
            extra_args=["--agent-profile", str(self.settings.grok_home / PROFILE_FILE),
                        *(["--reasoning-effort", effort] if effort else [])],
            cwd=str(workdir),
            strict_auth=True,
        )
        startup: dict = {"t_spawn": time.monotonic(), "effort": effort}
        proc = None
        try:
            await acp.start()
            proc = spawned(acp._proc)
            opened = time.monotonic()
            session_id = await self._open_session(acp, instance, str(workdir), ephemeral=ephemeral,
                                                  startup=startup)
            startup.update(getattr(acp, "start_timings", None) or {})
            startup["session_open_ms"] = round((time.monotonic() - opened) * 1000, 1)
        except BaseException:
            if acp.close_reason:  # it died on its own: say why, not just "closed"
                logger.warning("grok harness: agent for %s died while starting: %s",
                               instance, acp.close_reason)
            await self._end(acp, proc or spawned(acp._proc), instance)  # never leave a half-started agent running
            raise
        return _Agent(instance=instance, acp=acp, proc=proc, session_id=session_id, ephemeral=ephemeral,
                      startup=startup)

    async def _open_session(self, acp: AcpSession, instance: str, cwd: str, *,
                            ephemeral: bool, startup: dict | None = None) -> str:
        startup = {} if startup is None else startup
        rules = {"rules": self.instructions} if self.instructions else {}
        known = None if ephemeral else self._load_state().get(instance)
        if known:
            if known.get("instructions_sha") == instructions_hash(self.instructions):
                startup["session_mode"] = "load"
                return await acp.session_load(known["session_id"], cwd, mcp_servers=[])
            # Instructions changed. Grok fixes a session's system rules at
            # session/new — neither fork nor load accepts new ones (verified
            # live, grok 1.0.41). So: fork (history kept), and deliver the new
            # instructions once, in the first turn of the fork (decision 7).
            try:
                forked = await acp.request("_x.ai/session/fork", {
                    "sourceSessionId": known["session_id"], "sourceCwd": cwd, "newCwd": cwd,
                    "mcpServers": []})
                session_id = str((forked or {}).get("newSessionId") or "")
                if session_id:
                    startup["session_mode"] = "fork"
                    await acp.session_load(session_id, cwd, mcp_servers=[])
                    await self._save_instance(instance, session_id, update_pending=True)
                    logger.info("grok harness: forked %s for new instructions", instance)
                    return session_id
            except Exception as exc:
                logger.warning("grok harness: fork of %s failed (%s); starting a new session",
                               instance, exc)
        startup["session_mode"] = "new"
        session_id = await acp.session_new(cwd, mcp_servers=[], yolo=False, meta=rules)
        if not ephemeral:
            await self._save_instance(instance, session_id)
            await self._keep_effort_baseline(instance, acp, session_id)
            if not (known or {}).get("session_started_at"):
                await self._update_instance(instance, seq=int((known or {}).get("seq") or 1),
                                            session_started_at=time.time(), turns=0,
                                            compactions=0, context_tokens=0, memory_writes=0)
        return session_id

    async def _agent_for(self, instance: str, *, ephemeral: bool,
                         timer: TurnTimer | None = None) -> _Agent:
        """The instance's process, started if need be. `timer` gets the time
        before a start as a `spawn_wait` span: behind another instance's
        spawn, and stopping idle processes to make room."""
        # A running process needs no lock: a warm turn must never wait behind
        # another instance's spawn (a prewarm holds the lock for ~15 s).
        agent = self._agents.get(instance)
        if agent is not None and agent.acp.alive:
            agent.reserved += 1
            return agent
        waited = timer.begin("spawn_wait") if timer is not None else 0
        try:
            async with self._spawn_lock:
                agent = self._agents.get(instance)
                if agent is not None and agent.acp.alive:
                    agent.reserved += 1
                    return agent
                if agent is not None:  # died since last turn: resume via session/load
                    await self._drop(instance)
                await self._evict_for_capacity()
                if timer is not None:
                    timer.end(waited)
                agent = await self._spawn(instance, ephemeral=ephemeral)
                agent.reserved += 1
                self._agents[instance] = agent
                self._ensure_reaper()
                return agent
        finally:   # the wait was cancelled, or another turn had started it
            if timer is not None:
                timer.end(waited)

    async def prewarm(self) -> list[str]:
        """Start the configured instances' processes ahead of their first
        turn (see GrokSettings.prewarm). Best effort: a failure is logged and
        the turn starts the process as it would have anyway."""
        patterns = self.settings.prewarm
        if not patterns or self.settings.prewarm_max <= 0:
            return []
        state = self._load_state()
        ranked = sorted(
            # Not an instance with MiraRun execution refs: its process must
            # start with the refs of the turn that needs it.
            (name for name, entry in state.items()
             if entry.get("session_id") and not entry.get("mirarun")
             and any(fnmatch.fnmatchcase(name, p) for p in patterns)),
            key=lambda name: float(state[name].get("updated_at")
                                   or state[name].get("session_started_at") or 0),
            reverse=True)
        # Never more than the process cap allows without evicting the others.
        room = max(0, self.settings.max_processes - len(self._agents))
        warmed: list[str] = []
        for name in ranked[:min(self.settings.prewarm_max, room)]:
            if name in self._agents:
                continue
            started = time.monotonic()
            try:
                agent = await self._agent_for(name, ephemeral=False)
            except Exception as exc:  # noqa: BLE001 — best effort; the turn spawns it
                logger.warning("grok harness: prewarm of %s failed: %s", name, exc)
                continue
            agent.reserved -= 1
            # Started ahead of time: its first turn is warm, not this start's.
            agent.startup = None
            agent.last_used = time.monotonic()
            warmed.append(name)
            logger.info("grok harness: prewarmed %s in %.1f s", name, time.monotonic() - started)
        return warmed

    async def _evict_for_capacity(self) -> None:
        idle = sorted((a for a in self._agents.values() if not a.busy),
                      key=lambda a: a.last_used)
        while len(self._agents) >= self.settings.max_processes and idle:
            victim = idle.pop(0)
            # Reserved since the list was made (the lock-free path above)?
            if victim.busy or self._agents.get(victim.instance) is not victim:
                continue
            await self._drop(victim.instance)

    async def _drop(self, instance: str) -> None:
        agent = self._agents.pop(instance, None)
        if agent is not None:
            with contextlib.suppress(Exception):
                await uncancelled(agent.acp.close())

    async def _end(self, acp: AcpSession, proc: Proc | None, instance: str,
                   seen: set[Proc] = frozenset()) -> None:
        """End a grok process and every command it or an earlier process of
        this instance started: they all carry the instance's gateway token.
        (close() kills its process group at once; a command can leave that.)"""
        await uncancelled(end_process(proc, acp.close(), self.gateway.credential(instance),
                                      seen=seen, graceful=False))

    async def _finish(self, agent: _Agent, *, ephemeral: bool) -> None:
        """The end of a turn, for its process. The agent stays reserved until
        its process is gone, so nothing else drops it and calls it done."""
        try:
            if ephemeral or agent.dead:
                if self._agents.get(agent.instance) is agent:
                    del self._agents[agent.instance]
                await self._end(agent.acp, agent.proc, agent.instance, agent.seen)
        finally:
            agent.reserved -= 1

    async def _wind_down(self, agent: _Agent) -> None:
        """Let a turn that is being cut end before its process is killed:
        under ACP the agent answers session/cancel by ending the prompt
        'cancelled' once it has wound the turn down. A kill before then can
        catch it writing the session file, and the next turn's session/load
        gets a session it cannot read."""
        agent.dead = True

        async def cancel() -> None:
            # Around the sending too: a grok that reads nothing blocks it.
            async with asyncio.timeout(CANCEL_SETTLE_S):
                await agent.acp.cancel(agent.session_id, settle_s=CANCEL_SETTLE_S)

        agent.seen = await watching(agent.proc, cancel())

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_idle(), name="grok-harness-reaper")

    async def _reap_idle(self) -> None:
        shortest = min([self.settings.idle_s, *self.settings.instance_idle_s.values()])
        while self._agents:
            await asyncio.sleep(min(60.0, max(1.0, shortest / 4)))
            now = time.monotonic()
            for agent in list(self._agents.values()):
                if not agent.busy and now - agent.last_used > self.settings.idle_for(agent.instance):
                    logger.info("grok harness: stopping idle process for %s", agent.instance)
                    async with self._spawn_lock:
                        # Re-checked under the lock: a turn may have taken it.
                        if not agent.busy and self._agents.get(agent.instance) is agent:
                            await self._drop(agent.instance)

    # ── turns ────────────────────────────────────────────────────────────
    def _key(self, turn: HarnessTurn) -> tuple[str, bool]:
        if turn.use_history and turn.instance:
            return turn.instance, False
        return f"run-{turn.run_id or os.urandom(6).hex()}", True

    def _update_pending(self, instance: str, ephemeral: bool) -> bool:
        if ephemeral:
            return False
        return bool((self._load_state().get(instance) or {}).get("instructions_update_pending"))

    def _compose(self, turn: HarnessTurn, *, instructions_update: bool = False,
                 handoff: Handoff | None = None) -> str:
        parts = []
        if handoff is not None:
            parts.append(handoff.render())
        if instructions_update:
            parts.append(
                "<instructions-update source=\"miragen\">\nYour system instructions have "
                "changed. These replace the instructions you were given at the start of this "
                f"conversation, from now on:\n\n{self.instructions}\n</instructions-update>")
        if turn.extra_instructions:
            parts.append(f"<context source=\"miragen\">\n{turn.extra_instructions}\n</context>")
        parts.append(turn.prompt)
        return "\n\n".join(parts)

    async def _turn(self, turn: HarnessTurn, on_text: Callable[[str], None] | None) -> HarnessResult:
        """One turn, timed (Mira#86): the result (or the error) carries where
        the time went, and one INFO line says it.

        A turn refused because its session has outgrown the model's context
        window gets the session replaced (see _recover_overflow). It is tried
        once more in the new session only if the refused try had done
        nothing yet: a try that already made a tool call, sent text or got a
        model response fails, since a second try would do all of that again.
        The next turn then finds the new session. Either way the result (or
        the error) says `session_rotated = "context_overflow"`, and the
        timings cover both tries and the replacement between them (span
        `overflow_recovery`; `first_update_ms` is the try that answered)."""
        timer = TurnTimer(NAME)
        rotated: str | None = None
        try:
            try:
                result = await self._timed_turn(turn, on_text, timer)
            except GrokContextOverflowError as overflow:
                instance, ephemeral = self._key(turn)
                if ephemeral or not self.settings.lifecycle:
                    raise
                if not overflow.progressed and overflow.prompt_alone_too_large():
                    # grok refused the turn's first request for the prompt's
                    # own size: the session is not what doesn't fit.
                    size = overflow.tokens - overflow.context_before  # type: ignore[operator]
                    self.ledger.write(instance, "prompt_too_large", session_id=overflow.session_id,
                                      tokens=overflow.tokens, window=overflow.window,
                                      context_before=overflow.context_before)
                    raise GrokPromptTooLargeError(
                        f"the prompt alone is about {size} tokens, past the model's "
                        f"{overflow.window}-token context window; the session was kept "
                        f"({overflow.context_before} context tokens)") from overflow
                # Nothing can run in that session any more, a memory save
                # included: open a new one without asking it for a note.
                logger.warning("grok harness: %s outgrew the model's context window; "
                               "starting a new session", instance)
                with timer.span("overflow_recovery"):
                    replaced = await self._recover_overflow(instance, overflow)
                if not replaced:
                    raise  # the replacement failed: ledgered as maintenance_failed
                rotated = overflow.session_rotated = OVERFLOW_REASON
                if overflow.progressed:
                    logger.warning("grok harness: %s's turn had already acted when it was "
                                   "refused; not retrying it", instance)
                    raise
                cold = timer.cold
                timer.reset_first("first_update")
                result = await self._timed_turn(turn, on_text, timer)
                timer.cold = bool(cold or timer.cold)
                result.session_rotated = rotated
                # The refused try's API time went unreported.
                timer.mark_provider_partial()
        except (Exception, asyncio.CancelledError) as exc:
            timings = self._safe_timings(timer, None, turn, failed=True)
            with contextlib.suppress(Exception):
                exc.timings = timings  # type: ignore[attr-defined]
                if rotated and getattr(exc, "session_rotated", None) is None:
                    exc.session_rotated = rotated  # type: ignore[attr-defined]
            raise
        result.timings = self._safe_timings(timer, result.usage, turn, failed=False)
        return result

    async def _turn_failed(self, agent: _Agent, update: dict[str, Any], stderr_mark: int, *,
                           progressed: bool, ephemeral: bool,
                           context_before: int | None = None) -> None:
        """Raise the error for a turn grok answered with `update` (an error):
        GrokContextOverflowError when grok's own stderr says the session
        outgrew the model, else GrokHarnessError. Called without the agent's
        lock: stderr can trail the error by a moment, and only an "Internal
        error" (the one an overflow comes as) is worth waiting for."""
        new = agent.acp.stderr_since(stderr_mark)
        overflow = None
        if is_internal_error(update):
            deadline = time.monotonic() + STDERR_LAG_S
            while (overflow := context_overflow(new)) is None and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
                new = agent.acp.stderr_since(stderr_mark)
        if overflow is None and update.get("code") == INTERNAL_ERROR_CODE:
            # Not a shape this harness knows (any -32603, whatever its
            # message): if grok reworded its overflow report, this is where
            # it shows.
            logger.warning("grok harness: %s: grok answered %r (-32603) and its stderr says "
                           "no known reason: %s", agent.instance, update.get("message"),
                           " | ".join(new[-5:]) or "(nothing)")
            if not ephemeral:
                self.ledger.write(agent.instance, "internal_error",
                                  session_id=agent.session_id,
                                  message=str(update.get("message"))[:200],
                                  stderr=[line[:300] for line in new[-5:]])
        message = f"grok: {update.get('message')}"
        if update.get("message") != agent.acp.close_reason:  # that one has it already
            detail = new[-5:] if new else agent.acp.stderr_tail()[-5:]
            message += f"; stderr: {' | '.join(detail)}"
        if overflow is not None:
            error = GrokContextOverflowError(message, session_id=agent.session_id,
                                             progressed=progressed, **overflow)
            error.context_before = context_before
            raise error
        raise GrokHarnessError(message)

    def _safe_timings(self, timer: TurnTimer, usage: RunUsage | None, turn: HarnessTurn, *,
                      failed: bool) -> dict | None:
        """The turn's timings and its log line; measurement never fails a
        turn, nor replaces a failed turn's real error."""
        try:
            timings = self._finish_timings(timer, usage, timer.instance)
            logger.info("grok harness: turn %s %s%s", turn.run_id,
                        "failed after " if failed else "", timer.summary_line(timings["summary"]))
            return timings
        except Exception:  # measurement must never fail a turn
            logger.debug("grok harness: timings for %s failed", turn.run_id, exc_info=True)
            return None

    def _finish_timings(self, timer: TurnTimer, usage: RunUsage | None,
                        instance: str | None) -> dict:
        # Tool listings THIS instance's agent ran during this turn (its
        # tools/list on spawn); another instance's spawn is not this turn's.
        for entry in list(self.gateway.listings):
            if entry.get("instance") == instance and entry["start"] >= timer.t0:
                timer.add("list_tools", entry["start"], entry.get("end"),
                          upstream=entry["upstream"], ok=entry.get("ok"),
                          cached=entry["cached"] or None, backing_off=entry["backing_off"] or None,
                          error=entry.get("error"))
        timer.spans.sort(key=lambda sp: sp["start_ms"])
        api = usage.api_duration_ms if usage is not None else None
        return timer.as_dict(model_api_ms=api)

    @staticmethod
    def _note_session(agent: _Agent, timer: TurnTimer) -> None:
        """The model and effort grok lists for the session, as it runs now."""
        options = (getattr(agent.acp, "config_options", None) or {}).get(agent.session_id)
        listed = effort_option(options)
        timer.effort = agent.effort_now.get(agent.session_id, listed[0] if listed else None)
        for option in options if isinstance(options, list) else []:
            if isinstance(option, dict) and option.get("id") == "model":
                model = option.get("currentValue")
                timer.model = model if isinstance(model, str) else None

    def _harvest_waits(self, log: Any, timer: TurnTimer) -> None:
        """What the gateway saw of the turn's tools. It serves every tool but
        grok's own web built-ins, whose time grok does not report: with those
        on, tool time is a lower bound, and unknown when the gateway saw none.
        Requests to the model are not visible at all, only their reported sum."""
        timer.observe(APPROVAL)
        if self.builtins:
            timer.mark_partial(TOOL)
        else:
            timer.observe(TOOL)
        if any("end" not in t for t in log.timings):
            timer.mark_partial(TOOL)
        if any("end" not in w for w in log.approval_waits):
            timer.mark_partial(APPROVAL)
        for wait in log.approval_waits:
            timer.add("approval_wait", wait["start"], wait.get("end") or time.monotonic(),
                      tool=wait["tool"], unfinished=None if "end" in wait else True)

    async def _timed_turn(self, turn: HarnessTurn, on_text: Callable[[str], None] | None,
                          timer: TurnTimer) -> HarnessResult:
        instance, ephemeral = self._key(turn)
        timer.instance = instance
        # A compaction or rotation still running for this instance finishes
        # first: the turn must land in the session it leaves behind.
        pending = self._maintenance.get(instance)
        if pending is not None and not ephemeral:
            with timer.span("lifecycle_wait"), contextlib.suppress(Exception):
                await asyncio.shield(pending)
        await self._remember_mirarun(instance, ephemeral, turn.mirarun)
        acquired = time.monotonic()
        try:
            agent = await self._agent_for(instance, ephemeral=ephemeral, timer=timer)
        finally:
            self._forget_mirarun(instance)
        timer.add("agent", acquired, time.monotonic())
        startup, agent.startup = agent.startup, None
        timer.cold = startup is not None
        if startup is not None:
            # Spawned for this turn: process, ACP initialize, then the session,
            # from when the spawn really began (after any wait on the spawn
            # lock and capacity eviction inside the `agent` span).
            at = startup.get("t_spawn", acquired)
            for name in ("spawn", "initialize", "session_open"):
                ms = startup.get(f"{name}_ms")
                if ms is not None:
                    timer.add(name, at, at + ms / 1000,
                              mode=startup.get("session_mode") if name == "session_open" else None,
                              effort=startup.get("effort") if name == "spawn" else None)
                    at += ms / 1000
        deliver_update = self._update_pending(instance, ephemeral)
        handoff: Handoff | None = None
        failure: dict[str, Any] | None = None   # the error grok answered with
        progressed = False                       # the turn had done something by then
        chunks: list[str] = []
        end: dict[str, Any] = {}
        context_tokens: int | None = None
        responses: list[dict] = []  # one per model request (response_completed)
        tool_rounds = 0
        native_compactions: list[dict] = []
        try:
            waited = time.monotonic()
            async with agent.lock:
                timer.add("lock_wait", waited, time.monotonic())
                timer.observe(QUEUE)
                agent.last_used = time.monotonic()
                # Under the lock: a turn queued behind the one that delivers
                # the handoff must not send it again.
                handoff = None if ephemeral else self._pending_handoff(instance)
                context_before = None if ephemeral else self._context_before(instance, agent)
                stderr_mark = agent.acp.stderr_mark()
                with self.gateway.turn(instance, turn.run_id,
                                       secret_env=turn.secret_env) as log:
                    try:
                        async with asyncio.timeout(self.settings.turn_timeout_s):
                            after_tool = False
                            with timer.span("compose"):
                                text_in = self._compose(turn, instructions_update=deliver_update,
                                                        handoff=handoff)
                            await self._apply_effort(agent, turn.effort, timer)
                            self._note_session(agent, timer)
                            timer.event("prompt_sent", chars=len(text_in))
                            first = True
                            async for update in agent.acp.prompt(agent.session_id, text_in):
                                kind = update.get("type")
                                if first:
                                    timer.event("first_update", type=kind)
                                    first = False
                                if kind in _PROGRESS:
                                    progressed = True
                                if kind == "usage":
                                    context_tokens = update["context_tokens"]
                                    responses.append(update.get("usage") or {})
                                    timer.event("model_response", context_tokens=context_tokens,
                                                output_tokens=(update.get("usage") or {}).get(
                                                    "output_tokens"))
                                elif kind == "compacted":
                                    native_compactions.append(update)
                                elif kind == "tool_call":
                                    if not after_tool:
                                        tool_rounds += 1
                                    after_tool = True
                                elif kind == "text":
                                    text = update["data"]
                                    # Grok streams each message segment around a
                                    # tool call separately; keep them apart.
                                    if after_tool and chunks and not chunks[-1].endswith("\n"):
                                        text = "\n\n" + text
                                    after_tool = False
                                    chunks.append(text)
                                    if on_text:
                                        on_text(text)
                                elif kind == "error":
                                    failure = update  # the prompt's last update
                                elif kind == "end":
                                    end = update
                                    turn.partial.settled = True
                                    timer.event("end", stop=update.get("stopReason"))
                            if (handoff is not None and failure is None and end
                                    and end.get("stopReason") not in ("cancelled", "refusal")):
                                # Delivered: cleared before the lock goes.
                                await self._update_instance(instance, handoff=None, handoff_extra=None)
                    except TimeoutError:
                        await self._wind_down(agent)
                        raise turn_timed_out(GrokHarnessError, self.settings.turn_timeout_s) from None
                    except asyncio.CancelledError:
                        # Stopped on request, or the caller went away: as for
                        # a timeout, the process must not carry on with it.
                        await self._wind_down(agent)
                        raise
                    finally:
                        # However it ended: all there is of a failed or cut turn.
                        turn.partial.result = HarnessResult(
                            output="".join(chunks), tool_calls=self.gateway.calls_so_far(log),
                            usage=_partial_usage(end.get("usage") or {}, responses=responses,
                                                 tool_rounds=tool_rounds,
                                                 context_tokens=context_tokens))
                        # Also when the turn timed out or the agent died: the
                        # slow tool is what a failed turn's waterfall is for.
                        self._harvest_waits(log, timer)
                        for t in log.timings:
                            timer.add("tool_call", t["start"], t.get("end") or time.monotonic(),
                                      unfinished=None if t.get("end") else True, tool=t.get("tool"),
                                      upstream=t.get("upstream"), ok=t.get("ok"),
                                      connect_ms=t.get("connect_ms"), call_ms=t.get("call_ms"),
                                      reauthorized=t.get("reauthorized"))
                    calls = list(log.calls)
                agent.last_used = time.monotonic()
        finally:
            await uncancelled(self._finish(agent, ephemeral=ephemeral))
        if failure is not None:
            await self._turn_failed(agent, failure, stderr_mark,
                                    progressed=progressed or bool(calls), ephemeral=ephemeral,
                                    context_before=context_before)
        if not agent.acp.alive and not ephemeral:
            await self._drop(instance)  # next turn respawns and session/loads
        stop = end.get("stopReason")
        if deliver_update and stop not in ("cancelled", "refusal"):
            await self._save_instance(instance, agent.session_id)  # delivered: clear pending
        if not ephemeral and self.served is not None and stop not in ("cancelled", "refusal"):
            own = int((self._load_state().get(instance) or {}).get("seq") or 1)
            seq = self.served.seq_for(instance, NAME, own)
            if seq != own:  # back from another harness: a new plane session, never an old one
                await self._update_instance(instance, seq=seq)
            self.served.mark(instance, NAME, seq)
        if not ephemeral and self.settings.lifecycle and stop not in ("cancelled", "refusal"):
            with timer.span("after_turn"):
                await self._after_turn(instance, context_tokens, native_compactions, calls)
        if stop == "cancelled":
            raise GrokHarnessError("turn was cancelled")
        if stop == "refusal":
            raise GrokHarnessError("the model refused the turn")
        return HarnessResult(output="".join(chunks), usage=_usage(end.get("usage") or {}, responses=responses,
                                                  tool_rounds=tool_rounds,
                                                  context_tokens=context_tokens),
                             tool_calls=calls)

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

    # ── session lifecycle ────────────────────────────────────────────────
    def _pending_handoff(self, instance: str) -> Handoff | None:
        entry = self._load_state().get(instance) or {}
        raw = entry.get("handoff")
        return Handoff.from_json(raw, entry.get("handoff_extra")) if raw else None

    def _context_before(self, instance: str, agent: _Agent) -> int | None:
        """The session's context size before a turn, from the state, or
        None when the state can't say (another session's entry, or turns
        that never reported their size)."""
        entry = self._load_state().get(instance) or {}
        if entry.get("session_id") != agent.session_id:
            return None
        tokens = int(entry.get("context_tokens") or 0)
        if tokens == 0 and int(entry.get("turns") or 0) > 0:
            return None
        return tokens

    def _stats(self, entry: dict) -> SessionStats:
        return SessionStats(
            context_tokens=int(entry.get("context_tokens") or 0),
            compactions=int(entry.get("compactions") or 0),
            turns=int(entry.get("turns") or 0),
            age_s=time.time() - float(entry.get("session_started_at") or time.time()),
            seq=int(entry.get("seq") or 1))

    async def _after_turn(self, instance: str, context_tokens: int | None,
                          native: list[dict], calls: list) -> None:
        entry = self._load_state().get(instance) or {}
        writes = accepted_memory_writes(calls)
        fields: dict[str, Any] = {
            "turns": int(entry.get("turns") or 0) + 1,
            "compactions": int(entry.get("compactions") or 0) + len(native),
            "memory_writes": int(entry.get("memory_writes") or 0) + writes,
        }
        if writes:
            fields["last_memory_write_at"] = time.time()
        if context_tokens is not None:
            fields["context_tokens"] = context_tokens
        for c in native:
            # grok compacted on its own (its safety net): no memory save ran first.
            self.ledger.write(instance, "compaction", trigger="grok", seq=entry.get("seq", 1),
                              tokens_before=c.get("tokens_before"),
                              tokens_after=c.get("tokens_after"))
        entry = await self._update_instance(instance, **fields)
        stats = self._stats(entry)
        self.ledger.write(instance, "turn", seq=stats.seq, context_tokens=stats.context_tokens,
                          turns=stats.turns, compactions=stats.compactions, memory_writes=writes)
        if native and self.on_lifecycle:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "compacting", {"trigger": "grok"})
        decision = self.settings.policy.decide(stats)
        if decision.action == "none":
            return
        if decision.action == "rotate":
            # Visible at once (GET /instances): the next turn lands in a new
            # session, so a client adds its own recent-transcript context.
            await self._update_instance(instance, rotation_pending=True)
        self._schedule(instance, decision)

    def _schedule(self, instance: str, decision: Decision, *,
                  overflow: GrokContextOverflowError | None = None) -> asyncio.Task:
        task = asyncio.create_task(self._maintain(instance, decision, overflow=overflow),
                                   name=f"grok-maintenance-{instance}")
        self._maintenance[instance] = task
        task.add_done_callback(lambda t: self._maintenance.pop(instance, None)
                               if self._maintenance.get(instance) is t else None)
        return task

    async def rotate(self, instance: str, reason: str = "requested") -> dict:
        """Rotate now (e.g. the user asked for a fresh start): memory save +
        handoff, then a new session. Waits for it to finish."""
        pending = self._maintenance.get(instance)
        if pending is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(pending)
        if not self._load_state().get(instance):
            raise KeyError(instance)
        await self._update_instance(instance, rotation_pending=True)
        await self._schedule(instance, Decision("rotate", reason))
        return self.session_info(instance)

    async def _prompt_text(self, agent: _Agent, text: str) -> tuple[str, int | None, list[dict]]:
        """A maintenance prompt (memory save, compaction, handoff note): at
        the instance's own reasoning effort, whatever the last chat turn
        asked for."""
        await self._apply_effort(agent, None)
        chunks: list[str] = []
        context: int | None = None
        compacted: list[dict] = []
        async with asyncio.timeout(self.settings.turn_timeout_s):
            async for update in agent.acp.prompt(agent.session_id, text):
                kind = update.get("type")
                if kind == "text":
                    chunks.append(update["data"])
                elif kind == "usage":
                    context = update["context_tokens"]
                elif kind == "compacted":
                    compacted.append(update)
                elif kind == "error":
                    raise GrokHarnessError(f"grok: {update.get('message')}")
        return "".join(chunks), context, compacted

    async def _apply_effort(self, agent: _Agent, requested: str | None,
                            timer: TurnTimer | None = None) -> None:
        """Put the agent's session at the reasoning effort the next prompt
        should run at, under the agent's lock, right before that prompt.

        Effort is session state: a level a turn asks for stays until changed.
        So a turn that asks for none goes back to the instance's configured
        level (GrokSettings.effort_for), or, with none configured, to its
        baseline: grok's default, the level a session started with no
        configured level was at, kept in the instance's state so that a
        restarted process, which loads the session at whatever level the
        last turn left, still knows where to go back to (_effort_baseline).
        With neither, a turn's own level would stay for every later turn, so
        it is refused (`no_baseline`), and a turn without one makes no call. The level a
        session is at is what grok lists for it (configOptions, from
        session/new, session/load and every change), never assumed from the
        spawn flag.

        Never fails the turn. A session that does not offer the option (or
        the level) is left as it is, and a change grok refuses, does not take
        or does not answer in time leaves the level it is at; each reason is
        logged once per instance and recorded in the turn's timings (span
        `effort`). A change that timed out may still be applied late, so the
        level is then unknown and the next prompt sets it again. A turn with
        no effort of its own whose session is already where it should be
        makes no call and records nothing."""
        sid = agent.session_id
        options = (getattr(agent.acp, "config_options", None) or {}).get(sid)
        option = effort_option(options)
        if option is None:
            if requested is not None:
                self._note_effort(agent.instance, "not_offered",
                                  "grok lists no reasoning_effort option for this session; "
                                  "turns run at the level it is at")
                if timer is not None:
                    timer.event("effort", requested=requested, action="skipped",
                                reason="not_offered")
            return
        listed, offered = option
        current = agent.effort_now.get(sid, listed)  # None: not known
        configured = self.settings.effort_for(agent.instance)
        baseline = await self._effort_baseline(agent, listed, configured)
        target = requested or configured or baseline
        if target is None or target == current:
            if requested is not None and timer is not None:
                timer.event("effort", requested=requested, level=current, action="unchanged")
            return
        if configured is None and baseline is None:
            # Only a turn's own level gets here, and nothing would bring the
            # session back from it.
            self._note_effort(agent.instance, "no_baseline",
                              "no reasoning effort is configured and the level this instance's "
                              "session started at is not known, so a turn's effort could not be "
                              "undone; turns run at the level the session is at (set "
                              "MIRAGEN_GROK_EFFORT to allow per-turn effort)")
            if timer is not None:
                timer.event("effort", requested=requested, level=current, action="skipped",
                            reason="no_baseline")
            return
        if offered is not None and target not in offered:
            self._note_effort(agent.instance, f"not_offered:{target}",
                              f"grok does not offer reasoning effort {target!r} for this session "
                              f"(it offers {', '.join(offered)})")
            if timer is not None:
                timer.event("effort", requested=requested, target=target, level=current,
                            action="skipped", reason="not_offered")
            return
        if configured is not None and not agent.ephemeral:
            # Before the first change: a pre-existing entry must not later
            # take this level for grok's default.
            await self._mark_effort_unknown(agent.instance)
        started = time.monotonic()
        try:
            answered = await agent.acp.set_config_option(sid, EFFORT_OPTION, target,
                                                         timeout=EFFORT_SET_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 — the turn runs at the level it is at
            if isinstance(exc, TimeoutError):
                error = f"timed out after {EFFORT_SET_TIMEOUT_S:g}s"
            else:
                error = f"{type(exc).__name__}: {exc}"[:200]
            if not isinstance(exc, AcpRequestError):
                # No answer (a timeout, or the agent went away): grok may
                # still apply the change, so the level is no longer known and
                # the next prompt sets it again.
                agent.effort_now[sid] = current = None
            self._note_effort(agent.instance, f"failed:{type(exc).__name__}",
                              f"could not set reasoning effort {target!r} ({error}); the prompt "
                              f"runs at {current or 'the level the session is at'}")
            if timer is not None:
                timer.add("effort", started, time.monotonic(), requested=requested, target=target,
                          level=current, action="failed", error=error)
            return
        after = effort_option(answered)
        now = after[0] if after is not None and after[0] is not None else target
        agent.effort_now[sid] = now
        if now != target:
            # Accepted, not taken: grok drops the level with a warning when
            # the model does not support reasoning effort.
            self._note_effort(agent.instance, f"ignored:{target}",
                              f"grok accepted reasoning effort {target!r} but the session "
                              f"stays at {now!r}")
        if timer is not None:
            timer.add("effort", started, time.monotonic(), requested=requested, target=target,
                      level=now, action="set" if now == target else "ignored")

    async def _effort_baseline(self, agent: _Agent, listed: str | None,
                               configured: str | None) -> str | None:
        """The level a turn without effort goes back to when none is
        configured: grok's default for the instance, i.e. the level a session
        started with no `--reasoning-effort` was at. None: not known, or not
        needed because a level is configured (no state is read then).

        A named instance keeps it in its state entry (`effort_baseline`),
        written at each session/new started with no configured level
        (_keep_effort_baseline), so a restarted process that loads a session
        a turn left at another level still knows it. A session started under
        a configured level records nothing: its level is that setting, not
        grok's default. A key kept as None means not known (an instance that
        has run under a configured level, see _mark_effort_unknown); it is not
        guessed later. An entry from before the key existed, read with no
        level configured, takes the level its session is at now, once: this
        code changes no session of an instance before its key exists. An
        ephemeral run has no state: its one session's first reading is kept
        in memory."""
        if configured is not None:
            return None
        sid = agent.session_id
        if agent.ephemeral:
            return agent.effort_baseline.setdefault(sid, listed)
        entry = self._load_state().get(agent.instance) or {}
        if "effort_baseline" in entry:
            return entry["effort_baseline"]
        await self._update_instance(agent.instance, effort_baseline=listed)
        return listed

    async def _keep_effort_baseline(self, instance: str, acp: Any, session_id: str) -> None:
        """At a session/new. Started with no configured level, the fresh
        session is at grok's default: that becomes the instance's baseline,
        replacing any earlier one. Started under a configured level, it
        records no baseline (and keeps one already there)."""
        if self.settings.effort_for(instance) is not None:
            await self._mark_effort_unknown(instance)
            return
        option = effort_option((getattr(acp, "config_options", None) or {}).get(session_id))
        level = option[0] if option is not None else None
        if level is not None:
            await self._update_instance(instance, effort_baseline=level)

    async def _mark_effort_unknown(self, instance: str) -> None:
        """Under a configured level: an instance with no `effort_baseline` key
        gets one set to None ("not known"), so that if the setting is
        removed later its session's level, which is the setting's or a
        turn's, is never taken for grok's default. A key already there is
        kept."""
        if "effort_baseline" not in (self._load_state().get(instance) or {}):
            await self._update_instance(instance, effort_baseline=None)

    def _note_effort(self, instance: str, reason: str, message: str) -> None:
        if (instance, reason) not in self._effort_noted:
            self._effort_noted.add((instance, reason))
            logger.warning("grok harness: %s: %s", instance, message)

    async def _maintain(self, instance: str, decision: Decision, *,
                        overflow: GrokContextOverflowError | None = None) -> None:
        """Compact or rotate, holding the agent's lock. `overflow`: rotate the
        session it names, which outgrew the model (no note: see _rotate),
        and only if it is still the instance's session."""
        try:
            agent = await self._agent_for(instance, ephemeral=False)
        except Exception as exc:  # noqa: BLE001 — maintenance is retried by the next turn's policy
            logger.warning("grok harness: maintenance of %s could not start: %s", instance, exc)
            self.ledger.write(instance, "maintenance_failed", action=decision.action,
                              reason=decision.reason, error=str(exc)[:300])
            await self._update_instance(instance, rotation_pending=False)
            return
        run_id = f"maintenance-{os.urandom(6).hex()}"
        try:
            async with agent.lock:
                agent.last_used = time.monotonic()
                if decision.action == "compact":
                    await self._compact(agent, run_id, decision)
                elif overflow is not None and agent.session_id != overflow.session_id:
                    # Another turn that failed in it had it replaced first: a
                    # second rotation would discard that new session.
                    pass
                else:
                    if overflow is not None:
                        # Visible at once (GET /instances): a client adds its
                        # own recent-transcript context to the next turn.
                        await self._update_instance(instance, rotation_pending=True)
                    await self._rotate(agent, run_id, decision, overflow=overflow)
                agent.last_used = time.monotonic()
        except Exception as exc:  # noqa: BLE001 — logged + ledgered; the session stays usable
            logger.warning("grok harness: %s of %s failed: %s", decision.action, instance, exc)
            self.ledger.write(instance, "maintenance_failed", action=decision.action,
                              reason=decision.reason, error=str(exc)[:300])
            await self._update_instance(instance, rotation_pending=False)
        finally:
            agent.reserved -= 1

    async def _compact(self, agent: _Agent, run_id: str, decision: Decision) -> None:
        instance = agent.instance
        entry = self._load_state().get(instance) or {}
        with self.gateway.turn(instance, run_id) as log:
            await self._prompt_text(agent, memory_save_prompt(decision.reason))
            writes = accepted_memory_writes(log.calls)
        if self.on_lifecycle:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "compacting", {"trigger": "miragen"})
        _text, _ctx, compacted = await self._prompt_text(
            agent, "/compact Keep open threads, commitments, the user's latest requests and "
                   "anything not yet saved to memory.")
        done = compacted[-1] if compacted else {}
        after = done.get("tokens_after")
        fields: dict[str, Any] = {
            "compactions": int(entry.get("compactions") or 0) + 1,
            "memory_writes": int(entry.get("memory_writes") or 0) + writes}
        if writes:
            fields["last_memory_write_at"] = time.time()
        if isinstance(after, int):
            fields["context_tokens"] = after
        await self._update_instance(instance, **fields)
        self.ledger.write(instance, "compaction", trigger="miragen", reason=decision.reason,
                          seq=entry.get("seq", 1), memory_writes=writes,
                          tokens_before=done.get("tokens_before"), tokens_after=after,
                          observed=bool(compacted))

    async def _recover_overflow(self, instance: str, overflow: GrokContextOverflowError) -> bool:
        """Replace the session `overflow` names, which has outgrown the
        model's window, with a new one. It runs as scheduled maintenance (its
        ledger, its error handling, visible to maintenance_running and
        aclose) and is waited on shielded: a client that goes away mid-turn
        cancels the wait, never the replacement. True when the instance is
        in another session now (this replacement's, or one an earlier turn
        that failed in the same session had made)."""
        def moved() -> bool:
            return (self._load_state().get(instance) or {}).get("session_id") != overflow.session_id

        pending = self._maintenance.get(instance)
        if pending is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(pending)
        if moved():
            return True
        task = self._schedule(instance, Decision("rotate", OVERFLOW_REASON), overflow=overflow)
        with contextlib.suppress(Exception):
            await asyncio.shield(task)
        return moved()

    async def _rotate(self, agent: _Agent, run_id: str, decision: Decision, *,
                      overflow: GrokContextOverflowError | None = None) -> None:
        """Memory save + handoff note, then a new session. `overflow`: the
        session outgrew the model, so it can take no turn: no memory save
        and no note, and the handoff says so."""
        instance = agent.instance
        entry = self._load_state().get(instance) or {}
        limit = self.settings.handoff_max_chars
        text, error, writes = "", None, 0
        if overflow is not None:
            error = "the session had outgrown the model's context window, so it could not write one"
            earlier = entry.get("handoff") or {}
            if earlier.get("text"):
                # The turn that overflowed was the session's first, the one
                # carrying the note of the session before it: keep that note.
                text = str(earlier["text"])
                error = (f"{error}; the note below is the one the session before it wrote "
                         f"(#{int(entry.get('seq') or 1) - 1})")
        else:
            with self.gateway.turn(instance, run_id) as log:
                try:
                    text, _ctx, _c = await self._prompt_text(
                        agent, rotation_prompt(decision.reason, limit))
                except Exception as exc:  # noqa: BLE001 — best-effort: rotate anyway, say the note is missing
                    error = f"{type(exc).__name__}: {exc}"[:200]
                writes = accepted_memory_writes(log.calls)
        text = text.strip()
        rotated_at = time.time()
        memory_writes = int(entry.get("memory_writes") or 0) + writes
        handoff = Handoff(
            text=text[:limit], truncated=len(text) > limit, prev_seq=int(entry.get("seq") or 1),
            reason=decision.reason, started_at=float(entry.get("session_started_at") or rotated_at),
            rotated_at=rotated_at, turns=int(entry.get("turns") or 0),
            compactions=int(entry.get("compactions") or 0),
            context_tokens=int(entry.get("context_tokens") or 0), memory_writes=memory_writes,
            last_memory_write_at=(rotated_at if writes else entry.get("last_memory_write_at")),
            handoff_error=error or (None if text else "the note came back empty"),
            overflow_tokens=overflow.tokens if overflow is not None else None,
            window_tokens=overflow.window if overflow is not None else None)
        old = agent.session_id
        cwd = str(self.settings.workdirs / instance)
        rules = {"rules": self.instructions} if self.instructions else {}
        new = await agent.acp.session_new(cwd, mcp_servers=[], yolo=False, meta=rules)
        # Only once the new session exists (and before the state moves on to
        # it, so the plane closes the old one's sequence).
        if self.on_lifecycle:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "closed", {"reason": decision.reason})
        agent.session_id = new
        await self._keep_effort_baseline(instance, agent.acp, new)
        stored, extra = handoff.split_json()
        retired = list(entry.get("retired") or []) + [{"session_id": old, "retired_at": rotated_at}]
        retired = self._prune_retired(instance, retired)
        await self._update_instance(
            instance, session_id=new, instructions_sha=instructions_hash(self.instructions),
            instructions_update_pending=False, seq=handoff.prev_seq + 1,
            session_started_at=rotated_at, turns=0, compactions=0, context_tokens=0,
            memory_writes=0, last_memory_write_at=None, rotation_pending=False,
            handoff=stored, handoff_extra=extra or None, retired=retired)
        self.ledger.write(instance, "rotation", reason=decision.reason, from_seq=handoff.prev_seq,
                          to_seq=handoff.prev_seq + 1, turns=handoff.turns,
                          compactions=handoff.compactions, context_tokens=handoff.context_tokens,
                          memory_writes=writes, handoff_chars=len(text),
                          handoff_truncated=handoff.truncated, handoff_error=handoff.handoff_error,
                          overflow_tokens=handoff.overflow_tokens,
                          window_tokens=handoff.window_tokens)

    def _prune_retired(self, instance: str, retired: list[dict]) -> list[dict]:
        """Delete retired sessions' files once past retention; keep the rest."""
        cutoff = time.time() - self.settings.session_retention_days * 86400
        keep = []
        for r in retired:
            if float(r.get("retired_at") or 0) < cutoff:
                path = self.session_dir(instance) / str(r.get("session_id"))
                if path.is_dir():
                    shutil.rmtree(path)
                self.ledger.write(instance, "session_pruned", session_id=r.get("session_id"))
            else:
                keep.append(r)
        return keep

    def session_info(self, instance: str) -> dict | None:
        entry = self._load_state().get(instance)
        if not entry:
            return None
        seq = int(entry.get("seq") or 1)
        if self.served is not None:
            seq = self.served.seq_for(instance, NAME, seq)
        return {"seq": seq, "turns": int(entry.get("turns") or 0),
                "compactions": int(entry.get("compactions") or 0),
                "context_tokens": int(entry.get("context_tokens") or 0),
                "rotation_pending": bool(entry.get("rotation_pending")),
                # The next turn is the first in a rotated session, or another
                # harness served the turns since this session last saw one.
                "fresh": (bool(entry.get("rotation_pending")) or bool(entry.get("handoff"))
                          or (self.served is not None and self.served.switched(instance, NAME))),
                "maintenance_running": instance in self._maintenance}

    async def aclose(self) -> None:
        for task in list(self._maintenance.values()):
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(task), timeout=5)
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper  # it may be ending a process right now
        for instance in list(self._agents):
            await self._drop(instance)

    def status(self) -> dict[str, Any]:
        return {"processes": sorted(self._agents), "max_processes": self.settings.max_processes}

    def session_dir(self, instance: str) -> Path:
        """Where grok keeps an instance's sessions (forks included): one
        directory per working directory, named by the percent-encoded cwd."""
        return session_dir(self.settings, instance)

    async def forget(self, instance: str) -> list[str]:
        """Discard an instance's conversation for good: stop its process, drop
        its session mapping, and delete grok's session files and the working
        directory. Returns what was removed (empty: nothing was there)."""
        removed: list[str] = []
        async with self._spawn_lock:
            agent = self._agents.get(instance)
            if agent is not None and agent.busy:
                raise InstanceBusyError(f"instance '{instance}' has a running turn")
            if agent is not None:
                await self._drop(instance)
                removed.append("process")
            async with self._state_lock:
                removed += purge_instance(self.settings, instance)
            if self.served is not None:
                self.served.forget(instance)
        return removed


def session_dir(settings: GrokSettings, instance: str) -> Path:
    cwd = str(settings.workdirs / instance)
    return settings.grok_home / "sessions" / quote(cwd, safe="")


def purge_instance(settings: GrokSettings, instance: str) -> list[str]:
    """Delete everything this harness keeps on disk for an instance: its
    session mapping, grok's session files and the working directory. No
    process handling: ``GrokHarness.forget`` stops the process first; the app
    calls this directly when another harness is the active one (an
    instance-level DELETE discards every harness's state)."""
    removed: list[str] = []
    state_path = settings.grok_home / STATE_FILE
    try:
        state = json.loads(state_path.read_text())
    except (FileNotFoundError, ValueError):
        state = {}
    if state.pop(instance, None) is not None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        os.replace(tmp, state_path)
        removed.append("session_mapping")
    for label, path in (("grok_sessions", session_dir(settings, instance)),
                        ("workdir", settings.workdirs / instance)):
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(label)
    return removed


_usage_keys_logged = False


def _partial_usage(end: dict[str, Any], *, responses: list[dict], tool_rounds: int,
                   context_tokens: int | None) -> RunUsage | None:
    """The usage of a turn without a result: grok's own total when the turn got
    as far as reporting one, else the sum of its answered model requests."""
    usage = _usage(end, responses=responses, tool_rounds=tool_rounds,
                   context_tokens=context_tokens) if end else None
    if usage is not None and (usage.input_tokens or usage.output_tokens):
        return usage
    return usage_so_far([anthropic_usage_fields(r) for r in responses],
                        context_tokens=context_tokens)


def _usage(raw: dict[str, Any], *, responses: list[dict] | None = None, tool_rounds: int = 0,
           context_tokens: int | None = None) -> RunUsage:
    global _usage_keys_logged
    if not _usage_keys_logged:
        # Once per process: which keys grok's end usage really carries (cache buckets?).
        logger.info("grok harness: end usage keys: %s", sorted(raw))
        _usage_keys_logged = True

    def pick(*keys):
        for k in keys:
            if isinstance(raw.get(k), int):
                return raw[k]
        return None
    responses = responses or []
    # Every response_completed is one model request; every tool round needs one
    # more request after it, so a turn is at least rounds + 1 requests.
    requests = max(len(responses), tool_rounds + 1)
    # No per-call breakdown: grok's end totals and its per-call figures are not
    # known to reconcile, and budget weighting trusts `calls` when present.
    extra = {"context_tokens": context_tokens}
    if "inputTokens" not in raw and "input_tokens" in raw:
        # Anthropic-style snake_case: input_tokens is the UNCACHED part.
        return RunUsage(requests=requests, **anthropic_usage_fields(raw), **extra)
    # ACP PromptUsage (`_meta.usage`): inputTokens is already the FULL prompt
    # (grok docs, "token field policy"), cache buckets are subsets.
    # grok's own count of model calls, when it reports one (1.0.62: modelCalls).
    calls_reported = pick("modelCalls")
    if calls_reported is not None:
        requests = max(requests, calls_reported)
    return RunUsage(requests=requests,
                    input_tokens=pick("inputTokens", "promptTokens"),
                    output_tokens=pick("outputTokens", "completionTokens"),
                    cached_input_tokens=pick("cachedReadTokens", "cacheReadInputTokens",
                                             "cachedInputTokens", "cacheReadTokens",
                                             "cachedTokens"),
                    cache_write_tokens=pick("cacheCreationTokens", "cachedWriteTokens",
                                            "cacheCreationInputTokens", "cacheWriteTokens"),
                    reasoning_tokens=pick("reasoningTokens"),
                    api_duration_ms=pick("apiDurationMs"),
                    cost_usd_ticks=pick("costUsdTicks"),
                    **extra)
