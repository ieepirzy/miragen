"""The Claude Code harness: base-tier turns on the Claude subscription,
through the claude-agent-sdk, with one long-lived ``claude`` process per
instance.

Design record: docs/design/harnesses.md ("The Claude Code harness"). It is
the Grok Build harness's shape on a different subscription, so a profile can
swap between them (``spec.model``) when one is rate limited:

* **Conversation state is Claude Code's.** Each instance maps to a Claude
  Code session (``<CLAUDE_CONFIG_DIR>/projects/…/<id>.jsonl``), resumed
  whenever its process is (re)started. The mapping is persisted in
  ``<claude_home>/miragen-instances.json``, separate from Grok's, so
  swapping back resumes Grok's sessions untouched. Claude Code compacts on
  its own; miragen runs no compaction policy here (yet).
* **Tools come only from the miragen tool gateway.** The built-in tools are
  removed (``tools=[]``, plus WebSearch/WebFetch when the profile names
  them), no settings, plugins, skills or CLAUDE.md are loaded, the gateway
  is the only MCP server (``--strict-mcp-config``), and ``can_use_tool``
  refuses anything but a gateway tool or an enabled web tool. The gateway
  enforces approvals and fails closed on its own. The one exception is a
  profile's pinned ``spec.skills`` (miragen/skills.py): they load from one
  read-only local plugin, with only the ``Skill`` tool added and admitted
  for those skills alone; still no settings source.
* **Subscription only.** The child's environment is an allowlist enforced by
  an exec wrapper (the SDK merges the parent's environment otherwise): the
  subscription token (``CLAUDE_CODE_OAUTH_TOKEN``) or a login in
  ``CLAUDE_CONFIG_DIR``, never an API key or a base URL, and none of the
  deployment's upstream MCP secrets.
* **Per-turn context rides the prompt** (decision 6), which also keeps the
  system prompt byte-stable for the prompt cache. Prompts are delivered
  verbatim: no ``@path`` expansion, no slash commands.

* **On a spoke, the provider gateway only** (``MIRAGEN_MODEL_GATEWAY_URL``
  set; MiraRun ADR-045 §5). Model calls go to
  ``<gateway>/anthropic/<connection>`` (``ANTHROPIC_BASE_URL``, the
  connection from the spoke's class config) with the
  workload's short-lived model token. Claude Code reads it through an
  ``apiKeyHelper`` (flag settings, so no settings file can replace it) that
  prints the current token from its 0600 file (``miragen.model_token``). The
  helper is re-read every minute, so a refreshed token takes over without a
  restart. No subscription token reaches the child, and a saved login in
  ``CLAUDE_CONFIG_DIR`` refuses the harness. With no token, or an expired
  one, the helper fails and so does the model call: there is no fallback.
  Docs: code.claude.com/docs/en/llm-gateway-connect ("Rotate credentials
  with apiKeyHelper") and /authentication ("Authentication precedence").

All of the above is the default, ``locked`` posture. ``spec.harness.posture:
engineer`` (mirarun ADR-041 §4) opts a profile out of the tool lockdown:
Claude Code's own tools with ``bypassPermissions`` (the container is the
boundary), user settings (never the worktree's), plugins and skills, the gateway as one
MCP server among others, a git worktree per instance, broker-wired git/gh
and a subagent depth hook (``miragen/harness/engineer.py``). The
subscription-only environment rules hold in both postures.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from miragen.claude_effort import profile_effort
from miragen.harness import preflight
from miragen.harness.base import (
    HarnessResult, HarnessTurn, InstanceBusyError, MiraRunEnv, TaskStream, cuttable,
    parse_harness_model, turn_timed_out, usage_so_far,
)
from miragen.harness.engineer import (
    SubagentDepthPolicy, WorkspaceError, git_env, harness_spec, is_engineer, provision_workspace,
    remove_workdir, workspace_cwd, write_git_files,
)
from miragen.harness.gateway import ToolGateway, _capability_entries
from miragen.harness.preflight import Check
from miragen.harness.procs import (
    ADOPT_ORPHANS, Proc, end_process, ended, spawned, uncancelled, watching,
)
from miragen.harness.served import ServedLedger
from miragen.harness.shell_env import CLAUDE_ENV_FILE, ShellEnvError, shell_env_file
from miragen.harness.timing import TurnTimer
from miragen.memory.claude_code import SCRUBBED_ENV, WORKER_ENV
from miragen.models import AgentProfile, CallUsage, RunUsage, anthropic_usage_fields
from miragen.skills import qualified as qualified_skill
from miragen.skills import write_plugin as write_skill_plugin

logger = logging.getLogger("miragen.harness.claude_code")


def check_miradesign_actor_name(profile: AgentProfile, instance: str) -> None:
    """With miradesign_agent_per_instance, the instance name becomes the
    MiraDesign actor agent:claude-code/<slug(name)>, and MiraDesign's slug
    (harness/identity.py: lowercase, [^a-z0-9._-] -> '-', strip '-', first
    48 chars) is lossy: two instance names with the same slug would share one
    actor. Refuse any name the slug would change."""
    spec = harness_spec(profile)
    if spec is None or not spec.miradesign_agent_per_instance:
        return
    import re

    slug = re.sub(r"[^a-z0-9._-]+", "-", instance.strip().lower()).strip("-")[:48]
    if slug != instance:
        raise ClaudeCodeHarnessError(
            f"instance name '{instance}' cannot be a MiraDesign actor name: MiraDesign keeps "
            f"'{slug}' (at most 48 characters, no leading or trailing '-'), so another "
            "instance could share its actor. Use a shorter name, or set "
            "spec.harness.miradesign_agent_per_instance: false")


NAME = "claude-code"
# Claude Code's built-in that reads a skill; added only for a profile with skills.
SKILL_TOOL = "Skill"
# Short on purpose: Claude Code names MCP tools mcp__<server>__<tool>, and
# tool names are capped at 64 characters.
GATEWAY_SERVER = "gw"
GATEWAY_TOKEN_ENV = "MIRAGEN_GATEWAY_TOKEN"
STATE_FILE = "miragen-instances.json"
WRAPPER_FILE = "miragen-claude"
KEEP_ENV = "MIRAGEN_ENV_KEEP"
MIRADESIGN_AGENT_ENV = "MIRADESIGN_AGENT"
# An agent MiraRun runs authenticates to MiraDesign with an audience-bound
# run token (`mirarun-run-token://miradesign`, at most 900 s), handed over in
# the turn's `secret_env` under this name. The MiraDesign plugin's hooks and
# its MCP headersHelper read it from the file MIRADESIGN_RUN_FILE names
# (from the plugin release with ieepirzy/miradesign#156, renamed to this
# variable); a missing or empty file falls through to the
# plugin's static token. Engineer posture only (the locked one loads no
# plugins): the file exists only during a turn that carries a token, and the
# value is never in the child's environment.
#
# The variable's name must not look like a credential: Claude Code strips
# names containing TOKEN, SECRET, PASSWORD, KEY or AUTH (either case) from a
# plugin headersHelper's environment (code.claude.com/docs/en/mcp, "Which
# variables a helper can read"; checked on CLI 2.1.316: MIRADESIGN_RUN_FILE
# reaches the helper, MIRADESIGN_TOKEN_FILE does not). Hooks see either.
#
# Hooks read the file on every call, but Claude Code runs a headersHelper
# only when it connects the server (process start, a reconnect) or after a
# tool call answered 401/403, and keeps sending those headers otherwise. So
# the file is written before the process is spawned, and a reused process
# whose turn brings a different token reconnects the plugin's server.
MIRADESIGN_RUN_TOKEN_VAR = "MIRADESIGN_TOKEN"
MIRADESIGN_RUN_FILE_ENV = "MIRADESIGN_RUN_FILE"
# Claude Code's scoped name for the plugin's HTTP MCP server
# (plugin:<plugin>:<server key in its .mcp.json>).
MIRADESIGN_MCP_SERVER = "plugin:miradesign:miradesign"
MCP_RECONNECT_TIMEOUT_S = 30.0
# _Agent.mcp_run_token when what the MCP connection carries is not known
# (never matches a digest, so the next turn reconnects).
_MCP_UNKNOWN = "unknown"
# How long a turn waits for the gateway to be connected before it fails, and how
# often it asks. As long as Claude Code's own limit for one connection
# (MCP_TIMEOUT, 30 s). The gateway gives each of its servers less.
TOOL_SERVER_WAIT_S = 30.0
TOOL_SERVER_POLL_S = 0.25
# What the record of a turn's tools holds at most: names, and characters of one.
TOOLS_LISTED_MAX = 200
TOOL_NAME_MAX = 80
# How long a cancelled turn may take to end by itself before its process goes.
INTERRUPT_S = 5.0
RUN_TOKEN_DIR = "run-tokens"
# The secret_env name an engineer's turn brings its GitHub broker credential
# under.
BROKER_CREDENTIAL_VAR = "MIRARUN_BROKER_CREDENTIAL"
# Set by the engineer image's entrypoint when the MiraDesign plugin waits for
# the first turn's run token (deploy/engineer/engineer_setup.py): the script.
PLUGIN_SETUP_ENV = "MIRAGEN_ENGINEER_PLUGIN_SETUP"
# Longer than the script's own limits together: one download and three commands.
PLUGIN_SETUP_TIMEOUT_S = 330.0
# spec.harness.subagent_model: pin → every subagent runs the session's model.
SUBAGENT_MODEL_ENV = "CLAUDE_CODE_SUBAGENT_MODEL"
# Without it an Agent call's own `model` still wins over the variable above
# (observed, CLI 2.1.299: model "sonnet" ran claude-sonnet-5-5).
SUBAGENT_MODEL_FORCE_ENV = "CLAUDE_CODE_SUBAGENT_MODEL_FORCE"
# The only environment a claude process inherits from the container (plus
# what _env sets). Same list as the Grok harness's.
# A spoke's provider gateway (ADR-045 §5): its root, and the connection a
# profile's model calls use when the profile names none.
MODEL_GATEWAY_ENV = "MIRAGEN_MODEL_GATEWAY_URL"
MODEL_CONNECTION_ENV = "MIRAGEN_MODEL_CONNECTION"
# How long Claude Code caches the helper's token. Short, so a refreshed token
# is picked up well before the old one (15 minutes) expires.
HELPER_TTL_MS = 60_000
# Scrubbed everywhere else; set on purpose in gateway mode, and only there.
_GATEWAY_ALLOWED = frozenset({"ANTHROPIC_BASE_URL"})
ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR",
                 "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
_GATEWAY_PREFIX = f"mcp__{GATEWAY_SERVER}__"

# miragen capability name -> the Claude Code built-in it enables.
NATIVE_CAPABILITIES: dict[str, str] = {"WebSearch": "WebSearch", "WebFetch": "WebFetch"}


class ClaudeCodeHarnessError(RuntimeError):
    pass


@dataclass
class ClaudeCodeSettings:
    claude_home: Path
    workdirs: Path
    gateway_url: str
    cli_path: str | None = None
    max_processes: int = 3
    idle_s: float = 900.0
    turn_timeout_s: float = 600.0
    effort: str | None = None
    # Claude Code's own auto-compaction (there is no miragen policy here):
    # the window it compacts against. None leaves its default, the model's
    # full window (sonnet: compaction at 967k, observed); every heartbeat and
    # tool step re-sends the whole session, so a persistent agent wants it
    # low. 100000 is Claude Code's floor and compacts at 67k (observed via
    # get_context_usage; CLAUDE_AUTOCOMPACT_PCT_OVERRIDE did not move it).
    auto_compact_window: int | None = None

    @classmethod
    def from_env(cls, *, gateway_url: str) -> "ClaudeCodeSettings":
        env = os.environ
        home = Path(env.get("MIRAGEN_CLAUDE_HOME", "/agent/claude-home"))
        return cls(
            claude_home=home,
            workdirs=Path(env.get("MIRAGEN_CLAUDE_WORKDIRS", str(home / "workspaces"))),
            gateway_url=gateway_url,
            cli_path=env.get("CLAUDE_BIN") or None,
            max_processes=int(env.get("MIRAGEN_CLAUDE_MAX_PROCESSES", "3")),
            idle_s=float(env.get("MIRAGEN_CLAUDE_IDLE_S", "900")),
            turn_timeout_s=float(env.get("MIRAGEN_CLAUDE_TURN_TIMEOUT_S", "600")),
            effort=env.get("MIRAGEN_CLAUDE_EFFORT") or None,
            auto_compact_window=(int(env["MIRAGEN_CLAUDE_AUTO_COMPACT_WINDOW"])
                                 if env.get("MIRAGEN_CLAUDE_AUTO_COMPACT_WINDOW") else None),
        )


@dataclass
class _Agent:
    instance: str
    client: Any  # ClaudeSDKClient
    session_id: str
    ephemeral: bool
    proc: Proc | None = None  # the CLI, as it was started
    seen: set[Proc] = field(default_factory=set)  # what it had started when it was cut
    stderr: deque = field(default_factory=lambda: deque(maxlen=40))
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.monotonic)
    reserved: int = 0
    dead: bool = False
    # sha256 of the MiraDesign run token the plugin's MCP server last
    # connected with (None: no token), or _MCP_UNKNOWN.
    mcp_run_token: str | None = _MCP_UNKNOWN
    # sha256 of the turn's broker credential the process was started with
    # (None: the profile's own file, or no broker).
    broker_credential: str | None = None
    # Whether the plugin left for the first turn was there when it started.
    plugin_ready: bool = False
    # Whether a turn has seen it with the tools of its last list, which it keeps.
    has_tools: bool = False

    @property
    def busy(self) -> bool:
        return self.reserved > 0 or self.lock.locked()


def _cli(client: Any) -> Proc | None:
    """The CLI's process (the SDK keeps it private)."""
    return spawned(getattr(getattr(client, "_transport", None), "_process", None))


def _not_passed(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.required and c.result != "passed"]


# What Claude Code says of an MCP server, for one that the gateway doesn't serve.
_PLUGIN_SERVER: dict[str, tuple[preflight.Result, str | None]] = {
    "connected": ("passed", None), "failed": ("failed", "not_connected"),
    "needs-auth": ("failed", "needs_auth"), "pending": ("unknown", "pending"),
    "disabled": ("skipped", "disabled")}


def _plugin_servers(status: dict[str, Any]) -> list[Check]:
    """The servers that plugins brought, from the last status: recorded as they
    are then, never waited for, and never a reason to stop a turn."""
    checks = []
    for server in status.get("mcpServers") or []:
        if server.get("name") != GATEWAY_SERVER:
            result, reason = _PLUGIN_SERVER.get(
                str(server.get("status")), ("unknown", "status_unreadable"))
            checks.append(Check("plugin_server", result, reason,
                                server=str(server.get("name")), required=False))
    return checks


def _run_token_digest(token: str | None) -> str | None:
    return hashlib.sha256(token.encode()).hexdigest() if token else None


def bundled_cli() -> str | None:
    """The CLI shipped inside claude-agent-sdk (version-matched to it)."""
    with contextlib.suppress(ImportError):
        import claude_agent_sdk

        path = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
        if path.is_file():
            return str(path)
    return None


def _sdk_client(options):
    from claude_agent_sdk import ClaudeSDKClient

    return ClaudeSDKClient(options)


def _session_file(claude_home: Path, session_id: str) -> Path | None:
    projects = claude_home / "projects"
    return next(projects.glob(f"*/{session_id}.jsonl"), None) if projects.is_dir() else None


def purge_instance(settings: ClaudeCodeSettings, instance: str) -> list[str]:
    """Delete everything this harness keeps on disk for an instance: its
    session mapping, every Claude Code session it has had, and its working
    directory. No process handling: the harness's own ``forget`` stops the
    process first; the app calls this directly when another harness is the
    active one (an instance-level DELETE discards every harness's state)."""
    removed: list[str] = []
    state_path = settings.claude_home / STATE_FILE
    try:
        state = json.loads(state_path.read_text())
    except (FileNotFoundError, ValueError):
        state = {}
    entry = state.pop(instance, None)
    if entry is not None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        os.replace(tmp, state_path)
        removed.append("session_mapping")
    for sid in (entry or {}).get("sessions") or []:
        path = _session_file(settings.claude_home, sid)
        if path is not None:
            path.unlink()
            shutil.rmtree(path.with_suffix(""), ignore_errors=True)
            removed.append(f"claude_session:{sid}")
    # An engineer instance's directory holds git worktrees of shared clones:
    # remove_workdir also prunes their records there.
    if remove_workdir(settings.workdirs / instance):
        removed.append("workdir")
    return removed


class ClaudeCodeHarness(MiraRunEnv):
    name = NAME
    native_capabilities = frozenset({*NATIVE_CAPABILITIES, "Thinking"})

    def __init__(
        self,
        profile: AgentProfile,
        gateway: ToolGateway,
        settings: ClaudeCodeSettings,
        *,
        client_factory: Callable[[Any], Any] | None = None,
        system_guidance: str | None = None,
        served: ServedLedger | None = None,
    ):
        if profile.spec is None:
            raise ClaudeCodeHarnessError("the claude-code harness runs base-tier (spec:) profiles")
        self.profile = profile
        self.gateway = gateway
        self.settings = settings
        self.model = parse_harness_model(profile.spec.model)[1] or None
        caps = {name for name, _ in _capability_entries(profile)}
        self.builtins = frozenset(NATIVE_CAPABILITIES[c] for c in caps if c in NATIVE_CAPABILITIES)
        # Catalog skills pinned into the profile (miragen/skills.py): one
        # read-only local plugin, written by prepare().
        self.skills = list(profile.spec.skills or [])
        self.skill_names = [qualified_skill(s.name) for s in self.skills]
        self.skill_plugin: Path | None = None
        from miragen.voice import with_voice_guidance

        self.instructions = with_voice_guidance(profile.spec.instructions or "", system_guidance)
        self._client_factory = client_factory or _sdk_client
        self.served = served
        self.engineer = is_engineer(profile)
        self._repo_locks: dict[str, asyncio.Lock] = {}
        harness = profile.spec.harness
        if harness is not None and harness.turn_timeout_s is not None:
            settings.turn_timeout_s = float(harness.turn_timeout_s)
        # The profile's own level wins over the deployment's, like its timeout.
        settings.effort = (profile_effort(self.model or "", profile.spec.capabilities)
                           or settings.effort)
        # Clock order, as in the Grok harness: approval wait < Claude Code's
        # MCP tool timeout < this harness's turn timeout.
        self.tool_timeout_s: int | None = (
            profile.approval_timeout_s + 120 if profile.approval_required else None)
        if self.tool_timeout_s and settings.turn_timeout_s < self.tool_timeout_s + 60:
            logger.warning("claude-code harness: raising the turn timeout from %.0fs to %ds so "
                           "it outlasts gated tool calls", settings.turn_timeout_s,
                           self.tool_timeout_s + 60)
            settings.turn_timeout_s = self.tool_timeout_s + 60
        self._agents: dict[str, _Agent] = {}
        # engineer: one turn per instance from before its token file is
        # written until it is removed, spawn and connect included, so
        # concurrent turns never overwrite or remove each other's file.
        # [lock, holders + waiters]; dropped when the count reaches 0.
        self._turn_slots: dict[str, list] = {}
        self._plugin_lock = asyncio.Lock()
        self._plugin_ready = False  # _plugin_on_first_turn
        self._spawn_lock = asyncio.Lock()
        self._state_lock = asyncio.Lock()
        self._reaper: asyncio.Task | None = None
        # Set by the app: session events for the memory plane.
        self.on_lifecycle: Callable[[str, str, dict], Awaitable[None]] | None = None
        # Set by the app: adds an event to a run's stream (run id, event).
        self.on_run_event: Callable[[str, dict], None] | None = None
        self.prepare()

    # ── home, wrapper, state ─────────────────────────────────────────────
    def prepare(self) -> None:
        home = self.settings.claude_home
        home.mkdir(parents=True, exist_ok=True)
        (home / "home").mkdir(exist_ok=True)
        if self.skills:
            root = home / "skill-plugins"
            root.mkdir(exist_ok=True)
            self.skill_plugin = write_skill_plugin(self.skills, root)
        self.settings.workdirs.mkdir(parents=True, exist_ok=True)
        real = self.settings.cli_path or bundled_cli() or shutil.which("claude")
        if self.skills and not self.engineer and (bundled_cli() is None or real != bundled_cli()):
            # The locked posture's skill safety leans on the bundled CLI
            # honouring disableSkillShellExecution; a custom CLI (CLAUDE_BIN, PATH) is unverified.
            raise ClaudeCodeHarnessError(
                "spec.skills on the locked posture runs only on the CLI bundled with "
                "claude-agent-sdk; unset CLAUDE_BIN (a custom CLI is refused)")
        if not real:
            logger.warning("claude-code harness: no claude CLI (bundled with claude-agent-sdk, "
                           "CLAUDE_BIN or PATH); turns will fail")
            real = "claude"
        # The SDK merges the parent's environment into the child's; this
        # wrapper replaces it with an allowlist before exec'ing the CLI.
        wrapper = home / WRAPPER_FILE
        with contextlib.suppress(FileNotFoundError):
            wrapper.chmod(0o700)  # an engineer posture left it read-only
        wrapper.write_text(
            # Isolated: this runs before the environment is filtered, so it must
            # not import a module a session left beside it.
            f"#!{sys.executable} -IS\n"
            f"{ADOPT_ORPHANS}"
            "import os, sys\n"
            f"keep = set(os.environ.get({KEEP_ENV!r}, '').split())\n"
            "env = {k: v for k, v in os.environ.items()\n"
            "       if k in keep or k.startswith('CLAUDE_AGENT_SDK_')}\n"
            f"os.execve({real!r}, [{real!r}, *sys.argv[1:]], env)\n")
        wrapper.chmod(0o700)
        self._clear_run_tokens()
        if self.engineer:
            write_git_files(home, self.profile)
            # Read-only against accidental rewrites by a session (not a
            # boundary: the same uid can chmod them back; see the docs).
            wrapper.chmod(0o500)
            settings_json = home / "settings.json"
            if settings_json.is_file():
                settings_json.chmod(0o444)
        if self._gateway_mode():
            try:
                self._model_gateway()
            except ClaudeCodeHarnessError as exc:
                logger.error("claude-code harness: %s; model calls will fail", exc)
        elif not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") and not self._logged_in():
            logger.warning("claude-code harness: no subscription credential (neither the "
                           "setup-token env var nor a login in CLAUDE_CONFIG_DIR); turns will "
                           "fail until one is provided (`claude setup-token`)")

    def _logged_in(self) -> bool:
        return (self.settings.claude_home / ".credentials.json").is_file()

    # ── the provider gateway (a spoke) ───────────────────────────────────
    @staticmethod
    def _gateway_mode() -> bool:
        return bool(os.environ.get(MODEL_GATEWAY_ENV))

    def _model_gateway(self) -> tuple[str, str]:
        """(base URL, credential helper command) on a spoke. Refuses, rather
        than letting another credential stand in, when anything is missing."""
        from miragen.model_token import gateway_url_allowed, holder

        # Re-checked here, not trusted from the spoke: this URL is where the
        # model token goes.
        raw = os.environ.get(MODEL_GATEWAY_ENV, "")
        if not gateway_url_allowed(raw):
            raise ClaudeCodeHarnessError(
                f"{MODEL_GATEWAY_ENV} must be https://, or http:// to a cluster-local "
                "Service, with a plain lowercase DNS host")
        root = raw.rstrip("/")
        # The spoke's class config names the connection. A per-profile one is
        # a profile-contract change (v7), left for its own PR.
        connection = os.environ.get(MODEL_CONNECTION_ENV)
        if not connection:
            raise ClaudeCodeHarnessError(f"no model connection: {MODEL_CONNECTION_ENV} is not set")
        command = holder().helper_command()
        if command is None:
            raise ClaudeCodeHarnessError(
                "no model token directory (MIRAGEN_MODEL_TOKEN_DIR): the token has nowhere "
                "to live, so nothing may call models")
        if self._logged_in():
            raise ClaudeCodeHarnessError(
                "a saved login is present in CLAUDE_CONFIG_DIR; on a spoke the gateway "
                "token is the only model credential")
        return f"{root}/anthropic/{connection}", command

    def _gateway_settings(self, base: dict[str, Any] | None = None) -> str | None:
        """Flag settings for gateway mode (they outrank every settings file)."""
        if not self._gateway_mode():
            return json.dumps(base) if base is not None else None
        base_url, command = self._model_gateway()
        # Flag settings outrank every settings file and the process env, so a
        # session that rewrites its settings.json cannot point the token at
        # another host or swap the helper.
        return json.dumps({**(base or {}), "apiKeyHelper": command, "env": {
            **(base or {}).get("env", {}),
            "ANTHROPIC_BASE_URL": base_url,
            "CLAUDE_CODE_API_KEY_HELPER_TTL_MS": str(HELPER_TTL_MS)}})

    def _state_path(self) -> Path:
        return self.settings.claude_home / STATE_FILE

    def _load_state(self) -> dict[str, dict]:
        try:
            return json.loads(self._state_path().read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _write_state(self, state: dict) -> None:
        tmp = self._state_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        os.replace(tmp, self._state_path())

    async def _update_instance(self, instance: str, **fields: Any) -> dict:
        async with self._state_lock:
            state = self._load_state()
            entry = {**state.get(instance, {}), **fields, "updated_at": time.time()}
            state[instance] = entry
            self._write_state(state)
            return entry

    def _env(self, instance: str) -> dict[str, str]:
        env = {
            "HOME": str(self.settings.claude_home / "home"),
            "CLAUDE_CONFIG_DIR": str(self.settings.claude_home),
            GATEWAY_TOKEN_ENV: self.gateway.credential(instance),
            WORKER_ENV: "1",  # the memory hook adapter must never capture these turns
            # Tool search defers MCP tools behind a built-in this harness
            # removes; keep every gateway tool in context instead.
            "ENABLE_TOOL_SEARCH": "false",
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # No generated session title: a request to a Haiku model of its
            # own, for a name nothing here reads. A model gateway that serves
            # only the profile's model refuses it.
            "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
            # Always ask the gateway for its tools. With a list cached by an
            # earlier process, Claude Code doesn't connect until the first
            # call and reports "pending" meanwhile (_preflight).
            "MCP_DISCOVERY_CACHE": "0",
        }
        if self.tool_timeout_s:
            env["MCP_TOOL_TIMEOUT"] = str(self.tool_timeout_s * 1000)
        if self.settings.auto_compact_window:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(self.settings.auto_compact_window)
        if self._gateway_mode():
            # The gateway token, through the helper, is the only model
            # credential: no subscription token, ever.
            base_url, _ = self._model_gateway()
            env["ANTHROPIC_BASE_URL"] = base_url
            env["CLAUDE_CODE_API_KEY_HELPER_TTL_MS"] = str(HELPER_TTL_MS)
            # The token is renewed all the time. Claude Code may stop before it
            # continues a session of another API key, and its documentation
            # doesn't say whether a renewed one counts as another. Every session
            # in this home is the same workload's.
            env["CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG"] = "1"
        elif os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            env["CLAUDE_CODE_OAUTH_TOKEN"] = os.environ["CLAUDE_CODE_OAUTH_TOKEN"]
        env.update(self._mirarun_env(instance))
        keep = [k for k in ENV_ALLOWLIST if k in os.environ]
        keep += [*env, "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SDK_READS_SESSION_STATE", "PWD"]
        self._check_scrubbed(keep)
        env[KEEP_ENV] = " ".join(keep)
        return env

    def _run_token_file(self, instance: str) -> Path:
        """Where this instance's MiraDesign run token lives during a turn: one
        0600 file per instance under a 0700 directory, named by a digest so no
        instance name ever becomes a path."""
        digest = hashlib.sha256(instance.encode()).hexdigest()[:32]
        return self.settings.claude_home / RUN_TOKEN_DIR / f"{digest}.miradesign"

    def _broker_file(self, instance: str) -> Path:
        """The instance's own broker credential during a turn that brought
        one: beside the run token, on the same terms."""
        return self._run_token_file(instance).with_suffix(".broker")

    def _turn_broker_file(self, instance: str) -> Path | None:
        path = self._broker_file(instance)
        return path if path.is_file() else None

    def _run_token_dir(self) -> Path:
        """The 0700 directory of the run-token files, made if missing. A
        symlink there is refused (here and in the startup sweep): the files
        are never written or removed through one."""
        root = self.settings.claude_home / RUN_TOKEN_DIR
        if root.is_symlink():
            raise OSError(f"{root} is a symlink")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        # O_NOFOLLOW: a symlink swapped in after the check is refused too.
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fchmod(fd, 0o700)  # nosemgrep: python.lang.security.audit.insecure-file-permissions.insecure-file-permissions
        finally:
            os.close(fd)
        return root

    @contextlib.asynccontextmanager
    async def _turn_slot(self, instance: str):
        slot = self._turn_slots.setdefault(instance, [asyncio.Lock(), 0])
        slot[1] += 1
        try:
            async with slot[0]:
                yield
        finally:
            slot[1] -= 1
            if slot[1] == 0 and self._turn_slots.get(instance) is slot:
                del self._turn_slots[instance]

    @contextlib.contextmanager
    def _run_token(self, instance: str, token: str | None, broker: str | None = None):
        """The turn's run token and broker credential in their files for
        exactly the turn, removed at turn end whatever happened. A turn
        without one removes any file, so a token never outlives its turn for
        a later process to send. The caller holds the instance's turn slot."""
        try:
            self._put_run_token(instance, token)
            self._put_turn_file(self._broker_file(instance), broker)
        except OSError as exc:
            for path in (self._run_token_file(instance), self._broker_file(instance)):
                with contextlib.suppress(OSError):
                    self._put_turn_file(path, None)
            # The exception type only, as on removal below.
            raise ClaudeCodeHarnessError(
                f"could not write the MiraDesign run file of '{instance}': "
                f"{type(exc).__name__}") from exc
        try:
            yield
        finally:
            for path in (self._run_token_file(instance), self._broker_file(instance)):
                try:
                    self._put_turn_file(path, None)
                except OSError as exc:
                    logger.warning(
                        "claude-code harness: could not remove the MiraDesign or broker file "
                        "of %s: %s", instance, type(exc).__name__)

    def _put_run_token(self, instance: str, token: str | None) -> None:
        self._put_turn_file(self._run_token_file(instance), token)

    def _put_turn_file(self, path: Path, token: str | None) -> None:
        """Write ``token`` to one of an instance's files atomically (0600, a fresh
        O_EXCL temp name, so no planted name is followed), or remove the file
        when there is none."""
        root = self.settings.claude_home / RUN_TOKEN_DIR
        if not token:
            if root.is_symlink():
                raise OSError(f"{root} is a symlink")
            path.unlink(missing_ok=True)
            return
        root = self._run_token_dir()
        fd, tmp = tempfile.mkstemp(dir=root, prefix=".tok-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(token)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    async def _plugin_on_first_turn(self, token: str | None) -> None:
        """Install the MiraDesign plugin with this turn's run token, once per
        container, before any engineer process that could use it starts. A
        failure fails the turn (an engineer MiraDesign cannot see must not
        work) and the next turn tries again. A turn without a run token, a
        person's plain conversation, goes on without the plugin."""
        script = os.environ.get(PLUGIN_SETUP_ENV)
        if not script or token is None or self._plugin_ready:
            return
        async with self._plugin_lock:
            if self._plugin_ready:
                return
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", script, "--miradesign-plugin",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE, start_new_session=True)
            try:
                async with asyncio.timeout(PLUGIN_SETUP_TIMEOUT_S):
                    _, stderr = await process.communicate(token.encode())
            except BaseException as exc:
                # With the commands it started, and before anyone tries again.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await uncancelled(process.wait())
                if isinstance(exc, TimeoutError):
                    raise ClaudeCodeHarnessError(
                        "the MiraDesign plugin setup timed out") from None
                raise
            if process.returncode != 0:
                detail = stderr.decode("utf-8", "replace").replace(token, "<redacted>")
                raise ClaudeCodeHarnessError(
                    f"the MiraDesign plugin could not be set up: {detail.strip()[-400:]}")
            settings_json = self.settings.claude_home / "settings.json"
            if settings_json.is_file():
                settings_json.chmod(0o444)  # as prepare() leaves it
            self._plugin_ready = True

    async def _sync_mcp_run_token(self, agent: _Agent, token: str | None) -> None:
        """Make the MiraDesign MCP connection carry this turn's token. A
        process this turn spawned connected (and ran the headersHelper) after
        the file was written; a reused one keeps the headers it connected
        with, so a different token (or none) reconnects the plugin's server,
        which re-runs the helper. A failure is logged and retried next turn:
        MiraDesign being unreachable must not fail the turn."""
        digest = _run_token_digest(token)
        if agent.mcp_run_token == digest:
            return
        # Unknown until the reconnect completes: a turn cancelled mid-reconnect
        # (CancelledError is not an Exception) must not leave the old digest.
        agent.mcp_run_token = _MCP_UNKNOWN
        try:
            async with asyncio.timeout(MCP_RECONNECT_TIMEOUT_S):
                status = await agent.client.get_mcp_status()
                names = {s.get("name"): s.get("status")
                         for s in (status or {}).get("mcpServers") or []}
                if names.get(MIRADESIGN_MCP_SERVER) not in (None, "disabled"):
                    await agent.client.reconnect_mcp_server(MIRADESIGN_MCP_SERVER)
        except Exception as exc:  # noqa: BLE001 — never the turn's failure
            agent.mcp_run_token = _MCP_UNKNOWN
            logger.warning("claude-code harness: could not reconnect %s for %s's new run "
                           "token: %s", MIRADESIGN_MCP_SERVER, agent.instance,
                           type(exc).__name__)
            return
        agent.mcp_run_token = digest

    def _note_tools(self, run_id: str | None, tools: list[dict] | None, waited_s: float) -> None:
        """Record which tools the turn starts with, in the log and the run's
        events: their names only, and how long the turn waited for them.
        `count` is None when Claude Code did not say (the field is optional)."""
        names = [str(tool.get("name")) for tool in tools or [] if isinstance(tool, dict)]
        noted = {
            "server": GATEWAY_SERVER,
            "count": None if tools is None else len(names),
            "tools": [name[:TOOL_NAME_MAX] for name in names[:TOOLS_LISTED_MAX]],
            "omitted": max(0, len(names) - TOOLS_LISTED_MAX),
            "waited_s": round(waited_s, 2),
        }
        logger.info("claude-code harness: tools listed %s", json.dumps({"run_id": run_id, **noted}))
        if run_id is not None and self.on_run_event is not None:
            self.on_run_event(run_id, {"type": "tools.listed", **noted})

    def _note_preflight(self, run_id: str | None, checks: list[Check], took_s: float,
                        *, started: bool) -> None:
        """Record what the preflight found, in the log and the run's events."""
        noted = preflight.event(checks, took_s, started=started)
        logger.info("claude-code harness: preflight %s", json.dumps({"run_id": run_id, **noted}))
        if run_id is not None and self.on_run_event is not None:
            self.on_run_event(run_id, noted)

    async def _preflight(self, agent: _Agent, run_id: str | None) -> None:
        """Fail the turn, before anything is sent to the model, unless every
        required server lists its tools with this turn's credential and Claude
        Code is connected to the gateway and has the list. Without this it
        answers without the tools and reports success. No tool is called, so
        this does not say that a call will succeed.

        The caller has opened the gateway turn (before the process started, if
        it is new): the gateway lists an upstream with the turn's own
        credential. Claude Code comes first: what its new process has just
        made the gateway ask isn't asked twice.

        A process keeps the list that it fetched when it started. If that isn't
        the list that was checked, it fetches another. A process that
        is still at it when the turn is stopped isn't used again: it would get
        its list after the turn, so without the turn's credential.

        "failed" is waited on like "pending": Claude Code retries a refused
        connection or a 5xx for about 6 s and can still connect (seen on CLI
        2.1.316)."""
        began, needed = time.monotonic(), self.gateway.needs_tools
        result, reason = ("unknown", "not_checked") if needed else ("skipped", "none_required")
        problem: str | None = None  # of Claude Code and the gateway
        cause: Exception | None = None
        seen, status, server = "no status", {}, {}
        connected = fetched_again = asked_again = False
        try:
            async with asyncio.timeout(TOOL_SERVER_WAIT_S):
                if not needed:
                    await self.gateway.check_servers(agent.instance)
                while needed:
                    status = await agent.client.get_mcp_status() or {}
                    server = next((s for s in status.get("mcpServers") or []
                                   if s.get("name") == GATEWAY_SERVER), {})
                    connected = server.get("status") == "connected"
                    if not connected:
                        seen = str(server.get("status") or "not configured")
                        if server.get("error"):
                            seen += f": {str(server['error'])[:300]}"
                        await asyncio.sleep(TOOL_SERVER_POLL_S)
                        continue
                    await self.gateway.check_servers(agent.instance)
                    found = _not_passed(self.gateway.server_checks(agent.instance))
                    if found and not asked_again and not preflight.failed(found):
                        asked_again = True  # unknown: its answer was lost
                        continue
                    if found:
                        break
                    # The gateway knows what this process fetched, so it doesn't
                    # matter that `tools` is optional. An empty one does count.
                    if server.get("tools") != [] and not self.gateway.lacks(agent.instance):
                        agent.has_tools = True
                        result, reason = "passed", None
                        break
                    if fetched_again:
                        result, reason = "failed", "no_tools"
                        problem = (f"the tool server '{GATEWAY_SERVER}' is connected but lists "
                                   "no tools, or others than its servers have now")
                        break
                    fetched_again, agent.has_tools = True, False
                    await agent.client.reconnect_mcp_server(GATEWAY_SERVER)
        except asyncio.CancelledError:
            agent.dead = agent.dead or not agent.has_tools
            raise
        except TimeoutError:
            result, reason = "failed", "timeout" if connected else "not_connected"
            problem = (f"the agent's tools could not be checked within {TOOL_SERVER_WAIT_S:.0f}s"
                       if connected else
                       f"the tool server '{GATEWAY_SERVER}' was not connected after "
                       f"{TOOL_SERVER_WAIT_S:.0f}s ({seen})")
            agent.dead = True  # the next turn starts, and connects, a new process
        except Exception as exc:
            result, reason, cause = "failed", "status_unreadable", exc
            problem = (f"could not read the tool server's status: {exc}; stderr: "
                       f"{' | '.join(list(agent.stderr)[-5:])}")
            agent.dead = True
        took_s = time.monotonic() - began
        checks = [Check("agent_tools", result, reason, required=needed),
                  *self.gateway.server_checks(agent.instance), *_plugin_servers(status)]
        # What nobody could find out stops the turn like a failure. After another
        # problem it only means that the servers weren't asked.
        without = [c for c in _not_passed(checks) if c.check == "tool_server"
                   and (c.result == "failed" or problem is None)]
        started = problem is None and not without
        self._note_preflight(run_id, checks, took_s, started=started)
        if started:
            if needed:
                self._note_tools(run_id, server.get("tools"), took_s)
            return
        # One that has its tools is fine: only a server behind the gateway is not.
        agent.dead = agent.dead or not agent.has_tools
        if without:
            named = f"the agent doesn't have all its tools: {', '.join(c.words() for c in without)}"
            problem = f"{problem}; {named}" if problem else named
        raise preflight.not_started(ClaudeCodeHarnessError, problem or "") from cause

    def _clear_run_tokens(self) -> None:
        """Remove run tokens a killed process left mid-turn. The harness is
        built once per process, before any turn, so none of them is live."""
        root = self.settings.claude_home / RUN_TOKEN_DIR
        if root.is_symlink():
            logger.warning("claude-code harness: %s is a symlink; not following it", root)
            return
        if not root.is_dir():
            return
        for entry in root.iterdir():
            with contextlib.suppress(OSError):
                entry.unlink()

    def _check_scrubbed(self, keep: list[str]) -> None:
        allowed = _GATEWAY_ALLOWED if self._gateway_mode() else frozenset()
        leaked = (set(keep) & set(SCRUBBED_ENV)) - allowed
        if leaked or (self._gateway_mode() and "CLAUDE_CODE_OAUTH_TOKEN" in keep):
            raise ClaudeCodeHarnessError(f"refusing a credential in the child env: {sorted(leaked)}")

    def current_session_id(self, instance: str) -> str | None:
        """The Claude Code session id serving ``instance`` now (its live
        process's, else the mapped one): the MiraDesign session key is
        ``claude-code:<id>``."""
        agent = self._agents.get(instance)
        if agent is not None and not agent.dead:
            return agent.session_id
        return (self._load_state().get(instance) or {}).get("session_id")

    def _engineer_env(self, instance: str, *, ephemeral: bool = False) -> dict[str, str]:
        """The locked posture's child environment plus git/gh wiring and the
        profile's passthrough names; the same allowlist mechanism (and the
        same refusal of API keys) applies."""
        spec = harness_spec(self.profile)
        env = self._env(instance)
        env.pop(KEEP_ENV)
        if self.profile.memory is None:
            # No miragen memory boundary: the miragen-memory plugin's hooks
            # capture this session (MIRAGEN_WORKER would silence them). With
            # one, miragen captures and the plugin stays quiet (no doubles).
            env.pop(WORKER_ENV)
        env.update(git_env(self.settings.claude_home, self.profile,
                           self._turn_broker_file(instance)))
        if spec.miradesign_agent_per_instance and not ephemeral:
            # The MiraDesign plugin's hooks read this at SessionStart: the
            # session registers as the durable actor
            # agent:claude-code/<instance> (miradesign harness/identity.py
            # actor_key), the name MiraRun's lane supervisor maps instances by.
            # A one-off run keeps the plugin's default per-session actor.
            env[MIRADESIGN_AGENT_ENV] = instance
        # Where the plugin finds the turn's run token (_run_token); a path,
        # never the token itself.
        env[MIRADESIGN_RUN_FILE_ENV] = str(self._run_token_file(instance))
        if spec.subagent_model == "pin" and self.model:
            # Every subagent runs the session's model, whatever an agent
            # definition or an Agent call's `model` asks for. "inherit" sets
            # nothing: Claude Code's own resolution, as before this option.
            env[SUBAGENT_MODEL_ENV] = self.model
            env[SUBAGENT_MODEL_FORCE_ENV] = "1"
        for name in spec.env_passthrough:
            # Never over a value the harness set (models.py also refuses the
            # names it knows; this holds for any it adds later).
            if name in os.environ and name not in env:
                env[name] = os.environ[name]
        if (shell_env := self._shell_env_file()) is not None:
            # The path only. The variables never enter this environment.
            env[CLAUDE_ENV_FILE] = str(shell_env)
        keep = [k for k in ENV_ALLOWLIST if k in os.environ]
        keep += [*env, "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SDK_READS_SESSION_STATE", "PWD"]
        keep = list(dict.fromkeys(keep))
        self._check_scrubbed(keep)
        env[KEEP_ENV] = " ".join(keep)
        return env

    # ── processes ────────────────────────────────────────────────────────
    async def _permission(self, tool_name: str, _input: dict, _context: Any):
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        if (tool_name.startswith(_GATEWAY_PREFIX) and len(tool_name) > len(_GATEWAY_PREFIX)) \
                or tool_name in self.builtins:
            return PermissionResultAllow()
        if tool_name == SKILL_TOOL and _input.get("skill") in self.skill_names:
            # Only the profile's pinned skills: reading one is instructions,
            # never a tool or a setting.
            return PermissionResultAllow()
        logger.warning("claude-code harness: refused a non-gateway tool (%s)", tool_name)
        return PermissionResultDeny(message="Only miragen gateway tools are available.")

    def _session_file(self, session_id: str) -> Path | None:
        return _session_file(self.settings.claude_home, session_id)

    def _options(self, instance: str, workdir: Path, *, resume: str | None, new_id: str | None,
                 stderr: deque, ephemeral: bool = False):
        from claude_agent_sdk import ClaudeAgentOptions, HookMatcher

        async def pre_compact(_input, _tool_use_id, _context):
            if ephemeral:
                # A one-off run has no instance: nothing of it may outlive the
                # turn (no state entry, no plane session event).
                return {}
            if self.on_lifecycle is not None:
                with contextlib.suppress(Exception):
                    await self.on_lifecycle(instance, "compacting", {"trigger": "claude-code"})
            with contextlib.suppress(Exception):
                entry = self._load_state().get(instance) or {}
                await self._update_instance(
                    instance, compactions=int(entry.get("compactions") or 0) + 1)
            return {}

        if self.engineer:
            return self._engineer_options(instance, workdir, resume=resume, new_id=new_id,
                                          stderr=stderr, pre_compact=pre_compact,
                                          ephemeral=ephemeral)
        skill_tools = {SKILL_TOOL} if self.skills else set()
        return ClaudeAgentOptions(
            tools=sorted(self.builtins | skill_tools),
            system_prompt=self.instructions,
            mcp_servers={GATEWAY_SERVER: {
                "type": "http", "url": self.settings.gateway_url,
                # Expanded by Claude Code from the child's environment, so the
                # credential never lands on the command line or on disk.
                "headers": {"Authorization": f"Bearer ${{{GATEWAY_TOKEN_ENV}}}"}}},
            strict_mcp_config=True,
            setting_sources=[],
            # The profile's pinned skills only (a context filter: every other
            # skill stays hidden and the Skill tool refuses it), from the one
            # local plugin prepare() wrote. No settings source is opened.
            skills=list(self.skill_names),
            plugins=self._skill_plugins(),
            permission_mode="default",
            can_use_tool=self._permission,
            model=self.model,
            effort=self.settings.effort,
            cwd=str(workdir),
            cli_path=str(self.settings.claude_home / WRAPPER_FILE),
            env=self._env(instance),
            resume=resume,
            session_id=new_id,
            verbatim_prompts=True,
            hooks={"PreCompact": [HookMatcher(hooks=[pre_compact])]},
            stderr=stderr.append,
            # Defence in depth: the pinned skills are already refused if they
            # hold shell syntax; the CLI also never runs any (the one bundled
            # with the claude-agent-sdk that pyproject pins).
            settings=self._gateway_settings({"disableSkillShellExecution": True}),
        )

    def _skill_plugins(self) -> list[dict[str, str]]:
        if not self.skills:
            return []
        # Re-checked at every launch: an edited copy is replaced, never served.
        self.skill_plugin = write_skill_plugin(
            self.skills, self.settings.claude_home / "skill-plugins")
        return [{"type": "local", "path": str(self.skill_plugin)}]

    def _web_tool_rules(self) -> dict[str, Any]:
        """Flag settings that remove the web tools the profile does not name."""
        denied = sorted(set(NATIVE_CAPABILITIES.values()) - self.builtins)
        return {"permissions": {"deny": denied}} if denied else {}

    def _engineer_options(self, instance: str, workdir: Path, *, resume: str | None,
                          new_id: str | None, stderr: deque, pre_compact,
                          ephemeral: bool = False):
        """Launch options for posture: engineer (docs/design/harnesses.md)."""
        from claude_agent_sdk import ClaudeAgentOptions, HookMatcher

        spec = harness_spec(self.profile)
        shell_env = self._shell_env_file()
        depth = SubagentDepthPolicy(spec.subagent_depth)
        hooks = {"PreCompact": [HookMatcher(hooks=[pre_compact])], **depth.hooks()}
        system_prompt: dict[str, str] = {"type": "preset", "preset": "claude_code"}
        if self.instructions:
            system_prompt["append"] = self.instructions
        return ClaudeAgentOptions(
            # Claude Code's own tool set and system prompt: it is a working
            # engineer, and the built-ins are documented in that prompt.
            tools={"type": "preset", "preset": "claude_code"},
            system_prompt=system_prompt,
            mcp_servers={GATEWAY_SERVER: {
                "type": "http", "url": self.settings.gateway_url,
                "headers": {"Authorization": f"Bearer ${{{GATEWAY_TOKEN_ENV}}}"}}},
            # Plugins' MCP servers (MiraDesign, the memory bridge) load too.
            strict_mcp_config=False,
            # <CLAUDE_CONFIG_DIR>/settings.json only (deployment-written:
            # enabled plugins, marketplaces, hooks). Never "project": a
            # worktree's .claude/settings.json comes from whatever branch is
            # checked out (any PR) and could set env, apiKeyHelper or a base
            # URL that redirects the subscription token, or disableAllHooks;
            # headless mode shows no trust prompt.
            setting_sources=["user"],
            # Flag settings outrank user settings: the depth hooks stay on even
            # if a session rewrites settings.json.
            # The web tools follow the profile's capabilities, as in the locked
            # posture. A deny rule removes the tool from the session, under
            # bypassPermissions too.
            settings=self._gateway_settings({
                "disableAllHooks": False, **self._web_tool_rules(),
                # Here too: `env` in the user settings, which a session can
                # rewrite, would win over the process environment and name
                # another file (observed, CLI 2.1.316).
                **({"env": {CLAUDE_ENV_FILE: str(shell_env)}} if shell_env else {})}),
            skills="all",
            plugins=[{"type": "local", "path": p} for p in spec.plugin_dirs]
            + self._skill_plugins(),
            # The container is the boundary. can_use_tool would never be
            # consulted under bypassPermissions; the depth limit is a hook.
            permission_mode="bypassPermissions",
            model=self.model,
            effort=self.settings.effort,
            cwd=str(workdir),
            cli_path=str(self.settings.claude_home / WRAPPER_FILE),
            env=self._engineer_env(instance, ephemeral=ephemeral),
            resume=resume,
            session_id=new_id,
            verbatim_prompts=True,
            hooks=hooks,
            stderr=stderr.append,
        )

    def _shell_env_file(self) -> Path | None:
        """The file with the agent's variables for its shell, if the platform
        named one (miragen/harness/shell_env.py)."""
        try:
            return shell_env_file()
        except ShellEnvError as exc:
            raise ClaudeCodeHarnessError(str(exc)) from exc

    def _forget_shell_env(self, session_id: str) -> None:
        """Remove what an earlier process of this session left to run before
        each command. SessionStart hooks may add variables of their own there,
        and Claude Code runs those files after ours, also when the session is
        resumed: a command could leave one for the next run. Hooks that run on
        a resume write theirs again; one with the matcher `startup` does not.

        This keeps the platform's values from being replaced by accident or by
        a file left behind. It is not a lock: an agent with a persistent home
        can still influence its own later runs (docs/design/harnesses.md)."""
        root = self.settings.claude_home / "session-env"
        try:
            # From the state file, which a session can rewrite: never a path.
            name = str(uuid.UUID(session_id))
            for path in (root, root / name):
                if path.is_symlink():
                    path.unlink()
            if (root / name).exists():
                shutil.rmtree(root / name)
        except (OSError, ValueError) as exc:
            raise ClaudeCodeHarnessError(
                f"the shell variables an earlier run left could not be removed "
                f"({type(exc).__name__})") from exc

    async def _workspace(self, instance: str, *, ephemeral: bool) -> Path | None:
        """engineer: the instance's worktree(s), made before its process
        starts (outside the spawn lock: a first clone can take a while)."""
        if not self.engineer:
            return None
        try:
            # Not cut short: git runs in a thread, and would go on there.
            return await uncancelled(provision_workspace(
                self.settings.claude_home, self.settings.workdirs / instance, self.profile,
                self._repo_locks, self._turn_broker_file(instance)))
        except asyncio.CancelledError:
            if ephemeral:
                with contextlib.suppress(Exception):
                    remove_workdir(self.settings.workdirs / instance, ignore_errors=True)
            raise
        except WorkspaceError as exc:
            if ephemeral:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(remove_workdir, self.settings.workdirs / instance,
                                            ignore_errors=True)
            raise ClaudeCodeHarnessError(f"workspace for '{instance}': {exc}") from exc

    async def _connect(self, client: Any, instance: str) -> None:
        """client.connect(), ended by us if it is cancelled: the SDK would end
        the CLI by itself, and what it had started could not be told any more."""
        connecting = asyncio.create_task(client.connect())
        try:
            await asyncio.wait({connecting})
        except asyncio.CancelledError:
            async def give_up() -> None:
                connecting.cancel()
                await asyncio.wait({connecting})

            await uncancelled(end_process(_cli(client), give_up(),
                                          self.gateway.credential(instance), graceful=False))
            if connecting.done() and not connecting.cancelled():
                connecting.exception()  # its process is gone: of no interest
            raise
        connecting.result()

    async def _spawn(self, instance: str, *, ephemeral: bool, cwd: Path | None = None) -> _Agent:
        workdir = self.settings.workdirs / instance
        workdir.mkdir(parents=True, exist_ok=True)
        if cwd is None:
            cwd = workspace_cwd(workdir, self.profile) if self.engineer else workdir
        known = None if ephemeral else (self._load_state().get(instance) or {}).get("session_id")
        if known and self._session_file(known) is None:
            logger.warning("claude-code harness: session %s of %s is gone; starting a new one",
                           known, instance)
            await self._update_instance(instance, session_id=None, lost=True)
            known = None
        session_id = known or str(uuid.uuid4())
        if known and self.engineer and self._shell_env_file() is not None:
            self._forget_shell_env(known)
        stderr: deque = deque(maxlen=40)
        client = self._client_factory(self._options(
            instance, cwd, resume=known, new_id=None if known else session_id, stderr=stderr,
            ephemeral=ephemeral))
        self.gateway.forget_given(instance)
        try:
            await self._connect(client, instance)
        except BaseException as exc:
            await self._end(client, _cli(client), instance)
            if known and isinstance(exc, Exception):
                # A session file that exists but won't resume (corrupt,
                # incompatible): don't fail every turn on it — start over.
                logger.warning("claude-code harness: session %s of %s would not resume (%s); "
                               "starting a new one", known, instance, exc)
                await self._update_instance(instance, session_id=None, lost=True)
                return await self._spawn(instance, ephemeral=ephemeral, cwd=cwd)
            if ephemeral:
                with contextlib.suppress(Exception):
                    remove_workdir(workdir, ignore_errors=True)
            raise
        proc = _cli(client)
        if not ephemeral and not known:
            entry = self._load_state().get(instance) or {}
            sessions = [*(entry.get("sessions") or []), session_id]
            try:
                await self._update_instance(
                    instance, session_id=session_id, sessions=sessions,
                    seq=int(entry.get("seq") or 0) or self._first_seq(instance),
                    session_started_at=time.time())
            except BaseException:
                await self._end(client, proc, instance)  # nobody else knows of it yet
                raise
        return _Agent(instance=instance, client=client, proc=proc, session_id=session_id,
                      ephemeral=ephemeral, stderr=stderr)

    def _seq(self, instance: str, entry: dict) -> int:
        """The plane session number now (the same before and after a turn)."""
        own = int(entry.get("seq") or 0) or self._first_seq(instance)
        return self.served.seq_for(instance, NAME, own) if self.served is not None else own

    def _first_seq(self, instance: str) -> int:
        """A new conversation continues the plane's session numbering after
        whichever harness served the instance before."""
        prev = self.served.get(instance) if self.served is not None else None
        return int(prev.get("seq") or 0) + 1 if prev else 1

    async def _agent_for(self, instance: str, *, ephemeral: bool,
                         run_token: str | None = None, broker: str | None = None,
                         before_start: Callable[[], None] = lambda: None) -> _Agent:
        if self.engineer and not ephemeral:
            check_miradesign_actor_name(self.profile, instance)
        if self.engineer:
            self._shell_env_file()  # refused before a workspace is made
        cwd = None
        credential = _run_token_digest(broker)
        if self.engineer:
            async with self._spawn_lock:
                agent = self._agents.get(instance)
                if agent is not None and not agent.busy and (
                        agent.broker_credential != credential
                        or agent.plugin_ready != self._plugin_ready):
                    # gh reads its token from the environment the process was
                    # started with, and plugins are loaded at start, so another
                    # credential, or a plugin installed since, needs another
                    # process. The conversation is resumed, as after an idle
                    # stop. This turn holds the instance's turn slot. What the
                    # old process started ends with it: it has the old
                    # credential.
                    del self._agents[instance]
                    await self._end(agent.client, agent.proc, instance, agent.seen)
        if self.engineer and not (instance in self._agents and not self._agents[instance].dead):
            cwd = await self._workspace(instance, ephemeral=ephemeral)
        async with self._spawn_lock:
            agent = self._agents.get(instance)
            if agent is not None and not agent.dead:
                agent.reserved += 1
                return agent
            if agent is not None:
                await self._drop(instance)
            await self._evict_for_capacity()
            plugin_ready = self._plugin_ready  # as of before it starts
            before_start()
            agent = await self._spawn(instance, ephemeral=ephemeral, cwd=cwd)
            # engineer: its plugin MCP servers connected with the run file as
            # the turn wrote it (_turn, before this call).
            agent.mcp_run_token = _run_token_digest(run_token)
            agent.broker_credential = credential
            agent.plugin_ready = plugin_ready
            agent.reserved += 1
            self._agents[instance] = agent
            self._ensure_reaper()
            return agent

    async def _evict_for_capacity(self) -> None:
        idle = sorted((a for a in self._agents.values() if not a.busy), key=lambda a: a.last_used)
        while len(self._agents) >= self.settings.max_processes and idle:
            await self._drop(idle.pop(0).instance)

    async def _drop(self, instance: str) -> None:
        agent = self._agents.pop(instance, None)
        if agent is not None:
            with contextlib.suppress(Exception):
                await uncancelled(agent.client.disconnect())

    async def _end(self, client: Any, proc: Proc | None, instance: str,
                   seen: set[Proc] = frozenset()) -> None:
        """End a CLI and every command it or an earlier process of this
        instance started: they all carry the instance's gateway token."""
        await uncancelled(end_process(proc, client.disconnect(),
                                      self.gateway.credential(instance), seen=seen))

    async def _finish(self, agent: _Agent, *, ephemeral: bool) -> None:
        """The end of a turn, for its process. The agent stays reserved until
        its process is gone, so nothing else drops it and calls it done."""
        try:
            if ephemeral or agent.dead:
                if self._agents.get(agent.instance) is agent:
                    del self._agents[agent.instance]
                await self._end(agent.client, agent.proc, agent.instance, agent.seen)
        finally:
            agent.reserved -= 1
        if ephemeral:  # nothing of a one-off run outlives it
            path = self._session_file(agent.session_id)
            if path is not None:
                path.unlink()
                shutil.rmtree(path.with_suffix(""), ignore_errors=True)
                with contextlib.suppress(OSError):
                    path.parent.rmdir()
            with contextlib.suppress(Exception):
                remove_workdir(self.settings.workdirs / agent.instance, ignore_errors=True)

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_idle(), name="claude-code-harness-reaper")

    async def _reap_idle(self) -> None:
        while self._agents:
            await asyncio.sleep(min(60.0, max(1.0, self.settings.idle_s / 4)))
            now = time.monotonic()
            for agent in list(self._agents.values()):
                if not agent.busy and now - agent.last_used > self.settings.idle_s:
                    async with self._spawn_lock:
                        # Re-check under the lock: a turn may have reserved it meanwhile.
                        if self._agents.get(agent.instance) is agent and not agent.busy:
                            logger.info("claude-code harness: stopping idle process for %s",
                                        agent.instance)
                            await self._drop(agent.instance)

    # ── turns ────────────────────────────────────────────────────────────
    def _key(self, turn: HarnessTurn) -> tuple[str, bool]:
        if turn.use_history and turn.instance:
            return turn.instance, False
        return f"run-{turn.run_id or os.urandom(6).hex()}", True

    @staticmethod
    def _compose(turn: HarnessTurn) -> str:
        if turn.extra_instructions:
            return (f"<context source=\"miragen\">\n{turn.extra_instructions}\n</context>\n\n"
                    f"{turn.prompt}")
        return turn.prompt

    async def _turn(self, turn: HarnessTurn, on_text: Callable[[str], None] | None) -> HarnessResult:
        """The turn, and for its record the effort Claude Code was started
        with: however the turn ends, its timings say it."""
        timer = TurnTimer(NAME)
        timer.effort = self.settings.effort
        try:
            result = await self._slotted(turn, on_text)
        except BaseException as exc:
            exc.timings = {"turn": timer.turn().model_dump(mode="json")}  # type: ignore[attr-defined]
            raise
        result.timings = {"turn": timer.turn().model_dump(mode="json")}
        return result

    async def _slotted(self, turn: HarnessTurn,
                       on_text: Callable[[str], None] | None) -> HarnessResult:
        instance, ephemeral = self._key(turn)
        if not self.engineer:
            return await self._turn_in(turn, instance, ephemeral, None, on_text)
        # engineer: the run token is in its file before the process can be
        # spawned and connect its plugin MCP servers (the headersHelper runs
        # then), and stays the turn's own until it ends.
        token = (turn.secret_env or {}).get(MIRADESIGN_RUN_TOKEN_VAR) or None
        # The broker credential too: git's helper reads its file on each call,
        # gh from the environment the process starts with. Without a broker in
        # the profile nothing would read it, and it never touches disk.
        spec = harness_spec(self.profile)
        broker = ((turn.secret_env or {}).get(BROKER_CREDENTIAL_VAR) or None
                  if spec is not None and spec.git_broker is not None else None)
        await self._plugin_on_first_turn(token)
        async with self._turn_slot(instance):
            with self._run_token(instance, token, broker):
                return await self._turn_in(turn, instance, ephemeral, token, on_text, broker)

    async def _turn_in(self, turn: HarnessTurn, instance: str, ephemeral: bool,
                       token: str | None,
                       on_text: Callable[[str], None] | None,
                       broker: str | None = None) -> HarnessResult:
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock

        await self._remember_mirarun(instance, ephemeral, turn.mirarun)
        # A `lost` the client could see before this turn is now consumed; one
        # raised while starting this turn must survive it (next turn: fresh).
        lost_before = bool((self._load_state().get(instance) or {}).get("lost"))
        # The gateway turn: open before a new process starts, because it asks
        # for its tools at once and the gateway lists them with the turn's
        # credential. For a process that is there already, only when it is
        # this turn's go.
        gateway_turn = contextlib.ExitStack()
        log: Any = None

        def open_turn() -> None:
            nonlocal log
            if log is None:
                log = gateway_turn.enter_context(self.gateway.turn(
                    instance, turn.run_id, secret_env=turn.secret_env))

        try:
            agent = await self._agent_for(instance, ephemeral=ephemeral, run_token=token,
                                          broker=broker, before_start=open_turn)
        except BaseException:
            gateway_turn.close()
            raise
        finally:
            self._forget_mirarun(instance)
        chunks: list[str] = []
        after_tool = False
        result: Any = None
        context: int | None = None
        # Per model request: (first-seen time, model, usage, parent_tool_use_id),
        # keyed by API message id (one response arrives as one message per
        # content block, each repeating the response's usage).
        responses: dict[str, tuple[datetime, str | None, dict, str | None]] = {}

        def said(message: AssistantMessage, tell: Callable[[str], None] | None = None) -> None:
            """Add the text of the agent's own message to the turn's."""
            nonlocal after_tool
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    after_tool = True
                elif isinstance(block, TextBlock) and block.text:
                    text = block.text
                    # Text around a tool call arrives as separate messages;
                    # keep them apart.
                    if after_tool and chunks and not chunks[-1].endswith("\n"):
                        text = "\n\n" + text
                    after_tool = False
                    chunks.append(text)
                    if tell:
                        tell(text)

        try:
            async with agent.lock:
                agent.last_used = time.monotonic()
                if self.engineer:
                    await self._sync_mcp_run_token(agent, token)
                with gateway_turn:
                    open_turn()
                    await self._preflight(agent, turn.run_id)
                    try:
                        async with asyncio.timeout(self.settings.turn_timeout_s):
                            await agent.client.query(self._compose(turn))
                            async for message in agent.client.receive_response():
                                if isinstance(message, AssistantMessage):
                                    _note_response(responses, message)
                                    if message.parent_tool_use_id:
                                        continue
                                    if message.usage:
                                        # The last model call's prompt = the context
                                        # size (the result's usage sums every call).
                                        context = _context_tokens(message.usage)
                                    said(message, on_text)
                                elif isinstance(message, ResultMessage):
                                    result = message
                                    turn.partial.settled = True
                    except (TimeoutError, asyncio.CancelledError) as cut:
                        # Out of time, or the caller went away (e.g. a dropped
                        # stream). The rest of this turn would stay queued in the
                        # SDK's message stream and be read as the next turn's reply,
                        # and its tool calls would run under the next turn: stop it
                        # and respawn.
                        agent.dead = True

                        async def interrupt() -> None:
                            nonlocal result
                            # Bounded: the SDK waits a minute for a wedged CLI.
                            async with asyncio.timeout(INTERRUPT_S):
                                await agent.client.interrupt()
                                # An interrupted turn still ends with a result,
                                # which has the output tokens (_partial_usage).
                                async for message in agent.client.receive_response():
                                    if isinstance(message, AssistantMessage):
                                        _note_response(responses, message)
                                        if not message.parent_tool_use_id:
                                            said(message)
                                    elif isinstance(message, ResultMessage):
                                        result = message
                        agent.seen = await watching(agent.proc, interrupt())
                        if isinstance(cut, TimeoutError):
                            raise turn_timed_out(ClaudeCodeHarnessError,
                                                 self.settings.turn_timeout_s) from None
                        raise
                    except ClaudeCodeHarnessError:
                        raise
                    except Exception as exc:
                        agent.dead = True  # the process is gone or confused: respawn + resume
                        raise ClaudeCodeHarnessError(
                            f"claude: {exc}; stderr: {' | '.join(list(agent.stderr)[-5:])}") from exc
                    finally:  # however it ends: all there is of a failed or cut turn
                        turn.partial.result = HarnessResult(
                            output="".join(chunks), tool_calls=self.gateway.calls_so_far(log),
                            usage=_partial_usage(result, responses))
                    calls = list(log.calls)
                agent.last_used = time.monotonic()
        finally:
            gateway_turn.close()  # if it was stopped before its go
            await uncancelled(self._finish(agent, ephemeral=ephemeral))
        if result is None:
            raise ClaudeCodeHarnessError("claude ended the turn without a result")
        if not ephemeral:
            await self._after_turn(instance, context, lost_before=lost_before)
        if result.is_error:
            raise ClaudeCodeHarnessError(
                f"claude: {result.subtype}: {(result.result or '').strip()[:500]}")
        return HarnessResult(output="".join(chunks),
                             usage=_usage(result.usage or {}, responses=responses),
                             tool_calls=calls)

    async def _after_turn(self, instance: str, context: int | None, *,
                          lost_before: bool = False) -> None:
        entry = self._load_state().get(instance) or {}
        seq = self._seq(instance, entry)
        fields: dict[str, Any] = {}
        if context is not None:
            fields["context_tokens"] = context
        if lost_before or not entry.get("lost"):
            fields["lost"] = False
        await self._update_instance(
            instance, seq=seq, turns=int(entry.get("turns") or 0) + 1, rotated=False, **fields)
        if self.served is not None:
            self.served.mark(instance, NAME, seq)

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

    # ── sessions ─────────────────────────────────────────────────────────
    def session_info(self, instance: str) -> dict | None:
        entry = self._load_state().get(instance)
        switched = self.served is not None and self.served.switched(instance, NAME)
        if not entry and not switched:
            return None
        entry = entry or {}
        # A mapped session whose file is gone (and that no running process
        # holds) cannot be resumed: the next turn starts a new one, so say so
        # now, before the client submits that turn without its transcript.
        sid = entry.get("session_id")
        agent = self._agents.get(instance)
        missing = bool(sid) and self._session_file(sid) is None and not (
            agent is not None and not agent.dead and agent.session_id == sid)
        return {"seq": self._seq(instance, entry),
                "turns": int(entry.get("turns") or 0),
                "compactions": int(entry.get("compactions") or 0),
                "context_tokens": int(entry.get("context_tokens") or 0),
                "rotation_pending": False,
                # The next turn doesn't continue the conversation the client
                # saw last: new, rotated, lost, or served by another harness.
                "fresh": (not entry.get("session_id") or bool(entry.get("rotated"))
                          or bool(entry.get("lost")) or missing or switched),
                "maintenance_running": False,
                "harness": NAME}

    async def rotate(self, instance: str, reason: str = "requested") -> dict:
        """Start the instance's next session now. No handoff note: Claude
        Code sessions are cheap to replace, and the client adds its recent
        transcript when it sees `fresh`."""
        if not self._load_state().get(instance):
            raise KeyError(instance)
        async with self._spawn_lock:
            agent = self._agents.get(instance)
            if agent is not None and agent.busy:
                raise InstanceBusyError(f"instance '{instance}' has a running turn")
            await self._drop(instance)
        if self.on_lifecycle is not None:
            with contextlib.suppress(Exception):
                await self.on_lifecycle(instance, "closed", {"reason": reason})
        entry = self._load_state().get(instance) or {}
        await self._update_instance(instance, session_id=None, rotated=True, turns=0,
                                    compactions=0, context_tokens=0,
                                    seq=int(entry.get("seq") or 1) + 1)
        return self.session_info(instance) or {}

    async def forget(self, instance: str) -> list[str]:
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

    async def aclose(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper  # it may be ending a process right now
        for instance in list(self._agents):
            await self._drop(instance)

    def status(self) -> dict[str, Any]:
        return {"processes": sorted(self._agents), "max_processes": self.settings.max_processes}


def _context_tokens(usage: dict[str, Any]) -> int:
    return sum(int(usage.get(k) or 0) for k in (
        "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))


def _usage(raw: dict[str, Any],
           responses: dict[str, tuple[datetime, str | None, dict, str | None]] | None = None,
           ) -> RunUsage:
    # Claude Code reports Anthropic Messages usage: input_tokens is only the
    # UNCACHED part; normalise to the inclusive RunUsage convention.
    fields = anthropic_usage_fields(raw)
    calls = _calls(fields, responses or {})
    # requests agrees with calls when a breakdown reconciled (it may leave
    # out subagent requests); otherwise every distinct response counts.
    requests = len(calls) if calls else max(len(responses or {}), 1)
    return RunUsage(requests=requests, **fields, calls=calls)


def _partial_usage(result: Any, responses: dict) -> RunUsage | None:
    """The usage of a turn that failed or was cut: its own result when the
    CLI still gave one, else the answered requests (their output_tokens are
    provisional in the stream, so unknown here; see _calls).

    The CLI's result counts only finished requests. The model has read the
    one that was cut in the middle of its answer all the same: when the main
    agent's requests together have more input than the result, the input is
    theirs, and only the output is the result's."""
    def answered(entries: Iterable[tuple]) -> RunUsage | None:
        return usage_so_far([{**anthropic_usage_fields(usage), "output_tokens": None}
                             for _at, _model, usage, _parent in entries])

    if result is not None and result.usage:
        usage = _usage(result.usage, responses=responses)
        if usage.input_tokens or usage.output_tokens:
            main = answered(entry for entry in responses.values() if not entry[3])
            if main is not None and (main.input_tokens or 0) > (usage.input_tokens or 0):
                return main.model_copy(update={"output_tokens": usage.output_tokens})
            return usage
    return answered(responses.values())


def _note_response(responses: dict, message: Any) -> None:
    message_id = getattr(message, "message_id", None)
    usage = getattr(message, "usage", None)
    if not message_id or not isinstance(usage, dict):
        return
    seen = responses.get(message_id)
    at = seen[0] if seen else datetime.now(timezone.utc)
    responses[message_id] = (at, getattr(message, "model", None), usage,
                             getattr(message, "parent_tool_use_id", None))


def _reported(value: Any) -> str | None:
    # "not_available" is how the API says it has no value for the field.
    return value if isinstance(value, str) and value and value != "not_available" else None


_RECONCILED = ("input_tokens", "cached_input_tokens", "cache_write_tokens")


def _calls(total: dict[str, Any], responses: dict) -> list[CallUsage] | None:
    """Per-request usage from the streamed assistant messages, or None.

    The stream's per-message usage carries the request's final prompt-side
    counts but a provisional output_tokens (observed live: 5 and 1 against a
    result total of 123), so each call reports output_tokens=None and the
    true output total stays on RunUsage. The breakdown is kept only when its
    prompt-side sums equal the result's totals (with or without subagent
    requests): a partial list would misstate the run."""
    def build(entries) -> list[CallUsage]:
        out = []
        for at, model, usage, _parent in entries:
            fields = anthropic_usage_fields(usage)
            fields["output_tokens"] = None
            out.append(CallUsage(at=at, model=model, speed=_reported(usage.get("speed")),
                                 inference_geo=_reported(usage.get("inference_geo")), **fields))
        return out

    def reconciles(calls: list[CallUsage]) -> bool:
        if not calls or total.get("input_tokens") is None:
            return False
        return all(sum(getattr(c, k) or 0 for c in calls) == (total.get(k) or 0)
                   for k in _RECONCILED)

    everything = build(responses.values())
    if reconciles(everything):
        return everything
    main = build(e for e in responses.values() if not e[3])
    return main if reconciles(main) else None
