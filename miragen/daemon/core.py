"""
Lifecycle core: every operation that touches the Docker socket, the swarm
workspace (agents/, compose.yml, exports/), or profile validation.

Extracted from miragen-mcp's server.py so that exactly one process — the
miragend daemon — holds these privileges. The MCP server (and mirarun, and
any other control plane) call this over HTTP via miragen.daemon.api.

Dependencies are injected (docker client, subprocess runner, environ) so the
whole core is testable without a Docker socket; errors are typed
(DaemonError subclasses carrying an HTTP status and a machine-readable code)
instead of the "ERROR: ..." strings the MCP tools speak — the MCP adapter
maps codes back to its LLM-facing guidance.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml
from pydantic import ValidationError

from miragen.daemon.spawn.base import (
    ServiceSpec,
    SpawnDriverError,
    SpawnOperationFailed,
    SpawnUnitNotFound,
)
from miragen.daemon import safe_fs
from miragen.daemon.agent_volume import AgentVolume
from miragen.daemon.audit import AuditLog, NullAuditLog, audit_log_from_env, names
from miragen.daemon.spawn.docker_compose import (
    DEFAULT_AGENT_NETWORK,
    DEFAULT_TMPFS,
    SECRET_FILES_DIR,
    AgentIsolation,
    DockerComposeSpawnDriver,
)
from miragen.agent_type import (
    ALLOWED_HOSTS_ENV,
    ALLOWED_PROVIDERS_ENV,
    PUBLIC_AGENT_TYPES,
    allowed_hosts_from_env,
    allowed_providers_from_env,
    code_violations,
    is_code_path,
)
from miragen.credentials import (
    CLAUDE_CODE_TOKEN_ENV,
    GRANTABLE_RE,
    NO_CREDENTIALS,
    CredentialPlan,
    credential_plan,
)
from miragen.load import load_profile
from miragen.migration.copies import check_copied, records_for_a_copy
from miragen.migration.errors import CannotCarry
from miragen.models import AgentProfile
from miragen.model_rates import REFRESH_ENV as RATES_REFRESH_ENV
from miragen.model_rates import TOKEN_ENV as RATES_TOKEN_ENV
from miragen.model_rates import URL_ENV as RATES_URL_ENV
from miragen.profile_contract import (
    PROFILE_CONTRACTS_LABEL,
    parse_contracts_label,
)

logger = logging.getLogger("miragen.daemon")

# Agent names double as directory names, compose service names, and Docker
# container names — restrict them accordingly (also blocks path traversal).
AGENT_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"
_AGENT_NAME_RE = re.compile(AGENT_NAME_PATTERN)

# Orchestrator-supplied labels (CreateAgentBody.labels): recorded on the
# spawned unit, forwarded verbatim to whichever spawn driver is active,
# never interpreted by miragen — the concrete expression of miragen being
# one execution substrate multiple orchestrators can drive, not something
# built around any one caller's vocabulary (mirarun's `access.mirarun.io/*`
# network-access grants are exactly this: a label mirarun assigns meaning
# to, that miragen just carries).
#
# Validated as Kubernetes label keys/values regardless of which driver is
# active — Docker accepts nearly anything, Kubernetes does not, and callers
# should get one rule rather than a validator that only fires once they
# switch substrates.
_LABEL_NAME = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?$")
_LABEL_PREFIX = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$")
_LABEL_VALUE = re.compile(r"^([A-Za-z0-9]([A-Za-z0-9_.-]{0,61}[A-Za-z0-9])?)?$")
MAX_AGENT_LABELS = 16
RESERVED_LABEL_PREFIX = "io.miragen."

# Names an agent may never take: they collide with the management containers
# on miragen-net (container-name DNS), letting an agent shadow the daemon.
RESERVED_AGENT_NAMES = frozenset({"miragend", "miragen-mcp", "lanes-gateway"})

# Deployment knobs for a daemon whose control plane is on another host (the
# agents host, mirarun ADR-041 §8). Both unset = the single-host behaviour.
#
# MIRAGEND_AGENT_NETWORKS: comma-separated Docker networks every agent joins,
#   the first one shared with miragend. Unset = miragen-net. Networks other
#   than miragen-net must already exist (their options are the isolation).
# MIRAGEND_AGENT_ENDPOINT_TEMPLATE: the agent address miragend ADVERTISES to
#   its clients (`endpoint` in GET /agents and /agents/{name}), with `{name}`
#   for the agent name, e.g. http://10.8.0.15:8001/a/{name}. miragend's own
#   calls (schedule re-triggers) keep the driver's internal address.
AGENT_NETWORKS_ENV = "MIRAGEND_AGENT_NETWORKS"
# MIRAGEND_ISOLATED_AGENTS=on: the agents host's mode (AgentIsolation in
# spawn/docker_compose.py, plus): each agent's MIRAGEN_INTERNAL_TOKEN is its
# own, derived from the daemon's (derive_agent_token), so no agent holds a
# credential another agent or the daemon accepts; credentials reach agents
# as files; the run-control contract and managed schedules are not served.
ISOLATED_AGENTS_ENV = "MIRAGEND_ISOLATED_AGENTS"
# container[=alias[+alias...]] entries, comma-separated: who joins each
# agent's private network, e.g. lanes-gateway=github-broker.
AGENT_NETWORK_PEERS_ENV = "MIRAGEND_AGENT_NETWORK_PEERS"
AGENT_PIDS_LIMIT_ENV = "MIRAGEND_AGENT_PIDS_LIMIT"
AGENT_TMPFS_ENV = "MIRAGEND_AGENT_TMPFS"
AGENT_TOKEN_CONTEXT = b"miragen-agent-token/v1\0"
# Values that become secret files under isolation.
SECRET_ENV_NAMES = frozenset({"MIRAGEN_INTERNAL_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"})
# Any variable named like a credential also becomes a file under isolation
# (the model rates token, a passthrough token).
SECRET_ENV_SUFFIXES = ("_TOKEN", "_API_KEY", "_SECRET", "_PASSWORD")
# Tells an isolated agent's app that an empty MIRAGEN_INTERNAL_TOKEN is an
# error, not "no auth" (miragen/app.py).
INTERNAL_AUTH_ENV = "MIRAGEN_INTERNAL_AUTH"
AGENT_ENDPOINT_TEMPLATE_ENV = "MIRAGEND_AGENT_ENDPOINT_TEMPLATE"

# A Claude Code credentials store (an interactive login, or plugin secrets
# a deployment wrote: pluginSecrets). Never served by the file API, never
# exported.
CREDENTIAL_STORE_FILES = frozenset({".credentials.json"})

# Agent export/import. Exports are tarballs of an agent workspace, excluding
# run history and caches; imports must come from the workspace exports/
# directory and extract with tarfile's "data" filter (rejects absolute paths,
# traversal, and links).
EXPORT_EXCLUDE_DIRS = frozenset({"runs", "__pycache__"})
# Who may run an instance that has moved, and its conversation (miragen/migration/). An
# archive gets only what keeps the copy from running it (miragen/migration/copies.py).
MIGRATION_DIR = "histories/.migration"
EXPORT_EXCLUDE_FILES = frozenset({"history.json", *CREDENTIAL_STORE_FILES})
MAX_EXPORT_FILE_BYTES = 10 * 1024 * 1024
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
UNCHECKED = ".unchecked"  # an archive that nobody may import

# Default cap on concurrently-managed agents/containers, and default
# per-container resource limits applied to every managed agent's compose
# service. All three are overridable per-deployment via environment
# variables so hosts with more (or less) headroom can tune them without a
# code change — see create_agent() and _compose_add_service() below.
DEFAULT_MAX_AGENTS = 10
DEFAULT_AGENT_CPU_LIMIT = "1.0"
DEFAULT_AGENT_MEM_LIMIT = "512m"

# How long create/update watches a freshly (re)started container before
# declaring first boot good — long enough to catch a profile the runtime
# rejects at startup (that dies in ~1-2s), short enough not to hold the
# API. 0 means a single immediate status check (used by tests).
DEFAULT_BOOT_PROBE_SECONDS = 10
# How long the container must hold 'running' before first boot counts as
# good, and how often that is checked. The settle window is the latency a
# healthy create pays; the probe budget above is only spent on a container
# that keeps failing to settle.
BOOT_SETTLE_SECONDS = 2.0
BOOT_POLL_SECONDS = 0.5



# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DaemonError(Exception):
    """Base for all lifecycle errors. Serialized by the API layer as
    {"detail": str(exc), "code": exc.code} with HTTP status exc.status."""

    status = 500
    code = "internal_error"

    def __init__(self, detail: str, **extra: object) -> None:
        super().__init__(detail)
        self.extra = extra


class InvalidAgentName(DaemonError):
    status = 400
    code = "invalid_agent_name"


class InvalidPath(DaemonError):
    status = 400
    code = "invalid_path"


class InvalidInput(DaemonError):
    status = 400
    code = "invalid_input"


class InvalidLabels(DaemonError):
    status = 422
    code = "invalid_labels"


class AgentNotFound(DaemonError):
    status = 404
    code = "agent_not_found"


class WorkspaceFileNotFound(DaemonError):
    status = 404
    code = "file_not_found"


class ToolNotFound(DaemonError):
    status = 404
    code = "tool_not_found"


class ArchiveNotFound(DaemonError):
    status = 404
    code = "archive_not_found"


class ContainerNotFound(DaemonError):
    status = 404
    code = "container_not_found"


class AgentExists(DaemonError):
    status = 409
    code = "agent_exists"


class EditConflict(DaemonError):
    """old_str missing or ambiguous in a scoped string replacement."""

    status = 409
    code = "edit_conflict"


class NameMismatch(DaemonError):
    status = 422
    code = "name_mismatch"


class ValidationFailed(DaemonError):
    status = 422
    code = "validation_failed"


class ToolSourceInvalid(DaemonError):
    status = 422
    code = "tool_source_invalid"


class PublicAgentRefused(DaemonError):
    """Custom code offered to an agent_type: external | hybrid agent."""

    status = 422
    code = "public_agent_refused"


class InstanceMoving(DaemonError):
    """An instance of the agent is in the middle of a move, or nobody can tell
    where it belongs. A copy of the agent could run it a second time."""

    status = 409
    code = "instance_moving"


class ArchiveInvalid(DaemonError):
    status = 422
    code = "archive_invalid"


class ArchiveTooLarge(DaemonError):
    status = 422
    code = "archive_too_large"


class AgentLimitExceeded(DaemonError):
    status = 429
    code = "agent_limit_exceeded"


class ContainerOperationFailed(DaemonError):
    status = 502
    code = "container_operation_failed"


class ImageContractUnsupported(DaemonError):
    """The runtime image this daemon would spawn does not declare support
    for the profile's required contract (#75) — refused at create, in the
    caller's face, instead of a crash loop discovered in container logs."""

    status = 409
    code = "image_contract_unsupported"


class AgentBootFailed(DaemonError):
    """The container started but the runtime died during first boot. The
    create is rolled back and the boot log excerpt rides in the error, so
    the caller learns synchronously what the runtime rejected."""

    status = 502
    code = "agent_boot_failed"


class RestartFailed(DaemonError):
    status = 502
    code = "restart_failed"


# ---------------------------------------------------------------------------
# Validation (native — this process IS miragen)
# ---------------------------------------------------------------------------


def format_validation_error(exc: ValidationError) -> str:
    """The same rendering `miragen validate` prints, without click/colors."""
    lines = [f"Invalid profile — {exc.error_count()} error(s):"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        msg = err["msg"]
        if err["type"] == "extra_forbidden":
            msg = "unknown field — check spelling against the profile reference in the README"
        lines.append(f"  {loc}: {msg}")
    return "\n".join(lines)


def validate_profile_text(source: str, *, environ: Mapping[str, str] | None = None) -> dict:
    """Validate an agent profile YAML string without touching any agent.

    `environ` is where deployment config such as
    MIRAGEN_EXTERNAL_ALLOWED_PROVIDERS is read (None = os.environ). The
    lifecycle core passes its own mapping — the same one it forwards into
    agent containers — so a profile /validate accepts is one the spawned
    runtime accepts too.

    Returns a summary dict on success; raises ValidationFailed with the
    formatted error text otherwise. Runs load_profile in-process — the same
    code path `miragen validate` uses (the CLI subprocess the MCP used to
    shell out to never loaded agent tools either: its cwd had no tools.py).
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(source)
        tmp = Path(f.name)
    try:
        profile = load_profile(
            tmp,
            allowed_providers=allowed_providers_from_env(environ),
            allowed_hosts=allowed_hosts_from_env(environ),
            builtin_plugins_only=True,  # others are in the agent's image, not here
        )
    except ValidationError as exc:
        raise ValidationFailed(format_validation_error(exc)) from exc
    except Exception as exc:
        raise ValidationFailed(f"Invalid profile: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)

    summary: dict = {
        "name": profile.name,
        "mode": profile.mode,
        "agent_type": profile.agent_type,
        "triggers": [t.type for t in profile.triggers],
        "tools": list(profile.tools or []),
        # Named @register_handler targets this profile depends on. post_to is
        # excluded on purpose: it is a plain webhook URL, not a registry
        # lookup, so it cannot be unsatisfied by a missing tools.py.
        "handlers": [
            name
            for name in (
                (profile.on_complete.log_to, profile.on_complete.notify)
                if profile.on_complete
                else ()
            )
            if name
        ],
    }
    summary["model"] = profile.spec.model
    summary["capabilities"] = list(profile.spec.capabilities or [])
    # The contract level a runtime must support to execute this profile —
    # what miragend checks the spawn image against (#75).
    summary["profile_contract"] = profile.required_contract()
    if profile.api_version:
        summary["api_version"] = profile.api_version
    return summary


# ---------------------------------------------------------------------------
# Tool-source parsing (AST — moved verbatim from miragen-mcp)
# ---------------------------------------------------------------------------


def parse_registered_tools(source: str) -> list[dict]:
    """Return metadata for every @register-decorated async def in source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    tools = []
    for node in tree.body:
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        for dec in node.decorator_list:
            tool_name = node.name
            if isinstance(dec, ast.Name) and dec.id == "register":
                pass
            elif (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "register"
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
            ):
                tool_name = dec.args[0].value
            else:
                continue
            args = [a.arg for a in node.args.args]
            tools.append(
                {
                    "name": tool_name,
                    "description": ast.get_docstring(node) or "",
                    "signature": f"({', '.join(args)})",
                }
            )
            break
    return tools


def parse_registered_handlers(source: str) -> list[str]:
    """Return every name registered with @register_handler("name") in source.

    Counterpart to parse_registered_tools, for the on_complete side. Accepts
    both `def` and `async def`: the dispatcher awaits handlers, but a sync one
    is a mistake worth catching at load rather than hiding here by refusing to
    see it.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "register_handler"
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
            ):
                names.append(dec.args[0].value)
                break
    return names


def _assert_profile_satisfied_by_tools(summary: dict, tools_source: str | None) -> None:
    """Refuse to create an agent the supplied tools source cannot support.

    Creation writes agent.yaml, writes tools.py, and starts the container in
    one breath. Before this check, a profile naming tools or on_complete
    handlers could be created against the empty placeholder tools.py, and the
    daemon would answer 201 for an agent that then failed on every single boot:
    `_inject_tools` raises on unknown tool names, and the lifespan now raises on
    unregistered handler names. The caller saw success; the agent was dead.

    So the profile and its tools are checked together, before anything starts.
    Either the pair is coherent and the agent runs, or creation is refused with
    the specific names that are missing — no half-provisioned agent in between.

    Deliberately a check against the source actually being written, not against
    the live registry: this runs in the daemon, which never imports an agent's
    tools.py.
    """
    source = tools_source or ""
    available_tools = {t["name"] for t in parse_registered_tools(source)}
    available_handlers = set(parse_registered_handlers(source))

    missing_tools = [t for t in summary.get("tools", []) if t not in available_tools]
    missing_handlers = [
        h for h in summary.get("handlers", []) if h not in available_handlers
    ]
    if not missing_tools and not missing_handlers:
        return

    parts = []
    if missing_tools:
        parts.append(f"tools {missing_tools}")
    if missing_handlers:
        parts.append(f"on_complete handlers {missing_handlers}")
    supplied = (
        f"the supplied tools source registers tools {sorted(available_tools)} "
        f"and handlers {sorted(available_handlers)}"
        if tools_source is not None
        else "no tools source was supplied, so tools.py would be an empty placeholder"
    )
    raise InvalidInput(
        f"profile requires {' and '.join(parts)}, but {supplied}. "
        "Pass `tools_source` with the matching @register / @register_handler "
        "definitions, or remove the references from the profile — creating this "
        "agent would produce one that fails on every boot."
    )


def _registered_name(node: ast.AsyncFunctionDef) -> str | None:
    """The name a @register-decorated async def is registered under, or None."""
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "register":
            return node.name
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Name)
            and dec.func.id == "register"
            and dec.args
            and isinstance(dec.args[0], ast.Constant)
        ):
            return dec.args[0].value
    return None


def find_function_span(source: str, tool_name: str) -> tuple[int, int] | None:
    """Return (start_line_0indexed, end_line_exclusive) for the top-level async
    def whose registered tool name — the alias in @register("alias"), else the
    function identifier — equals tool_name. Falls back to a plain function-name
    match so undecorated helpers remain addressable."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    fallback: tuple[int, int] | None = None
    for node in tree.body:
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        start = node.decorator_list[0].lineno - 1 if node.decorator_list else node.lineno - 1
        span = (start, node.end_lineno)
        if _registered_name(node) == tool_name:
            return span
        if node.name == tool_name and fallback is None:
            fallback = span
    return fallback


# ---------------------------------------------------------------------------
# The core
# ---------------------------------------------------------------------------


def _default_not_found() -> type[Exception]:
    try:
        import docker.errors

        return docker.errors.NotFound
    except ImportError:  # pragma: no cover - tests always inject
        class _NeverRaised(Exception):
            pass

        return _NeverRaised


class LifecycleCore:
    """Everything about an agent that isn't specific to where it runs: naming,
    workspace layout, profile/contract validation, credential-env assembly,
    boot-watching, rollback ordering. Where and how the agent's process
    actually runs is a `spawn.base.SpawnDriver` — this constructor always
    builds a `DockerComposeSpawnDriver`, miragend's substrate today.

    `docker_client` needs: .containers.get(name) -> obj with .status/.stop()/
    .remove()/.restart()/.logs(tail=, stream=False); .networks.get/.create;
    .images.get/.pull (image-contract validation, still done here — no
    substrate-neutral image-inspection API exists to move it behind the
    driver seam). `runner` is subprocess.run-compatible and receives the
    `docker compose` invocations. `not_found` is the exception
    .containers.get raises for a missing container (docker.errors.NotFound
    in production).
    """

    def __init__(
        self,
        workspace: Path,
        docker_client,
        *,
        base_image: str,
        internal_token: str = "",
        environ: Mapping[str, str] | None = None,
        runner: Callable = subprocess.run,
        not_found: type[Exception] | None = None,
        sleep: Callable = time.sleep,
        spawn_driver: object | None = None,
        audit: AuditLog | NullAuditLog | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.agents_dir = self.workspace / "agents"
        self.compose_file = self.workspace / "compose.yml"
        self.exports_dir = self.workspace / "exports"
        # Image-contract validation (_validated_spawn_ref and friends, below)
        # stays keyed to a Docker client regardless of which spawn_driver is
        # active — kubelet exposes no image-inspect API, so there is no
        # substrate-neutral way to do this check, and every substrate this
        # daemon supports still needs it done somewhere before spawning.
        self._docker = docker_client
        self._base_image = base_image
        self._internal_token = internal_token
        self._environ = os.environ if environ is None else environ
        self._sleep = sleep
        self._not_found = not_found or _default_not_found()
        self._spawn_driver = spawn_driver or DockerComposeSpawnDriver(
            self.workspace,
            docker_client,
            runner=runner,
            not_found=self._not_found,
            sleep=sleep,
            networks=agent_networks(self._environ),
            isolation=agent_isolation(self._environ),
        )
        self._endpoint_template = endpoint_template(self._environ)
        self.isolated = isolated_agents(self._environ)
        self.audit = audit if audit is not None else audit_log_from_env(self._environ)
        # create_agent/import_agent both do a check-then-act against
        # _agent_count() before committing a new agent (mkdir / shutil.move).
        # The daemon's request handlers can run concurrently in separate
        # worker threads, so without serializing that check+commit pair two
        # racing requests can both observe the same under-cap count and both
        # proceed — even with MIRAGEND_MAX_AGENTS=1. This lock closes that
        # window; hold it only across the count check through the step that
        # actually commits the new agent, not the slower I/O around it.
        self._agent_creation_lock = threading.Lock()
        self._warn_broadcast_credentials()

    def _warn_broadcast_credentials(self) -> None:
        """MIRAGEND_AGENT_ENV_PASSTHROUGH reaches EVERY agent. A provider key
        or the subscription token listed there bypasses the per-profile
        grants (docs/credential-grants.md), so say so once at startup."""
        broadcast = [
            key for key in self._passthrough_names()
            if key == CLAUDE_CODE_TOKEN_ENV
            or GRANTABLE_RE.fullmatch(key)
            or (key.endswith("_FILE") and GRANTABLE_RE.fullmatch(key[: -len("_FILE")]))
        ]
        if broadcast:
            logger.warning(
                "MIRAGEND_AGENT_ENV_PASSTHROUGH lists %s: passthrough reaches EVERY "
                "agent, bypassing per-profile credential grants. Remove them and let "
                "profiles imply or grant keys (docs/credential-grants.md).",
                ", ".join(broadcast),
            )

    # -- naming / paths -----------------------------------------------------

    def check_name(self, name: str) -> None:
        if not _AGENT_NAME_RE.fullmatch(name):
            raise InvalidAgentName(
                f"invalid agent name '{name}': must match {AGENT_NAME_PATTERN} "
                "(lowercase letters, digits, hyphens, underscores; max 63 chars)"
            )
        if name in RESERVED_AGENT_NAMES:
            raise InvalidAgentName(
                f"'{name}' is reserved for the miragen management containers"
            )

    def _validate_labels(self, labels: Mapping[str, str]) -> dict[str, str]:
        if len(labels) > MAX_AGENT_LABELS:
            raise InvalidLabels(f"at most {MAX_AGENT_LABELS} labels may be set")
        validated: dict[str, str] = {}
        for key, value in labels.items():
            prefix, sep, name = key.rpartition("/")
            if sep and (len(prefix) > 253 or not _LABEL_PREFIX.fullmatch(prefix)):
                raise InvalidLabels(f"label '{key}' has an invalid prefix")
            if key.startswith(RESERVED_LABEL_PREFIX):
                raise InvalidLabels(
                    f"label '{key}' uses the reserved {RESERVED_LABEL_PREFIX} prefix"
                )
            if not _LABEL_NAME.fullmatch(name):
                raise InvalidLabels(f"label key '{key}' is not a valid label key")
            if not _LABEL_VALUE.fullmatch(value):
                raise InvalidLabels(f"label value for '{key}' is not a valid label value")
            validated[key] = value
        return validated

    def _agent_dir(self, name: str) -> Path:
        return self.agents_dir / name

    def _require_agent(self, name: str) -> Path:
        self.check_name(name)
        d = self._agent_dir(name)
        if not d.exists():
            raise AgentNotFound(f"agent '{name}' not found")
        return d

    def _safe_rel(self, rel: str) -> str:
        """A workspace-relative path for the file API: no traversal, no
        absolute path, never a credential store. Symlinks and hard links are
        refused where the file is opened (safe_fs), on the same fd, so
        nothing changes between the check and the use."""
        if ".." in rel or "\x00" in rel:
            raise InvalidPath("path traversal not allowed")
        p = Path(rel)
        if p.is_absolute():
            raise InvalidPath("path traversal not allowed")
        parts = [part for part in p.parts if part not in ("", ".")]
        if not parts:
            raise InvalidPath("path traversal not allowed")
        if parts[-1] in CREDENTIAL_STORE_FILES:
            raise InvalidPath("credential stores are not served")
        if "/".join(parts[:2]) == MIGRATION_DIR:
            raise InvalidPath("the records of instances that have moved are not served")
        return "/".join(parts)

    def _safe_export_path(self, archive_path: str) -> Path:
        if ".." in archive_path:
            raise InvalidPath("path traversal not allowed")
        base = self.exports_dir.resolve()
        p = Path(archive_path)
        if p.is_absolute():
            full = p.resolve()
        else:
            rel = p
            if rel.parts and rel.parts[0] == "exports":
                rel = Path(*rel.parts[1:])
            full = (base / rel).resolve()
        if full != base and not str(full).startswith(str(base) + os.sep):
            raise InvalidPath(
                "archive_path must be inside the workspace exports/ directory"
            )
        return full

    # -- container helpers --------------------------------------------------

    def container_status(self, name: str) -> str:
        return self._spawn_driver.status(name)

    def container_lifecycle(self, name: str) -> dict:
        """Last start/finish time and exit details, for the registry.

        Every key is always present and None when unknown: an out-of-tree
        driver without `lifecycle`, a missing unit, or a substrate that did
        not record a value. Clients must treat None as "not known"."""
        reader = getattr(self._spawn_driver, "lifecycle", None)
        lifecycle = reader(name) if reader is not None else None
        return {
            "started_at": getattr(lifecycle, "started_at", None),
            "finished_at": getattr(lifecycle, "finished_at", None),
            "exit_code": getattr(lifecycle, "exit_code", None),
            "oom_killed": getattr(lifecycle, "oom_killed", None),
        }

    def reconcile_peers(self) -> None:
        """Re-attach the gateway to every agent's private network (isolated
        mode). Cheap and idempotent; run periodically so a recreated gateway
        gets its attachments back without an agent restart."""
        reconnect = getattr(self._spawn_driver, "reconnect_peers", None)
        if reconnect is None:
            return
        try:
            reconnect()
        except Exception as exc:  # the next pass retries
            logger.warning("peer reconcile failed: %s", exc)

    def start_peer_reconciler(self, interval_s: float | None = None) -> threading.Thread:
        interval = interval_s if interval_s is not None else float(
            self._environ.get("MIRAGEND_PEER_RECONCILE_S") or 30)

        def loop() -> None:
            while True:
                self._sleep(interval)
                self.reconcile_peers()

        thread = threading.Thread(target=loop, name="miragend-peer-reconcile", daemon=True)
        thread.start()
        return thread

    def ensure_network(self) -> None:
        self._spawn_driver.ensure_ready()

    def endpoint(self, name: str) -> str:
        """The address miragend itself uses to reach the agent."""
        return self._spawn_driver.endpoint(name)

    def advertised_endpoint(self, name: str) -> str:
        """The address miragend tells its clients (MIRAGEND_AGENT_ENDPOINT_TEMPLATE),
        else the internal one."""
        if self._endpoint_template:
            return self._endpoint_template.replace("{name}", name)
        return self.endpoint(name)

    def _compose_up(self, name: str) -> None:
        try:
            self._spawn_driver.up(name)
        except SpawnOperationFailed as exc:
            raise ContainerOperationFailed(str(exc)) from exc

    # -- profile↔runtime contract (#75) -------------------------------------
    #
    # One rule governs this whole section: the contract is judged against the
    # exact image that will execute the profile, and that same image object
    # is what gets pinned or restarted. Re-looking-up a tag between the check
    # and the spawn would reintroduce the swap the digest pin exists to
    # prevent (Codex review, PR #76).

    def _pull_ref(self, ref: str) -> None:
        try:
            self._docker.images.pull(ref)
        except Exception as exc:
            raise ImageContractUnsupported(
                f"cannot pull runtime image '{ref}': {exc} — the profile "
                "contract cannot be verified against an image the daemon "
                "cannot see"
            ) from exc

    def _image_for_ref(self, ref: str, *, refresh: bool = False):
        """The image object for `ref`. Pulled when absent — the contract must
        be judged against what will actually run, and an image not on the
        host yet would otherwise be judged blind — or when `refresh` asks for
        the registry's current answer."""
        if refresh:
            self._pull_ref(ref)
        try:
            return self._docker.images.get(ref)
        except self._not_found:
            pass
        self._pull_ref(ref)
        try:
            return self._docker.images.get(ref)
        except Exception as exc:
            raise ImageContractUnsupported(
                f"cannot inspect runtime image '{ref}': {exc} — the profile "
                "contract cannot be verified against an image the daemon "
                "cannot see"
            ) from exc

    @staticmethod
    def _is_mutable_ref(ref: str) -> bool:
        """A tag can be re-pointed upstream; a digest cannot. Only a mutable
        reference is worth re-pulling when the local copy disappoints."""
        return "@" not in ref

    def _contracts_of(self, image, ref: str) -> set[int]:
        """Contract levels an image declares (its OCI label). An unlabeled
        image predates contract labeling: a pre-executor-tier runtime,
        contract 1 only."""
        labels = image.labels or {}
        try:
            return parse_contracts_label(labels.get(PROFILE_CONTRACTS_LABEL))
        except ValueError as exc:
            raise ImageContractUnsupported(
                f"runtime image '{ref}' carries a malformed "
                f"{PROFILE_CONTRACTS_LABEL} label: {exc}"
            ) from exc

    def _validated_image(self, ref: str, required: int):
        """Return the image object at `ref` after proving it can execute a
        profile requiring `required` — the caller pins or restarts THIS
        object, never a fresh lookup of the same tag."""
        image = self._image_for_ref(ref)
        supported = self._contracts_of(image, ref)
        if required not in supported and self._is_mutable_ref(ref):
            # A locally cached tag that disappoints is far more often stale
            # than genuinely incapable — `latest` moves upstream, Compose
            # trusts the cache, and the host silently keeps last month's
            # runtime. That exact staleness caused the failure #75 exists to
            # prevent, so refresh once from the registry before refusing:
            # the daemon repairs what it can and only reports what it can't.
            logger.info(
                "runtime image '%s' does not satisfy profile contract %d — "
                "re-pulling in case the local copy is stale",
                ref,
                required,
            )
            image = self._image_for_ref(ref, refresh=True)
            supported = self._contracts_of(image, ref)
        if required not in supported:
            mutable = self._is_mutable_ref(ref)
            raise ImageContractUnsupported(
                f"runtime image '{ref}' declares profile contract(s) "
                f"{sorted(supported)} but this profile requires contract "
                f"{required}"
                + (
                    " — and this is the registry's current answer, not a "
                    "stale local copy (the daemon re-pulled before refusing)"
                    if mutable
                    else " (a digest-pinned image; its contract cannot change)"
                )
                + ". Point MIRAGEN_BASE_IMAGE at a runtime that supports the "
                "contract, or lower the profile's requirement; spawning "
                "anyway would crash-loop at boot (#75).",
                required=required,
                supported=sorted(supported),
                image=ref,
            )
        return image

    def _digest_ref_for(self, image, ref: str) -> str:
        """The immutable reference for an image object: what was validated is
        what runs. Falls back to `ref` for images without a matching repo
        digest (e.g. built locally, never pushed)."""
        if not self._is_mutable_ref(ref):
            return ref
        repo = self._repo_of(ref)
        for digest_ref in (image.attrs or {}).get("RepoDigests") or []:
            if digest_ref.startswith(repo + "@"):
                return digest_ref
        return ref

    def _validated_spawn_ref(self, required: int) -> str:
        """Create/import path: prove the configured base image can run the
        profile, then return the reference to write into the compose
        service — derived from the very image object that passed."""
        image = self._validated_image(self._base_image, required)
        return self._digest_ref_for(image, self._base_image)

    def _service_image(self, name: str) -> str | None:
        """The image reference pinned in an existing agent's compute unit
        — the image that agent actually runs, which is what an in-place
        restart will re-execute."""
        return self._spawn_driver.current_image(name)

    @staticmethod
    def _repo_of(ref: str) -> str:
        """Image reference minus its tag ('ghcr.io/x/y:latest' -> the repo).
        A colon inside the last path segment is a tag; a colon before a
        slash is a registry port and is left alone."""
        head, sep, tail = ref.rpartition(":")
        if sep and "/" not in tail:
            return head
        return ref

    def _teardown_container(self, name: str) -> None:
        try:
            self._spawn_driver.teardown(name)
        except SpawnDriverError:
            # Rollback best-effort: the compose service removal and the
            # workspace removal still proceed; an orphaned stopped
            # container is recoverable, a half-registered agent is worse.
            logger.warning("could not remove container '%s' during rollback", name)

    def _watch_first_boot(self, name: str) -> None:
        """Watch a freshly (re)started container until it has held `running`
        long enough to call the boot good, or until it dies. A runtime that
        rejects the profile exits within a second or two and the restart
        policy flips the container to 'restarting' — that is a boot failure
        to surface with its logs, not a success to discover later in
        `docker logs` (#75).

        The settle window is what keeps this cheap: a healthy create returns
        as soon as the container has been up for BOOT_SETTLE_SECONDS rather
        than holding the API open for the whole probe budget, which is only
        spent on a container that never settles.
        """
        probe_seconds = float(
            self._environ.get("MIRAGEND_BOOT_PROBE_SECONDS", DEFAULT_BOOT_PROBE_SECONDS)
        )
        settle_seconds = min(BOOT_SETTLE_SECONDS, probe_seconds)
        waited = 0.0
        running_for = 0.0
        last_step = 0.0
        while True:
            status = self.container_status(name)
            if status in ("exited", "dead", "restarting"):
                try:
                    excerpt = self.agent_logs(name, tail=40)
                except Exception:
                    excerpt = "(logs unavailable)"
                raise AgentBootFailed(
                    f"agent '{name}' failed first boot (container status: "
                    f"{status}). Last log lines:\n{excerpt}",
                    container_status=status,
                )
            running_for = running_for + last_step if status == "running" else 0.0
            if status == "running" and running_for >= settle_seconds:
                return
            if waited >= probe_seconds:
                return
            last_step = min(BOOT_POLL_SECONDS, probe_seconds - waited)
            self._sleep(last_step)
            waited += last_step

    def _read_yaml(self, path: Path) -> dict:
        with open(path) as f:
            return yaml.safe_load(f) or {}

    def _write_yaml(self, path: Path, data: dict) -> None:
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    def _secret_names(self, plan: CredentialPlan) -> list[str]:
        """Docker secrets for the granted keys only: the basename of each
        non-empty NAME_FILE whose NAME the plan grants."""
        return [
            Path(v).name
            for k, v in self._environ.items()
            if k.endswith("_API_KEY_FILE") and v and k[: -len("_FILE")] in plan.api_keys
        ]

    def _passthrough_names(self) -> list[str]:
        """MIRAGEND_AGENT_ENV_PASSTHROUGH, parsed: names, never values."""
        raw = self._environ.get("MIRAGEND_AGENT_ENV_PASSTHROUGH", "")
        return [n.strip() for n in raw.split(",") if n.strip()]

    def _shared_forward_env(self) -> dict[str, str]:
        """The daemon variables EVERY managed agent receives, whatever its
        profile: the forwards below the credential plan in
        _build_service_spec, in their order. Set non-empty only."""
        env: dict[str, str] = {}
        # Host-wide in-container concurrency cap (instances/v1): tuned on the
        # daemon, effective in every managed agent — without this forward the
        # env override documented in .env.example would only ever apply to
        # hand-run containers.
        # The provider and host allowlists for agent_type: external | hybrid
        # profiles, forwarded for the same reason: /validate and create check
        # a profile against this daemon's values, and the container's own load
        # must see the same one or a profile validated here fails closed at boot.
        # The model rates source budgets weight cache tokens by
        # (miragen/model_rates.py): one catalogue for every managed agent.
        # A local rates file is a path on this host, so it is not forwarded.
        for key in ("MIRAGEN_MAX_CONCURRENT", ALLOWED_PROVIDERS_ENV, ALLOWED_HOSTS_ENV,
                    RATES_URL_ENV, RATES_TOKEN_ENV, RATES_REFRESH_ENV):
            if self._environ.get(key):
                env[key] = self._environ[key]
        return env

    def _container_view(self) -> dict[str, str]:
        """The environment a spawned agent's own loader resolves ${VAR}
        against — NOT this daemon's whole environment. An agent sees the
        shared forwards, the passthrough names and its granted *_API_KEY
        family (a referenced key is granted, so a ${X_API_KEY} the daemon
        holds does resolve in the container; a *_FILE secret resolves to its
        file there, so its name is present here with an empty value). A
        variable the daemon holds but does not forward resolves to its
        ${VAR:-default}, as the container will — or fails to load, as the
        container will."""
        view = dict(self._shared_forward_env())
        for key in self._passthrough_names():
            if self._environ.get(key):
                view[key] = self._environ[key]
        for key, value in self._environ.items():
            if not value:
                continue
            if GRANTABLE_RE.fullmatch(key):
                view[key] = value
            elif key.endswith("_FILE") and GRANTABLE_RE.fullmatch(key[: -len("_FILE")]):
                view.setdefault(key[: -len("_FILE")], "")
        return view

    def _load_profile_text(self, name: str, text: str) -> AgentProfile:
        """`text` as the agent's container will load it: through the loader
        (`model: ${MODEL:-claude-code:x}` is a valid profile, and only
        interpolation reveals what it says),
        against the container's view of the environment (_container_view),
        anchored at the agent's own path so a relative instructions_file
        resolves. Raises when it does not load."""
        return load_profile(
            self._agent_dir(name) / "agent.yaml",
            source=text,
            allowed_providers=allowed_providers_from_env(self._environ),
            allowed_hosts=allowed_hosts_from_env(self._environ),
            environ=self._container_view(),
            builtin_plugins_only=True,
        )

    def _credentials_for(self, name: str, text: str | None) -> CredentialPlan:
        """What the profile `text` entitles the agent to
        (miragen/credentials.py): its implied provider keys, its explicit
        `credentials` grants and, for agents that run Claude Code, the
        subscription token. NO_CREDENTIALS when it does not load (fail
        closed)."""
        try:
            if text is None:
                raise ValueError("no profile text")
            profile = self._load_profile_text(name, text)
            raw = yaml.safe_load(text)
        except Exception as exc:
            logger.warning(
                "agent '%s': profile did not load (%s); spawning it with no credentials",
                name, exc,
            )
            return NO_CREDENTIALS
        return credential_plan(profile, raw)

    # The daemon's own copy of each agent's last successfully applied
    # profile. agents/<name>/ is mounted read-write into the agent as /agent,
    # so the agent can rewrite its agent.yaml at will; this copy lives outside
    # every mount and is written only after a create, import or update has
    # booted. A rollback restores it, and the update path reads the agent's
    # previous profile from it, never from the agent-writable file.
    # -- agent-workspace file access (miragen/daemon/safe_fs.py) -------------
    # The workspace is the agent's own, read-write: never follow a link in
    # it, never write through one, never trust a file that is not regular.

    def _agent_read(self, name: str, rel: str) -> str:
        try:
            return safe_fs.read_text(self._agent_dir(name), rel)
        except safe_fs.UnsafeAgentPath as exc:
            raise InvalidPath(str(exc)) from None

    def _agent_read_or_none(self, name: str, rel: str) -> str | None:
        try:
            return safe_fs.read_text(self._agent_dir(name), rel)
        except (FileNotFoundError, NotADirectoryError, safe_fs.UnsafeAgentPath,
                UnicodeDecodeError):
            return None

    def _agent_write(self, name: str, rel: str, content: str) -> None:
        try:
            safe_fs.write_text(self._agent_dir(name), rel, content)
        except safe_fs.UnsafeAgentPath as exc:
            raise InvalidPath(str(exc)) from None

    def _agent_exists(self, name: str, rel: str) -> bool:
        return safe_fs.exists(self._agent_dir(name), rel)

    def _agent_yaml_data(self, name: str) -> dict:
        text = self._agent_read_or_none(name, "agent.yaml")
        if text is None:
            return {}
        data = yaml.safe_load(text) or {}
        return data if isinstance(data, dict) else {}

    def _profile_text(self, name: str) -> str | None:
        """The profile this daemon last applied (outside every mount), else
        the workspace's agent.yaml read without following links. What
        clients are shown is the daemon's copy, never a file the agent can
        point anywhere."""
        last_good = self._last_good(name)
        if last_good is not None:
            return last_good
        return self._agent_read_or_none(name, "agent.yaml")

    def _last_good_path(self, name: str) -> Path:
        return self.workspace / ".miragend" / "profiles" / f"{name}.yaml"

    def _save_last_good(self, name: str, text: str) -> None:
        """Best effort: the agent has already booted on `text`, so a full
        disk must not fail (or tear down) the operation that succeeded.
        Without a fresh copy a later rollback restores an older profile
        text, but never wider credentials: it re-applies the previous unit
        verbatim."""
        path = self._last_good_path(name)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text)
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning(
                "agent '%s': could not save its last-known-good profile (%s)", name, exc)

    def _last_good(self, name: str) -> str | None:
        try:
            return self._last_good_path(name).read_text()
        except OSError:
            return None

    def _current_spec(self, name: str) -> ServiceSpec | None:
        """The definition the agent's unit runs now, as the spawn driver
        stores it (outside the agent's mount). None when the driver cannot
        say — callers treat that as "different" and recreate."""
        current = getattr(self._spawn_driver, "current_spec", None)
        if current is None:
            return None
        try:
            return current(name)
        except Exception as exc:
            logger.warning("agent '%s': could not read its current definition (%s)", name, exc)
            return None

    @staticmethod
    def _delivered(spec: ServiceSpec | None) -> tuple | None:
        """What a unit hands its process: environment, mounted secrets, and
        secret files (by digest)."""
        if spec is None:
            return None
        return (
            dict(spec.environment),
            frozenset(spec.secret_names),
            frozenset((k, hashlib.sha256(v.encode()).hexdigest())
                      for k, v in spec.secret_files.items()),
        )

    def _labels_path(self, name: str) -> Path:
        # Daemon-owned, outside the agent's mount: labels carry access
        # grants a control plane assigns, so the agent must not write them.
        return self.workspace / ".miragend" / "labels" / f"{name}.json"

    def _read_agent_labels(self, name: str) -> dict[str, str]:
        path = self._labels_path(name)
        try:
            text = path.read_text()
        except FileNotFoundError:
            # An agent created before labels moved: its workspace copy, read
            # without following links, migrated once to the daemon's place.
            text = self._agent_read_or_none(name, "labels.json")
            if text is None:
                return {}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            except OSError:
                pass
        except OSError:
            return {}
        try:
            data = json.loads(text)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _write_agent_labels(self, name: str, labels: Mapping[str, str]) -> None:
        path = self._labels_path(name)
        if labels:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(labels)))
            os.replace(tmp, path)
        else:
            path.unlink(missing_ok=True)

    def _build_service_spec(
        self, name: str, image_ref: str | None = None, *, profile_text: str | None = None
    ) -> ServiceSpec:
        """The unit for `name`. `profile_text`: the profile to plan credentials
        from — the text the caller is applying. None reads the agent's
        agent.yaml, which create and import have just written themselves."""
        if profile_text is None:
            profile_text = self._agent_read_or_none(name, "agent.yaml")
        plan = self._credentials_for(name, profile_text)
        secret_names = self._secret_names(plan)
        env = {"AGENT_PROFILE": "agent.yaml"}
        if self._internal_token:
            # Enable the agent's own /run* guard with the same shared token
            # this daemon (and its clients) authenticate with. Without it a
            # managed agent boots unprotected while callers send
            # X-Miragen-Token — the header is required by no one. Isolated:
            # the agent's own derived token, never the daemon's.
            env["MIRAGEN_INTERNAL_TOKEN"] = (
                derive_agent_token(self._internal_token, name)
                if self.isolated else self._internal_token
            )
        # Per-profile credential grants: only the keys this profile implies
        # or declares (miragen/credentials.py), never the daemon's whole
        # *_API_KEY / *_API_KEY_FILE set. NAME_FILE rides with its secret
        # mount above; both are keyed off the same plan so they cannot drift.
        for key in sorted(plan.api_keys):
            for var in (key, f"{key}_FILE"):
                if self._environ.get(var):
                    env[var] = self._environ[var]
        env.update(self._shared_forward_env())
        # Operator-named passthrough — a deliberate broadcast to EVERY agent,
        # outside the per-profile grants above (so it is no place for a
        # provider key or the subscription token, which have scoped paths).
        # Historically for subscription OAuth env tokens (e.g. the
        # long-lived token Claude Code mints via `claude setup-token`, which
        # is the subscription-primary path of docs/design/
        # subscription-homes.md delivered as a single variable instead of a
        # shared home volume). Names, never values: a variable is forwarded
        # only when the operator listed it here AND it is set non-empty in
        # the daemon's own environment, so the daemon still cannot be talked
        # into minting credentials it does not hold.
        for key in self._passthrough_names():
            if self._environ.get(key):
                env[key] = self._environ[key]
        # Runtime-scoped auto-forward: the subscription token goes to agents
        # whose spec.model is `claude-code:` (they run Claude Code), with no
        # passthrough entry needed, and to no other.
        for cred in sorted(plan.env_tokens):
            if self._environ.get(cred):
                env.setdefault(cred, self._environ[cred])

        # Every managed agent gets a default resource ceiling so a single
        # runaway container can't starve the host — overridable per-deployment
        # via MIRAGEND_AGENT_CPU_LIMIT / MIRAGEND_AGENT_MEM_LIMIT (see #57).
        secret_files: dict[str, str] = {}
        if self.isolated:
            env[INTERNAL_AUTH_ENV] = "required"
            env, secret_files = _as_secret_files(env)
        cpu_limit = self._environ.get("MIRAGEND_AGENT_CPU_LIMIT", DEFAULT_AGENT_CPU_LIMIT)
        mem_limit = self._environ.get("MIRAGEND_AGENT_MEM_LIMIT", DEFAULT_AGENT_MEM_LIMIT)

        return ServiceSpec(
            # The digest of the very image the contract check validated —
            # what was validated is what runs; a re-tagged `latest` cannot
            # swap the runtime under a validated profile, and this is not a
            # second lookup of the tag (#75, Codex review on #76).
            image=image_ref or self._base_image,
            environment=env,
            # Managed-by markers for host tooling: a spawned unit belongs to
            # no compose stack (or its substrate equivalent) a scoped
            # operator can see, so at minimum it identifies itself (#75
            # companion) — merged with whatever the orchestrator that
            # created this agent asked for (io.miragen.* is reserved, see
            # _validate_labels, so these two can never be shadowed).
            labels={
                "io.miragen.agent": "true",
                "io.miragen.managed-by": "miragend",
                **self._read_agent_labels(name),
            },
            cpu_limit=cpu_limit,
            mem_limit=mem_limit,
            workspace_dir=self._agent_dir(name),
            secret_names=tuple(secret_names),
            secret_files=secret_files,
        )

    def _compose_add_service(
        self, name: str, image_ref: str | None = None, *, profile_text: str | None = None
    ) -> None:
        self._define_service(
            name, self._build_service_spec(name, image_ref, profile_text=profile_text))

    def _define_service(self, name: str, spec: ServiceSpec) -> None:
        self.ensure_network()
        self._spawn_driver.define_service(name, spec)
        # What this container is given, by name: the provider keys and
        # tokens in its environment and the secrets mounted into it. Taken
        # from the applied unit itself, so it is what runs, not what was
        # planned.
        self.audit.record(
            "agent.credentials.granted",
            agent=name,
            keys=names(k for k in spec.environment if GRANTABLE_RE.fullmatch(k)),
            key_files=names(
                k for k in spec.environment
                if k.endswith("_FILE") and GRANTABLE_RE.fullmatch(k[: -len("_FILE")])
            ),
            tokens=names(
                k for k in spec.environment
                if k in (CLAUDE_CODE_TOKEN_ENV, "MIRAGEN_INTERNAL_TOKEN")
            ),
            secrets=names(spec.secret_names),
            secret_files=names(spec.secret_files),
            image=spec.image,
        )

    def _compose_remove_service(self, name: str) -> None:
        self._spawn_driver.remove_service(name)

    # -- registry -----------------------------------------------------------

    def list_agents(self) -> list[dict]:
        result = []
        if self.agents_dir.exists():
            for entry in sorted(self.agents_dir.iterdir()):
                if not entry.is_dir():
                    continue
                name = entry.name
                mode = model = ""
                try:
                    data = yaml.safe_load(self._profile_text(name) or "") or {}
                    if isinstance(data, dict):
                        mode = data.get("mode", "")
                        model = (data.get("spec") or {}).get("model", "")
                except Exception:
                    pass
                result.append(
                    {
                        "name": name,
                        "status": self.container_status(name),
                        "mode": mode,
                        "model": model,
                        # Identity comes from this daemon's own state, never
                        # from the agent; addressing is the driver's call —
                        # container-name DNS on miragen-net for Compose, a
                        # different scheme for other substrates.
                        "endpoint": self.advertised_endpoint(name),
                        # started_at / finished_at / exit_code / oom_killed,
                        # each None when unknown.
                        **self.container_lifecycle(name),
                    }
                )
        return result

    def get_agent(self, name: str) -> dict:
        self._require_agent(name)
        return {
            "name": name,
            # The daemon's own copy of the profile it applied, never the
            # agent-writable workspace file (which may be a link to a secret).
            "yaml": self._profile_text(name) or "",
            "status": self.container_status(name),
            "has_tools": self._agent_exists(name, "tools.py"),
            "endpoint": self.advertised_endpoint(name),
            **self.container_lifecycle(name),
        }

    # -- lifecycle ----------------------------------------------------------

    def _agent_count(self) -> int:
        """Number of agent workspaces currently managed by this daemon —
        the same population create_agent() checks for name collisions, used
        here as the concurrency count for the MIRAGEND_MAX_AGENTS cap."""
        if not self.agents_dir.exists():
            return 0
        return sum(1 for entry in self.agents_dir.iterdir() if entry.is_dir())

    def create_agent(
        self,
        name: str,
        yaml_source: str,
        tools_source: str | None = None,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self.check_name(name)
        d = self._agent_dir(name)
        if d.exists():
            raise AgentExists(f"agent '{name}' already exists")

        # Validate before touching the cap/lock: it's pure computation (no
        # effect on _agent_count()), so it belongs outside the critical
        # section — the lock below should cover only the check-then-act pair.
        validated_labels = self._validate_labels(labels or {})
        profile_name = None
        try:
            summary = validate_profile_text(yaml_source, environ=self._environ)
            profile_name = summary.get("name")
        except ValidationFailed:
            raise
        if profile_name != name:
            raise NameMismatch(
                f"profile 'name' field is '{profile_name}' but the agent is being "
                f"created as '{name}' — set 'name: {name}' in the YAML"
            )

        if tools_source is not None and summary.get("agent_type") in PUBLIC_AGENT_TYPES:
            raise PublicAgentRefused(
                f"agent_type: {summary['agent_type']} agents take no tools_source: "
                "custom code runs with whatever access the container has"
            )
        _assert_profile_satisfied_by_tools(summary, tools_source)

        # The contract is judged against the image that will actually run
        # the profile — never against this daemon's own bundled miragen,
        # which is the two-interpreters gap of the motivating failure (#75).
        # The returned reference IS the validated image, carried to the
        # compose service rather than re-resolved.
        spawn_ref = self._validated_spawn_ref(summary["profile_contract"])

        max_agents = int(self._environ.get("MIRAGEND_MAX_AGENTS", DEFAULT_MAX_AGENTS))
        # Check-then-act: reading the count and creating the directory that
        # count is derived from must be atomic, or two concurrent callers can
        # both pass the check before either directory exists (see #61 review).
        with self._agent_creation_lock:
            current = self._agent_count()
            if current >= max_agents:
                raise AgentLimitExceeded(
                    f"agent limit reached ({current}/{max_agents}) — delete an existing "
                    "agent or raise MIRAGEND_MAX_AGENTS before creating another",
                    limit=max_agents,
                    current=current,
                )
            try:
                d.mkdir(parents=True)
                if self.isolated:
                    # The agent runs as its own uid with miragend's gid as a
                    # supplementary group (AgentIsolation.shared_gid).
                    d.chmod(0o770)
            except Exception as exc:
                raise DaemonError(str(exc)) from exc

        try:
            self._agent_write(name, "agent.yaml", yaml_source)
            self._agent_write(
                name, "tools.py",
                tools_source
                if tools_source is not None
                else f"from miragen import register\n\n# Tools for {name}\n"
            )
            self._write_agent_labels(name, validated_labels)
            self._compose_add_service(name, spawn_ref, profile_text=yaml_source)
            try:
                self._compose_up(name)
                self._watch_first_boot(name)
                self._save_last_good(name, yaml_source)
            except AgentBootFailed:
                # The container came up and died: tear it down so the
                # rollback leaves nothing crash-looping behind the error.
                self._teardown_container(name)
                self._compose_remove_service(name)
                raise
            except ContainerOperationFailed:
                self._compose_remove_service(name)
                raise
        except DaemonError:
            shutil.rmtree(d, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(d, ignore_errors=True)
            raise DaemonError(str(exc)) from exc

    def update_agent_config(self, name: str, yaml_source: str) -> dict:
        d = self._require_agent(name)
        if self._last_good(name) is None and not self._agent_exists(name, "agent.yaml"):
            raise AgentNotFound(f"agent '{name}' has no agent.yaml")

        summary = validate_profile_text(yaml_source, environ=self._environ)
        if summary.get("name") != name:
            raise NameMismatch(
                f"profile 'name' field is '{summary.get('name')}' but the agent "
                f"being updated is '{name}' — set 'name: {name}' in the YAML"
            )
        if summary.get("agent_type") in PUBLIC_AGENT_TYPES:
            offending = code_violations(d)
            if offending:
                raise PublicAgentRefused(
                    f"agent '{name}' has code the runtime would load ({offending}); "
                    f"remove its tools before making it agent_type: {summary['agent_type']}"
                )

        # The profile this agent was last successfully given, from the
        # daemon's own copy: agents/<name>/ is mounted rw into the agent, so
        # the on-disk agent.yaml may say anything by now. Agents applied
        # before that copy existed fall back to the file (see rollback).
        original = self._agent_read_or_none(name, "agent.yaml") or ""
        last_good = self._last_good(name)
        previous = last_good if last_good is not None else original

        # Same boundary as create, against the RIGHT image: an update keeps
        # the image pinned in the service, so THAT is what must satisfy the
        # contract. Checking the base tag instead would both reject updates
        # the running image supports and admit updates that crash it (Codex
        # review, PR #76). Falls back to the base image for agents created
        # before service pinning existed.
        running_ref = self._service_image(name)
        apply_ref = running_ref or self._base_image
        self._validated_image(apply_ref, summary["profile_contract"])

        try:
            old_data = yaml.safe_load(previous)
        except Exception:
            old_data = {}
        if not isinstance(old_data, dict):
            old_data = {}
        try:
            new_data = yaml.safe_load(yaml_source)
        except Exception:
            new_data = {}
        if not isinstance(new_data, dict):
            new_data = {}

        # Container environment and secret mounts are fixed at create time —
        # a restart preserves them. So the unit this profile entitles the
        # agent to is compared with the one it ACTUALLY has (the spawn
        # driver's stored definition, outside the agent's reach), and any
        # difference recreates it: a gained claude-code: model, a dropped
        # grant or provider, and also an unchanged profile
        # re-submitted after a daemon upgrade narrowed what it forwards.
        # Comparing two plans recomputed from profile text would miss that
        # last case and leave revoked keys in the running container. The
        # new unit is planned from the submitted text, never re-read from
        # the agent-writable file. A recreate keeps the image the running
        # container validated against (apply_ref), so the digest pin
        # survives.
        previous_spec = self._current_spec(name)
        new_spec = self._build_service_spec(name, apply_ref, profile_text=yaml_source)
        recreate = self._delivered(previous_spec) != self._delivered(new_spec)

        self._agent_write(name, "agent.yaml", yaml_source)
        try:
            if recreate:
                self._define_service(name, new_spec)
                self._compose_up(name)
            else:
                self.restart_agent(name)
            self._watch_first_boot(name)
        except DaemonError as exc:
            self._roll_back_config(
                name, previous, previous_spec, recreate=recreate, image_ref=running_ref)
            raise RestartFailed(
                "new config applied but restart failed — previous config restored: "
                f"{exc}"
            ) from exc
        self._save_last_good(name, yaml_source)

        changed = sorted(
            k for k in (set(old_data) | set(new_data)) if old_data.get(k) != new_data.get(k)
        )
        return {"changed_keys": changed}

    # Every Docker operation below gates on _require_agent first: the daemon
    # may only manage containers whose workspace it owns. Without the gate, a
    # client could drive restart/stop/logs/delete against ANY container on the
    # host whose name fits the agent-name grammar (e.g. 'postgres') — Docker
    # resolves by container name, not by who created the container.

    def start_agent(self, name: str) -> None:
        self._require_agent(name)
        self._compose_up(name)

    def _roll_back_config(
        self,
        name: str,
        previous_text: str,
        previous_spec: ServiceSpec | None,
        *,
        recreate: bool,
        image_ref: str | None,
    ) -> None:
        """Best effort: put the agent back as it was before a failed update.

        The profile written back is the daemon's last-known-good copy (or,
        for an agent applied before that copy existed, the file as it was
        when the update began). The unit is the driver's previous definition,
        re-applied VERBATIM: its environment and secrets are what the agent
        already held, so the rollback never recomputes credentials from
        profile text — text the agent itself may have rewritten through its
        rw /agent mount. Only when the driver cannot report a previous
        definition is the unit recomposed from `previous_text` on the image
        the agent ran (`image_ref`)."""
        self._agent_write(name, "agent.yaml", previous_text)
        try:
            if not recreate:
                self.restart_agent(name)
                return
            if previous_spec is not None:
                self._define_service(name, previous_spec)
            else:
                self._compose_add_service(name, image_ref, profile_text=previous_text)
            self._compose_up(name)
        except DaemonError:
            pass

    def restart_agent(self, name: str) -> None:
        self._require_agent(name)
        try:
            self._spawn_driver.restart(name)
        except SpawnUnitNotFound:
            raise ContainerNotFound(f"container '{name}' not found") from None
        except SpawnOperationFailed as exc:
            raise ContainerOperationFailed(str(exc)) from exc

    def stop_agent(self, name: str) -> None:
        self._require_agent(name)
        try:
            self._spawn_driver.stop(name)
        except SpawnUnitNotFound:
            raise ContainerNotFound(f"container '{name}' not found") from None
        except SpawnOperationFailed as exc:
            raise ContainerOperationFailed(str(exc)) from exc

    def delete_agent(self, name: str) -> None:
        d = self._require_agent(name)
        try:
            self._spawn_driver.teardown(name)
        except SpawnOperationFailed as exc:
            raise ContainerOperationFailed(str(exc)) from exc
        self._compose_remove_service(name)
        self._last_good_path(name).unlink(missing_ok=True)
        if d.exists():
            shutil.rmtree(d)

    def agent_logs(self, name: str, tail: int = 50) -> str:
        self._require_agent(name)
        try:
            return self._spawn_driver.logs(name, tail=tail)
        except SpawnUnitNotFound:
            raise ContainerNotFound(f"container '{name}' not found") from None
        except SpawnOperationFailed as exc:
            raise ContainerOperationFailed(str(exc)) from exc

    # -- tool management ----------------------------------------------------

    def list_tools(self, agent: str) -> list[dict]:
        self._require_agent(agent)
        source = self._agent_read_or_none(agent, "tools.py")
        if source is None:
            return []
        return parse_registered_tools(source)

    def _tools_source(self, agent: str) -> str:
        source = self._agent_read_or_none(agent, "tools.py")
        if source is None:
            raise WorkspaceFileNotFound(f"tools.py not found for agent '{agent}'")
        return source

    def tool_source(self, agent: str, tool_name: str) -> str:
        self._require_agent(agent)
        source = self._tools_source(agent)
        span = find_function_span(source, tool_name)
        if span is None:
            raise ToolNotFound(f"tool '{tool_name}' not found in {agent}/tools.py")
        lines = source.splitlines(keepends=True)
        return "".join(lines[span[0] : span[1]])

    def _public_agent_type(self, agent: str) -> str | None:
        """'external'/'hybrid' when the profile this daemon applied is
        public-facing, else None. The daemon's copy, not the workspace file
        the agent could rewrite to unlock tools. Read as written: the loader
        refuses an interpolated agent_type, so the raw value is the real one."""
        try:
            data = yaml.safe_load(self._profile_text(agent) or "") or {}
            agent_type = data.get("agent_type") if isinstance(data, dict) else None
        except Exception:
            return None
        return agent_type if agent_type in PUBLIC_AGENT_TYPES else None

    def _refuse_code_write_on_public_agent(self, agent: str, rel: str) -> None:
        """write_file/edit_file is a side door around both the tool refusal
        and profile validation: a public agent takes no code file, and its
        agent.yaml changes only through update_agent_config (validated)."""
        agent_type = self._public_agent_type(agent)
        if agent_type is None:
            return
        if rel == "agent.yaml":
            why = "profile changes go through config update, which validates them"
        elif is_code_path(rel):
            why = "a public agent takes no code files"
        else:
            return
        raise PublicAgentRefused(
            f"agent '{agent}' is agent_type: {agent_type}; refusing to write '{rel}' ({why})"
        )

    def _refuse_tools_on_public_agent(self, agent: str) -> None:
        """Live tool injection is custom code; a public-facing agent takes
        none."""
        agent_type = self._public_agent_type(agent)
        if agent_type is not None:
            raise PublicAgentRefused(
                f"agent '{agent}' is agent_type: {agent_type}; it takes no "
                "local tools (custom code runs with whatever access the "
                "container has)"
            )

    def _update_agent_tools_list(self, agent: str, *, add: str | None = None,
                                 remove: str | None = None) -> None:
        text = self._agent_read_or_none(agent, "agent.yaml")
        if text is None:
            return
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            return
        tools_list: list = data.get("tools", []) or []
        if add is not None and add not in tools_list:
            tools_list.append(add)
        elif remove is not None and remove in tools_list:
            tools_list.remove(remove)
        else:
            return
        data["tools"] = tools_list
        self._agent_write(agent, "agent.yaml", yaml.dump(
            data, default_flow_style=False, allow_unicode=True, sort_keys=False))

    def register_tool(self, agent: str, tool_name: str, source: str) -> None:
        self._require_agent(agent)
        self._refuse_tools_on_public_agent(agent)
        original_tools = self._tools_source(agent)

        try:
            ast.parse(source)
        except SyntaxError as exc:
            raise ToolSourceInvalid(f"source is not valid Python: {exc}") from exc
        parsed = parse_registered_tools(source)
        if not any(t["name"] == tool_name for t in parsed):
            found = [t["name"] for t in parsed] or "none"
            raise ToolSourceInvalid(
                "source does not define a @register-decorated async function "
                f"registered as '{tool_name}' (found: {found})"
            )

        original_yaml = self._agent_read_or_none(agent, "agent.yaml")

        def restore() -> None:
            self._agent_write(agent, "tools.py", original_tools)
            if original_yaml is not None:
                self._agent_write(agent, "agent.yaml", original_yaml)

        try:
            self._agent_write(
                agent, "tools.py", original_tools.rstrip("\n") + "\n\n" + source.strip() + "\n")
            self._update_agent_tools_list(agent, add=tool_name)
            self.restart_agent(agent)
        except DaemonError as exc:
            restore()
            raise RestartFailed(
                f"tool written but restart failed (rolled back): {exc}"
            ) from exc
        except Exception as exc:
            restore()
            raise DaemonError(str(exc)) from exc

    def edit_tool(self, agent: str, tool_name: str, old_str: str, new_str: str) -> None:
        self._require_agent(agent)
        self._refuse_tools_on_public_agent(agent)
        source = self._tools_source(agent)
        span = find_function_span(source, tool_name)
        if span is None:
            raise ToolNotFound(f"tool '{tool_name}' not found")

        lines = source.splitlines(keepends=True)
        before = "".join(lines[: span[0]])
        target = "".join(lines[span[0] : span[1]])
        after = "".join(lines[span[1] :])

        count = target.count(old_str)
        if count == 0:
            raise EditConflict(
                f"old_str not found within tool '{tool_name}'", occurrences=0
            )
        if count > 1:
            raise EditConflict(
                f"old_str appears {count} times within tool '{tool_name}' — must be unique",
                occurrences=count,
            )
        self._agent_write(agent, "tools.py", before + target.replace(old_str, new_str, 1) + after)
        self.restart_agent(agent)

    def delete_tool(self, agent: str, tool_name: str) -> None:
        self._require_agent(agent)
        source = self._tools_source(agent)
        span = find_function_span(source, tool_name)
        if span is None:
            raise ToolNotFound(f"tool '{tool_name}' not found")

        lines = source.splitlines(keepends=True)
        self._agent_write(agent, "tools.py", "".join(lines[: span[0]] + lines[span[1] :]))
        self._update_agent_tools_list(agent, remove=tool_name)
        self.restart_agent(agent)

    # -- workspace files ----------------------------------------------------

    def read_file(self, agent: str, path: str) -> str:
        self._require_agent(agent)
        rel = self._safe_rel(path)
        try:
            return self._agent_read(agent, rel)
        except (FileNotFoundError, NotADirectoryError):
            raise WorkspaceFileNotFound(f"file not found: {path}") from None

    def write_file(self, agent: str, path: str, content: str) -> None:
        self._require_agent(agent)
        rel = self._safe_rel(path)
        self._refuse_code_write_on_public_agent(agent, rel)
        self._agent_write(agent, rel, content)

    def edit_file(self, agent: str, path: str, old_str: str, new_str: str) -> None:
        self._require_agent(agent)
        rel = self._safe_rel(path)
        self._refuse_code_write_on_public_agent(agent, rel)
        try:
            content = self._agent_read(agent, rel)
        except (FileNotFoundError, NotADirectoryError):
            raise WorkspaceFileNotFound(f"file not found: {path}") from None
        count = content.count(old_str)
        if count == 0:
            raise EditConflict("old_str not found", occurrences=0)
        if count > 1:
            raise EditConflict(
                f"old_str appears {count} times — must be unique", occurrences=count
            )
        self._agent_write(agent, rel, content.replace(old_str, new_str, 1))

    # -- export / import ----------------------------------------------------

    def export_agent(self, agent: str, *, now: datetime | None = None) -> dict:
        d = self._require_agent(agent)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
        archive_path = self.exports_dir / f"{agent}-{timestamp}.tar.gz"
        # It gets its name when it has been checked, also if this process is killed.
        unchecked = self.exports_dir / f".{agent}-{uuid4().hex}{UNCHECKED}"
        try:
            written = self._write_archive(agent, d, unchecked)
            unchecked.replace(archive_path)
        finally:
            unchecked.unlink(missing_ok=True)
        return {"agent": agent, "archive_path": str(archive_path), **written}

    def _write_archive(self, agent: str, d: Path, archive_path: Path) -> dict:
        included: list[str] = []
        skipped: list[dict] = []
        members: list[tuple[Path, str]] = []
        away = self._moved_away(agent)
        if (d / MIGRATION_DIR / "records").exists():  # without: only lock files
            skipped.append({"path": MIGRATION_DIR, "reason": "only the records of instances that "
                            "have moved away are exported, so that a copy does not run them"})
        for root, dirs, files in os.walk(d):
            dirs[:] = [sub for sub in dirs if sub not in EXPORT_EXCLUDE_DIRS
                       and Path(root, sub) != d / MIGRATION_DIR]
            for fname in files:
                fp = Path(root) / fname
                rel = fp.relative_to(d)
                if fname in EXPORT_EXCLUDE_FILES:
                    skipped.append({"path": str(rel), "reason": "excluded (run history)"})
                    continue
                if fp.is_symlink():
                    skipped.append({"path": str(rel), "reason": "symlink not exported"})
                    continue
                st = fp.stat()
                if st.st_nlink > 1:
                    # A hard link may name a file outside the workspace (the
                    # agent can create one); its contents are not the agent's.
                    skipped.append({"path": str(rel), "reason": "hard link not exported"})
                    continue
                size = st.st_size
                if size > MAX_EXPORT_FILE_BYTES:
                    skipped.append(
                        {"path": str(rel), "reason": f"exceeds 10 MB cap ({size} bytes)"}
                    )
                    continue
                members.append((fp, f"{agent}/{rel.as_posix()}"))

        # The name is also in the file, where some tools show it.
        with open(archive_path, "wb") as file, tarfile.open(f"{agent}.tar.gz", "w:gz", fileobj=file) as tar:
            for fp, arcname in members:
                # Opened again through safe_fs, on the fd that is archived:
                # a file swapped for a link (or hard-linked) after the walk
                # above is skipped, never followed.
                rel = arcname[len(agent) + 1 :]
                try:
                    fd = safe_fs.open_regular(d, rel)
                except (OSError, safe_fs.UnsafeAgentPath):
                    skipped.append({"path": rel, "reason": "changed or not a plain file"})
                    continue
                with os.fdopen(fd, "rb") as handle:
                    st = os.fstat(handle.fileno())
                    if st.st_size > MAX_EXPORT_FILE_BYTES:
                        skipped.append({"path": rel, "reason": "grew past the 10 MB cap"})
                        continue
                    info = tarfile.TarInfo(arcname)
                    info.size = st.st_size
                    info.mtime = int(st.st_mtime)
                    info.mode = st.st_mode & 0o644
                    tar.addfile(info, handle)
                included.append(rel)
            for instance, record in away.items():
                rel = f"{MIGRATION_DIR}/records/{instance}.json"
                info = tarfile.TarInfo(f"{agent}/{rel}")
                info.size = len(record)
                tar.addfile(info, io.BytesIO(record))
                included.append(rel)

        if self._moved_away(agent) != away:
            raise InstanceMoving("an instance has moved while the archive was made; try again")

        size_bytes = archive_path.stat().st_size
        if size_bytes > MAX_ARCHIVE_BYTES:
            raise ArchiveTooLarge(
                f"export archive would be {size_bytes} bytes, over the 50 MB cap"
            )

        return {
            "included": sorted(included),
            "skipped": skipped,
            "size_bytes": size_bytes,
        }

    def _moved_away(self, agent: str) -> dict[str, bytes]:
        """The records that a copy of the agent needs. Refuses while an instance moves."""
        try:
            return records_for_a_copy(AgentVolume(self._agent_dir(agent)))
        except CannotCarry as exc:
            raise InstanceMoving(f"agent '{agent}' cannot be exported now: {exc}") from exc

    def import_agent(self, name: str, archive_path: str, *, start: bool = True) -> None:
        self.check_name(name)
        d = self._agent_dir(name)
        if d.exists():
            raise AgentExists(f"agent '{name}' already exists")

        max_agents = int(self._environ.get("MIRAGEND_MAX_AGENTS", DEFAULT_MAX_AGENTS))

        # Optimistic, lock-free cap check, as early as possible — before the
        # uploaded archive is even opened. Extraction below is real work
        # (opening a gzip tar, walking and writing out every member up to
        # MAX_ARCHIVE_BYTES) that's entirely wasted when the daemon is
        # already at/over MIRAGEND_MAX_AGENTS, since the authoritative check
        # further down is guaranteed to reject it anyway. This check reads
        # _agent_count() with no lock, so it's inherently racy (a concurrent
        # import/create can land between this read and the real check) —
        # it exists purely to short-circuit the common case, not to replace
        # the race-safe check-then-act guard inside _agent_creation_lock
        # right before the commit (shutil.move) below.
        current = self._agent_count()
        if current >= max_agents:
            raise AgentLimitExceeded(
                f"agent limit reached ({current}/{max_agents}) — delete an "
                "existing agent or raise MIRAGEND_MAX_AGENTS before "
                "importing another",
                limit=max_agents,
                current=current,
            )

        full = self._safe_export_path(archive_path)
        if not full.exists():
            raise ArchiveNotFound(f"archive not found: {archive_path}")
        if full.name.endswith(UNCHECKED):
            raise ArchiveInvalid(f"'{archive_path}' is of an export that did not end; export the agent again")

        staging = None
        created_dir = False
        added_service = False
        started = False
        try:
            self.exports_dir.mkdir(parents=True, exist_ok=True)
            staging = Path(
                tempfile.mkdtemp(dir=self.exports_dir, prefix=f".import-{name}-")
            )
            try:
                # filter="data" (Python 3.12+) is the stdlib mitigation for
                # exactly this rule's vulnerability class: it rejects absolute
                # paths, ".." traversal, links, and device files. The archive
                # path itself is already confined to exports/ by
                # _safe_export_path above.
                with tarfile.open(full, "r:gz") as tar:  # nosemgrep: trailofbits.python.tarfile-extractall-traversal.tarfile-extractall-traversal
                    tar.extractall(path=staging, filter="data")
            except (tarfile.TarError, ValueError, OSError) as exc:
                raise ArchiveInvalid(
                    f"could not safely extract '{archive_path}': {exc}"
                ) from exc

            entries = list(staging.iterdir())
            top_dirs = [p for p in entries if p.is_dir()]
            src_root = top_dirs[0] if len(entries) == 1 and len(top_dirs) == 1 else staging

            yaml_src = src_root / "agent.yaml"
            if not yaml_src.exists():
                raise ArchiveInvalid(
                    "archive has no agent.yaml at its root — it does not look like "
                    "a miragen export tarball"
                )

            original_text = yaml_src.read_text()
            rewritten, n = re.subn(
                r"(?m)^name:.*$", f"name: {name}", original_text, count=1
            )
            if n == 0:
                rewritten = f"name: {name}\n" + original_text
            yaml_src.write_text(rewritten)

            summary = validate_profile_text(rewritten, environ=self._environ)
            if summary.get("agent_type") in PUBLIC_AGENT_TYPES:
                offending = code_violations(src_root)
                if offending:
                    raise PublicAgentRefused(
                        f"archive profile is agent_type: {summary['agent_type']} but "
                        f"carries code the runtime would load: {offending}"
                    )

            try:
                check_copied(src_root / Path(MIGRATION_DIR).parent)
            except CannotCarry as exc:
                raise ArchiveInvalid(f"'{archive_path}' cannot be imported: {exc}") from exc

            # An import is a create by another door: the archive's profile
            # meets the same contract gate, or it lands as the crash loop
            # #75 exists to prevent (Codex review, PR #76).
            spawn_ref = self._validated_spawn_ref(summary["profile_contract"])

            d.parent.mkdir(parents=True, exist_ok=True)
            # Everything above operates on `staging`, not agents_dir, so it
            # doesn't affect _agent_count() and doesn't need the lock. The
            # move is the commit step — pair it tightly with the cap check
            # so two concurrent imports can't both pass the check before
            # either agent directory actually exists (see #61 review).
            with self._agent_creation_lock:
                current = self._agent_count()
                if current >= max_agents:
                    raise AgentLimitExceeded(
                        f"agent limit reached ({current}/{max_agents}) — delete an "
                        "existing agent or raise MIRAGEND_MAX_AGENTS before "
                        "importing another",
                        limit=max_agents,
                        current=current,
                    )
                shutil.move(str(src_root), str(d))
                created_dir = True

            imported_text = self._agent_read(name, "agent.yaml")
            self._compose_add_service(name, spawn_ref, profile_text=imported_text)
            added_service = True

            if start:
                self._compose_up(name)
                started = True
                self._watch_first_boot(name)
            self._save_last_good(name, imported_text)
        except DaemonError:
            if started:
                self._teardown_container(name)
            if added_service:
                self._compose_remove_service(name)
            if created_dir:
                shutil.rmtree(d, ignore_errors=True)
            raise
        except Exception as exc:
            if started:
                self._teardown_container(name)
            if added_service:
                self._compose_remove_service(name)
            if created_dir:
                shutil.rmtree(d, ignore_errors=True)
            raise DaemonError(str(exc)) from exc
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)


def agent_networks(environ: Mapping[str, str]) -> tuple[str, ...]:
    """MIRAGEND_AGENT_NETWORKS, parsed: names in order, de-duplicated."""
    raw = environ.get(AGENT_NETWORKS_ENV, "") or ""
    seen: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if name and name not in seen:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
                raise ValueError(f"{AGENT_NETWORKS_ENV}: invalid network name {name!r}")
            seen.append(name)
    return tuple(seen) or (DEFAULT_AGENT_NETWORK,)


def endpoint_template(environ: Mapping[str, str]) -> str | None:
    """MIRAGEND_AGENT_ENDPOINT_TEMPLATE, checked: an http(s) URL with one
    `{name}` and nothing else to format."""
    raw = (environ.get(AGENT_ENDPOINT_TEMPLATE_ENV) or "").strip()
    if not raw:
        return None
    if not re.match(r"^https?://[^/\s{}]+", raw):
        raise ValueError(f"{AGENT_ENDPOINT_TEMPLATE_ENV} must be an http(s) URL")
    if raw.count("{name}") != 1 or raw.replace("{name}", "").count("{") or raw.replace(
        "{name}", ""
    ).count("}"):
        raise ValueError(f"{AGENT_ENDPOINT_TEMPLATE_ENV} must contain exactly one {{name}}")
    return raw.rstrip("/")


def derive_agent_token(master: str, name: str) -> str:
    """An isolated agent's own MIRAGEN_INTERNAL_TOKEN: HMAC-SHA256(master,
    "miragen-agent-token/v1\\0" + name), hex. MiraRun derives the same value
    from its lanes agent token (mirarun adapters/miragen/routing.py); a
    golden vector in both test suites keeps the two in step."""
    return hmac.new(master.encode("utf-8"), AGENT_TOKEN_CONTEXT + name.encode("utf-8"),
                    hashlib.sha256).hexdigest()


def isolated_agents(environ: Mapping[str, str]) -> bool:
    raw = (environ.get(ISOLATED_AGENTS_ENV) or "").strip().lower()
    if raw in ("", "off", "0", "false", "no"):
        return False
    if raw in ("on", "1", "true", "yes"):
        return True
    raise ValueError(f"{ISOLATED_AGENTS_ENV} must be on or off")


def agent_isolation(environ: Mapping[str, str]) -> AgentIsolation | None:
    if not isolated_agents(environ):
        return None
    peers = []
    for entry in (environ.get(AGENT_NETWORK_PEERS_ENV) or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        container, _, aliases = entry.partition("=")
        alias_list = tuple(a for a in aliases.split("+") if a)
        for value in (container, *alias_list):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
                raise ValueError(f"{AGENT_NETWORK_PEERS_ENV}: invalid entry {entry!r}")
        peers.append((container, alias_list))
    if not peers:
        raise ValueError(
            f"{ISOLATED_AGENTS_ENV}=on needs {AGENT_NETWORK_PEERS_ENV}: without a peer "
            "nothing can reach an isolated agent")
    tmpfs_raw = (environ.get(AGENT_TMPFS_ENV) or "").strip()
    tmpfs = tuple(t.strip() for t in tmpfs_raw.split(";") if t.strip()) or DEFAULT_TMPFS
    return AgentIsolation(
        peers=tuple(peers),
        pids_limit=int(environ.get(AGENT_PIDS_LIMIT_ENV) or 512),
        tmpfs=tmpfs,
        shared_gid=os.getgid(),
    )


def check_isolated_tokens(daemon_token: str, master: str) -> None:
    """An isolated daemon (the agents host) must have both tokens, and they
    must differ: an empty MIRAGEND_TOKEN leaves the lifecycle API open on
    the WireGuard address, an empty master leaves every agent's API open,
    and equal ones make the agents' master the daemon's credential."""
    if not daemon_token:
        raise SystemExit(f"{ISOLATED_AGENTS_ENV}=on needs MIRAGEND_TOKEN")
    if not master:
        raise SystemExit(f"{ISOLATED_AGENTS_ENV}=on needs MIRAGEN_INTERNAL_TOKEN")
    if hmac.compare_digest(daemon_token, master):
        raise SystemExit("MIRAGEND_TOKEN and MIRAGEN_INTERNAL_TOKEN must differ")


def _as_secret_files(env: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Move credential values out of the environment: NAME=value becomes
    NAME_FILE=<SECRET_FILES_DIR>/<name> plus a file with the value."""
    out: dict[str, str] = {}
    files: dict[str, str] = {}
    for key, value in env.items():
        if key in SECRET_ENV_NAMES or GRANTABLE_RE.fullmatch(key) or (
            key.endswith(SECRET_ENV_SUFFIXES) and not key.endswith("_FILE")
        ):
            files[key] = value
            out[f"{key}_FILE"] = f"{SECRET_FILES_DIR}/{key.lower()}"
        else:
            out[key] = value
    return out, files
