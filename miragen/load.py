from __future__ import annotations

import copy
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic_ai.capabilities import (
    AbstractCapability,
    Thinking,
    WebSearch,
    WebFetch,
    ImageGeneration,
    MCP,
)
from pydantic_ai.mcp import MCPToolset

from miragen.agent_type import (
    allowed_hosts_from_env,
    allowed_providers_from_env,
    check_agent_type,
)
from miragen.edf import canonical_sha256
from miragen.models import AgentProfile
from miragen.peer import build_peer_capability
from miragen.voice import load_speak_guidance

logger = logging.getLogger(__name__)


# ── Capability registry ──────────────────────────────────────────────────────
#
# Maps capability name strings from YAML → instantiated PydanticAI capability.
# register_capability extends this dict when you add new built-in or custom capabilities.
#
# Two forms in YAML:
#   - WebSearch              (string)  → registry["WebSearch"]({})
#   - Thinking:              (dict)    → registry["Thinking"]({"effort": "low"})
#       effort: low

_CAPABILITY_REGISTRY: dict[str, Any] = {
    "WebSearch":       lambda cfg: WebSearch(),
    "WebFetch":        lambda cfg: WebFetch(local=cfg.get("local", True)),
    "Thinking":        lambda cfg: Thinking(effort=cfg.get("effort", "medium")),
    "ImageGeneration": lambda cfg: ImageGeneration(
                           fallback_model=cfg.get("fallback_model")
                       ),
    "MCP":             lambda cfg: _build_mcp(cfg),
    "Peer":            lambda cfg: build_peer_capability(cfg),
}


# Config keys the MCP capability accepts from a profile.
#
# Declared explicitly because the registry entries above pick keys by name: a
# key nobody names is dropped without a word. That is precisely how
# `allowed_tools` and `defer_loading` stayed unreachable from a profile even
# though PydanticAI has accepted both all along — no error, no warning, just a
# capability quietly built without them (issue #70). Naming the accepted set
# means the next key to go missing fails loudly instead.
_MCP_CONFIG_KEYS = frozenset(
    {"url", "name", "allowed_tools", "defer_loading", "authorization_token"}
)
# Keys only the tool gateway (non-PydanticAI harnesses) understands.
_GATEWAY_ONLY_MCP_KEYS = frozenset({"oauth", "bridge_session", "optional"})


def _mcp_credential(value: str | None) -> tuple[str | None, str | None]:
    """An MCP server's credential as (what a provider takes, the Authorization
    header miragen sends itself). A provider takes the bare token and adds
    ``Bearer``. The value may be written either way; one with another scheme
    ("Basic …") is passed on unchanged. Errors never quote the value."""
    value = (value or "").strip()
    if not value:
        return None, None
    if not re.fullmatch(r"[\x20-\x7e]+", value) or value.lower() == "bearer":
        raise ValueError(
            "An MCP credential (bearer_token_env) is not a usable Authorization value: it "
            "has no token, or contains a line break, control or non-ASCII character"
        )
    scheme, _, rest = value.partition(" ")
    if not rest:
        return value, f"Bearer {value}"
    if scheme.lower() == "bearer":
        return rest.strip(), f"Bearer {rest.strip()}"
    return value, value


def _build_mcp(cfg: dict) -> Any:
    """Build the MCP capability, passing through per-agent tool scoping.

    `allowed_tools` restricts which of the server's tools this agent may call,
    and is what makes one shared, domain-scoped MCP server usable by several
    agents with different grants. It is enforced client-side, in the agent
    process: it shapes what the model is offered, and is NOT an authorization
    boundary. Anything that must hold against a determined caller belongs in
    the MCP server's own auth.

    `defer_loading` hides the server's tools from the model until it discovers
    them through tool search, so an agent attached to several servers does not
    pay every schema's context cost on every request.
    """
    gateway_only = sorted(set(cfg) & _GATEWAY_ONLY_MCP_KEYS)
    if gateway_only:
        raise ValueError(
            f"MCP capability key(s) {gateway_only} are served by the tool gateway, i.e. on "
            "harness models such as grok-build:<model> or claude-code:<model>, not on "
            "pydantic-ai models."
        )
    unknown = sorted(set(cfg) - _MCP_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown MCP capability config key(s): {unknown}. "
            f"Accepted: {sorted(_MCP_CONFIG_KEYS)} — plus 'bearer_token_env', "
            "which resolve_capabilities turns into 'authorization_token' before "
            "reaching here."
        )

    allowed = cfg.get("allowed_tools")
    if allowed is not None and (
        not isinstance(allowed, list) or not all(isinstance(t, str) for t in allowed)
    ):
        raise ValueError(
            f"MCP 'allowed_tools' must be a list of tool-name strings, got: {allowed!r}"
        )

    defer = cfg.get("defer_loading", False)
    if not isinstance(defer, bool):
        raise ValueError(f"MCP 'defer_loading' must be true or false, got: {defer!r}")

    token, header = _mcp_credential(cfg.get("authorization_token"))
    # PydanticAI opens its own connection to the server on every run, also when
    # the provider makes the calls, and would send the bare token there.
    local = MCPToolset(
        cfg["url"], headers={"Authorization": header}, include_instructions=True,
    ) if header else None

    return MCP(
        url=cfg["url"],
        id=cfg.get("name"),
        native=True,
        local=local,
        authorization_token=token,
        allowed_tools=allowed,
        defer_loading=defer,
    )


def register_capability(name: str) -> Callable[[Callable[[dict], Any]], Callable[[dict], Any]]:
    """
    Register a custom capability factory in the capability registry.

    Usage:
        @register_capability("MyMemory")
        def _(cfg):
            return MyMemoryCapability(cfg.get("size", 1000))
    """
    def decorator(factory: Callable[[dict], Any]) -> Callable[[dict], Any]:
        _CAPABILITY_REGISTRY[name] = factory
        return factory
    return decorator


def resolve_capabilities(
    raw: list[str | dict],
    *,
    secret_env: dict[str, str] | None = None,
) -> list[AbstractCapability[Any]]:
    """
    Turn the raw YAML capability list into instantiated PydanticAI capability objects.

    Accepts both forms:
        - "WebSearch"                      → WebSearch()
        - {"Thinking": {"effort": "high"}} → Thinking(effort="high")

    A capability config may name a credential indirectly with
    `bearer_token_env` rather than carrying the secret in the profile. It is
    resolved here into `authorization_token`, checking `secret_env` (this
    run's ephemeral values) before the deployment-level environment — the
    same precedence the executor adapters use for their own
    `bearer_token_env` lookup, so a run-scoped credential wins over the
    static one and a profile with neither still loads.
    """
    resolved = []

    for entry in raw:
        if isinstance(entry, str):
            name, cfg = entry, {}
        elif isinstance(entry, dict):
            if len(entry) != 1:
                raise ValueError(
                    f"Capability dict must have exactly one key (the capability name), got keys: {[str(k) for k in entry]}"
                )
            name, cfg = next(iter(entry.items()))
            cfg = cfg or {}
        else:
            raise ValueError(f"Unexpected capability format: a {type(entry).__name__}, not a name or a mapping")

        if name not in _CAPABILITY_REGISTRY:
            raise ValueError(
                f"Unknown capability '{name}'. "
                f"Built-in capabilities: {sorted(_CAPABILITY_REGISTRY)}. "
                f"For custom capabilities, use @register_capability('{name}') in your "
                f"tools.py — it must be imported before the agent profile is loaded."
            )

        if "bearer_token_env" in cfg:
            cfg = {k: v for k, v in cfg.items() if k != "bearer_token_env"}
            env_name = entry[name]["bearer_token_env"]
            token = (secret_env or {}).get(env_name) or os.environ.get(env_name)
            if token:
                cfg["authorization_token"] = token

        resolved.append(_CAPABILITY_REGISTRY[name](cfg))

    return resolved


# ── Environment interpolation ────────────────────────────────────────────────
#
# ${VAR} and ${VAR:-default} — the two POSIX forms people expect, nothing else.
# $${VAR} escapes to a literal "${VAR}". Applied to string values only,
# recursively through the whole document (dict values, list items — never
# dict keys), between YAML parse and Pydantic validation.

_ENV_RE = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def holds_reference(value: Any) -> bool:
    """Does it, or anything in it, take a value from the environment?"""
    if isinstance(value, dict):
        return any(map(holds_reference, value.values()))
    if isinstance(value, list):
        return any(map(holds_reference, value))
    return isinstance(value, str) and any(m.group(1) for m in _ENV_RE.finditer(value))


def interpolate_env(
    value: Any, path: str = "", *, environ: Mapping[str, str] | None = None
) -> Any:
    """Recursively substitute ${VAR}/${VAR:-default} in string values.

    `environ`: the variables to resolve against (None = this process's
    os.environ). miragend passes the environment the agent's container will
    actually see, which is not its own."""
    env = os.environ if environ is None else environ
    if isinstance(value, dict):
        return {
            key: interpolate_env(v, f"{path}.{key}" if path else str(key), environ=env)
            for key, v in value.items()
        }
    if isinstance(value, list):
        return [interpolate_env(v, f"{path}[{i}]", environ=env) for i, v in enumerate(value)]
    if isinstance(value, str):
        def _sub(m: re.Match[str]) -> str:
            if m.group(0) == "$${":
                return "${"
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise ValueError(
                f"profile references undefined environment variable '{name}' "
                f"(at {path}); set it or use ${{{name}:-default}}"
            )
        return _ENV_RE.sub(_sub, value)
    return value


# ── Loader ───────────────────────────────────────────────────────────────────

def _for_json(value: Any) -> Any:
    """YAML has dates, sets and keys that are not text; JSON does not."""
    if isinstance(value, dict):
        return {str(key): _for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_for_json(item) for item in value]
    if isinstance(value, set):
        # Its order is another one in every process.
        return sorted(map(str, value))
    if value is None or isinstance(value, (str, int, float)):
        return value
    return str(value)


def _written_sha256(written: dict, profile: AgentProfile, path: Path) -> str | None:
    """Hash of the profile as its author wrote it, apart from comments and the
    order of keys. ${VAR} is not filled in: a secret is not in the hash, and a
    new one doesn't make it another profile.

    An instructions file counts by its text, under the key that names the file:
    the same text inline is another profile, because ${VAR} is filled in there.

    None, with a line in the log, when it can't be made: the hash says which
    profile it is, and never stops one from loading."""
    counted, document = dict(written), {}
    where = "voice.instructions_file"
    try:
        if profile.voice is not None and profile.voice.instructions_file:
            text = load_speak_guidance(profile.voice, str(path))
            counted["voice"] = {**written["voice"], "instructions_file": text}
        if profile.spec is not None and written["spec"].get("instructions_file"):
            text = profile.spec.instructions
            counted["spec"] = {**written["spec"], "instructions_file": text}
        for where, value in counted.items():
            document[where] = _for_json(value)
            canonical_sha256(document[where])  # fails here, where the field is known
        return canonical_sha256(document)
    except Exception as exc:  # noqa: BLE001 — see above
        # Without its text, which can hold what a ${VAR} was filled in with.
        logger.warning("Agent '%s': no hash of this profile (%s in %s)", profile.name,
                       type(exc.__cause__ or exc).__name__, where)
        return None


def _resolve_instructions_file(raw: dict, profile_path: Path) -> None:
    """spec.instructions_file → spec.instructions (the file's text): the
    loaded profile carries the text, exactly as if it had been inline."""
    spec = raw.get("spec")
    if not isinstance(spec, dict) or not spec.get("instructions_file"):
        return
    if spec.get("instructions"):
        raise ValueError("set spec.instructions or spec.instructions_file, not both")
    file = Path(spec["instructions_file"])
    if not file.is_absolute():
        file = profile_path.resolve().parent / file
    try:
        text = file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"spec.instructions_file {file} is not readable: {exc}") from exc
    if not text:
        raise ValueError(f"spec.instructions_file {file} is empty")
    spec["instructions"] = text
    del spec["instructions_file"]


def profile_document(path: str | Path) -> dict[str, Any]:
    """The profile as written: `${VAR}` references are not filled in, so it holds
    their names and not their values. An instructions file's text is in place. To know
    what a process runs, read it when the process starts: the file may change later."""
    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Agent profile must be a YAML mapping, got: {type(document).__name__}")
    _resolve_instructions_file(document, path)
    return document


def load_profile(
    path: str | Path,
    *,
    allowed_providers: Iterable[str] | str | None = None,
    allowed_hosts: Iterable[str] | str | None = None,
    environ: Mapping[str, str] | None = None,
    source: str | None = None,
    builtin_plugins_only: bool = False,
) -> AgentProfile:
    """
    Load and validate an agent profile YAML file.

    Returns a fully validated AgentProfile. Raises on any schema violation
    or unknown capability.

    `allowed_providers`: the deployment's provider list for `agent_type:
    external | hybrid` profiles (miragen.agent_type). None reads
    MIRAGEN_EXTERNAL_ALLOWED_PROVIDERS from the process environment.
    `allowed_hosts`: likewise, MIRAGEN_EXTERNAL_ALLOWED_HOSTS — the hosts such
    a profile's MCP servers and http voice endpoint may live on.
    `environ`: what ${VAR} references resolve against (None = os.environ).
    `source`: the profile text to load instead of reading `path`; `path`
    still anchors a relative `spec.instructions_file`.
    `builtin_plugins_only`: leave a native: profile's installed plugins
    unchecked, for a caller that does not run in the agent's image (miragend).
    """
    path = Path(path)

    if source is not None:
        raw = yaml.safe_load(source)
    else:
        if not path.exists():
            raise FileNotFoundError(f"Agent profile not found: {path}")
        with path.open() as f:
            raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Agent profile must be a YAML mapping, got: {type(raw).__name__}")

    # Kept as written: an interpolated model is only visible before expansion.
    uninterpolated = copy.deepcopy(raw)
    # Pinned skill text is never interpolated: ${VAR} in a skill must not pull
    # this process's environment (credentials) into a prompt.
    spec_raw = raw.get("spec")
    pinned_skills = (
        spec_raw.pop("skills") if isinstance(spec_raw, dict) and "skills" in spec_raw else None
    )
    raw = interpolate_env(raw, environ=environ)
    if pinned_skills is not None:
        raw["spec"]["skills"] = pinned_skills
    _resolve_instructions_file(raw, path)

    # Validate + coerce via Pydantic
    profile = AgentProfile.model_validate(raw)
    if profile.spec is not None and profile.spec.native is not None:
        native = profile.spec.native
        native._written = uninterpolated["spec"]["native"].get("plugins") or {}
        native._from_env = {
            name: sorted(key for key, value in given.items() if holds_reference(value))
            for name, given in native._written.items() if isinstance(given, dict)}
    profile._canonical_sha256 = _written_sha256(uninterpolated, profile, path)

    # Eagerly resolve capabilities so we catch unknown names at load time
    # rather than at agent construction time (model tier only — executor
    # profiles carry no capability list; the executor's tools are its own)
    from miragen.harness import PYDANTIC_AI, check_profile, profile_harness

    # PydanticAI capabilities are resolved eagerly to catch unknown names at
    # load time; a gateway harness validates its capabilities when it builds.
    if profile.spec is not None and profile.spec.capabilities \
            and profile_harness(profile) == PYDANTIC_AI:
        resolve_capabilities(profile.spec.capabilities)

    if profile.spec is not None and profile.spec.skills \
            and profile_harness(profile) not in (PYDANTIC_AI, "claude-code"):
        raise ValueError(
            "spec.skills is delivered on the pydantic-ai and claude-code harnesses only; "
            f"{profile_harness(profile)} would run without them")

    if profile.approval_delivery == "async" and (
            profile.spec is None or profile_harness(profile) == PYDANTIC_AI):
        raise ValueError(
            "approval_delivery: async works on tool-gateway harnesses (grok-build:, "
            "claude-code:, codex: models) only: there miragen answers the tool call itself "
            "and can run it later; a PydanticAI or executor-tier call can't be deferred")

    if allowed_providers is None:
        allowed_providers = allowed_providers_from_env()
    if allowed_hosts is None:
        allowed_hosts = allowed_hosts_from_env()
    check_agent_type(profile, allowed_providers, allowed_hosts=allowed_hosts,
                     uninterpolated=uninterpolated)

    check_profile(profile, path.resolve().parent, builtin_plugins_only=builtin_plugins_only)
    return profile
