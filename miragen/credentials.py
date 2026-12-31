"""Which credentials an agent profile is entitled to (per-profile grants).

miragend holds the deployment's provider keys as ``NAME_API_KEY`` env vars
or as Docker secrets named by ``NAME_API_KEY_FILE``. It used to hand every
one of them to every agent it spawned, so an agent that needed one provider
could read (and spend, or leak) all of them. An agent now receives only:

- **Implied keys** — what the profile itself already says it uses:
  - the provider key of every pydantic-ai model it names (``spec.model``,
    ``memory.extraction.model`` / ``memory.recall.model``, an
    ``ImageGeneration`` ``fallback_model``): ``openai:...`` (or a bare
    ``gpt-4o`` pydantic-ai still resolves) -> ``OPENAI_API_KEY``,
    ``gateway/...`` -> the gateway key. Subscription harness models
    (``claude-code:``, ``codex:``, ``grok-build:``) imply no key — they run
    on the subscription. A ``claude-code:`` agent still gets
    ``ANTHROPIC_API_KEY`` when something else in the profile implies it (an
    ``anthropic:`` memory model, a reference, a ``*_env`` field): Claude Code
    itself never sees it, because the harness starts the CLI with an
    allowlisted environment (harness/claude_code.py ``ENV_ALLOWLIST``) and the
    headless ``claude -p`` memory models scrub it (memory/claude_code.py
    ``SCRUBBED_ENV``), so a stray metered key cannot outrank the subscription;
  - any ``*_env`` field naming a key (``voice.api_key_env``, which
    defaults to ``OPENAI_API_KEY`` for ``provider: openai``;
    ``bearer_token_env`` …) and any ``${..._API_KEY}`` reference in the
    profile text — the loader inside the container fails on an undefined
    reference, so a referenced key that was withheld would crash-loop it.
- **Granted keys** — ``credentials: [NAME_API_KEY, ...]`` on the profile,
  for anything else (a tool or capability that reads a key from the env).

Everything else is withheld. Only names matching
``GRANTABLE_CREDENTIAL_PATTERN`` are ever selected, so no profile can name
its way to a daemon variable outside the ``*_API_KEY`` family.

The subscription token (``CLAUDE_CODE_OAUTH_TOKEN``) is separate: it goes
to agents that run Claude Code — a ``claude-code:`` ``spec.model``, or a
``claude-code:`` memory recall / extraction model — and never to any other.

Docs: docs/credential-grants.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from miragen.models import GRANTABLE_CREDENTIAL_PATTERN, AgentProfile

GRANTABLE_RE = re.compile(GRANTABLE_CREDENTIAL_PATTERN)

# pydantic-ai provider prefix -> the *_API_KEY variables its provider reads
# (pydantic_ai/providers/*). Providers that authenticate otherwise
# (bedrock, google-vertex: cloud credentials; huggingface: HF_TOKEN;
# heroku: HEROKU_INFERENCE_KEY) are absent: nothing in the *_API_KEY family
# would help them, and those variables were never forwarded either.
PROVIDER_CREDENTIAL_ENV: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "openai-chat": ("OPENAI_API_KEY",),
    "openai-responses": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google-gla": ("GEMINI_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "google-cloud": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "cohere": ("CO_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "azure": ("AZURE_OPENAI_API_KEY",),
    "grok": ("GROK_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "moonshotai": ("MOONSHOTAI_API_KEY",),
    "cerebras": ("CEREBRAS_API_KEY",),
    "fireworks": ("FIREWORKS_API_KEY",),
    "together": ("TOGETHER_API_KEY",),
    "github": ("GITHUB_API_KEY",),
    "vercel": ("VERCEL_AI_GATEWAY_API_KEY",),
    "ollama": ("OLLAMA_API_KEY",),
    "nebius": ("NEBIUS_API_KEY",),
    "ovhcloud": ("OVHCLOUD_API_KEY",),
    "alibaba": ("ALIBABA_API_KEY", "DASHSCOPE_API_KEY"),
    "sambanova": ("SAMBANOVA_API_KEY",),
    "voyageai": ("VOYAGE_API_KEY",),
    "gateway": ("PYDANTIC_AI_GATEWAY_API_KEY", "PAIG_API_KEY"),
}

# The subscription token and who may receive it. Not a *_API_KEY: never
# grantable through `credentials`, only through running Claude Code.
CLAUDE_CODE_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
CLAUDE_CODE_MODEL_PREFIX = "claude-code:"

# Model strings that name a subscription harness, not a pydantic-ai provider.
# A `native:` one gets here only when no default provider key belongs to it.
_HARNESS_MODEL_PREFIXES = ("claude-code:", "codex:", "grok-build:", "native:")

# Same grammar as the loader's ${VAR} / ${VAR:-default}; $${ is an escape.
_ENV_REF_RE = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")


@dataclass(frozen=True)
class CredentialPlan:
    """What an agent may receive. `api_keys`: *_API_KEY names (each covers
    NAME and NAME_FILE plus the secret NAME_FILE points at). `env_tokens`:
    harness credentials outside that family (the subscription token)."""

    api_keys: frozenset[str] = frozenset()
    env_tokens: frozenset[str] = frozenset()


NO_CREDENTIALS = CredentialPlan()


def runs_claude_code(profile: AgentProfile) -> bool:
    """Any model the profile names with the `claude-code:` prefix:
    spec.model (the harness) or a memory model (the
    recall selector / extraction run headless `claude -p` in the agent)."""
    return any(m.startswith(CLAUDE_CODE_MODEL_PREFIX) for m in _model_strings(profile))


def _native_provider_model(profile: AgentProfile) -> str | None:
    """The provider:model behind a `native:` one, when miragen's own model
    plugin asks that provider. With a `base_url` (or another plugin) the key is
    the one its settings name, a `*_env` field."""
    assert profile.spec is not None
    if not profile.spec.model.startswith("native:"):
        return None
    plugins = profile.spec.native.plugins if profile.spec.native is not None else {}
    given = plugins.get("pydantic-ai", {})
    if given is False or given.get("base_url"):
        return None
    return profile.spec.model.removeprefix("native:")


def _model_strings(profile: AgentProfile) -> list[str]:
    models: list[str] = []
    if profile.spec is not None:
        models.append(_native_provider_model(profile) or profile.spec.model)
        for entry in profile.spec.capabilities or []:
            if isinstance(entry, dict) and len(entry) == 1:
                cfg = next(iter(entry.values()))
                if isinstance(cfg, dict) and isinstance(cfg.get("fallback_model"), str):
                    models.append(cfg["fallback_model"])
    if profile.memory is not None:
        for sub in (profile.memory.extraction, profile.memory.recall):
            model = getattr(sub, "model", None)
            if isinstance(model, str):
                models.append(model)
    return models


# pydantic-ai's Pydantic AI Gateway routes `gateway/<provider>:model` through
# one gateway key (pydantic_ai/providers/gateway.py), whatever the upstream.
GATEWAY_PROVIDER_PREFIX = "gateway/"


def _model_provider(model: str) -> str | None:
    """The provider pydantic-ai resolves `model` to: its own parse_model_id,
    so `provider:model` and the legacy bare names it still accepts (`gpt-4o`
    -> openai, `claude-…` -> anthropic, `gemini-…` -> google; its
    _LEGACY_MODEL_PREFIXES) map exactly as the runtime will. None for a name
    the runtime cannot resolve either."""
    import warnings

    from pydantic_ai.models import parse_model_id

    with warnings.catch_warnings():
        # A bare name is deprecated upstream, not invalid: the runtime still
        # serves it, so the plan must too.
        warnings.simplefilter("ignore", DeprecationWarning)
        provider, _ = parse_model_id(model.strip())
    return provider.strip().lower() if provider else None


def provider_credentials(model: str) -> tuple[str, ...]:
    """'openai:gpt-5' / 'gpt-5' -> ('OPENAI_API_KEY',);
    'gateway/openai:gpt-5' -> the gateway key. Harness models and unknown
    providers -> ()."""
    if model.startswith(_HARNESS_MODEL_PREFIXES):
        return ()
    provider = _model_provider(model)
    if provider is None:
        return ()
    if provider.startswith(GATEWAY_PROVIDER_PREFIX):
        return PROVIDER_CREDENTIAL_ENV["gateway"]
    return PROVIDER_CREDENTIAL_ENV.get(provider, ())


def _env_field_names(value: Any) -> list[str]:
    """Values of every `*_env` string field anywhere in the profile dump."""
    out: list[str] = []
    if isinstance(value, dict):
        for key, v in value.items():
            if isinstance(key, str) and key.endswith("_env") and isinstance(v, str):
                out.append(v)
            else:
                out.extend(_env_field_names(v))
    elif isinstance(value, list):
        for v in value:
            out.extend(_env_field_names(v))
    return out


def env_references(document: Any) -> list[str]:
    """${NAME} references in the profile as written (before interpolation)."""
    out: list[str] = []
    if isinstance(document, dict):
        for v in document.values():
            out.extend(env_references(v))
    elif isinstance(document, list):
        for v in document:
            out.extend(env_references(v))
    elif isinstance(document, str):
        out.extend(m.group(1) for m in _ENV_REF_RE.finditer(document) if m.group(1))
    return out


def variable_names(profile: AgentProfile, raw_document: Any = None) -> set[str]:
    """Every environment variable `profile` names: its credentials, those of
    its providers, its `*_env` fields and its ${VAR} references.
    `raw_document`: the profile as written (parsed YAML, before ${VAR}
    expansion) — the only place its env references are still visible."""
    names: set[str] = set(profile.credentials)
    for model in _model_strings(profile):
        names.update(provider_credentials(model))
    if profile.voice is not None:
        if profile.voice.api_key_env:
            names.add(profile.voice.api_key_env)
        elif profile.voice.provider == "openai":
            names.add("OPENAI_API_KEY")
    names.update(_env_field_names(profile.model_dump(mode="json")))
    if raw_document is not None:
        names.update(env_references(raw_document))
    return names


def credential_plan(profile: AgentProfile, raw_document: Any = None) -> CredentialPlan:
    """The credentials `profile` may receive. `raw_document` as for
    `variable_names`."""
    names = variable_names(profile, raw_document)
    tokens = {CLAUDE_CODE_TOKEN_ENV} if runs_claude_code(profile) else set()
    return CredentialPlan(
        api_keys=frozenset(n for n in names if GRANTABLE_RE.fullmatch(n)),
        env_tokens=frozenset(tokens),
    )

