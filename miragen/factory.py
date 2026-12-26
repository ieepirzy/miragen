from __future__ import annotations

from collections.abc import Callable
from typing import Any, overload

from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from miragen.agent_type import anthropic_request_extras
from miragen.approval import build_approval_hooks
from miragen.load import resolve_capabilities
from miragen.models import AgentProfile
from miragen.telemetry import MiragenTelemetry


# ── Tool registry ────────────────────────────────────────────────────────────
#
# Populated via @register. Do not edit directly.
#
# NOTE: MCP tools are NOT registered here — they are injected automatically
# when an MCP server is listed under spec.capabilities in the agent profile.
# This registry is only for local Python functions.

_TOOL_REGISTRY: dict[str, Any] = {}
_HANDLER_REGISTRY: dict[str, Callable] = {}
_approval_handler: Callable | None = None


@overload
def register(fn: Callable) -> Callable: ...
@overload
def register(name: str) -> Callable[[Callable], Callable]: ...

def register(fn: Callable | str) -> Any:
    """
    Register a local Python function as an injectable agent tool.

    Usage:
        @register
        def my_tool(ctx, arg: str) -> str: ...

        @register("custom_name")
        def my_tool(ctx, arg: str) -> str: ...
    """
    if callable(fn):
        _TOOL_REGISTRY[fn.__name__] = fn
        return fn

    name = fn
    def decorator(f: Callable) -> Callable:
        _TOOL_REGISTRY[name] = f
        return f

    return decorator


def registered_tools() -> dict[str, Any]:
    """Return a read-only view of the current tool registry."""
    return dict(_TOOL_REGISTRY)


def register_handler(name: str) -> Callable[[Callable], Callable]:
    """
    Register an on_complete output handler by name.

    Usage:
        @register_handler("miradb")
        async def _(agent_name: str, output: str) -> None:
            ...
    """
    def decorator(fn: Callable) -> Callable:
        _HANDLER_REGISTRY[name] = fn
        return fn
    return decorator


def registered_handlers() -> dict[str, Callable]:
    """Return a read-only view of the current handler registry."""
    return dict(_HANDLER_REGISTRY)


# ── Approval handler ─────────────────────────────────────────────────────────
#
# Single slot — only one approval handler per container.
# Takes precedence over approval_webhook in the profile.

def register_approval_handler(fn: Callable) -> Callable:
    """
    Register the approval handler for human-in-the-loop tool gating.

    The handler receives an ApprovalRequest and must return an ApprovalResponse.
    Only one handler can be registered at a time.

    Usage:
        @register_approval_handler
        async def _(request: ApprovalRequest) -> ApprovalResponse:
            approved = await ask_telegram(request)
            return ApprovalResponse(approved=approved)
    """
    global _approval_handler
    _approval_handler = fn
    return fn


def get_approval_handler() -> Callable | None:
    """Return the currently registered approval handler, or None."""
    return _approval_handler


# ── Factory ──────────────────────────────────────────────────────────────────

def build_agent(
    profile: AgentProfile,
    telemetry: MiragenTelemetry | None = None,
    *,
    secret_env: dict[str, str] | None = None,
    extra_tools: list[Callable] | None = None,
    extra_instructions: str | None = None,
    system_guidance: str | None = None,
) -> tuple[Agent, UsageLimits | None]:
    """
    Construct a live PydanticAI Agent from a validated AgentProfile.

    Resolves capabilities, injects whitelisted tools, applies usage limits.
    MCP tools are handled automatically via the MCP capability — they do
    not need to appear in the profile's tools list.

    With `telemetry`, the agent is built with pydantic-ai's own OTel
    instrumentation wired to miragen's tracer provider — every model
    request and tool call becomes a span (GenAI semconv), nested under the
    run span the app tier opens and stamped with the run's `mira.*`
    attributes by the provider's run-context processor.
    """
    # `secret_env` carries this launch's ephemeral credential values (e.g. a
    # run-scoped MCP bearer token). Capabilities are constructed here, so an
    # agent that needs one is built per run rather than reused from startup.
    capabilities = resolve_capabilities(
        profile.spec.capabilities or [], secret_env=secret_env
    )

    approval_hooks = build_approval_hooks(profile)
    if approval_hooks is not None:
        capabilities.append(approval_hooks)

    if telemetry is not None:
        # pydantic-ai's own OTel instrumentation (GenAI semconv spans for the
        # run, each model request, and each tool execution), exporting through
        # miragen's provider — so the run-context processor stamps `mira.*`
        # run identity onto every one of these spans too.
        capabilities.append(
            Instrumentation(
                InstrumentationSettings(
                    tracer_provider=telemetry.provider,
                    # pydantic-ai defaults to exporting prompts, responses and
                    # tool arguments; span data carries mechanical facts only.
                    include_content=False,
                )
            )
        )

    # Times each model request and tool call for the run's timing measurements.
    # Lazy import: the harness package imports this module.
    from miragen.harness.pydantic_ai import TurnTimingCapability

    capabilities.append(TurnTimingCapability())

    limits_kwargs: dict[str, int] = {}
    if profile.spec.max_steps:
        limits_kwargs["request_limit"] = profile.spec.max_steps
    if profile.limits and profile.limits.tokens_per_run:
        limits_kwargs["total_tokens_limit"] = profile.limits.tokens_per_run
    limits = UsageLimits(**limits_kwargs) if limits_kwargs else None

    model_settings: ModelSettings | None = None
    if profile.spec.model_settings:
        ms: ModelSettings = {}
        if profile.spec.model_settings.max_tokens:
            ms["max_tokens"] = profile.spec.model_settings.max_tokens
        if profile.spec.model_settings.temperature is not None:
            ms["temperature"] = profile.spec.model_settings.temperature
        model_settings = ms or None

    # A public-facing profile on the anthropic provider runs with a pinned
    # inference_geo (miragen/agent_type.py). pydantic-ai's AnthropicModel
    # forwards no typed setting for it (pydantic-ai-slim 1.107.7; the SDK's
    # messages.create does take `inference_geo`), so it rides `extra_body`,
    # pydantic-ai's own pass-through, which the SDK merges into the top level
    # of the request JSON: the same wire field as the typed parameter.
    # Profiles cannot set extra_body themselves (spec.model_settings carries
    # only max_tokens and temperature), so nothing here can be overridden
    # from the YAML.
    extras = anthropic_request_extras(profile)
    if extras:
        model_settings = {**(model_settings or {}), "extra_body": extras}

    # `extra_instructions` rides the system prompt, NOT message history —
    # this is what makes a per-run memory packet transient (§17.3): it is
    # regenerated each run and never persisted into a saved conversation.
    instructions = profile.spec.instructions or ""
    if system_guidance:
        # Stable, profile-level additions to the system prompt (the voice
        # renderer guidance): part of who the agent is, unlike the per-run
        # memory packet below.
        from miragen.voice import with_voice_guidance

        instructions = with_voice_guidance(instructions, system_guidance)
    if profile.spec.skills:
        # Catalog skills pinned into the profile (miragen/skills.py): their
        # descriptions always, each SKILL.md on demand through read_skill.
        from miragen.skills import skills_instructions

        instructions = f"{instructions}\n\n{skills_instructions(profile.spec.skills)}"
    if extra_instructions:
        instructions = f"{instructions}\n\n{extra_instructions}"

    agent = Agent(
        model=profile.spec.model,
        instructions=instructions,
        capabilities=capabilities,
        model_settings=model_settings,
    )

    _inject_tools(agent, profile)

    if profile.spec.skills:
        from miragen.skills import read_skill_tool

        agent.tool_plain(read_skill_tool(profile.spec.skills))

    # Runtime-provided tools that are not part of the profile's whitelist —
    # e.g. the `speak` tool the app injects when the profile has a `voice:`
    # block. Plain functions (no RunContext), already closed over their
    # dependencies by the caller.
    for tool_fn in extra_tools or ():
        agent.tool_plain(tool_fn)

    return agent, limits


def _inject_tools(agent: Agent, profile: AgentProfile) -> None:
    """
    Register whitelisted local tools onto the agent.

    If `tools` is None, no local tools are injected.
    Unknown tool names raise immediately rather than silently skipping.
    """
    if not profile.tools:
        return

    unknown = [t for t in profile.tools if t not in _TOOL_REGISTRY]
    if unknown:
        raise ValueError(
            f"Agent '{profile.name}' references unknown tools: {unknown}. "
            f"Registered: {sorted(_TOOL_REGISTRY)}"
        )

    for tool_name in profile.tools:
        agent.tool(_TOOL_REGISTRY[tool_name])