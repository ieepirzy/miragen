from __future__ import annotations

import fnmatch
import logging
import uuid
from dataclasses import dataclass, replace
from typing import Any

import httpx
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities._deferred_capability_loader import DeferredCapabilityLoader
from pydantic_ai.capabilities._tool_search import ToolSearch
from pydantic_ai.capabilities.abstract import CapabilityOrdering
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.native_tools import MCPServerTool
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.toolsets import WrapperToolset
from pydantic_core import to_jsonable_python

from miragen.models import AgentProfile, ApprovalRequest, ApprovalResponse

logger = logging.getLogger(__name__)


class ApprovalDenied(Exception):
    """A gated tool call was not approved. The message is what the model is
    told; each harness surfaces it its own way (PydanticAI: ModelRetry; the
    tool gateway: an MCP tool error)."""


def parse_approval_rule(rule: str) -> tuple[str, str | None, bool, list[str]]:
    """``tool_glob`` or ``tool_glob:arg=g1|g2`` (gated when the argument
    matches one of the globs) or ``tool_glob:arg!=g1|g2`` (gated unless it
    does — the fail-closed form, e.g. "every CRM call except reads").

    Returns (tool_glob, arg or None, negated, value_globs)."""
    if ":" not in rule:
        return rule, None, False, []
    tool, cond = rule.split(":", 1)
    negated = "!=" in cond
    arg, _, values = cond.partition("!=" if negated else "=")
    arg, globs = arg.strip(), [v.strip() for v in values.split("|") if v.strip()]
    if not tool or not arg or not globs:
        raise ValueError(f"approval rule {rule!r}: expected 'tool', 'tool:arg=glob|glob' or "
                         "'tool:arg!=glob|glob'")
    return tool, arg, negated, globs


def approval_gated(profile: AgentProfile, *tool_names: str, args: dict | None = None) -> bool:
    """Does this call match an approval_required rule? A rule with an
    argument condition gates on the argument too; a call whose argument is
    missing or not a string is gated (fail closed)."""
    for rule in profile.approval_required or []:
        tool, arg, negated, globs = parse_approval_rule(rule)
        if not any(fnmatch.fnmatch(name, tool) for name in tool_names):
            continue
        if arg is None:
            return True
        value = (args or {}).get(arg)
        if not isinstance(value, str):
            return True
        hit = any(fnmatch.fnmatch(value, g) for g in globs)
        if hit != negated:
            return True
    return False


# One tool, all its names: the capability in the profile, the
# provider's own tool, and the local tool that stands in for it. A rule naming
# any of them means the tool, whichever one runs.
_TOOL_ALIASES = (
    frozenset({"WebSearch", "web_search", "duckduckgo_search"}),
    frozenset({"WebFetch", "web_fetch"}),
    frozenset({"ImageGeneration", "image_generation", "generate_image"}),
    frozenset({"Peer", "call_agent"}),
)


def tool_aliases(name: str) -> frozenset[str]:
    return next((names for names in _TOOL_ALIASES if name in names), frozenset({name}))


def rules_name(rules: list[str] | None, *tool_names: str) -> bool:
    """Can some call of a tool with one of these names match a rule? Argument
    conditions count as a match: the arguments are not known yet."""
    return any(
        fnmatch.fnmatch(name, parse_approval_rule(rule)[0])
        for rule in rules or [] for name in tool_names
    )


def _gate_names(profile: AgentProfile, tool_name: str) -> set[str]:
    """The names a rule may use for a tool on the PydanticAI tier. An MCP tool
    is offered as ``<capability>_<tool>`` and also matches as ``<tool>``, as
    in the tool gateway."""
    names = set(tool_aliases(tool_name))
    for entry in (profile.spec.capabilities or []) if profile.spec else []:
        server = (entry.get("MCP") or {}).get("name") if isinstance(entry, dict) else None
        if server and tool_name.startswith(f"{server}_"):
            names.add(tool_name[len(server) + 1:])
    return names


def ungated_provider_tool(rules: list[str] | None, native_tools: Any) -> str | None:
    """The first tool in `native_tools` that the model provider would run
    itself although a rule can match it; None when there is none.

    The provider's calls never reach the gate. An MCP server's tool names are
    not known here, so with any rule at all it counts as matched."""
    if not rules:
        return None
    for tool in native_tools or ():
        kind = getattr(tool, "kind", None)
        if kind is None:
            continue  # built per run: checked when the request is made
        if isinstance(tool, ToolSearchTool):
            continue  # finds deferred tools' definitions; calling one is gated
        if isinstance(tool, MCPServerTool) or rules_name(rules, *tool_aliases(kind)):
            return tool.unique_id
    return None


async def decide_approval(
    profile: AgentProfile, tool_name: str, tool_args: dict[str, Any],
) -> ApprovalResponse:
    """Harness-neutral approval decision for a call that IS gated.

    Precedence: registered handler > approval_webhook > approval_mode. An
    approved response may carry an approver note (`prompt`); a denial raises
    ApprovalDenied with the reason the model should see."""
    # Lazy import to avoid circular dependency at module load time
    from miragen.factory import get_approval_handler

    request = ApprovalRequest(
        agent_name=profile.name,
        tool_name=tool_name,
        tool_args=tool_args,
        request_id=str(uuid.uuid4()),
    )

    handler_fn = get_approval_handler()

    if handler_fn is not None:
        response: ApprovalResponse = await handler_fn(request)
    elif profile.approval_webhook is not None:
        async with httpx.AsyncClient() as http:
            resp = await http.post(
                str(profile.approval_webhook),
                json=request.model_dump(),
            )
            resp.raise_for_status()
            response = ApprovalResponse.model_validate(resp.json())
    else:
        response = await _unconfigured_gate_response(profile, tool_name, request)

    if not response.approved:
        raise ApprovalDenied(
            f"Tool call '{tool_name}' was not approved."
            + (f" Reason: {response.prompt}" if response.prompt else "")
        )
    return response


def with_approver_note(response: ApprovalResponse, result: Any) -> Any:
    if response.prompt:
        return f"[Approver note: {response.prompt}]\n{result}"  # nosemgrep: python.flask.security.audit.directly-returned-format-string.directly-returned-format-string
    return result


async def _run_approval_gate(
    profile: AgentProfile,
    tool_name: str,
    args: Any,
    handler: Any,
) -> Any:
    """
    The PydanticAI tier's use of the gate: pass through ungated calls; for
    gated ones, deny with ModelRetry or run the tool (prefixing any approver
    note). The decision itself is decide_approval, shared with the tool
    gateway.

    `args` are the arguments the tool will run with. Rules and approvers get
    them as JSON values, since a local tool's may be dates, models and so on.
    """
    call_args = to_jsonable_python(args, bytes_mode="base64", fallback=repr)
    if not isinstance(call_args, dict):
        call_args = {"arguments": call_args}
    if not approval_gated(profile, *_gate_names(profile, tool_name), args=call_args):
        return await handler(args)
    try:
        response = await decide_approval(profile, tool_name, call_args)
    except ApprovalDenied as exc:
        raise ModelRetry(str(exc)) from exc
    return with_approver_note(response, await handler(args))


async def _unconfigured_gate_response(
    profile: AgentProfile,
    tool_name: str,
    request: ApprovalRequest,
) -> ApprovalResponse:
    """
    What happens when a gated tool call has neither a registered handler nor an
    approval_webhook — governed by profile.approval_mode:
      - 'strict' (default): deny immediately, saying why.
      - 'queue': park the request in the ApprovalBroker for HTTP resolution via
        GET/POST /approvals; denies after approval_timeout_s if unresolved.
      - 'open': auto-approve with a warning. Only when the profile says so.
    """
    if profile.approval_mode == "queue":
        from miragen.broker import get_broker

        return await get_broker().submit(request, profile.approval_timeout_s)

    if profile.approval_mode == "open":
        logger.warning(
            f"[{profile.name}] Tool '{tool_name}' matches approval_required but no "
            f"handler or webhook is configured — auto-approving (fail open, "
            f"approval_mode: open)."
        )
        return ApprovalResponse(approved=True)

    logger.warning(
        f"[{profile.name}] Tool '{tool_name}' matches approval_required but no "
        f"handler or webhook is configured — refused (approval_mode: strict). {_HOW_TO_ANSWER}"
    )
    raise ApprovalDenied(
        f"Tool call '{tool_name}' was not run: it needs a person's approval, and this "
        "agent has no way to ask for one (approval_mode: strict). Calling it again will "
        "not help; carry on without it and say that it was not done. "
        f"{_HOW_TO_ANSWER}"
    )


_HOW_TO_ANSWER = (
    "For the operator: register an approval handler, set approval_webhook, or set "
    "approval_mode: queue and answer over /approvals."
)


def approval_warnings(profile: AgentProfile, *, handler_registered: bool | None) -> list[str]:
    """What an operator must know about this profile's gate before a call
    reaches it; empty when gated calls have somewhere to go.

    `handler_registered`: None where the agent's own code is not loaded
    (miragend's validation), so a handler there cannot be ruled out."""
    if not profile.approval_required or profile.approval_webhook is not None or handler_registered:
        return []
    rules = ", ".join(profile.approval_required)
    unless = (
        "no approval_webhook is set and no approval handler is registered, so"
        if handler_registered is False
        else "no approval_webhook is set; unless the agent's own code registers an "
             "approval handler,"
    )
    if profile.approval_mode == "open":
        return [
            f"approval_mode: open — {unless} tool calls matching approval_required "
            f"({rules}) RUN WITHOUT ANYONE'S APPROVAL. Remove approval_mode: open to have "
            "them refused instead."
        ]
    if profile.approval_mode == "strict":
        warning = (
            f"approval_mode: strict — {unless} a tool call matching approval_required "
            f"({rules}) that reaches the approval gate is refused. {_HOW_TO_ANSWER}"
        )
        if "approval_mode" not in profile.model_fields_set:
            warning += (
                " approval_mode is not written in this profile: a runtime from before "
                "'strict' became the default approves these calls instead. Write "
                "approval_mode: strict to have every version refuse them."
            )
        return [warning]
    return []


# Refusals and errors in a row, per tool, before the run is failed. PydanticAI's
# default of 1 would end a run on the second refused call.
GATED_TOOL_RETRIES = 5


@dataclass
class _GatedToolset(WrapperToolset):
    """All of the agent's tools, behind the gate. Around the toolset rather
    than in a tool hook: this is where a call's arguments are final (a hook
    may still rewrite them after another hook saw them), and where each tool's
    retry budget is set."""

    profile: AgentProfile

    async def get_tools(self, ctx: Any) -> dict[str, Any]:
        return {
            name: replace(tool, max_retries=max(tool.max_retries, GATED_TOOL_RETRIES))
            if rules_name(self.profile.approval_required, *_gate_names(self.profile, name)) else tool
            for name, tool in (await self.wrapped.get_tools(ctx)).items()
        }

    async def call_tool(self, name: str, tool_args: Any, ctx: Any, tool: Any) -> Any:
        async def run(args: Any) -> Any:
            return await self.wrapped.call_tool(name, args, ctx, tool)

        return await _run_approval_gate(self.profile, name, tool_args, run)


@dataclass
class ApprovalGate(AbstractCapability):
    profile: AgentProfile

    def get_ordering(self) -> CapabilityOrdering:
        # Outside the two that add tools of their own (search_tools,
        # load_capability), so that a rule covers those as well.
        return CapabilityOrdering(position="outermost", wraps=[ToolSearch, DeferredCapabilityLoader])

    def get_wrapper_toolset(self, toolset: Any) -> Any:
        return _GatedToolset(wrapped=toolset, profile=self.profile)


@dataclass
class ProviderToolGuard(AbstractCapability):
    """Stops a model request that offers the provider a tool the rules cover.
    The loader already refuses or replaces those; this catches the ones only
    known at run time (a custom capability that builds its provider tool per
    run). It reads the request's list of provider tools, not raw model
    settings: code the operator wrote is trusted not to add tools there."""

    profile: AgentProfile

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")  # after every other change

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        tool = ungated_provider_tool(
            self.profile.approval_required, request_context.model_request_parameters.native_tools)
        if tool is not None:
            raise UserError(
                f"[{self.profile.name}] '{tool}' would be run by the model provider, where "
                "approval_required can't gate it; the request was not sent"
            )
        return await handler(request_context)


def build_approval_gate(profile: AgentProfile) -> list[AbstractCapability]:
    """The capabilities that enforce approval_required on the PydanticAI tier;
    none without rules, so no overhead is added."""
    if not profile.approval_required:
        return []
    return [ApprovalGate(profile), ProviderToolGuard(profile)]
