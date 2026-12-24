from __future__ import annotations

import base64
import fnmatch
import logging
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, is_dataclass, replace
from dataclasses import fields as fields_of
from datetime import date, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any
from uuid import UUID

import httpx
from pydantic import BaseModel, RootModel, Secret, SecretBytes, SecretStr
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
    *, written_args: dict[str, Any] | None = None, hidden_args: list[str] | None = None,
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
        written_args=written_args,
        hidden_args=hidden_args,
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


def _as_text(value: Any) -> str | None:
    """A validated argument as the text a rule can be matched against, or None
    when its text form may not be what the tool gets (bytes, a secret, a model,
    any type of the operator's own): approval_gated then asks."""
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, (date, time, UUID, PurePath)):
        return str(to_jsonable_python(value))
    return None


def _matchable(args: Any) -> dict[str, str | None]:
    """The final arguments by the names the model used. PydanticAI hands a
    tool with one model parameter that model, under the parameter's name."""
    values = args if isinstance(args, dict) else {}
    if len(values) == 1 and isinstance(only := next(iter(values.values())), BaseModel):
        aliases = {
            alias: getattr(only, name) for name, field in type(only).model_fields.items()
            for alias in (field.alias, field.validation_alias) if isinstance(alias, str)
        }
        values = {**values, **aliases, **dict(only)}
    return {name: _as_text(value) for name, value in values.items()}


_MASK = "**********"


def _shown(value: Any, path: str, hidden: list[str]) -> Any:
    """A final argument as JSON, for the approver. Read field by field: a
    model's own serializer may leave out or replace what the tool will use.
    Adds to `hidden` where a secret is masked, and where a type only shows
    what it chooses to."""
    def inside(name: Any, item: Any) -> Any:
        return _shown(item, f"{path}.{name}" if path else str(name), hidden)

    if isinstance(value, (SecretStr, SecretBytes, Secret)):
        hidden.append(path)
        return _MASK
    if isinstance(value, Enum):
        return _shown(value.value, path, hidden)
    if isinstance(value, RootModel):
        return _shown(value.root, path, hidden)
    if isinstance(value, BaseModel):
        fields = {f.serialization_alias or name: getattr(value, name, None)
                  for name, f in type(value).model_fields.items()}
        return {k: inside(k, v) for k, v in {**fields, **(value.model_extra or {})}.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: inside(f.name, getattr(value, f.name, None)) for f in fields_of(value)}
    if isinstance(value, dict):
        return {str(_shown(k, path, hidden)): inside(k, v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [inside(i, item) for i, item in enumerate(value)]
    if isinstance(value, bytes):
        try:
            return value.decode()
        except UnicodeDecodeError:
            return base64.b64encode(value).decode()
    if isinstance(value, str):
        return str.__str__(value)
    if value is None or isinstance(value, _PLAIN):
        return to_jsonable_python(value)
    hidden.append(path)
    return to_jsonable_python(value, bytes_mode="base64", fallback=repr)


# Types whose JSON form is the whole value.
_PLAIN = (bool, int, float, Decimal, date, time, timedelta, UUID, PurePath)


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _leaves(item)
    else:
        yield value


def _masked(written: Any, visible: set[str]) -> Any:
    if isinstance(written, dict):
        return {k: _masked(v, visible) for k, v in written.items()}
    if isinstance(written, list):
        return [_masked(v, visible) for v in written]
    return written if written is None or str(written) in visible else _MASK


def _says(shown: Any, written: Any) -> bool:
    """Does `shown` have everything in `written`? It may have more, such as
    defaults."""
    if isinstance(written, dict):
        return isinstance(shown, dict) and all(
            k in shown and _says(shown[k], v) for k, v in written.items())
    if isinstance(written, list):
        return isinstance(shown, list) and len(shown) == len(written) and all(
            map(_says, shown, written))
    return type(shown) is type(written) and shown == written


def _for_approver(call: Any, args: Any, schema: Any) -> dict[str, Any]:
    """The parts of an ApprovalRequest that say what will run (`tool_args`),
    and what the model wrote if that says something else."""
    hidden: list[str] = []
    shown = _shown(args, "", hidden)
    if not isinstance(shown, dict):
        shown = {"arguments": shown}
    written: Any = call.args_as_dict()
    # Where a secret sits in the written arguments is not certain (aliases,
    # validators, hooks), so on such a tool only what is visible above is kept.
    if _MASK in _leaves(shown) or _takes_a_secret(schema):
        written = _masked(written, {str(leaf) for leaf in _leaves(shown)})
    only = next(iter(shown.values())) if len(shown) == 1 else None
    same = _says(shown, written) or (isinstance(only, dict) and _says(only, written))
    return {"tool_args": shown, "written_args": None if same else written,
            "hidden_args": hidden or None}


def _takes_a_secret(schema: Any) -> bool:
    if isinstance(schema, dict):
        return schema.get("format") == "password" or any(map(_takes_a_secret, schema.values()))
    return isinstance(schema, list) and any(map(_takes_a_secret, schema))


async def _run_approval_gate(
    profile: AgentProfile,
    call: Any,
    args: Any,
    handler: Any,
    schema: Any = None,
) -> Any:
    """
    The PydanticAI tier's use of the gate: pass through ungated calls; for
    gated ones, deny with ModelRetry or run the tool (prefixing any approver
    note). The decision itself is decide_approval, shared with the tool
    gateway.

    `args` are the arguments the tool will run with, after validation and
    hooks; `call` has the ones the model wrote. A rule matching either asks:
    each can say something the other hides. The approver sees `args`, and what
    the model wrote where that differs.
    """
    tool_name = call.tool_name
    names = _gate_names(profile, tool_name)
    if not (approval_gated(profile, *names, args=call.args_as_dict())
            or approval_gated(profile, *names, args=_matchable(args))):
        return await handler(args)
    try:
        response = await decide_approval(profile, tool_name, **_for_approver(call, args, schema))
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
    """The agent's tools, with the refusal budget set on each gated one."""

    profile: AgentProfile

    async def get_tools(self, ctx: Any) -> dict[str, Any]:
        return {
            name: replace(tool, max_retries=max(tool.max_retries, GATED_TOOL_RETRIES))
            if rules_name(self.profile.approval_required, *_gate_names(self.profile, name)) else tool
            for name, tool in (await self.wrapped.get_tools(ctx)).items()
        }


@dataclass
class GatedToolBudget(AbstractCapability):
    profile: AgentProfile

    def get_ordering(self) -> CapabilityOrdering:
        # Outside the two that add tools of their own (search_tools,
        # load_capability), so that those get the budget as well.
        return CapabilityOrdering(position="outermost", wraps=[ToolSearch, DeferredCapabilityLoader])

    def get_wrapper_toolset(self, toolset: Any) -> Any:
        return _GatedToolset(wrapped=toolset, profile=self.profile)


@dataclass
class ApprovalGate(AbstractCapability):
    """The gate around each tool call, and around each model request: one that
    offers the provider a tool the rules cover is not sent. The loader already
    refuses or replaces those; this catches the ones only known at run time (a
    custom capability that builds its provider tool per run). It reads the
    request's list of provider tools, not raw model settings: code the operator
    wrote is trusted not to add tools there."""

    profile: AgentProfile

    def get_ordering(self) -> CapabilityOrdering:
        # Inside every other hook, so that it sees the arguments the tool will
        # run with and the request as it is sent, after they changed it.
        return CapabilityOrdering(position="innermost")

    async def wrap_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any,
                                handler: Any) -> Any:
        return await _run_approval_gate(
            self.profile, call, args, handler, tool_def.parameters_json_schema)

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
    return [GatedToolBudget(profile), ApprovalGate(profile)]
