from __future__ import annotations

import contextvars
import fnmatch
import logging
import uuid
from contextlib import nullcontext
from typing import Any

import httpx
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelRetry

from miragen.models import AgentProfile, ApprovalRequest, ApprovalResponse

logger = logging.getLogger(__name__)


class ApprovalDenied(Exception):
    """A gated tool call was not approved. The message is what the model is
    told; each harness surfaces it its own way (PydanticAI: ModelRetry; the
    tool gateway: an MCP tool error)."""


class ApprovalFailed(ApprovalDenied):
    """The gate itself failed (the handler crashed, the webhook is down, the
    answer is not one), so nobody decided. The call does not run, as for any
    refusal. `reason` names the kind of failure and never repeats its text:
    that can hold the webhook's address or what the tool was called with."""

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(
            f"Tool call '{tool_name}' was not run: asking for its approval failed ({reason}). "
            "Nobody approved or refused it.")
        self.reason = reason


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


# Ids of the PydanticAI tool calls waiting on the gate, when a harness wants
# to know them: a call a stopped run left waiting never ran.
awaiting_approval: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "miragen_awaiting_approval", default=None)


async def decide_approval(
    profile: AgentProfile, tool_name: str, tool_args: dict[str, Any],
) -> ApprovalResponse:
    """Harness-neutral approval decision for a call that IS gated.

    Precedence: registered handler > approval_webhook > approval_mode. An
    approved response may carry an approver note (`prompt`); a denial raises
    ApprovalDenied with the reason the model should see. A gate that fails
    instead of answering raises ApprovalFailed, which is a denial too. A
    cancellation passes through."""
    # Lazy import to avoid circular dependency at module load time
    from miragen.factory import get_approval_handler

    request = ApprovalRequest(
        agent_name=profile.name,
        tool_name=tool_name,
        tool_args=tool_args,
        request_id=str(uuid.uuid4()),
    )

    handler_fn = get_approval_handler()

    try:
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
    except ApprovalDenied:
        raise
    except Exception as exc:
        # Not chained: a traceback would carry the text left out of `reason`.
        # The handler is the operator's own code, so its log gets the details.
        in_handler = handler_fn is not None
        reason = (f"the approval handler failed ({type(exc).__name__})" if in_handler
                  else _webhook_failure(exc) if profile.approval_webhook is not None
                  else f"the approval request failed ({type(exc).__name__})")
        raise _failed(profile, tool_name, reason, exc_info=in_handler) from None
    if not isinstance(response, ApprovalResponse):
        raise _failed(profile, tool_name, "the approval handler's answer was not an "
                      f"ApprovalResponse ({type(response).__name__})")

    if not response.approved:
        raise ApprovalDenied(
            f"Tool call '{tool_name}' was not approved."
            + (f" Reason: {response.prompt}" if response.prompt else "")
        )
    return response


def _webhook_failure(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"the approval webhook answered HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.RequestError):
        return f"the approval webhook could not be reached ({type(exc).__name__})"
    if isinstance(exc, ValueError):  # not JSON, or not an ApprovalResponse
        return "the approval webhook's answer was not a valid approval"
    return f"the approval webhook failed ({type(exc).__name__})"


def _failed(profile: AgentProfile, tool_name: str, reason: str, *,
            exc_info: bool = False) -> ApprovalFailed:
    logger.warning("[%s] Tool '%s' was not run: asking for its approval failed: %s",
                   profile.name, tool_name, reason, exc_info=exc_info)
    return ApprovalFailed(tool_name, reason)


def with_approver_note(response: ApprovalResponse, result: Any) -> Any:
    if response.prompt:
        return f"[Approver note: {response.prompt}]\n{result}"  # nosemgrep: python.flask.security.audit.directly-returned-format-string.directly-returned-format-string
    return result


async def _run_approval_gate(
    profile: AgentProfile,
    call: Any,
    args: Any,
    handler: Any,
) -> Any:
    """
    The PydanticAI hook's use of the gate: pass through ungated calls; for
    gated ones, deny with ModelRetry or run the tool (prefixing any approver
    note). The decision itself is decide_approval, shared with the tool
    gateway.
    """
    tool_name = call.tool_name
    call_args = call.args_as_dict() or {}
    if not approval_gated(profile, tool_name, args=call_args):
        return await handler(args)
    # Lazy import: the harness package imports this module.
    from miragen.harness.timing import current_timer

    timer = current_timer.get()
    waiting = awaiting_approval.get()
    call_id = getattr(call, "tool_call_id", None)
    if waiting is not None and call_id:
        waiting.add(call_id)
    try:
        with timer.span("approval_wait", tool=tool_name) if timer is not None else nullcontext():
            response = await decide_approval(profile, tool_name, call_args)
        if waiting is not None:
            waiting.discard(call_id)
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
      - 'open' (default): auto-approve with a warning — unconfigured gates
        should not silently break agents during development.
      - 'strict': deny immediately.
      - 'queue': park the request in the ApprovalBroker for HTTP resolution via
        GET/POST /approvals; denies after approval_timeout_s if unresolved.
    """
    if profile.approval_mode == "strict":
        raise ApprovalDenied(
            f"Tool call '{tool_name}' denied: approval gate is unconfigured (approval_mode: strict)."
        )

    if profile.approval_mode == "queue":
        from miragen.broker import get_broker

        return await get_broker().submit(request, profile.approval_timeout_s)

    logger.warning(
        f"[{profile.name}] Tool '{tool_name}' matches approval_required but no "
        f"handler or webhook is configured — auto-approving (fail open)."
    )
    return ApprovalResponse(approved=True)


def build_approval_hooks(profile: AgentProfile) -> Hooks | None:
    """
    Build a Hooks capability that gates tool calls matching approval_required globs.
    Returns None if approval_required is not set or empty — no overhead added.
    """
    if not profile.approval_required:
        return None

    async def approval_gate(ctx: Any, /, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
        return await _run_approval_gate(profile, call, args, handler)

    return Hooks(tool_execute=approval_gate)
