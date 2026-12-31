from __future__ import annotations

import asyncio
import contextvars
import fnmatch
import logging
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelRetry

from miragen.models import AgentProfile, ApprovalRequest, ApprovalResponse
from miragen.runs import approval_failures

logger = logging.getLogger(__name__)


class ApprovalDenied(Exception):
    """A gated tool call was not approved. The message is what the model is
    told; each harness surfaces it its own way (PydanticAI: ModelRetry; the
    tool gateway: an MCP tool error)."""


class ApprovalFailed(ApprovalDenied):
    """The gate itself failed (the handler crashed, the webhook is down, the
    answer is not one). The call does not run, as for any refusal. `reason`
    names the kind of failure and never repeats its text: that can hold the
    webhook's address or what the tool was called with."""

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(f"Tool call '{tool_name}' was not run: no approval was received ({reason}).")
        self.reason = reason


@dataclass
class _NoAnswer:
    """The gate failed: why, in words that repeat nothing of the failure.
    Returned, not raised, so that the error the caller sees is raised outside
    an `except` block and does not hold the failure as its context."""

    reason: str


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
    tool_defaults: dict[str, Any] | None = None,
) -> ApprovalResponse:
    """Harness-neutral approval decision for a call that IS gated.

    Precedence: registered handler > approval_webhook > approval_mode. An
    approved response may carry an approver note (`prompt`); a denial raises
    ApprovalDenied with the reason the model should see. A gate that fails
    instead of answering raises ApprovalFailed, which is a denial too. A
    stop of the run passes through."""
    # Lazy import to avoid circular dependency at module load time
    from miragen.factory import get_approval_handler

    request = ApprovalRequest(
        agent_name=profile.name,
        tool_name=tool_name,
        tool_args=tool_args,
        request_id=str(uuid.uuid4()),
        tool_defaults=tool_defaults,
    )

    handler_fn = get_approval_handler()
    if handler_fn is not None:
        source, asking = "approval handler", _ask_handler(handler_fn, request)
    elif profile.approval_webhook is not None:
        source, asking = "approval webhook", _ask_webhook(str(profile.approval_webhook), request)
    else:
        source, asking = "approval gate", _unconfigured_gate_response(profile, tool_name, request)
    try:
        # In a task of its own: a library there may cancel it for a time limit
        # and never take that back. A stop of the run still reaches it.
        response = await asyncio.ensure_future(asking)
    except ApprovalDenied:
        raise
    except asyncio.CancelledError:
        # Unless this is a stop (below), only what the gate waited for was
        # cancelled, a handler's own future say. Passed on, it would end the
        # run without anybody recording an ending.
        response = _NoAnswer(f"the {source} was cancelled")
    except Exception as exc:
        if handler_fn is not None:  # the operator's own code: the log gets the details
            logger.warning("[%s] the %s failed", profile.name, source, exc_info=True)
        response = _NoAnswer(f"the {source} failed ({type(exc).__name__})")
    finally:
        # The run is being stopped, whatever the handler made of it: it may
        # have caught the cancellation and raised or answered something else.
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError

    if not isinstance(response, (ApprovalResponse, _NoAnswer)):
        response = _NoAnswer(f"the {source}'s answer was not an ApprovalResponse "
                             f"({type(response).__name__})")
    if isinstance(response, _NoAnswer):
        logger.warning("[%s] Tool '%s' was not run: no approval was received: %s",
                       profile.name, tool_name, response.reason)
        raise ApprovalFailed(tool_name, response.reason)

    if response.approved is not True:
        raise ApprovalDenied(
            f"Tool call '{tool_name}' was not approved."
            + (f" Reason: {response.prompt}" if response.prompt else "")
        )
    return response


async def _ask_handler(handler_fn: Any, request: ApprovalRequest) -> Any:
    try:
        return await handler_fn(request)
    except ModelRetry as exc:  # its own way to refuse, with its own words
        raise ApprovalDenied(exc.message) from exc


# Raised before anything was sent. After any other error the webhook may have
# the request, and a person may be answering it.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)


async def _ask_webhook(url: str, request: ApprovalRequest) -> ApprovalResponse | _NoAnswer:
    """The webhook's answer. A failure is blamed on the step it happened in."""
    asked = request.model_dump()
    try:
        httpx.Request("POST", url, json=asked)  # only to see that it can be made
        client = httpx.AsyncClient()
    except Exception as exc:
        return _NoAnswer("nobody was asked: the request to the approval webhook could not be made "
                         f"({type(exc).__name__})")
    try:
        async with client as http:
            answer = await http.post(url, json=asked)
    except _NOT_SENT as exc:
        return _NoAnswer("nobody was asked: the approval webhook could not be reached "
                         f"({type(exc).__name__})")
    except httpx.TimeoutException as exc:
        return _NoAnswer(f"the approval webhook did not answer in time ({type(exc).__name__})")
    except Exception as exc:
        return _NoAnswer(f"the approval webhook gave no readable answer ({type(exc).__name__})")
    if not answer.is_success:
        return _NoAnswer(f"the approval webhook answered HTTP {answer.status_code}")
    try:
        return ApprovalResponse.model_validate(answer.json())
    except Exception:  # not JSON, or not an ApprovalResponse
        return _NoAnswer("the approval webhook's answer was not a valid approval")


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
        failures = approval_failures.get()
        if isinstance(exc, ApprovalFailed) and failures is not None and call_id:
            failures[call_id] = exc.reason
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
