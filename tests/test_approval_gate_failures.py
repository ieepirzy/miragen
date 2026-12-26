"""An approval gate that fails instead of answering: the handler crashes, the
webhook is down, the answer is nonsense. The call must not run, the model and
the run record must say so, and neither may repeat the failure's own text:
it can hold the webhook's address or what the tool was called with."""

from __future__ import annotations

import asyncio
import functools
import json
import logging

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, RetryPromptPart, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import miragen.factory as factory_module
from miragen.approval import ApprovalDenied, ApprovalFailed, decide_approval
from miragen.events import write_model_turn_events
from miragen.factory import build_agent, register_approval_handler
from miragen.harness.gateway import ToolGateway
from miragen.models import AgentProfile, ApprovalResponse
from miragen.runs import extract_run_details

SECRET = "s3cr3t-token"
WEBHOOK = f"https://approvals.example.com/hook/{SECRET}"


def profile(model: str = "grok-build:grok-4.6", **over) -> AgentProfile:
    return AgentProfile.model_validate({
        "name": "g", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": model, "instructions": "hi"},
        "approval_required": ["send"], **over})


@pytest.fixture(autouse=True)
def no_handler(monkeypatch):
    monkeypatch.setattr(factory_module, "_approval_handler", None)


@pytest.fixture
def webhook(monkeypatch):
    """Answers the approval webhook with `answer(request)`, off the network."""
    def install(answer):
        monkeypatch.setattr("miragen.approval.httpx.AsyncClient", functools.partial(
            httpx.AsyncClient, transport=httpx.MockTransport(answer)))
    return install


class Sender:
    """The gated tool, and what it was called with."""

    def __init__(self):
        self.sent: list[str] = []

    def tool(self):
        def send(text: str) -> str:
            """Send a text."""
            self.sent.append(text)
            return "sent"
        return send


async def crash(_request):
    raise KeyError(f"no route for {SECRET}")


async def unreachable(_request):
    raise httpx.ConnectError(f"no route to {WEBHOOK}")


async def answers_true(_request):
    return True


async def answers_nothing(_request):
    return None


def refuse_connection(request):
    raise httpx.ConnectError(f"cannot connect to {request.url}")


def too_slow(request):
    raise httpx.ReadTimeout(f"timed out reading {request.url}")


# What goes wrong, and what the model and the record are told about it.
HANDLERS = [
    pytest.param(crash, "the approval handler failed (KeyError)", id="crash"),
    pytest.param(unreachable, "the approval handler failed (ConnectError)", id="its-own-http"),
    pytest.param(answers_true, "the approval handler's answer was not an ApprovalResponse (bool)",
                 id="true"),
    pytest.param(answers_nothing,
                 "the approval handler's answer was not an ApprovalResponse (NoneType)", id="none"),
]
NOT_AN_ANSWER = "the approval webhook's answer was not a valid approval"
WEBHOOKS = [
    pytest.param(refuse_connection, "the approval webhook could not be reached (ConnectError)",
                 id="down"),
    pytest.param(too_slow, "the approval webhook could not be reached (ReadTimeout)", id="timeout"),
    pytest.param(lambda r: httpx.Response(500, text=SECRET),
                 "the approval webhook answered HTTP 500", id="500"),
    pytest.param(lambda r: httpx.Response(302, headers={"location": WEBHOOK}),
                 "the approval webhook answered HTTP 302", id="redirect"),
    pytest.param(lambda r: httpx.Response(200, text=f"<html>{SECRET}"), NOT_AN_ANSWER, id="html"),
    pytest.param(lambda r: httpx.Response(200, json=[SECRET]), NOT_AN_ANSWER, id="list"),
    pytest.param(lambda r: httpx.Response(200, json={"approved": SECRET}), NOT_AN_ANSWER,
                 id="nonsense"),
    pytest.param(lambda r: httpx.Response(200, json={"ok": True}), NOT_AN_ANSWER, id="no-verdict"),
]


async def through_the_gateway(prof: AgentProfile):
    """(what the model is told, the run's tool-call records, what was sent)"""
    sender = Sender()
    gw = ToolGateway(prof, runtime_tools=[sender.tool()])
    with gw.turn("inst", "r") as log:
        result = await gw.call_tool("send", {"text": SECRET}, instance="inst")
    assert result.isError
    return "".join(c.text for c in result.content), log.calls, sender.sent


def _model(seen: list):
    def answer(messages, _info):
        seen.extend(p for p in messages[-1].parts if isinstance(p, RetryPromptPart))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("send", {"text": SECRET})])
        return ModelResponse(parts=[TextPart("carried on")])
    return FunctionModel(answer)


async def through_an_api_model(prof: AgentProfile):
    sender = Sender()
    told: list[RetryPromptPart] = []
    agent, _limits = build_agent(prof, extra_tools=[sender.tool()])
    result = await agent.run("go", model=_model(told))
    assert result.output == "carried on"  # the run went on without the call
    _usage, calls = extract_run_details(result)
    return "".join(str(p.content) for p in told), calls, sender.sent


GATEWAY = (through_the_gateway, "grok-build:grok-4.6")
API_MODEL = (through_an_api_model, "test")
PATHS = pytest.mark.parametrize("path, model", [
    pytest.param(*GATEWAY, id="gateway"), pytest.param(*API_MODEL, id="api-model")])


def check(told, calls, sent, reason, caplog, *, recorded_reason):
    assert sent == []  # fail closed
    assert "Tool call 'send' was not run" in told and reason in told
    assert SECRET not in told and "approvals.example.com" not in told
    (call,) = calls
    assert (call.tool_name, call.ok) == ("send", False)
    if recorded_reason:
        assert (call.outcome, call.reason) == ("not_run", reason)
    # An operator can find it.
    assert any(r.name == "miragen.approval" and reason in r.getMessage()
               for r in caplog.records if r.levelno >= logging.WARNING)


@PATHS
@pytest.mark.parametrize("handler, reason", HANDLERS)
async def test_a_handler_that_fails_is_a_call_that_did_not_run(path, model, handler, reason, caplog):
    register_approval_handler(handler)
    told, calls, sent = await path(profile(model))
    check(told, calls, sent, reason, caplog, recorded_reason=path is through_the_gateway)


@PATHS
@pytest.mark.parametrize("answer, reason", WEBHOOKS)
async def test_a_webhook_that_fails_is_a_call_that_did_not_run(
        path, model, answer, reason, webhook, caplog):
    webhook(answer)
    told, calls, sent = await path(profile(model, approval_webhook=WEBHOOK))
    check(told, calls, sent, reason, caplog, recorded_reason=path is through_the_gateway)
    logged = [caplog.handler.format(r) for r in caplog.records if r.name.startswith("miragen")]
    assert not any(SECRET in line for line in logged)


async def test_the_runs_events_say_why_as_well(tmp_path):
    register_approval_handler(crash)
    _told, calls, _sent = await through_the_gateway(profile())
    write_model_turn_events(tmp_path / "events.jsonl", tool_calls=calls, output="done")
    item = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])["item"]
    assert (item["status"], item["outcome"], item["reason"]) == (
        "failed", "not_run", "the approval handler failed (KeyError)")


async def test_a_refusal_is_still_a_refusal(webhook):
    """A person's no keeps its own words and is not reported as a failure."""
    webhook(lambda r: httpx.Response(200, json={"approved": False, "prompt": "not today"}))
    told, (call,), sent = await through_the_gateway(profile(approval_webhook=WEBHOOK))
    assert sent == [] and "was not approved" in told and "not today" in told
    assert call.ok is False and call.reason is None


async def test_the_failure_is_a_denial_to_callers_and_hides_its_cause(webhook):
    """Everything that catches ApprovalDenied fails closed on it as well, and
    a traceback of it (a log line, a trace span) leaves out the cause."""
    webhook(refuse_connection)
    with pytest.raises(ApprovalDenied) as err:
        await decide_approval(profile(approval_webhook=WEBHOOK), "send", {"text": "x"})
    assert isinstance(err.value, ApprovalFailed)
    assert err.value.reason == "the approval webhook could not be reached (ConnectError)"
    assert err.value.__suppress_context__ and err.value.__cause__ is None


@PATHS
async def test_a_cancellation_while_waiting_stays_a_cancellation(path, model):
    waiting = asyncio.Event()

    async def never(_request):
        waiting.set()
        await asyncio.Event().wait()
        return ApprovalResponse(approved=True)

    register_approval_handler(never)
    task = asyncio.create_task(path(profile(model)))
    async with asyncio.timeout(10):
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
