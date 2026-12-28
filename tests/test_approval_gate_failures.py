"""An approval gate that fails instead of answering: the handler crashes, the
webhook is down, the answer is nonsense. The call must not run, the model and
the run record must say so, and neither may repeat the failure's own text:
it can hold the webhook's address or what the tool was called with."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from contextlib import suppress
from types import SimpleNamespace

import anyio
import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent, UnexpectedModelBehavior
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ModelResponse, RetryPromptPart, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

import miragen.app as app_module
import miragen.factory as factory_module
from miragen.approval import ApprovalDenied, ApprovalFailed, decide_approval
from miragen.events import events_path, write_model_turn_events
from miragen.factory import build_agent, register_approval_handler
from miragen.harness.base import HarnessTurn
from miragen.harness.gateway import ToolGateway
from miragen.harness.pydantic_ai import PydanticAIHarness
from miragen.models import AgentProfile, ApprovalResponse
from miragen.runs import RunStore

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


async def answers_something_like_it(_request):
    return SimpleNamespace(approved=True, prompt=None)


async def answers_a_yes_of_its_own(_request):
    return ApprovalResponse.model_construct(approved="yes", prompt=None)


async def cancelled_inside(_request):
    """What the handler waits for is cancelled, not the run."""
    waiting = asyncio.get_running_loop().create_future()
    waiting.cancel()
    await waiting


# What a handler can make of being cancelled.
def lets_go():
    raise asyncio.CancelledError


def raises_its_own():
    raise RuntimeError("the chat closed")


def refuses():
    raise ModelRetry("the chat closed")


def waits(waiting: asyncio.Event, on_cancel):
    """A handler that never gets an answer."""
    async def handler(_request):
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            waiting.clear()
            return on_cancel()
    return handler


def cancelled_webhook(_request):
    raise asyncio.CancelledError(SECRET)


def fails_with(error):
    def answer(request):
        raise error(f"{request.url}: {SECRET}")
    return answer


# What goes wrong, and what the model and the record are told about it.
HANDLERS = [
    pytest.param(crash, "the approval handler failed (KeyError)", id="crash"),
    pytest.param(unreachable, "the approval handler failed (ConnectError)", id="its-own-http"),
    pytest.param(answers_true, "the approval handler's answer was not an ApprovalResponse (bool)",
                 id="true"),
    pytest.param(answers_nothing,
                 "the approval handler's answer was not an ApprovalResponse (NoneType)", id="none"),
    pytest.param(answers_something_like_it,
                 "the approval handler's answer was not an ApprovalResponse (SimpleNamespace)",
                 id="look-alike"),
    pytest.param(cancelled_inside, "the approval handler was cancelled", id="cancelled"),
]
NOT_AN_ANSWER = "the approval webhook's answer was not a valid approval"
NOT_REACHED = "nobody was asked: the approval webhook could not be reached"
WEBHOOKS = [
    pytest.param(fails_with(httpx.ConnectError), f"{NOT_REACHED} (ConnectError)", id="down"),
    pytest.param(fails_with(httpx.ConnectTimeout), f"{NOT_REACHED} (ConnectTimeout)",
                 id="connect-timeout"),
    # From here on a person may be answering the request: no "nobody was asked".
    pytest.param(fails_with(httpx.ReadTimeout),
                 "the approval webhook did not answer in time (ReadTimeout)", id="read-timeout"),
    pytest.param(fails_with(httpx.ReadError),
                 "the approval webhook gave no readable answer (ReadError)", id="breaks-off"),
    pytest.param(fails_with(ValueError),
                 "the approval webhook gave no readable answer (ValueError)", id="odd-error"),
    pytest.param(cancelled_webhook, "the approval webhook was cancelled", id="cancelled"),
    pytest.param(lambda r: httpx.Response(500, text=SECRET),
                 "the approval webhook answered HTTP 500", id="500"),
    pytest.param(lambda r: httpx.Response(302, headers={"location": WEBHOOK}),
                 "the approval webhook answered HTTP 302", id="redirect"),
    pytest.param(lambda r: httpx.Response(200, text=f"<html>{SECRET}"), NOT_AN_ANSWER, id="html"),
    pytest.param(lambda r: httpx.Response(200, content=b"\xff\xfe" + SECRET.encode()),
                 NOT_AN_ANSWER, id="not-utf8"),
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
    assert result.isError is not log.calls[0].ok
    return "".join(c.text for c in result.content), log.calls, sender.sent


class Persistent:
    """Calls the gated tool `tries` times, then carries on without it. Keeps
    what the model was told."""

    def __init__(self, tries: int = 1):
        self.tries = tries
        self.told: list[str] = []

    def _next(self, messages) -> ToolCallPart | TextPart:
        self.told += [str(p.content) for p in messages[-1].parts if isinstance(p, RetryPromptPart)]
        done = sum(m.kind == "response" for m in messages)
        if done < self.tries:
            return ToolCallPart("send", {"text": SECRET}, tool_call_id=f"c{done}")
        return TextPart("carried on")

    def answer(self, messages, _info):
        return ModelResponse(parts=[self._next(messages)])

    async def stream(self, messages, _info):
        part = self._next(messages)
        if isinstance(part, TextPart):
            yield part.content
        else:
            yield {1: DeltaToolCall(part.tool_name, json.dumps(part.args),
                                    tool_call_id=part.tool_call_id)}


def api_harness(prof: AgentProfile, sender: Sender, model: Persistent) -> PydanticAIHarness:
    agent, limits = build_agent(prof, extra_tools=[sender.tool()])
    agent.model = FunctionModel(model.answer, stream_function=model.stream)
    return PydanticAIHarness(agent, limits, build_run_agent=lambda *_: (agent, limits),
                             load_history=lambda _i: [], save_history=lambda *_: None)


def turn() -> HarnessTurn:
    return HarnessTurn(prompt="go", instance="inst", use_history=False, run_id="r")


async def through_an_api_model(prof: AgentProfile):
    sender, model = Sender(), Persistent()
    result = await api_harness(prof, sender, model).run(turn())
    assert result.output == "carried on"  # the run went on without the call
    return "".join(model.told), result.tool_calls, sender.sent


async def through_a_streaming_api_model(prof: AgentProfile):
    sender, model = Sender(), Persistent()
    async with api_harness(prof, sender, model).stream(turn()) as stream:
        async for _ in stream:
            pass
    return "".join(model.told), stream.result.tool_calls, sender.sent


GATEWAY = (through_the_gateway, "grok-build:grok-4.6")
API_MODEL = (through_an_api_model, "test")
PATHS = pytest.mark.parametrize("path, model", [
    pytest.param(*GATEWAY, id="gateway"), pytest.param(*API_MODEL, id="api-model"),
    pytest.param(through_a_streaming_api_model, "test", id="api-model-stream")])


def check(told, calls, sent, reason, caplog):
    assert sent == []  # fail closed
    assert "Tool call 'send' was not run" in told and reason in told
    assert SECRET not in told and "approvals.example.com" not in told
    (call,) = calls
    assert (call.tool_name, call.ok) == ("send", False)
    assert (call.outcome, call.reason) == ("not_run", reason)
    # An operator can find it.
    assert any(r.name == "miragen.approval" and reason in r.getMessage()
               for r in caplog.records if r.levelno >= logging.WARNING)


@PATHS
@pytest.mark.parametrize("handler, reason", HANDLERS)
async def test_a_handler_that_fails_is_a_call_that_did_not_run(path, model, handler, reason, caplog):
    register_approval_handler(handler)
    told, calls, sent = await path(profile(model))
    check(told, calls, sent, reason, caplog)


@PATHS
@pytest.mark.parametrize("answer, reason", WEBHOOKS)
async def test_a_webhook_that_fails_is_a_call_that_did_not_run(
        path, model, answer, reason, webhook, caplog):
    webhook(answer)
    told, calls, sent = await path(profile(model, approval_webhook=WEBHOOK))
    check(told, calls, sent, reason, caplog)
    logged = [caplog.handler.format(r) for r in caplog.records if r.name.startswith("miragen")]
    assert not any(SECRET in line for line in logged)


async def test_the_runs_events_say_why_as_well(tmp_path):
    register_approval_handler(crash)
    _told, calls, _sent = await through_the_gateway(profile())
    write_model_turn_events(tmp_path / "events.jsonl", tool_calls=calls, output="done")
    item = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])["item"]
    assert (item["status"], item["outcome"], item["reason"]) == (
        "failed", "not_run", "the approval handler failed (KeyError)")


@PATHS
async def test_a_refusal_is_still_a_refusal(path, model, webhook):
    """A person's no keeps its own words and is not reported as a failure."""
    webhook(lambda r: httpx.Response(200, json={"approved": False, "prompt": "not today"}))
    told, (call,), sent = await path(profile(model, approval_webhook=WEBHOOK))
    assert sent == [] and "was not approved" in told and "not today" in told
    assert (call.ok, call.outcome, call.reason) == (False, None, None)


@PATHS
async def test_a_handler_can_refuse_with_a_model_retry(path, model):
    async def refuse(_request):
        raise ModelRetry("ask again on Monday")

    register_approval_handler(refuse)
    told, (call,), sent = await path(profile(model))
    assert sent == [] and "ask again on Monday" in told and "no approval was received" not in told
    assert (call.ok, call.outcome, call.reason) == (False, None, None)


@PATHS
async def test_only_true_is_a_yes(path, model):
    register_approval_handler(answers_a_yes_of_its_own)
    told, (call,), sent = await path(profile(model))
    assert sent == [] and "was not approved" in told and call.ok is False


@PATHS
async def test_a_handlers_own_time_limits_are_not_a_stop(path, model):
    """They cancel the task too, and take it back."""
    async def asks_twice(_request):
        with anyio.move_on_after(0.01):
            await asyncio.Event().wait()
        with suppress(TimeoutError):
            async with asyncio.timeout(0.01):
                await asyncio.Event().wait()
        return ApprovalResponse(approved=False, prompt="nobody was in")

    register_approval_handler(asks_twice)
    told, (call,), sent = await path(profile(model))
    assert sent == [] and "nobody was in" in told and call.reason is None


async def runs_out_of_time():
    """Some libraries cancel the task for a time limit of their own and never
    take it back."""
    asyncio.current_task().cancel()
    with suppress(asyncio.CancelledError):
        await asyncio.Event().wait()


@PATHS
@pytest.mark.parametrize("approved", [True, False])
async def test_an_answer_after_such_a_limit_counts(path, model, approved):
    async def handler(_request):
        await runs_out_of_time()
        return ApprovalResponse(approved=approved, prompt="asked again")

    register_approval_handler(handler)
    told, (call,), sent = await path(profile(model))
    assert sent == ([SECRET] if approved else [])
    assert call.ok is approved and call.reason is None
    assert approved or "asked again" in told


@PATHS
async def test_a_stop_after_such_a_limit_is_still_a_stop(path, model):
    waiting = asyncio.Event()
    waits_for_an_answer = waits(waiting, lambda: ApprovalResponse(approved=True))

    async def handler(request):
        await runs_out_of_time()
        return await waits_for_an_answer(request)

    register_approval_handler(handler)
    task = asyncio.create_task(path(profile(model)))
    async with asyncio.timeout(10):
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not waiting.is_set()  # the handler was told


async def test_a_client_that_cannot_be_built_asked_nobody(monkeypatch):
    def broken(**_kw):
        raise OSError(SECRET)

    monkeypatch.setattr("miragen.approval.httpx.AsyncClient", broken)
    with pytest.raises(ApprovalFailed) as err:
        await decide_approval(profile(approval_webhook=WEBHOOK), "send", {"text": "x"})
    assert err.value.reason == ("nobody was asked: the request to the approval webhook could not "
                                "be made (OSError)")


async def test_a_request_that_cannot_be_made_asked_nobody(webhook):
    asked = []
    webhook(lambda r: asked.append(r) or httpx.Response(200, json={"approved": True}))
    with pytest.raises(ApprovalFailed) as err:  # JSON has no NaN
        await decide_approval(profile(approval_webhook=WEBHOOK), "send", {"text": float("nan")})
    assert asked == []
    assert err.value.reason == ("nobody was asked: the request to the approval webhook could not "
                                "be made (ValueError)")


@pytest.mark.parametrize("streaming", [False, True])
async def test_a_run_that_ran_out_of_retries_says_what_was_missing(streaming):
    register_approval_handler(crash)
    sender = Sender()
    harness = api_harness(profile("test"), sender, Persistent(tries=9))
    with pytest.raises(UnexpectedModelBehavior) as err:
        if streaming:
            async with harness.stream(turn()):
                pass
        else:
            await harness.run(turn())
    assert "exceeded max retries" in str(err.value) and sender.sent == []
    assert "no approval was received (the approval handler failed (KeyError))" in str(err.value)
    assert SECRET not in str(err.value)


async def test_a_refusal_that_ran_out_of_retries_is_no_failed_approval():
    async def refuse(_request):
        return ApprovalResponse(approved=False)

    register_approval_handler(refuse)
    with pytest.raises(UnexpectedModelBehavior) as err:
        await api_harness(profile("test"), Sender(), Persistent(tries=9)).run(turn())
    assert "no approval was received" not in str(err.value)


async def test_a_failed_approval_is_only_on_its_own_run():
    """The reasons of one turn are gone in the next, whatever its call ids."""
    register_approval_handler(crash)
    harness = api_harness(profile("test"), sender := Sender(), Persistent())
    (failed,) = (await harness._run(turn())).tool_calls

    async def approve(_request):
        return ApprovalResponse(approved=True)

    register_approval_handler(approve)
    (ran,) = (await harness._run(turn())).tool_calls
    assert failed.outcome == "not_run" and sender.sent == [SECRET]
    assert (ran.ok, ran.outcome, ran.reason) == (True, None, None)


@pytest.fixture
async def app(tmp_path, monkeypatch):
    """`POST path` on an agent with the gated tool: (record, its events).
    `until`: stop the run once this is set."""
    async def post(path: str, tries: int, until: asyncio.Event | None = None):
        prof = profile("test")
        harness = api_harness(prof, Sender(), Persistent(tries))
        monkeypatch.setattr(app_module, "_profile", prof)
        monkeypatch.setattr(app_module, "_harness", harness)
        async with asyncio.timeout(10):
            asked = asyncio.create_task(client.post(path, json={"prompt": "go"}))
            if until is not None:
                await until.wait()
                await client.post(f"/runs/{app_module._run_store.list()[0].run_id}/abandon")
            await asked
            while (run := app_module._run_store.list()[0]).status == "running":
                await asyncio.sleep(0.01)
        lines = events_path(app_module._run_store.root, run.run_id).read_text().splitlines()
        return app_module._run_store.get(run.run_id), [json.loads(line) for line in lines]

    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    async with AsyncClient(transport=ASGITransport(app=app_module.app, raise_app_exceptions=False),
                           base_url="http://t") as client:
        yield post


@pytest.mark.parametrize("path", ["/run", "/run/async", "/run/stream"])
async def test_a_cancelled_handler_does_not_leave_the_run_running(app, path):
    register_approval_handler(cancelled_inside)
    record, events = await app(path, tries=1)
    assert (record.status, record.output) == ("succeeded", "carried on")
    (call,) = record.tool_calls
    assert (call.outcome, call.reason) == ("not_run", "the approval handler was cancelled")
    assert (events[0]["item"]["outcome"], events[0]["item"]["reason"]) == (call.outcome, call.reason)


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
@pytest.mark.parametrize("on_cancel", [raises_its_own, refuses], ids=["raises", "refuses"])
async def test_a_stopped_run_ends_as_stopped_whatever_the_handler_makes_of_it(
        app, path, on_cancel):
    """With tools called one by one, it went on and ended `succeeded`."""
    waiting = asyncio.Event()
    register_approval_handler(waits(waiting, on_cancel))
    with Agent.parallel_tool_call_execution_mode("sequential"):
        record, events = await app(path, tries=1, until=waiting)
    assert (record.status, record.exit_reason) == ("abandoned", "cancelled")
    (call,) = record.tool_calls
    assert (call.ok, call.outcome, call.reason) == (False, "not_run", None)
    assert events[-1]["type"] == "turn.cancelled"


async def test_the_record_of_a_run_out_of_retries_says_what_was_missing(app):
    register_approval_handler(crash)
    record, _events = await app("/run", tries=9)
    assert record.status == "failed"
    assert "the approval handler failed (KeyError)" in record.error


async def test_the_failure_is_a_denial_to_callers_and_hides_its_cause(webhook):
    """Everything that catches ApprovalDenied fails closed on it as well, and
    a traceback of it (a log line, a trace span) leaves out the cause."""
    webhook(fails_with(httpx.ConnectError))
    with pytest.raises(ApprovalDenied) as err:
        await decide_approval(profile(approval_webhook=WEBHOOK), "send", {"text": "x"})
    assert isinstance(err.value, ApprovalFailed)
    assert err.value.reason == f"{NOT_REACHED} (ConnectError)"
    assert err.value.__context__ is None and err.value.__cause__ is None


@PATHS
@pytest.mark.parametrize("on_cancel", [
    lets_go, raises_its_own, refuses, lambda: None,
    lambda: ApprovalResponse(approved=False), lambda: ApprovalResponse(approved=True),
], ids=["passes-on", "raises", "refuses", "none", "says-no", "says-yes"])
async def test_a_stop_while_waiting_stays_a_stop(path, model, on_cancel):
    """Whatever the handler makes of being cancelled."""
    waiting = asyncio.Event()
    register_approval_handler(waits(waiting, on_cancel))
    task = asyncio.create_task(path(profile(model)))
    async with asyncio.timeout(10):
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not waiting.is_set()  # the handler was told
