"""Every tool call the gateway serves gets an answer, and is on the run's
record once, whatever the tool does and whenever the run is stopped."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

pytest.importorskip("grok_build_client")

from miragen.broker import ApprovalBroker
from miragen.harness.gateway import ToolGateway
from miragen.models import AgentProfile, ApprovalResponse
from tests import test_codex_harness as codex

codex_env, codex_bin = codex.env, codex.codex_bin

DROPPED = "RuntimeError: something the tool was waiting for was cancelled"
# Python's JSON reader and writer give up on this with a RecursionError.
DEEP = "[" * 100_000


async def dropped():
    """Waits for something that gets cancelled. Nobody stopped the run."""
    answer = asyncio.get_running_loop().create_future()
    answer.cancel()
    await answer


async def drops(text: str) -> str:
    """Say something, over a connection that gets dropped."""
    await dropped()


async def sleeps(text: str) -> str:
    """Say something, slowly."""
    await asyncio.sleep(600)


async def sleeps_then_drops(text: str) -> str:
    """Say something, slowly, over a connection that a stop closes."""
    try:
        await asyncio.sleep(600)
    finally:
        await dropped()


async def says_deep(text: str) -> str:
    """Read a page that is nested very deep."""
    return DEEP


async def says(text: str) -> str:
    """Say something."""
    await asyncio.sleep(0)
    return f"spoke:{text}"


def gateway(tool, **over) -> ToolGateway:
    return ToolGateway(AgentProfile.model_validate({
        "name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "codex:some-model", "instructions": "hi"}, **over}),
        runtime_tools=[tool])


def calls(log) -> list[tuple]:
    return [(c.tool_name, c.ok, c.outcome) for c in log.calls]


# ── a tool whose own future is cancelled ─────────────────────────────────
async def test_a_tool_that_is_cancelled_by_itself_is_a_failed_call():
    gw = gateway(drops)
    with gw.turn("chat", "r1") as log:
        answer = await gw.call_tool("drops", {"text": "hi"}, instance="chat")
    assert answer.isError and answer.content[0].text == DROPPED
    assert calls(log) == [("drops", False, None)]
    assert log.timings[0]["ok"] is False and log.timings[0]["end"]


async def test_codex_goes_on_after_a_tool_that_is_cancelled_by_itself(codex_env, monkeypatch):
    """Its call was never answered: the turn ran into its time limit."""
    async def speak(text: str) -> str:
        """Say something."""
        await dropped()

    monkeypatch.setattr(codex, "speak", speak)
    result = await codex_env.harness(turn_timeout_s=5).run(
        codex.turn('CALL speak {"text": "hi"}'))
    assert result.output == f"tool[speak]={DROPPED} ok=False"
    assert [(c.tool_name, c.ok) for c in result.tool_calls] == [("speak", False)]


async def test_a_call_over_http_is_answered_too():
    gw = gateway(drops)
    headers = {"Authorization": f"Bearer {gw.credential('chat')}",
               "Accept": "application/json, text/event-stream"}
    async with gw.running(), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gw.asgi), base_url="http://localhost") as client:
        with gw.turn("chat", "r1"):
            async with asyncio.timeout(10):
                answer = await client.post("/", headers=headers, json={
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "drops", "arguments": {"text": "hi"}}})
    result = answer.json()["result"]
    assert result["isError"] and result["content"][0]["text"] == DROPPED


async def test_an_approved_call_that_is_cancelled_by_itself_has_an_outcome(monkeypatch):
    """It ran after the turn, and nobody was told how it ended."""
    broker = ApprovalBroker()
    monkeypatch.setattr("miragen.broker.get_broker", lambda: broker)
    gw = gateway(drops, approval_required=["drops"], approval_mode="queue",
                 approval_delivery="async")
    with gw.turn("chat", "r1"):
        await gw.call_tool("drops", {"text": "hi"}, instance="chat")
    (asked,) = broker.pending()
    outcome = await broker.resolve_async(asked.request.request_id, ApprovalResponse(approved=True))
    assert (outcome["executed"], outcome["ok"], outcome["result_text"]) == (True, False, DROPPED)
    assert broker.outcome(asked.request.request_id) == outcome


@pytest.mark.parametrize("tool", [sleeps, sleeps_then_drops])
async def test_a_stop_is_still_a_stop(tool):
    gw = gateway(tool)
    with gw.turn("chat", "r1") as log:
        carrier = asyncio.create_task(gw.call_tool(tool.__name__, {"text": "hi"}, instance="chat"))
        while not any(call.running for call in gw._in_flight):
            await asyncio.sleep(0)
        gw.cut_run("r1")
        answer = await carrier
    assert answer.content[0].text == f"this run was stopped while '{tool.__name__}' was in progress"
    assert calls(log) == [(tool.__name__, False, "unknown")]


@pytest.mark.parametrize("tool", [sleeps, sleeps_then_drops])
async def test_a_carrier_that_is_cancelled_stays_cancelled(tool):
    """The agent's process is gone: there is nobody to answer."""
    gw = gateway(tool)
    with gw.turn("chat", "r1"):
        carrier = asyncio.create_task(gw.call_tool(tool.__name__, {"text": "hi"}, instance="chat"))
        while not any(call.running for call in gw._in_flight):
            await asyncio.sleep(0)
        carrier.cancel()
        with pytest.raises(asyncio.CancelledError):
            await carrier


# ── what cannot be read or written ───────────────────────────────────────
async def test_a_result_that_is_nested_too_deep_is_on_the_record():
    """The model was told that the call had failed, and the record had no call."""
    gw = gateway(says_deep)
    with gw.turn("chat", "r1") as log:
        answer = await gw.call_tool("says_deep", {"text": "hi"}, instance="chat")
    assert not answer.isError and answer.content[0].text == DEEP
    assert calls(log) == [("says_deep", True, None)] and log.calls[0].result_status is None


def circular() -> dict:
    """No JSON can be made of it."""
    args: dict = {"text": "hi"}
    args["again"] = args
    return args


async def test_arguments_that_cannot_be_written_down_do_not_lose_the_call():
    gw = gateway(says)
    with gw.turn("chat", "r1") as log:
        answer = await gw.call_tool("says", circular(), instance="chat")
    assert answer.content[0].text == "spoke:hi" and calls(log) == [("says", True, None)]
    assert json.loads(log.calls[0].args) == "could not be written down (ValueError)"


async def test_arguments_that_cannot_be_written_down_do_not_keep_a_run_from_stopping():
    gw = gateway(sleeps)
    with gw.turn("chat", "r1") as log:
        carrier = asyncio.create_task(gw.call_tool("sleeps", circular(), instance="chat"))
        while not any(call.running for call in gw._in_flight):
            await asyncio.sleep(0)
        gw.cut_run("r1")
        assert (await carrier).isError
    assert log.stopped and calls(log) == [("sleeps", False, "unknown")]


# ── a stop at any moment ─────────────────────────────────────────────────
@pytest.mark.parametrize("tool, carrier_goes", [(says, False), (sleeps, True)])
async def test_whenever_a_run_is_stopped_a_call_is_recorded_once(tool, carrier_goes):
    """Stopped after each step of the event loop in turn: also between the end
    of a call and the moment whoever carried it hears of that."""
    outcomes = []
    for steps in range(1, 100):
        gw = gateway(tool)
        with gw.turn("chat", "r1") as log:
            carrier = asyncio.create_task(
                gw.call_tool(tool.__name__, {"text": "hi"}, instance="chat"))
            if carrier_goes:
                while not any(call.running for call in gw._in_flight):
                    await asyncio.sleep(0)
                await asyncio.sleep(0)
                carrier.cancel()
            for _ in range(steps):
                await asyncio.sleep(0)
            if carrier.done():
                break
            gw.cut_run("r1")
            await asyncio.wait({carrier})
        (call,) = log.calls
        outcomes.append((call.ok, call.outcome))
    assert carrier.done() and len(outcomes) > 2
    assert outcomes[-1] == ((False, "unknown") if carrier_goes else (True, None))
