"""The daily budget is checked before every run, whichever route starts it
(README, "Budgets"). What counts towards it is in tests/test_budget_tokens.py."""

from __future__ import annotations

import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

import miragen.app as app_module
from miragen.models import AgentProfile, RunUsage
from miragen.runs import RunStore


@pytest.fixture
async def world(tmp_path, monkeypatch):
    """(client, run store, what the model was asked, spend(tokens)): an agent
    with 100 tokens a day."""
    asked = []

    async def answer(_messages, _info):
        asked.append("run")
        return ModelResponse(parts=[TextPart("hello")])

    async def stream(_messages, _info):
        asked.append("stream")
        yield "hello"

    store = RunStore(root=tmp_path / "runs")
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", store)
    monkeypatch.setattr(app_module, "_profile", AgentProfile.model_validate({
        "name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "test", "instructions": "hi"}, "limits": {"tokens_per_day": 100}}))
    monkeypatch.setattr(app_module, "_agent",
                        Agent(FunctionModel(answer, stream_function=stream)))

    def spend(tokens: int) -> None:
        run = store.start(agent_name="a", trigger="http", prompt="earlier")
        store.finish(run, status="succeeded",
                     usage=RunUsage(requests=1, input_tokens=tokens, output_tokens=0))

    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
        yield c, store, asked, spend


@pytest.mark.parametrize("path, body", [
    ("/run", {}), ("/run/async", {}), ("/run/stream", {}),
    ("/runs", {"idempotency_key": "k"}), ("/instances/chat/turns", {"idempotency_key": "k"}),
])
async def test_a_spent_budget_refuses_the_run_before_it_starts(world, path, body):
    """/run/stream didn't look: it answered 200 and asked the model."""
    c, store, asked, spend = world
    spend(200)
    answer = await c.post(path, json={"prompt": "hi", **body})
    assert answer.status_code == 429
    assert answer.headers["content-type"] == "application/json"  # not an open stream
    assert answer.json()["detail"] == (
        "daily token budget exceeded (200/100 tokens), resets at 00:00 UTC")
    # No record, no model, and no slot that stays taken.
    assert len(store.list()) == 1 and asked == []
    assert app_module._active_runs == 0 and not app_module._busy_instances


async def test_a_budget_spent_to_the_last_token_is_not_called_held(world):
    c, _store, asked, spend = world
    spend(100)
    answer = await c.post("/run/stream", json={"prompt": "hi"})
    assert answer.status_code == 429 and asked == []
    assert answer.json()["detail"] == (
        "daily token budget exceeded (100/100 tokens), resets at 00:00 UTC")


async def test_a_stream_within_the_budget_goes_through(world):
    c, _store, asked, spend = world
    spend(15)
    answer = await c.post("/run/stream", json={"prompt": "hi"})
    assert answer.status_code == 200 and asked == ["stream"]
    assert "data: hello" in answer.text and "[DONE]" in answer.text


@pytest.mark.parametrize("per_run, at_once, held", [(None, 1, 985), (400, 3, 1200)])
async def test_nothing_starts_while_running_streams_hold_the_rest_of_the_budget(
        world, monkeypatch, per_run, at_once, held):
    """As with /run/async. Without tokens_per_run nobody knows how much a
    running one will use, so all that is left is held for it."""
    c, store, _asked, spend = world
    spend(15)
    monkeypatch.setattr(app_module._profile.limits, "tokens_per_day", 1000)
    monkeypatch.setattr(app_module._profile.limits, "tokens_per_run", per_run)
    started, go_on = asyncio.Semaphore(0), asyncio.Event()

    async def stream(_messages, _info):
        started.release()
        await go_on.wait()
        yield "hello"

    monkeypatch.setattr(app_module, "_agent", Agent(FunctionModel(stream_function=stream)))
    running = []
    async with asyncio.timeout(10):
        for _ in range(at_once):
            running.append(asyncio.create_task(c.post("/run/stream", json={"prompt": "hi"})))
            await started.acquire()
        refused = await c.post("/run/stream", json={"prompt": "hi"})
        await app_module.run_agent_scheduled("tick")
        assert "cron" not in {run.trigger for run in store.list()}
        go_on.set()
        assert [(await r).status_code for r in running] == [200] * at_once
    assert refused.status_code == 429
    assert refused.json()["detail"] == (
        f"daily token budget exceeded ({15 + held}/1000 tokens, {held} of them held for running "
        "runs: a retry can work once they have ended), resets at 00:00 UTC")
    assert (await c.post("/run/stream", json={"prompt": "hi"})).status_code == 200
