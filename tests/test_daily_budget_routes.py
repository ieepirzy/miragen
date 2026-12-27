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
    assert "200/100" in answer.json()["detail"] and "00:00 UTC" in answer.json()["detail"]
    # No record, no model, and no slot that stays taken.
    assert len(store.list()) == 1 and asked == []
    assert app_module._active_runs == 0 and not app_module._busy_instances


async def test_a_stream_within_the_budget_goes_through(world):
    c, _store, asked, spend = world
    spend(15)
    answer = await c.post("/run/stream", json={"prompt": "hi"})
    assert answer.status_code == 200 and asked == ["stream"]
    assert "data: hello" in answer.text and "[DONE]" in answer.text


async def test_a_stream_is_refused_while_a_running_one_holds_the_rest_of_the_budget(
        world, monkeypatch):
    """As with /run/async: without tokens_per_run nobody knows how much the
    running one will use, so all that is left is held for it."""
    c, _store, _asked, _spend = world
    started, go_on = asyncio.Event(), asyncio.Event()

    async def stream(_messages, _info):
        if not started.is_set():  # only the first one waits
            started.set()
            await go_on.wait()
        yield "hello"

    monkeypatch.setattr(app_module, "_agent", Agent(FunctionModel(stream_function=stream)))
    first = asyncio.create_task(c.post("/run/stream", json={"prompt": "hi"}))
    async with asyncio.timeout(10):
        await started.wait()
    second = await c.post("/run/stream", json={"prompt": "hi"})
    go_on.set()
    assert (await first).status_code == 200
    assert second.status_code == 429 and "100/100" in second.json()["detail"]
