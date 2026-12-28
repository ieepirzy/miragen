"""One running turn per conversation, whichever route starts it. A launch that
asks for history and names no instance converses with `default`, so it takes
that instance's lock like every other turn there."""

from __future__ import annotations

import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

import miragen.app as app_module
from miragen.models import AgentProfile
from miragen.runs import RunStore


def prompts(messages) -> list[str]:
    return [p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)]


class Model:
    """Answers each prompt once its gate is open, and says when it was asked."""

    def __init__(self):
        self.asked: dict[str, asyncio.Event] = {}
        self.gates: dict[str, asyncio.Event] = {}

    def event(self, table: dict[str, asyncio.Event], prompt: str) -> asyncio.Event:
        return table.setdefault(prompt, asyncio.Event())

    async def reply(self, messages, _info):
        prompt = prompts(messages)[-1]
        self.event(self.asked, prompt).set()
        await self.event(self.gates, prompt).wait()
        return ModelResponse(parts=[TextPart(f"answer to {prompt}")])

    async def was_asked(self, prompt: str) -> None:
        async with asyncio.timeout(10):
            await self.event(self.asked, prompt).wait()

    def answer(self, prompt: str) -> None:
        self.event(self.gates, prompt).set()


@pytest.fixture
async def world(tmp_path, monkeypatch):
    model = Model()
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_profile", AgentProfile.model_validate({
        "name": "a", "mode": "interactive", "inject_timestamp": False,
        "triggers": [{"type": "http"}],
        "spec": {"model": "test", "instructions": "hi"}}))
    monkeypatch.setattr(app_module, "_agent", Agent(FunctionModel(model.reply)))
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
        yield c, model


async def ended(c, run_id: str) -> dict:
    async with asyncio.timeout(10):
        while (record := (await c.get(f"/runs/{run_id}")).json())["status"] == "running":
            await asyncio.sleep(0.01)
    return record


async def accepted(c, body: dict) -> str:
    """Launch, coming back later for as long as the answer is 429."""
    async with asyncio.timeout(10):
        while (response := await c.post("/runs", json=body)).status_code == 429:
            await asyncio.sleep(0.01)
    return response.json()["run_id"]


def launch(prompt: str, **over) -> dict:
    return {"prompt": prompt, "idempotency_key": prompt, "use_history": True, **over}


async def test_two_overlapping_launches_both_stay_in_the_conversation(world):
    """Before: both ran at once, each from the history it had read at its
    start, and the one that ended last wrote the other's turn away."""
    c, model = world
    first = await accepted(c, launch("P1"))
    await model.was_asked("P1")
    if (await c.post("/runs", json=launch("P2"))).status_code == 202:
        await model.was_asked("P2")  # it was let in: both are running
    model.answer("P1")
    await ended(c, first)
    second = await accepted(c, launch("P2"))
    model.answer("P2")
    assert (await ended(c, second))["status"] == "succeeded"
    assert prompts(app_module._load_history_messages("default")) == ["P1", "P2"]


async def test_the_second_launch_is_told_to_wait_and_leaves_no_record(world):
    c, model = world
    first = await c.post("/runs", json=launch("P1"))
    await model.was_asked("P1")
    refused = await c.post("/runs", json=launch("P2"))
    assert refused.status_code == 429 and "'default'" in refused.json()["detail"]
    assert int(refused.headers["Retry-After"]) > 0
    # The first one's key still answers with the first run, not with a 429.
    again = await c.post("/runs", json=launch("P1"))
    assert again.status_code == 200 and again.json()["run_id"] == first.json()["run_id"]
    assert [r.run_id for r in app_module._run_store.list()] == [first.json()["run_id"]]
    model.answer("P1")
    record = await ended(c, first.json()["run_id"])
    assert record["instance"] == "default"  # as /run records it
    # ... and the conversation is free again.
    model.answer("P2")
    assert (await ended(c, await accepted(c, launch("P2"))))["status"] == "succeeded"


async def test_the_run_itself_belongs_to_the_conversation_it_uses(world, monkeypatch):
    """Tools read it off the run: a wake-up, say, is booked for it."""
    c, _model = world
    seen = []

    def where() -> str:
        seen.append(app_module._current_instance.get())
        return "here"

    async def ask_where(messages, _info):
        return ModelResponse(parts=[
            ToolCallPart("where", {}) if len(messages) == 1 else TextPart("done")])

    monkeypatch.setattr(app_module, "_agent", Agent(FunctionModel(ask_where), tools=[where]))
    record = await ended(c, await accepted(c, launch("P1")))
    assert record["status"] == "succeeded" and seen == ["default"]


async def test_a_launch_whose_record_cannot_be_written_frees_the_conversation(world, monkeypatch):
    """Else `default` would answer 429 until a restart."""
    c, model = world
    with monkeypatch.context() as broken:
        def disk_full(**_kw):
            raise OSError("disk full")

        broken.setattr(app_module._run_store, "start", disk_full)
        with pytest.raises(OSError, match="disk full"):
            await c.post("/runs", json=launch("P1"))
    model.answer("P2")
    second = await c.post("/runs", json=launch("P2"))
    assert second.status_code == 202
    assert (await ended(c, second.json()["run_id"]))["status"] == "succeeded"


async def test_launches_that_share_no_conversation_still_overlap(world):
    c, model = world
    bodies = [launch("P1"), launch("P2", instance="other"),
              launch("P3", use_history=False), launch("P4", use_history=False)]
    started = [await c.post("/runs", json=body) for body in bodies]
    assert [r.status_code for r in started] == [202] * 4
    for body in bodies:
        await model.was_asked(body["prompt"])
        model.answer(body["prompt"])
    records = [await ended(c, r.json()["run_id"]) for r in started]
    assert [r["instance"] for r in records] == ["default", "other", None, None]


@pytest.mark.parametrize("path, body", [
    ("/run", {"prompt": "p", "use_history": True}),
    ("/run/async", {"prompt": "p", "use_history": True}),
    ("/run/stream", {"prompt": "p", "use_history": True}),
    ("/runs", launch("p")),
    ("/runs", launch("p", instance="default", use_history=False)),
    ("/instances/default/turns", {"prompt": "p", "idempotency_key": "p"}),
])
async def test_every_route_into_a_busy_conversation_answers_429(world, path, body):
    c, model = world
    app_module._busy_instances.add("default")
    response = await c.post(path, json=body)
    assert response.status_code == 429 and response.headers["Retry-After"]
    assert not model.asked and app_module._run_store.list() == []


async def test_a_scheduled_fire_into_a_busy_conversation_is_skipped(world):
    _c, model = world
    app_module._busy_instances.add("default")
    await app_module.run_agent_scheduled("p", trigger="managed", instance="default")
    assert not model.asked and app_module._run_store.list() == []
