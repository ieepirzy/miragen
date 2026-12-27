"""A run that ends with an error keeps what it had spent and done: usage, tool
calls, the text so far and why it ended, whichever way it was started. What
nobody can say stays unknown, never 0."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage

import miragen.app as app_module
from miragen.events import events_path
from miragen.factory import build_agent
from miragen.harness.base import HarnessResult
from miragen.models import AgentProfile, ToolCallRecord
from miragen.runs import RunStore

BOOM = "provider went away"


def look(path: str) -> str:
    """Look at a file."""
    if path == "/broken":
        raise OSError("disk error")
    return f"contents of {path}"


class Steps:
    """A scripted model: one step per request. An exception is raised, a
    response is given (streamed in two pieces when the run streams)."""

    def __init__(self, *steps):
        self.steps = list(steps)

    def _next(self):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def answer(self, _messages, _info):
        return self._next()

    async def stream(self, _messages, _info):
        for part in self._next().parts:
            if isinstance(part, TextPart):
                half = len(part.content) // 2
                yield part.content[:half]
                yield part.content[half:]
            else:
                yield {1: DeltaToolCall(part.tool_name, json.dumps(part.args), tool_call_id="c1")}


def says(*parts, tokens=(100, 10)) -> ModelResponse:
    return ModelResponse(parts=list(parts), usage=RequestUsage(
        input_tokens=tokens[0], output_tokens=tokens[1]))


LOOK = ToolCallPart("look", {"path": "/a"}, tool_call_id="c1")


@pytest.fixture
async def world(tmp_path, monkeypatch):
    def use(*steps, **profile):
        prof = AgentProfile.model_validate({
            "name": "a", "mode": "interactive", "inject_timestamp": False,
            "triggers": [{"type": "http"}],
            "spec": {"model": "test", "instructions": "hi"}, **profile})
        agent, limits = build_agent(prof, extra_tools=[look])
        model = Steps(*steps)
        agent.model = FunctionModel(model.answer, stream_function=model.stream)
        monkeypatch.setattr(app_module, "_profile", prof)
        monkeypatch.setattr(app_module, "_agent", agent)
        monkeypatch.setattr(app_module, "_limits", limits)

    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    async with AsyncClient(transport=ASGITransport(app=app_module.app, raise_app_exceptions=False),
                           base_url="http://t") as c:
        yield c, use


async def by_route(c, path: str) -> None:
    body = {"prompt": "go"}
    if path == "/runs":
        body["idempotency_key"] = "k"
    await c.post(path, json=body)


async def by_schedule(_c, _path) -> None:
    await app_module.run_agent_scheduled("go")


async def ending(c):
    """The run's record and events, once it has ended."""
    async with asyncio.timeout(10):
        while (record := app_module._run_store.list(limit=1)[0]).status == "running":
            await asyncio.sleep(0.01)
    record = app_module._run_store.get(record.run_id)
    path = events_path(app_module._run_store.root, record.run_id)
    return record, [json.loads(line) for line in path.read_text().splitlines()]


STARTS = pytest.mark.parametrize("start, path", [
    pytest.param(by_route, "/run", id="run"),
    pytest.param(by_route, "/run/async", id="async"),
    pytest.param(by_route, "/runs", id="launch"),
    pytest.param(by_schedule, None, id="scheduled"),
])


@STARTS
async def test_a_failed_run_keeps_what_it_spent_and_did(world, start, path):
    c, use = world
    use(says(TextPart("Looking."), LOOK), RuntimeError(BOOM))
    await start(c, path)
    record, events = await ending(c)
    assert (record.status, record.error, record.exit_reason) == ("failed", BOOM, "error")
    assert (record.usage.requests, record.usage.input_tokens, record.usage.output_tokens) == (
        1, 100, 10)
    assert record.output == "Looking."
    assert [(t.tool_name, t.ok, t.outcome) for t in record.tool_calls] == [("look", True, None)]
    assert (record.tool_call_count, record.tool_call_failures) == (1, 0)

    call, text, end = [{k: v for k, v in e.items() if k in ("type", "item", "error", "usage")}
                       for e in events]
    assert (call["item"]["type"], call["item"]["name"]) == ("tool_call", "look")
    assert text["item"] == {"type": "agent_message", "text": "Looking.", "partial": True}
    assert (end["type"], end["error"]) == ("turn.failed", {"message": BOOM})
    assert end["usage"]["input_tokens"] == 100


async def test_a_failed_stream_keeps_what_it_spent_and_did(world):
    c, use = world
    use(says(LOOK), RuntimeError(BOOM))
    await by_route(c, "/run/stream")
    record, events = await ending(c)
    assert (record.status, record.error, record.exit_reason) == ("failed", BOOM, "error")
    assert record.usage.requests >= 1 and record.usage.input_tokens and record.usage.output_tokens
    assert [(t.tool_name, t.ok) for t in record.tool_calls] == [("look", True)]
    assert events[-1]["type"] == "turn.failed" and events[-1]["usage"]["input_tokens"]


async def test_a_tool_that_breaks_the_run_is_in_the_record(world):
    c, use = world
    use(says(ToolCallPart("look", {"path": "/broken"})))
    await by_route(c, "/run")
    record, _events = await ending(c)
    (call,) = record.tool_calls
    # It raised half way: it may have done something.
    assert (call.tool_name, call.ok, call.outcome) == ("look", False, "unknown")
    assert (record.tool_call_count, record.tool_call_failures) == (1, 1)
    assert record.usage.input_tokens == 100


async def test_the_response_that_breaks_the_token_limit_is_counted(world):
    """PydanticAI drops that response from the messages. It was paid for."""
    c, use = world
    use(says(LOOK), says(TextPart("long"), tokens=(5000, 700)), limits={"tokens_per_run": 1000})
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.status, record.exit_reason) == ("failed", "usage_limit")
    assert (record.usage.requests, record.usage.input_tokens, record.usage.output_tokens) == (
        2, 5100, 710)
    assert record.usage.calls is None  # one of the two is known only from the total
    assert record.tool_call_count == 1


async def test_a_stream_that_breaks_the_token_limit_is_counted(world):
    c, use = world
    reply = "word " * 40
    use(says(TextPart(reply)), limits={"tokens_per_run": 60})
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert (record.status, record.exit_reason) == ("failed", "usage_limit")
    assert record.usage.requests == 1
    assert record.usage.input_tokens + record.usage.output_tokens > 60
    assert record.output and reply.startswith(record.output)
    assert [call.output_tokens for call in record.usage.calls] == [record.usage.output_tokens]


async def test_a_stream_that_breaks_off_counts_the_open_response(world, monkeypatch):
    c, use = world

    async def breaks_off(_messages, _info):
        yield "half an "
        raise RuntimeError(BOOM)

    use()
    app_module._agent.model = FunctionModel(stream_function=breaks_off)
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert (record.status, record.error, record.output) == ("failed", BOOM, "half an ")
    assert record.usage.requests == 1 and record.usage.input_tokens
    assert (record.tool_call_count, record.tool_call_failures) == (0, 0)


async def test_a_stream_that_breaks_off_in_a_tool_call_counts_it_too(world):
    """The app never saw that stream: the turn was still at its tools."""
    c, use = world
    rounds = iter([0, 1])

    async def breaks_off(_messages, _info):
        yield {1: DeltaToolCall("look", json.dumps({"path": "/a"}), tool_call_id="c1")}
        if next(rounds) == 1:
            raise RuntimeError(BOOM)

    use()
    app_module._agent.model = FunctionModel(stream_function=breaks_off)
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    first, second = record.usage.calls
    assert record.usage.requests == 2 and second.input_tokens
    assert record.usage.input_tokens == first.input_tokens + second.input_tokens
    # The second call was never handed out.
    assert [(t.tool_name, t.ok) for t in record.tool_calls] == [("look", True)]


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
async def test_what_earlier_turns_did_is_not_this_runs(world, path):
    c, use = world
    use(says(LOOK), says(TextPart("fine")), RuntimeError(BOOM))
    for _ in range(2):
        await c.post(path, json={"prompt": "go", "use_history": True})
    records = [app_module._run_store.get(r.run_id) for r in app_module._run_store.list()]
    failed, before = sorted(records, key=lambda r: r.status)
    assert (before.status, before.tool_call_count) == ("succeeded", 1)
    assert (failed.status, failed.usage, failed.output) == ("failed", None, None)
    assert (failed.tool_calls, failed.tool_call_count) == ([], 0)


async def test_a_failed_run_counts_once_against_the_daily_budget(world):
    c, use = world
    use(says(LOOK), RuntimeError(BOOM), limits={"tokens_per_day": 105, "tokens_per_run": 100000})
    assert app_module._daily_budget_status() == (0, 105)
    await by_route(c, "/run")
    await ending(c)
    # What it spent, and nothing still held back for it.
    assert app_module._daily_budget_status() == (110, 105)
    refused = await c.post("/run", json={"prompt": "again"})
    assert refused.status_code == 429


async def test_unknown_stays_unknown(world):
    c, use = world
    use(RuntimeError(BOOM))
    await by_route(c, "/run")
    record, _events = await ending(c)
    # No request was answered: nothing is known of tokens, and no tool ran.
    assert record.usage is None and record.tool_call_count == 0


class SilentHarness:
    """A harness that fails and says nothing of what it had done."""

    name = "silent"
    partial = None

    async def run(self, turn):
        turn.partial.result = self.partial
        raise RuntimeError(BOOM)


async def test_a_harness_that_says_nothing_leaves_it_unknown(world, monkeypatch):
    c, use = world
    use()
    monkeypatch.setattr(app_module, "_harness", SilentHarness())
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.usage, record.output, record.tool_calls) == (None, None, [])
    assert (record.tool_call_count, record.tool_call_failures) == (None, None)


async def test_a_harness_can_say_why_it_failed(world, monkeypatch):
    c, use = world
    use()
    harness = SilentHarness()
    harness.partial = HarnessResult(output="so far", tool_calls=[
        ToolCallRecord(tool_name="x", args="{}", ok=False, outcome="unknown")])

    async def run(turn):
        turn.partial.result = replace(harness.partial)
        error = RuntimeError(BOOM)
        error.exit_reason = "timeout"
        raise error

    harness.run = run
    monkeypatch.setattr(app_module, "_harness", harness)
    await by_route(c, "/run")
    record, _events = await ending(c)
    assert (record.exit_reason, record.output, record.usage) == ("timeout", "so far", None)
    assert (record.tool_call_count, record.tool_call_failures) == (1, 1)


@pytest.mark.parametrize("path", ["/run", "/run/stream"])
async def test_a_run_that_fails_before_its_turn_has_an_ending_too(world, monkeypatch, path):
    """It stayed `running` for good, and held back its share of the budget."""
    c, use = world
    use(says(TextPart("never asked")), limits={"tokens_per_day": 1000, "tokens_per_run": 100})

    async def broken(**_kw):
        raise KeyError("memory")

    monkeypatch.setattr(app_module, "_memory_context", broken)
    await by_route(c, path)
    record, _events = await ending(c)
    assert (record.status, record.exit_reason, record.usage) == ("failed", "error", None)
    assert app_module._daily_budget_status() == (0, 1000)


async def test_a_launch_that_cannot_be_stored_does_not_read_as_running(world, monkeypatch):
    c, use = world
    use(says(TextPart("never asked")))

    def broken(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(app_module, "resolve_edf", lambda *_a, **_kw: type("R", (), {
        "sha256": "0" * 64, "api_version": "v1", "secret_bindings": []})())
    monkeypatch.setattr(app_module, "_edf_compatibility", lambda _r: None)
    monkeypatch.setattr(app_module, "build_run_snapshot", broken)
    response = await c.post("/runs", json={"prompt": "go", "idempotency_key": "k", "edf": {}})
    assert response.status_code == 500
    (record,) = app_module._run_store.list()
    assert (record.status, record.error) == ("failed", "disk full")
    assert not app_module._live_runs and app_module._active_runs == 0


class Recorder:
    """Stands in for the memory lifecycle and the memory bridge."""

    def __init__(self):
        self.finished: list[dict] = []

    async def finish_turn(self, **kw):
        self.finished.append(kw)

    async def finish(self, **kw):
        self.finished.append(kw)


@pytest.mark.parametrize("path, step, said", [
    ("/run", says(TextPart("Looking."), LOOK), "Looking."),
    ("/run/stream", says(LOOK), None),
])
async def test_both_memories_hear_of_a_failed_run(world, monkeypatch, path, step, said):
    """The bridge was never told of a failed stream."""
    c, use = world
    use(step, RuntimeError(BOOM))
    memory, bridge = Recorder(), Recorder()

    async def no_context(**_kw):
        return None

    monkeypatch.setattr(app_module, "_memory_context", no_context)
    monkeypatch.setattr(app_module, "_memory", memory)
    monkeypatch.setattr(app_module, "_bridge_memory", bridge)
    await by_route(c, path)
    await ending(c)
    assert [(k["status"], k["error"], k["summary"]) for k in memory.finished] == [
        ("failed", BOOM, None)]
    assert [(k["status"], k["output"]) for k in bridge.finished] == [("failed", said)]


@pytest.mark.parametrize("steps, status", [
    ([says(TextPart("done"))], "succeeded"), ([RuntimeError(BOOM)], "failed")])
async def test_a_streamed_runs_audio_is_on_its_record(world, monkeypatch, tmp_path, steps, status):
    c, use = world
    use(*steps)
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "1.mp3").write_bytes(b"x")
    monkeypatch.setattr(app_module, "_audio_dir", lambda _run_id: tmp_path / "audio")
    await by_route(c, "/run/stream")
    record, _events = await ending(c)
    assert record.status == status
    assert record.audio_artifacts == [str(tmp_path / "audio" / "1.mp3")]
