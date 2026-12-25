"""Stopping a run (POST /runs/{id}/abandon, capability run-cancel/v1), on the
pydantic-ai harness with scripted models. The CLI harnesses' own process
handling is in test_run_cancel_harnesses.py."""

from __future__ import annotations

import asyncio
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage

import miragen.app as app_module
from miragen import broker as broker_module
from miragen import run_control
from miragen.approval import build_approval_hooks
from miragen.broker import get_broker
from miragen.harness import HarnessResult, procs
from miragen.harness.base import HarnessTurn, cuttable
from miragen.harness.gateway import ToolGateway
from miragen.harness.pydantic_ai import TurnTimingCapability
from miragen.harness.threads import TrackedPool
from miragen.models import AgentProfile, ApprovalRequest, ApprovalResponse
from miragen.runs import RunStore


def _profile(**extra) -> AgentProfile:
    return AgentProfile.model_validate({
        "name": "stoppable", "mode": "interactive", "triggers": [{"type": "http"}],
        "inject_timestamp": False,
        "spec": {"model": "anthropic:claude-haiku-4-5", "instructions": "help"}, **extra})


class World:
    """The app with one scripted agent: it says something and calls `work`
    first, and answers on the second request."""

    def __init__(self, client: AsyncClient) -> None:
        self.client = client
        self.started = asyncio.Event()   # whatever the test cuts is in progress
        self.never = asyncio.Event()
        self.requests = 0
        self.effects: list[str] = []

    def use(self, *, model=None, tool=None, capabilities=()) -> None:
        async def first_a_call(messages, info):
            self.requests += 1
            if self.requests == 1:
                return ModelResponse(
                    parts=[TextPart("Looking."), ToolCallPart("work", {"n": 1}, "call-1")],
                    usage=RequestUsage(input_tokens=100, output_tokens=7))
            return ModelResponse(parts=[TextPart("done")])

        agent = Agent(FunctionModel(model or first_a_call), capabilities=list(capabilities))

        async def hang(n: int) -> str:
            self.started.set()
            await self.never.wait()
            self.effects.append("finished")
            return "ok"

        agent.tool_plain(tool or hang, name="work")
        app_module._agent = agent

    async def launch(self, instance: str = "chat", key: str = "k1") -> str:
        answer = await self.client.post(f"/instances/{instance}/turns",
                                        json={"prompt": "go", "idempotency_key": key})
        assert answer.status_code == 202, answer.text
        return answer.json()["turn_id"]

    async def abandon(self, run_id: str):
        return await self.client.post(f"/runs/{run_id}/abandon",
                                      params={"discard_workspace": "true"})

    async def record(self, run_id: str) -> dict:
        return (await self.client.get(f"/runs/{run_id}")).json()

    async def events(self, run_id: str) -> list[dict]:
        return (await self.client.get(f"/runs/{run_id}/events", params={"after": 0})).json()["events"]

    async def ended(self, run_id: str) -> dict:
        async with asyncio.timeout(20):
            while (record := await self.record(run_id))["status"] == "running":
                await asyncio.sleep(0.02)
        return record


@pytest.fixture
async def world(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_profile", _profile())
    monkeypatch.setattr(app_module, "_agent", None)
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    monkeypatch.setattr(app_module, "_live_runs", {})
    monkeypatch.setattr(broker_module, "_broker", broker_module.ApprovalBroker())
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
        yield World(c)


async def test_a_tool_call_in_progress_is_cut_and_its_outcome_said_to_be_unknown(world):
    world.use()
    run_id = await world.launch()
    await world.started.wait()
    answer = await world.abandon(run_id)
    assert answer.status_code == 200, answer.text
    record = answer.json()
    assert (record["run_id"], record["status"], record["exit_reason"]) == (
        run_id, "abandoned", "cancelled")
    assert record["finished_at"] and record["cancel_requested_at"] and record["error"]
    # What it had: the first answer's text and usage, and the cut call.
    assert record["output"] == "Looking."
    assert (record["usage"]["requests"], record["usage"]["input_tokens"]) == (1, 100)
    [call] = record["tool_calls"]
    assert (call["tool_name"], call["ok"], call["outcome"]) == ("work", False, "unknown")
    assert world.requests == 1 and world.effects == []
    events = await world.events(run_id)
    assert [e["type"] for e in events] == [
        "run.cancel_requested", "item.completed", "item.completed", "turn.cancelled"]
    assert events[1]["item"]["outcome"] == "unknown" and events[2]["item"]["partial"] is True
    assert events[3]["usage"]["input_tokens"] == 100
    assert record == await world.record(run_id)  # durable, not only in the answer


async def test_cancel_while_the_model_is_answering_then_the_instance_goes_on(world):
    async def silent(messages, info):
        world.requests += 1
        if world.requests == 1:
            world.started.set()
            await world.never.wait()
        # The stopped turn left nothing half-done in the conversation.
        assert len(messages) == 1
        return ModelResponse(parts=[TextPart("hello again")])

    world.use(model=silent)
    run_id = await world.launch()
    await world.started.wait()
    record = (await world.abandon(run_id)).json()
    assert record["status"] == "abandoned"
    assert record["output"] is None and record["usage"] is None and record["tool_calls"] == []
    assert app_module._active_runs == 0 and app_module._busy_instances == set()
    again = await world.ended(await world.launch(key="k2"))
    assert (again["status"], again["output"]) == ("succeeded", "hello again")


async def test_what_cannot_stop_promptly_is_reported_as_still_running(world, monkeypatch):
    """A synchronous tool runs in a thread nothing can interrupt."""
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.1)
    release, entered = threading.Event(), threading.Event()

    def blocking(n: int) -> str:
        entered.set()
        release.wait(30)
        return "ok"

    world.use(tool=blocking)
    run_id = await world.launch()
    try:
        async with asyncio.timeout(20):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        first = await world.abandon(run_id)
        assert first.status_code == 200
        assert first.json()["status"] == "running" and first.json()["finished_at"] is None
        requested_at = first.json()["cancel_requested_at"]
        assert requested_at
        second = await world.abandon(run_id)  # asked again: same answer, same request
        assert second.json()["status"] == "running"
        assert second.json()["cancel_requested_at"] == requested_at
    finally:
        release.set()
    record = await world.ended(run_id)
    assert record["status"] == "abandoned" and record["cancel_requested_at"] == requested_at
    assert world.requests == 1
    assert [e["type"] for e in await world.events(run_id)].count("run.cancel_requested") == 1


async def test_a_call_waiting_on_an_approval_never_runs(world):
    profile = _profile(approval_required=["work"], approval_mode="queue")

    async def work(n: int) -> str:
        world.effects.append("ran")
        return "ok"

    world.use(tool=work, capabilities=[build_approval_hooks(profile)])
    run_id = await world.launch()
    async with asyncio.timeout(20):
        while not get_broker().pending():
            await asyncio.sleep(0.01)
    [waiting] = get_broker().pending()
    record = (await world.abandon(run_id)).json()
    assert record["status"] == "abandoned"
    assert [c["outcome"] for c in record["tool_calls"]] == ["not_run"]
    # The question is withdrawn, and answering it late does nothing.
    assert get_broker().pending() == []
    late = await world.client.post(f"/approvals/{waiting.request.request_id}",
                                   json={"approved": True})
    assert late.status_code == 404 and world.effects == []


async def test_cancel_before_the_turn_starts_means_the_model_is_never_asked(world, monkeypatch):
    entered = asyncio.Event()

    async def slow_memory(**_kw):
        entered.set()
        await world.never.wait()

    world.use()
    monkeypatch.setattr(app_module, "_memory_context", slow_memory)
    run_id = await world.launch()
    await entered.wait()
    record = (await world.abandon(run_id)).json()
    assert record["status"] == "abandoned" and world.requests == 0
    assert app_module._active_runs == 0


async def test_cancel_before_the_background_task_has_run_at_all(world):
    world.use()
    record = app_module._start_run(agent_name="a", trigger="http", prompt="go")
    app_module._live_runs[record.run_id].request()
    with pytest.raises(run_control.RunCancelled):
        await app_module.run_agent("go", record=record)
    assert world.requests == 0
    assert (await world.record(record.run_id))["status"] == "abandoned"


async def test_a_finished_run_keeps_its_ending(world):
    async def answer(messages, info):
        return ModelResponse(parts=[TextPart("done")])

    world.use(model=answer)
    run_id = await world.launch()
    before = await world.ended(run_id)
    refused = await world.abandon(run_id)
    assert refused.status_code == 409 and "already ended (succeeded)" in refused.json()["detail"]
    assert await world.record(run_id) == before
    assert (await world.abandon("0" * 32)).status_code == 404


async def test_cancelling_twice_at_once_and_again_later_is_one_cancel(world):
    world.use()
    run_id = await world.launch()
    await world.started.wait()
    first, second = await asyncio.gather(world.abandon(run_id), world.abandon(run_id))
    third = await world.abandon(run_id)
    assert [r.status_code for r in (first, second, third)] == [200, 200, 200]
    assert first.json() == second.json() == third.json()
    types = [e["type"] for e in await world.events(run_id)]
    assert types.count("run.cancel_requested") == types.count("turn.cancelled") == 1


async def test_a_second_request_never_interrupts_the_winding_down(world, monkeypatch):
    """A harness ends its child process while its cancellation is handled:
    cancelling it again there would leave the process running."""
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
    started, cleaned = asyncio.Event(), []

    class Harness:
        name = "fake"

        async def run(self, turn):
            try:
                started.set()
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(0.3)
                cleaned.append("process ended")
                raise

    monkeypatch.setattr(app_module, "_harness", Harness())
    run_id = await world.launch()
    await started.wait()
    for _ in range(3):
        assert (await world.abandon(run_id)).json()["status"] == "running"
    assert (await world.ended(run_id))["status"] == "abandoned"
    assert cleaned == ["process ended"]


async def test_a_turn_that_completes_anyway_ends_succeeded_and_only_so(world, monkeypatch):
    """The race: the stop is requested, but the turn's result was there."""
    started = asyncio.Event()

    class Harness:
        name = "fake"

        async def run(self, turn):
            try:
                started.set()
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                return HarnessResult(output="made it")

    monkeypatch.setattr(app_module, "_harness", Harness())
    run_id = await world.launch()
    await started.wait()
    answer = await world.abandon(run_id)
    assert answer.status_code == 409 and "succeeded" in answer.json()["detail"]
    record = await world.record(run_id)
    assert (record["status"], record["output"], record["exit_reason"]) == (
        "succeeded", "made it", None)
    assert record["cancel_requested_at"]  # and it still says someone asked
    types = [e["type"] for e in await world.events(run_id)]
    assert "turn.completed" in types and "turn.cancelled" not in types


async def test_a_request_after_the_turns_task_ended_changes_nothing():
    live = run_control.LiveRun(app_module.RunRecord(
        run_id="r", agent_name="a", trigger="http", status="running", prompt="p",
        started_at="2026-01-01T00:00:00Z"))

    async def turn():
        # Requested in the tick after this task ends, before step() resumes.
        asyncio.current_task().add_done_callback(lambda _t: live.request())
        return "result"

    assert await live.step(turn()) == "result"
    assert live.requested and not live.cut


async def test_a_blocking_run_answers_409_and_a_stream_ends_without_done(world):
    world.use()
    call = asyncio.create_task(world.client.post("/run", json={"prompt": "go"}))
    await world.started.wait()
    [run_id] = app_module._live_runs
    await world.abandon(run_id)
    answer = await call
    assert answer.status_code == 409 and answer.json()["detail"]["run_id"] == run_id

    begun = asyncio.Event()

    async def dribble(messages, info):
        yield "partial "
        yield "reply"
        begun.set()
        await world.never.wait()

    app_module._agent = Agent(FunctionModel(stream_function=dribble))
    call = asyncio.create_task(world.client.post("/run/stream", json={"prompt": "go"}))
    await begun.wait()
    await asyncio.sleep(0.5)  # pydantic-ai hands text on in 0.1 s groups
    [run_id] = app_module._live_runs
    record = (await world.abandon(run_id)).json()
    assert record["status"] == "abandoned"
    body = (await call).text
    assert "event: cancelled" in body and "[DONE]" not in body
    assert "partial" in record["output"]
    assert app_module._active_runs == 0


async def test_a_stopped_scheduled_run_sends_no_on_complete(world, monkeypatch):
    sent = []

    async def on_complete(output, run_id=None):
        sent.append(output)

    monkeypatch.setattr(app_module, "_handle_on_complete", on_complete)
    world.use()
    fire = asyncio.create_task(app_module.run_agent_scheduled("go"))
    await world.started.wait()
    [run_id] = app_module._live_runs
    assert (await world.abandon(run_id)).json()["status"] == "abandoned"
    await fire
    assert sent == []


async def test_a_running_record_nothing_executes_is_closed(world):
    record = app_module._run_store.start(agent_name="a", trigger="http", prompt="go")
    answer = await world.abandon(record.run_id)
    assert answer.status_code == 200 and answer.json()["status"] == "abandoned"


async def test_it_needs_the_token_like_its_neighbours(world, monkeypatch):
    world.use()
    run_id = await world.launch()
    await world.started.wait()
    monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "secret")
    assert (await world.abandon(run_id)).status_code == 401
    assert not app_module._live_runs[run_id].requested
    allowed = await world.client.post(f"/runs/{run_id}/abandon",
                                      headers={"X-Miragen-Token": "secret"})
    assert allowed.json()["status"] == "abandoned"


# ── what runs outside the turn's task ────────────────────────────────────────

async def test_the_gateway_cuts_a_runs_calls_and_refuses_new_ones():
    started, ended = asyncio.Event(), []

    async def work(text: str) -> str:
        """Work."""
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            ended.append(text)
        return "ok"

    gateway = ToolGateway(_profile(), runtime_tools=[work])
    with gateway.turn("chat", "r1") as log, gateway.turn("other", "r2") as other:
        call = asyncio.create_task(gateway.call_tool("work", {"text": "a"}, instance="chat"))
        await started.wait()
        gateway.cut_run("r1")
        await gateway.drained("r1")
        assert ended == ["a"]  # drained means over, not only asked
        assert (await call).isError
        assert (await gateway.call_tool("work", {"text": "b"}, instance="chat")).isError
        assert [(c.args, c.ok, c.outcome) for c in log.calls] == [('{"text": "a"}', False, "unknown")]
        assert not other.stopped  # another run's turn goes on


async def test_an_async_approval_of_a_stopped_run_is_withdrawn():
    broker, ran = broker_module.ApprovalBroker(), []

    async def execute(_response):
        ran.append(1)
        return {"executed": True}

    def ask(key):
        return ApprovalRequest(agent_name="a", tool_name="t", tool_args={}, request_id=key)

    broker.submit_async(ask("mine"), 60, execute, run_id="r1")
    broker.submit_async(ask("theirs"), 60, execute, run_id="r2")
    assert broker.withdraw_run("r1") == 1
    assert await broker.resolve_async("mine", ApprovalResponse(approved=True)) is None
    assert ran == [] and broker.outcome("mine")["withdrawn"] is True
    assert (await broker.resolve_async("theirs", ApprovalResponse(approved=True)))["executed"]


async def test_a_stream_refused_before_its_run_exists_frees_its_slot(world, monkeypatch):
    def broken(_prompt):
        raise ValueError("no such template")

    world.use()
    monkeypatch.setattr(app_module, "_apply_trigger_prompt", broken)
    with pytest.raises(ValueError, match="no such template"):
        await world.client.post("/run/stream", json={"prompt": "go"})
    assert app_module._active_runs == 0


# ── never "ended" while something of the run still works ─────────────────────

class Stream:
    """A POST /run/stream whose client can go away, as a server reports it."""

    def __init__(self) -> None:
        self.gone = asyncio.Event()
        self._asked = False
        self.task = asyncio.create_task(app_module.app(
            {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "path": "/run/stream", "raw_path": b"/run/stream", "query_string": b"",
             "root_path": "", "scheme": "http", "server": ("t", 80), "client": ("c", 1),
             "headers": [(b"content-type", b"application/json")]}, self._receive, self._send))

    async def _receive(self):
        if not self._asked:
            self._asked = True
            return {"type": "http.request", "body": b'{"prompt": "go"}', "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def _send(self, _message) -> None:
        pass

    async def disconnect(self) -> None:
        self.gone.set()
        await asyncio.wait_for(self.task, 10)


@pytest.fixture
def blocking(world):
    """An agent streaming a reply whose tool blocks a thread."""
    world.release, entered = threading.Event(), threading.Event()

    def work(n: int) -> str:
        entered.set()
        world.release.wait(60)
        world.effects.append("finished")
        return "ok"

    async def reply(messages, info):
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="work", json_args='{"n": 1}', tool_call_id="call-1")}
        else:
            yield "done"

    agent = Agent(FunctionModel(stream_function=reply))
    agent.tool_plain(work)
    app_module._agent = agent

    async def busy() -> str:
        async with asyncio.timeout(20):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        [run_id] = app_module._live_runs
        return run_id

    world.busy = busy
    yield world
    world.release.set()


@pytest.mark.parametrize("first", ["disconnect", "abandon"])
async def test_a_stopped_stream_ends_only_when_its_tool_has(blocking, monkeypatch, first):
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.1)
    stream = Stream()
    run_id = await blocking.busy()
    if first == "disconnect":
        await stream.disconnect()
    assert (await blocking.abandon(run_id)).json()["status"] == "running"
    if first == "abandon":
        await stream.disconnect()
    await asyncio.sleep(0.1)
    again = (await blocking.abandon(run_id)).json()
    assert again["status"] == "running" and again["cancel_requested_at"]
    assert app_module._active_runs == 1 and blocking.effects == []
    blocking.release.set()
    record = await blocking.ended(run_id)
    assert blocking.effects == ["finished"]
    assert (record["status"], record["exit_reason"]) == ("abandoned", "cancelled")
    async with asyncio.timeout(10):
        while app_module._active_runs:
            await asyncio.sleep(0.01)


async def test_a_stream_nobody_reads_any_more_is_ended_and_recorded(blocking):
    stream = Stream()
    run_id = await blocking.busy()
    await stream.disconnect()
    await asyncio.sleep(0.1)
    assert (await blocking.record(run_id))["status"] == "running"
    assert app_module._active_runs == 1
    blocking.release.set()
    record = await blocking.ended(run_id)
    assert (record["status"], record["exit_reason"]) == ("interrupted", "client_disconnected")
    assert record["cancel_requested_at"] is None
    assert (await blocking.abandon(run_id)).status_code == 409


async def test_a_tools_cleanup_and_its_threads_are_waited_for(world, monkeypatch):
    """The harness has ended, but a call it made through the gateway has not:
    it tidies up, and a thread it handed work to goes on."""
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.1)
    asyncio.get_running_loop().set_default_executor(TrackedPool())
    started, release, tidied = threading.Event(), threading.Event(), []

    def in_a_thread() -> None:
        started.set()
        release.wait(60)
        world.effects.append("thread done")

    async def work() -> str:
        """Work."""
        try:
            await asyncio.to_thread(in_a_thread)
        finally:
            await asyncio.sleep(0.3)
            tidied.append(1)
        return "ok"

    class Harness:
        name = "fake"
        gateway = ToolGateway(_profile(), runtime_tools=[work])

        async def run(self, turn):
            with self.gateway.turn("chat", turn.run_id):
                asyncio.create_task(self.gateway.call_tool("work", {}, instance="chat"))
                await asyncio.sleep(60)

    monkeypatch.setattr(app_module, "_harness", Harness())
    run_id = await world.launch()
    try:
        async with asyncio.timeout(20):
            while not started.is_set():
                await asyncio.sleep(0.01)
        assert (await world.abandon(run_id)).json()["status"] == "running"
        await asyncio.sleep(0.5)
        assert tidied == [1] and (await world.record(run_id))["status"] == "running"
    finally:
        release.set()
    assert (await world.ended(run_id))["status"] == "abandoned"
    assert world.effects == ["thread done"]


async def test_only_the_calls_cleanup_is_left(world, monkeypatch):
    """As above without a thread: what the run's record waits for."""
    tidied = []

    async def work() -> str:
        """Work."""
        try:
            world.started.set()
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.3)
            tidied.append(1)
        return "ok"

    class Harness:
        name = "fake"
        gateway = ToolGateway(_profile(), runtime_tools=[work])

        async def run(self, turn):
            with self.gateway.turn("chat", turn.run_id):
                asyncio.create_task(self.gateway.call_tool("work", {}, instance="chat"))
                await asyncio.sleep(60)

    monkeypatch.setattr(app_module, "_harness", Harness())
    run_id = await world.launch()
    await world.started.wait()
    assert (await world.abandon(run_id)).json()["status"] == "abandoned"
    assert tidied == [1]


async def test_a_turn_is_cut_once_and_not_at_all_when_settled():
    log = []

    async def body(settle: bool):
        turn.partial.settled = settle
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            log.append("tidied")
            raise
        return "result"

    for settle in (False, True):
        turn = HarnessTurn(prompt="p", instance=None)
        task = asyncio.create_task(cuttable(turn, body(settle)))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        if settle:
            assert await task == "result"
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
    assert log == ["tidied"]


async def test_a_stopped_runs_time_is_measured(world):
    world.use(capabilities=[TurnTimingCapability()])
    run_id = await world.launch()
    await world.started.wait()
    await asyncio.sleep(0.2)
    timing = (await world.abandon(run_id)).json()["timing"]
    assert timing["tool_ms"] >= 190 and timing["model_request_count"] == 1


@pytest.fixture
def queued(world, monkeypatch):
    """A harness whose turn queues a gated call for approval, and has its
    ending; its process is being tidied up until `go_on`."""
    profile = _profile(approval_required=["work"], approval_mode="queue",
                       approval_delivery="async")

    async def work() -> str:
        """Work."""
        world.effects.append("ran")
        return "ok"

    class Harness:
        name = "fake"
        gateway = ToolGateway(profile, runtime_tools=[work])
        settled, go_on, error = asyncio.Event(), asyncio.Event(), None

        async def run(self, turn):
            with self.gateway.turn("chat", turn.run_id):
                await self.gateway.call_tool("work", {}, instance="chat")
                turn.partial.settled = True
                self.settled.set()
                await self.go_on.wait()
                # A CLI that is on its way out asks once more.
                self.late = await self.gateway.call_tool("work", {}, instance="chat")
            if self.error:
                raise RuntimeError(self.error)
            return HarnessResult(output="result")

    monkeypatch.setattr(app_module, "_harness", harness := Harness())
    return harness


async def _approve_all(world) -> None:
    for pending in get_broker().pending():
        await world.client.post(f"/approvals/{pending.request.request_id}", json={"approved": True})


async def test_abandoning_an_ended_run_withdraws_what_it_queued(world, queued):
    queued.go_on.set()
    run_id = await world.launch()
    assert (await world.ended(run_id))["status"] == "succeeded"
    [first, _second] = get_broker().pending()
    assert (await world.abandon(run_id)).status_code == 409
    assert get_broker().pending() == []
    late = await world.client.post(f"/approvals/{first.request.request_id}",
                                   json={"approved": True})
    assert late.status_code == 404 and world.effects == []


@pytest.mark.parametrize("error", [None, "usage limit"])
async def test_a_stop_after_the_ending_keeps_it_and_withdraws_what_it_queued(
        world, queued, monkeypatch, error):
    """The turn has its ending and only its process is being tidied up: the
    run keeps that ending, but nothing may act for it any more."""
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.1)
    queued.error = error
    run_id = await world.launch()
    await queued.settled.wait()
    assert len(get_broker().pending()) == 1
    assert (await world.abandon(run_id)).json()["status"] == "running"
    assert get_broker().pending() == []
    queued.go_on.set()
    record = await world.ended(run_id)
    assert (record["status"], record["error"]) == (
        ("failed", error) if error else ("succeeded", None))
    assert queued.late.isError and get_broker().pending() == []
    await _approve_all(world)
    assert world.effects == []


async def test_a_client_that_leaves_mid_turn_takes_its_queued_approvals_along(
        world, queued, monkeypatch):
    @asynccontextmanager
    async def stream(turn):
        with queued.gateway.turn("chat", turn.run_id):
            await queued.gateway.call_tool("work", {}, instance="chat")
            queued.settled.set()
            await asyncio.sleep(60)
        yield

    monkeypatch.setattr(queued, "stream", stream, raising=False)
    client = Stream()
    await queued.settled.wait()
    [run_id] = app_module._live_runs
    assert len(get_broker().pending()) == 1
    await client.disconnect()
    assert (await world.ended(run_id))["status"] == "interrupted"
    assert get_broker().pending() == []


async def test_a_client_that_leaves_after_the_ending_withdraws_nothing():
    live = run_control.LiveRun(None)
    live.turn = HarnessTurn(prompt="p", instance=None)
    live.turn.partial.settled = True
    assert live.cut_short() is False


async def test_a_stop_during_the_ending_after_a_disconnect_does_not_interrupt_it(
        world, monkeypatch):
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
    started, ending, tidied = asyncio.Event(), asyncio.Event(), []

    class Harness:
        name = "fake"

        @asynccontextmanager
        async def stream(self, turn):
            try:
                started.set()
                await asyncio.sleep(60)
                yield
            except asyncio.CancelledError:
                ending.set()
                await asyncio.sleep(0.3)
                tidied.append("process ended")
                raise

    monkeypatch.setattr(app_module, "_harness", Harness())
    stream = Stream()
    await started.wait()
    [run_id] = app_module._live_runs
    await stream.disconnect()
    await ending.wait()
    assert (await world.abandon(run_id)).json()["status"] == "running"
    assert (await world.ended(run_id))["status"] == "abandoned"
    assert tidied == ["process ended"]


# ── a process that cannot be ended ───────────────────────────────────────────

@pytest.fixture
async def unkillable(monkeypatch):
    """A process SIGKILL does not reach (one running as another user, say)."""
    if not Path("/proc").is_dir():
        pytest.skip("needs /proc")
    child = await asyncio.create_subprocess_exec("sleep", "600")
    kill = procs._kill
    monkeypatch.setattr(procs, "CLOSE_GRACE_S", 0.1)
    monkeypatch.setattr(procs, "GIVE_UP_S", 0.3)
    monkeypatch.setattr(procs, "_kill", lambda _proc, _signal=None: None)

    class Harness:
        name = "fake"
        settles = False

        async def run(self, turn):
            started.set()
            if self.settles:
                turn.partial.settled = True
                await procs.kill_all({proc})
                return HarnessResult(output="result")
            try:
                await asyncio.sleep(60)
            finally:
                await procs.uncancelled(procs.kill_all({proc}))

    proc, started = procs.spawned(child), asyncio.Event()
    yield SimpleNamespace(harness=Harness(), started=started, name=f"{child.pid} sleep",
                          allow=lambda: monkeypatch.setattr(procs, "_kill", kill))
    if child.returncode is None:
        child.kill()
    await child.wait()


async def test_a_run_whose_process_cannot_be_ended_never_reads_as_stopped(
        world, unkillable, monkeypatch):
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 1)
    monkeypatch.setattr(app_module, "_harness", unkillable.harness)
    run_id = await world.launch()
    await unkillable.started.wait()
    record = (await world.abandon(run_id)).json()
    assert record["status"] == "running" and record["still_alive"] == [unkillable.name]
    assert app_module._active_runs == 1
    unkillable.allow()
    record = await world.ended(run_id)
    assert record["status"] == "abandoned" and record["still_alive"] is None


async def test_cutting_the_wait_short_at_shutdown_does_not_make_it_stopped(
        world, unkillable, monkeypatch):
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.5)
    monkeypatch.setattr(app_module, "_harness", unkillable.harness)
    monkeypatch.setattr(procs, "shutting_down", False)
    run_id = await world.launch()
    await unkillable.started.wait()
    await world.abandon(run_id)
    procs.shutting_down = True
    async with asyncio.timeout(20):
        while app_module._active_runs:  # nothing waits any more
            await asyncio.sleep(0.05)
    record = await world.record(run_id)
    assert record["status"] == "running" and record["still_alive"] == [unkillable.name]


async def test_a_result_does_not_wait_for_ever_for_such_a_process(world, unkillable, monkeypatch):
    monkeypatch.setattr(app_module, "_harness", unkillable.harness)
    unkillable.harness.settles = True
    record = await world.ended(await world.launch())
    assert (record["status"], record["output"]) == ("succeeded", "result")
    assert record["still_alive"] == [unkillable.name]


def test_shutting_down_is_bounded_and_does_not_call_the_run_stopped(tmp_path, monkeypatch):
    store = RunStore(root=tmp_path / "runs")
    child = subprocess.Popen(["sleep", "600"])
    for name, value in {"_profile": _profile(), "_run_store": store, "_live_runs": {},
                        "SHUTDOWN_WAIT_S": 0.3}.items():
        monkeypatch.setattr(app_module, name, value)
    monkeypatch.setattr(procs, "CLOSE_GRACE_S", 0.1)
    monkeypatch.setattr(procs, "_kill", lambda _proc, _signal=None: None)

    class Harness:
        name = "fake"

        async def run(self, turn):
            try:
                await asyncio.sleep(60)
            finally:
                await procs.uncancelled(procs.kill_all({(child.pid, procs._stat(child.pid)[1])}))

    monkeypatch.setattr(app_module, "_harness", Harness())

    async def serve():
        record = app_module._start_run(agent_name="a", trigger="http", prompt="go")
        app_module._spawn_background(app_module.run_agent("go", record=record))
        await asyncio.sleep(0.05)
        await app_module.abandon_run(record.run_id)
        await app_module._shut_down_runs()
        return record.run_id

    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.5)
    server = threading.Thread(target=lambda: done.append(asyncio.run(serve())), daemon=True)
    done: list[str] = []
    try:
        server.start()
        server.join(20)
        assert done, "shutting down waits for a process it cannot end"
    finally:
        child.kill()
        child.wait()
        server.join(10)
    left = store.get(done[0])
    assert left.status == "running" and left.still_alive == [f"{child.pid} sleep"]
    store.sweep_interrupted()  # the next start
    swept = store.get(done[0])
    assert swept.status == "interrupted" and swept.cancel_requested_at is not None
