"""The run timing semantics (docs/design/run-timing.md), as conformance tests
on two adapters: pydantic-ai, which times every request itself, and Grok
Build, which reports only an aggregate API time and shows the tools that go
through the gateway."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from miragen import factory
from miragen.harness import timing
from miragen.harness.base import HarnessTurn
from miragen.harness.pydantic_ai import PydanticAIHarness, TurnTimingCapability
from miragen.harness.timing import TurnTimer, current_timer
from miragen.models import (
    AgentProfile, ApprovalResponse, CallUsage, RunRecord, RunTiming, RunUsage, TurnTiming,
    run_timing,
)
from miragen.runs import RunStore

# The Grok adapter's fixtures: the real harness and gateway, a scripted agent.
from tests.test_grok_harness import (  # noqa: F401
    env, grok_bin, home, profile as grok_profile, turn as grok_turn,
)

UNMEASURED = dict.fromkeys(
    ("model_request_count", "model_request_ms", "model_active_ms", "provider_api_ms", "tool_ms",
     "tool_active_ms", "approval_wait_ms", "queue_wait_ms"))


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(timing, "time", c)
    return c


def _turn(prompt="go") -> HarnessTurn:
    return HarnessTurn(prompt=prompt, instance=None)


def _harness(agent) -> PydanticAIHarness:
    return PydanticAIHarness(agent, None, build_run_agent=lambda *a: (agent, None),
                             load_history=lambda i, r: [], save_history=lambda *a: None)


def _profile(**kw) -> AgentProfile:
    return AgentProfile.model_validate({
        "name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "test", "instructions": "x"}, **kw})


def _measured(result) -> TurnTiming:
    return TurnTiming.model_validate(result.timings["turn"])


def _finish(store, record, timings=None, **kw) -> RunRecord:
    return store.finish(record, status="succeeded", output="ok", timings=timings, **kw)


def _start(store) -> RunRecord:
    return store.start(agent_name="a", trigger="http", prompt="p")


# ── acceptance: overlap ──────────────────────────────────────────────────────

async def test_two_overlapping_requests_are_six_seconds_summed_and_four_active(clock):
    """Two 3 s requests, the second 1 s after the first."""
    capability = TurnTimingCapability()
    timer = TurnTimer("pydantic-ai")
    current_timer.set(timer)
    done = [asyncio.Event(), asyncio.Event()]

    async def request(i):
        async def handler(_context):
            await done[i].wait()
            return ModelResponse(parts=[TextPart("ok")], model_name="m")
        return await capability.wrap_model_request(None, request_context=None, handler=handler)

    async def at(second, action):
        clock.now = 1000.0 + second
        action()
        for _ in range(5):
            await asyncio.sleep(0)

    tasks = []
    await at(0, lambda: tasks.append(asyncio.create_task(request(0))))
    await at(1, lambda: tasks.append(asyncio.create_task(request(1))))
    await at(3, done[0].set)
    await at(4, done[1].set)
    await asyncio.gather(*tasks)
    current_timer.set(None)

    measured = timer.turn()
    assert (measured.model_request_count, measured.model_request_ms,
            measured.model_active_ms, measured.turn_ms) == (2, 6000, 4000, 4000)
    assert measured.partial == []


def test_a_gap_between_requests_is_not_active_time_and_nesting_counts_once(clock):
    timer = TurnTimer()
    for start, end in ((0, 10), (2, 4), (9, 11), (20, 21)):
        timer.add("model_request", 1000.0 + start, 1000.0 + end)
    clock.now += 30
    measured = timer.turn()
    assert (measured.model_request_ms, measured.model_active_ms) == (15000, 12000)


# ── acceptance: a slow tool (pydantic-ai, end to end) ────────────────────────

def _tool_then_answer(messages, info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart("build", {}), ToolCallPart("build", {})])
    return ModelResponse(parts=[TextPart("done")])


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_slow_tool_raises_elapsed_time_and_not_model_time(streamed, tmp_path):
    async def stream(messages, info):
        if len(messages) == 1:
            yield {i: DeltaToolCall(name="build", json_args="{}", tool_call_id=f"c{i}")
                   for i in range(2)}
        else:
            yield "do"
            yield "ne"

    agent = Agent(FunctionModel(_tool_then_answer, stream_function=stream),
                  capabilities=[TurnTimingCapability()])

    @agent.tool_plain
    async def build() -> str:
        await asyncio.sleep(0.3)
        return "built"

    harness = _harness(agent)
    if streamed:
        async with harness.stream(_turn()) as s:
            assert "".join([c async for c in s]) == "done"
        result = s.result
    else:
        result = await harness.run(_turn())
    measured = _measured(result)
    assert measured.model_request_count == result.usage.requests == 2
    assert measured.model_request_ms < 200
    assert measured.turn_ms >= 300
    # The two calls ran side by side.
    assert measured.tool_ms >= 600 and 300 <= measured.tool_active_ms < 600
    assert measured.approval_wait_ms == 0          # seen, and there was none
    assert measured.queue_wait_ms is None           # nothing here can see a queue
    assert measured.provider_api_ms is None         # pydantic-ai reports none
    assert measured.partial == []
    assert (measured.harness, measured.model) == ("pydantic-ai", result.usage.calls[0].model)
    assert current_timer.get() is None

    store = RunStore(tmp_path)
    record = _finish(store, _start(store), result.timings)
    assert record.timing.model_request_ms == measured.model_request_ms
    # The spans stay joinable to their turn; the measurement is not kept twice.
    assert record.timings["turn_id"] == record.timing.turns[0].turn_id
    assert "turn" not in record.timings


async def test_waiting_for_an_approval_is_not_tool_time(monkeypatch):
    async def slow_yes(_request):
        await asyncio.sleep(0.2)
        return ApprovalResponse(approved=True)

    async def deploy(ctx) -> str:
        return "deployed"

    monkeypatch.setattr(factory, "_approval_handler", slow_yes)
    monkeypatch.setitem(factory._TOOL_REGISTRY, "deploy", deploy)
    agent, _ = factory.build_agent(_profile(tools=["deploy"], approval_required=["deploy"]))
    measured = _measured(await _harness(agent).run(_turn()))
    assert measured.approval_wait_ms >= 200 and measured.tool_ms < 150


async def test_a_sub_agents_requests_are_the_tools_time_not_the_turns():
    def answer(messages, info):
        time.sleep(0.05)
        return ModelResponse(parts=[TextPart("inner")])

    inner = Agent(FunctionModel(answer), capabilities=[TurnTimingCapability()])
    outer = Agent(FunctionModel(_tool_then_answer), capabilities=[TurnTimingCapability()])

    @outer.tool_plain
    async def build() -> str:
        return (await inner.run("sub")).output

    measured = _measured(await _harness(outer).run(_turn()))
    assert measured.model_request_count == 2 and measured.tool_ms >= 100
    assert measured.partial == []


async def test_a_failed_run_keeps_what_was_measured_and_counts_the_failed_request():
    def boom(messages, info):
        raise RuntimeError("provider down")

    agent = Agent(FunctionModel(boom), capabilities=[TurnTimingCapability()])
    with pytest.raises(RuntimeError) as err:
        await _harness(agent).run(_turn())
    measured = TurnTiming.model_validate(err.value.timings["turn"])
    assert measured.model_request_count == 1 and measured.model_request_ms is not None
    (span,) = [s for s in err.value.timings["spans"] if s["name"] == "model_request"]
    assert span["detail"]["ok"] is False


async def test_an_agent_without_the_recorder_leaves_time_unknown_not_zero():
    agent = Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("x")])))
    measured = _measured(await _harness(agent).run(_turn()))
    assert {k: getattr(measured, k) for k in UNMEASURED} == UNMEASURED
    assert measured.turn_ms is not None


# ── acceptance: an aggregate-only provider (Grok Build) ──────────────────────

async def test_an_aggregate_only_provider_keeps_its_total_and_leaves_the_split_unknown(
        env, tmp_path):  # noqa: F811
    (env.home / "fake-end-usage.json").write_text(json.dumps(
        {"inputTokens": 10, "outputTokens": 3, "apiDurationMs": 15123, "modelCalls": 3}))
    result = await env.harness().run(grok_turn('CALL speak {"text": "x"}\nSAY done'))
    measured = _measured(result)
    assert measured.provider_api_ms == 15123
    # Never derived: not from the aggregate, nor from wall minus tools.
    assert (measured.model_request_count, measured.model_request_ms,
            measured.model_active_ms) == (None, None, None)
    # The gateway serves this profile's every tool, and saw one call and no gate.
    assert measured.tool_ms is not None and measured.approval_wait_ms == 0
    assert measured.queue_wait_ms is not None
    assert (measured.harness, measured.effort, measured.partial) == ("grok-build", "high", [])
    store = RunStore(tmp_path / "runs")
    total = _finish(store, _start(store), result.timings).timing
    assert total.provider_api_ms == 15123 and total.model_active_ms is None


async def test_grok_without_an_aggregate_reports_none(env):  # noqa: F811
    (env.home / "fake-end-usage.json").write_text(json.dumps({"inputTokens": 1}))
    measured = _measured(await env.harness().run(grok_turn("hello")))
    assert measured.provider_api_ms is None and measured.tool_ms == 0


async def test_grok_built_in_tools_make_tool_time_a_lower_bound(env):  # noqa: F811
    h = env.harness()
    h.builtins = frozenset({"web_search"})
    log = SimpleNamespace(timings=[], approval_waits=[])
    timer = TurnTimer()
    h._harvest_waits(log, timer)
    assert timer.turn().tool_ms is None             # none seen is not none made
    now = timing.time.monotonic()
    timer.add("tool_call", now - 1, now)
    seen = timer.turn()
    assert seen.tool_ms == 1000 and seen.partial == ["tool_ms", "tool_active_ms"]


async def test_the_gateway_times_the_approval_apart_from_the_tool(env, monkeypatch):  # noqa: F811
    async def slow_yes(_request):
        await asyncio.sleep(0.2)
        return ApprovalResponse(approved=True)

    monkeypatch.setattr(factory, "_approval_handler", slow_yes)
    h = env.harness()
    env.gateway.profile = grok_profile().model_copy(update={"approval_required": ["speak"]})
    measured = _measured(await h.run(grok_turn('CALL speak {"text": "x"}')))
    assert measured.approval_wait_ms >= 200 and measured.tool_ms < 150


async def test_waiting_to_start_a_process_is_queue_time(env):  # noqa: F811
    """Two cold instances: the second waits behind the first one's start, and
    then for the first process to stop (the cap is one)."""
    h = env.harness(max_processes=1)
    spawn, drop = h._spawn, h._drop

    async def slow_spawn(instance, **kw):
        if instance == "a":
            await asyncio.sleep(0.4)
        return await spawn(instance, **kw)

    async def slow_drop(instance):
        await asyncio.sleep(0.3)
        await drop(instance)

    h._spawn, h._drop = slow_spawn, slow_drop
    first = asyncio.create_task(h.run(grok_turn("one", instance="a", run_id="r1")))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(h.run(grok_turn("two", instance="b", run_id="r2")))
    waits = [_measured(r) for r in await asyncio.gather(first, second)]
    assert waits[0].queue_wait_ms < 200
    assert waits[1].queue_wait_ms >= 250 and waits[1].partial == []

    third = await h.run(grok_turn("three", instance="c", run_id="r3"))    # evicts an idle one
    assert _measured(third).queue_wait_ms >= 300


@pytest.mark.parametrize("stuck", ["tool", "approval"])
async def test_what_a_timed_out_turn_was_waiting_for_is_a_lower_bound(
        env, monkeypatch, stuck):  # noqa: F811
    from miragen.harness.grok import GrokHarnessError
    release = asyncio.Event()

    async def wait(*_a, **_k):
        await release.wait()
        return ApprovalResponse(approved=False)

    if stuck == "tool":
        monkeypatch.setattr(env.gateway, "_execute", wait)
    else:
        monkeypatch.setattr(factory, "_approval_handler", wait)
    h = env.harness(turn_timeout_s=1.0)
    if stuck == "approval":
        env.gateway.profile = grok_profile().model_copy(update={"approval_required": ["speak"]})
    try:
        with pytest.raises(GrokHarnessError, match="exceeded") as err:
            await h.run(grok_turn('CALL speak {"text": "x"}'))
    finally:
        release.set()
    measured = TurnTiming.model_validate(err.value.timings["turn"])
    if stuck == "tool":
        assert measured.tool_ms >= 300 and measured.partial == ["tool_ms", "tool_active_ms"]
    else:
        assert measured.approval_wait_ms >= 300 and measured.partial == ["approval_wait_ms"]


# ── acceptance: resume, retry, replay ────────────────────────────────────────

def _t(turn_id, **kw) -> TurnTiming:
    return TurnTiming(turn_id=turn_id, **{"turn_ms": 1000, **kw})


def _timings(turn: TurnTiming) -> dict:
    return {"spans": [], "summary": {}, "turn": turn.model_dump(mode="json")}


def test_replaying_a_resumed_run_with_retries_counts_each_request_once(tmp_path, clock):
    timer = TurnTimer()
    for start, end, ok in ((0, 1, False), (1, 3, True)):     # a request and its retry
        timer.add("model_request", 1000.0 + start, 1000.0 + end, ok=ok)
    clock.now += 3
    first, second = timer.turn(), _t("second", model_request_count=1, model_request_ms=500,
                                     model_active_ms=500, tool_ms=0, tool_active_ms=0)
    store = RunStore(tmp_path)
    record = _finish(store, _start(store), _timings(first))
    assert (record.timing.model_request_count, record.timing.model_request_ms) == (2, 3000)

    resumed = record.model_copy(update={"status": "running", "resume_count": 1, "blocked_s": 7.0})
    record = _finish(store, resumed, _timings(second))
    # The resumed run's events replayed: both turns arrive again.
    for replayed in (first, second, second):
        record = _finish(store, record, _timings(replayed))
    record = store.get(record.run_id)
    total = record.timing
    assert [t.turn_id for t in total.turns] == [first.turn_id, "second"]
    assert (total.model_request_count, total.model_request_ms, total.model_active_ms) == (
        3, 3500, 3500)
    assert total.idle_ms == 7000


def test_a_turn_seen_part_way_is_replaced_by_its_full_measurement_in_any_order():
    early = _t("t", turn_ms=100, model_request_count=1)
    full = _t("t", turn_ms=900, model_request_count=4)
    assert run_timing([early, full]).model_request_count == 4
    assert run_timing([full, early]).model_request_count == 4


def test_a_turn_nobody_measured_makes_the_total_a_lower_bound(tmp_path):
    store = RunStore(tmp_path)
    record = _finish(store, _start(store), _timings(_t("a", model_request_ms=5, tool_ms=0)))
    assert record.timing.partial == []
    record = _finish(store, record.model_copy(update={"resume_count": 1}))
    assert record.timing.model_request_ms == 5 and record.timing.tool_ms == 0
    assert record.timing.partial == ["model_request_ms", "tool_ms"]
    assert record.timing.provider_api_ms is None    # unknown everywhere stays unknown

    legacy = _start(store).model_copy(update={"resume_count": 2})   # no `timing` at all
    assert _finish(store, legacy, _timings(_t("b", tool_ms=4))).timing.partial == ["tool_ms"]


# ── clock domains ────────────────────────────────────────────────────────────

def test_turns_are_never_merged_on_their_wall_clock_times():
    """Two turns timed on different clocks, whose wall-clock times overlap."""
    at = datetime(2026, 1, 1, tzinfo=UTC)
    turns = [_t(i, started_at=at + timedelta(seconds=n), clock_id=i, clock_start_ms=0,
                model_request_ms=3000, model_active_ms=3000) for n, i in enumerate("ab")]
    assert run_timing(turns).model_active_ms == 6000


def test_provider_time_never_enters_the_measured_request_time(clock):
    timer = TurnTimer()
    timer.add("model_request", 1000.0, 1002.0)
    measured = timer.turn(provider_api_ms=9000)
    assert (measured.model_request_ms, measured.model_active_ms,
            measured.provider_api_ms) == (2000, 2000, 9000)


def test_the_clock_is_named_without_naming_the_machine(monkeypatch):
    timing.clock_id.cache_clear()
    named = timing.clock_id()
    assert named == timing.clock_id() and len(named) == 16

    def unreadable(*_a, **_k):
        raise OSError

    monkeypatch.setattr(timing.Path, "read_text", unreadable)
    timing.clock_id.cache_clear()
    assert timing.clock_id() != named                # this process's own, shared with nobody
    timing.clock_id.cache_clear()


# ── truncation and unfinished intervals ──────────────────────────────────────

def test_totals_cover_requests_past_the_span_cap(clock):
    timer = TurnTimer(spans_cap=10)
    for i in range(50):
        timer.add("model_request", 1000.0 + i, 1000.5 + i)
    out = timer.as_dict()
    assert len(out["spans"]) == 10 and out["spans_truncated"]
    assert (out["turn"]["model_request_count"], out["turn"]["model_request_ms"]) == (50, 25000)


def test_an_interval_still_open_counts_up_to_now_as_a_lower_bound(clock):
    timer = TurnTimer()
    timer.begin("tool_call", tool="build")
    clock.now += 5
    measured = timer.turn()
    assert measured.tool_ms == 5000 and measured.partial == ["tool_ms", "tool_active_ms"]
    clock.now += 5
    assert timer.turn().tool_ms == 5000              # reporting twice does not add


# ── the record ───────────────────────────────────────────────────────────────

def test_wall_time_and_dispatch_are_the_records_and_an_unmeasured_run_says_so(tmp_path):
    store = RunStore(tmp_path)
    record = _start(store).model_copy(
        update={"started_at": datetime.now(UTC) - timedelta(seconds=2)})
    done = _finish(store, record, usage=RunUsage(requests=1))
    assert done.timing.wall_ms == round(done.duration_s * 1000) >= 2000
    assert {k: getattr(done.timing, k) for k in UNMEASURED} == UNMEASURED
    assert done.timing.dispatch_ms is None and done.timing.idle_ms is None

    began = (record.started_at + timedelta(milliseconds=1500)).isoformat()
    timed = _finish(store, record, {**_timings(_t("a")), "started_at": began})
    assert timed.timing.dispatch_ms == 1500


def test_a_clock_set_back_makes_elapsed_time_unknown_not_negative(tmp_path):
    store = RunStore(tmp_path)
    ahead = _start(store).model_copy(update={"started_at": datetime.now(UTC) + timedelta(hours=1)})
    timings = {**_timings(_t("a")), "started_at": datetime.now(UTC).isoformat()}
    timed = _finish(store, ahead, timings).timing
    assert timed.wall_ms is None and timed.dispatch_ms is None


def test_a_malformed_measurement_never_fails_the_finish(tmp_path):
    store = RunStore(tmp_path)
    record = _finish(store, _start(store), {"spans": [], "summary": {}, "turn": {"turn_ms": "x"}})
    assert record.timing.model_request_ms is None and record.timings == {"spans": [], "summary": {}}


def test_the_field_is_additive_both_ways():
    stored = {"run_id": "r", "agent_name": "a", "trigger": "http", "status": "succeeded",
              "prompt": "p", "started_at": "2026-10-12T08:00:00Z",
              "usage": {"requests": 1, "input_tokens": 5, "calls": [{"model": "m"}]}}
    assert RunRecord.model_validate(stored).timing is None
    # The shapes consumers already read did not change.
    assert set(CallUsage.model_fields) == {
        "at", "model", "input_tokens", "cached_input_tokens", "cache_write_tokens",
        "cache_write_1h_tokens", "output_tokens", "speed", "inference_geo"}
    assert "timing" not in RunUsage.model_fields
    dumped = run_timing([_t("a", tool_ms=0)], wall_ms=3).model_dump(mode="json")
    assert dumped["tool_ms"] == 0 and dumped["model_request_ms"] is None
    assert RunTiming.model_validate({**dumped, "from_a_later_version": 1}).wall_ms == 3


def test_tool_lists_fetched_at_the_same_time_count_once():
    timer = TurnTimer()
    for start, end in ((0.0, 0.25), (0.0, 10.0), (11.0, 11.5)):
        timer.add("list_tools", timer.t0 + start, timer.t0 + end)
    assert timer.as_dict()["summary"]["list_tools_ms"] == pytest.approx(10_500)
    assert "list_tools_ms" not in TurnTimer().as_dict()["summary"]
