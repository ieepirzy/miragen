"""The snapshot primitive (miragen/snapshot.py): where a conversation may be
cut, and which run a cut belongs to. The histories are what the app stores for
real pydantic-ai runs, so a change in either shows here."""

import asyncio
import contextlib
import json
import sys
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from typing import get_args

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from miragen.app import app
from miragen.models import AgentProfile, LoadedHistory, RunProvenance, RunTiming, TurnTiming
from miragen.runs import PROMPT_MAX, RunStore
from miragen.snapshot import (
    PART_KINDS,
    SNAPSHOT_FORMAT,
    Cut,
    HistoryUnreadable,
    IncompleteStep,
    InstanceSnapshot,
    NoSuchCut,
    OtherRun,
    Save,
    SnapshotDamaged,
    TurnStart,
    UnknownFormat,
    boundaries,
    read_history,
    read_saves,
    read_snapshot,
    snapshot_of,
    take_snapshot,
    turns,
)

app_module = sys.modules["miragen.app"]
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)


def _asked(messages):
    """The last prompt, without the time the app puts before it."""
    return [part.content for message in messages for part in message.parts
            if isinstance(part, UserPromptPart)][-1].splitlines()[-1]


async def _looks_then_answers(messages, _info):
    """Reads two files at once, then one more, then answers. "fails" fails, and
    "waits" goes on until it is cancelled."""
    if _asked(messages) == "fails":
        raise RuntimeError("no")
    if _asked(messages) == "waits":
        await asyncio.Event().wait()
    results = sum(isinstance(p, ToolReturnPart) for p in messages[-1].parts)
    if results == 2:
        return ModelResponse(parts=[ToolCallPart("read_file", {"path": "c"})])
    if results == 1:
        return ModelResponse(parts=[TextPart(f"answer to {_asked(messages)}")])
    return ModelResponse(parts=[ToolCallPart("read_file", {"path": "a"}),
                                ToolCallPart("read_file", {"path": "b"})])


async def _answers_then_looks(messages, _info):
    """Slowly. pydantic-ai takes the text for the answer and ends the turn
    with a request of its own that says the call was not executed."""
    yield f"answer to {_asked(messages)}"
    await asyncio.sleep(0.1)
    yield {1: DeltaToolCall(name="read_file", json_args='{"path": "a"}', tool_call_id="c")}


class Talk:
    """One instance's conversation, held through the app's own routes."""

    def __init__(self, root, client):
        self.client = client
        self.store = RunStore(root=root / "runs")
        self.path = root / "default.json"
        self.agent = Agent(FunctionModel(_looks_then_answers, stream_function=_answers_then_looks))
        self.agent.tool_plain(self.read_file)

    @staticmethod
    def read_file(path: str) -> str:
        return f"contents of {path}"

    def queue_words(self):
        """From now on the tool queues words of its own for the model."""
        def read_file(ctx: RunContext, path: str) -> str:
            ctx.enqueue("queued words")
            return path

        self.agent = app_module._agent = Agent(FunctionModel(_looks_then_answers))
        self.agent.tool(read_file)

    def cap(self, messages):
        app_module._profile = app_module._profile.model_copy(
            update={"history_max_messages": messages})

    def start(self, prompt, **fields):
        return self.store.start(agent_name="a", trigger="http", prompt=prompt,
                                **{"use_history": True, "instance": "default"} | fields)

    def elsewhere(self, prompt, status="succeeded"):
        """A run of a harness that keeps the session itself."""
        return self.store.finish(self.start(prompt), status=status)

    async def failed(self):
        with contextlib.suppress(RuntimeError):
            await self.client.post("/run", json={"prompt": "fails", "use_history": True})
        return self.runs[-1]

    @contextlib.asynccontextmanager
    async def going_on(self):
        """A run that is waiting for its model."""
        task = asyncio.create_task(self.turn("waits"))
        while not (self.runs and self.runs[-1].status == "running"
                   and self.runs[-1].loaded_history):
            await asyncio.sleep(0.01)
        yield self.runs[-1]
        await self.client.post(f"/runs/{self.runs[-1].run_id}/abandon")
        await task

    async def turn(self, prompt):
        response = await self.client.post("/run", json={"prompt": prompt, "use_history": True})
        return self.store.get(response.json().get("run_id")) if response.is_success else None

    async def streamed(self, prompt):
        response = await self.client.post("/run/stream",
                                          json={"prompt": prompt, "use_history": True})
        assert "[DONE]" in response.text
        return self.store.get(response.headers["X-Miragen-Run-Id"])

    @property
    def runs(self):
        return self.store.of_instance("default")

    @property
    def saves(self):
        return read_saves(self.path.with_name("default.runs.jsonl"))

    def snapshot(self, cut=None):
        return take_snapshot(read_history(self.path), self.runs, self.saves,
                             instance="default", cut=cut)


@pytest.fixture
async def talk(tmp_path, monkeypatch):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        talk = Talk(tmp_path, client)
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        monkeypatch.setattr(app_module, "_run_store", talk.store)
        monkeypatch.setattr(app_module, "_agent", talk.agent)
        monkeypatch.setattr(app_module, "_profile", AgentProfile.model_validate({
            "name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
            "spec": {"model": "anthropic:claude-haiku-4-5", "instructions": "Test."}}))
        yield talk


def _others(snapshot):
    return [(run.run_id, run.status) for run in snapshot.other_runs]


def _said(messages):
    """What each message says, so that a test can name the messages it means."""
    return [" ".join(str(part.get("content") or part["part_kind"]).splitlines()[-1]
                     for part in message["parts"]) for message in messages]


def _kinds(messages):
    return [[part["part_kind"] for part in m["parts"]] for m in messages]


def _request(*parts, **fields):
    return {"kind": "request", "parts": list(parts)} | fields


def _response(*parts, **fields):
    return {"kind": "response", "parts": list(parts)} | fields


def _nested(value, levels):
    for _ in range(levels):
        value = [value]
    return value


def _call(call_id, kind="tool-call"):
    return {"part_kind": kind, "tool_call_id": call_id, "tool_name": "t", "args": {}}


def _result(call_id, kind="tool-return"):
    return {"part_kind": kind, "tool_call_id": call_id, "tool_name": "t", "content": "x"}


PROMPT = {"part_kind": "user-prompt", "content": "hi"}
TEXT = {"part_kind": "text", "content": "ok"}


class TestBoundaries:
    async def test_never_between_a_call_and_its_result(self, talk):
        await talk.turn("look")
        messages = read_history(talk.path)
        assert _kinds(messages) == [["user-prompt"], ["tool-call", "tool-call"],
                                    ["tool-return", "tool-return"], ["tool-call"],
                                    ["tool-return"], ["text"]]
        assert boundaries(messages) == [1, 3, 5, 6]

    def test_waits_for_every_parallel_call(self):
        messages = [_request(PROMPT), _response(_call("1"), _call("2")),
                    _request(_result("1")), _request(_result("2"))]
        assert boundaries(messages) == [1, 4]

    def test_a_refusal_or_retry_is_a_result(self):
        assert boundaries([_response(_call("1")), _request(_result("1", "retry-prompt"))]) == [2]

    def test_a_provider_side_call_needs_its_result_too(self):
        alone = _response(_call("1", "builtin-tool-call"))
        paired = _response(_call("2", "builtin-tool-call"), _result("2", "builtin-tool-return"))
        assert boundaries([alone]) == []
        assert boundaries([paired]) == [1]

    def test_a_provider_side_call_ends_when_the_model_is_asked_again(self):
        """Its result can no longer come; it does not block every later cut."""
        messages = [_request(PROMPT), _response(_call("1", "builtin-tool-call")),
                    _request(PROMPT), _response(TEXT)]
        assert boundaries(messages) == [1, 3, 4]

    def test_a_kind_of_part_it_does_not_know_is_refused(self):
        """It may be a call that waits for its result."""
        with pytest.raises(HistoryUnreadable, match="native-tool-call"):
            boundaries([_response(_call("1", "native-tool-call"))])

    def test_it_knows_every_kind_that_pydantic_ai_stores(self):
        def kinds(union):
            members = get_args(union)
            return set().union(*map(kinds, members)) if members else (
                {union.part_kind} if isinstance(union, type) else set())
        assert PART_KINDS == kinds(ModelRequestPart) | kinds(ModelResponsePart)

    def test_an_id_used_again_is_a_new_call(self):
        messages = [_response(_call("1")), _request(_result("1")), _response(_call("1"))]
        assert boundaries(messages) == [2]

    def test_a_result_without_its_call_does_not_settle_a_later_one(self):
        """What is left when an old message was dropped from the front."""
        assert boundaries([_request(_result("1")), _response(_call("1"))]) == [1]

    def test_a_half_received_answer_is_not_complete(self):
        assert boundaries([_request(PROMPT), _response(TEXT, state="interrupted")]) == [1]

    def test_words_that_came_with_results_are_not_split_off(self):
        messages = [_response(_call("1")), _request(_result("1"), PROMPT)]
        assert boundaries(messages) == [2]


class TestLastCompleteStep:
    async def test_the_whole_conversation_when_it_ends_complete(self, talk):
        await talk.turn("first")
        last = await talk.turn("second")
        snapshot = talk.snapshot()
        assert snapshot.format == SNAPSHOT_FORMAT
        assert snapshot.messages == json.loads(talk.path.read_bytes())
        assert (snapshot.run_id, snapshot.step) == (last.run_id, 3)

    async def test_leaves_a_call_in_flight_out(self, talk):
        await talk.turn("first")
        messages = read_history(talk.path)[:4]
        snapshot = take_snapshot(messages, talk.runs, talk.saves, instance="default")
        assert snapshot.messages == messages[:3]
        assert (snapshot.step, snapshot.left_out) == (1, 1)

    async def test_can_be_sent_to_a_model(self, talk):
        await talk.turn("first")
        messages = ModelMessagesTypeAdapter.validate_python(talk.snapshot().messages)
        result = await talk.agent.run("and now?", message_history=messages)
        assert result.output == "answer to and now?"

    async def test_what_the_reader_changes_stays_in_the_snapshot(self, talk):
        """An export redacts in place."""
        await talk.turn("first")
        messages = read_history(talk.path)
        snapshot = take_snapshot(messages, talk.runs, talk.saves, instance="default")
        snapshot.messages[0]["parts"][0]["content"] = "[redacted]"
        assert "first" in messages[0]["parts"][0]["content"]

    async def test_an_empty_conversation(self, talk):
        snapshot = talk.snapshot()
        assert (snapshot.messages, snapshot.run_id, snapshot.at) == ([], None, None)
        assert (snapshot.held, snapshot.missing_runs, snapshot.other_runs) == (None, [], [])
        assert snapshot.as_sent is None  # nothing says that there never was one


class TestCutInARun:
    async def test_step_0_is_the_input_and_nothing_after_it(self, talk):
        await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert snapshot.messages == read_history(talk.path)[:7]
        assert _said(snapshot.messages)[-1] == "second"
        assert (snapshot.run_id, snapshot.step, snapshot.input_from) == (
            second.run_id, 0, "history")
        assert second.started_at <= snapshot.at <= second.finished_at

    @pytest.mark.parametrize(("step", "kept"), [(1, 9), (2, 11), (3, 12)])
    async def test_later_steps(self, talk, step, kept):
        await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        assert len(talk.snapshot(Cut(run_id=second.run_id, step=step)).messages) == kept

    async def test_a_step_that_is_not_there_is_refused(self, talk):
        run = await talk.turn("first")
        with pytest.raises(NoSuchCut, match="has 3 complete steps after its input, not 4"):
            talk.snapshot(Cut(run_id=run.run_id, step=4))

    async def test_a_moment_goes_back_to_the_last_complete_step(self, talk):
        run = await talk.turn("first")
        messages = read_history(talk.path)
        calls_out = datetime.fromisoformat(messages[1]["timestamp"])
        snapshot = talk.snapshot(Cut(run_id=run.run_id, at=calls_out))
        assert snapshot.messages == messages[:1]
        assert snapshot.at < calls_out

    async def test_results_that_came_together_count_from_the_last(self, talk):
        run = await talk.turn("first")
        messages = read_history(talk.path)
        first, last = messages[2]["parts"]
        last["timestamp"] = messages[2]["timestamp"]
        first["timestamp"] = run.started_at.isoformat()
        cut = Cut(run_id=run.run_id, step=1)
        snapshot = take_snapshot(messages, talk.runs, talk.saves, instance="default", cut=cut)
        assert snapshot.at == datetime.fromisoformat(last["timestamp"]) > run.started_at

    async def test_a_moment_before_the_run_is_refused(self, talk):
        run = await talk.turn("first")
        with pytest.raises(NoSuchCut, match="nothing of run"):
            talk.snapshot(Cut(run_id=run.run_id, at=run.started_at - timedelta(seconds=1)))

    async def test_an_answer_counts_from_when_it_was_complete(self, talk):
        """pydantic-ai stamps a streamed answer when it begins."""
        run = await talk.streamed("first")
        began = datetime.fromisoformat(read_history(talk.path)[1]["timestamp"])
        assert run.finished_at - began > timedelta(seconds=0.1)
        during = talk.snapshot(Cut(run_id=run.run_id, at=began + timedelta(seconds=0.05)))
        assert (_said(during.messages), during.left_out) == (["first"], 1)
        after = talk.snapshot(Cut(run_id=run.run_id, at=run.finished_at))
        assert "answer to first" in _said(after.messages)[1]

    async def test_an_answer_without_a_known_end_is_left_out_and_counted(self, talk):
        run = await talk.turn("first")
        messages = read_history(talk.path)
        unfinished = run.model_copy(update={"finished_at": None})
        snapshot = take_snapshot(messages, [unfinished], talk.saves, instance="default",
                                 cut=Cut(run_id=run.run_id, at=run.finished_at))
        assert (snapshot.messages, snapshot.left_out) == (messages[:5], 1)
        begun = datetime.fromisoformat(messages[3]["timestamp"])
        earlier = take_snapshot(messages, [unfinished], talk.saves, instance="default",
                                cut=Cut(run_id=run.run_id, at=begun))
        assert (earlier.messages, earlier.left_out) == (messages[:3], 1)  # what came later is not
        timeless = [*messages[:5], messages[5] | {"timestamp": None}]
        assert timeless[5]["parts"][0].get("timestamp") is None
        unsure = take_snapshot(timeless, [unfinished], talk.saves, instance="default",
                               cut=Cut(run_id=run.run_id, at=begun))
        assert (unsure.messages, unsure.left_out) == (messages[:3], 2)  # it may have begun by then
        whole = take_snapshot(messages, [unfinished], talk.saves, instance="default")
        assert (whole.messages, whole.at) == (messages, None)

    async def test_the_next_request_shows_that_an_answer_was_complete(self, talk):
        first = await talk.turn("first")
        second = await talk.turn("second")
        unfinished = first.model_copy(update={"finished_at": None})
        snapshot = take_snapshot(read_history(talk.path), [unfinished, second], talk.saves,
                                 instance="default", cut=Cut(run_id=first.run_id, step=3))
        assert second.started_at <= snapshot.at <= second.finished_at

    async def test_another_conversations_run_is_refused(self, talk):
        await talk.turn("first")
        other = talk.start("elsewhere", instance="other")
        with pytest.raises(NoSuchCut, match="not one of this conversation's runs"):
            talk.snapshot(Cut(run_id=other.run_id))

    def test_step_and_moment_together_are_refused(self):
        with pytest.raises(ValidationError, match="not both"):
            Cut(run_id="r", step=1, at=T0)


class TestRunTheHistoryDoesNotHold:
    async def test_a_running_run_is_cut_at_its_input(self, talk):
        first = await talk.turn("first")
        async with talk.going_on() as running:
            snapshot = talk.snapshot(Cut(run_id=running.run_id))
        assert snapshot.messages[:-1] == read_history(talk.path)
        assert snapshot.messages[-1]["parts"] == [{
            "part_kind": "user-prompt", "content": running.prompt,
            "timestamp": running.started_at.isoformat()}]
        assert (snapshot.input_from, snapshot.at) == ("run_record", running.started_at)
        assert (snapshot.held, snapshot.as_sent) == ("complete", False)
        assert [(t.run_id, t.start) for t in snapshot.turns] == [
            (first.run_id, 0), (running.run_id, 6)]
        # Stored somewhere as a history, it would otherwise look like the real thing.
        assert snapshot.messages[-1]["metadata"] == {"miragen_input_from": "run_record"}
        ModelMessagesTypeAdapter.validate_python(snapshot.messages)

    async def test_nothing_of_a_later_run_comes_with_a_failed_one(self, talk):
        await talk.turn("first")
        failed = await talk.failed()
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=failed.run_id))
        assert len(snapshot.messages) == 7
        assert "third" not in json.dumps(snapshot.messages)

    async def test_what_came_before_is_what_the_run_loaded_and_not_what_was_earlier(self, talk):
        """The second run was still going when this one started."""
        first = await talk.turn("first")
        async with talk.going_on() as running:
            loaded = running.loaded_history
        second = await talk.turn("second")
        late = talk.start("late")
        late.loaded_history = loaded
        talk.store.save(late)
        snapshot = talk.snapshot(Cut(run_id=late.run_id))
        assert [t.run_id for t in snapshot.turns] == [first.run_id, late.run_id]
        assert (snapshot.held, snapshot.missing_runs) == ("complete", [])
        assert _others(snapshot) == [(running.run_id, "abandoned"), (second.run_id, "succeeded")]

    async def test_without_what_it_loaded_there_is_only_its_input(self, talk):
        """A record from before that was written down."""
        first = await talk.turn("first")
        old = talk.start("second")
        snapshot = talk.snapshot(Cut(run_id=old.run_id))
        assert (_said(snapshot.messages), snapshot.held) == (["second"], None)
        assert _others(snapshot) == [(first.run_id, "succeeded")]
        both = [run.model_copy(update={"loaded_history": None}) for run in talk.runs]
        assert take_snapshot(read_history(talk.path), both, talk.saves, instance="default",
                             cut=Cut(run_id=old.run_id)).held is None
        alone = take_snapshot([], [old], instance="default", cut=Cut(run_id=old.run_id))
        assert (alone.held, alone.missing_runs) == (None, [])

    async def test_a_history_it_loaded_that_nobody_knows_is_not_held(self, talk):
        run = talk.start("second")
        run.loaded_history = LoadedHistory(messages_run_id="gone", message_count=4)
        snapshot = take_snapshot([], [run], instance="default", cut=Cut(run_id=run.run_id))
        assert (snapshot.held, snapshot.missing_runs) == ("not_held", [])

    async def test_its_steps_are_refused(self, talk):
        running = talk.start("first")
        with pytest.raises(NoSuchCut, match="only be cut at its input"):
            talk.snapshot(Cut(run_id=running.run_id, step=1))

    async def test_a_moment_before_it_started_is_refused(self, talk):
        running = talk.start("first")
        with pytest.raises(NoSuchCut, match="had not started"):
            talk.snapshot(Cut(run_id=running.run_id,
                              at=running.started_at - timedelta(seconds=1)))

    async def test_a_cut_off_prompt_is_said_to_be(self, talk):
        run = talk.start("x" * (PROMPT_MAX + 1))
        assert talk.snapshot(Cut(run_id=run.run_id)).input_from == "run_record_truncated"

    async def test_a_run_without_a_conversation(self, talk):
        run = talk.start("alone", use_history=False, instance=None)
        snapshot = take_snapshot([], [run], instance=None, cut=Cut(run_id=run.run_id))
        assert (snapshot.instance, len(snapshot.messages), snapshot.other_runs) == (None, 1, [])
        assert snapshot.held == "complete"


class TestAlreadyCut:
    """snapshot_of: for a caller that knows its cut."""

    async def test_keeps_what_the_caller_says_of_the_cut(self, talk):
        """An edited view: its steps cannot be counted from the messages."""
        run = talk.start("hi", model="test:m")
        view = [_request(PROMPT), _response(TEXT)]
        start = TurnStart(run_id=run.run_id, start=0, trigger="http", requested_by=None)
        snapshot = snapshot_of(view, instance="default", run=run, step=17, at=T0,
                               held="partial", missing_runs=["r"], as_sent=True,
                               other_runs=[OtherRun(run_id="o", status="failed")],
                               turn_starts=[start])
        assert (snapshot.messages, snapshot.step, snapshot.at) == (view, 17, T0)
        assert (snapshot.held, snapshot.missing_runs, snapshot.as_sent) == ("partial", ["r"], True)
        assert (snapshot.turns, _others(snapshot)) == ([start], [("o", "failed")])
        assert (snapshot.run_id, snapshot.profile.model) == (run.run_id, "test:m")

    @pytest.mark.parametrize("messages", [
        [_response(_call("1"))],
        [_request(PROMPT), _response(_call("1"))],
        [_request(PROMPT), _response(TEXT, state="interrupted")]])
    def test_refuses_messages_that_end_inside_a_step(self, messages):
        with pytest.raises(IncompleteStep):
            snapshot_of(messages, instance="default", run=None, step=0)

    def test_what_it_is_not_told_stays_unknown(self):
        snapshot = snapshot_of([_request(PROMPT)], instance="default", run=None, step=0)
        assert (snapshot.held, snapshot.as_sent, snapshot.profile, snapshot.at) == (
            None, None, None, None)


class TestWhatIsMissing:
    async def test_nothing(self, talk):
        first = await talk.turn("first")
        await talk.turn("second")
        for snapshot in (talk.snapshot(), talk.snapshot(Cut(run_id=first.run_id, step=1))):
            assert (snapshot.held, snapshot.missing_runs, snapshot.as_sent) == (
                "complete", [], True)

    async def test_dropped_from_the_front(self, talk):
        """The last run saved what it was given; an earlier one was given more
        than the history holds now."""
        talk.cap(8)
        first = await talk.turn("first")
        second = await talk.turn("second")
        third = await talk.turn("third")
        now = talk.snapshot()
        assert (now.held, now.missing_runs, now.as_sent) == ("partial", [first.run_id], True)
        assert [t.run_id for t in now.turns] == [first.run_id, second.run_id, third.run_id]
        earlier = talk.snapshot(Cut(run_id=second.run_id, step=1))
        assert (earlier.held, earlier.as_sent) == ("partial", None)

    async def test_an_earlier_turn_that_is_first_now(self, talk):
        """Of what came before it, nothing is here."""
        talk.cap(6)
        first = await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert (_said(snapshot.messages), snapshot.input_from) == (["second"], "history")
        assert (snapshot.held, snapshot.missing_runs, snapshot.as_sent) == (
            "not_held", [first.run_id], None)

    async def test_a_run_that_overlapped_is_not_part_of_it(self, talk):
        await talk.turn("first")
        before = talk.path.read_bytes()
        second = await talk.turn("second")
        talk.path.write_bytes(before)  # what the third had loaded
        await talk.turn("third")
        now = talk.snapshot()
        assert (now.held, now.missing_runs, now.as_sent) == ("complete", [], True)
        assert _others(now) == [(second.run_id, "succeeded")]
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert _said(snapshot.messages)[-1] == "second" and len(snapshot.messages) == 7

    async def test_nor_is_one_that_failed_or_is_going_on(self, talk):
        """And it makes no difference when its record is gone."""
        await talk.turn("first")
        failed = await talk.failed()
        third = await talk.turn("third")
        async with talk.going_on() as running:
            now = talk.snapshot()
            assert (now.held, now.missing_runs, now.as_sent) == ("complete", [], True)
            assert _others(now) == [(failed.run_id, "failed"), (running.run_id, "running")]
        snapshot = talk.snapshot(Cut(run_id=third.run_id))
        assert (snapshot.held, _others(snapshot)) == ("complete", [(failed.run_id, "failed")])
        kept = [run for run in talk.runs if run.run_id != failed.run_id]
        pruned = take_snapshot(read_history(talk.path), kept, talk.saves, instance="default",
                               cut=Cut(run_id=third.run_id))
        assert pruned == snapshot.model_copy(update={"other_runs": []})

    async def test_a_run_that_started_during_the_turn_is_there_from_then_on(self, talk):
        started = {}

        async def answers_during_another_run(messages, info):
            if _asked(messages) == "first" and not started:
                started["other"] = talk.store.finish(talk.start("other"), status="failed")
            return await _looks_then_answers(messages, info)

        app_module._agent.model = FunctionModel(answers_during_another_run)
        first = await talk.turn("first")
        at_input = talk.snapshot(Cut(run_id=first.run_id))
        assert at_input.other_runs == [] and at_input.at < started["other"].started_at
        later = talk.snapshot(Cut(run_id=first.run_id, step=1))
        assert _others(later) == [(started["other"].run_id, "failed")]

    async def test_a_harness_that_keeps_its_own_session_is_not_an_empty_conversation(self, talk):
        runs = [talk.elsewhere("first"), talk.elsewhere("second")]
        now = talk.snapshot()
        assert (now.messages, now.held, now.as_sent) == ([], "not_held", None)
        assert _others(now) == [(run.run_id, "succeeded") for run in runs]
        second = talk.snapshot(Cut(run_id=runs[1].run_id))
        assert (_said(second.messages), second.held) == (["second"], "not_held")
        assert _others(second) == [(runs[0].run_id, "succeeded")]
        first = talk.snapshot(Cut(run_id=runs[0].run_id))
        assert (first.held, first.other_runs) == (None, [])
        pruned = take_snapshot([], [], instance="default")
        assert (pruned.held, pruned.as_sent) == (None, None)
        failed = talk.elsewhere("third", status="failed")
        assert take_snapshot([], [failed], instance="default").held is None

    async def test_a_history_that_is_gone_and_was_saved(self, talk):
        await talk.turn("first")
        now = take_snapshot([], [], talk.saves, instance="default")
        assert (now.held, now.as_sent) == ("not_held", None)

    async def test_a_conversation_that_was_deleted(self, talk):
        first = await talk.turn("first")
        second = await talk.turn("second")
        assert (await talk.client.delete("/instances/default")).is_success
        third = await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert (_said(snapshot.messages), snapshot.held) == (["second"], "not_held")
        assert _others(snapshot) == [(first.run_id, "succeeded")]
        for cut in (None, Cut(run_id=third.run_id)):
            now = talk.snapshot(cut)
            assert (now.held, now.missing_runs, now.as_sent) == ("complete", [], True)
            assert _others(now) == [(first.run_id, "succeeded"), (second.run_id, "succeeded")]

    async def test_an_instance_that_was_deleted_may_be_empty(self, talk):
        run = await talk.turn("first")
        await talk.client.delete("/instances/default")
        now = talk.snapshot()
        assert (now.messages, now.held, now.as_sent) == ([], None, None)
        assert _others(now) == [(run.run_id, "succeeded")]

    async def test_as_far_back_as_the_records_go(self, talk):
        talk.cap(1)
        first = await talk.turn("first")
        second = await talk.turn("second")
        third = await talk.turn("third")
        assert talk.snapshot(Cut(run_id=third.run_id)).missing_runs == [
            first.run_id, second.run_id]
        messages = read_history(talk.path)
        snapshot = take_snapshot(messages, [third], talk.saves, instance="default")
        assert (snapshot.held, snapshot.missing_runs) == ("partial", [second.run_id])
        unlinked = take_snapshot(messages, [third], talk.saves[2:], instance="default")
        assert (unlinked.held, unlinked.missing_runs) == ("partial", [])
        await talk.turn("fourth")
        assert talk.snapshot().missing_runs == [first.run_id, second.run_id, third.run_id]

    @pytest.mark.parametrize("cap", [0, 7])
    async def test_a_record_that_is_pruned_takes_answers_away_and_changes_none(self, talk, cap):
        """The oldest records go first, of all instances together."""
        talk.cap(cap)
        await talk.turn("first")
        await talk.failed()
        for prompt in ("second", "third"):
            await talk.turn(prompt)
        messages, saves, runs = read_history(talk.path), talk.saves, talk.runs
        for run in [None, *runs]:
            cut = run and Cut(run_id=run.run_id)
            full = take_snapshot(messages, runs, saves, instance="default", cut=cut)
            for pruned in range(1, runs.index(run) + 1 if run else len(runs) + 1):
                left = take_snapshot(messages, runs[pruned:], saves, instance="default", cut=cut)
                assert left.held in (full.held, None) and left.as_sent in (full.as_sent, None)
                assert set(left.missing_runs) <= set(full.missing_runs)
                assert {o for o, _ in _others(left)} <= {o for o, _ in _others(full)}
                assert left.messages == full.messages

    async def test_without_the_link_it_cannot_be_told(self, talk):
        """Saved before it was written down."""
        await talk.turn("first")
        await talk.turn("second")
        for saves in ((), [Save(run_id=save.run_id, at=save.at) for save in talk.saves]):
            now = take_snapshot(read_history(talk.path), talk.runs, saves, instance="default")
            assert [t.run_id for t in now.turns] == [None, None]
            assert (now.held, now.missing_runs, now.as_sent) == (None, [], None)
            assert _others(now) == [(run.run_id, "succeeded") for run in talk.runs]
            assert (now.run_id, now.profile, now.step) == (None, None, None)

    async def test_without_its_record_it_cannot_be_told_either(self, talk):
        """A record is pruned while the turn is still in the history."""
        first = await talk.turn("first")
        second = await talk.turn("second")
        messages = read_history(talk.path)
        now = take_snapshot(messages, [second], talk.saves, instance="default")
        assert [t.run_id for t in now.turns] == [first.run_id, second.run_id]
        assert (now.held, now.missing_runs, now.as_sent) == (None, [], True)
        now = take_snapshot(messages, [first], talk.saves, instance="default")
        assert (now.held, now.as_sent, now.run_id, now.step) == ("complete", None, None, None)

    async def test_a_turn_of_no_known_run_in_the_middle(self, talk):
        """The line of the second save was cut short. Each save holds the one
        before it, so the first turn is enough to tell."""
        runs = [await talk.turn(prompt) for prompt in ("first", "second", "third")]
        saves = [talk.saves[0], Save(), talk.saves[2]]
        for cut in (None, Cut(run_id=runs[2].run_id)):
            snapshot = take_snapshot(read_history(talk.path), runs, saves, instance="default",
                                     cut=cut)
            assert [t.run_id for t in snapshot.turns] == [runs[0].run_id, None, runs[2].run_id]
            assert (snapshot.held, _others(snapshot)) == (
                "complete", [(runs[1].run_id, "succeeded")])

    @pytest.mark.parametrize("known", [True, False])
    async def test_the_first_line_is_not_taken_for_the_first_turn(self, talk, known):
        """A history that was moved here without its lines, or whose first line
        could not be written. The run's own record says that it was given more."""
        await talk.turn("first")
        talk.path.with_name("default.runs.jsonl").unlink()
        second = await talk.turn("second")
        talk.cap(6)
        third = await talk.turn("third")
        runs = talk.runs if known else [second, third]
        snapshot = take_snapshot(read_history(talk.path), runs, talk.saves, instance="default",
                                 cut=Cut(run_id=second.run_id))
        assert _said(snapshot.messages) == ["second"]
        assert (snapshot.held, snapshot.as_sent) == ("not_held", None)
        now = take_snapshot(read_history(talk.path), runs, talk.saves, instance="default")
        assert (now.held, now.as_sent) == ("partial", True)

    async def test_a_run_whose_note_failed(self, talk):
        """Nothing says what it was given."""
        run = await talk.turn("first")
        run = run.model_copy(update={"loaded_history": None})
        now = take_snapshot(read_history(talk.path), [run], talk.saves, instance="default")
        assert (now.held, now.as_sent, now.step) == (None, None, 3)
        second = await talk.turn("second")
        now = take_snapshot(read_history(talk.path), [run, second], talk.saves,
                            instance="default")
        assert (now.held, now.missing_runs, now.as_sent) == (None, [], True)


class TestATurnThatLostItsStart:
    """history_max_messages counts messages, not turns."""

    @pytest.mark.parametrize("cap", [1, 3, 5])
    async def test_only_its_recorded_input_is_left_to_cut_at(self, talk, cap):
        talk.cap(cap)
        first = await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        for step in (1, 2, 3):
            with pytest.raises(NoSuchCut, match="only be cut at its input"):
                talk.snapshot(Cut(run_id=second.run_id, step=step))
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert _said(snapshot.messages) == ["second"]
        assert (snapshot.step, snapshot.input_from) == (0, "run_record")
        assert (snapshot.held, snapshot.missing_runs) == ("not_held", [first.run_id])

    async def test_what_is_left_is_a_snapshot_without_a_step(self, talk):
        """miragen drops messages before a turn, not after it, so its own last
        turn is whole. Another writer's need not be, and can still be moved."""
        run = await talk.turn("first")
        messages = read_history(talk.path)[2:]
        now = take_snapshot(messages, talk.runs, talk.saves, instance="default")
        assert (now.messages, now.run_id, now.step) == (messages, run.run_id, None)
        assert (now.held, now.missing_runs, now.as_sent) == ("partial", [run.run_id], None)
        assert read_snapshot(now.model_dump_json()) == now

    async def test_nor_is_a_turn_exact_whose_run_was_given_more(self, talk):
        """It has its start, and another writer dropped what was before it."""
        await talk.turn("first")
        await talk.turn("second")
        now = take_snapshot(read_history(talk.path)[6:], talk.runs, talk.saves, instance="default")
        assert (_said(now.messages)[0], now.step) == ("second", 3)
        assert (now.held, now.as_sent) == ("not_held", None)
        await talk.turn("third")
        now = take_snapshot(read_history(talk.path)[6:], talk.runs, talk.saves, instance="default")
        assert (_said(now.messages)[0], now.step) == ("second", 3)
        assert (now.held, now.as_sent) == ("partial", None)

    async def test_nor_one_whose_run_was_given_less(self, talk):
        """Another writer put something before it."""
        await talk.turn("first")
        messages = [_request(PROMPT), _response(TEXT), *read_history(talk.path)]
        now = take_snapshot(messages, talk.runs, talk.saves, instance="default")
        assert (now.step, now.held, now.as_sent) == (3, None, None)

    async def test_words_that_a_tool_added_are_not_its_input(self, talk):
        run = await talk.turn("first")
        messages = read_history(talk.path)[2:]
        messages[0]["parts"].append(PROMPT)
        assert [t.whole for t in turns(messages, [run])] == [False]

    async def test_nor_are_words_that_a_tool_queued(self, talk):
        """Trimming fell between the tool's result and the words, which look
        just like a prompt."""
        talk.queue_words()
        first = await talk.turn("first")
        stored = _said(read_history(talk.path))
        assert stored[-2] == "queued words"
        talk.cap(2)
        second = await talk.turn("second")
        assert _said(read_history(talk.path))[:2] == stored[-2:]
        snapshot = talk.snapshot(Cut(run_id=first.run_id))
        assert (_said(snapshot.messages), snapshot.input_from) == (["first"], "run_record")
        with pytest.raises(NoSuchCut):
            talk.snapshot(Cut(run_id=first.run_id, step=1))
        later = talk.snapshot(Cut(run_id=second.run_id))
        assert (later.held, later.as_sent) == (None, True)

    async def test_nor_are_words_that_only_begin_like_it(self, talk):
        run = talk.start("look")
        message = _request(PROMPT | {"content": "look at this"}, run_id=run.run_id)
        assert [t.whole for t in turns([message], [run])] == [None]

    async def test_a_prompt_that_the_record_cut_short_is_still_the_input(self, talk):
        prompt = "x" * (PROMPT_MAX + 1)
        run = await talk.turn(prompt)
        snapshot = talk.snapshot(Cut(run_id=run.run_id))
        assert (_said(snapshot.messages), snapshot.input_from) == ([prompt], "history")

    async def test_two_parts_of_one_run(self, talk):
        """Another writer's history: which part the cut means cannot be told."""
        first = await talk.turn("first")
        await talk.turn("second")
        messages = read_history(talk.path)
        with pytest.raises(NoSuchCut, match="cannot be told"):
            take_snapshot([*messages, *messages[:6]], talk.runs, talk.saves, instance="default",
                          cut=Cut(run_id=first.run_id))

    async def test_a_turn_that_began_before_a_call_had_its_result(self, talk):
        """Its input is not a complete step."""
        first = await talk.turn("first")
        second = await talk.turn("second")
        messages = read_history(talk.path)
        del messages[2:6]
        with pytest.raises(NoSuchCut, match="had no result"):
            take_snapshot(messages, [first, second], talk.saves, instance="default",
                          cut=Cut(run_id=second.run_id))


class TestJoinedRequests:
    """A streamed turn can end with a request, which pydantic-ai joins with the
    next input, and a tool can queue words that are joined with its result."""

    async def test_each_streamed_turn_keeps_its_own_messages(self, talk):
        runs = [await talk.streamed(p) for p in ("first", "second", "third")]
        assert None in [m.get("run_id") for m in json.loads(talk.path.read_bytes())]
        messages = read_history(talk.path)
        found = turns(messages, runs, talk.saves)
        assert [(t.run_id, t.start, t.end) for t in found] == [
            (runs[0].run_id, 0, 3), (runs[1].run_id, 3, 6), (runs[2].run_id, 6, 9)]
        assert [_said(messages)[t.start] for t in found] == ["first", "second", "third"]
        ModelMessagesTypeAdapter.validate_python(messages)

    async def test_step_0_has_the_input_and_no_answer(self, talk):
        await talk.streamed("first")
        second = await talk.streamed("second")
        await talk.streamed("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert _said(snapshot.messages)[-1] == "second"
        assert "answer to second" not in json.dumps(snapshot.messages)
        assert second.started_at <= snapshot.at <= second.finished_at

    async def test_each_was_given_what_is_here(self, talk):
        """More messages than its run counted: the joined ones are taken apart."""
        runs = [await talk.streamed(p) for p in ("first", "second", "third", "fourth")]
        snapshots = [talk.snapshot(Cut(run_id=run.run_id)) for run in runs]
        assert [s.as_sent for s in snapshots] == [True] * 4
        assert [run.loaded_history.message_count for run in runs] == [0, 3, 6, 8]
        assert [s.turns[-1].start for s in snapshots] == [0, 3, 6, 9]

    async def test_an_earlier_answer_has_its_tool_result_and_not_the_next_words(self, talk):
        first = await talk.streamed("first")
        await talk.streamed("second")
        await talk.streamed("third")
        snapshot = talk.snapshot(Cut(run_id=first.run_id, step=1))
        assert _kinds(snapshot.messages) == [["user-prompt"], ["text", "tool-call"],
                                             ["tool-return"]]
        assert "second" not in json.dumps(snapshot.messages)
        assert first.started_at <= snapshot.at <= first.finished_at

    async def test_after_old_messages_were_dropped(self, talk):
        talk.cap(5)
        for prompt in ("first", "second", "third", "fourth"):
            await talk.streamed(prompt)
        for run in talk.runs:
            snapshot = talk.snapshot(Cut(run_id=run.run_id))
            assert snapshot.messages[-1]["parts"][-1]["content"] == run.prompt
            assert f"answer to {_said(snapshot.messages)[-1]}" not in json.dumps(snapshot.messages)

    async def test_can_be_sent_to_a_model(self, talk):
        for prompt in ("first", "second", "third"):
            await talk.streamed(prompt)
        messages = ModelMessagesTypeAdapter.validate_python(talk.snapshot().messages)
        result = await talk.agent.run("and now?", message_history=messages)
        assert result.output == "answer to and now?"

    async def test_one_that_is_first_now_names_no_run(self, talk):
        """The turn after it does, and says what came before."""
        first = await talk.streamed("first")
        second = await talk.streamed("second")
        talk.cap(4)
        await talk.streamed("third")
        assert json.loads(talk.path.read_bytes())[0].get("run_id") is None
        now = talk.snapshot()
        assert (now.held, now.missing_runs) == ("partial", [first.run_id, second.run_id])
        assert (now.other_runs, now.as_sent) == ([], True)
        # The line of the first run says that its messages are not that one.
        gone = talk.snapshot(Cut(run_id=first.run_id))
        assert (_said(gone.messages), gone.input_from) == (["first"], "run_record")

    async def test_words_a_tool_queued_stay_in_its_turn(self, talk):
        talk.queue_words()
        runs = [await talk.turn(p) for p in ("first", "second", "third")]
        raw = json.loads(talk.path.read_bytes())
        assert None in [m.get("run_id") for m in raw]
        found = turns(read_history(talk.path), runs, talk.saves)
        assert [t.run_id for t in found] == [run.run_id for run in runs]
        assert [t.whole for t in found] == [True] * 3
        assert [talk.snapshot(Cut(run_id=run.run_id)).as_sent for run in runs] == [True] * 3

    async def test_one_with_two_inputs_is_not_split(self, talk):
        """Whose words the first are cannot be told, so neither run gets them."""
        runs = [await talk.streamed(p) for p in ("first", "second", "third")]
        raw = json.loads(talk.path.read_bytes())
        joined = next(m for m in raw if m.get("run_id") is None)
        joined["parts"].insert(1, PROMPT)
        talk.path.write_text(json.dumps(raw))
        for cut in (Cut(run_id=runs[0].run_id, step=1), Cut(run_id=runs[1].run_id),
                    Cut(run_id=runs[1].run_id, step=1)):
            with pytest.raises(NoSuchCut):
                talk.snapshot(cut)
        assert _said(talk.snapshot(Cut(run_id=runs[0].run_id)).messages) == ["first"]


class TestWhichRun:
    async def test_the_link_and_not_the_time(self, talk):
        """Two runs at once: the time of an input fits both."""
        first = await talk.turn("first")
        second = await talk.turn("second")
        for run in (first, second):
            run.started_at, run.finished_at = first.started_at, second.finished_at
        messages = read_history(talk.path)
        assert [t.run_id for t in turns(messages, [second, first], talk.saves)] == [
            first.run_id, second.run_id]

    async def test_a_run_named_by_its_messages(self, talk):
        """A harness that marks messages with miragen's own run id."""
        first = await talk.turn("first")
        second = await talk.turn("second")
        messages = read_history(talk.path)
        for message in messages[:6]:
            message["run_id"] = second.run_id
        for message in messages[6:]:
            message["run_id"] = first.run_id
        assert [t.run_id for t in turns(messages, [first, second])] == [
            second.run_id, first.run_id]

    async def test_without_a_link_every_cut_in_a_run_is_refused(self, talk):
        """Even where the time fits just one run."""
        run = await talk.turn("first")
        for saves in ((), [Save(run_id=run.run_id, at=T0)]):
            with pytest.raises(NoSuchCut, match="cannot be told"):
                take_snapshot(read_history(talk.path), [run], saves, instance="default",
                              cut=Cut(run_id=run.run_id))

    async def test_messages_without_any_mark(self, talk):
        """Where one turn ends and the next begins would be a guess."""
        await talk.turn("first")
        messages = read_history(talk.path)
        for message in messages:
            message.pop("run_id")
        now = take_snapshot(messages, talk.runs, talk.saves, instance="default")
        assert (now.messages, now.run_id, now.step) == (messages, None, None)

    async def test_a_record_without_a_time_zone_is_in_utc(self, talk):
        run = await talk.turn("first")
        run.started_at = run.started_at.replace(tzinfo=None)
        run.finished_at = run.finished_at.replace(tzinfo=None)
        snapshot = take_snapshot(read_history(talk.path), [run], talk.saves, instance="default",
                                 cut=Cut(run_id=run.run_id, step=3))
        assert snapshot.at == run.finished_at.replace(tzinfo=timezone.utc)


class TestProfileRevision:
    async def test_is_what_the_record_says(self, talk):
        run = talk.start("hi", model="test:m", snapshot_sha256="abc",
                         provenance=RunProvenance(environment_revision="7"))
        run = talk.store.annotate(run, timing=RunTiming(turns=[
            TurnTiming(turn_id="t", harness="pydantic-ai", harness_revision="0.9", effort="high"),
            TurnTiming(turn_id="u", harness="pydantic-ai", harness_revision="1.0", effort="low")]))
        profile = talk.snapshot(Cut(run_id=run.run_id)).profile
        assert profile.model_dump() == {
            "agent": "a", "model": "test:m", "effort": "low", "harness": "pydantic-ai",
            "harness_revision": "1.0", "profile_canonical_sha256": None,
            "environment_revision": "7", "snapshot_sha256": "abc"}

    async def test_what_was_not_recorded_stays_unknown(self, talk):
        run = talk.start("hi")
        profile = talk.snapshot(Cut(run_id=run.run_id)).profile
        assert (profile.model, profile.snapshot_sha256) == (None, None)

    async def test_a_reported_model_is_not_taken_for_the_one_in_the_profile(self, talk):
        run = talk.start("hi")
        run = talk.store.annotate(run, timing=RunTiming(turns=[
            TurnTiming(turn_id="t", model="reported-1", effort="low")]))
        profile = talk.snapshot(Cut(run_id=run.run_id)).profile
        assert (profile.model, profile.effort) == (None, "low")

    async def test_the_hash_of_the_profile_once_a_record_has_it(self, talk):
        run = talk.start("hi").model_copy(update={"profile_canonical_sha256": "c" * 64})
        snapshot = take_snapshot([], [run], instance="default", cut=Cut(run_id=run.run_id))
        assert snapshot.profile.profile_canonical_sha256 == "c" * 64

    async def test_no_record_no_profile(self, talk):
        await talk.turn("first")
        snapshot = take_snapshot(read_history(talk.path), [], instance="default")
        assert (snapshot.run_id, snapshot.profile) == (None, None)


class TestWhoAsked:
    async def test_each_turn_says_what_started_its_run_and_for_whom(self, talk):
        first = await talk.turn("first")
        second = talk.start("second", provenance=RunProvenance(requested_by="someone"))
        second.trigger = "launch"
        second.loaded_history = LoadedHistory(messages_run_id=talk.saves[0].messages_run_id,
                                              message_count=6)
        talk.store.save(second)
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert [turn.model_dump() for turn in snapshot.turns] == [
            {"run_id": first.run_id, "start": 0, "trigger": "http", "requested_by": None},
            {"run_id": second.run_id, "start": 6, "trigger": "launch", "requested_by": "someone"}]

    async def test_without_the_record_it_is_not_known(self, talk):
        run = await talk.turn("first")
        now = take_snapshot(read_history(talk.path), [], talk.saves, instance="default")
        assert now.turns == [
            TurnStart(run_id=run.run_id, start=0, trigger=None, requested_by=None)]


def _without(data, *path):
    *way, last = path
    for key in way:
        data = data[key]
    del data[last]


class TestFormat:
    async def test_round_trips_as_json(self, talk):
        await talk.turn("first")
        await talk.failed()
        snapshot = talk.snapshot()
        assert read_snapshot(snapshot.model_dump_json()) == snapshot

    async def test_says_which_pydantic_ai_wrote_the_messages(self, talk):
        assert talk.snapshot().pydantic_ai_version == version("pydantic-ai-slim")

    async def test_says_it_carries_no_workspace(self, talk):
        assert talk.snapshot().model_dump()["workspace"] == {"captured": False}

    async def test_another_version_is_not_taken_for_a_damaged_one(self, talk):
        """Whatever else is in it: a later version may have changed any of it."""
        document = json.dumps({"format": "miragen/instance-snapshot/v2", "messages": "secret"})
        with pytest.raises(UnknownFormat, match="v2.*reads miragen/instance-snapshot/v1$"):
            read_snapshot(document)

    @pytest.mark.parametrize("document", ["", "{", "[]", "{}", '{"format": 1}', "null"])
    def test_what_names_no_format_is_not_a_snapshot(self, document):
        with pytest.raises(SnapshotDamaged):
            read_snapshot(document)

    @pytest.mark.parametrize("change", [
        {"later": 1},
        {"held": "secret"},
        {"workspace": {"captured": False, "files": ["secret"]}},
        {"workspace": {"captured": True}},
        {"profile": {"agent": "a", "tools": []}},
        {"messages": [_request(PROMPT), _response(_call("1"))]},
        {"messages": [{"kind": "request", "parts": "secret"}]},
        {"messages": "secret"},
        {"messages": [_request(PROMPT, budget="secret")]},
        {"messages": [_request(PROMPT | {"sealed": "secret"})]},
        {"messages": [_request(PROMPT), _response(TEXT, usage={"sealed": "secret"})]},
        {"messages": [_request(PROMPT | {"content": [{
            "kind": "image-url", "url": "https://example.com/secret", "sealed": 1}]})]},
        {"messages": [_request(PROMPT, metadata={"deep": _nested("secret", 1000)})]},
        {"messages": [_request({"part_kind": "secret", "content": "secret"})]},
    ])
    async def test_what_it_does_not_know_or_is_not_whole_is_refused(self, talk, change):
        document = json.dumps(talk.snapshot().model_dump(mode="json") | change)
        with pytest.raises(SnapshotDamaged) as caught:
            read_snapshot(document)
        assert "secret" not in str(caught.value)
        assert caught.value.__context__ is None  # which would carry the document along

    async def test_an_error_of_the_type_itself_quotes_nothing_in_its_text(self, talk):
        data = talk.snapshot().model_dump(mode="json")
        for change in ({"held": "secret"}, {"messages": "secret"}):
            with pytest.raises(ValidationError) as caught:
                InstanceSnapshot.model_validate(data | change)
            assert "secret" not in str(caught.value)
        del data["format"]
        with pytest.raises(ValidationError, match="format"):
            InstanceSnapshot.model_validate(data)

    def test_names_that_pydantic_ai_renamed_are_known(self):
        """As in a history from before."""
        old = _response(TEXT, vendor_id="x", vendor_details={"a": 1},
                        usage={"request_tokens": 1, "response_tokens": 2})
        messages = [_request(PROMPT), old]
        assert snapshot_of(messages, instance="default", run=None, step=1).messages == messages

    @pytest.mark.parametrize("path", [
        ("format",), ("held",), ("as_sent",), ("left_out",), ("workspace",), ("other_runs",),
        ("pydantic_ai_version",), ("workspace", "captured"), ("profile", "model"),
        ("profile", "profile_canonical_sha256"), ("turns", 0, "requested_by"),
        ("turns", 0, "run_id")])
    async def test_what_it_does_not_say_is_not_guessed(self, talk, path):
        await talk.turn("first")
        data = talk.snapshot().model_dump(mode="json")
        _without(data, *path)
        with pytest.raises(SnapshotDamaged, match=str(path[-1])):
            read_snapshot(json.dumps(data))

    @pytest.mark.parametrize("starts", [[1], [0, 999], [0, 6, 6], [0, 7, 6], [0, 12], [-1, 6]])
    async def test_turns_that_do_not_divide_the_messages(self, talk, starts):
        run = [await talk.turn("first"), await talk.turn("second")][-1]
        data = talk.snapshot().model_dump(mode="json")
        turn = {"trigger": None, "requested_by": None, "run_id": run.run_id}
        read_snapshot(json.dumps(data | {"turns": [turn | {"start": 0}, turn | {"start": 6}]}))
        with pytest.raises(SnapshotDamaged, match="turns"):
            read_snapshot(json.dumps(data | {"turns": [turn | {"start": s} for s in starts]}))

    async def test_a_cut_in_a_run_that_is_not_the_last_turn(self, talk):
        await talk.turn("first")
        data = talk.snapshot().model_dump(mode="json")
        with pytest.raises(SnapshotDamaged, match="last of `turns`"):
            read_snapshot(json.dumps(data | {"run_id": "nobody"}))


class TestTheHistoryOfARun:
    """GET /history?run_id="""

    async def _asked(self, talk, run):
        response = await talk.client.get("/history", params={"run_id": run.run_id})
        if response.status_code == 404:
            return None
        body = response.json()
        assert (response.status_code, body["run_id"]) == (200, run.run_id)
        assert body["message_count"] == len(body["messages"])
        return [line for message in body["messages"] for line in message["content"].splitlines()
                if line in ("first", "second", "third", "fourth")], body["from_start"]

    async def test_nothing_of_a_later_turn(self, talk):
        runs = [await talk.turn(prompt) for prompt in ("first", "second", "third")]
        assert [await self._asked(talk, run) for run in runs] == [
            (["first"], True), (["first", "second"], True),
            (["first", "second", "third"], True)]
        whole = (await talk.client.get("/history")).json()["messages"]
        assert len(whole) == 18
        for turn, run in enumerate(runs, 1):
            response = await talk.client.get("/history", params={"run_id": run.run_id})
            assert response.json()["messages"] == whole[:6 * turn]

    async def test_nor_after_old_messages_were_dropped(self, talk):
        """Of the second turn only the answer is left."""
        talk.cap(7)
        runs = [await talk.turn(prompt) for prompt in ("first", "second", "third", "fourth")]
        assert [await self._asked(talk, run) for run in runs] == [
            None, ([], False), (["third"], False), (["third", "fourth"], False)]

    async def test_nor_the_words_that_were_joined_with_its_end(self, talk):
        runs = [await talk.streamed(prompt) for prompt in ("first", "second", "third")]
        assert [await self._asked(talk, run) for run in runs] == [
            (["first"], True), (["first", "second"], True),
            (["first", "second", "third"], True)]

    async def test_a_start_that_cannot_be_told_is_null(self, talk):
        """The record of the first run is pruned."""
        first, second = await talk.turn("first"), await talk.turn("second")
        [record] = talk.store.root.glob(f"*{first.run_id[:8]}.json")
        record.unlink()
        assert await self._asked(talk, second) == (["first", "second"], None)

    async def test_nor_can_it_when_the_file_cannot_be_read_again(self, talk, monkeypatch):
        """The route has read the messages by then, and still gives them."""
        def fails(path):
            raise HistoryUnreadable("no")

        run = await talk.turn("first")
        monkeypatch.setattr(app_module, "read_history", fails)
        assert await self._asked(talk, run) == (["first"], None)

    @pytest.mark.parametrize("deleted,start_is_here", [(True, True), (False, False)])
    async def test_nor_is_it_said_for_a_line_from_before_the_link(
            self, talk, deleted, start_is_here):
        """Cut by its count, the answer can hold nothing but another turn."""
        talk.cap(6)
        first = await talk.turn("first")
        lines = talk.path.with_name("default.runs.jsonl")
        old = json.loads(lines.read_text())
        del old["messages_run_id"]
        lines.write_text(json.dumps(old) + "\n")
        if deleted:
            talk.path.unlink()
        else:
            await talk.turn("second")
        third = await talk.turn("third")
        assert (await self._asked(talk, third))[1] is start_is_here
        assert await self._asked(talk, first) == (["third" if deleted else "second"], None)

    async def test_without_a_run_id_it_is_not_said(self, talk):
        await talk.turn("first")
        assert (await talk.client.get("/history")).json()["from_start"] is None


class TestReadHistory:
    def test_a_missing_file_is_empty(self, tmp_path):
        assert read_history(tmp_path / "none.json") == []

    @pytest.mark.parametrize("raw", ["{", "{}", '[{"kind": "request", "parts": "secret"}]'])
    def test_a_broken_one_is_an_error_that_quotes_nothing(self, tmp_path, raw):
        path = tmp_path / "default.json"
        path.write_text(raw)
        with pytest.raises(HistoryUnreadable) as caught:
            read_history(path)
        assert "secret" not in str(caught.value)
        assert caught.value.__suppress_context__

    def test_one_that_cannot_be_opened_is_not_empty(self, tmp_path):
        (tmp_path / "default.json").mkdir()
        with pytest.raises(HistoryUnreadable):
            read_history(tmp_path / "default.json")
        with pytest.raises(HistoryUnreadable):
            read_saves(tmp_path / "default.json")


class TestReadSaves:
    def test_a_line_from_before_the_link_and_one_cut_short(self, tmp_path):
        path = tmp_path / "default.runs.jsonl"
        assert read_saves(path) == []
        path.write_text(json.dumps({"run_id": "r", "saved_at": T0.isoformat(),
                                    "message_count": 2}) + '\n{"run_id": "s", "sa')
        assert read_saves(path) == [Save(run_id="r", at=T0), Save()]


async def test_of_instance_is_the_conversations_runs_oldest_first(talk):
    unnamed = talk.start("b", instance=None)  # history without a name is `default`
    talk.start("c", instance="other")
    talk.start("d", use_history=False)
    named = [talk.start(str(n)) for n in range(8)]  # within one second, which names share
    named[0].started_at = named[0].started_at.replace(tzinfo=None)  # read as UTC
    talk.store.save(named[0])
    assert [r.run_id for r in talk.runs] == [r.run_id for r in (unnamed, *named)]
