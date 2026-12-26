"""The snapshot primitive (miragen/snapshot.py): where a conversation may be
cut, and which run a cut belongs to. Histories are produced by real pydantic-ai
runs, so a change in what it stores shows here."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from miragen.models import RunProvenance, RunTiming, TurnTiming
from miragen.runs import PROMPT_MAX, RunStore
from miragen.snapshot import (
    SNAPSHOT_FORMAT,
    Cut,
    HistoryUnreadable,
    IncompleteStep,
    InstanceSnapshot,
    NoSuchCut,
    boundaries,
    read_history,
    snapshot_of,
    take_snapshot,
    turns,
)

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)


def _looks_then_answers(messages, _info):
    """Reads two files at once, then one more, then answers."""
    results = sum(isinstance(p, ToolReturnPart) for p in messages[-1].parts)
    if results == 2:
        return ModelResponse(parts=[ToolCallPart("read_file", {"path": "c"})])
    if results == 1:
        return ModelResponse(parts=[TextPart("done")])
    return ModelResponse(parts=[ToolCallPart("read_file", {"path": "a"}),
                                ToolCallPart("read_file", {"path": "b"})])


class Talk:
    """One instance's conversation, as the app tier stores it."""

    def __init__(self, root, cap=None):
        self.cap = cap  # history_max_messages
        self.saved: dict[str, int] = {}  # default.runs.jsonl
        self.store = RunStore(root=root / "runs")
        self.path = root / "default.json"
        self.agent = Agent(FunctionModel(_looks_then_answers))
        self.agent.tool_plain(self.read_file)

    @staticmethod
    def read_file(path: str) -> str:
        return f"contents of {path}"

    def start(self, prompt, **fields):
        return self.store.start(agent_name="a", trigger="http", prompt=prompt,
                                **{"use_history": True, "instance": "default"} | fields)

    async def turn(self, prompt, **fields):
        record = self.start(prompt, **fields)
        history = ModelMessagesTypeAdapter.validate_json(self.path.read_bytes()) \
            if self.path.exists() else None
        if history and self.cap:
            history = history[-self.cap:]
        result = await self.agent.run(prompt, message_history=history)
        self.path.write_bytes(result.all_messages_json())
        self.saved[record.run_id] = len(result.all_messages())
        return self.store.finish(record, status="succeeded", output=result.output)

    def snapshot(self, cut=None, **more):
        return take_snapshot(read_history(self.path), self.store.of_instance("default"),
                             instance="default", cut=cut, **more)


@pytest.fixture
def talk(tmp_path):
    return Talk(tmp_path)


def _kinds(messages):
    return [[part["part_kind"] for part in m["parts"]] for m in messages]


def _request(*parts, **fields):
    return {"kind": "request", "parts": list(parts)} | fields


def _response(*parts, **fields):
    return {"kind": "response", "parts": list(parts)} | fields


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
        snapshot = take_snapshot(messages, talk.store.of_instance("default"), instance="default")
        assert snapshot.messages == messages[:3]
        assert snapshot.step == 1

    async def test_can_be_sent_to_a_model(self, talk):
        await talk.turn("first")
        messages = ModelMessagesTypeAdapter.validate_python(talk.snapshot().messages)
        result = await talk.agent.run("and now?", message_history=messages)
        assert result.output == "done"

    def test_an_empty_conversation(self, talk):
        snapshot = talk.snapshot()
        assert (snapshot.messages, snapshot.run_id, snapshot.at) == ([], None, None)


class TestCutInARun:
    async def test_step_0_is_the_input_and_nothing_after_it(self, talk):
        await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert snapshot.messages == read_history(talk.path)[:7]
        assert snapshot.messages[-1]["parts"][0]["content"] == "second"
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

    async def test_a_moment_before_the_run_is_refused(self, talk):
        run = await talk.turn("first")
        with pytest.raises(NoSuchCut, match="nothing of run"):
            talk.snapshot(Cut(run_id=run.run_id, at=run.started_at - timedelta(seconds=1)))

    async def test_a_step_without_a_time_is_not_placed_in_time(self, talk):
        run = await talk.turn("first")
        messages = read_history(talk.path)
        for message in messages[4:]:
            message.pop("timestamp")
            for part in message["parts"]:
                part.pop("timestamp", None)
        snapshot = take_snapshot(messages, [run], instance="default",
                                 cut=Cut(run_id=run.run_id, at=run.finished_at))
        assert snapshot.messages == messages[:3]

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
        await talk.turn("first")
        running = talk.start("second")
        snapshot = talk.snapshot(Cut(run_id=running.run_id))
        assert snapshot.messages[:-1] == read_history(talk.path)
        assert snapshot.messages[-1]["parts"] == [{
            "part_kind": "user-prompt", "content": "second",
            "timestamp": running.started_at.isoformat()}]
        assert (snapshot.input_from, snapshot.at) == ("run_record", running.started_at)
        ModelMessagesTypeAdapter.validate_python(snapshot.messages)

    async def test_nothing_of_a_later_run_comes_with_a_failed_one(self, talk):
        await talk.turn("first")
        failed = talk.store.finish(talk.start("second"), status="failed", error="boom")
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=failed.run_id))
        assert len(snapshot.messages) == 7
        assert "third" not in json.dumps(snapshot.messages)

    async def test_its_steps_are_refused(self, talk):
        running = talk.start("first")
        with pytest.raises(NoSuchCut, match="only be cut at its input"):
            talk.snapshot(Cut(run_id=running.run_id, step=1))

    def test_a_cut_off_prompt_is_said_to_be(self, talk):
        run = talk.start("x" * (PROMPT_MAX + 1))
        assert talk.snapshot(Cut(run_id=run.run_id)).input_from == "run_record_truncated"

    def test_a_run_without_a_conversation(self, talk):
        run = talk.start("alone", use_history=False, instance=None)
        snapshot = take_snapshot([], [run], instance=None, cut=Cut(run_id=run.run_id))
        assert (snapshot.instance, len(snapshot.messages)) == (None, 1)


class TestAlreadyCut:
    """snapshot_of: for a caller that knows its cut."""

    def test_keeps_what_the_caller_says_of_the_cut(self, talk):
        """An edited view: its steps cannot be counted from the messages."""
        run = talk.start("hi", model="test:m")
        view = [_request(PROMPT, timestamp=T0.isoformat()), _response(TEXT)]
        snapshot = snapshot_of(view, instance="default", run=run, step=17, messages_are="complete")
        assert (snapshot.messages, snapshot.step, snapshot.messages_are) == (view, 17, "complete")
        assert (snapshot.run_id, snapshot.profile.model) == (run.run_id, "test:m")

    @pytest.mark.parametrize("messages", [
        [_response(_call("1"))],
        [_request(PROMPT), _response(_call("1"))],
        [_request(PROMPT), _response(TEXT, state="interrupted")]])
    def test_refuses_messages_that_end_inside_a_step(self, messages):
        with pytest.raises(IncompleteStep):
            snapshot_of(messages, instance="default", run=None, step=0)

    def test_what_it_cannot_tell_stays_unknown(self):
        snapshot = snapshot_of([], instance="default", run=None, step=0)
        assert (snapshot.messages_are, snapshot.profile, snapshot.at) == (None, None, None)


class TestWhatTheMessagesAre:
    async def test_the_last_run_saved_what_it_was_given(self, talk):
        await talk.turn("first")
        second = await talk.turn("second")
        assert talk.snapshot().messages_are == "as_sent"
        assert talk.snapshot(Cut(run_id=second.run_id)).messages_are == "as_sent"

    async def test_also_when_old_messages_were_dropped_for_it(self, tmp_path):
        talk = Talk(tmp_path, cap=4)
        await talk.turn("first")
        second = await talk.turn("second")
        snapshot = talk.snapshot(Cut(run_id=second.run_id))
        assert (len(snapshot.messages), snapshot.messages_are) == (5, "as_sent")

    async def test_an_earlier_run_needs_proof(self, talk):
        first = await talk.turn("first")
        await talk.turn("second")
        cut = Cut(run_id=first.run_id, step=1)
        assert talk.snapshot(cut).messages_are is None
        assert talk.snapshot(cut, saved_count=talk.saved[first.run_id]).messages_are == "as_sent"

    async def test_messages_dropped_since_an_earlier_run(self, tmp_path):
        """It was given more than the history holds now."""
        talk = Talk(tmp_path, cap=8)
        await talk.turn("first")
        second = await talk.turn("second")
        await talk.turn("third")
        snapshot = talk.snapshot(Cut(run_id=second.run_id), saved_count=talk.saved[second.run_id])
        assert snapshot.run_id == second.run_id
        assert snapshot.messages_are is None

    async def test_a_run_the_history_does_not_hold(self, talk):
        await talk.turn("first")
        assert talk.snapshot(Cut(run_id=talk.start("second").run_id)).messages_are is None


class TestTurns:
    async def test_a_run_named_by_its_messages_beats_the_time(self, talk):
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

    async def test_survives_a_capped_history(self, talk):
        """history_max_messages drops from the front, so counts no longer index it."""
        await talk.turn("first")
        second = await talk.turn("second")
        capped = read_history(talk.path)[4:]
        assert [t.run_id for t in turns(capped, [second])] == [None, second.run_id]

    async def test_a_turn_without_a_record_is_not_given_to_the_run_before(self, talk):
        first = await talk.turn("first")
        await talk.turn("second")
        assert [t.run_id for t in turns(read_history(talk.path), [first])] == [first.run_id, None]

    async def test_messages_stored_without_a_run_mark(self, talk):
        first = await talk.turn("first")
        second = await talk.turn("second")
        messages = read_history(talk.path)
        for message in messages:
            message.pop("run_id")
        assert [(t.run_id, t.start, t.end) for t in turns(messages, [first, second])] == [
            (first.run_id, 0, 6), (second.run_id, 6, 12)]


class TestProfileRevision:
    def test_is_what_the_record_says(self, talk):
        run = talk.start("hi", model="test:m", snapshot_sha256="abc",
                         provenance=RunProvenance(environment_revision="7"))
        run = talk.store.annotate(run, timing=RunTiming(turns=[TurnTiming(
            turn_id="t", harness="pydantic-ai", harness_revision="1.0", effort="low")]))
        profile = talk.snapshot(Cut(run_id=run.run_id)).profile
        assert profile.model_dump() == {
            "agent": "a", "model": "test:m", "effort": "low", "harness": "pydantic-ai",
            "harness_revision": "1.0", "snapshot_sha256": "abc"}

    def test_what_was_not_recorded_stays_unknown(self, talk):
        run = talk.start("hi")
        profile = talk.snapshot(Cut(run_id=run.run_id)).profile
        assert (profile.model, profile.snapshot_sha256) == (None, None)

    async def test_no_record_no_profile(self, talk):
        await talk.turn("first")
        snapshot = take_snapshot(read_history(talk.path), [], instance="default")
        assert (snapshot.run_id, snapshot.profile) == (None, None)


class TestFormat:
    async def test_round_trips_as_json(self, talk):
        await talk.turn("first")
        snapshot = talk.snapshot()
        assert InstanceSnapshot.model_validate_json(snapshot.model_dump_json()) == snapshot

    def test_says_it_carries_no_workspace(self, talk):
        assert talk.snapshot().model_dump()["workspace"] == {"captured": False}

    @pytest.mark.parametrize("change", [
        {"format": "miragen/instance-snapshot/v2"},
        {"workspace": {"captured": True}}, {"messages_are": "edited"}])
    def test_what_would_mislead_an_old_reader_is_refused(self, talk, change):
        with pytest.raises(ValidationError):
            InstanceSnapshot.model_validate(talk.snapshot().model_dump() | change)

    def test_a_field_added_later_is_ignored(self, talk):
        """Why v1 may only gain fields whose loss does no harm."""
        snapshot = talk.snapshot()
        assert InstanceSnapshot.model_validate(snapshot.model_dump() | {"later": 1}) == snapshot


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


def test_of_instance_is_the_conversations_runs(tmp_path):
    talk = Talk(tmp_path)
    named = talk.start("a")
    unnamed = talk.start("b", instance=None)  # history without a name is `default`
    talk.start("c", instance="other")
    talk.start("d", use_history=False)
    assert {r.run_id for r in talk.store.of_instance("default")} == {named.run_id, unnamed.run_id}
