"""An instance's conversation, cut where it is whole (docs/design/instance-snapshot.md).

One primitive for everything that needs "the history up to its last complete
step, plus the profile revision it ran with": side questions and forks (#267),
moving a session (#177), run exports (#273).

There is no policy here. Nothing is redacted, selected or judged: a snapshot
holds whatever the history holds, so it needs the same access as the run, and
whoever hands it on decides what may leave.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_ai.messages import ModelMessagesTypeAdapter

from miragen.models import LoadedHistory, RunRecord, RunStatus, RunTrigger
from miragen.runs import PROMPT_MAX, as_utc

SNAPSHOT_FORMAT = "miragen/instance-snapshot/v1"
# What read_snapshot takes. A later version adds its own and keeps these.
READABLE_FORMATS = (SNAPSHOT_FORMAT,)

# A message as pydantic-ai stores it. Kept as plain JSON: loading it into
# pydantic-ai's types gives a part without a timestamp the current time, and
# "unknown" would read as a fact.
Message = dict[str, Any]
InputFrom = Literal["history", "run_record", "run_record_truncated"]
Held = Literal["complete", "partial", "not_held"]

_RESULTS = frozenset({"tool-return", "retry-prompt"})
# Every kind of part this module has an opinion on. A kind that is not here
# may be a call waiting for its result, so it is refused.
PART_KINDS = _RESULTS | {
    "system-prompt", "user-prompt", "text", "thinking", "file", "compaction",
    "tool-call", "builtin-tool-call", "builtin-tool-return"}
# Fields of a message that pydantic-ai still reads, and writes under a new name.
_RENAMED = frozenset({"vendor_details", "vendor_id", "request_tokens", "response_tokens"})


class SnapshotError(ValueError):
    """No snapshot can be taken."""


class HistoryUnreadable(SnapshotError):
    """There is a conversation and it cannot be read. Never taken for an empty one."""


class UnknownFormat(SnapshotError):
    """A snapshot of another version, which may be a good one."""


class SnapshotDamaged(SnapshotError):
    """Not a snapshot, or not a whole one."""


class IncompleteStep(SnapshotError):
    """The messages end inside a step."""


class NoSuchCut(SnapshotError):
    """The conversation has no complete step where the cut asks, or it cannot
    be told which one that is."""


class Cut(BaseModel):
    """Where to cut, inside one run. With neither `step` nor `at`: step 0."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    # Complete steps of the run to keep after its input. 0: the input has
    # arrived and nothing has answered it.
    step: int | None = Field(default=None, ge=0)
    # The last step known to be complete at this moment.
    at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _one_way(self) -> Cut:
        if self.step is not None and self.at is not None:
            raise ValueError("give `step` or `at`, not both")
        return self


class _Part(BaseModel):
    # A field this version does not know would be lost without a word. The text
    # of an error does not quote the input, which is the conversation. The
    # error's own data still holds it: read a document with read_snapshot.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class ProfileRevision(_Part):
    """What the run's record says it ran with. None: not recorded. It is never
    filled in from the profile the agent has now."""

    agent: str
    # The profile's, not what a provider reported back.
    model: str | None
    effort: str | None
    harness: str | None
    harness_revision: str | None
    # canonical_sha256 of the profile the run started with, not of its text.
    profile_canonical_sha256: str | None
    # The caller's name for the environment revision it launched.
    environment_revision: str | None
    # Hash of the resolved environment the run was launched with; the document
    # is RunStore.read_snapshot(run_id). None: launched without one.
    snapshot_sha256: str | None


class TurnStart(_Part):
    """messages[start] begins this run's part of the conversation. All but
    `start` is None when it is not known."""

    run_id: str | None
    start: int = Field(ge=0)
    # What started the run, and for whom, as its caller said.
    trigger: RunTrigger | None
    requested_by: str | None


class OtherRun(_Part):
    run_id: str
    status: RunStatus


class Workspace(_Part):
    """Room for the files the conversation worked on. v1 never carries them."""

    captured: Literal[False]


class InstanceSnapshot(_Part):
    format: Literal["miragen/instance-snapshot/v1"]
    # The pydantic-ai that wrote `messages`.
    pydantic_ai_version: str
    instance: str | None  # None: a run without a conversation
    # The run the cut falls in. None: its record is gone, or there is no history.
    run_id: str | None
    # Complete steps of that run after its input. None: they cannot be counted,
    # as where its turn starts is not here or cannot be told. That is so only
    # for a snapshot of now; a cut in such a turn is refused.
    step: int | None = Field(ge=0)
    # The last message kept was complete by then. None: it is not known when.
    at: AwareDatetime | None
    # Where the run's input comes from. A run the history does not hold (it is
    # running, failed, was stopped, or its harness keeps its own session) has
    # only its record, which keeps the first PROMPT_MAX characters.
    input_from: InputFrom
    # No tool call is left without its result.
    messages: list[Message]
    turns: list[TurnStart]
    # Whether the conversation that led to the cut is here: the turns its run
    # continued from, and what those continued from. partial: some of it is
    # not. not_held: there was some and none is here. None: cannot be told.
    held: Held | None
    # The runs of that conversation whose turns are not here, or not whole, as
    # far back as the records go.
    missing_runs: list[str]
    # The instance's other runs that had started by then. They are not known to
    # be part of that conversation: they failed, are going on, ran at the same
    # time, belong to a conversation that was deleted or could not be read, or
    # nothing says which messages are theirs.
    other_runs: list[OtherRun]
    # Whether this is what the model was given at the cut. None: cannot be told.
    as_sent: bool | None
    # Messages after the cut that had begun by then, or may have: the start of
    # a step that was not complete.
    left_out: int = Field(ge=0)
    profile: ProfileRevision | None
    workspace: Workspace

    @model_validator(mode="after")
    def _is_whole(self) -> InstanceSnapshot:
        _check_whole(self.messages)
        starts = [turn.start for turn in self.turns]
        if starts and (starts[0] or starts[-1] >= len(self.messages)
                       or any(a >= b for a, b in pairwise(starts))):
            raise ValueError("`turns` does not divide the messages from the first one on")
        if starts and self.run_id and self.turns[-1].run_id != self.run_id:
            raise ValueError("the last of `turns` is not the run the cut falls in")
        return self


def read_snapshot(document: str | bytes) -> InstanceSnapshot:
    """The snapshot in a JSON document from elsewhere. UnknownFormat when it is
    of another version, whatever else it holds; SnapshotDamaged when it is not
    a snapshot. Both may name a field; neither holds what the fields hold."""
    try:
        data = json.loads(document)
    except (ValueError, RecursionError):
        raise SnapshotDamaged("not a JSON document") from None
    given = data.get("format") if isinstance(data, dict) else None
    if not isinstance(given, str):
        raise SnapshotDamaged("not a snapshot: it names no format")
    if given not in READABLE_FORMATS:
        raise UnknownFormat(f"a snapshot of the format {given[:100]!r}; this miragen reads "
                            + ", ".join(READABLE_FORMATS))
    try:
        return InstanceSnapshot.model_validate(data)
    except ValidationError as exc:
        where = [f"{'.'.join(map(str, error['loc'])) or 'document'}: {error['msg']}"
                 for error in exc.errors(include_url=False, include_input=False)]
    raise SnapshotDamaged("; ".join(where))


@dataclass(frozen=True)
class Save:
    """One line of `<instance>.runs.jsonl`: a run saved the history."""

    run_id: str | None = None
    at: datetime | None = None
    messages_run_id: str | None = None  # None: from before it was written down


@dataclass(frozen=True)
class Turn:
    """messages[start:end], one run's part of the conversation."""

    start: int
    end: int
    mark: str | None  # the run_id its messages carry, which is pydantic-ai's own
    run_id: str | None  # None: it is not known which run
    # It begins with the prompt its run was given. False: its start is gone.
    # None: cannot be told, as without the run's record.
    whole: bool | None


def read_history(path: Path) -> list[Message]:
    """The stored history as plain messages; a missing file is an empty one.

    Read it before the saves and the run records. A save writes its line first
    and the messages after, so the lines read later cover every message here."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise HistoryUnreadable(f"{path.name}: {exc.strerror}") from exc
    try:
        ModelMessagesTypeAdapter.validate_json(raw)
    except ValidationError:
        # Without the cause: its text quotes the conversation.
        raise HistoryUnreadable(f"{path.name} is not a stored conversation") from None
    return _apart(json.loads(raw))


def read_saves(path: Path) -> list[Save]:
    """Which run saved what, oldest first (`<instance>.runs.jsonl`)."""
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise HistoryUnreadable(f"{path.name}: {exc.strerror}") from exc
    return [_save(line) for line in lines if line.strip()]


def _save(line: str) -> Save:
    try:
        entry = json.loads(line)
        return Save(run_id=entry["run_id"], at=as_utc(datetime.fromisoformat(entry["saved_at"])),
                    messages_run_id=entry.get("messages_run_id"))
    except (ValueError, KeyError, TypeError):
        return Save()  # it still says that something was saved


def _apart(messages: Sequence[Message]) -> list[Message]:
    """pydantic-ai joins two requests in a row into one without a run_id.

    In the middle of a turn (a tool queued words of its own) the joined one
    belongs to that turn. Between two turns it holds the end of a streamed turn
    ("Tool not executed") and the input of the next: take the two apart again,
    each with the run_id of its turn. pydantic-ai joins them again when it
    sends them. Anything else is left as it is and belongs to no known turn."""
    found: list[Message] = []
    for index, message in enumerate(messages):
        before = found[-1].get("run_id") if found else None
        after = messages[index + 1].get("run_id") if index + 1 < len(messages) else None
        if before and after and message["parts"] and not message.get("run_id"):
            *ended, given = message["parts"]
            if before == after:
                message = {**message, "run_id": after}
            elif given["part_kind"] == "user-prompt" and ended and all(
                    part["part_kind"] in _RESULTS for part in ended):
                times = message_times({"parts": ended})
                found.append({**message, "parts": ended, "run_id": before, "instructions": None,
                              "timestamp": times[-1].isoformat() if times else None})
                message = {**message, "parts": [given], "run_id": after}
        found.append(message)
    return found


def boundaries(messages: Sequence[Message]) -> list[int]:
    """Every n for which messages[:n] is a complete interaction.

    Complete means that each tool call has its result (a refusal and a request
    to retry are results) and that no answer is half received. A call waiting
    for approval has no result yet, so it is in flight like any other. A call
    the provider runs itself stops being in flight once the model is asked
    again: its result can no longer come. A message is never split: a person's
    words that arrived together with tool results are kept or cut with them."""
    ends: list[int] = []
    in_flight: Counter[str] = Counter()  # a provider may use an id again later
    at_provider: Counter[str] = Counter()
    for index, message in enumerate(messages):
        if message["kind"] == "request":
            at_provider.clear()
        for part in message["parts"]:
            kind, call_id = part["part_kind"], part.get("tool_call_id")
            if kind not in PART_KINDS:
                raise HistoryUnreadable(f"a message part of the kind {kind!r} is not known here, "
                                        "so it cannot be told where a step is complete")
            if kind == "tool-call":
                in_flight[call_id] += 1
            elif kind == "builtin-tool-call":
                at_provider[call_id] += 1
            elif kind in _RESULTS and in_flight[call_id]:
                in_flight[call_id] -= 1
            elif kind == "builtin-tool-return" and at_provider[call_id]:
                at_provider[call_id] -= 1
        if not in_flight.total() and not at_provider.total() \
                and message.get("state", "complete") == "complete":
            ends.append(index + 1)
    return ends


def _check_whole(messages: Sequence[Message]) -> None:
    try:
        known = ModelMessagesTypeAdapter.dump_python(
            ModelMessagesTypeAdapter.validate_python(messages), mode="json")
    except ValueError:  # not messages, or nested too deep to be written
        raise HistoryUnreadable("these are not stored conversation messages") from None
    if lost := next(_dropped(messages, known), None):
        raise HistoryUnreadable(f"a message has the field {lost[:100]!r}, which this pydantic-ai "
                                "would drop: another version wrote it, or what a tool returned "
                                "looks like a type of pydantic-ai's own")
    if messages and boundaries(messages)[-1:] != [len(messages)]:
        raise IncompleteStep("the messages end with a tool call that has no result, or with an "
                             "answer that is half received")


def _dropped(given: Any, kept: Any) -> Iterator[str]:
    """The fields of `given` that pydantic-ai did not keep, at any depth."""
    if isinstance(given, dict) and isinstance(kept, dict):
        yield from given.keys() - kept.keys() - _RENAMED
        for key in given.keys() & kept.keys():
            yield from _dropped(given[key], kept[key])
    elif isinstance(given, Sequence) and isinstance(kept, list) and not isinstance(given, str):
        for one, other in zip(given, kept, strict=True):
            yield from _dropped(one, other)


def message_times(message: Message) -> list[datetime]:
    """The moments a message and its parts carry, earliest first. A provider
    stamps an answer when it begins, not when it is complete."""
    stamps = [message.get("timestamp"), *(part.get("timestamp") for part in message["parts"])]
    return sorted(as_utc(datetime.fromisoformat(stamp)) for stamp in stamps if stamp)


def turns(messages: Sequence[Message], runs: Sequence[RunRecord],
          saves: Sequence[Save] = ()) -> list[Turn]:
    """The conversation by run: the one that `saves` links to the run_id its
    messages carry, or that the messages name themselves. Times are not
    compared: two runs can overlap, and clocks step. So a turn saved before the
    link was written down belongs to no known run."""
    linked = {save.messages_run_id: save.run_id for save in saves if save.messages_run_id}
    known = {run.run_id: run for run in runs}
    starts = [i for i, message in enumerate(messages)
              if i == 0 or message.get("run_id") != messages[i - 1].get("run_id")]
    found = []
    for start, end in pairwise([*starts, len(messages)]):
        mark = messages[start].get("run_id")
        run_id = linked.get(mark) or (mark if mark in known else None)
        found.append(Turn(start=start, end=end, mark=mark, run_id=run_id,
                          whole=_begins_with_prompt(messages[start], known.get(run_id))))
    return found


def _begins_with_prompt(message: Message, run: RunRecord | None) -> bool | None:
    parts = message["parts"]
    if message["kind"] == "response" or any(part["part_kind"] in _RESULTS for part in parts):
        return False  # what it answers is not here
    said = [part["content"] for part in parts if part["part_kind"] == "user-prompt"]
    if run is None or len(said) != 1 or not isinstance(said[0], str):
        return None
    # A tool can queue words of its own, which look just like a prompt.
    same = said[0] == run.prompt or (
        len(run.prompt) >= PROMPT_MAX and said[0].startswith(run.prompt))
    return True if same else None


def snapshot_of(
    messages: Sequence[Message],
    *,
    instance: str | None,
    run: RunRecord | None,
    step: int | None,
    at: datetime | None = None,
    held: Held | None = None,
    missing_runs: Sequence[str] = (),
    other_runs: Sequence[OtherRun] = (),
    as_sent: bool | None = None,
    turn_starts: Sequence[TurnStart] = (),
    input_from: InputFrom = "history",
    left_out: int = 0,
) -> InstanceSnapshot:
    """A snapshot of messages that are already cut, for a caller that knows
    where: a harness that cuts in its own log, whose steps cannot be counted
    from a view that was edited. take_snapshot cuts a stored history.

    `run` is the record of the run the cut falls in, and the only source of the
    profile. What the caller does not say stays unknown. Raises IncompleteStep
    when the messages end inside a step."""
    _check_whole(messages)
    return InstanceSnapshot(
        format=SNAPSHOT_FORMAT, pydantic_ai_version=version("pydantic-ai-slim"),
        instance=instance, run_id=run.run_id if run else None, step=step,
        at=at, input_from=input_from, messages=copy.deepcopy(list(messages)),
        turns=list(turn_starts), held=held, missing_runs=list(missing_runs),
        other_runs=list(other_runs), as_sent=as_sent, left_out=left_out,
        profile=_profile_revision(run) if run else None, workspace=Workspace(captured=False))


def take_snapshot(
    messages: Sequence[Message],
    runs: Sequence[RunRecord],
    saves: Sequence[Save] = (),
    *,
    instance: str | None,
    cut: Cut | None = None,
) -> InstanceSnapshot:
    """A stored history (read_history) up to `cut`, or up to the last complete
    step without one.

    `runs` are the instance's run records (RunStore.of_instance), or the one
    record of a run without a conversation; `saves` are read_saves. Raises
    NoSuchCut rather than cutting somewhere else; only `cut.at`, which names a
    moment and not a step, goes back to the last step known to be complete."""
    past = _Past(messages, runs, saves)
    if cut is None:
        end = max(boundaries(messages), default=0)
        turn = next((t for t in past.turns if t.start < end <= t.end), None)
        if turn is None:
            held, missing = past.before(None, [])
            return snapshot_of([], instance=instance, run=None, step=0, held=held,
                               missing_runs=missing, other_runs=past.others(None, [], missing),
                               left_out=len(messages))
        try:
            step = _steps(messages, turn).index(end)
        except NoSuchCut:
            step = None
        return past.cut_in(turn, end, step, instance, now=True, left_out=len(messages) - end)

    run = past.records.get(cut.run_id)
    if run is None:
        raise NoSuchCut(f"run '{cut.run_id}' is not one of this conversation's runs")
    own = [turn for turn in past.turns if turn.run_id == run.run_id]
    if len(own) > 1 or not own and past.may_hold(run):
        raise NoSuchCut(f"it cannot be told which part of the history is run '{run.run_id}'")
    if not own or not own[0].whole:
        return _at_recorded_input(past, run, cut, instance)

    turn, steps = own[0], _steps(messages, own[0])
    if cut.at is None:
        step = cut.step or 0
        if step >= len(steps):
            raise NoSuchCut(f"run '{run.run_id}' has {max(len(steps) - 1, 0)} complete steps "
                            f"after its input, not {step}")
        return past.cut_in(turn, steps[step], step, instance)
    times = [past.complete_at(turn, end) for end in steps]
    reached = [step for step, at in enumerate(times) if at and at <= cut.at]
    if not reached:
        raise NoSuchCut(f"nothing of run '{run.run_id}' was complete at {cut.at.isoformat()}")
    step = reached[-1]
    end = steps[step]
    begun = [message_times(message)[:1] for message in messages[end:turn.end]]
    left_out = sum(not times or times[0] <= cut.at for times in begun)
    return past.cut_in(turn, end, step, instance, left_out=left_out)


def has_start(messages: Sequence[Message], runs: Sequence[RunRecord],
              saves: Sequence[Save]) -> bool | None:
    """Whether the conversation begins with the first message that is here.
    None: cannot be told. The arguments are those of take_snapshot."""
    return _Past(messages, runs, saves).begins


def _steps(messages: Sequence[Message], turn: Turn) -> list[int]:
    """Where the turn can be cut: after its input, then after each complete step."""
    if not turn.whole:
        raise NoSuchCut("the start of the turn is not in the history, or cannot be told from "
                        "what was before it, so its steps cannot be counted")
    steps = [end for end in boundaries(messages) if turn.start < end <= turn.end]
    if steps[:1] != [turn.start + 1]:
        raise NoSuchCut("the turn began while a tool call before it had no result, so there is no "
                        "complete step at its input")
    return steps


class _Past:
    """A stored conversation, with what its run records and saves say of it."""

    def __init__(self, messages: Sequence[Message], runs: Sequence[RunRecord],
                 saves: Sequence[Save]):
        self.messages = messages
        self.records = {run.run_id: run for run in runs}
        self.saves = saves
        self.linked = {save.messages_run_id: save.run_id for save in saves
                       if save.messages_run_id and save.run_id}
        self.turns = turns(messages, runs, saves)
        self.begins = self._begins()

    def _begins(self) -> bool | None:
        """Whether the conversation begins with the first turn that is here.
        Each save holds what its run was given and that run's own messages, so
        nothing is missing after it. None: cannot be told."""
        if not self.turns:
            return None
        first, loaded = self.turns[0], self._loaded(self.turns[0])
        if first.whole is False or loaded and loaded.message_count:
            return False
        return True if first.whole and loaded else None

    def _loaded(self, turn: Turn) -> LoadedHistory | None:
        """What the turn's run was given, if that is known."""
        run = self.records.get(turn.run_id) if turn.run_id else None
        return run.loaded_history if run else None

    def may_hold(self, run: RunRecord) -> bool:
        """Whether a turn of no known run may be this run's."""
        saved = run.status == "succeeded" or any(s.run_id == run.run_id for s in self.saves)
        return saved and run.run_id not in self.linked.values() and any(
            turn.run_id is None for turn in self.turns)

    def complete_at(self, turn: Turn, end: int) -> datetime | None:
        """A moment by which messages[:end] was complete, or None. For an
        answer that is the end of its run, or the next request."""
        run = self.records.get(turn.run_id) if turn.run_id else None
        last = self.messages[end - 1]
        if last["kind"] == "request":
            times = message_times(last)[-1:]
        elif end == turn.end and run is not None and run.finished_at:
            times = [as_utc(run.finished_at)]
        else:
            times = message_times(self.messages[end])[:1] if end < len(self.messages) else []
        return times[0] if times else None

    def before(self, run: RunRecord | None, kept: Sequence[Turn]) -> tuple[Held | None, list[str]]:
        """Whether the conversation that led to `run` is here, when `kept` is
        what is here of it, and the runs known to be gone from it."""
        if kept:
            held = {True: "complete", False: "partial", None: None}[self.begins]
            return held, [] if self.begins else self._gone_before(kept)
        loaded = run.loaded_history if run else None
        if loaded is not None:
            return ("not_held", self._led_to(run)) if loaded.message_count else ("complete", [])
        if run is not None and not run.use_history:
            return "complete", []
        # A harness that keeps the session itself saves nothing here, and
        # notes nothing that it loaded.
        spoken = run is None and bool(self.saves) or any(
            other.status == "succeeded" and other.loaded_history is None
            for other in self._earlier(run))
        return "not_held" if spoken and not self.turns else None, []

    def _gone_before(self, kept: Sequence[Turn]) -> list[str]:
        # The first message can be a joined one, which names no run.
        first = next((turn for turn in kept if turn.run_id), None)
        if first is None:
            return []
        run = self.records.get(first.run_id)
        gone = self._led_to(run) if run else []
        return [*gone, first.run_id] if first.whole is False else gone

    def _led_to(self, run: RunRecord) -> list[str]:
        """The runs that `run` continued from, oldest first, as far back as the
        records go."""
        found: list[str] = []
        at: RunRecord | None = run
        while at and at.loaded_history and (mark := at.loaded_history.messages_run_id):
            run_id = self.linked.get(mark) or (mark if mark in self.records else None)
            if run_id is None or run_id in found:
                break
            found.insert(0, run_id)
            at = self.records.get(run_id)
        return found

    def _earlier(self, run: RunRecord | None) -> list[RunRecord]:
        """The other runs that had started before `run` did (None: all)."""
        return [other for other in self.records.values() if run is None or (
            other is not run and as_utc(other.started_at) < as_utc(run.started_at))]

    def others(self, run: RunRecord | None, kept: Sequence[Turn], missing: Sequence[str],
               by: datetime | None = None) -> list[OtherRun]:
        """The runs besides `run` and those turns that had started `by` then
        (None: all), oldest first."""
        known = {run.run_id if run else None, *(turn.run_id for turn in kept), *missing}
        return [OtherRun(run_id=other.run_id, status=other.status)
                for other in sorted(self.records.values(), key=lambda r: as_utc(r.started_at))
                if other.run_id not in known and (by is None or as_utc(other.started_at) <= by)]

    def _is_what_it_was_given(self, turn: Turn, loaded: LoadedHistory) -> bool:
        """Whether as many messages are before the turn as its run was given.

        pydantic-ai joins requests in a row, some of them after they were
        counted. Those of two turns are two messages here, and those of one
        turn (a tool queued words) are one."""
        before = self.messages[:turn.start]
        apart = sum(before[t.start - 1]["kind"] == before[t.start]["kind"] == "request"
                    for t in self.turns if 0 < t.start < turn.start)
        queued = sum(part["part_kind"] == "user-prompt"
                     for message in before for part in message["parts"][1:])
        return turn.start - apart <= loaded.message_count <= turn.start + queued

    def starts(self, kept: Sequence[Turn]) -> list[TurnStart]:
        return [_turn_start(turn.run_id, turn.start, self.records.get(turn.run_id or ""))
                for turn in kept]

    def cut_in(self, turn: Turn, end: int, step: int | None, instance: str | None, *,
               now: bool = False, left_out: int = 0) -> InstanceSnapshot:
        run = self.records.get(turn.run_id) if turn.run_id else None
        kept = [t for t in self.turns if t.start <= turn.start]
        # A turn that may not be all here is itself part of the question.
        held, missing = self.before(run, kept[:-1] or ([] if turn.whole else kept))
        at = self.complete_at(turn, end)
        by = None if now or run is None else at or as_utc(run.started_at)
        # A run saves what it was given and its own messages. So the last one is
        # exact, and the others are while nothing was dropped after them.
        loaded = self._loaded(turn) if turn.whole else None
        exact = loaded is not None and self._is_what_it_was_given(turn, loaded) and (
            turn is self.turns[-1] or self.begins)
        return snapshot_of(
            self.messages[:end], instance=instance, run=run, step=step,
            at=at, held=held, missing_runs=missing,
            other_runs=self.others(run, kept, missing, by),
            as_sent=True if exact else None, turn_starts=self.starts(kept), left_out=left_out)


def _turn_start(run_id: str | None, start: int, run: RunRecord | None) -> TurnStart:
    return TurnStart(
        run_id=run_id, start=start, trigger=run.trigger if run else None,
        requested_by=run.provenance.requested_by if run and run.provenance else None)


def _at_recorded_input(past: _Past, run: RunRecord, cut: Cut,
                       instance: str | None) -> InstanceSnapshot:
    """A cut in a run whose input the history does not hold: the turns it
    continued from, as far as they are still there, and the input its record kept."""
    if cut.step:
        raise NoSuchCut(f"the steps of run '{run.run_id}' ({run.status}) are not in the stored "
                        "history, or not all; it can only be cut at its input, step 0")
    started = as_utc(run.started_at)
    if cut.at is not None and cut.at < started:
        raise NoSuchCut(f"run '{run.run_id}' had not started at {cut.at.isoformat()}")
    loaded = run.loaded_history
    last = next((i for i, turn in enumerate(past.turns)
                 if loaded and turn.mark and turn.mark == loaded.messages_run_id), None)
    kept = past.turns[:last + 1] if last is not None else []
    held, missing = past.before(run, kept)
    end = kept[-1].end if kept else 0
    input_from: InputFrom = (
        "run_record_truncated" if len(run.prompt) >= PROMPT_MAX else "run_record")
    given = {"kind": "request", "timestamp": started.isoformat(),
             # So that it is not taken for a stored message later.
             "metadata": {"miragen_input_from": input_from},
             "parts": [{"part_kind": "user-prompt", "content": run.prompt,
                        "timestamp": started.isoformat()}]}
    messages = [*past.messages[:end], given]
    if len(messages) not in boundaries(messages):
        raise NoSuchCut(f"the turn before run '{run.run_id}' does not end with a complete step")
    return snapshot_of(
        messages, instance=instance, run=run, step=0, at=started,
        held=held, missing_runs=missing, other_runs=past.others(run, kept, missing, started),
        as_sent=False,  # the instructions are not in it, and the prompt may be cut off
        turn_starts=[*past.starts(kept), _turn_start(run.run_id, end, run)],
        input_from=input_from)


def _profile_revision(run: RunRecord) -> ProfileRevision:
    turn = run.timing.turns[-1] if run.timing and run.timing.turns else None
    return ProfileRevision(
        agent=run.agent_name,
        model=run.model,
        effort=turn.effort if turn else None,
        harness=turn.harness if turn else None,
        harness_revision=turn.harness_revision if turn else None,
        # Not a field of every record yet (#313).
        profile_canonical_sha256=getattr(run, "profile_canonical_sha256", None),
        environment_revision=run.provenance.environment_revision if run.provenance else None,
        snapshot_sha256=run.snapshot_sha256,
    )
