"""An instance's conversation, cut where it is whole (docs/design/instance-snapshot.md).

One primitive for everything that needs "the history up to its last complete
step, plus the profile revision it ran with": side questions and forks (#267),
moving a session (#177), run exports (#273).

There is no policy here. Nothing is redacted, selected or judged: a snapshot
holds whatever the history holds, so it needs the same access as the run, and
whoever hands it on decides what may leave.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_ai.messages import ModelMessagesTypeAdapter

from miragen.models import RunRecord
from miragen.runs import PROMPT_MAX

SNAPSHOT_FORMAT = "miragen/instance-snapshot/v1"

# A message as pydantic-ai stores it. Kept as plain JSON: loading it into
# pydantic-ai's types gives a part without a timestamp the current time, and
# "unknown" would read as a fact.
Message = dict[str, Any]
InputFrom = Literal["history", "run_record", "run_record_truncated"]
# complete: everything that happened up to the cut. as_sent: what the model was
# given there, after trimming or edits.
MessagesAre = Literal["complete", "as_sent"]

_CALLS = frozenset({"tool-call", "builtin-tool-call"})
_RESULTS = frozenset({"tool-return", "builtin-tool-return", "retry-prompt"})


class SnapshotError(Exception):
    """No snapshot can be taken."""


class HistoryUnreadable(SnapshotError):
    """The stored history exists and cannot be read. Never taken for an empty one."""


class NoSuchCut(SnapshotError):
    """The conversation has no complete step where the cut asks."""


class Cut(BaseModel):
    """Where to cut, inside one run. With neither `step` nor `at`: step 0."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    # Complete steps of the run to keep after its input. 0: the input has
    # arrived and nothing has answered it.
    step: int | None = Field(default=None, ge=0)
    # The last complete step at or before this moment.
    at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _one_way(self) -> Cut:
        if self.step is not None and self.at is not None:
            raise ValueError("give `step` or `at`, not both")
        return self


class IncompleteStep(SnapshotError):
    """The messages given for a snapshot end inside a step."""


class ProfileRevision(BaseModel):
    """What the run's record says it ran with. None: not recorded. It is never
    filled in from the profile the agent has now."""

    agent: str
    model: str | None = None
    effort: str | None = None
    harness: str | None = None
    harness_revision: str | None = None
    # Hash of the resolved environment the run was launched with; the document
    # is RunStore.read_snapshot(run_id). None: launched without one.
    snapshot_sha256: str | None = None


class Workspace(BaseModel):
    """Room for the files the conversation worked on. v1 never carries them."""

    captured: Literal[False] = False


class InstanceSnapshot(BaseModel):
    format: Literal["miragen/instance-snapshot/v1"] = SNAPSHOT_FORMAT
    instance: str | None  # None: a run without a conversation
    # The run the cut falls in. None: its record is gone, or there is no history.
    run_id: str | None
    step: int
    # When the last message kept became available. None: the history does not say.
    at: datetime | None
    # Where the run's input comes from. A run the history does not hold (it is
    # running, failed, was stopped, or its harness keeps its own session) has
    # only its record, which keeps the first PROMPT_MAX characters.
    input_from: InputFrom = "history"
    # No tool call is left without its result.
    messages: list[Message]
    # None: the source cannot tell which.
    messages_are: MessagesAre | None = None
    profile: ProfileRevision | None
    workspace: Workspace = Field(default_factory=Workspace)


@dataclass(frozen=True)
class Turn:
    """messages[start:end], one run's part of the conversation."""

    run_id: str | None  # None: no record of the run is left
    start: int
    end: int
    at: datetime | None  # when its input arrived


def read_history(path: Path) -> list[Message]:
    """The stored history as plain messages; a missing file is an empty one."""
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
    return json.loads(raw)


def boundaries(messages: Sequence[Message]) -> list[int]:
    """Every n for which messages[:n] is a complete interaction.

    Complete means that each tool call has its result (a refusal and a request
    to retry are results) and that no answer is half received. A call waiting
    for approval has no result yet, so it is in flight like any other. A
    message is never split: a person's words that arrived together with tool
    results are kept or cut together with them."""
    ends: list[int] = []
    in_flight: Counter[str] = Counter()  # a provider may use an id again later
    for index, message in enumerate(messages):
        for part in message["parts"]:
            call_id = part.get("tool_call_id")
            if part["part_kind"] in _CALLS:
                in_flight[call_id] += 1
            elif part["part_kind"] in _RESULTS and in_flight[call_id]:
                in_flight[call_id] -= 1
        if not in_flight.total() and message.get("state", "complete") == "complete":
            ends.append(index + 1)
    return ends


def message_times(message: Message) -> list[datetime]:
    """The moments a message and its parts carry, earliest first."""
    stamps = [message.get("timestamp"), *(part.get("timestamp") for part in message["parts"])]
    parsed = [datetime.fromisoformat(stamp) for stamp in stamps if stamp]
    return sorted(t if t.tzinfo else t.replace(tzinfo=timezone.utc) for t in parsed)


def turns(messages: Sequence[Message], runs: Sequence[RunRecord]) -> list[Turn]:
    """The conversation by run. An instance runs one turn at a time, so a turn
    belongs to the run its messages name, or else to the run that was going
    when its input arrived. The saved message counts (`<instance>.runs.jsonl`)
    do not say: they stop matching once `history_max_messages` has dropped old
    messages."""
    ordered = sorted(runs, key=lambda run: run.started_at)
    known = {run.run_id for run in runs}
    edges = [*_turn_starts(messages), len(messages)]
    found: list[Turn] = []
    for start, end in pairwise(edges):
        times = message_times(messages[start])
        at = times[0] if times else None
        run_id = messages[start].get("run_id")  # pydantic-ai's own, unless it is one of ours
        if run_id not in known:
            run_id = next((run.run_id for run in reversed(ordered) if at is not None
                           and run.started_at <= at <= (run.finished_at or at)), None)
        found.append(Turn(run_id=run_id, start=start, end=end, at=at))
    return found


def _turn_starts(messages: Sequence[Message]) -> list[int]:
    complete = {0, *boundaries(messages)}
    starts = []
    for index, message in enumerate(messages):
        mark = message.get("run_id")
        before = messages[index - 1].get("run_id") if index else None
        if index == 0 or (mark or before) and mark != before:
            starts.append(index)
        elif not mark and index in complete and any(
                part["part_kind"] == "user-prompt" for part in message["parts"]):
            # Stored before pydantic-ai marked its messages with a run.
            starts.append(index)
    return starts


def snapshot_of(
    messages: Sequence[Message],
    *,
    instance: str | None,
    run: RunRecord | None,
    step: int,
    messages_are: MessagesAre | None = None,
    input_from: InputFrom = "history",
) -> InstanceSnapshot:
    """A snapshot of messages that are already cut, for a caller that knows
    where: a harness that cuts in its own log, whose steps cannot be counted
    from a view that was edited. take_snapshot cuts a stored history.

    `run` is the record of the run the cut falls in, and the only source of the
    profile. Raises IncompleteStep when the messages end inside a step."""
    ends = boundaries(messages)
    if messages and (not ends or ends[-1] != len(messages)):
        raise IncompleteStep("the messages end with a tool call that has no result, or with an "
                             "answer that is half received")
    return InstanceSnapshot(
        instance=instance, run_id=run.run_id if run else None, step=step,
        at=_available(messages), input_from=input_from, messages=list(messages),
        messages_are=messages_are, profile=_profile_revision(run) if run else None)


def take_snapshot(
    messages: Sequence[Message],
    runs: Sequence[RunRecord],
    *,
    instance: str | None,
    cut: Cut | None = None,
    saved_count: int | None = None,
) -> InstanceSnapshot:
    """A stored history up to `cut`, or up to the last complete step without one.

    `runs` are the instance's run records (RunStore.of_instance), or the one
    record of a run without a conversation. Raises NoSuchCut rather than
    cutting somewhere else; only `cut.at`, which names a moment and not a
    step, goes back to the last complete step before it.

    `saved_count` is how many messages the history held when the cut's run
    saved it (`message_count` in `<instance>.runs.jsonl`). It can prove that
    nothing was dropped since; without it, a cut in any but the last run has
    `messages_are` None."""
    records = {run.run_id: run for run in runs}
    ends = boundaries(messages)
    conversation = turns(messages, runs)
    if cut is None:
        end = ends[-1] if ends else 0
        turn = next((t for t in conversation if t.start < end <= t.end), None)
        run = records.get(turn.run_id) if turn and turn.run_id else None
        step = sum(turn.start < n < end for n in ends) if turn else 0
        return snapshot_of(messages[:end], instance=instance, run=run, step=step,
                           messages_are=_what_they_are(messages, turn, saved_count))

    run = records.get(cut.run_id)
    if run is None:
        raise NoSuchCut(f"run '{cut.run_id}' is not one of this conversation's runs")
    turn = next((t for t in conversation if t.run_id == run.run_id), None)
    if turn is None:
        return _at_recorded_input(messages, conversation, ends, instance, run, cut)
    own = [n for n in ends if turn.start < n <= turn.end]
    if cut.at is not None:
        reached = [i for i, n in enumerate(own)
                   if (at := _available(messages[:n])) is not None and at <= cut.at]
        if not reached:
            raise NoSuchCut(f"nothing of run '{run.run_id}' was complete at {cut.at.isoformat()}")
        step = reached[-1]
    else:
        step = cut.step or 0
        if step >= len(own):
            raise NoSuchCut(f"run '{run.run_id}' has {max(len(own) - 1, 0)} complete steps "
                            f"after its input, not {step}")
    return snapshot_of(messages[:own[step]], instance=instance, run=run, step=step,
                       messages_are=_what_they_are(messages, turn, saved_count))


def _what_they_are(messages: Sequence[Message], turn: Turn | None,
                   saved_count: int | None) -> MessagesAre | None:
    """Whether a stored history still holds what the model was given in `turn`.

    A run is given the history as far as `history_max_messages` allows, and
    saves just that and its own messages. So the last run's save is as it was
    sent, and an earlier run's part is too if nothing was dropped from the
    front since: its messages then still end where they did. It is never known
    to be complete, as a turn that failed or was stopped is not saved."""
    if turn is not None and turn.end in (len(messages), saved_count):
        return "as_sent"
    return None


def _at_recorded_input(
    messages: Sequence[Message], conversation: Sequence[Turn], ends: Sequence[int],
    instance: str | None, run: RunRecord, cut: Cut,
) -> InstanceSnapshot:
    """A cut in a run the history does not hold: what came before the run, and
    the input its record kept."""
    if cut.step:
        raise NoSuchCut(f"the steps of run '{run.run_id}' ({run.status}) are not in the stored "
                        "history; it can only be cut at its input, step 0")
    if cut.at is not None and cut.at < run.started_at:
        raise NoSuchCut(f"run '{run.run_id}' had not started at {cut.at.isoformat()}")
    # A turn that carries no time counts as earlier only if an earlier one follows it.
    before = max((t.end for t in conversation if t.at and t.at < run.started_at), default=0)
    kept = max((n for n in ends if n <= before), default=0)
    started = run.started_at.isoformat()
    given = {"kind": "request", "timestamp": started, "parts": [
        {"part_kind": "user-prompt", "content": run.prompt, "timestamp": started}]}
    return snapshot_of(
        [*messages[:kept], given], instance=instance, run=run, step=0,
        input_from="run_record_truncated" if len(run.prompt) >= PROMPT_MAX else "run_record")


def _available(messages: Sequence[Message]) -> datetime | None:
    times = message_times(messages[-1]) if messages else []
    return times[-1] if times else None


def _profile_revision(run: RunRecord) -> ProfileRevision:
    turn = run.timing.turns[-1] if run.timing and run.timing.turns else None
    return ProfileRevision(
        agent=run.agent_name,
        model=run.model or (turn.model if turn else None),
        effort=turn.effort if turn else None,
        harness=turn.harness if turn else None,
        harness_revision=turn.harness_revision if turn else None,
        snapshot_sha256=run.snapshot_sha256,
    )
