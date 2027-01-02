from __future__ import annotations

import json
import os
import uuid
from collections.abc import Sequence
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic_core import PydanticSerializationError

from miragen.events import well_formed
from miragen.models import (
    DEFAULT_INSTANCE,
    CallUsage,
    RunProvenance,
    RunRecord,
    RunSummary,
    RunTiming,
    RunUsage,
    ToolCallRecord,
    TurnTiming,
    budget_tokens,
    run_timing,
)

PROMPT_MAX = 20_000
_OUTPUT_MAX = 100_000
_ARGS_MAX = 2_000
# How long a finished run's caller has to read its end before a prune may
# take the record. MiraRun reads within seconds; an hour covers an outage.
_READ_WITHIN = timedelta(hours=1)


# Calls of the turn whose approval failed: tool_call_id -> why. PydanticAI's
# messages say only that such a call was refused, as for a person's no.
approval_failures: ContextVar[dict[str, str] | None] = ContextVar(
    "miragen_approval_failures", default=None)


class AmbiguousRunIdError(Exception):
    """Raised by RunStore.get() when a prefix matches more than one run."""

    def __init__(self, candidates: list[str]):
        self.candidates = candidates
        super().__init__(f"ambiguous run_id prefix, {len(candidates)} candidates: {candidates}")


def as_utc(moment: datetime) -> datetime:
    """A time without a zone is read as UTC."""
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


class RunStore:
    """
    Persists one JSON file per agent run under `root`.

    Files are named `<started_at:%Y%m%dT%H%M%S>Z-<run_id[:8]>.json` — lexicographic
    filename order is chronological order, so listing needs no index. Writes are
    atomic (write to a .tmp file, then os.replace).
    """

    def __init__(self, root: Path = Path("/agent/runs"), retention: int = 200):
        self.root = Path(root)
        self.retention = retention

    def start(
        self,
        *,
        agent_name: str,
        trigger: str,
        prompt: str,
        use_history: bool = False,
        instance: str | None = None,
        model: str | None = None,
        profile_canonical_sha256: str | None = None,
        snapshot_sha256: str | None = None,
        provenance: RunProvenance | None = None,
    ) -> RunRecord:
        record = RunRecord(
            run_id=_new_run_id(),
            agent_name=agent_name,
            trigger=trigger,
            status="running",
            prompt=prompt[:PROMPT_MAX],
            started_at=datetime.now(timezone.utc),
            use_history=use_history,
            instance=instance,
            model=model,
            profile_canonical_sha256=profile_canonical_sha256,
            snapshot_sha256=snapshot_sha256,
            provenance=provenance,
        )
        self._write(record)
        return record

    def find_by_idempotency_key(self, key: str) -> RunRecord | None:
        """Newest run whose provenance carries `key`. This is the launch
        dedupe lookup: POST /runs persists the key inside provenance
        before acknowledging, so a retried launch (including one retried after
        an ambiguous response or a process crash) recovers the original run
        instead of launching twice."""
        for path in sorted(self._existing_files(), reverse=True):
            record = _read_record(path)
            if record is None or record.provenance is None:
                continue
            # Only launch runs own the idempotency namespace. Managed-schedule
            # (and other) provenance is stored verbatim and may echo a key it
            # doesn't own; matching those would let an unrelated run shadow a
            # real launch and make it return duplicate:true without dispatching.
            if record.trigger != "launch":
                continue
            if record.provenance.idempotency_key == key:
                return record
        return None

    def finish(
        self,
        record: RunRecord,
        *,
        status: str,
        output: str | None = None,
        error: str | None = None,
        usage: RunUsage | None = None,
        tool_calls: Sequence[ToolCallRecord] = (),
        exit_reason: str | None = None,
        tool_call_count: int | None = None,
        tool_call_failures: int | None = None,
        timings: dict | None = None,
        session_rotated: str | None = None,
    ) -> RunRecord:
        """Tool-call counts are the run's ACCUMULATED values; None keeps
        whatever the record already carries. Fields only the retired
        executor tier wrote (thread and workspace handles, the harvested
        diff, repositories, setup time, a pending intervention) are left as
        the record has them: a record read back from before the retirement
        keeps them."""
        finished_at = datetime.now(timezone.utc)
        duration_s = (finished_at - record.started_at).total_seconds()
        timings, turn = _take_turn(timings)
        # A resumed run (an executor-tier record from before the
        # retirement) keeps its first started_at: the gap to this turn would
        # include the earlier turns and the blocked time.
        if not record.resume_count:
            timings = _with_dispatch(timings, record.started_at)
        updated = record.model_copy(update={
            "status": status,
            "output": output[:_OUTPUT_MAX] if output is not None else None,
            "error": error,
            "finished_at": finished_at,
            "duration_s": duration_s,
            # active = wall clock minus time spent suspended awaiting a human
            # (blocked_s: only executor-tier records resumed before the
            # retirement have any).
            "active_s": duration_s - (record.blocked_s or 0),
            "usage": usage,
            "tool_calls": list(tool_calls),
            "exit_reason": exit_reason,
            "tool_call_count": tool_call_count if tool_call_count is not None else record.tool_call_count,
            "tool_call_failures": tool_call_failures if tool_call_failures is not None else record.tool_call_failures,
            # The finishing turn's own (None clears an earlier turn's).
            "timings": timings,
            "timing": _run_timing(record, turn, timings, duration_s),
            "session_rotated": session_rotated,
        })
        self._write(updated)
        self._prune(keep=self._path_for(updated))
        return updated

    def save(self, record: RunRecord) -> None:
        """Persist a running record changed in place."""
        self._write(record)

    def annotate(self, record: RunRecord, **updates) -> RunRecord:
        """Write advisory fields onto an already-finished record (e.g. the
        run's audio artifacts) without touching status or timing."""
        updated = record.model_copy(update=updates)
        self._write(updated)
        return updated

    def get(self, run_id: str) -> RunRecord | None:
        """Look up a run by full id or unique prefix. Raises AmbiguousRunIdError on a
        prefix matching more than one run."""
        matches: list[RunRecord] = []
        for record in self._iter_records():
            if record.run_id == run_id:
                return record
            if record.run_id.startswith(run_id):
                matches.append(record)
        if not matches:
            return None
        if len(matches) > 1:
            raise AmbiguousRunIdError([r.run_id for r in matches])
        return matches[0]

    def list(
        self,
        *,
        limit: int = 20,
        status: str | None = None,
        trigger: str | None = None,
    ) -> list[RunSummary]:
        """Newest-first run summaries, optionally filtered by status/trigger."""
        summaries = []
        for path in sorted(self._existing_files(), reverse=True):
            record = _read_record(path)
            if record is None:
                continue
            if status is not None and record.status != status:
                continue
            if trigger is not None and record.trigger != trigger:
                continue
            summaries.append(RunSummary.from_record(record))
            if len(summaries) >= limit:
                break
        return summaries

    def of_instance(self, instance: str) -> list[RunRecord]:
        """The runs that took part in the instance's conversation, oldest first."""
        # File names only order to the second.
        return sorted((record for record in self._iter_records() if record.use_history
                       and (record.instance or DEFAULT_INSTANCE) == instance),
                      key=lambda record: as_utc(record.started_at))

    def sweep_interrupted(self) -> int:
        """Rewrite any record still `running` (from a killed process) as `interrupted`."""
        count = 0
        for record in self._iter_records():
            if record.status == "running":
                updated = record.model_copy(update={
                    "status": "interrupted",
                    "finished_at": datetime.now(timezone.utc),
                })
                self._write(updated)
                count += 1
        return count

    # ── Run snapshots ─────────────────────────────────────────────────────────
    #
    # The immutable resolved EDF snapshot for a launched run (issue #33 Phase
    # A). Stored under a subdirectory so the `*.json` run-record glob (and its
    # retention prune) never sees snapshot files. Like events.jsonl, snapshots
    # are not pruned with run records — they are cheap and provenance-bearing.

    def write_snapshot(self, run_id: str, snapshot: dict) -> Path:
        snapshot_dir = self.root / "snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_dir / f"{run_id}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(snapshot))
        os.replace(tmp, path)
        return path

    def read_snapshot(self, run_id: str) -> dict | None:
        path = self.root / "snapshots" / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    # ── Internals ─────────────────────────────────────────────────────────────

    def _existing_files(self) -> list[Path]:
        if not self.root.exists():
            return []
        return list(self.root.glob("*.json"))

    def _iter_records(self):
        for path in sorted(self._existing_files()):
            record = _read_record(path)
            if record is not None:
                yield record

    def _path_for(self, record: RunRecord) -> Path:
        ts = record.started_at.strftime("%Y%m%dT%H%M%S")
        return self.root / f"{ts}Z-{record.run_id[:8]}.json"

    def _write(self, record: RunRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path_for(record)
        tmp = path.with_name(path.name + ".tmp")
        try:
            text = record.model_dump_json()
        except PydanticSerializationError:
            # Half a surrogate pair in the output or an error: without this
            # the run could not even be recorded as finished.
            text = RunRecord.model_validate(
                well_formed(record.model_dump())).model_dump_json()
        tmp.write_text(text)
        os.replace(tmp, path)

    def _prune(self, *, keep: Path) -> None:
        """Drop the oldest records past `retention`, but not one still in
        use (`_in_use`) nor `keep`, the one that just finished: a long run can
        be the oldest of all. They go in a later prune, so the store can hold
        more than `retention` for a while."""
        now = datetime.now(timezone.utc)
        files = sorted(self._existing_files())
        excess = len(files) - self.retention
        for path in files[:max(excess, 0)]:
            if path == keep:
                continue
            record = _read_record(path)
            if record is not None and _in_use(record, now):
                continue
            path.unlink(missing_ok=True)


def _in_use(record: RunRecord, now: datetime) -> bool:
    """Whether someone may still need the record: the run is running, or it
    was launched from outside (it has provenance) and ended so recently that
    its caller may not have read how. The record is also how a retried launch
    finds its run."""
    if record.status == "running":
        return True
    return (
        record.provenance is not None
        and record.finished_at is not None
        and now - record.finished_at < _READ_WITHIN
    )


def _budget_model(record: RunRecord, model: str | None) -> str | None:
    # The model the run recorded, so a later profile change doesn't re-weight
    # earlier runs; the profile's model (`model`) for records without one.
    # The rates themselves are always the source's current table.
    return record.model or model


def tokens_used_since(store: RunStore, since: datetime, model: str | None = None) -> int:
    """
    Sum budget tokens (models.budget_tokens: uncached input + output, cache
    reads and writes weighted by the model's rates) across `store`'s run
    records with started_at >= since. Usage without a per-call breakdown is
    weighted by the record's own model, else `model` (the profile's;
    models.budget_model), at the source's CURRENT rates: today's spend
    follows the rates table as it is now, not as it was at each run.

    Records with no usage (e.g. a run that failed before the model responded,
    or a fresh `running` record that hasn't finished a turn yet) contribute 0
    — unknown usage counts as 0, not as unbounded. A `running` record that
    already carries usage (an executor-tier run resumed before the
    retirement) is NOT unknown here — this already counts it. Callers enforcing a daily budget need `reserved_tokens_in_flight`
    alongside this to also account for runs that haven't finished a turn yet.
    """
    total = 0
    for record in store._iter_records():
        if record.started_at < since or record.usage is None:
            continue
        total += budget_tokens(record.usage, _budget_model(record, model))
    return total


def reserved_tokens_in_flight(
    store: RunStore, since: datetime, per_run_reserve: int | None, remaining_budget: int,
    model: str | None = None,
) -> int:
    """
    Estimated additional token cost of runs started >= since that are still
    `running` — on top of whatever `tokens_used_since` already counted for them.

    `tokens_used_since` only sees usage recorded so far, so a burst of
    concurrent run requests issued before any of them record usage would each
    read the same not-yet-exceeded total and all pass a daily-budget check —
    see miragen#58. Each in-flight run reserves up to `per_run_reserve` tokens
    (a profile's `limits.tokens_per_run`, its own worst-case-per-run bound)
    when one is configured, MINUS whatever usage it has already recorded — a
    `running` record can carry usage from earlier turns (an executor-tier run
    resumed before the retirement), and `tokens_used_since` already counts
    that; reserving the full `per_run_reserve` again on top of it would double
    -count and falsely exceed the budget for unrelated runs. Without
    `per_run_reserve` there is no bound to size a reservation on at all, so a
    single in-flight run reserves the entire `remaining_budget` instead — the
    conservative choice, since its real cost is unknown and could be anything
    up to the whole budget.
    """
    total = 0
    for record in store._iter_records():
        if record.started_at < since or record.status != "running":
            continue
        if per_run_reserve is None:
            return max(remaining_budget, 0)
        # The same weighting as tokens_used_since, or the two won't add up.
        already_used = budget_tokens(record.usage, _budget_model(record, model))
        total += max(per_run_reserve - already_used, 0)
    return total


def _new_run_id() -> str:
    return uuid.uuid4().hex


def _read_record(path: Path) -> RunRecord | None:
    try:
        return RunRecord.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None


# Provider usage keys pydantic-ai copies into `details` that prove the
# provider reported the cache bucket at all (so a 0 is a real zero).
_READ_KEYS = ("cache_read_input_tokens", "prompt_cache_hit_tokens")
_WRITE_KEYS = ("cache_creation_input_tokens",)


def _pai_cache_reads(pai_usage: Any) -> int | None:
    details = getattr(pai_usage, "details", None) or {}
    reads = getattr(pai_usage, "cache_read_tokens", 0) or 0
    if not reads:
        # DeepSeek's own name for cache hits, which pydantic-ai's usage
        # extractor only maps when the response also carries cached_tokens.
        reads = details.get("prompt_cache_hit_tokens") or 0
    # pydantic-ai defaults the counter to 0: a 0 with no provider key behind
    # it is "not reported", not "no cache reads".
    return reads if reads or any(k in details for k in _READ_KEYS) else None


def _pai_cache_writes(pai_usage: Any) -> int | None:
    details = getattr(pai_usage, "details", None) or {}
    writes = getattr(pai_usage, "cache_write_tokens", 0) or 0
    return writes if writes or any(k in details for k in _WRITE_KEYS) else None


def _pai_cache_write_1h(pai_usage: Any) -> int | None:
    """The 1-hour part of the cache writes, only when pydantic-ai passed it
    through in `details` (it does not for Anthropic as of 1.106: its usage
    details keep only the flat counters, so the split is unknown → None)."""
    details = getattr(pai_usage, "details", None) or {}
    for key in ("cache_write_1h_tokens", "ephemeral_1h_input_tokens"):
        if isinstance(details.get(key), int):
            return details[key]
    return None


def _pai_token_fields(pai_usage: Any) -> dict[str, int | None]:
    """RunUsage/CallUsage token fields from a pydantic-ai usage object.

    pydantic-ai (via its usage extractor) already follows our convention: its
    input_tokens is the whole prompt including cache reads and writes, with
    cache_read_tokens/cache_write_tokens as subsets. All-zero usage means the
    provider's usage could not be extracted, so nothing is reported."""
    input_tokens = getattr(pai_usage, "input_tokens", 0) or 0
    output_tokens = getattr(pai_usage, "output_tokens", 0) or 0
    if not input_tokens and not output_tokens:
        return {}
    writes = _pai_cache_writes(pai_usage)
    return {
        "input_tokens": input_tokens or None,
        "output_tokens": output_tokens or None,
        "cached_input_tokens": _pai_cache_reads(pai_usage),
        "cache_write_tokens": writes,
        "cache_write_1h_tokens": _pai_cache_write_1h(pai_usage) if writes else None,
    }


def _pai_calls(result: Any, requests: int) -> list[CallUsage] | None:
    """One CallUsage per model response of THIS run (new_messages(): the
    message history passed in carries earlier turns' responses). None when
    the responses don't account for every request — a partial breakdown
    would misstate the run."""
    new_messages = getattr(result, "new_messages", None)
    if new_messages is None:
        return None
    calls: list[CallUsage] = []
    for message in new_messages():
        if getattr(message, "kind", None) != "response":
            continue
        timestamp = getattr(message, "timestamp", None)
        if isinstance(timestamp, datetime) and timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc)
        calls.append(CallUsage(
            at=timestamp if isinstance(timestamp, datetime) else None,
            model=getattr(message, "model_name", None),
            **_pai_token_fields(getattr(message, "usage", None)),
        ))
    return calls if len(calls) == requests else None


def extract_run_details(result: Any) -> tuple[RunUsage, list[ToolCallRecord]]:
    """
    Extract usage and a tool-call trace from a PydanticAI AgentRunResult.

    Usage comes from result.usage (a property since pydantic-ai's AgentRunResult
    stopped exposing it as a callable), plus a per-request breakdown from each
    ModelResponse's own usage; tool calls are recovered by walking
    result.all_messages() for tool-call parts and pairing them with their
    return/retry parts via tool_call_id.
    """
    pai_usage = result.usage
    usage = RunUsage(
        requests=pai_usage.requests,
        **_pai_token_fields(pai_usage),
        calls=_pai_calls(result, pai_usage.requests),
    )

    calls: dict[str, dict[str, str]] = {}
    outcomes: dict[str, bool] = {}

    for message in result.all_messages():
        for part in getattr(message, "parts", []):
            kind = getattr(part, "part_kind", None)
            if kind == "tool-call":
                args = part.args if isinstance(part.args, str) else json.dumps(part.args or {})
                calls[part.tool_call_id] = {"tool_name": part.tool_name, "args": args}
            elif kind == "tool-return":
                outcomes[part.tool_call_id] = part.outcome == "success"
            elif kind == "retry-prompt" and part.tool_call_id in calls:
                outcomes[part.tool_call_id] = False

    unapproved = approval_failures.get() or {}
    tool_calls = [
        ToolCallRecord(
            tool_name=call["tool_name"],
            args=call["args"][:_ARGS_MAX],
            ok=outcomes.get(call_id, True) and call_id not in unapproved,
            outcome="not_run" if call_id in unapproved else None,
            reason=unapproved.get(call_id),
        )
        for call_id, call in calls.items()
    ]

    return usage, tool_calls


def extract_partial_details(
    messages: Sequence[Any], not_run: set[str], usage: Any = None,
) -> tuple[str, RunUsage | None, list[ToolCallRecord]]:
    """(text, usage, tool calls) of a PydanticAI run that failed or was
    stopped, from the messages it had exchanged. `usage` is the run's own
    counter; without it, usage covers the model requests that were answered.
    `not_run` holds the ids of calls that were still waiting for approval."""
    from pydantic_ai.usage import RunUsage as PaiUsage

    total = PaiUsage()
    texts: list[str] = []
    called: list[str] = []
    returned: set[str] = set()
    for message in messages:
        if getattr(message, "kind", None) == "response":
            total.requests += 1
            total.incr(message.usage)
        for part in message.parts:
            if part.part_kind == "text" and part.content:
                texts.append(part.content)
            elif part.part_kind == "tool-call" and part.tool_call_id not in called:
                called.append(part.tool_call_id)
            elif part.part_kind in ("tool-return", "retry-prompt"):
                returned.add(part.tool_call_id)
    counted = total if usage is None else usage
    spent, calls = extract_run_details(SimpleNamespace(
        usage=counted, all_messages=lambda: messages, new_messages=lambda: messages))
    for call_id, call in zip(called, calls, strict=True):  # both in first-seen order
        if call_id not in returned:
            call.ok = False
            call.outcome = "not_run" if call_id in not_run else "unknown"
    return "\n\n".join(texts), spent if counted.requests else None, calls


def run_retention_from_env() -> int:
    return int(os.environ.get("MIRAGEN_RUN_RETENTION", 200))


def simplify_history_messages(messages: Sequence[Any]) -> list[dict[str, str]]:
    """
    Flatten PydanticAI ModelMessages into plain {"role", "content"} dicts for the
    GET /history API, walking parts the same way extract_run_details does.
    """
    simplified: list[dict[str, str]] = []
    for message in messages:
        if getattr(message, "kind", None) == "response":
            texts = []
            for part in getattr(message, "parts", []):
                kind = getattr(part, "part_kind", None)
                if kind == "text":
                    texts.append(str(part.content))
                elif kind == "tool-call":
                    args = part.args if isinstance(part.args, str) else json.dumps(part.args or {})
                    texts.append(f"[tool_call: {part.tool_name}({args})]")
            simplified.append({"role": "assistant", "content": "\n".join(t for t in texts if t)})
            continue

        role = "user"
        texts = []
        for part in getattr(message, "parts", []):
            kind = getattr(part, "part_kind", None)
            if kind == "system-prompt":
                role = "system"
            elif kind == "tool-return":
                role = "tool"
            if kind in ("system-prompt", "user-prompt", "tool-return", "retry-prompt"):
                texts.append(str(part.content))
        simplified.append({"role": role, "content": "\n".join(t for t in texts if t)})
    return simplified


def _with_dispatch(timings: dict | None, run_started: datetime) -> dict | None:
    """The gap between the run's acceptance and its harness turn starting
    (admission, the background task, history and memory setup), in the
    summary as dispatch_ms."""
    if not isinstance(timings, dict) or not timings.get("started_at"):
        return timings
    try:
        turn_started = datetime.fromisoformat(str(timings["started_at"]))
        gap_ms = round((turn_started - run_started).total_seconds() * 1000, 1)
    except (ValueError, TypeError):   # unparseable, or naive vs aware
        return timings
    summary = dict(timings.get("summary") or {})
    summary["dispatch_ms"] = gap_ms
    return {**timings, "summary": summary}


def _take_turn(timings: dict | None) -> tuple[dict | None, TurnTiming]:
    """The harness's TurnTiming, carried under `turn` in its timings, and the
    timings without it (its id stays, to join the spans to the turn), None when
    that was all. A turn nothing measured gets one with every metric None, so
    that the run's totals show the gap."""
    if isinstance(timings, dict) and "turn" in timings:
        rest = {k: v for k, v in timings.items() if k != "turn"}
        try:
            turn = TurnTiming.model_validate(timings["turn"])
            return ({**rest, "turn_id": turn.turn_id} if rest else None), turn
        except ValueError:   # measurement never fails a finish
            timings = rest
    return timings, TurnTiming(turn_id=uuid.uuid4().hex)


def _run_timing(record: RunRecord, turn: TurnTiming, timings: dict | None,
                duration_s: float) -> RunTiming:
    earlier = list(record.timing.turns) if record.timing is not None else []
    if not earlier and record.resume_count:
        # Resumed from a record without measurements: its turns are a gap.
        earlier = [TurnTiming(turn_id=f"{record.run_id}:unmeasured")]
    if record.timing is not None:
        dispatch_ms = record.timing.dispatch_ms
    else:
        summary = timings.get("summary") if isinstance(timings, dict) else None
        dispatch_ms = _whole_ms((summary or {}).get("dispatch_ms"))
    return run_timing(
        [*earlier, turn],
        wall_ms=_whole_ms(duration_s * 1000),
        dispatch_ms=dispatch_ms,
        idle_ms=None if record.blocked_s is None else _whole_ms(record.blocked_s * 1000),
    )


def _whole_ms(value: float | None) -> int | None:
    # Differences of wall-clock times: a clock set back makes them negative,
    # which is unknown, not 0.
    return None if value is None or value < 0 else round(value)
