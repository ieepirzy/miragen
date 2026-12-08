from __future__ import annotations

import logging
import math
import re
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Union

from apscheduler.triggers.cron import CronTrigger as _APCronTrigger

from miragen import model_rates
from miragen.profile_contract import format_api_version, parse_api_version

# A credential a profile may be granted by name (AgentProfile.credentials):
# only the *_API_KEY family miragend forwards, never an arbitrary daemon
# variable such as MIRAGEN_INTERNAL_TOKEN or CLAUDE_CODE_OAUTH_TOKEN.
GRANTABLE_CREDENTIAL_PATTERN = r"^[A-Z][A-Z0-9_]*_API_KEY$"
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


# ── Approval flow ────────────────────────────────────────────────────────────
#
# Wire models exchanged with approval handlers / webhooks. These stay lenient
# (extra keys allowed) so third-party approval services can attach metadata.

class ApprovalRequest(BaseModel):
    agent_name: str
    tool_name: str
    tool_args: dict
    request_id: str  # uuid4


class ApprovalResponse(BaseModel):
    approved: bool
    prompt: Optional[str] = None  # folded back into agent context if provided


# ── Run records ──────────────────────────────────────────────────────────────
#
# Wire models for run telemetry (RunStore, miragen/runs.py). Lenient like the
# approval models above — these are persisted/served data, not hand-authored
# config, so extra="forbid" would just make old records on disk unreadable
# after a schema change.

class ToolCallRecord(BaseModel):
    tool_name: str
    args: str  # JSON-encoded, truncated to 2_000 chars
    ok: bool  # False if the call raised / was denied
    # The result's own "status" field when it is a JSON object that has one
    # (e.g. a memory write's "accepted"); never the result's content.
    result_status: str | None = None


# Instance names share the agent-name grammar: they key filesystem paths
# (histories/<instance>.json) exactly like agent names key workspace dirs,
# so the same traversal-safe restriction applies (instance model ADR:
# docs/design/instance-model.md).
INSTANCE_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"
DEFAULT_INSTANCE = "default"


# Upper bound on RunUsage.calls: a run record stays a bounded size however
# many model requests the run made. Past it the first CALLS_CAP entries are
# kept and calls_truncated is set; the RunUsage totals stay the true totals.
CALLS_CAP = 1000


class CallUsage(BaseModel):
    """Usage of ONE model request, as the provider reported it.

    Same token convention as RunUsage (input_tokens includes cache reads and
    cache writes). Every field is optional and None means "not reported":
    adapters never invent a value (e.g. speed/inference_geo are set only when
    the provider response itself carries them)."""

    at: Optional[datetime] = None  # UTC time the response was received
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    cache_write_1h_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    speed: Optional[str] = None  # e.g. "fast" / "standard", when reported
    inference_geo: Optional[str] = None  # when reported


class RunUsage(BaseModel):
    """Token usage of a run (or one turn of it), one convention for every
    adapter (OpenAI style):

    - input_tokens: ALL prompt tokens, INCLUDING cache reads and cache writes.
      Uncached input = input_tokens - cached_input_tokens - cache_write_tokens.
    - cached_input_tokens: prompt-cache reads (a subset of input_tokens).
    - cache_write_tokens: prompt-cache writes (a subset of input_tokens).
    - cache_write_1h_tokens: the part of cache_write_tokens written with the
      1-hour TTL; the rest are 5-minute writes. None = split unknown.
    - calls: one entry per model request, in order, when the adapter can see
      individual requests; None when it cannot. Capped at CALLS_CAP entries
      (calls_truncated=True then); the totals above are always the full run.

    None on any metric = the adapter cannot report it; never coerced to 0.
    """

    requests: int
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    # Prompt-cache reads, where the adapter reports them (issue #33 Phase E).
    # None = the executor cannot report this metric; never coerced to 0.
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    cache_write_1h_tokens: Optional[int] = None
    calls: Optional[list[CallUsage]] = None
    calls_truncated: bool = False
    # Prompt size of the LAST model request (the context the model saw), where
    # the adapter can see it; input_tokens is the sum over all requests.
    context_tokens: Optional[int] = None
    # Where the adapter reports them (grok's end usage: reasoningTokens,
    # apiDurationMs = time spent in model API calls, costUsdTicks).
    reasoning_tokens: Optional[int] = None
    api_duration_ms: Optional[int] = None
    cost_usd_ticks: Optional[int] = None
    # Written on every record since the inclusive convention. A stored record
    # without it predates the change: RunRecord normalises it on load
    # (legacy_usage) so old and new rows add up the same way.
    input_convention: Literal["inclusive"] = "inclusive"

    @model_validator(mode="after")
    def _cap_calls(self) -> "RunUsage":
        if self.calls is not None and len(self.calls) > CALLS_CAP:
            self.calls = self.calls[:CALLS_CAP]
            self.calls_truncated = True
        return self


def _add_optional(a: Optional[int], b: Optional[int]) -> Optional[int]:
    """None only when neither side reported the metric; a reported 0 stays 0."""
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


class _Unset:
    pass


_UNSET: Any = _Unset()


def _call_slices(usage: RunUsage) -> list[tuple[Optional[str], int, int, Optional[int]]]:
    """(model, cache reads, cache writes, 1h writes or None if the split is
    unknown) per weighting slice: one per reported call, then the remainder
    of the run's totals that the calls don't account for (all of it when
    there is no breakdown, the rest when `calls` was truncated), under the
    run's model (None)."""
    calls = usage.calls or []
    slices: list[tuple[Optional[str], int, int, Optional[int]]] = []
    for call in calls:
        reads = max(call.cached_input_tokens or 0, 0)
        writes = max(call.cache_write_tokens or 0, 0)
        one_hour = None if call.cache_write_1h_tokens is None else max(call.cache_write_1h_tokens, 0)
        slices.append((call.model, reads, writes, one_hour))
    reads_rest = max(max(usage.cached_input_tokens or 0, 0) - sum(s[1] for s in slices), 0)
    writes_rest = max(max(usage.cache_write_tokens or 0, 0) - sum(s[2] for s in slices), 0)
    split_known = usage.cache_write_1h_tokens is not None and all(
        s[3] is not None or not s[2] for s in slices)
    one_hour_rest = (
        max(usage.cache_write_1h_tokens - sum(s[3] or 0 for s in slices), 0)  # type: ignore[operator]
        if split_known else None
    )
    if reads_rest or writes_rest:
        slices.append((None, reads_rest, writes_rest, one_hour_rest))
    return slices


def budget_tokens(
    usage: Optional[RunUsage], model: Optional[str] = None, *, rates: Any = _UNSET
) -> int:
    """Tokens a run spends against `limits.tokens_per_run` and the daily
    budget.

    With NO rates source configured (miragen/model_rates.py), as before
    rates existed: uncached input, cache writes and output count 1:1, and
    cache reads are left out.

    With a source: uncached input and output count 1:1, cache reads at the
    model's `cached_input / input` rate ratio, cache writes at
    `cache_write / input` (5-minute) and `cache_write_1h / input` (1-hour).
    Each reported call (`usage.calls`) is weighted by its own model; usage
    the calls don't account for is weighted by `model`, the run's model.
    Each slice rounds up. A model the source can't weight (unlisted, or
    rated at zero like a subscription harness) has its cache reads and
    writes counted in full, never left out. A write whose rate is absent
    counts 1:1.

    `rates` overrides the configured source's table (None = no source).
    """
    if usage is None:
        return 0
    table = model_rates.current_table() if rates is _UNSET else rates
    if table is None:
        cached = max(usage.cached_input_tokens or 0, 0)
        fresh_input = max((usage.input_tokens or 0) - cached, 0)
        return fresh_input + max(usage.output_tokens or 0, 0)
    slices = _call_slices(usage)
    reads_total = sum(s[1] for s in slices)
    writes_total = sum(s[2] for s in slices)
    uncached = max((usage.input_tokens or 0) - reads_total - writes_total, 0)
    total = uncached + max(usage.output_tokens or 0, 0)
    for call_model, reads, writes, one_hour in slices:
        if not reads and not writes:
            continue
        weights = model_rates.budget_weights(table, call_model, model, writes=bool(writes))
        if one_hour is None:
            # Split unknown: every write at the dearer of the two weights.
            weighted_writes = writes * max(weights.cache_write, weights.cache_write_1h)
        else:
            one_hour = min(one_hour, writes)
            weighted_writes = ((writes - one_hour) * weights.cache_write
                               + one_hour * weights.cache_write_1h)
        total += math.ceil(reads * weights.cache_read + weighted_writes)
    return total


def budget_model(profile: Any) -> Optional[str]:
    """The model a profile's runs are weighted by when usage has no per-call
    model: spec.model, or `<executor>:<executor.model>` on the executor tier
    (None when the executor picks its own default)."""
    spec = getattr(profile, "spec", None)
    if spec is not None and getattr(spec, "model", None):
        return spec.model
    executor = getattr(profile, "executor", None)
    if executor is not None and getattr(executor, "model", None):
        return f"{executor.executor}:{executor.model}"
    return None


# Adapters whose stored input_tokens excluded cache reads before the
# inclusive convention: the Claude Code / Grok Build / Kimi executors and the
# Claude Code harness (`claude-code:<model>`).
_LEGACY_UNCACHED_EXECUTORS = frozenset({"claude-code", "grok-build", "kimi-code"})


def legacy_usage(usage: dict[str, Any], *, executor: Any, model: Any) -> dict[str, Any]:
    """A stored usage dict written before the inclusive convention, made
    inclusive. Those adapters stored only the uncached part in input_tokens,
    so cache reads are added back. Any row whose cache reads exceed its input
    is uncached by construction, whichever adapter wrote it. Without this a
    legacy row's surplus of cache reads would cancel a resumed turn's fresh
    input in sum_usage and the budget would fail open."""
    usage = dict(usage)
    usage["input_convention"] = "inclusive"
    input_tokens = _int_or_none(usage.get("input_tokens"))
    cached = _int_or_none(usage.get("cached_input_tokens"))
    if input_tokens is None or not cached:
        return usage
    uncached_adapter = executor in _LEGACY_UNCACHED_EXECUTORS or (
        isinstance(model, str) and model.startswith("claude-code:")
    )
    if uncached_adapter or cached > input_tokens:
        usage["input_tokens"] = input_tokens + cached
    return usage


def sum_usage(a: Optional[RunUsage], b: Optional[RunUsage]) -> Optional[RunUsage]:
    """Combine usage across turns of the same run (resumed executor turns,
    or any other multi-turn accounting) — sums so each side's true total is
    preserved even when one side is None."""
    if a is None:
        return b
    if b is None:
        return a
    # The 1h split is only known when every side that wrote cache knows it:
    # summing a known split with an unknown one would pass for a full split.
    split_known = all(
        u.cache_write_1h_tokens is not None or not u.cache_write_tokens for u in (a, b)
    )
    # An incomplete per-request breakdown is no breakdown.
    calls = a.calls + b.calls if a.calls is not None and b.calls is not None else None
    return RunUsage(
        requests=a.requests + b.requests,
        input_tokens=_add_optional(a.input_tokens, b.input_tokens),
        output_tokens=_add_optional(a.output_tokens, b.output_tokens),
        cached_input_tokens=_add_optional(a.cached_input_tokens, b.cached_input_tokens),
        cache_write_tokens=_add_optional(a.cache_write_tokens, b.cache_write_tokens),
        cache_write_1h_tokens=(
            _add_optional(a.cache_write_1h_tokens, b.cache_write_1h_tokens) if split_known else None
        ),
        calls=calls,
        calls_truncated=calls is not None and (a.calls_truncated or b.calls_truncated),
        # The later turn's context is the current one.
        context_tokens=b.context_tokens if b.context_tokens is not None else a.context_tokens,
        reasoning_tokens=_add_optional(a.reasoning_tokens, b.reasoning_tokens),
        api_duration_ms=_add_optional(a.api_duration_ms, b.api_duration_ms),
        cost_usd_ticks=_add_optional(a.cost_usd_ticks, b.cost_usd_ticks),
    )


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def inclusive_input(
    uncached: Optional[int], cache_read: Optional[int], cache_write: Optional[int]
) -> Optional[int]:
    """Total prompt tokens from a provider that reports the uncached part
    separately (Anthropic Messages style). None when the uncached part is
    unknown — a cache-only figure is not a total."""
    if uncached is None:
        return None
    return uncached + (cache_read or 0) + (cache_write or 0)


def anthropic_usage_fields(raw: Any) -> dict[str, Optional[int]]:
    """Token fields (RunUsage/CallUsage kwargs, inclusive convention) from an
    Anthropic Messages `usage` object, where `input_tokens` EXCLUDES cache
    reads (`cache_read_input_tokens`) and writes (`cache_creation_input_tokens`,
    split by TTL under `cache_creation.ephemeral_{5m,1h}_input_tokens`)."""
    if not isinstance(raw, dict):
        return {}
    read = _int_or_none(raw.get("cache_read_input_tokens"))
    write = _int_or_none(raw.get("cache_creation_input_tokens"))
    split = raw.get("cache_creation")
    one_hour = None
    if isinstance(split, dict):
        one_hour = _int_or_none(split.get("ephemeral_1h_input_tokens"))
        five_min = _int_or_none(split.get("ephemeral_5m_input_tokens"))
        if write is None and one_hour is not None and five_min is not None:
            write = one_hour + five_min
    return {
        "input_tokens": inclusive_input(_int_or_none(raw.get("input_tokens")), read, write),
        "output_tokens": _int_or_none(raw.get("output_tokens")),
        "cached_input_tokens": read,
        "cache_write_tokens": write,
        "cache_write_1h_tokens": one_hour if write is not None else None,
    }


RunStatus = Literal[
    "running", "succeeded", "failed", "interrupted",
    # Executor-tier states: suspended/failed executor runs are RESUMABLE
    # (workspace + thread survive); abandoned is the only human-terminal state.
    "suspended", "abandoned",
]

# "launch" = POST /runs: an idempotent, provenance-carrying launch
# from an external control plane (issue #33 Phase B). "managed" = a fire
# from an API-owned schedule binding (Phase F), distinct from profile-driven
# "cron" so projections can tell them apart.
RunTrigger = Literal["cron", "http", "http_async", "launch", "managed"]


class RunProvenance(BaseModel):
    """Caller/product provenance persisted with a run BEFORE launch is
    acknowledged. miragen stores and returns these verbatim; it never
    interprets them — product entities stay authoritative in the control
    plane. extra="allow" so product-side fields survive the round trip."""

    model_config = ConfigDict(extra="allow")

    idempotency_key: Optional[str] = None
    environment_id: Optional[str] = None
    environment_revision: Optional[str] = None
    routine_id: Optional[str] = None
    trigger_id: Optional[str] = None
    invocation_id: Optional[str] = None
    requested_by: Optional[str] = None
    edf_api_version: Optional[str] = None


# ── MiraRun execution references (execution-refs/v1) ────────────────────────
#
# The ids MiraRun knows a run or session by, handed to the agent as
# environment so tools inside it (the MiraDesign plugin's hooks) can attribute
# what the agent records — an impediment, a blocker — to its run without the
# agent ever looking the id up. Pointers for analysis, not authentication.
# Only the harness sets these names: MIRARUN_ is a never-passthrough prefix,
# so a profile cannot forward a host value that would spoof another run.

MIRARUN_REF_ENV = {
    "run_id": "MIRARUN_RUN_ID",
    "agent_session_id": "MIRARUN_AGENT_SESSION_ID",
    "lane_id": "MIRARUN_LANE_ID",
    "lane_role": "MIRARUN_LANE_ROLE",
    "lane_slot": "MIRARUN_LANE_SLOT",
}
_REF_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
_REF_RE = re.compile(_REF_PATTERN)
_log = logging.getLogger("miragen.mirarun_refs")


class MiraRunRefs(BaseModel):
    """`mirarun` on a launch or turn request. Declared keys are checked;
    anything else is ignored (a newer MiraRun may send more).

    A malformed pointer never costs a launch: a value that is not a short id
    is dropped (logged without the value) and the request goes ahead with
    the keys that are."""

    model_config = ConfigDict(extra="ignore")

    run_id: Optional[str] = None
    agent_session_id: Optional[str] = None
    lane_id: Optional[str] = None
    lane_role: Optional[str] = None
    lane_slot: Optional[str] = None

    @field_validator("*", mode="before")
    @classmethod
    def _drop_malformed(cls, value: Any, info: Any) -> Any:
        if value is None or (isinstance(value, str) and _REF_RE.match(value)):
            return value
        _log.warning("mirarun ref %s is not a short id; dropped", info.field_name)
        return None

    def present(self) -> dict[str, str]:
        return {k: v for k, v in self.model_dump().items() if v}


def mirarun_env(refs: Any) -> dict[str, str]:
    """The MIRARUN_* environment for ``refs`` (a MiraRunRefs or the dict it
    was persisted as). Re-checked here because the dict may come back from a
    state file or a run record: a value that does not match is dropped, not
    passed on."""
    if isinstance(refs, MiraRunRefs):
        refs = refs.present()
    if not isinstance(refs, dict):
        return {}
    return {env: str(refs[key]) for key, env in MIRARUN_REF_ENV.items()
            if isinstance(refs.get(key), str) and _REF_RE.match(refs[key])}


class RepositoryRevision(BaseModel):
    """A repository the run's workspace plan includes. `commit` stays None
    until workspace preparation resolves the ref (issue #33 Phase D)."""

    name: str
    ref: str
    mount_path: Optional[str] = None
    writable: bool = False
    commit: Optional[str] = None


# ── Structured interventions (issue #33 Phase G) ─────────────────────────────
#
# The executor-emitted question and the human's structured answer. Wire
# models, lenient (extra="allow"): the question file is agent-authored and
# the answer may carry product-side fields miragen stores verbatim.

class InterventionOption(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    label: Optional[str] = None
    description: Optional[str] = None


class InterventionRequest(BaseModel):
    """A structured question that suspended a run (exit_reason
    'intervention'). `intervention_id`/`requested_at` are miragen-assigned;
    everything else comes from the executor's .miragen/intervention.json."""

    model_config = ConfigDict(extra="allow")

    intervention_id: str
    question: str = Field(min_length=1)
    kind: Optional[str] = None  # e.g. 'architecture-decision', 'confirmation'
    options: list[InterventionOption] = Field(default_factory=list)
    evidence: Optional[str] = None
    affected_repositories: Optional[list[str]] = None
    requested_at: str  # ISO-8601 UTC


class InterventionAnswer(BaseModel):
    """The structured answer/resume payload, bound to the pending
    intervention by id. `approval_ref` is the server-side authorization
    hook: recorded immutably in the event stream, never inferred from
    prompt text."""

    model_config = ConfigDict(extra="allow")

    intervention_id: str = Field(min_length=1)
    decision: Optional[str] = Field(default=None, description="Chosen option id, when options were offered.")
    text: Optional[str] = Field(default=None, description="Free-text answer/guidance.")
    approval_ref: Optional[str] = None
    answered_by: Optional[str] = None

    @model_validator(mode="after")
    def validate_has_content(self) -> "InterventionAnswer":
        if self.decision is None and self.text is None:
            raise ValueError("an intervention answer requires at least one of `decision` or `text`")
        return self


class TargetOperationProvenance(BaseModel):
    """Target-operation provenance an event MAY carry under its `target` key
    (issue #33 Phases C/G). Defined now so the envelope contract is stable;
    targets themselves are not required (or provisioned) in v1 — emitters
    arrive with the target adapters."""

    model_config = ConfigDict(extra="allow")

    target_id: str = Field(min_length=1)
    target_name: Optional[str] = None
    operation_class: Literal["inspect", "read", "write", "destructive"]
    credential_grant_ref: Optional[str] = None
    approval_ref: Optional[str] = None


class RunRecord(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _normalise_legacy_usage(cls, data: Any) -> Any:
        # A stored record from before the inclusive token convention
        # (miragen#189): see legacy_usage. Records built in code carry a
        # RunUsage object and pass through untouched.
        if isinstance(data, dict):
            usage = data.get("usage")
            if isinstance(usage, dict) and "input_convention" not in usage:
                data = {**data, "usage": legacy_usage(
                    usage, executor=data.get("executor"), model=data.get("model"))}
        return data

    run_id: str  # uuid4 hex
    agent_name: str
    trigger: RunTrigger
    status: RunStatus
    prompt: str  # truncated to 20_000 chars
    output: Optional[str] = None  # truncated to 100_000 chars
    error: Optional[str] = None
    started_at: datetime
    finished_at: Optional[datetime] = None
    duration_s: Optional[float] = None
    usage: Optional[RunUsage] = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    # Where the last turn's time went, when the harness measures it
    # (miragen/harness/timing.py: started_at, cold, total_ms, spans, summary).
    timings: Optional[dict] = None
    # Why the instance moved to a new session during the last turn (Grok:
    # "context_overflow": it outgrew the model's window), else None. The
    # turn after it starts with only the harness's handoff facts, so a client
    # adds its own recent transcript.
    session_rotated: Optional[str] = None
    use_history: bool = False
    # The named instance this run belongs to (instance model ADR). None =
    # an ephemeral run with no persistent state scope — the default for
    # scheduled fires and stateless HTTP runs, and what every pre-instance
    # record on disk reads back as.
    instance: Optional[str] = None
    # Executor-tier fields (None for model-tier runs). The thread handle lives
    # on the agent-run record, not any job record — resume re-opens the thread
    # bound to this run. exit_reason qualifies non-succeeded terminal states
    # (e.g. 'budget', 'crash', 'abandoned').
    thread_id: Optional[str] = None
    workspace: Optional[str] = None
    exit_reason: Optional[str] = None
    diff_path: Optional[str] = None  # set exactly once, on terminal success
    # None = no sink configured / not applicable; True/False = sink outcome.
    # Advisory only — the diff on disk is the source of truth either way.
    artifact_stored: Optional[bool] = None
    # Execution provenance (issue #33 Phases A/B) — None for runs launched
    # outside POST /runs. snapshot_sha256 is the canonical EDF hash;
    # the full snapshot document lives beside the record (RunStore snapshots).
    executor: Optional[str] = None
    model: Optional[str] = None
    snapshot_sha256: Optional[str] = None
    provenance: Optional[RunProvenance] = None
    repositories: Optional[list[RepositoryRevision]] = None
    # Whole-run outcome classification from the harvested final diff (backend-
    # owned path analysis — never model free-text). None = unknown / no harvest;
    # [] = harvest completed with nothing affected / no categories.
    affected_repositories: Optional[list[str]] = None
    change_categories: Optional[
        list[Literal["documentation", "code", "structural"]]
    ] = None
    # Timing/telemetry intervals (issue #33 Phase E). Formulas:
    #   wall clock  = duration_s = finished_at - started_at (includes blocked)
    #   blocked_s   = Σ (resume time - previous finished_at) across reopens
    #   active_s    = duration_s - blocked_s
    #   setup_s     = Σ per-turn workspace-preparation time
    # resume_count counts reopen transitions. Tool-call summaries come from
    # normalized item events; all stay None where an executor can't report.
    resume_count: int = 0
    blocked_s: Optional[float] = None
    active_s: Optional[float] = None
    setup_s: Optional[float] = None
    tool_call_count: Optional[int] = None
    tool_call_failures: Optional[int] = None
    # The structured question this run is suspended on (exit_reason
    # 'intervention'), cleared when the run is resumed. History lives in the
    # event stream (intervention.requested/answered/superseded).
    pending_intervention: Optional[InterventionRequest] = None
    # Audio files this run's speak calls produced (docs/design/voice.md),
    # annotated post-finish from the run's audio/ directory. None = no voice
    # activity (or a provider that played the audio itself and returned none).
    audio_artifacts: Optional[list[str]] = None


class RunSummary(BaseModel):
    # Everything in RunRecord except prompt/output/tool_calls, plus previews.
    run_id: str
    agent_name: str
    trigger: RunTrigger
    status: RunStatus
    prompt_preview: str  # first 200 chars of prompt
    output_preview: Optional[str] = None  # first 200 chars of output
    error: Optional[str] = None
    started_at: datetime
    finished_at: Optional[datetime] = None
    duration_s: Optional[float] = None
    usage: Optional[RunUsage] = None
    use_history: bool = False
    instance: Optional[str] = None
    snapshot_sha256: Optional[str] = None
    resume_count: int = 0
    # Control-plane correlation (managed schedule provenance, etc.). Omitted
    # fields stay None; extra keys on the stored provenance survive.
    provenance: Optional[RunProvenance] = None

    @classmethod
    def from_record(cls, record: RunRecord) -> RunSummary:
        return cls(
            run_id=record.run_id,
            agent_name=record.agent_name,
            trigger=record.trigger,
            status=record.status,
            prompt_preview=record.prompt[:200],
            output_preview=record.output[:200] if record.output is not None else None,
            error=record.error,
            started_at=record.started_at,
            finished_at=record.finished_at,
            duration_s=record.duration_s,
            usage=record.usage,
            use_history=record.use_history,
            instance=record.instance,
            snapshot_sha256=record.snapshot_sha256,
            resume_count=record.resume_count,
            provenance=record.provenance,
        )


# ── Profile models ───────────────────────────────────────────────────────────
#
# Everything below is authored by hand in agent.yaml, so unknown keys are
# almost always typos (e.g. `aproval_required`). extra="forbid" turns those
# into loud validation errors instead of silently ignored config.

class _ProfileModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── Triggers ────────────────────────────────────────────────────────────────

# Shared by every self-activating trigger: scheduled fires are stateless and
# ephemeral by default; naming an instance opts the trigger into persistent
# state — on the model tier its fires then run with that instance's history
# (docs/design/instance-model.md).
_TRIGGER_INSTANCE_FIELD = Field(
    default=None,
    pattern=INSTANCE_NAME_PATTERN,
    description=(
        "Named instance this trigger's fires belong to. Omitted = each fire "
        "is an ephemeral anonymous instance (stateless, today's behaviour); "
        "named = fires serialize on, and (model tier) converse with, that "
        "instance's persistent state."
    ),
)


class CronTrigger(_ProfileModel):
    type: Literal["cron"]
    schedule: str = Field(
        description=(
            "Standard 5-field cron expression evaluated in UTC, e.g. "
            "'0 9 * * mon-fri' (09:00 UTC Mon–Fri). Prefer weekday names: "
            "numeric day_of_week counts from 0 = Monday, so '1-5' is Tue–Sat."
        ),
        min_length=1,
    )
    default_prompt: Optional[str] = Field(
        default=None,
        description="Prompt injected when the cron fires without an explicit prompt.",
    )
    instance: Optional[str] = _TRIGGER_INSTANCE_FIELD

    @field_validator("schedule")
    @classmethod
    def validate_cron(cls, v: str) -> str:
        try:
            _APCronTrigger.from_crontab(v)
        except ValueError as e:
            raise ValueError(
                f"invalid cron expression '{v}': {e}. "
                "Expected 5 fields (minute hour day month day_of_week), e.g. '0 9 * * mon-fri'."
            )
        return v


class HttpTrigger(_ProfileModel):
    type: Literal["http"]
    header_prompt: Optional[str] = Field(
        default=None,
        description="Text prepended to every incoming POST /run request body.",
    )


class IntervalTrigger(_ProfileModel):
    type: Literal["interval"]
    every_s: int = Field(
        ge=10,
        description="Fire every N seconds. Minimum 10s, guards against accidental hot loops.",
    )
    default_prompt: Optional[str] = Field(
        default=None,
        description="Prompt injected when the interval fires without an explicit prompt.",
    )
    instance: Optional[str] = _TRIGGER_INSTANCE_FIELD


class StartupTrigger(_ProfileModel):
    type: Literal["startup"]
    default_prompt: Optional[str] = Field(
        default=None,
        description="Prompt injected when the startup trigger fires without an explicit prompt.",
    )
    delay_s: int = Field(
        default=0,
        ge=0,
        description="Seconds to wait after container boot before firing.",
    )
    instance: Optional[str] = _TRIGGER_INSTANCE_FIELD


Trigger = Annotated[
    Union[CronTrigger, HttpTrigger, IntervalTrigger, StartupTrigger],
    Field(discriminator="type"),
]


# ── On-complete ──────────────────────────────────────────────────────────────

class OnComplete(_ProfileModel):
    log_to: Optional[str] = Field(
        default=None,
        description="Named storage target registered via @register_handler, e.g. 'miradb'.",
    )
    notify: Optional[str] = Field(
        default=None,
        description="Named notification channel registered via @register_handler, e.g. 'telegram'.",
    )
    post_to: Optional[HttpUrl] = Field(
        default=None,
        description="Webhook URL that receives the run output — escape hatch for any output routing.",
    )
    speak: bool = Field(
        default=False,
        description=(
            "Voice the run output through the profile's `voice:` provider "
            "(docs/design/voice.md). Requires a voice block — enforced at load."
        ),
    )


# ── Voice (docs/design/voice.md) ─────────────────────────────────────────────

class VoiceSpec(_ProfileModel):
    """Speech provider configuration. miragen owns the speak contract: an
    `http` provider is any endpoint implementing miragen's POST schema
    ({"text", "voice", "agent"}) — it owns synthesis AND playback, answering
    202/204 (played it) or an audio/* body (stored as a run artifact). Cloud
    providers synthesize to bytes; the artifact is the deliverable (a
    container has no speaker)."""

    provider: Literal["http", "openai"] = Field(
        default="http",
        description="'http' = self-hosted endpoint speaking miragen's schema; 'openai' = OpenAI TTS.",
    )
    url: Optional[str] = Field(
        default=None,
        description="http provider: the endpoint URL miragen POSTs the speak schema to.",
        min_length=1,
    )
    api_key_env: Optional[str] = Field(
        default=None,
        description=(
            "Env var NAME holding the credential — a bearer token for an http "
            "endpoint (optional), the API key for a cloud provider (default "
            "OPENAI_API_KEY for 'openai'). Value injected at spawn via the "
            "daemon's *_API_KEY forwarding; never in the profile."
        ),
    )
    voice: Optional[str] = Field(
        default=None,
        description="Default voice id, provider-defined (e.g. 'alloy').",
    )
    model: Optional[str] = Field(
        default=None,
        description="Cloud providers only: TTS model override (openai default: gpt-4o-mini-tts).",
    )
    instructions_file: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Renderer guidance (e.g. a TTS engine's supported tags and language "
            "handling), kept in its own file and appended to the agent's system "
            "instructions under 'Speaking aloud' (base tier, every harness). A "
            "relative path resolves against the profile file's directory."
        ),
    )

    @model_validator(mode="after")
    def validate_provider_fields(self) -> "VoiceSpec":
        # Same loud-rejection philosophy as the executor spec: dead config is
        # a false sense of a guardrail.
        if self.provider == "http":
            if not self.url:
                raise ValueError("voice provider 'http' requires `url`")
            if self.model is not None:
                raise ValueError("voice `model` only applies to cloud providers, not 'http'")
        else:
            if self.url is not None:
                raise ValueError(
                    f"voice `url` only applies to the http provider, not '{self.provider}' "
                    "(cloud providers have fixed endpoints)"
                )
        return self


# ── Runtime tool library ─────────────────────────────────────────────────────

class RuntimeToolsSpec(_ProfileModel):
    schedule: bool = Field(
        default=True,
        description=(
            "The scheduling tools (schedule_wakeup / list_schedules / "
            "cancel_schedule). Effective on autonomous/hybrid agents only — "
            "a self-scheduled fire is self-activation, which interactive "
            "mode promises not to do."
        ),
    )


# ── Memory (docs/miragen-memory-agent-architecture-pass.md §17–§18) ─────────

class MemoryScopesSpec(_ProfileModel):
    read: list[str] = Field(
        default_factory=list,
        description="Registered scope ids this agent's retrieval may draw from.",
    )
    propose: list[str] = Field(
        default_factory=list,
        description="Scope ids this agent may propose memories into.",
    )
    default_write: str = Field(
        description="The scope new events/records/working state land in by default.",
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_default_in_propose(self) -> "MemoryScopesSpec":
        if self.default_write not in self.propose:
            raise ValueError(
                "memory.scopes.default_write must be listed in memory.scopes.propose "
                "— a default the agent cannot write to is dead config"
            )
        return self


class MemoryHooksSpec(_ProfileModel):
    mode: Literal["native_required", "boundary_only"] = Field(
        default="boundary_only",
        description=(
            "'boundary_only' injects at miragen's own run boundary (always "
            "available). 'native_required' additionally demands verified "
            "harness lifecycle hooks — an adapter without them is an "
            "explicit integration failure, never a silent wrapper downgrade "
            "(§18.7)."
        ),
    )


class MemoryExtractionSpec(_ProfileModel):
    enabled: bool = Field(
        default=False,
        description=(
            "Enable the bounded extraction worker (`miragen memory-worker`) "
            "for this profile's scopes. The worker authenticates as its own "
            "maintain-capable principal; enabling here only configures it."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description=(
            "Model for extraction/support-checking. Default: the profile's "
            "own spec.model (§17.2: use the main model initially, not an "
            "unvalidated cheaper substitute). Executor-tier profiles must "
            "set it explicitly."
        ),
    )


class MemoryRecallSpec(_ProfileModel):
    enabled: bool = Field(
        default=True,
        description=(
            "Run the optional recall lane at the boundary: bounded hybrid "
            "search + a zero-or-more relevance selection (one model call on "
            "cache misses). Requires a resolvable model; without one the "
            "lane reports itself unconfigured rather than degrading. Bridge "
            "backend: false means no recalled memories are injected, at session "
            "start or with each prompt (the working state, the memory guide and "
            "the memory tools remain; turns are still captured)."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description="Selector model; default extraction.model, then spec.model.",
    )
    max_candidates: int = Field(default=20, ge=1, le=50)
    max_selected: int = Field(default=8, ge=1, le=20)
    max_optional_chars: int = Field(
        default=8000, ge=500,
        description="Budget for the optional section (~2000 tokens; §17.7).",
    )


class MemoryGuidanceSpec(_ProfileModel):
    required: bool = Field(
        default=True,
        description="Supply the versioned memory-use core guide in every prepared context (§18.8).",
    )


class MemorySpec(_ProfileModel):
    """Central memory service binding. Presence enables the memory
    lifecycle: working-state restore + guidance injection at the run
    boundary, durable event capture, and the agent memory tools."""

    backend: Literal["loimi", "ephemeral", "bridge"] = Field(
        default="loimi",
        description=(
            "'loimi' (or any implementation of the memory backend protocol "
            "at endpoint_env) — durable, production. 'ephemeral' — the "
            "built-in in-process backend: full lifecycle, ZERO durability "
            "(state dies with the process); dev/demo only. 'bridge' — take "
            "part in a hosted miragend session plane (endpoint_env = its URL, "
            "credential_env = its bearer) like an external harness session: "
            "the plane owns the Loimi principal, scopes and recall selector; "
            "memory tools come from its MCP (an MCP capability with "
            "bridge_session: true)."
        ),
    )
    project: Optional[str] = Field(
        default=None,
        max_length=512,
        description=(
            "bridge backend: the project this agent's sessions belong to (a "
            "repository remote such as 'github.com/ieepirzy/mira', or a name)."
        ),
    )
    endpoint_env: str = Field(
        default="LOIMI_MEMORY_URL",
        description="Env var NAME holding the memory service base URL.",
    )
    credential_env: str = Field(
        default="LOIMI_MEMORY_TOKEN",
        description="Env var NAME holding this agent's minted principal token — never the value.",
    )
    scopes: Optional[MemoryScopesSpec] = None
    hooks: MemoryHooksSpec = Field(default_factory=MemoryHooksSpec)
    guidance: MemoryGuidanceSpec = Field(default_factory=MemoryGuidanceSpec)
    extraction: MemoryExtractionSpec = Field(default_factory=MemoryExtractionSpec)
    recall: MemoryRecallSpec = Field(default_factory=MemoryRecallSpec)

    @model_validator(mode="after")
    def _backend_fields(self) -> "MemorySpec":
        if self.backend == "bridge":
            if self.scopes is not None:
                raise ValueError("memory backend 'bridge': the session plane owns scopes; "
                                 "remove `scopes`")
            if not self.project:
                raise ValueError("memory backend 'bridge' needs `project`")
        elif self.scopes is None:
            raise ValueError(f"memory backend '{self.backend}' needs `scopes`")
        elif self.project is not None:
            raise ValueError("`project` applies to the bridge backend only")
        return self


# ── PydanticAI spec (their layer) ───────────────────────────────────────────

class ModelSettings(_ProfileModel):
    max_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)


# ── Claude Code harness posture (docs/design/harnesses.md, "Engineer posture") ──

# Environment names a profile may never pass through to a harness child.
# Prefixes: credentials that outrank the subscription token or switch
# provider (ANTHROPIC_*, CLAUDE_*; a superset of miragen/memory/claude_code.py's
# SCRUBBED_ENV, which models.py cannot import without a cycle; a test pins
# the two), miragen's own secrets and switches (MIRAGEN_*), the run identity
# the harness sets from a launch's refs (MIRARUN_*, execution-refs/v1), anything that
# reconfigures git, gh or TLS trust (GIT_* can add a credential helper for
# any host, GIT_ASKPASS; GH_*; SSL_*), and the dynamic loader (LD_*).
# Suffixes: secrets by naming convention. Passthrough is for non-secret
# plugin configuration; plugin credentials belong in the deployment-written
# <CLAUDE_CONFIG_DIR>/settings.json or a file the plugin reads.
_NEVER_PASSTHROUGH_PREFIXES = ("ANTHROPIC_", "CLAUDE_", "MIRAGEN_", "MIRARUN_", "GIT_", "GH_",
                               "SSL_", "LD_")
_NEVER_PASSTHROUGH_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIALS")
_NEVER_PASSTHROUGH = frozenset({
    # Set by the harness itself, or able to run code in every child.
    "HOME", "PATH", "NODE_OPTIONS", "PYTHONPATH", "PYTHONSTARTUP",
    # The MiraDesign plugin's actor name: per instance, set by the harness.
    "MIRADESIGN_AGENT",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "ALL_PROXY", "all_proxy", "NODE_EXTRA_CA_CERTS", "BASH_ENV", "ENV",
})


def passthrough_refused(name: str) -> bool:
    upper = name.upper()
    return (name in _NEVER_PASSTHROUGH or upper.startswith(_NEVER_PASSTHROUGH_PREFIXES)
            or upper.endswith(_NEVER_PASSTHROUGH_SUFFIXES))


# A worktree / shared-clone directory name: no path separators, no leading
# dot (so never '.', '..' or a hidden name), never empty.
_DIR_NAME_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,99}$"


class EngineerRepository(_ProfileModel):
    url: str = Field(
        min_length=1,
        description=(
            "Clone URL, normally through the GitHub broker "
            "(https://<broker>/<owner>/<repo>.git); https://github.com/… URLs are "
            "rewritten to the broker when `git_broker` is set. Never carries "
            "credentials (the broker credential comes from a credential helper)."
        ),
    )
    name: Optional[str] = Field(
        default=None,
        pattern=_DIR_NAME_PATTERN,
        description="Directory name of the worktree (default: the URL's last path segment).",
    )

    @field_validator("url")
    @classmethod
    def _no_credentials_in_url(cls, url: str) -> str:
        from urllib.parse import urlsplit

        parts = urlsplit(url)
        if parts.scheme not in ("https", "file"):
            raise ValueError("repository urls are https:// (through the broker) or file://")
        if parts.username or parts.password:
            raise ValueError("repository urls must not carry credentials")
        if parts.query or parts.fragment:
            raise ValueError("repository urls carry no query or fragment")
        return url

    @property
    def dir_name(self) -> str:
        if self.name:
            return self.name
        from urllib.parse import unquote, urlsplit

        last = unquote(urlsplit(self.url).path).rstrip("/").rsplit("/", 1)[-1]
        return last.removesuffix(".git")

    @model_validator(mode="after")
    def _dir_name_is_safe(self) -> "EngineerRepository":
        # The derived name becomes a directory under the instance's workdir
        # (and the shared clone's name): '..', '.' or '' would point the
        # worktree, and its cleanup, at a parent directory.
        if not re.fullmatch(_DIR_NAME_PATTERN, self.dir_name):
            raise ValueError(
                f"repository url {self.url!r} gives the directory name {self.dir_name!r}, "
                "which is not a plain name; set `name`")
        return self


class GitBrokerSpec(_ProfileModel):
    host: str = Field(
        pattern=r"^[A-Za-z0-9.-]+(:\d{1,5})?$",
        description="The GitHub broker's host[:port] (mirarun ADR-041 §7); GH_HOST for gh.",
    )
    credential_file: str = Field(
        min_length=1,
        description=(
            "File holding the broker credential (v1: one per container, a mounted "
            "secret). Read at call time by the git credential helper and at process "
            "start for GH_ENTERPRISE_TOKEN; never written into a repository's config."
        ),
    )
    ca_bundle: Optional[str] = Field(
        default=None,
        description=(
            "CA bundle trusting the broker (GIT_SSL_CAINFO and SSL_CERT_FILE). Must be "
            "a COMBINED bundle (system roots + broker CA): SSL_CERT_FILE replaces the "
            "system roots for Python and Go tools. Leave unset when the broker's CA "
            "is already in the image's trust store."
        ),
    )
    commit_name: Optional[str] = Field(default=None, min_length=1,
                                       description="git user.name (default: the agent name).")
    commit_email: Optional[str] = Field(
        default=None, min_length=3,
        description="git user.email (default: <agent>@agents.miragen.invalid).")


class AskHumanMiraDesignSpec(_ProfileModel):
    url: HttpUrl = Field(description="MiraDesign base URL (its MCP endpoint is <url>/mcp/).")
    project: str = Field(min_length=1, description=(
        "MiraDesign project key: new question threads and bare work item numbers resolve here."))
    token_env: Optional[str] = Field(
        default=None, pattern=r"^[A-Z_][A-Z0-9_]*$",
        description=("Container env var holding a MiraDesign MCP bearer (a MIRADESIGN_MCP_TOKENS "
                     "entry). miragen reads it from its own environment and does not pass it "
                     "to the claude child, but the child runs as the same uid and can read "
                     "miragen's /proc/<pid>/environ: treat it as visible to the agent."))
    token_file: Optional[str] = Field(
        default=None, min_length=1,
        description="File holding a MiraDesign MCP bearer (a MIRADESIGN_MCP_TOKENS entry).")
    to: list[str] = Field(
        default_factory=lambda: ["ilari"], min_length=1,
        description="Handles (or actor keys) a question is directed at.")

    @model_validator(mode="after")
    def _one_token_source(self) -> "AskHumanMiraDesignSpec":
        if (self.token_env is None) == (self.token_file is None):
            raise ValueError("ask_human needs exactly one of token_env / token_file")
        return self


class HarnessSpec(_ProfileModel):
    posture: Literal["locked", "engineer"] = Field(
        default="locked",
        description=(
            "'locked' (default): the gateway-only Claude Code session — no built-in "
            "tools, settings, plugins or skills (except the profile's pinned spec.skills, "
            "read through the Skill tool). 'engineer': an unattended software "
            "engineer (mirarun ADR-041 §4) — built-in tools with bypassPermissions "
            "(the container is the boundary), user settings (not the repository's) and plugins, a "
            "git worktree per instance, broker-wired git/gh, subagent depth limit, "
            "and the ask_human gateway tool."
        ),
    )
    subagent_depth: int = Field(
        default=1, ge=0, le=5,
        description=(
            "engineer: how deep Agent/Task subagents may nest (0 = no subagents, "
            "1 = the session's own subagents may not spawn more)."
        ),
    )
    subagent_model: Literal["inherit", "pin"] = Field(
        default="inherit",
        # Serialized profiles leave out the default, as for agent_type: a v4
        # runtime (extra=forbid) rejects the key, so dumping "inherit" would
        # crash-loop every re-submitted harness profile on a v4 image. "pin"
        # is kept and implies contract 5 (inferred_contract).
        exclude_if=lambda v: v == "inherit",
        description=(
            "engineer: which model subagents run. 'inherit' (default) sets nothing and "
            "leaves it to Claude Code (subagents follow the session's model unless an "
            "agent definition or an Agent call names its own). 'pin' sets "
            "CLAUDE_CODE_SUBAGENT_MODEL to spec.model's id plus "
            "CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1, so every subagent runs the session's "
            "model whatever an Agent call or agent definition asks for."
        ),
    )
    plugin_dirs: list[str] = Field(
        default_factory=list,
        description=(
            "engineer: local plugin directories loaded into every session (in "
            "addition to plugins enabled in <CLAUDE_CONFIG_DIR>/settings.json)."
        ),
    )
    env_passthrough: list[str] = Field(
        default_factory=list,
        description=(
            "engineer: container env var NAMES passed to the claude process (and so "
            "to plugin hooks and MCP servers), for non-secret configuration such as "
            "MIRADESIGN_URL. Never overrides a variable the harness sets. Refused: "
            "ANTHROPIC_*, CLAUDE_*, MIRAGEN_*, GIT_*, GH_*, SSL_*, LD_*, *_API_KEY, "
            "*_KEY, *_TOKEN, *_SECRET, *_PASSWORD, *_CREDENTIALS, NODE_OPTIONS, "
            "NODE_EXTRA_CA_CERTS, BASH_ENV, proxies."
        ),
    )
    repositories: list[EngineerRepository] = Field(
        default_factory=list,
        description=(
            "engineer: the lane's repositories. One shared bare clone each under "
            "<claude_home>/repos/, and one detached worktree per instance at the "
            "default branch."
        ),
    )
    git_broker: Optional[GitBrokerSpec] = Field(
        default=None, description="engineer: git/gh reach GitHub only through this broker.")
    miradesign_agent_per_instance: bool = Field(
        default=True,
        description=(
            "engineer: set MIRADESIGN_AGENT=<instance name> in each instance's claude "
            "process, so the MiraDesign plugin registers the session as the durable "
            "actor agent:claude-code/<instance> (MiraRun maps lane instances by it). "
            "false = the plugin's default per-session actor. Not for one-off runs."
        ),
    )
    ask_human: Optional[AskHumanMiraDesignSpec] = Field(
        default=None,
        description=(
            "engineer: grants the `ask_human` gateway tool, which files a MiraDesign "
            "question and returns at once (the answer arrives as a later turn)."
        ),
    )

    turn_timeout_s: Optional[int] = Field(
        default=None, ge=60, le=86400,
        # Left out of serialized profiles when unset, like subagent_model's
        # default: a v7 runtime (extra=forbid) rejects the key. Set, it
        # implies contract 8 (inferred_contract).
        exclude_if=lambda v: v is None,
        description=(
            "Any posture: this agent's turn timeout in seconds. Unset uses the "
            "deployment-wide MIRAGEN_CLAUDE_TURN_TIMEOUT_S (default 600). Still "
            "raised to outlast gated tool calls when approvals are required."
        ),
    )

    @field_validator("env_passthrough")
    @classmethod
    def _passthrough_allowed(cls, names: list[str]) -> list[str]:
        for name in names:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"env_passthrough: '{name}' is not an environment variable name")
            if passthrough_refused(name):
                raise ValueError(
                    f"env_passthrough: '{name}' may not be passed to the harness: secrets, "
                    "provider/billing switches and git/gh/TLS/loader configuration are refused "
                    "(plugin credentials go in <CLAUDE_CONFIG_DIR>/settings.json)")
        return names

    @model_validator(mode="after")
    def _engineer_fields_need_engineer(self) -> "HarnessSpec":
        if self.posture == "engineer":
            names = [r.dir_name for r in self.repositories]
            if len(set(names)) != len(names):
                raise ValueError("repositories: two entries share a directory name; set `name`")
            return self
        # By value, not by presence: a serialized locked block carries every
        # default and must validate again (EDF resolved_profile round trips).
        dead = [name for name, value in (
            ("plugin_dirs", self.plugin_dirs), ("env_passthrough", self.env_passthrough),
            ("repositories", self.repositories), ("git_broker", self.git_broker),
            ("ask_human", self.ask_human), ("subagent_depth", self.subagent_depth != 1),
            ("subagent_model", self.subagent_model != "inherit"),
            ("miradesign_agent_per_instance", not self.miradesign_agent_per_instance),
        ) if value]
        if dead:
            raise ValueError(f"harness fields {dead} only apply to posture: engineer")
        return self


class PinnedSkill(_ProfileModel):
    """One catalog skill MiraRun pinned into this profile (`spec.skills`,
    contract v7, miragen/skills.py). The content is the skill's SKILL.md;
    the digest is checked here, so a profile cannot carry text other than
    what was pinned."""

    source: str = Field(min_length=1, max_length=128, description="Catalog source key.")
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$", description="The skill's name.")
    revision: Optional[str] = Field(default=None, description="The source's revision.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="sha256 of `content`.")
    description: str = Field(min_length=1, description="When the skill applies.")
    content: str = Field(min_length=1, max_length=256 * 1024, description="SKILL.md text.")

    @model_validator(mode="after")
    def content_matches(self) -> "PinnedSkill":
        from miragen.skills import content_sha256, skill_text_problem

        if content_sha256(self.content) != self.sha256:
            raise ValueError(f"spec.skills: '{self.name}' does not match its sha256")
        problem = skill_text_problem(self.name, self.description, self.content)
        if problem is not None:
            raise ValueError(f"spec.skills: {problem}")
        return self


class AgentSpec(_ProfileModel):
    model: str = Field(
        description="Any pydantic-ai model string, e.g. 'anthropic:claude-sonnet-4-6'.",
        min_length=1,
    )
    instructions: Optional[str] = Field(
        default=None,
        description="System prompt; supports YAML block scalar (|). Or use instructions_file.",
        min_length=1,
    )
    instructions_file: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "System prompt read from a file (e.g. an identity markdown file kept "
            "under version control). Resolved by the profile loader, relative to "
            "the profile file; exclusive with `instructions`."
        ),
    )
    model_settings: Optional[ModelSettings] = None
    capabilities: Optional[list[str | dict]] = Field(
        default=None,
        description=(
            "Capability list. Strings for no-config capabilities ('WebSearch'), "
            "single-key dicts for configured ones ({'Thinking': {'effort': 'low'}})."
        ),
    )
    max_steps: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maps to UsageLimits(request_limit=N) — caps model round-trips per run.",
    )
    skills: Optional[list[PinnedSkill]] = Field(
        default=None,
        # Declaring the field implies profile contract v7 (older runtimes
        # reject the key); an absent field never reaches a dump.
        exclude_if=lambda v: v is None,
        max_length=32,
        description=(
            "Catalog skills MiraRun pinned into this profile (miragen/skills.py): "
            "claude-code loads them as Claude Code skills, pydantic-ai gets their "
            "descriptions and a read_skill tool. Implies profile contract v7."
        ),
    )
    harness: Optional[HarnessSpec] = Field(
        default=None,
        # Declaring the block implies profile contract v4 (older runtimes
        # reject the key); serialization drops an absent block so a profile
        # without one dumps back to its original contract.
        exclude_if=lambda v: v is None,
        description=(
            "Harness configuration (claude-code: models only): the session posture. "
            "Declaring the block implies profile contract v4."
        ),
    )

    @model_validator(mode="after")
    def unique_skill_names(self) -> "AgentSpec":
        names = [skill.name for skill in self.skills or []]
        if len(names) != len(set(names)):
            raise ValueError("spec.skills names a skill twice")
        return self

    @model_validator(mode="after")
    def one_instructions_source(self) -> "AgentSpec":
        if self.instructions is None and self.instructions_file is None:
            raise ValueError("spec needs `instructions` or `instructions_file`")
        if self.instructions is not None and self.instructions_file is not None:
            raise ValueError("set `instructions` or `instructions_file`, not both")
        return self


# ── Budgets ──────────────────────────────────────────────────────────────────

class Limits(_ProfileModel):
    tokens_per_run: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Per-run token cap. Executors and the in-flight reserve count budget_tokens: "
            "uncached input + output 1:1, cache reads and writes weighted by the model's "
            "rates from the configured rates source (without one: cache reads left out, "
            "writes 1:1); the model tier also hands it to PydanticAI as "
            "UsageLimits.total_tokens_limit, whose total counts cache reads in full."
        ),
    )
    tokens_per_day: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Rolling UTC-day token cap across this agent's run records, enforced by miragen. "
            "Counts budget_tokens: uncached input + output 1:1, cache reads and writes "
            "weighted by the model's rates from the configured rates source (without "
            "one: cache reads left out, writes 1:1)."
        ),
    )
    on_exceeded: Literal["skip", "notify"] = Field(
        default="skip",
        description="What a blocked cron/interval/startup run does when tokens_per_day is exceeded.",
    )
    max_concurrent_runs: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Container-wide cap on concurrently running turns across all "
            "instances (instance model ADR). Overflow answers 429; scheduled "
            "fires skip. Default 4; the MIRAGEN_MAX_CONCURRENT env var "
            "overrides per deployment."
        ),
    )

    @model_validator(mode="after")
    def validate_at_least_one_cap(self) -> Limits:
        if (
            self.tokens_per_run is None
            and self.tokens_per_day is None
            and self.max_concurrent_runs is None
        ):
            raise ValueError(
                "limits block requires at least one of tokens_per_run, tokens_per_day "
                "or max_concurrent_runs (an empty limits: {} block is dead config)"
            )
        return self


# ── Executor spec (second backend tier) ─────────────────────────────────────
#
# Self-harnessed executors (Codex first) own their own agent loop; the
# contract inverts from messages-in/completions-out to workspace-in /
# diff-and-events-out. This is a SECOND TIER next to AgentSpec, not another
# model backend inside it: profiles declare exactly one of `spec` / `executor`.

class ExecutorMCPServer(_ProfileModel):
    name: str = Field(
        description="Server name as it appears in the executor's MCP config, e.g. 'loimi'.",
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
    )
    url: str = Field(
        description="Streamable-HTTP MCP endpoint URL.",
        min_length=1,
    )
    bearer_token_env: Optional[str] = Field(
        default=None,
        description=(
            "Name of the env var holding this agent's bearer token for the server. "
            "Per-agent Origo confidential-client credentials are supplied to the "
            "container at spawn (env or mounted secret) and referenced here by NAME — "
            "the token value never enters the profile."
        ),
    )


class ArtifactSinkSpec(_ProfileModel):
    """Publication backend configuration (reviewed graduation only).

    Names the external document/provenance store used by
    ``POST /runs/{id}/publications`` after human review. It is **not**
    auto-invoked on executor success — miragen keeps the harvested diff as
    the local source of truth until an orchestrator explicitly publishes.

    Backend-agnostic: ``kind`` selects the implementation (first: Loimi's
    plain REST v0 API — this is a backend process publishing on an
    orchestrator's behalf, not an LLM agent making a tool call, so MCP does
    not apply here). miragen does not hard-code product flows beyond the
    registered backends; new kinds plug in without changing the HTTP
    contract.
    """

    kind: Literal["loimi"] = Field(
        default="loimi",
        description=(
            "Publication backend implementation. 'loimi' speaks "
            "POST /v0/runs, POST /v0/artifacts, PATCH /v0/runs/{id} against "
            "Loimi's plain REST v0 API. Additional kinds may be added "
            "without changing the /publications contract."
        ),
    )
    url: str = Field(
        description="Base URL of the publication backend's REST API (e.g. Loimi's LOIMI_API_URL).",
        min_length=1,
    )
    bearer_token_env: Optional[str] = Field(
        default=None,
        description="Env var NAME holding the bearer token; value injected at spawn, never in the profile.",
    )
    document_kind: str = Field(
        default="executor_diff",
        description="`kind` stamped on stored artifacts (backend-specific; Loimi store_put_artifact).",
    )


# ── Leash (host-imposed action gate, issue #38) ──────────────────────────────

# Operation classes a leash may gate — the signals reliably recoverable from a
# backend's approval request: a file write, a shell command, or network
# egress. Open-ended shell danger (rm -rf, curl | sh) is caught by
# deny_commands, not a class.
GateClass = Literal["write", "command", "network"]


class LeashSpec(_ProfileModel):
    """Opt-in host-imposed action gate. When present, miragen answers the
    executor's per-action approval requests itself: safe actions are accepted
    instantly (no stall), gated ones are blocked (they never run) and escalate
    into a Phase-G intervention for human review. Absent = today's behaviour
    (no gating). The gate lives entirely in miragen — it costs the agent no
    context. Deterministic and ~free; an optional classifier (later) handles
    only the ambiguous shell residue."""

    gate: Optional[list[GateClass]] = Field(
        default=None,
        description=(
            "Operation classes to gate. None = default by agent mode: autonomous "
            "gets a long leash (['network'] only — plus deny_commands); hybrid a "
            "short one (['write','command','network'] — every escaping action)."
        ),
    )
    deny_commands: list[str] = Field(
        default_factory=list,
        description=(
            "Regex patterns matched against a command string; a match is gated "
            "regardless of class — the free-form-shell backstop (e.g. 'rm\\\\s+-rf', "
            "'curl.*\\\\|\\\\s*sh')."
        ),
    )

    @field_validator("deny_commands")
    @classmethod
    def validate_patterns(cls, v: list[str]) -> list[str]:
        import re
        for pattern in v:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"invalid deny_commands regex {pattern!r}: {e}")
        return v

    def gated_classes(self, mode: str) -> set[str]:
        if self.gate is not None:
            return set(self.gate)
        return {"network"} if mode == "autonomous" else {"write", "command", "network"}


# grok-build fields that only the headless transport wires (argv flags or
# the hermetic GROK_HOME it launches against). "Set" = not the default.
_GROK_HEADLESS_ONLY_FIELDS = (
    "grok_hermetic",
    "grok_tools",
    "grok_disallowed_tools",
    "grok_permission_mode",
    "grok_allow",
    "grok_deny",
    "grok_max_turns",
)
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _grok_field_set(spec: "ExecutorSpec", name: str) -> bool:
    value = getattr(spec, name)
    return bool(value) if isinstance(value, (bool, list)) else value is not None


class ExecutorSpec(_ProfileModel):
    executor: Literal["codex", "claude-code", "spawn", "kimi-code", "grok-build"] = Field(
        description=(
            "Executor backend. 'codex' (openai-codex), 'claude-code' "
            "(claude-agent-sdk), 'kimi-code' (kimi-agent-sdk), 'grok-build' "
            "(Grok Build CLI headless), or 'spawn' (argv-template fallback). "
            "The contract is executor-agnostic."
        ),
    )
    instructions: str = Field(
        description="Task framing prepended to the first prompt of every job.",
        min_length=1,
    )
    model: Optional[str] = Field(
        default=None,
        description="Executor-side model override (e.g. a codex model name); executor default when None.",
    )
    sandbox_mode: Literal["read-only", "workspace-write", "danger-full-access"] = Field(
        default="workspace-write",
        description="Codex sandbox mode, passed per turn. The container itself is the outer sandbox.",
    )
    approval_policy: Literal["untrusted", "on-failure", "on-request", "never"] = Field(
        default="never",
        description=(
            "MUST be effective for unattended runs — an executor waiting on interactive "
            "approval stalls the job. Default 'never' (the container + sandbox_mode are the guard)."
        ),
    )
    network_access: bool = Field(
        default=False,
        description="Allow network access inside the executor sandbox (workspace-write mode).",
    )
    web_search: bool = Field(default=False)
    reasoning_effort: Optional[Literal["minimal", "low", "medium", "high"]] = None
    workspace_root: str = Field(
        default="/agent/workspaces",
        description=(
            "Parent directory for per-run workspaces. Workspace lifetime != container "
            "lifetime: mount a persistent volume here so suspended/failed runs stay resumable."
        ),
    )
    codex_home: str = Field(
        default="/agent/codex-home",
        description=(
            "CODEX_HOME for the codex executor (maps to the CODEX_HOME env var "
            "the App Server / openai-codex SDK inherit — not a CodexConfig field). "
            "auth.json must be volume-mounted here (ephemeral containers fail auth "
            "on spawn otherwise); miragen writes config.toml (MCP servers) into it "
            "at startup. See docs/design/codex-auth.md."
        ),
    )
    kimi_home: Optional[str] = Field(
        default=None,
        description=(
            "kimi-code only: KIMI_CODE_HOME for OAuth/config/sessions (default "
            "/agent/kimi-home when executor is kimi-code). Mount a shared volume "
            "populated once via `miragen kimi-login`. See docs/design/subscription-homes.md."
        ),
    )
    grok_home: Optional[str] = Field(
        default=None,
        description=(
            "grok-build only: GROK_HOME for OAuth/config/sessions (default "
            "/agent/grok-home when executor is grok-build). Mount a shared volume "
            "populated once via `miragen grok-login`. See "
            "docs/design/subscription-homes.md."
        ),
    )
    grok_transport: Optional[Literal["headless", "acp"]] = Field(
        default=None,
        description=(
            "grok-build only: 'headless' (default, streaming-json one-shot) or "
            "'acp' (grok agent stdio — required for host leash and preferred for "
            "MCP injection). See packages/grok-build-client."
        ),
    )
    mcp_servers: Optional[list[ExecutorMCPServer]] = Field(
        default=None,
        description="MCP servers injected into the executor's config at startup (e.g. Loimi via Origo).",
    )
    grok_auth: Optional[Literal["auto", "subscription"]] = Field(
        default=None,
        description=(
            "grok-build only (default 'auto' on grok-build). 'auto' keeps "
            "grok's own precedence: the GROK_HOME subscription session wins, "
            "XAI_API_KEY is the silent metered fallback when no session is "
            "active. 'subscription' removes XAI_API_KEY / GROK_CODE_XAI_API_KEY "
            "from the grok process env on every transport, so an expired or "
            "missing login fails the turn instead of billing the API key."
        ),
    )
    grok_hermetic: bool = Field(
        default=False,
        description=(
            "grok-build headless only. miragen owns GROK_HOME's config.toml "
            "and requirements.toml and rewrites both atomically at every "
            "start: Claude/Cursor/Codex compat discovery, subagents, memory, "
            "managed MCPs, remote managed config, the shared leader and trace "
            "upload are off; the ONLY MCP servers are this spec's "
            "`mcp_servers` (headers reference `${bearer_token_env}`, never "
            "the value), pinned by a requirements.toml URL allowlist that "
            "also blocks project `.grok/config.toml` / `.mcp.json` servers; "
            "only managed hooks run. The grok process gets an empty HOME "
            "(so ~/.claude plugins, ~/.agents skills and ~/.claude.json are "
            "invisible) and no GROK_* env except GROK_HOME. Auth files in "
            "GROK_HOME are never touched. The home must be dedicated to this "
            "agent: prepare() refuses a home another agent owns. See "
            "docs/design/kimi-and-grok-executors.md."
        ),
    )
    grok_tools: Optional[list[str]] = Field(
        default=None,
        min_length=1,
        description=(
            "grok-build headless only: built-in tool allowlist (`--tools`), "
            "e.g. ['search_tool', 'use_tool'] for MCP-only. None = grok's "
            "default toolset."
        ),
    )
    grok_disallowed_tools: Optional[list[str]] = Field(
        default=None,
        min_length=1,
        description=(
            "grok-build headless only: tools removed (`--disallowed-tools`); "
            "'Agent' blocks every subagent. Wins over grok_tools."
        ),
    )
    grok_permission_mode: Optional[
        Literal["default", "acceptEdits", "auto", "dontAsk", "bypassPermissions", "plan"]
    ] = Field(
        default=None,
        description=(
            "grok-build headless only: `--permission-mode`. When set it "
            "replaces the implicit `--always-approve` derived from "
            "approval_policy='never'. 'dontAsk' denies everything not "
            "pre-approved by grok_allow — but grok still auto-approves its "
            "read-only tools (read_file, grep, list_dir, web_search, skills) "
            "in every mode, so pair it with grok_tools and grok_deny."
        ),
    )
    grok_allow: list[str] = Field(
        default_factory=list,
        description=(
            "grok-build headless only: repeated `--allow` rules, e.g. "
            "'MCPTool(loimi__store_search)'."
        ),
    )
    grok_deny: list[str] = Field(
        default_factory=list,
        description=(
            "grok-build headless only: repeated `--deny` rules, e.g. 'Bash', "
            "'Read', 'MCPTool(loimi__*_delete)'. Deny wins over allow."
        ),
    )
    grok_max_turns: Optional[int] = Field(
        default=None,
        gt=0,
        description="grok-build headless only: `--max-turns` cap on agentic turns per job turn.",
    )
    turn_timeout_s: Optional[int] = Field(
        default=1800,
        gt=0,
        description=(
            "Wall-clock cap on a single executor turn, enforced by miragen "
            "independent of the backend (asyncio timeout around the whole turn). "
            "On expiry the run suspends (exit_reason='timeout') — resumable, no "
            "harvest. None disables the cap. The token budget is a spend limit, "
            "not a clock; this is the clock."
        ),
    )
    command: Optional[list[str]] = Field(
        default=None,
        description=(
            "spawn backend only: argv template run inside the workspace. "
            "'{workspace}' and '{prompt}' are substituted per element; if no "
            "element contains '{prompt}', the prompt is written to stdin."
        ),
    )
    artifact_sink: Optional[ArtifactSinkSpec] = Field(
        default=None,
        description=(
            "Publication backend for POST /runs/{id}/publications (reviewed "
            "graduation). Not auto-called on success — the harvested diff stays "
            "local until an orchestrator explicitly publishes. Required for the "
            "reviewed-publication/v1 capability to be usable."
        ),
    )
    leash: Optional[LeashSpec] = Field(
        default=None,
        description=(
            "Opt-in host-imposed action gate (issue #38). Absent = no gating "
            "(today's behaviour). Present = miragen answers the executor's "
            "per-action approval requests, blocking gated operations and "
            "escalating them into a human intervention."
        ),
    )

    @model_validator(mode="after")
    def validate_backend_fields(self) -> "ExecutorSpec":
        # Same loud-rejection philosophy as the model-tier/executor-tier field
        # split: dead config is a false sense of a guardrail.
        if self.executor == "spawn":
            if not self.command:
                raise ValueError("spawn executor requires `command` (argv template)")
            if self.mcp_servers:
                raise ValueError(
                    "spawn executor cannot inject `mcp_servers` — a spawned CLI "
                    "reads its own config; configure its MCP access there"
                )
        elif self.command is not None:
            raise ValueError(f"`command` only applies to the spawn executor, not '{self.executor}'")

        if self.executor == "kimi-code":
            if self.kimi_home is None:
                self.kimi_home = "/agent/kimi-home"
        elif self.kimi_home is not None:
            raise ValueError(f"`kimi_home` only applies to the kimi-code executor, not '{self.executor}'")

        if self.executor == "grok-build":
            if self.grok_home is None:
                self.grok_home = "/agent/grok-home"
            if self.grok_transport is None:
                self.grok_transport = "headless"
            if self.leash is not None and self.grok_transport == "headless":
                raise ValueError(
                    "grok-build host leash requires grok_transport: acp "
                    "(headless has no pre-tool approval seam)"
                )
            if self.grok_auth is None:
                self.grok_auth = "auto"
            if self.mcp_servers and self.grok_transport == "headless" and not self.grok_hermetic:
                # Same dead-config rule as leash+headless: plain headless has
                # no injection seam, so declared servers would silently never
                # reach the agent. grok_hermetic IS the seam (it writes them
                # into GROK_HOME/config.toml).
                raise ValueError(
                    "grok-build `mcp_servers` with grok_transport: headless requires "
                    "grok_hermetic: true (miragen then owns GROK_HOME/config.toml); "
                    "otherwise use grok_transport: acp"
                )
            if self.grok_transport != "headless":
                for field_name in _GROK_HEADLESS_ONLY_FIELDS:
                    if _grok_field_set(self, field_name):
                        raise ValueError(
                            f"`{field_name}` requires grok_transport: headless "
                            f"(not wired for '{self.grok_transport}')"
                        )
            if self.grok_hermetic:
                for server in self.mcp_servers or []:
                    env = server.bearer_token_env
                    if env is not None and not _ENV_NAME_RE.fullmatch(env):
                        raise ValueError(
                            f"grok_hermetic: mcp_servers[{server.name}].bearer_token_env "
                            f"{env!r} is not a plain env var name (it is written as "
                            "a ${...} reference into config.toml)"
                        )
                    if "${" in server.url:
                        raise ValueError(
                            f"grok_hermetic: mcp_servers[{server.name}].url must be literal "
                            "(grok would expand ${...} in it; the URL allowlist needs "
                            "the exact value)"
                        )
            if self.web_search and self.grok_tools is not None and not (
                {"web_search", "web_fetch"} & set(self.grok_tools)
            ):
                raise ValueError(
                    "grok-build web_search: true is dead config with a grok_tools "
                    "allowlist that lists neither web_search nor web_fetch"
                )
        else:
            if self.grok_home is not None:
                raise ValueError(f"`grok_home` only applies to the grok-build executor, not '{self.executor}'")
            if self.grok_transport is not None:
                raise ValueError(
                    f"`grok_transport` only applies to the grok-build executor, not '{self.executor}'"
                )
            for field_name in ("grok_auth", *_GROK_HEADLESS_ONLY_FIELDS):
                if _grok_field_set(self, field_name):
                    raise ValueError(
                        f"`{field_name}` only applies to the grok-build executor, "
                        f"not '{self.executor}'"
                    )

        return self


# ── Top-level agent profile ──────────────────────────────────────────────────

class WatchSource(BaseModel):
    """One source the host polls outside turns, for the agent's inbox
    (miragen/watch.py): a read-only gateway tool called with fixed arguments,
    whose result is diffed against the previous poll."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Source name shown in the inbox, e.g. 'email'.")
    tool: str = Field(description=(
        "Gateway tool name ('<capability>_<tool>', e.g. 'home_search_emails'). Must be an "
        "upstream MCP tool annotated readOnlyHint and not matched by approval_required. "
        "Call it as widely as the agent itself would, or the inbox can miss what the "
        "tool shows."))
    arguments: dict[str, Any] = Field(default_factory=dict)
    every_s: float = Field(default=300.0, ge=30.0, description="Poll interval (seconds).")
    items: Optional[str] = Field(default=None, description=(
        "Dotted path to the list of items in the tool's JSON result; omitted = the result "
        "itself is the list."))
    id: Optional[str] = Field(default=None, description=(
        "Dotted path to a stable id inside an item. With it, an edited item is 'changed'; "
        "without it, items are identified by their whole content (an edit reads as new)."))
    show: list[str] = Field(default_factory=list, description=(
        "Dotted paths shown for an entry (e.g. sender, subject); omitted = the item, cut short."))
    compare: list[str] = Field(default_factory=list, description=(
        "Dotted paths that make an item 'changed' (e.g. status, date). Omitted = the whole "
        "item, so any field a background job touches (updated_at…) counts. A new item is "
        "found by its id either way. A path missing from every item is a poll error."))


class AgentProfile(_ProfileModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    api_version: Optional[str] = Field(
        default=None,
        alias="apiVersion",
        description=(
            "Profile contract this profile is written against, e.g. "
            "'miragen/v2'. Optional: the effective requirement is the "
            "greater of this declaration and what the profile's features "
            "imply (an executor block implies v2, declaring agent_type "
            "v3), so a profile can pin forward but never understate what "
            "it uses. miragend refuses "
            "to spawn a profile onto a runtime image that does not "
            "declare support for the required contract (#75)."
        ),
    )
    name: str = Field(
        description=(
            "Unique agent ID, also used as the Docker container name. Lowercase "
            "letters, digits, hyphens and underscores; max 63 chars."
        ),
        pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$",
    )
    mode: Literal["autonomous", "interactive", "hybrid"]
    agent_type: Literal["internal", "external", "hybrid"] = Field(
        default="internal",
        # Serialized profiles leave out the default. Declaring the field
        # implies contract v3 (a v1/v2 runtime rejects the key), so dumping
        # `internal` would make every re-submitted profile — an EDF
        # resolved_profile, a control plane's round trip — demand a newer
        # runtime than it needs. Needs pydantic >= 2.12 (older versions
        # silently ignore exclude_if).
        exclude_if=lambda v: v == "internal",
        description=(
            "Who the agent serves (independent of `mode`, which is about how it "
            "is activated). 'internal' (default): the deployment's own people "
            "and systems. 'external': the public, e.g. a customer-facing chat "
            "without account backing. 'hybrid': both. external and hybrid "
            "profiles are refused at load unless they are base tier (`spec`), "
            "every model (and a cloud voice.provider) names a provider in the "
            "deployment's MIRAGEN_EXTERNAL_ALLOWED_PROVIDERS list (unset = refused), no "
            "model is a subscription harness (claude-code:, codex:, "
            "grok-build:) or a ${VAR} interpolation, MCP and http voice URLs "
            "have their host in MIRAGEN_EXTERNAL_ALLOWED_HOSTS, only safe "
            "built-in capabilities are used (no Peer, WebSearch, local "
            "WebFetch or custom ones), and there is no `tools:` or `memory:` "
            "block. Declaring the field implies profile contract v3."
        ),
    )
    triggers: list[Trigger] = Field(min_length=1)
    watch: list[WatchSource] = Field(default_factory=list, description=(
        "Sources the host polls between turns (read-only gateway tools) to keep an inbox of "
        "what is new or changed; served at GET /inbox and acknowledged with POST /inbox/ack. "
        "Lets a background check wake the model only when something changed."))
    approval_required: Optional[list[str]] = Field(
        default=None,
        description=(
            "Human-in-the-loop gating rules: fnmatch tool globs ('delete_*'), optionally "
            "with one argument condition — 'tool:arg=g1|g2' (gated when the argument "
            "matches) or 'tool:arg!=g1|g2' (gated unless it matches; fail closed, e.g. "
            "'crm_execute_tool:toolName!=find_*|get_*')."
        ),
    )

    @field_validator("approval_required")
    @classmethod
    def _approval_rules_parse(cls, rules: Optional[list[str]]) -> Optional[list[str]]:
        from miragen.approval import parse_approval_rule

        for rule in rules or []:
            parse_approval_rule(rule)
        return rules
    approval_webhook: Optional[HttpUrl] = Field(
        default=None,
        description="URL that receives ApprovalRequest POSTs and returns an ApprovalResponse.",
    )
    approval_mode: Literal["open", "strict", "queue"] = Field(
        default="open",
        description=(
            "What a gated tool call does when no handler/webhook is configured: "
            "'open' auto-approves with a warning (default, today's behaviour), "
            "'strict' denies, 'queue' parks the request for HTTP resolution via /approvals."
        ),
    )
    approval_timeout_s: int = Field(
        default=300,
        ge=1,
        description="queue mode only — how long a request may wait before it's denied.",
    )
    approval_delivery: Literal["blocking", "async"] = Field(
        default="blocking",
        description=(
            "queue mode, tool-gateway harnesses (grok-build, claude-code, codex) only. "
            "'blocking' (default): a gated call waits inside the turn until it is "
            "resolved. 'async': the call returns at once ('approval requested, not run "
            "yet') and the turn goes on; when POST /approvals/{id} approves it, miragen "
            "runs the call with the arguments frozen at request time and returns the "
            "outcome in that response (also GET /approvals/{id}/outcome), for the "
            "client to deliver as a later message. Denied or expired: it never runs."
        ),
    )
    tools: Optional[list[str]] = Field(
        default=None,
        description="Whitelisted @register tool names; None/omitted = no local tools injected.",
    )
    timezone: Optional[str] = Field(
        default=None,
        description=(
            "IANA time zone of the agent's person, e.g. 'Europe/Helsinki'. When set, the "
            "tool gateway prefixes every tool result with the local time to the minute, "
            "so a long-lived session keeps track of when things happened."
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _timezone_known(cls, tz: Optional[str]) -> Optional[str]:
        if tz is not None:
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

            try:
                ZoneInfo(tz)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"unknown time zone '{tz}'") from exc
        return tz
    voice: Optional[VoiceSpec] = Field(
        default=None,
        description=(
            "Speech provider (docs/design/voice.md). Presence grants the "
            "agent a `speak` tool (model tier) and the /mcp/voice mount "
            "(executor tier), and enables on_complete.speak."
        ),
    )
    runtime_tools: RuntimeToolsSpec = Field(
        default_factory=RuntimeToolsSpec,
        description="The default tool library miragen ships across harnesses.",
    )
    memory: Optional[MemorySpec] = Field(
        default=None,
        description=(
            "Central memory service binding (memory architecture pass). "
            "Presence enables working-state restore + guidance at the run "
            "boundary, durable event capture, and the memory tools."
        ),
    )
    on_complete: Optional[OnComplete] = None
    inject_timestamp: bool = Field(
        default=True,
        description="Prepend the current UTC timestamp to every incoming prompt.",
    )
    limits: Optional[Limits] = None
    history_max_messages: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Cap on /agent/history.json length: when set, only the newest N messages "
            "are kept after loading (oldest dropped first). None = unbounded (today's behaviour)."
        ),
    )
    credentials: list[Annotated[str, Field(pattern=GRANTABLE_CREDENTIAL_PATTERN)]] = Field(
        default_factory=list,
        # Declaring the field implies profile contract v6 (older runtimes
        # reject the key, extra=forbid); an empty list is left out of
        # serialized profiles so a profile without grants dumps back to its
        # original contract.
        exclude_if=lambda v: not v,
        description=(
            "Extra credentials miragend may hand this agent, by env var name "
            "(each must end in _API_KEY, e.g. TAVILY_API_KEY). The daemon "
            "forwards the variable and its *_API_KEY_FILE secret only when it "
            "holds them. Keys the profile already implies need no entry: each "
            "pydantic-ai model's provider key (openai: -> OPENAI_API_KEY), a "
            "kimi-code / grok-build executor's metered fallback, a voice "
            "api_key_env, any *_env field naming a key and any ${..._API_KEY} "
            "reference. Exception: a claude-code executor gets ANTHROPIC_API_KEY, "
            "and a codex executor CODEX_API_KEY / OPENAI_API_KEY, only when "
            "listed here — they run on the subscription, which those keys would "
            "outrank. Everything else is withheld (docs/credential-grants.md). "
            "Declaring the field implies profile contract v6."
        ),
    )
    spec: Optional[AgentSpec] = Field(
        default=None,
        description="Model-tier backend (miragen owns the loop). Exactly one of spec/executor.",
    )
    executor: Optional[ExecutorSpec] = Field(
        default=None,
        description="Executor-tier backend (self-harnessed loop). Exactly one of spec/executor.",
    )

    @property
    def is_executor(self) -> bool:
        return self.executor is not None

    # -- profile contract (#75) --------------------------------------------

    def inferred_contract(self) -> int:
        """The contract level this profile's FEATURES require, regardless
        of what it declares. The executor tier is the v2 surface; declaring
        `agent_type` is v3; everything the model tier ever supported is v1.

        Keyed off the field being present in the source, not off its value:
        miragend spawns the profile text as written, and a v1/v2 runtime
        rejects even `agent_type: internal` as an unknown key. Serialization
        drops the default (exclude_if on the field), so a profile that
        never declared it, or declared `internal`, dumps back to contract 1."""
        harness = self.spec.harness if self.spec is not None else None
        if harness is not None and harness.turn_timeout_s is not None:
            # By value: an unset timeout never reaches a dump (exclude_if).
            return 8
        if self.spec is not None and "skills" in self.spec.model_fields_set:
            # By presence: miragend spawns the text as written, and an older
            # runtime rejects `spec.skills` as an unknown key.
            return 7
        if "credentials" in self.model_fields_set:
            # By presence, like agent_type: miragend spawns the text as
            # written, and an older runtime rejects even `credentials: []`.
            return 6
        if harness is not None and harness.subagent_model == "pin":
            # By value: "inherit" never reaches a dump (exclude_if), so only
            # a pin needs a runtime that knows the key.
            return 5
        if self.spec is not None and "harness" in self.spec.model_fields_set:
            return 4
        if "agent_type" in self.model_fields_set:
            return 3
        return 2 if self.executor is not None else 1

    def required_contract(self) -> int:
        """The effective requirement miragend checks the runtime against:
        max of declaration and inference — declaring forward is allowed,
        understating is rejected by the validator below."""
        declared = (
            parse_api_version(self.api_version) if self.api_version else 1
        )
        return max(declared, self.inferred_contract())

    @field_validator("api_version")
    @classmethod
    def validate_api_version(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            parse_api_version(v)  # raises ValueError with the pattern
        return v

    @model_validator(mode="after")
    def validate_contract_not_understated(self) -> "AgentProfile":
        if self.api_version is None:
            return self
        declared = parse_api_version(self.api_version)
        inferred = self.inferred_contract()
        if declared < inferred:
            raise ValueError(
                f"profile declares apiVersion {self.api_version} but uses "
                f"features requiring {format_api_version(inferred)} "
                "(the executor tier is a v2 surface, agent_type a v3 one, "
                "spec.harness a v4 one, spec.harness.subagent_model: pin a v5 one, "
                "credentials a v6 one, spec.skills a v7 one, "
                "spec.harness.turn_timeout_s a v8 one) — "
                "a profile must not understate its runtime requirement"
            )
        return self

    @model_validator(mode="after")
    def validate_harness_block(self) -> AgentProfile:
        harness = self.spec.harness if self.spec is not None else None
        if harness is None:
            return self
        if not self.spec.model.startswith("claude-code:"):
            raise ValueError(
                "spec.harness configures the Claude Code harness; it needs a "
                "claude-code:<model> spec.model (dead config otherwise)")
        if harness.posture == "engineer" and self.agent_type != "internal":
            raise ValueError(
                "posture: engineer runs built-in tools with bypassPermissions; it is "
                "refused on external/hybrid agents")
        if harness.subagent_model == "pin":
            if self.spec.model == "claude-code:":
                raise ValueError(
                    "subagent_model: pin needs a model to pin: claude-code: alone names none")
            if harness.subagent_depth == 0:
                raise ValueError(
                    "subagent_model: pin with subagent_depth: 0 is dead config (no subagents)")
        return self

    @model_validator(mode="after")
    def validate_exactly_one_backend(self) -> AgentProfile:
        if (self.spec is None) == (self.executor is None):
            raise ValueError(
                "an agent profile declares exactly one backend: `spec` (model tier) "
                "or `executor` (executor tier)"
            )
        return self

    @model_validator(mode="after")
    def validate_executor_profile_fields(self) -> AgentProfile:
        if self.executor is None:
            return self
        # Model-tier-only knobs on an executor profile are dead config at best
        # and a false sense of a guardrail at worst — reject loudly.
        offending = [
            name for name, value in (
                ("tools", self.tools),
                ("approval_required", self.approval_required),
                ("approval_webhook", self.approval_webhook),
                ("history_max_messages", self.history_max_messages),
            ) if value
        ]
        if offending:
            raise ValueError(
                f"executor-tier profiles do not support model-tier fields: {offending}. "
                "Tool access is the executor's own; approvals are `executor.approval_policy`; "
                "history is the executor thread itself."
            )
        return self

    @model_validator(mode="after")
    def validate_triggers_match_mode(self) -> AgentProfile:
        types = {t.type for t in self.triggers}
        self_activating = {"cron", "interval"}

        if self.mode == "autonomous" and "http" in types and not (types & self_activating):
            raise ValueError(
                "autonomous agents should have at least one cron trigger or interval trigger; "
                "http-only autonomous agents will never self-activate"
            )

        if self.mode == "interactive" and (types & self_activating):
            raise ValueError(
                "interactive agents cannot have cron triggers or interval triggers; "
                "use hybrid mode instead"
            )

        return self

    @model_validator(mode="after")
    def validate_speak_needs_voice(self) -> AgentProfile:
        if self.on_complete is not None and self.on_complete.speak and self.voice is None:
            raise ValueError(
                "on_complete.speak requires a `voice:` block — without a "
                "provider there is nothing to speak through (dead config)"
            )
        return self

    @model_validator(mode="after")
    def validate_approval_mode_needs_approval_required(self) -> AgentProfile:
        non_default = (self.approval_mode != "open" or self.approval_timeout_s != 300
                       or self.approval_delivery != "blocking")
        if non_default and not self.approval_required:
            raise ValueError(
                "approval_mode/approval_timeout_s are set but approval_required is empty — "
                "these only take effect once at least one glob is in approval_required "
                "(dead config, likely a typo)"
            )
        if self.approval_delivery == "async" and (
                self.approval_mode != "queue" or self.approval_webhook is not None):
            raise ValueError(
                "approval_delivery: async needs approval_mode: queue and no approval_webhook "
                "(the approval is resolved over /approvals, which then runs the call)")
        return self
