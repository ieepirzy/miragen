"""The spoke's pull loop (MiraRun ADR-045 §1, decisions 1 and 4).

One tick:

1. **Intents.** Claim what the hub addresses to this spoke. Check each one
   against the local allowlist (`SpokeConfig.allows`): a refused intent is
   reported `refused` and acknowledged, so it is not offered again, and is
   never applied. What the list no longer lets run can still be ended.
   Otherwise render it from the spoke's own template, apply
   it, then acknowledge the generation, then report what the cluster says
   (the end of a workload is reported first, then acknowledged).
   Applying is idempotent, so a lease offered again is safe. An environment
   (MiraRun ADR-066) is checked here too, and one that can't be given whole
   is not given at all: the generation is refused, and what runs stays. An ephemeral
   workload is acknowledged and reported only once no pod of an earlier
   generation is left: until then the hub offers it again. A deleted workload
   of either class is reported `deleting` until nothing of it is left in the
   cluster, then `deleted`, and acknowledged only then.
2. **Watch.** Report each tracked workload's phase when it changes. An
   ephemeral workload that has ended is deleted only after the hub has taken
   its final report (204) and its runs' events have been relayed.
3. **Deliveries.** Forward each claimed delivery to its agent in-cluster
   and settle it:
   - `launch`, `turn`, `answer` are turns, idempotent by the delivery's
     key. A failure where nothing or anything may have arrived is left
     unsettled, so the hub offers it again and the agent deduplicates.
     `discard` is idempotent by nature;
   - `resolve` needs no agent: the EDF is checked against the namespace's
     `edf` allowlist and resolved here (`spoke/resolve.py`), and the
     outcome (`resolved` with the canonical result and hash, or `invalid`
     with the errors) goes up with the settle. A `launch` that carries the
     EDF and its hash is re-resolved first, and refused if either changed or
     the agent's own profile names another model;
   - `resume`, `abandon` are forwarded at most once. If the outcome is
     unknown, they are settled `uncertain` and never sent again. If nothing
     was sent (the connection never opened), they are settled `rejected`.
4. **Events.** Relay each tracked run's event pages, read from the agent
   by cursor, to the hub with the run's record (`EventSink`). Once a run
   has stopped and nothing is left to read, its final record goes up once
   more, so the hub sees the terminal status even with no new event.
   Finished turns' records are posted in the same pass (`relay`).

One tick handles its workloads one after another, so what agents may take of
it is limited: per request, per workload, and for all of them together
(`_Turns`). An agent that answers slowly or never goes last and waits for a
later tick; the others, the hub's leases and the model tokens do not wait
for it.

A turn result or status report the hub refuses as invalid or too large (422,
413) goes up again at once, reduced to what the hub needs to know how it
ended (miragen#275). If that is refused too, both are tried again, less and
less often. Nothing is deleted on the strength of a refusal: such a workload's
Job stays until the hub takes its ending, or its TTL ends.

Claims long-poll. With nothing to relay, the delivery claim waits up to
`poll.wait_seconds` for work, and the intent claim waits a fifth of that,
so an idle spoke costs the hub one held request at a time. While runs are
being relayed, both claims return at once and the loop paces itself at
`poll.interval_seconds`.

Settling a delivery means "dispatched", never "finished". A `turn` or
`answer` is settled `accepted` once the agent has taken it. When the turn
finishes, the spoke posts its record to the hub's turn-result route. Those
pending results, and every settle and ack the hub did not answer, are kept
across ticks and retried. They live in memory: a spoke restart loses them,
and the hub's leases take over.

Failures are contained:
- one bad intent, delivery or run is logged and skipped;
- a hub that refuses or is unreachable, or a Kubernetes API that fails,
  makes the whole loop back off, with capped exponential backoff, rather
  than spin or die;
- a Kubernetes API that has failed every call for
  `poll.kube_outage_exit_seconds` ends the loop with `KubeOutage`, and a hub
  that has answered every call with 401 for
  `poll.hub_unauthorized_exit_seconds` ends it with `HubUnauthorized`. Either
  way the process exits non-zero and the kubelet restarts it, re-reading
  both tokens (miragen#224).

Nothing here is pushed by the hub. Every call is the spoke's.
"""

from __future__ import annotations

import functools
import json
import logging
import random
import re
import secrets
import socket
import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar
from uuid import UUID

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import (
    EnvironmentMarks,
    Found,
    KubernetesWorkloadDriver,
    Workload,
    WorkloadEnvironment,
    WorkloadStatus,
)
from miragen.daemon.spoke.agents import (
    STOPPED_RUN_STATUSES,
    TURN_KEY_MAX,
    AgentAnswerTooLarge,
    AgentClient,
    AgentOutcomeUnknown,
    AgentRejected,
    AgentUnreachable,
)
from miragen.daemon.spoke.config import MAX_AGENT_TIMEOUT_SECONDS, SpokeConfig
from miragen.daemon.spoke.credentials import ModelCredentialSource, NoModelCredentials
from miragen.daemon.spoke.hub import (
    ClaimedDelivery,
    ClaimedIntent,
    EventSink,
    HubClient,
    HubRefused,
    HubUnavailable,
    LeaseLost,
    Observation,
    OpenRun,
)
from miragen.daemon.spoke.resolve import (
    EdfRefused,
    check_environment,
    environment_result,
    is_environment,
    profile_model,
    resolution_result,
    resolve_allowed,
    source_sha256,
    workload_environment,
)
from miragen.events import EVENT_SCHEMA

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
# What the spoke keeps is one organization's: its id, and that of its intent or
# delivery. Another one may name the same id.
_Key = tuple[UUID, UUID]

INTENT_LABEL = "miragen.io/intent"
ORGANIZATION_LABEL = "miragen.io/organization"
PRODUCT_LABEL = "miragen.io/product"
INTENT_ANNOTATION = "miragen.io/intent-id"
ORGANIZATION_ANNOTATION = "miragen.io/organization-id"
ATTEMPT_ANNOTATION = "miragen.io/lease-attempt"
PRINCIPAL_ANNOTATION = "miragen.io/principal"
# In the claim of intents, and in the heartbeat: this spoke can start an agent
# with an environment (MiraRun ADR-066).
ENVIRONMENT_CAPABILITY = "environment-v1alpha2"

_INSTANCE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")  # INSTANCE_NAME_PATTERN
_LABEL_VALUE = re.compile(r"^([A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?)?$")
_TURN_KINDS = ("launch", "turn", "answer")
_MAX_STEPS_PER_TICK = 20  # requests to the agent for one run: ten pages
# At-most-once deliveries this spoke has already sent, kept so that one is
# never sent twice even if offered again (the hub does not re-offer them;
# this is the spoke's own guard).
_SENT_ONCE_MEMORY = 10_000
_DEFAULT_PAGE_LIMIT = 200
# Agents' time in one tick, in seconds. What happens under a lease the hub
# gave (60 seconds) stays under it: the drains of stopped workloads, and the
# deliveries with the work that follows them. The whole tick stays under the
# 120 seconds after which the hub calls a spoke stale.
# One workload: its deliveries, relays, results and token.
_WORKLOAD_SECONDS = MAX_AGENT_TIMEOUT_SECONDS
_WORK_SECONDS = 20.0  # all workloads together
# A workload that took longer than this in a tick is slow, and goes last.
_SLOW_SECONDS = 0.5
# One that is not slow gets up to this long even when the others have spent
# it all, and all of those together this long.
_PROMPT_SECONDS = 1.0
_PROMPTS_SECONDS = 10.0
# The last events of a workload that is about to go: this long in a tick for
# all its runs, and in all ticks together for each run. It starts only with
# its whole share, so all such workloads take at most _DRAINS_SECONDS in a
# tick.
_DRAIN_SECONDS = 10.0
_DRAIN_TOTAL_SECONDS = 30.0
_DRAINS_SECONDS = 20.0
# A delivery that may be sent only once: an abandon can wait 5 seconds for the
# run to stop (STOP_WAIT_S in miragen/app.py) before it answers.
_ONCE_SECONDS = 7.0
_ONCES_SECONDS = 14.0
# The hub's own time while events are relayed. It is not the agents' and does
# not make them slow, but it is limited too.
_HUB_SECONDS = 20.0
# One event bigger than this is relayed as its envelope only, marked
# `truncated`: the hub caps an event push at 1 MiB.
_MAX_EVENT_BYTES = 256 * 1024
# What the events read and not yet sent may weigh for all runs together
# (`_weight`), a guess at their memory: the spoke's container has 512 MiB. One
# event alone always fits, because `_MAX_EVENT_BYTES` applies when it is read.
_KEPT_PAGES_WEIGHT = 64 * 1024 * 1024
_ENVELOPE_KEYS = ("seq", "schema", "type", "ts", "target", "run_id")
# The hub's answers to a record it does not take as it is.
_UNFIT = frozenset({413, 422})
# What a refused turn record keeps. The rest (prompt, tool calls, timings) is
# what makes a record too large for the hub.
_RECORD_KEYS = (
    "run_id", "agent_name", "trigger", "status", "started_at", "finished_at", "exit_reason",
    "instance", "executor", "model", "resume_count", "duration_s", "active_s", "blocked_s",
    "setup_s", "tool_call_count", "tool_call_failures",
)
# How much of the reply a reduced record keeps: the hub takes 256 KiB of JSON
# per turn result.
_MAX_REDUCED_OUTPUT_BYTES = 192 * 1024
_MAX_REDUCED_ERROR_CHARS = 4_000
# Hub refusals that concern one item (a delivery, a run, an intent), not the
# spoke as a whole: that item is dropped or skipped, the loop goes on.
_ITEM_REFUSALS = frozenset({404, 409, 413, 422})
# An item the spoke itself tries again (a run, a result, a settle, a workload,
# a deletion) that failed in a way nobody foresaw, or that the hub does not
# take, is left alone this long, doubled each time until it goes well, so that
# the others are served meanwhile. An intent or a delivery needs none of this:
# the hub offers it again when its lease ends.
_HOLD_SECONDS = 5.0
_HOLD_MAX_SECONDS = 300.0
# A whole tick that fails like that this often in a row ends the process: the
# restarts are what a person is alerted about.
_UNFORESEEN_TICKS = 10
# What an agent may call a run: it becomes part of an address.
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
# Model tokens live 15 minutes; refresh this far ahead, never more often than
# the hub mints (once a minute per workload), and retry a failed hand-over.
_MODEL_REFRESH_MARGIN = timedelta(minutes=5)
_MODEL_MINT_INTERVAL = timedelta(seconds=60)
_MODEL_PUSH_RETRY = timedelta(seconds=15)
# How often a hub that answered 404 to the heartbeat is asked again. Not
# never: a hub upgraded after the spoke started, or a 404 from a proxy during
# a rollout, would otherwise cost the `resolve` capability until a restart.
_HEARTBEAT_RECHECK_SECONDS = 300.0
# Phases in which a workload needs no model token any more.
_ENDED_PHASES = frozenset({"succeeded", "failed", "absent", "stopping", "stopped", "deleted"})
# Two of the hub's leases. It offers a generation again when the lease ends, so
# one that was not offered for this long was acknowledged, if only by a spoke
# that has restarted since. The time counts only while no offer can have been
# missed (`Spoke._offers_known_since`).
_UNOFFERED_SECONDS = 120.0
# For so long after a Job has gone, a pod of it that nobody has seen may still
# come: its controller works from what it knew before. This is an assumption
# about the cluster, not a proof. It is less than a lease, so that mostly the
# next offer of a generation finds the time over.
_LATE_POD_SECONDS = 30.0


def spoke_version() -> str:
    """`miragen <version>`, and the image's build commit when it has one."""
    try:
        from importlib.metadata import version

        installed = version("miragen")
    except Exception:  # noqa: BLE001 - a version is a nicety, never a failure
        installed = "unknown"
    from miragen.observability import read_build_revision

    revision = read_build_revision()
    return f"miragen {installed}" + (f" ({revision[:12]})" if revision else "")


def workload_name(intent_id: UUID) -> str:
    """Deterministic, so a restarted spoke finds its objects again."""
    return "mw-" + intent_id.hex


@dataclass
class TrackedWorkload:
    organization_id: UUID
    intent_id: UUID
    name: str
    namespace: str
    workload_class: str
    generation: int
    attempt: int
    last_phase: str | None = None
    # The workload's model token (ADR-045 §5): when the one the agent holds
    # expires, when a refresh may next be tried, and a minted token the agent
    # has not taken yet (pushed again without minting another).
    model_expires_at: datetime | None = None
    model_retry_at: datetime | None = None
    model_unpushed: dict[str, str] | None = field(default=None, repr=False)
    # Whether its agent took long in this tick or the last one it was asked
    # in, and when it last had its whole share.
    slow: bool = False
    served_at: float = 0.0
    # Whether this process knows that its generation was acknowledged, when it
    # was last offered or found, and whether its pod was ever there.
    acked: bool = False
    offered_at: float = 0.0
    pod_seen: bool = False
    job_uid: str | None = None
    # Whether its Job or StatefulSet was last seen with another label than its
    # organization's (`_token`). The log says so once.
    mislabelled: bool = False
    # The pod with an environment that was last reported, by uid, and whether
    # ConfigMaps of earlier environments may be left.
    reported_environment: tuple[str | None, EnvironmentMarks] | None = None
    clears_environments: bool = False


@dataclass
class TrackedRun:
    organization_id: UUID
    run_intent_id: UUID
    intent_id: UUID
    agent_run_id: str
    after: int = 0
    # Halved on a 413 from the hub, down to one event per page.
    page_limit: int = _DEFAULT_PAGE_LIMIT
    page_limit_max: int = _DEFAULT_PAGE_LIMIT
    # What was read and not used yet, kept for the next tick: a slow agent may
    # answer only one request in its share.
    page: dict[str, Any] | None = None     # events the hub does not have
    page_weight: int = 0                   # 0: not weighed yet
    caught_up: bool = False                # the last page was empty
    stopped: dict[str, Any] | None = None  # the record, read stopped after that
    asked_at: float = 0.0  # when it last had its turn among its workload's items
    # Seconds spent on its last events so far, now that its workload is about
    # to go.
    draining: float = 0.0


@dataclass
class PendingSettle:
    """A delivery already handled whose settle the hub did not answer: only
    the settle is retried, never the forward."""

    delivery: ClaimedDelivery
    status: str
    detail: str | None
    result: dict[str, Any] | None = None


@dataclass
class PendingTurnResult:
    """A dispatched `turn` or `answer` whose record goes to the hub once the
    turn has finished."""

    organization_id: UUID
    delivery_id: UUID
    intent_id: UUID
    instance: str
    turn_id: str
    asked_at: float = 0.0  # as on `TrackedRun`


@dataclass
class Deletion:
    """A workload being deleted, until nothing of it is left. In memory only:
    its generation is not acknowledged, so the hub offers it again to a spoke
    that has restarted."""

    intent: ClaimedIntent
    asked: bool = False          # the cluster took the request to delete it
    unit_uid: str | None = None  # the Job or StatefulSet that was asked for
    told: bool = False           # the hub knows that it is being deleted,
    reason: str | None = None    # and why it takes long, as last reported
    ended: bool = False          # nothing is left; the next offer reports it


@dataclass
class PodWait:
    """A generation left for its next offer, because an earlier one may still
    run, and whether the hub was told why."""

    generation: int
    told: bool = False


@dataclass(frozen=True)
class LatePod:
    """Until when a pod that nobody has seen may still come, and the Job that
    has gone, None if it is not known whether there was one."""

    until: float
    job_uid: str | None


@dataclass(frozen=True)
class _Forwarded:
    detail: str | None
    result: dict[str, Any] | None = None
    turn: tuple[str, str] | None = None  # (instance, turn id) of a turn or answer


class _NoTimeLeft(Exception):
    """This tick has no time left for this workload; a later one has."""


@dataclass
class _Turns:
    """What is left of one tick's time for agents."""

    work: float = _WORK_SECONDS
    drains: float = _DRAINS_SECONDS
    prompts: float = _PROMPTS_SECONDS
    onces: float = _ONCES_SECONDS
    hub: float = _HUB_SECONDS
    left_out: set[_Key] = field(default_factory=set)
    spent: dict[_Key, float] = field(default_factory=dict)
    total: dict[_Key, float] = field(default_factory=dict)  # drains included


class KubeOutage(Exception):
    """The Kubernetes API has failed every call for too long to wait out."""


class HubUnauthorized(Exception):
    """The hub has refused the spoke's token on every call for too long."""


@dataclass
class Spoke:
    config: SpokeConfig
    hub: HubClient
    driver: KubernetesWorkloadDriver
    agents: AgentClient
    events: EventSink | None = None
    credentials: ModelCredentialSource = field(default_factory=NoModelCredentials)
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    new_token: Callable[[], str] = lambda: secrets.token_urlsafe(32)
    workloads: dict[_Key, TrackedWorkload] = field(default_factory=dict)
    runs: dict[str, TrackedRun] = field(default_factory=dict)
    pending_settles: dict[_Key, PendingSettle] = field(default_factory=dict)
    pending_results: dict[_Key, PendingTurnResult] = field(default_factory=dict)
    pending_acks: dict[_Key, ClaimedIntent] = field(default_factory=dict)
    deletions: dict[_Key, Deletion] = field(default_factory=dict)
    monotonic: Callable[[], float] = time.monotonic
    _next_resync: float = 0.0
    _open_runs_supported: bool = True
    # The heartbeat (MiraRun ADR-050 Decision 3): at start, then every
    # `heartbeat.interval_seconds`, or rarely while the hub answers 404.
    _next_heartbeat: float = 0.0
    _heartbeat_supported: bool = True
    # What the heartbeat reports beyond the base contract.
    capabilities: tuple[str, ...] = ("resolve", "ack-after-pods-gone", "environment-check")
    version: str = field(default_factory=lambda: spoke_version())
    host_name: Callable[[], str] = socket.gethostname
    started_at: datetime | None = None
    # Items left alone for now: how often each has failed, and until when.
    _held: dict[tuple[str, object], tuple[int, float]] = field(default_factory=dict)
    _turns: _Turns = field(default_factory=_Turns)
    _turn_ends: float = float("inf")
    # Claimed deliveries that may be sent only once and wait for a tick.
    waiting: dict[_Key, ClaimedDelivery] = field(default_factory=dict)
    sent_once: OrderedDict[_Key, tuple[str, str | None]] = field(default_factory=OrderedDict)
    pod_waits: dict[_Key, PodWait] = field(default_factory=dict)
    # By intent alone, like the names in the cluster. Only time clears it: no
    # acknowledgement, no refusal and no later generation's pod says anything
    # about this one.
    late_pods: dict[UUID, LatePod] = field(default_factory=dict)
    # By intent: the uid of a Job that an order found and failed to delete. The
    # cluster may do it later all the same, so the time begins when it is gone.
    going: dict[UUID, str] = field(default_factory=dict)
    _up_since: float = 0.0
    # (namespace, organization, intent) of the workloads found to be of an
    # organization that is no longer served, and let be ended for that.
    _theirs: set[tuple[str, UUID, UUID]] = field(default_factory=set)
    # Since when every claim of intents was answered, left none behind at the
    # hub, and had each one looked at.
    _offers_known_since: float = 0.0

    def __post_init__(self) -> None:
        if self.events is None:
            self.events = self.hub
        if self.started_at is None:
            self.started_at = self.clock()
        self._up_since = self.monotonic()

    # -- start-up ---------------------------------------------------------------

    def recover(self) -> None:
        """Pick up the workloads this spoke already runs, from their labels
        and annotations. Event cursors are not recovered (see the design
        note): a run's relay restarts only when the hub delivers to it again."""
        for namespace, policy in self.config.namespaces.items():
            unpinned, unserved = [], []
            if not policy.organizations:
                logger.warning("%s serves no organization any more: nothing new starts there",
                               namespace)
            for item in self.driver.list_managed(namespace):
                try:
                    intent_id = UUID(item.annotations[INTENT_ANNOTATION])
                    organization_id = UUID(item.annotations[ORGANIZATION_ANNOTATION])
                    generation = int(item.annotations["miragen.io/generation"])
                    attempt = int(item.annotations.get(ATTEMPT_ANNOTATION, "0"))
                except (KeyError, ValueError):
                    logger.warning("skipping %s/%s: not a spoke workload", namespace, item.name)
                    continue
                template = self.config.template_for(
                    item.workload_class, organization_id,
                    item.annotations.get(PRINCIPAL_ANNOTATION))
                self.workloads[organization_id, intent_id] = TrackedWorkload(
                    organization_id=organization_id,
                    intent_id=intent_id,
                    name=item.name,
                    namespace=namespace,
                    workload_class=item.workload_class,
                    generation=generation,
                    attempt=attempt,
                    # The token the agent holds is unknown after a restart:
                    # refresh it on the first tick (the hub's 429 paces it).
                    model_expires_at=(self.clock() if template is not None
                                      and template.model_gateway_url else None),
                    offered_at=self.monotonic(),
                    job_uid=item.uid,
                    clears_environments=item.workload_class == "persistent" and (
                        item.has_environment or policy.environment is not None),
                )
                if policy.runtime_class is not None and self.driver.runtime_class(
                        namespace, item.name, item.workload_class) != policy.runtime_class:
                    unpinned.append(item.name)
                if organization_id not in policy.organizations:
                    unserved.append(f"{item.name} ({organization_id})")
            if unpinned:
                logger.warning(
                    "%s: %s do not run under RuntimeClass '%s', which the namespace requires;"
                    " they get no work until they are applied again",
                    namespace, ", ".join(sorted(unpinned)), policy.runtime_class)
            if unserved:
                logger.warning(
                    "%s: %s belong to organizations it no longer serves; they stay as they are,"
                    " turns included, until the hub stops or deletes them",
                    namespace, ", ".join(sorted(unserved)))
        # What went before it was listed here is not known either.
        self._up_since = self.monotonic()
        self.resync_open_runs()

    def resync_open_runs(self) -> None:
        """Resume relaying the runs the hub still expects from this spoke,
        each from the hub's own cursor. Runs at startup, then every
        `poll.resync_seconds`."""
        self._next_resync = self.monotonic() + self.config.resync_seconds
        if not self._open_runs_supported:
            return
        try:
            open_runs = self.hub.open_runs()
        except HubRefused as exc:
            if exc.status_code == 404:
                self._open_runs_supported = False
                logger.warning("the hub has no open-runs route; relays resume only on delivery")
                return
            raise
        for open_run in open_runs:
            self._adopt_run(open_run)

    def send_heartbeat(self) -> None:
        """Say what this spoke is. Never stops the loop: a hub without the
        route (404) is asked again only now and then, and any other failure
        is retried at the next interval. Claims stamp the hub's last-seen
        clock anyway."""
        self._next_heartbeat = self.monotonic() + self.config.heartbeat_seconds
        assert self.started_at is not None
        body = {
            "version": self.version[:255],
            "address": (self.config.heartbeat_address or self.host_name())[:255],
            "namespaces": self.config.served_namespaces(),
            "capabilities": [*self.capabilities, *self._claim_capabilities()],
            "started_at": self.started_at.isoformat(),
        }
        try:
            self.hub.heartbeat(body)
            self._heartbeat_supported = True
        except HubRefused as exc:
            if exc.status_code == 404:
                recheck = max(self.config.heartbeat_seconds, _HEARTBEAT_RECHECK_SECONDS)
                self._next_heartbeat = self.monotonic() + recheck
                if self._heartbeat_supported:
                    logger.warning("the hub has no heartbeat route; asking again every %.0fs",
                                   recheck)
                self._heartbeat_supported = False
            elif exc.status_code == 401:
                raise
            else:
                logger.warning("the hub refused the heartbeat: %s", exc)
        except HubUnavailable as exc:
            logger.warning("heartbeat not delivered (%s); retrying in %.0fs",
                           exc, self.config.heartbeat_seconds)

    def _claim_capabilities(self) -> tuple[str, ...]:
        return (ENVIRONMENT_CAPABILITY,) if self.config.takes_environments() else ()

    def _adopt_run(self, open_run: OpenRun) -> None:
        key = _run_key(open_run, open_run.agent_run_id)
        run = self.runs.get(key)
        if run is None:
            self.runs[key] = TrackedRun(
                organization_id=open_run.organization_id,
                run_intent_id=open_run.run_intent_id,
                intent_id=open_run.intent_id,
                agent_run_id=open_run.agent_run_id,
                after=open_run.last_event_sequence,
            )
        elif run.after != open_run.last_event_sequence:
            run.after = open_run.last_event_sequence
            run.page, run.caught_up, run.stopped = None, False, None

    def _token(self, tracked: TrackedWorkload) -> str | None:
        """What the workload's agent asks for before it answers. None when
        there is no such unit, or when it is `mislabelled`: nothing is sent
        there. One without the label is taken for the workload's own."""
        unit = self.driver.unit(tracked.namespace, tracked.name, tracked.workload_class)
        own = tracked.organization_id.hex
        labels = unit["metadata"].get("labels") if unit is not None else None
        label = (labels or {}).get(ORGANIZATION_LABEL, own)
        if label != own and not tracked.mislabelled:
            logger.warning("nothing is sent to %s/%s while its %s has the label %s '%s' and not"
                           " '%s'", tracked.namespace, tracked.name,
                           "Job" if tracked.workload_class == "ephemeral" else "StatefulSet",
                           ORGANIZATION_LABEL, label, own)
        tracked.mislabelled = label != own
        return None if tracked.mislabelled else self.driver.token_of(unit)

    # -- agents' time -----------------------------------------------------------

    @contextmanager
    def _turn(self, key: _Key, kind: str = "work") -> Iterator[float]:
        """This workload's share of the tick for the calls in the block: for
        ordinary `work`, a `drain`, or a delivery sent only `once`.
        _NoTimeLeft, before anything is sent, when there is none. The hub's
        time in the block (`_by_hub`) does not count. Yields the seconds."""
        tracked = self.workloads.get(key)
        turns = self._turns
        pool = {"drain": "drains", "once": "onces"}.get(kind, "work")
        if kind != "work":
            share = _DRAIN_SECONDS if kind == "drain" else _ONCE_SECONDS
            # All or nothing: with less, a prompt agent would lose what a
            # later tick has time for.
            seconds = share if getattr(turns, pool) >= share else 0.0
        else:
            share = _WORKLOAD_SECONDS - turns.spent.get(key, 0.0)
            left = turns.work
            if left < _PROMPT_SECONDS and (tracked is None or not tracked.slow):
                pool = "prompts"
                left = min(_PROMPT_SECONDS, turns.prompts)
            seconds = min(share, left)
        if seconds <= 0:
            turns.left_out.add(key)
            raise _NoTimeLeft
        started = self.monotonic()
        hub_before = turns.hub
        self._turn_ends = started + seconds
        try:
            with self.agents.within(seconds):
                yield seconds
        finally:
            now = self.monotonic()
            took = max(0.0, now - started - (hub_before - turns.hub))
            setattr(turns, pool, getattr(turns, pool) - took)
            if kind == "work":
                turns.spent[key] = turns.spent.get(key, 0.0) + took
            turns.total[key] = turns.total.get(key, 0.0) + took
            if tracked is not None:
                tracked.slow = tracked.slow or turns.total[key] > _SLOW_SECONDS
                if seconds >= share:
                    # Given less than its share, it keeps its place in line.
                    tracked.served_at = now

    def _by_hub(self, call: Callable[[], _T]) -> _T:
        """A call to the hub inside an agent's turn, on the hub's time."""
        started = self.monotonic()
        try:
            return call()
        finally:
            took = self.monotonic() - started
            self._turns.hub -= took
            self._turn_ends += took
            self.agents.allow(took)

    def _turn_over(self) -> bool:
        """Whether the turn's time, or the hub's in this tick, is spent."""
        return self.monotonic() >= self._turn_ends or self._turns.hub <= 0

    def _new_turns(self) -> None:
        for key, took in self._turns.total.items():
            tracked = self.workloads.get(key)
            if tracked is not None:
                tracked.slow = took > _SLOW_SECONDS
        self._turns = _Turns()

    def _say_what_waits(self) -> None:
        turns = self._turns
        if not turns.left_out and turns.hub > 0:
            return
        slowest = sorted(turns.total.items(), key=lambda item: -item[1])[:3]
        logger.warning(
            "no time left in this tick for %d workload(s), which wait for a later one; the hub"
            " took %.0fs of it, and the most time went to %s",
            len(turns.left_out), _HUB_SECONDS - turns.hub,
            ", ".join(f"{workload_name(intent_id)} ({took:.0f}s)"
                      for (_, intent_id), took in slowest) or "no agent")

    def _slow_last(self, key: _Key) -> tuple[bool, float]:
        """Sort key: agents that answer promptly, then the slow ones, the one
        that has waited longest first."""
        tracked = self.workloads.get(key)
        return (tracked.slow, tracked.served_at) if tracked is not None else (False, 0.0)

    # -- one item's trouble -----------------------------------------------------

    def _is_held(self, what: str, item: object) -> bool:
        return self._held.get((what, item), (0, 0.0))[1] > self.monotonic()

    def _hold(self, what: str, item: object) -> None:
        now = self.monotonic()
        failures = self._held.get((what, item), (0, 0.0))[0] + 1
        delay = min(_HOLD_MAX_SECONDS, _HOLD_SECONDS * 2 ** min(failures - 1, 10))
        self._held[what, item] = (failures, now + delay)
        # Forget those that are long gone.
        self._held = {key: (count, until) for key, (count, until) in self._held.items()
                      if now - until < 2 * _HOLD_MAX_SECONDS}

    def _went_well(self, what: str, item: object) -> None:
        self._held.pop((what, item), None)

    def _unforeseen(self, what: str, item: object) -> None:
        """Called while handling an exception nobody foresaw for this item,
        such as one an agent's answer provoked: said in full, as an error, and
        the others go on."""
        logger.exception("%s %s failed in an unforeseen way; the others go on", what, item)
        self._hold(what, item)

    # -- one tick ---------------------------------------------------------------

    def tick(self) -> bool:
        """One pass. True when anything was claimed, so the caller polls
        again at once instead of sleeping."""
        self._new_turns()
        # First, and like a resolve on none of the agents' time (`_Turns`).
        if self.monotonic() >= self._next_heartbeat:
            self.send_heartbeat()
        if self.monotonic() >= self._next_resync:
            self.resync_open_runs()
        for deletion in [d for d in self.deletions.values() if not d.ended]:
            if not self._is_held("deletion", deletion.intent.intent_id):
                self._contained("deletion", deletion.intent.intent_id, self._carry_on, deletion)
        busy = False
        relaying = bool(self.runs or self.pending_settles or self.pending_results
                        or self.pending_acks or self.waiting)
        wait = 0 if relaying else self.config.wait_seconds
        complete = False
        try:
            intents = self.hub.claim_intents(self.config.claim_limit, wait_seconds=wait // 5,
                                             capabilities=self._claim_capabilities())
            # The last events of agents that hang share one time limit with
            # those of the others, so they come last.
            for intent in sorted(intents, key=lambda intent: self._slow_last(_key(intent))):
                busy = True
                self._contained("intent", intent.intent_id, self.handle_intent, intent)
            complete = len(intents) < self.config.claim_limit
        finally:
            if not complete:
                self._offers_known_since = self.monotonic()
        self.retry_acks()
        self.watch()
        self.retry_settles()
        deliveries = {**self.waiting, **{
            _delivery_key(delivery): delivery for delivery in
            self.hub.claim_deliveries(self.config.claim_limit, wait_seconds=wait)}}
        self.waiting.clear()
        try:
            while deliveries:
                # At-most-once ones first: their leases are the ones that must
                # not run out. Then the agents that answer promptly, as known
                # by now. Resolves last: no EDF holds up an agent's launch or
                # turn.
                delivery = min(deliveries.values(), key=lambda d: (
                    not d.at_most_once, d.kind == "resolve",
                    *self._slow_last(_key(d))))
                del deliveries[_delivery_key(delivery)]
                busy = True
                self._contained("delivery", delivery.delivery_id, self.handle_delivery, delivery)
        finally:
            # Left when the tick ended early.
            self.waiting.update((key, delivery) for key, delivery in deliveries.items()
                                if delivery.at_most_once)
        # Tokens first: an agent whose token expires stops working, while an
        # event relayed one tick later is only late.
        self.refresh_model_tokens()
        self.relay()
        self._say_what_waits()
        return busy

    def _contained(self, what: str, item: object, handler: Callable[[Any], None],
                   value: Any) -> None:
        """One item's trouble never stops the others. A refusal about the
        spoke itself (401, 403, 429...) is not one item's, so it ends the
        tick and the loop backs off."""
        try:
            handler(value)
            self._went_well(what, item)
        except HubUnavailable:
            raise
        except HubRefused as exc:
            if exc.status_code not in _ITEM_REFUSALS:
                raise
            logger.error("%s %s: %s", what, item, exc)
        except SpawnOperationFailed as exc:
            logger.error("%s %s: the cluster API failed: %s", what, item, exc)
        except Exception:  # noqa: BLE001 - one item's, whatever it is
            self._unforeseen(what, item)

    def run_forever(self, *, should_stop: Callable[[], bool] = lambda: False,
                    sleep: Callable[[float], None] = time.sleep) -> None:
        failures = unforeseen = 0
        recovered = False
        while not should_stop():
            try:
                if not recovered:
                    self.recover()
                    recovered = True
                busy = self.tick()
                failures = unforeseen = 0
            except (HubUnavailable, HubRefused, SpawnOperationFailed) as exc:
                self._check_health()
                failures += 1
                delay = self.backoff(failures)
                logger.warning("%s (%s); retrying in %.0fs", type(exc).__name__, exc, delay)
                sleep(delay)
                continue
            except Exception:  # noqa: BLE001 - not one item's, see _UNFORESEEN_TICKS
                self._check_health()
                failures += 1
                unforeseen += 1
                if unforeseen >= _UNFORESEEN_TICKS:
                    raise
                delay = self.backoff(failures)
                logger.exception("a tick failed in an unforeseen way (%d in a row);"
                                 " retrying in %.0fs", unforeseen, delay)
                sleep(delay)
                continue
            self._check_health()
            if not busy and (self.runs or self.config.wait_seconds == 0):
                # A long-poll already waited; only pace a loop that did not.
                sleep(self.config.interval_seconds)

    def _check_health(self) -> None:
        if self.driver.failing_for() >= self.config.kube_outage_exit_seconds:
            # The clock may be stale (an idle spoke makes no calls): ask once.
            self.driver.probe()
        down = self.driver.failing_for()
        if down >= self.config.kube_outage_exit_seconds:
            raise KubeOutage(f"the Kubernetes API has failed every call for {down:.0f}s")
        refused = self.hub.unauthorized_for()
        if refused >= self.config.hub_unauthorized_exit_seconds:
            raise HubUnauthorized(f"the hub has answered every call with 401 for {refused:.0f}s")

    def backoff(self, failures: int) -> float:
        delay = min(self.config.max_backoff_seconds,
                    self.config.interval_seconds * (2 ** min(failures, 10)))
        return delay * random.uniform(0.8, 1.2)

    # -- intents ----------------------------------------------------------------

    def _observe(self, intent: ClaimedIntent | TrackedWorkload, observation: Observation) -> None:
        self.hub.report(intent.organization_id, intent.intent_id, observation)

    def _refuse(self, intent: ClaimedIntent, reason: str) -> None:
        logger.warning("refusing intent %s: %s", intent.intent_id, reason)
        self._observe(intent, Observation(intent.generation, intent.attempt, "refused", reason))
        self._ack(intent)

    def _ack(self, intent: ClaimedIntent) -> bool:
        """Acknowledge, or keep it to retry: the hub's ack is idempotent, and
        a lost 204 must not strand a workload that is already applied."""
        key = _key(intent)
        try:
            self.hub.acknowledge(intent)
            self.pending_acks.pop(key, None)
            self.deletions.pop(key, None)
            self.pod_waits.pop(key, None)
            tracked = self.workloads.get(key)
            if tracked is not None and tracked.generation == intent.generation:
                tracked.acked = True
            return True
        except LeaseLost:
            # A newer generation took the lease; the hub offers that one next.
            self.pending_acks.pop(key, None)
            logger.info("lease lost on intent %s generation %s", intent.intent_id,
                        intent.generation)
            return False
        except HubUnavailable:
            self.pending_acks[key] = intent
            raise

    def retry_acks(self) -> None:
        for key, intent in list(self.pending_acks.items()):
            try:
                self._ack(intent)
            except HubRefused as exc:
                if exc.status_code not in _ITEM_REFUSALS:
                    raise
                self.pending_acks.pop(key, None)
            except HubUnavailable:
                raise
            except Exception:  # noqa: BLE001 - one item's, whatever it is
                self.pending_acks.pop(key, None)
                self._unforeseen("ack", intent.intent_id)

    def _labels(self, intent: ClaimedIntent, *, running: bool) -> dict[str, str] | str:
        """The pod's labels, or why not. The hub repeats an intent's network
        labels on every generation, so one that ends a workload may carry a
        label this spoke no longer allows. It is left out, and ends it still."""
        labels = {
            INTENT_LABEL: intent.intent_id.hex,
            ORGANIZATION_LABEL: intent.organization_id.hex,
        }
        if _LABEL_VALUE.fullmatch(intent.product) and len(intent.product) <= 63:
            labels[PRODUCT_LABEL] = intent.product
        allowed = self.config.label_keys_for(
            intent.workload_class, intent.organization_id, intent.principal)
        for key, value in intent.network_labels.items():
            if key not in allowed and not running:
                continue
            if key not in allowed:
                return f"network label '{key}' is not allowed by this spoke"
            if not _LABEL_VALUE.fullmatch(value) or len(value) > 63:
                return f"network label '{key}' has an invalid value"
            labels[key] = value
        return labels

    def _start_refused(self, intent: ClaimedIntent) -> str | None:
        """Why this spoke's own configuration does not let the intent run, its
        environment apart. Asked at a start, and when the hub wants to know
        beforehand (`_check_start`): a new reason belongs here."""
        reason = self.config.allows(intent.namespace, intent.workload_class,
                                    intent.organization_id, intent.principal)
        if reason is not None:
            return reason
        if intent.workload_class == "persistent" and intent.instance_count > 1:
            return "a persistent workload runs at most one instance"
        labels = self._labels(intent, running=True)
        return labels if isinstance(labels, str) else None

    def _environment(self, intent: ClaimedIntent,
                     found: Found) -> tuple[WorkloadEnvironment | None, str | None]:
        """The environment this generation's pod gets, None for none, and why
        it can't be given what the hub says."""
        if not intent.says_environment:
            # From a hub that does not know environments. Its silence takes
            # none away.
            return None, ("the hub did not say which environment"
                          if found.environment is not None else None)
        return self._offered_environment(intent)

    def _offered_environment(
            self, intent: ClaimedIntent) -> tuple[WorkloadEnvironment | None, str | None]:
        """What the hub names, checked here, under this spoke's own
        configuration, whatever the hub checked. Asked beforehand too."""
        if intent.environment is None:
            return None, None
        reason = self.config.no_environments(intent.namespace, intent.workload_class,
                                             intent.organization_id, intent.principal)
        if reason is not None:
            return None, f"environment refused: {reason}"
        if isinstance(intent.environment, dict) and set(intent.environment) > {
                "sha256", "document"}:
            logger.warning("intent %s: the hub says more about the environment than this spoke"
                           " knows, which is ignored", intent.intent_id)
        try:
            return workload_environment(
                intent.environment, self.config.namespaces[intent.namespace].environment), None
        except EdfRefused as exc:
            error = exc.errors[0]
            where = f"{error['loc']}: " if error["loc"] else ""
            more = f" (and {len(exc.errors) - 1} more)" if len(exc.errors) > 1 else ""
            return None, f"environment refused: {where}{error['message']}{more}"

    def _is_there_already(self, intent: ClaimedIntent, found: Found,
                          earlier: TrackedWorkload | None) -> bool:
        """Whether this very generation was started before, with the environment
        that the hub names now, if it names one. Then there is nothing left to
        refuse, and a refusal would keep all work from an agent that runs."""
        if found.unit is None:  # a Job that has ended and gone
            return earlier is not None and earlier.generation == intent.generation
        marks = found.environment
        if (found.generation != intent.generation or marks is None
                or marks.mounted_sha256 is None):
            return False
        if intent.says_environment and (
                not isinstance(intent.environment, dict)
                or intent.environment.get("sha256") != marks.mounted_sha256):
            return False
        return found.unit["spec"].get("replicas") != 0 and self.driver.has_file(
            intent.namespace, found)

    def _confirm_as_it_is(self, intent: ClaimedIntent, found: Found) -> None:
        """Confirm a generation that is there already, and report it again: the
        hub's last word about it may be a refusal."""
        tracked = self.workloads.get(_key(intent))
        if tracked is None or tracked.generation != intent.generation:
            ephemeral = intent.workload_class == "ephemeral"
            tracked = self.workloads[_key(intent)] = TrackedWorkload(
                organization_id=intent.organization_id,
                intent_id=intent.intent_id,
                name=found.name,
                namespace=intent.namespace,
                workload_class=intent.workload_class,
                generation=intent.generation,
                attempt=intent.attempt,
                job_uid=found.uid if ephemeral else None,
                clears_environments=not ephemeral,
            )
        tracked.attempt, tracked.offered_at = intent.attempt, self.monotonic()
        tracked.last_phase = None
        self._confirm(intent, tracked)

    def _not_theirs(self, intent: ClaimedIntent, found: Found, *,
                    starts: bool = False) -> str | None:
        """Why the intent's organization may not touch what was found, None
        when it may: a mistake of the hub must not reach what is another
        organization's. One that is served may have whatever does not carry
        another's label. Of one that is not, everything must carry its own.
        When nothing is left, what was found before counts: an end takes
        several looks. What the spoke itself keeps for another one counts only
        when nothing in the cluster has the intent's own label. A start looks
        at no pods, so for one that counts a wait for them too."""
        own, labels = intent.organization_id.hex, found.label(ORGANIZATION_LABEL)
        served = self.config.serves(intent.namespace, intent.organization_id)
        wrong = {what: label for what, label in labels.items()
                 if label != own and not (served and label is None)}
        if wrong:
            logger.warning("intent %s is for organization %s, but the cluster has %s",
                           intent.intent_id, own, ", ".join(
                               f"{what} ({label or 'no label'})" for what, label in wrong.items()))
            return ("what is there under the workload's name carries another"
                    " organization's label") if served else (
                    "this namespace does not serve the intent's organization, and what is there"
                    " under the workload's name lacks its label")
        kept = {*self.workloads, *self.deletions, *(self.pod_waits if starts else ())}
        if own not in labels.values() and any(
                intent_id == intent.intent_id and organization_id != intent.organization_id
                for organization_id, intent_id in kept):
            logger.warning("intent %s is for organization %s, but this spoke runs or ends its"
                           " workload for another one", intent.intent_id, own)
            return "this spoke runs or ends the workload for another organization"
        if served:
            return None
        workload = (intent.namespace, intent.organization_id, intent.intent_id)
        if labels:
            self._theirs.add(workload)
        return None if workload in self._theirs else (
            "this namespace does not serve the intent's organization, and nothing is there"
            " under the workload's name to show whose it is")

    def _apply_failed(self, intent: ClaimedIntent, reason: str) -> None:
        """Not acknowledged: the hub offers this generation again when the
        lease runs out. The report says why it has not happened yet."""
        logger.error("intent %s generation %s: %s", intent.intent_id, intent.generation, reason)
        self._observe(intent, Observation(intent.generation, intent.attempt, "apply_failed",
                                          reason[:255], k8s_namespace=intent.namespace))

    def _job_gone(self, intent_id: UUID, uid: str | None, tracked: TrackedWorkload | None) -> None:
        """A Job was deleted or replaced, or is found gone: `uid`, or else the
        tracked one. If nobody has seen its pod, the time begins in which that
        may still come, once for each Job, even if it outlasts its deletion."""
        uid = uid or (tracked and tracked.job_uid)
        if uid is not None and self.going.get(intent_id) == uid:
            del self.going[intent_id]
        if uid is None or tracked is not None and tracked.pod_seen and uid == tracked.job_uid:
            return
        late = self.late_pods.get(intent_id)
        if late is None or late.job_uid != uid:
            self._pod_may_come(intent_id, uid)

    def _may_go(self, intent_id: UUID, found: Found) -> None:
        """The Job that was found may have been deleted, or may still be: the
        request failed, but the cluster may carry it out all the same."""
        if found.uid is not None:
            self.going[intent_id] = found.uid

    def _pod_may_come(self, intent_id: UUID, uid: str | None) -> None:
        now = self.monotonic()
        self.late_pods = {key: late for key, late in self.late_pods.items()
                          if now - late.until < _UNOFFERED_SECONDS}
        self.late_pods[intent_id] = LatePod(now + _LATE_POD_SECONDS, uid)

    def _may_come(self, intent_id: UUID, generation: int, looked_at: float) -> bool:
        """Whether a pod that nobody has seen may have come since the cluster
        was looked at, or may still come: of an earlier generation, or of this
        one if its Job has gone. The time counts from before the look, which
        may take long. For as long after its start the spoke says so of every
        generation above 1: it does not know what the one before it has just
        deleted."""
        late = self.late_pods.get(intent_id)
        return late is not None and looked_at < late.until or (
            generation > 1 and looked_at - self._up_since < _LATE_POD_SECONDS)

    def _wait(self, intent: ClaimedIntent, reason: str) -> None:
        """Leave a generation for its next offer, because an earlier one may
        still run. The hub takes a generation that is acknowledged or reported
        as proof that none does, so this one is neither. By the next offer
        nearly every pod is gone. One that is not may stay for good, as on a
        lost node: the hub is told why nothing happens, once."""
        wait = self.pod_waits.get(_key(intent))
        if wait is None or wait.generation != intent.generation:
            self.pod_waits[_key(intent)] = PodWait(intent.generation)
        elif not wait.told:
            self._apply_failed(intent, reason)
            wait.told = True

    def _end(self, intent: ClaimedIntent, name: str, earlier: TrackedWorkload | None,
             found: Found, looked_at: float) -> None:
        """Stop an ephemeral workload. Nothing of it stays."""
        if not self._drain_runs(_key(intent)):
            return  # not acknowledged: the hub offers it again
        try:
            self.driver.delete(intent.namespace, name, intent.workload_class, found)
        except SpawnOperationFailed as exc:
            self._may_go(intent.intent_id, found)
            self._apply_failed(intent, str(exc))
            return
        self._job_gone(intent.intent_id, found.uid, earlier)
        self.workloads.pop(_key(intent), None)
        pods = self.driver.live_pods(intent.namespace, name)
        if pods or self._may_come(intent.intent_id, intent.generation, looked_at):
            self._wait(intent, f"waiting for pod {pods[0]} to end" if pods
                       else f"a pod of job {name} may still come")
            return
        # Before the ack: if the report is lost, the generation is offered again.
        self._observe(intent, Observation(intent.generation, intent.attempt, "stopped",
                                          k8s_namespace=intent.namespace))
        self._ack(intent)

    def _still_earlier(self, tracked: TrackedWorkload, status: WorkloadStatus,
                       looked_at: float) -> str | None:
        """What of an earlier generation this one waits for, or None."""
        if status.earlier_pods:
            return f"waiting for pod {status.earlier_pods[0]} of an earlier generation to end"
        if tracked.workload_class == "ephemeral" and self._may_come(
                tracked.intent_id, tracked.generation, looked_at):
            return "a pod of an earlier generation may still come"
        return None

    def _confirm(self, intent: ClaimedIntent, tracked: TrackedWorkload) -> None:
        """Acknowledge and report a running generation that was applied, now
        or when it was offered before."""
        if tracked.workload_class == "ephemeral":
            looked_at = self.monotonic()
            reason = self._still_earlier(tracked, self.driver.status(
                tracked.namespace, tracked.name, tracked.workload_class), looked_at)
            if reason is not None:
                self._wait(intent, reason)
                return
        if self._ack(intent):
            self._report_status(tracked)

    def handle_intent(self, intent: ClaimedIntent) -> None:
        running = intent.desired_state == "running" and intent.instance_count > 0
        if running:
            reason = self._start_refused(intent)
        else:
            reason = self.config.allows_ending(intent.namespace, intent.workload_class)
        key, name = _key(intent), workload_name(intent.intent_id)
        deletion = self.deletions.get(key)
        if reason is None and deletion is not None and intent.desired_state == "deleted":
            deletion.intent = intent  # offered again: under its new lease
            self._carry_on(deletion, offered=True)
            return
        looked_at = self.monotonic()
        if reason is None:
            try:
                # A start touches no pod, so it does not ask for them.
                found = self.driver.look(intent.namespace, name, intent.workload_class,
                                         pods=not running)
            except SpawnOperationFailed as exc:
                self._apply_failed(intent, str(exc))
                return
            going = self.going.get(intent.intent_id)
            if going not in (None, found.uid):
                self._job_gone(intent.intent_id, going, self.workloads.get(key))
            reason = self._not_theirs(intent, found, starts=running)
        if reason is not None:
            self._refuse(intent, reason)
            return
        # Without a template it is only stopped, as it is.
        template = self.config.template_for(
            intent.workload_class, intent.organization_id, intent.principal
        ) if self.config.serves(intent.namespace, intent.organization_id) else None
        labels = self._labels(intent, running=running)
        if isinstance(labels, str):
            self._refuse(intent, labels)
            return
        ephemeral = intent.workload_class == "ephemeral"
        earlier = self.workloads.get(key) if ephemeral else None
        environment = None
        if running or (not ephemeral and intent.desired_state != "deleted"):
            environment, reason = self._environment(intent, found)
            if reason is not None and running:
                try:
                    there = self._is_there_already(intent, found, earlier)
                except SpawnOperationFailed as exc:
                    self._apply_failed(intent, str(exc))
                    return
                if there:
                    logger.warning("intent %s generation %s runs already and stays as it is: %s",
                                   intent.intent_id, intent.generation, reason)
                    self._confirm_as_it_is(intent, found)
                else:
                    self._refuse(intent, reason)
                return
            if reason is not None:
                logger.info("stopping intent %s with the environment it has: %s",
                            intent.intent_id, reason)
                if found.unit is not None:
                    template = None

        if intent.desired_state == "deleted":
            if not self._drain_runs(key):
                return  # not acknowledged: the hub offers it again
            self.workloads.pop(key, None)
            deletion = self.deletions[key] = Deletion(intent)
            self._carry_on(deletion, offered=True)
            return
        self.deletions.pop(key, None)
        if ephemeral and not running:
            self._end(intent, name, earlier, found, looked_at)
            return
        try:
            offered_again = (earlier is not None and earlier.generation == intent.generation
                             and self._has_environment(intent, found, environment))
        except SpawnOperationFailed as exc:
            self._apply_failed(intent, str(exc))
            return
        if earlier is not None and offered_again:
            # Offered again, because it was not acknowledged. It is started only
            # once, whatever became of its Job since.
            earlier.attempt, earlier.offered_at = intent.attempt, self.monotonic()
            self._confirm(intent, earlier)
            return

        deadline_seconds = None
        if intent.deadline_at is not None:
            deadline_seconds = int((intent.deadline_at - self.clock()).total_seconds())
            if deadline_seconds < 1:
                self._refuse(intent, "the intent's deadline has already passed")
                return
        if ephemeral and not self._drain_runs(key):
            return  # not acknowledged: the hub offers it again
        annotations = {
            INTENT_ANNOTATION: str(intent.intent_id),
            ORGANIZATION_ANNOTATION: str(intent.organization_id),
            ATTEMPT_ANNOTATION: str(intent.attempt),
            PRINCIPAL_ANNOTATION: intent.principal,
        }
        token = self.driver.token_of(found.unit) or self.new_token()
        workload = template and Workload(
            name=name,
            namespace=intent.namespace,
            workload_class=intent.workload_class,
            template=template,
            profile_yaml=intent.profile_yaml,
            generation=intent.generation,
            running=running,
            internal_token=token,
            labels=labels,
            annotations=annotations,
            env={
                **self.credentials.environment(intent),
                "MIRARUN_INTENT_ID": str(intent.intent_id),
                "MIRARUN_ORGANIZATION_ID": str(intent.organization_id),
                "MIRARUN_PRINCIPAL": intent.principal,
            },
            deadline_seconds=deadline_seconds if ephemeral else None,
            environment=environment,
        )
        job_uid = None
        try:
            if workload is None:  # only to be stopped: `allows` checks the rest
                self.driver.stop_as_it_is(intent.namespace, found, intent.generation, annotations)
            else:
                job_uid = self.driver.apply(workload, found)
        except SpawnOperationFailed as exc:
            if ephemeral:  # its Job may be made all the same
                self._may_go(intent.intent_id, found)
                self._pod_may_come(intent.intent_id, None)
            self._apply_failed(intent, str(exc))
            return
        if ephemeral:
            self._job_gone(intent.intent_id, found.uid if found.uid != job_uid else None, earlier)
        tracked = TrackedWorkload(
            organization_id=intent.organization_id,
            intent_id=intent.intent_id,
            name=name,
            namespace=intent.namespace,
            workload_class=intent.workload_class,
            generation=intent.generation,
            attempt=intent.attempt,
            offered_at=self.monotonic(),
            job_uid=job_uid,
            clears_environments=not ephemeral and (
                found.environment is not None or environment is not None),
        )
        # Tracked before the ack: if the ack's answer is lost, the workload is
        # still watched, and the ack is retried.
        self.workloads[key] = tracked
        self._confirm(intent, tracked)

    def _has_environment(self, intent: ClaimedIntent, found: Found,
                         environment: WorkloadEnvironment | None) -> bool:
        """Whether the Job that is there was made with this environment, whose
        ConfigMap is made now if the spoke ended before it could. True when the
        Job has gone: there is nothing to change any more."""
        if found.unit is None or environment is None and found.environment is None:
            return True
        if environment is None or found.environment != environment.marks(
                found.name, intent.generation):
            return False
        self.driver.put_environment(intent.namespace, found.unit, intent.workload_class,
                                    intent.generation, environment)
        return True

    def _carry_on(self, deletion: Deletion, *, offered: bool = False) -> None:
        """Report `deleted` once nothing of the workload is left, and until
        then `deleting`. No time limit: a pod on a node that does not answer
        may still run, and an API that fails says nothing about it. Reported
        again only when the hub offers the generation again, with the reason,
        if that is a new one."""
        intent = deletion.intent
        failed = False
        try:
            left = self._left(deletion)
        except SpawnOperationFailed as exc:
            logger.warning("deleting intent %s: %s", intent.intent_id, exc)
            left, failed = str(exc)[:255], True
        if left is not None:
            deletion.ended = False  # something came back: look at every tick
            # Nearly every pod is there at first: that needs no reason.
            reason = left if deletion.told or failed else None
            if not deletion.told or (offered and reason != deletion.reason):
                self._observe(intent, Observation(
                    intent.generation, intent.attempt, "deleting", reason,
                    k8s_namespace=intent.namespace))
                deletion.told, deletion.reason = True, reason
            return
        deletion.ended = True
        # Before the ack: if the report or the lease is lost, the hub offers
        # the generation again, and it is reported then.
        self._observe(intent, Observation(intent.generation, intent.attempt, "deleted",
                                          k8s_namespace=intent.namespace))
        self._ack(intent)

    def _left(self, deletion: Deletion) -> str | None:
        """What is left of the workload, None for nothing. The look that asks
        for the delete never answers None: a controller may still make a pod,
        from what it knew before, so a later one decides. Everything with the
        workload's name or label counts: a deleted name never comes back."""
        intent = deletion.intent
        name = workload_name(intent.intent_id)
        found = self.driver.look(intent.namespace, name, intent.workload_class)
        if not deletion.asked or found.uid not in (None, deletion.unit_uid):
            # The first time, and when someone made it again since.
            reason = self._not_theirs(intent, found)
            if reason is not None:
                return reason
            self.driver.delete(intent.namespace, name, intent.workload_class, found, volumes=True)
            self.going.pop(intent.intent_id, None)
            deletion.asked, deletion.unit_uid = True, found.uid
            return found.left or "looking once more"
        return found.left

    # -- watching ---------------------------------------------------------------

    def _report_status(self, tracked: TrackedWorkload) -> bool:
        """Report the phase if it changed. True when the workload has ended
        and can go."""
        looked_at = self.monotonic()
        status = self.driver.status(tracked.namespace, tracked.name, tracked.workload_class)
        if tracked.workload_class == "ephemeral" and status.unit_uid != tracked.job_uid:
            self._job_gone(tracked.intent_id, None, tracked)
            if status.phase != "absent":
                return False  # another Job took its place
        tracked.pod_seen = tracked.pod_seen or status.pod_uid is not None
        if self._still_earlier(tracked, status, looked_at) is not None:
            return False  # as in `_confirm`; reported on the tick after they went
        # A generation that may be offered again keeps its Job, and its place
        # here if the Job is gone: without either it would be started again.
        since = max(tracked.offered_at, self._offers_known_since)
        acked = tracked.acked or self.monotonic() - since >= _UNOFFERED_SECONDS
        if status.phase == "absent" and tracked.workload_class == "ephemeral" and not acked:
            return False
        ended = status.terminal and acked
        # One phase, but another pod or environment: the hub gives work only to
        # the pod whose environment it was told.
        environment = ((status.pod_uid, status.environment)
                       if status.environment is not None else None)
        if status.phase == tracked.last_phase and environment in (
                None, tracked.reported_environment):
            return ended
        # A refused report does not hold back the next phase's.
        report = ("report", (tracked.intent_id, tracked.generation, status.phase))
        if self._is_held(*report):
            return False
        if status.terminal and tracked.workload_class == "ephemeral":
            # Before the report: on it the hub ends every run still open here
            # as `interrupted`, one that has finished included. A Job past its
            # deadline counts as failed while its pod is still shutting down,
            # so the agent may yet answer. Once the pod is gone nothing can be
            # read any more, and `interrupted` is all that can be said.
            if not self._drain_runs(_key(tracked)):
                return False  # reported on a later tick, after its runs' end
        full = Observation(
            generation=tracked.generation,
            attempt=tracked.attempt,
            phase=status.phase,
            reason=status.reason,
            started_at=_iso(status.started_at),
            finished_at=_iso(status.finished_at),
            exit_code=status.exit_code,
            oom_killed=status.oom_killed,
            k8s_namespace=tracked.namespace,
            pod_uid=status.pod_uid,
            environment_sha256=status.environment and status.environment.mounted_sha256,
            network_level=status.environment and status.environment.network_level,
        )
        bare = Observation(tracked.generation, tracked.attempt, status.phase)
        try:
            _send_or_reduced(f"the status of {tracked.name}",
                             functools.partial(self._observe, tracked), full, bare)
        except HubRefused as exc:
            if exc.status_code in _ITEM_REFUSALS:
                self._hold(*report)
            raise
        self._went_well(*report)
        tracked.last_phase = status.phase
        tracked.reported_environment = environment or tracked.reported_environment
        return ended

    def watch(self) -> None:
        for key, tracked in sorted(self.workloads.items(),
                                   key=lambda item: self._slow_last(item[0])):
            intent_id = tracked.intent_id
            if self._is_held("workload", intent_id):
                continue
            try:
                ended = self._report_status(tracked)
                if tracked.clears_environments:
                    tracked.clears_environments = not self.driver.clear_environments(
                        tracked.namespace, tracked.name)
            except HubUnavailable:
                raise
            except HubRefused as exc:
                if exc.status_code not in _ITEM_REFUSALS:
                    raise
                logger.warning("watching %s failed: %s", tracked.name, exc)
                continue
            except SpawnOperationFailed as exc:
                logger.warning("watching %s failed: %s", tracked.name, exc)
                continue
            except Exception:  # noqa: BLE001 - one item's, whatever it is
                self._unforeseen("workload", intent_id)
                continue
            self._went_well("workload", intent_id)
            if tracked.last_phase == "absent":
                self.workloads.pop(key, None)
            elif ended and tracked.workload_class == "ephemeral":
                # The hub has the runs' last events and the final report (the
                # call above returned), so the Job can go. Its backstop TTL
                # covers a spoke that dies between the two.
                try:
                    found = self.driver.look(tracked.namespace, tracked.name, "ephemeral",
                                             pods=False)
                    if found.uid not in (None, tracked.job_uid):
                        continue  # another Job took its place
                    self.driver.delete(tracked.namespace, tracked.name, "ephemeral", found)
                except SpawnOperationFailed as exc:
                    logger.warning("deleting %s failed, retrying next tick: %s", tracked.name, exc)
                    continue
                self._job_gone(intent_id, None, tracked)
                self.workloads.pop(key, None)

    # -- deliveries -------------------------------------------------------------

    def _settle(
        self,
        delivery: ClaimedDelivery,
        status: str,
        detail: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        """Settle, or keep it (with its result) to retry on the next tick. A
        hub that says the delivery is gone (404), or the settle invalid (422),
        or the lease no longer this spoke's (409), ends it."""
        key = _delivery_key(delivery)
        try:
            self.hub.settle(delivery, status, detail, result)
            self.pending_settles.pop(key, None)
        except LeaseLost:
            self.pending_settles.pop(key, None)
            logger.info("delivery %s: lease lost before settling", delivery.delivery_id)
        except HubRefused as exc:
            if exc.status_code not in _ITEM_REFUSALS:
                self.pending_settles[key] = PendingSettle(delivery, status, detail, result)
                raise
            self.pending_settles.pop(key, None)
            logger.warning("delivery %s: the hub refused the settle: %s",
                           delivery.delivery_id, exc)
        except HubUnavailable:
            self.pending_settles[key] = PendingSettle(delivery, status, detail, result)
            raise

    def retry_settles(self) -> None:
        for key, pending in list(self.pending_settles.items()):
            delivery_id = pending.delivery.delivery_id
            if self._is_held("settle", delivery_id):
                continue
            try:
                self._settle(pending.delivery, pending.status, pending.detail, pending.result)
                self._went_well("settle", delivery_id)
            except HubUnavailable:
                # The hub may be down, or fail on this one alone: next time
                # the others go first.
                self._hold("settle", delivery_id)
                raise
            except HubRefused:
                raise
            except Exception:  # noqa: BLE001 - one item's, whatever it is
                self.pending_settles.pop(key, None)
                self._unforeseen("settle", delivery_id)

    def handle_delivery(self, delivery: ClaimedDelivery) -> None:
        key = _delivery_key(delivery)
        pending = self.pending_settles.get(key)
        if pending is not None:
            # Offered again while its settle was outstanding: settle it now,
            # under the new lease, without forwarding it again.
            pending.delivery = delivery
            self._settle(delivery, pending.status, pending.detail, pending.result)
            return
        if key in self.sent_once:
            # Already sent once: settle it as it was settled, never send again.
            status, detail = self.sent_once[key]
            self._settle(delivery, status, detail)
            return
        if (
            delivery.at_most_once
            and delivery.lease_expires_at is not None
            and delivery.lease_expires_at <= self.clock()
        ):
            # Its lease is gone, here or while it waited for a tick with time:
            # the hub may already count it uncertain.
            self._settle(delivery, "rejected", "lease_expired")
            return
        if delivery.kind == "resolve":
            # Needs no agent: resolved here, against this spoke's allowlist.
            self._resolve(delivery)
            return
        if delivery.kind == "launch" and delivery.credentials is None:
            self._settle(delivery, "rejected",
                         "refused: a launch is never forwarded without its credentials")
            return
        tracked = self.workloads.get(_key(delivery))
        if tracked is None:
            if any(intent_id == delivery.intent_id for _, intent_id in self.workloads):
                logger.warning("delivery %s is for organization %s, but the workload of its intent"
                               " is another one's", delivery.delivery_id, delivery.organization_id)
            self._settle(delivery, "rejected", "no workload for this intent on this spoke")
            return
        works = delivery.kind in (*_TURN_KINDS, "resume")
        if works:
            # Only to a pod of the generation it is meant for. The hub may
            # know a later one than this spoke was given.
            endpoint = self.driver.work_endpoint(tracked.namespace, tracked.name,
                                                 tracked.workload_class, delivery.generation)
        else:
            endpoint = self.driver.endpoint(tracked.namespace, tracked.name)
        token = self._token(tracked)
        if tracked.mislabelled:
            self._settle(delivery, "rejected",
                         "not forwarded: the workload does not carry its organization's label")
            return
        if endpoint is None or token is None:
            if delivery.at_most_once:
                self._settle(delivery, "rejected", "the agent is not running; not forwarded")
            # Otherwise leave it: the hub offers it again once the lease ends.
            return
        policy = self.config.namespaces.get(tracked.namespace)
        if policy is not None and policy.runtime_class is not None:
            # A unit applied before the namespace was pinned keeps the pod
            # template it had: it gets no work until it is applied again.
            actual = self.driver.runtime_class(tracked.namespace, tracked.name,
                                               tracked.workload_class)
            if actual != policy.runtime_class and works:
                self._settle(delivery, "rejected",
                             "refused: the agent does not run under RuntimeClass"
                             f" '{policy.runtime_class}', which its namespace requires")
                return
        try:
            # Before the turn: resolving is the spoke's own time, no agent's.
            snapshot = (self._check_environment(delivery, tracked)
                        if delivery.kind == "launch" else None)
            with self._turn(_key(delivery), "once" if delivery.at_most_once else "work"):
                forwarded = self._forward(delivery, tracked, endpoint, token, snapshot)
        except _NoTimeLeft:
            # Offered again by the hub, except one that may be sent only once:
            # that one waits here while its lease lasts.
            if delivery.at_most_once:
                self.waiting[key] = delivery
            return
        except AgentOutcomeUnknown as exc:
            if delivery.at_most_once:
                self._remember(delivery, "uncertain", f"forwarded once, outcome unknown: {exc}")
            return
        except _Invalid as exc:
            self._settle(delivery, "rejected", str(exc))
            return
        except AgentRejected as exc:
            # It reached the agent: an at-most-once one is never sent again.
            settle = self._remember if delivery.at_most_once else self._settle
            settle(delivery, "rejected", f"the agent refused it: {exc}")
            return
        except AgentUnreachable as exc:
            if delivery.at_most_once:
                self._settle(delivery, "rejected", f"not forwarded: {exc}")
            return
        if delivery.credentials and isinstance(delivery.credentials.get("model"), dict):
            # The agent now holds this token; refresh it before it expires.
            tracked.model_expires_at = _model_expiry(delivery.credentials["model"])
            tracked.model_retry_at = None
        if forwarded.turn is not None and delivery.kind in ("turn", "answer"):
            # Dispatched now; its record goes up when the turn has finished.
            instance, turn_id = forwarded.turn
            self.pending_results[key] = PendingTurnResult(
                organization_id=delivery.organization_id,
                delivery_id=delivery.delivery_id, intent_id=delivery.intent_id,
                instance=instance, turn_id=turn_id)
        if delivery.at_most_once:
            self._remember(delivery, "accepted", forwarded.detail)
            return
        self._settle(delivery, "accepted", forwarded.detail, forwarded.result)

    def _resolve(self, delivery: ClaimedDelivery) -> None:
        """A `resolve` (MiraRun ADR-050 Decision 4): check the EDF against the
        namespace's `edf` allowlist, then resolve it with miragen's own
        resolver. Settled `accepted` with the outcome either way; `rejected`
        only when the delivery itself is unusable."""
        payload = delivery.payload
        if payload.get("check") == "environment":
            self._check_start(delivery)
            return
        tracked = self.workloads.get(_key(delivery))
        # The tracked workload's namespace when there is one; otherwise the
        # one the hub names, only if this spoke serves it for that tenant.
        namespace = tracked.namespace if tracked is not None else payload.get("namespace")
        policy = self.config.namespaces.get(namespace) if isinstance(namespace, str) else None
        if policy is None or delivery.organization_id not in policy.organizations:
            self._settle(delivery, "rejected",
                         "the namespace is not served by this spoke for this tenant")
            return
        document = payload.get("edf")
        expected = payload.get("source_sha256")
        instructions = payload.get("instructions")
        if not isinstance(document, dict) or not isinstance(expected, str):
            self._settle(delivery, "rejected", "payload.edf or payload.source_sha256 is missing")
            return
        if source_sha256(document) != expected:
            # Echoing the hub's hash is the spoke's word that it resolved this
            # very document (the change reviewer's credential rests on it).
            self._settle(delivery, "rejected", "the EDF does not match its source_sha256")
            return
        try:
            result = environment_result(
                check_environment(document, policy.environment), expected
            ) if is_environment(document) else resolution_result(
                resolve_allowed(
                    document, policy.edf,
                    instructions=instructions if isinstance(instructions, str) else None),
                expected)
        except EdfRefused as exc:
            self._settle(delivery, "accepted", f"invalid: {exc}"[:1024],
                         {"resolution": "invalid", "errors": exc.errors})
            return
        self._settle(delivery, "accepted", f"resolved {result['resolved']['sha256'][:12]}",
                     result)

    def _check_start(self, delivery: ClaimedDelivery) -> None:
        """Whether this spoke would start the agent with an environment the
        hub has not given it yet (MiraRun ADR-066 Decision 2): what a start is
        refused for, by the same code, as far as this spoke's configuration
        says. Nothing is kept or changed. The answer repeats the generation
        and the hash, so that it can't be taken for another question's."""
        asked, offered = delivery.payload.get("intent"), delivery.payload.get("environment")
        try:
            if not isinstance(offered["sha256"], str):
                raise TypeError("sha256")
            intent = ClaimedIntent.from_json({
                "profile_name": "", "profile_sha256": "", "profile_yaml": "", **asked,
                "organization_id": str(delivery.organization_id),
                "intent_id": str(delivery.intent_id), "attempt": delivery.attempt,
                "desired_state": "running", "environment": offered})
        except (KeyError, TypeError, ValueError, AttributeError):
            self._settle(delivery, "rejected", "the question about an environment can't be read")
            return
        reason = self._start_refused(intent) or self._offered_environment(intent)[1]
        answer = {"check": "environment", "generation": intent.generation,
                  "environment_sha256": offered["sha256"], "accepted": reason is None}
        if reason is not None:
            answer["reason"] = reason[:1024]
        self._settle(delivery, "accepted", "it would start" if reason is None
                     else f"it would not start: {reason}"[:1024], answer)

    def _check_environment(self, delivery: ClaimedDelivery, tracked: TrackedWorkload) -> str | None:
        """A launch's `environment` (ADR-050 D4): re-resolve its EDF under the
        workload's namespace allowlist as it is now, and refuse the launch if
        it is no longer allowed or resolves to another hash. The agent runs
        its own profile, not the EDF's, so the launch is also refused when the
        two name different models, as the daemon's run-launch route does
        (`contract._compatibility`). The resolved hash goes back as the
        launch's snapshot. A hub from before this sends none, and nothing is
        checked."""
        environment = delivery.payload.get("environment")
        if environment is None:
            return None
        if not isinstance(environment, dict):
            raise _Invalid("payload.environment is not an object")
        document, expected = environment.get("edf"), environment.get("resolved_sha256")
        if not isinstance(document, dict) or not isinstance(expected, str):
            raise _Invalid("payload.environment needs edf and resolved_sha256")
        policy = self.config.namespaces.get(tracked.namespace)
        try:
            resolved = resolve_allowed(document, policy.edf if policy is not None else None)
        except EdfRefused as exc:
            raise _Invalid(f"refused: the EDF is no longer allowed here: {exc}") from exc
        if resolved.sha256 != expected:
            raise _Invalid("refused: the EDF resolves to a different hash than the hub expects")
        model = profile_model(self.driver.profile_yaml(tracked.namespace, tracked.name))
        if model != resolved.resolved_profile["spec"]["model"]:
            raise _Invalid("refused: the agent's own profile does not name the EDF's model")
        return resolved.sha256

    def _remember(self, delivery: ClaimedDelivery, status: str, detail: str | None) -> None:
        self.sent_once[_delivery_key(delivery)] = (status, detail)
        while len(self.sent_once) > _SENT_ONCE_MEMORY:
            self.sent_once.popitem(last=False)
        self._settle(delivery, status, detail)

    def _forward(
        self, delivery: ClaimedDelivery, tracked: TrackedWorkload, endpoint: str, token: str,
        snapshot: str | None = None,
    ) -> _Forwarded:
        """Forward one delivery: the settle detail, a `launch`'s `result` for
        the hub (with the `snapshot` hash its environment was checked to), and
        a turn's (instance, id) to collect its record later."""
        payload = delivery.payload
        if delivery.kind in _TURN_KINDS:
            if len(delivery.idempotency_key) > TURN_KEY_MAX:
                raise _Invalid("the idempotency key is longer than the agent accepts")
            instance = payload.get("instance") or (
                f"r-{delivery.run_intent_id.hex[:24]}" if delivery.run_intent_id else None
            )
            prompt = payload.get("prompt")
            if not isinstance(instance, str) or not _INSTANCE.fullmatch(instance):
                raise _Invalid("payload.instance is missing or not an instance name")
            if not isinstance(prompt, str) or not prompt:
                raise _Invalid("payload.prompt is missing")
            accepted = self.agents.start_turn(
                endpoint, token,
                instance=instance,
                prompt=prompt,
                idempotency_key=delivery.idempotency_key,
                provenance=_mapping(payload.get("provenance")),
                mirarun=_mapping(payload.get("mirarun")),
                credentials=_turn_credentials(delivery.credentials),
            )
            turn_id = accepted.get("turn_id")
            if not isinstance(turn_id, str) or not _RUN_ID.fullmatch(turn_id):
                raise AgentOutcomeUnknown("the agent accepted the turn without a usable id")
            self._track_run(delivery, turn_id)
            detail = f"turn {turn_id}" + (" (duplicate)" if accepted.get("duplicate") else "")
            result = None
            if delivery.kind == "launch":
                # The hub's launch result: the run whose events follow.
                result = {
                    "run_id": turn_id,
                    "status": str(accepted.get("status") or "running"),
                    "duplicate": bool(accepted.get("duplicate", False)),
                }
                if snapshot is not None:
                    # The hub compares it with the hash it resolved.
                    result["snapshot_sha256"] = snapshot
            return _Forwarded(detail, result, (instance, turn_id))
        if delivery.kind == "discard":
            instance = payload.get("instance")
            if not isinstance(instance, str) or not _INSTANCE.fullmatch(instance):
                raise _Invalid("payload.instance is missing or not an instance name")
            self.agents.discard_instance(endpoint, token, instance=instance)
            return _Forwarded(None)
        if delivery.kind in ("resume", "abandon"):
            run_id = payload.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise _Invalid("payload.run_id is missing")
            if delivery.kind == "resume":
                body: dict[str, Any] = {}
                for key in ("prompt", "answer"):
                    if payload.get(key) is not None:
                        body[key] = payload[key]
                if not body:
                    raise _Invalid("resume needs payload.prompt or payload.answer")
                self.agents.control_run(endpoint, token, run_id, "resume", json=body)
            else:
                discard = bool(payload.get("discard_workspace", False))
                self.agents.control_run(endpoint, token, run_id, "abandon",
                                        params={"discard_workspace": str(discard).lower()})
            # Relay the run again: its new events, or its terminal status.
            self._track_run(delivery, run_id)
            return _Forwarded(None)
        raise _Invalid(f"unknown delivery kind '{delivery.kind}'")

    def _track_run(self, delivery: ClaimedDelivery, agent_run_id: str) -> None:
        if delivery.run_intent_id is None or not agent_run_id:
            return
        self.runs.setdefault(_run_key(delivery, agent_run_id), TrackedRun(
            organization_id=delivery.organization_id,
            run_intent_id=delivery.run_intent_id,
            intent_id=delivery.intent_id,
            agent_run_id=agent_run_id,
        ))

    # -- events -----------------------------------------------------------------

    def _pump(self, key: str, run: TrackedRun) -> bool:
        """Relay a bounded part of a run. True when more may be waiting."""
        tracked = self.workloads.get(_key(run))
        if tracked is None:
            self.runs.pop(key, None)
            return False
        endpoint = self.driver.endpoint(tracked.namespace, tracked.name)
        token = self._token(tracked)
        if endpoint is None or token is None:
            return False
        try:
            for _ in range(_MAX_STEPS_PER_TICK):
                if not self._relay_step(endpoint, token, key, run):
                    return False
                if self._turn_over():
                    break
            return True
        finally:
            self._limit_kept_pages(run)

    def _limit_kept_pages(self, run: TrackedRun) -> None:
        """Drop the page this run keeps for a later tick if all kept pages are
        then too heavy together. It is read again in a smaller part, so that a
        slow agent's run still gets on."""
        if run.page is None:
            return
        if not run.page_weight:
            run.page_weight = _weight(run.page)
        others = sum(other.page_weight for other in self.runs.values()
                     if other is not run and other.page is not None)
        if others + run.page_weight > _KEPT_PAGES_WEIGHT:
            run.page = None
            run.page_limit = max(1, run.page_limit // 2)

    def _sink(self) -> EventSink:
        if self.events is None:
            raise RuntimeError("the spoke has no event sink")
        return self.events

    def _push(self, run: TrackedRun, record: dict[str, Any], page: dict[str, Any]) -> int:
        return self._by_hub(
            lambda: self._sink().push_events(run.run_intent_id, record, page))

    def _relay_step(self, endpoint: str, token: str, key: str, run: TrackedRun) -> bool:
        """One request to the agent and what follows from it. False when
        nothing is left to do now. What was read stays on the run, so that an
        agent slow enough to answer only once per tick is relayed all the same.

        A page of events goes up with the run's record. When a page is empty,
        the record says whether the run has stopped. The run may have written
        its last events between those two, so one more page is read then, and
        only when that is empty too does the stopped record go up once more:
        the hub sees the terminal status even when the run's last event came
        before it.

        The cursor follows the hub's answer (`last_event_sequence`): the hub
        skips events it already has, so the spoke resumes from the hub's
        position rather than its own. A 413 halves the page size for good, and
        a request without an answer or a page larger than the spoke takes for
        a while, down to one event. An event too big to send alone goes up as
        its envelope, and one too big even to read as a note that it was
        there."""
        if run.page is None and not run.caught_up:
            try:
                page = self.agents.events(endpoint, token, run.agent_run_id,
                                          after=run.after, limit=run.page_limit)
            except AgentAnswerTooLarge:
                if run.page_limit > 1:
                    run.page_limit = max(1, run.page_limit // 2)
                    return True
                page = _unread_event(run)
            except AgentOutcomeUnknown:
                run.page_limit = max(1, run.page_limit // 2)
                raise
            if page.get("events"):
                run.page, run.page_weight, run.stopped = _capped(page), 0, None
                return True
            next_after = page.get("next_after")
            if isinstance(next_after, int):
                run.after = next_after
            if page.get("has_more"):
                return True
            if run.stopped is None:
                run.caught_up = True
                return True
            self._push(run, run.stopped, _empty_page(run.stopped, run.after))
            self.runs.pop(key, None)
            return False
        record = self.agents.run_record(endpoint, token, run.agent_run_id)
        if run.page is None:
            run.caught_up = False
            if record is None or record.get("status") not in STOPPED_RUN_STATUSES:
                return False
            run.stopped = record
            return True
        if record is None:
            raise AgentRejected(404, "the agent has no record of the run")
        page = run.page
        try:
            run.after = self._push(run, record, page)
        except HubRefused as exc:
            run.page = None  # read again, in case it was the page
            if exc.status_code == 413 and run.page_limit > 1:
                run.page_limit = run.page_limit_max = max(1, run.page_limit // 2)
                return True
            raise
        run.page = None
        run.page_limit = min(run.page_limit * 2, run.page_limit_max)
        return True

    def relay(self) -> None:
        """Relay events and post finished turns' records, in one pass: a
        prompt workload before a slow one, and within a workload the item
        that has waited longest first. No run waits for good behind another
        run, and no result behind events."""
        items: list[tuple[TrackedRun | PendingTurnResult, Callable[[], None]]] = [
            (run, functools.partial(self._relay_run, key, run))
            for key, run in self.runs.items()]
        items += [
            (pending, functools.partial(self._post_result, pending))
            for pending in self.pending_results.values()]
        for item, handle in sorted(
                items, key=lambda item: (*self._slow_last(_key(item[0])), item[0].asked_at)):
            if self._turns.hub <= 0:
                self._turns.left_out.add(_key(item))
                continue
            handle()

    @contextmanager
    def _item_turn(self, item: TrackedRun | PendingTurnResult) -> Iterator[None]:
        """The workload's turn, spent on one of its items. An item whose
        request was cut short by a small remainder keeps its place in line."""
        with self._turn(_key(item)) as seconds:
            before, item.asked_at = item.asked_at, self.monotonic()
            try:
                yield
            except (AgentOutcomeUnknown, AgentUnreachable):
                if seconds < self.config.agent_timeout_seconds:
                    item.asked_at = before
                raise

    def _relay_run(self, key: str, run: TrackedRun) -> None:
        if self._is_held("run", key):
            return
        try:
            with self._item_turn(run):
                self._pump(key, run)
            self._went_well("run", key)
        except _NoTimeLeft:
            return
        except HubUnavailable:
            # The hub may be down, or fail on this run's page alone: next
            # time the others go first.
            self._hold("run", key)
            raise
        except HubRefused as exc:
            if exc.status_code == 404:
                # The hub has no such run for this spoke: stop relaying it.
                self.runs.pop(key, None)
            elif exc.status_code not in _ITEM_REFUSALS:
                raise
            else:
                self._hold("run", key)
            logger.warning("relaying events of %s: %s", run.agent_run_id, exc)
        except (AgentRejected, AgentUnreachable, AgentOutcomeUnknown,
                SpawnOperationFailed) as exc:
            logger.warning("relaying events of %s failed: %s", run.agent_run_id, exc)
        except Exception:  # noqa: BLE001 - one item's, whatever it is
            self._unforeseen("run", key)

    def refresh_model_tokens(self) -> None:
        """Refresh each live workload's model token before it expires and
        hand it to the agent. The hub mints at most once a minute per
        workload: a 429 waits that minute. A workload the hub no longer knows
        (404) stops being refreshed. Tokens are never logged."""
        now = self.clock()
        for tracked in sorted(self.workloads.values(),
                              key=lambda tracked: self._slow_last(_key(tracked))):
            if tracked.model_expires_at is None or tracked.last_phase in _ENDED_PHASES:
                continue
            if tracked.model_retry_at is not None and now < tracked.model_retry_at:
                continue
            unpushed_expiry = _model_expiry(tracked.model_unpushed) \
                if tracked.model_unpushed is not None else None
            if unpushed_expiry is not None and unpushed_expiry <= now:
                # Never hand over a stale token: mint a fresh one instead.
                tracked.model_unpushed = None
            if tracked.model_unpushed is None and \
                    now < tracked.model_expires_at - _MODEL_REFRESH_MARGIN:
                continue
            try:
                if tracked.model_unpushed is None:
                    tracked.model_unpushed = self.hub.refresh_model_token(
                        tracked.organization_id, tracked.intent_id)
                endpoint = self.driver.endpoint(tracked.namespace, tracked.name)
                token = self._token(tracked)
                if endpoint is None or token is None:
                    tracked.model_retry_at = now + _MODEL_PUSH_RETRY
                    continue
                with self._turn(_key(tracked)):
                    self.agents.put_model_credential(endpoint, token, tracked.model_unpushed)
                tracked.model_expires_at = _model_expiry(tracked.model_unpushed)
                tracked.model_unpushed = None
                tracked.model_retry_at = None
            except _NoTimeLeft:
                continue  # minted already: handed over on a later tick
            except HubUnavailable:
                raise
            except HubRefused as exc:
                if exc.status_code == 429:
                    tracked.model_retry_at = now + _MODEL_MINT_INTERVAL
                elif exc.status_code == 404:
                    tracked.model_expires_at = None
                elif exc.status_code not in _ITEM_REFUSALS:
                    raise
                # Only the workload's name and an HTTP status: no credential.
                logger.warning("model access refresh for %s: the hub answered %s",
                               tracked.name, exc.status_code)
            except (AgentRejected, AgentUnreachable, AgentOutcomeUnknown,
                    SpawnOperationFailed) as exc:
                tracked.model_retry_at = now + _MODEL_PUSH_RETRY
                # Only the workload's name and an exception's type name.
                logger.warning("model access hand-over to %s failed: %s",
                               tracked.name, type(exc).__name__)
            except Exception as exc:  # noqa: BLE001 - one item's, whatever it is
                tracked.model_retry_at = now + _MODEL_MINT_INTERVAL
                # No traceback: its message could hold the token.
                logger.error("model access for %s failed in an unforeseen way: %s",
                             tracked.name, type(exc).__name__)

    def _post_result(self, pending: PendingTurnResult) -> None:
        """Post a finished turn's record. A turn still running stays; one the
        agent or the hub no longer knows (404, 409) is dropped. A record the
        hub refuses as invalid or too large goes up once more, reduced, so the
        caller learns how the turn ended."""
        key, delivery_id = _delivery_key(pending), pending.delivery_id
        if self._is_held("result", delivery_id):
            return
        tracked = self.workloads.get(_key(pending))
        if tracked is None:
            self.pending_results.pop(key, None)
            return
        try:
            endpoint = self.driver.endpoint(tracked.namespace, tracked.name)
            token = self._token(tracked)
            if endpoint is None or token is None:
                return
            with self._item_turn(pending):
                record = self.agents.get_turn(endpoint, token, instance=pending.instance,
                                              turn_id=pending.turn_id)
            if record is None:
                self.pending_results.pop(key, None)
                return
            if record.get("status") == "running":
                return
            self._by_hub(functools.partial(
                _send_or_reduced, f"the result of turn {pending.turn_id}",
                functools.partial(self.hub.post_turn_result, delivery_id),
                record, _reduced(record)))
            self.pending_results.pop(key, None)
            self._went_well("result", delivery_id)
        except _NoTimeLeft:
            return
        except HubUnavailable:
            self._hold("result", delivery_id)
            raise
        except HubRefused as exc:
            if exc.status_code in (404, 409):
                self.pending_results.pop(key, None)
            elif exc.status_code not in _ITEM_REFUSALS:
                raise
            else:
                self._hold("result", delivery_id)
            logger.warning("the result of turn %s (delivery %s): %s",
                           pending.turn_id, delivery_id, exc)
        except AgentAnswerTooLarge as exc:
            self._hold("result", delivery_id)
            logger.warning("reading turn %s failed: %s", pending.turn_id, exc)
        except (AgentRejected, AgentUnreachable, AgentOutcomeUnknown,
                SpawnOperationFailed) as exc:
            logger.warning("reading turn %s failed: %s", pending.turn_id, exc)
        except Exception:  # noqa: BLE001 - one item's, whatever it is
            self._unforeseen("result", delivery_id)

    def _drain_runs(self, workload: _Key) -> bool:
        """Before a workload goes, relay what its runs still have: nothing can
        read it afterwards. False when that needs a later tick, and the
        workload must wait for it. True when nothing is left: each run was
        relayed to its end, can no longer be asked for, or has had
        `_DRAIN_TOTAL_SECONDS`."""
        runs = [(key, run) for key, run in self.runs.items() if _key(run) == workload]
        if not runs:
            return True
        if self._turns.hub <= 0:
            self._turns.left_out.add(workload)
            return False
        waiting = False
        try:
            with self._turn(workload, "drain"):
                for key, run in runs:
                    if self._turn_over():
                        return False  # the rest was not asked: a later tick
                    started, hub_before = self.monotonic(), self._turns.hub
                    if self._drain_run(key, run):
                        continue
                    run.draining += max(
                        0.0, self.monotonic() - started - (hub_before - self._turns.hub))
                    run.draining += 1.0  # one that fails at once is not asked for good
                    if run.draining < _DRAIN_TOTAL_SECONDS:
                        waiting = True
                        continue
                    logger.warning("draining events of %s: given up at event %s",
                                   run.agent_run_id, run.after)
                    self.runs.pop(key, None)
        except _NoTimeLeft:
            return False
        return not waiting

    def _drain_run(self, key: str, run: TrackedRun) -> bool:
        """True when nothing more will come of the run here."""
        try:
            position = None
            # A hub whose cursor stands still would be asked for good.
            while position != (run.after, run.page_limit):
                position = (run.after, run.page_limit)
                if not self._pump(key, run):
                    break
                if self._turn_over():
                    return False
        except HubRefused as exc:
            # 413 included: one event is too large even alone. Raised, it
            # would keep this workload from ever being reported ended.
            if exc.status_code not in _ITEM_REFUSALS:
                raise
            logger.warning("draining events of %s: %s", run.agent_run_id, exc)
        except AgentOutcomeUnknown as exc:
            logger.warning("draining events of %s: %s", run.agent_run_id, exc)
            return False
        except (AgentRejected, AgentUnreachable, SpawnOperationFailed) as exc:
            if isinstance(exc, AgentUnreachable) and self._turn_over():
                return False  # out of time, which says nothing about the agent
            logger.warning("draining events of %s failed: %s", run.agent_run_id, exc)
        except HubUnavailable:
            raise
        except Exception:  # noqa: BLE001 - one item's, whatever it is
            # Tried again, for as long as `_drain_runs` gives a run.
            self._unforeseen("run", key)
            return False
        self.runs.pop(key, None)
        return True


def _key(item: ClaimedIntent | ClaimedDelivery | TrackedWorkload | TrackedRun | PendingTurnResult,
         ) -> _Key:
    return item.organization_id, item.intent_id


def _delivery_key(item: ClaimedDelivery | PendingTurnResult) -> _Key:
    return item.organization_id, item.delivery_id


def _run_key(item: ClaimedDelivery | OpenRun, agent_run_id: str) -> str:
    return f"{item.organization_id}/{item.intent_id}/{agent_run_id}"


def _iso(value: str | None) -> str | None:
    """A Kubernetes timestamp as the hub's datetime, or None: a malformed one
    must not cost the whole observation."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).isoformat()


def _send_or_reduced(what: str, send: Callable[[Any], None], full: Any, reduced: Any) -> None:
    """`send` a report in full, or `reduced` if the hub refuses that as invalid
    or too large. None is a report that has nothing to leave out."""
    try:
        send(full)
    except HubRefused as exc:
        if exc.status_code not in _UNFIT or reduced is None:
            raise
        logger.warning("the hub refused %s; it goes up again reduced: %s", what, exc)
        send(reduced)


def _reduced(record: dict[str, Any]) -> dict[str, Any] | None:
    """A turn's record cut down to how it ended, what it cost and as much of
    the reply as fits. `truncated` marks it, as on an event, and `omitted`
    names every field that was left out or cut. None when there is none."""
    out = {key: record[key] for key in _RECORD_KEYS if key in record}
    if isinstance(error := record.get("error"), str):
        out["error"] = error[:_MAX_REDUCED_ERROR_CHARS]
    if isinstance(output := record.get("output"), str):
        out["output"] = _cut(output, _MAX_REDUCED_OUTPUT_BYTES)
    omitted = [key for key, value in record.items()
               if value and key != "usage" and out.get(key) != value]
    if isinstance(usage := record.get("usage"), dict):
        out["usage"] = {k: v for k, v in usage.items() if k != "calls"}
        if usage.get("calls"):
            omitted.append("usage.calls")
    return {**out, "truncated": True, "omitted": sorted(omitted)} if omitted else None


def _cut(text: str, limit: int) -> str:
    """The longest start of `text` that is at most `limit` bytes the way the
    hub counts them: as JSON, where one character can take twelve."""
    return text[:bisect_right(range(1, len(text) + 1), limit,
                              key=lambda n: len(json.dumps(text[:n])))]


def _unread_event(run: TrackedRun) -> dict[str, Any]:
    """A page in place of one event the spoke cannot take: that it was there,
    so the run goes on after it. Sequences are contiguous (miragen/events.py),
    so its number is known."""
    seq = run.after + 1
    logger.warning("event %s of %s is larger than the spoke takes; passed on without its"
                   " content", seq, run.agent_run_id)
    return {"run_id": run.agent_run_id, "count": 1, "next_after": seq, "has_more": True,
            "events": [{"seq": seq, "schema": EVENT_SCHEMA, "type": "event.unread",
                        "ts": datetime.now(UTC).isoformat(), "truncated": True}]}


def _weight(page: dict[str, Any]) -> int:
    """About how many bytes a page takes in memory: its text, and 64 for each
    value, counted by the characters that separate them."""
    text = json.dumps(page, default=str)
    return len(text) + 64 * (text.count(",") + text.count("[") + text.count("{"))


def _capped(page: dict[str, Any]) -> dict[str, Any]:
    """The page, with any single event too big to send replaced by its
    envelope and `truncated: true`."""
    events = page.get("events") or []
    capped = []
    changed = False
    for event in events:
        if isinstance(event, dict) and len(json.dumps(event, default=str)) > _MAX_EVENT_BYTES:
            changed = True
            capped.append({**{k: event[k] for k in _ENVELOPE_KEYS if k in event},
                           "truncated": True})
        else:
            capped.append(event)
    return {**page, "events": capped} if changed else page


def _turn_credentials(minted: dict[str, Any] | None) -> dict[str, Any] | None:
    """The hub's minted credentials as the agent's `TurnCredentials`.

    The base tier finds a run-scoped MCP credential by the environment
    variable its capability names (`bearer_token_env`), so `secret_env` must
    be keyed by that name. Values keyed by EDF binding name (`secrets`) cannot
    be placed by the agent: refused, never dropped silently."""
    if not minted:
        return None
    secret_env = minted.get("secret_env") or {}
    if minted.get("secrets") and not secret_env:
        raise _Invalid(
            "the run's credentials are keyed by binding name; a base-tier turn "
            "needs them keyed by environment variable (secret_env)"
        )
    out: dict[str, Any] = {}
    if secret_env:
        out["secret_env"] = dict(secret_env)
    if minted.get("repositories"):
        # Forwarded so the agent refuses them loudly (no base-tier checkout).
        out["repositories"] = dict(minted["repositories"])
    if isinstance(minted.get("model"), dict):
        # The workload's model token: never secret_env, which is a run's.
        out["model"] = dict(minted["model"])
    return out or None


def _model_expiry(credential: dict[str, str]) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(credential["expires_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _empty_page(record: dict[str, Any], after: int) -> dict[str, Any]:
    return {
        "run_id": record.get("run_id"),
        "count": 0,
        "events": [],
        "next_after": after,
        "has_more": False,
    }


class _Invalid(Exception):
    """The delivery itself is malformed; it is settled `rejected`."""


def _mapping(value: object) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, dict) else None
