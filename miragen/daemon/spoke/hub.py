"""The spoke's side of the hub's pull API (MiraRun ADR-045 §2).

Every call is the spoke's, outbound. The hub never calls a spoke. The
routes and bodies are MiraRun's `/api/spoke/v1/*` contract:

- `POST intents/claim` → `{"intents": [...]}`: intents addressed to this
  spoke whose current generation it has not acknowledged, each under a lease
  (`attempt`, `lease_expires_at`);
- `POST intents/{org}/{intent}/ack` `{generation, attempt}` → 204: the
  generation is applied. Only under the live lease and only for the leased
  generation; 409 means the lease is no longer this spoke's;
- `POST intents/{org}/{intent}/observations` → 204: what the cluster says
  (a claim, kept as it was said);
- `POST deliveries/claim` → `{"deliveries": [...]}`;
- `POST deliveries/{org}/{delivery}/settle` `{attempt, status, detail}`;
- `POST runs/{run_intent}/events` `{run, events}` → the hub's projection:
  the agent's own run record and one of its event pages, both unchanged.
  That route is the newest part of the contract, so it sits behind its own
  small interface (`EventSink`) and one constant.

Both claim routes long-poll: `wait_seconds` (at most 25) lets the hub hold
the request until work appears.

Settling a delivery means "dispatched", never "finished". A `turn` or
`answer` is settled `accepted` once the agent has taken it. When the turn
finishes, its record goes up separately, to `deliveries/{id}/result`
(idempotent, accepted after the lease has expired).

The contract is MiraRun's published `docs/contracts/spoke-api/openapi.json`
(a copy the tests validate against is in `tests/contracts/`). Two routes:
- `TURN_RESULT_ROUTE`: `POST`, body `{"result": <the agent's turn record, or
  a reduced one after a refusal>}`.
  The same reply again is 200 and a different one is 409; it is accepted
  after the settle, and after the lease has expired;
- `OPEN_RUNS_ROUTE`: `GET`, the spoke's accepted, unfinished runs, with the
  hub's cursor for each, so a restarted spoke resumes relaying;
- `HEARTBEAT_ROUTE`: `POST`, what the spoke says about itself (version,
  address, served namespaces, capabilities, start time), at start and every
  `heartbeat.interval_seconds`. A hub that answers 404 has no such route.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

import httpx

from miragen.daemon.spoke.redact import scrub
from miragen.daemon.spoke.wire import Unsendable, encode

logger = logging.getLogger(__name__)

API_PREFIX = "/api/spoke/v1"
# The hub route that takes a run's event page. Kept in one place: the hub
# side lands separately and its name may still change.
RUN_EVENTS_ROUTE = API_PREFIX + "/runs/{run_intent_id}/events"
MAX_CLAIM_WAIT_SECONDS = 25
TURN_RESULT_ROUTE = API_PREFIX + "/deliveries/{delivery_id}/result"
OPEN_RUNS_ROUTE = API_PREFIX + "/runs/open"
MODEL_TOKEN_ROUTE = API_PREFIX + "/workloads/{organization_id}/{intent_id}/token"
# What the spoke says about itself (MiraRun ADR-050 Decision 3). A hub from
# before that route answers 404; the spoke then asks only now and then.
HEARTBEAT_ROUTE = API_PREFIX + "/heartbeat"
# Far below the client's own timeout, which covers a claim's long poll: a hub
# that hangs on the heartbeat must not hold up the claims behind it.
HEARTBEAT_TIMEOUT_SECONDS = 10.0


class HubUnavailable(Exception):
    """The hub could not be reached or answered unexpectedly; retry later."""


class HubRefused(Exception):
    """The hub refused this request (4xx). Retrying the same thing will not help."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code


class LeaseLost(HubRefused):
    """409 on an ack or a settle: this spoke no longer holds the lease."""


@dataclass(frozen=True)
class ClaimedIntent:
    organization_id: UUID
    intent_id: UUID
    product: str
    namespace: str
    workload_class: str
    principal: str
    generation: int
    desired_state: str
    instance_count: int
    profile_name: str
    profile_sha256: str
    profile_yaml: str
    grant_set: dict[str, Any]
    network_labels: dict[str, str]
    deadline_at: datetime | None
    trace_id: str | None
    attempt: int
    # The agent's environment (MiraRun ADR-066), `{sha256, document}`, as the
    # hub sent it; None for none. A hub that knows environments always says,
    # and one that does not leaves the field out. Never in a repr.
    environment: Any = field(default=None, repr=False)
    says_environment: bool = False

    @classmethod
    def from_json(cls, item: dict[str, Any]) -> ClaimedIntent:
        deadline = item.get("deadline_at")
        return cls(
            organization_id=UUID(item["organization_id"]),
            intent_id=UUID(item["intent_id"]),
            product=item["product"],
            namespace=item["namespace"],
            workload_class=item["workload_class"],
            principal=item["principal"],
            generation=int(item["generation"]),
            desired_state=item["desired_state"],
            instance_count=int(item["instance_count"]),
            profile_name=item["profile_name"],
            profile_sha256=item["profile_sha256"],
            profile_yaml=item["profile_yaml"],
            grant_set=dict(item.get("grant_set") or {}),
            network_labels={str(k): str(v) for k, v in (item.get("network_labels") or {}).items()},
            deadline_at=_timestamp(deadline) if deadline else None,
            trace_id=item.get("trace_id"),
            attempt=int(item["attempt"]),
            environment=item.get("environment"),
            says_environment="environment" in item,
        )


@dataclass(frozen=True)
class ClaimedDelivery:
    organization_id: UUID
    delivery_id: UUID
    intent_id: UUID
    kind: str
    idempotency_key: str
    at_most_once: bool
    payload: dict[str, Any]
    run_intent_id: UUID | None
    trace_id: str | None
    attempt: int
    lease_expires_at: datetime | None = None
    # A launch's run-scoped credentials, minted by the hub for this claim
    # only. Forwarded to the agent's turn, never stored, never in repr.
    credentials: dict[str, Any] | None = field(default=None, repr=False)
    # The workload's generation when the hub handed this over. None from a
    # hub that does not say.
    generation: int | None = None

    @classmethod
    def from_json(cls, item: dict[str, Any]) -> ClaimedDelivery:
        run_intent = item.get("run_intent_id")
        generation = item.get("generation")
        credentials = item.get("credentials")
        lease = item.get("lease_expires_at")
        return cls(
            organization_id=UUID(item["organization_id"]),
            delivery_id=UUID(item["delivery_id"]),
            intent_id=UUID(item["intent_id"]),
            kind=item["kind"],
            idempotency_key=item["idempotency_key"],
            at_most_once=bool(item["at_most_once"]),
            payload=dict(item.get("payload") or {}),
            run_intent_id=UUID(run_intent) if run_intent else None,
            trace_id=item.get("trace_id"),
            attempt=int(item["attempt"]),
            lease_expires_at=_timestamp(lease) if lease else None,
            credentials=dict(credentials) if isinstance(credentials, dict) else None,
            generation=int(generation) if generation is not None else None,
        )


@dataclass(frozen=True)
class Observation:
    generation: int
    attempt: int
    phase: str
    reason: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    oom_killed: bool | None = None
    k8s_namespace: str | None = None
    pod_uid: str | None = None
    # What the pod itself carries (MiraRun ADR-066).
    environment_sha256: str | None = None
    network_level: str | None = None

    def to_json(self) -> dict[str, Any]:
        body = {k: v for k, v in self.__dict__.items() if v is not None}
        if self.reason is not None:
            body["reason"] = self.reason[:255]
        return body


@dataclass(frozen=True)
class OpenRun:
    """A run the hub expects this spoke to relay, and how far it has it."""

    organization_id: UUID
    run_intent_id: UUID
    intent_id: UUID
    agent_run_id: str
    last_event_sequence: int


class EventSink(Protocol):
    def push_events(
        self, run_intent_id: UUID, run: dict[str, Any], page: dict[str, Any]
    ) -> int:
        """Hand one event page of a run to the hub, with the run's record.
        Both are the agent's own answers, unchanged: `GET /runs/{id}` (the
        projection needs its status, timings and usage) and
        `GET /runs/{id}/events?after=`. The hub skips events it already has
        and answers with its own cursor (`last_event_sequence`), which the
        spoke resumes from. An answer without one did not come from the hub:
        HubUnavailable, and the page is sent again."""


class HubClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 70.0,
        transport: httpx.BaseTransport | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )
        self._monotonic = monotonic
        self._unauthorized_since: float | None = None

    def _seen(self, response: httpx.Response) -> None:
        # Only a 401 says the spoke's own token is bad; any other answer
        # proves it still works. An unreachable hub says nothing either way.
        if response.status_code == 401:
            if self._unauthorized_since is None:
                self._unauthorized_since = self._monotonic()
        else:
            self._unauthorized_since = None

    def unauthorized_for(self) -> float:
        """Seconds the hub has answered every call with 401, 0 otherwise. The
        token is read once at start-up, so a revoked or rotated one only
        recovers through a restart, which re-reads the Secret's file."""
        if self._unauthorized_since is None:
            return 0.0
        return self._monotonic() - self._unauthorized_since

    def close(self) -> None:
        self._client.close()

    def _post(self, path: str, body: dict[str, Any], *, lease: bool = False,
              timeout: float | None = None) -> httpx.Response:
        try:
            content, replaced = encode(body)
        except Unsendable as exc:
            raise HubRefused(422, "not sent: the body cannot be written as JSON") from exc
        if replaced:
            # The path names the run or the delivery.
            logger.warning("body for %s: replaced %d characters or numbers that JSON cannot carry",
                           path, replaced)
        try:
            response = self._client.post(
                path, content=content, headers={"Content-Type": "application/json"},
                **({} if timeout is None else {"timeout": timeout}))
        except httpx.HTTPError as exc:
            raise HubUnavailable(type(exc).__name__) from exc
        self._seen(response)
        return _checked(response, lease=lease)

    def _get(self, path: str) -> httpx.Response:
        try:
            response = self._client.get(path)
        except httpx.HTTPError as exc:
            raise HubUnavailable(type(exc).__name__) from exc
        self._seen(response)
        return _checked(response, lease=False)

    def claim_intents(self, limit: int, *, wait_seconds: int = 0,
                      capabilities: Sequence[str] = ()) -> list[ClaimedIntent]:
        """`capabilities`: what a generation may need that this spoke can do.
        The hub hands one that needs more only to a claim that lists it, so
        it goes by the claim and not by an earlier heartbeat."""
        body = _claim_body(limit, wait_seconds)
        if capabilities:
            body["capabilities"] = list(capabilities)
        response = self._post(f"{API_PREFIX}/intents/claim", body)
        return [ClaimedIntent.from_json(item) for item in _json(response).get("intents") or []]

    def acknowledge(self, intent: ClaimedIntent) -> None:
        self._post(
            f"{API_PREFIX}/intents/{intent.organization_id}/{intent.intent_id}/ack",
            {"generation": intent.generation, "attempt": intent.attempt},
            lease=True,
        )

    def report(self, organization_id: UUID, intent_id: UUID, observation: Observation) -> None:
        self._post(
            f"{API_PREFIX}/intents/{organization_id}/{intent_id}/observations",
            observation.to_json(),
        )

    def claim_deliveries(self, limit: int, *, wait_seconds: int = 0) -> list[ClaimedDelivery]:
        response = self._post(
            f"{API_PREFIX}/deliveries/claim", _claim_body(limit, wait_seconds)
        )
        return [
            ClaimedDelivery.from_json(item) for item in _json(response).get("deliveries") or []
        ]

    def settle(
        self,
        delivery: ClaimedDelivery,
        status: str,
        detail: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        """Dispatched, never finished. `result` is the agent's answer to an
        accepted `launch`: the hub maps the queued run to the agent's run
        through its `run_id`."""
        body: dict[str, Any] = {"attempt": delivery.attempt, "status": status}
        if detail:
            body["detail"] = detail[:1024]
        if result is not None:
            body["result"] = result
        self._post(
            f"{API_PREFIX}/deliveries/{delivery.organization_id}/{delivery.delivery_id}/settle",
            body,
            lease=True,
        )

    def push_events(
        self, run_intent_id: UUID, run: dict[str, Any], page: dict[str, Any]
    ) -> int:
        response = self._post(
            RUN_EVENTS_ROUTE.format(run_intent_id=run_intent_id),
            {"run": run, "events": page},
        )
        cursor = _json(response).get("last_event_sequence")
        if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
            raise HubUnavailable(
                f"hub answered {response.status_code} to an event page without its cursor")
        return cursor

    def post_turn_result(self, delivery_id: UUID, record: dict[str, Any]) -> None:
        """A finished turn's record, for a `turn` or `answer` already settled."""
        self._post(TURN_RESULT_ROUTE.format(delivery_id=delivery_id), {"result": record})

    def refresh_model_token(self, organization_id: UUID, intent_id: UUID) -> dict[str, str]:
        """A fresh model token {env, token, expires_at} for a live workload
        of this spoke's. At most once a minute per workload: a 429 is a
        HubRefused(429), and the caller waits."""
        body = _json(self._post(
            MODEL_TOKEN_ROUTE.format(organization_id=organization_id, intent_id=intent_id), {}))
        if not all(isinstance(body.get(k), str) for k in ("env", "token", "expires_at")):
            raise HubUnavailable("malformed token response")
        return {"env": body["env"], "token": body["token"], "expires_at": body["expires_at"]}

    def heartbeat(self, body: dict[str, Any]) -> dict[str, Any]:
        """Version, address, served namespaces, capabilities and start time.
        The answer is read tolerantly: whatever it says beyond what the
        spoke understands is ignored."""
        return _json(self._post(HEARTBEAT_ROUTE, body, timeout=HEARTBEAT_TIMEOUT_SECONDS))

    def open_runs(self) -> list[OpenRun]:
        body = _json(self._get(OPEN_RUNS_ROUTE))
        runs: list[OpenRun] = []
        for item in body.get("runs") or []:
            try:
                runs.append(OpenRun(
                    organization_id=UUID(item["organization_id"]),
                    run_intent_id=UUID(item["run_intent_id"]),
                    intent_id=UUID(item["intent_id"]),
                    agent_run_id=str(item["run_id"]),
                    last_event_sequence=int(item.get("last_event_sequence") or 0),
                ))
            except (KeyError, TypeError, ValueError):
                logger.warning("skipping a malformed open run from the hub")
        return runs


def _checked(response: httpx.Response, *, lease: bool) -> httpx.Response:
    if response.status_code == 409 and lease:
        raise LeaseLost(409, _detail(response))
    if 400 <= response.status_code < 500:
        raise HubRefused(response.status_code, _detail(response))
    if response.status_code >= 300:
        raise HubUnavailable(f"hub answered {response.status_code}")
    return response


def _json(response: httpx.Response) -> dict[str, Any]:
    """The hub's JSON object, {} for an empty answer. Anything else did not
    come from the hub (a proxy's page), so nothing was received."""
    if response.status_code == 204 or not response.content:
        return {}
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HubUnavailable(f"hub answered {response.status_code} without a JSON object")
    return body


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _claim_body(limit: int, wait_seconds: int) -> dict[str, Any]:
    return {"limit": limit, "wait_seconds": max(0, min(wait_seconds, MAX_CLAIM_WAIT_SECONDS))}


def _detail(response: httpx.Response) -> str:
    """The peer's error detail, bounded and scrubbed of anything token-shaped."""
    try:
        body = response.json()
    except ValueError:
        return scrub(response.text[:200])
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return scrub(body["detail"][:200])
    return scrub(str(body)[:200])
