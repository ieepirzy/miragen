"""The spoke's calls to an agent it runs, in-cluster.

The agent app's base-tier API (`miragen/app.py`), guarded by the agent's
`X-Miragen-Token`:

- `POST /instances/{name}/turns` `{prompt, idempotency_key, provenance?,
  mirarun?}`: starts a durable turn. A retried key returns the original
  turn with `duplicate: true`, so forwarding it again is safe;
- `DELETE /instances/{name}`: discards the instance's conversation (404:
  there was none);
- `POST /runs/{id}/resume`, `POST /runs/{id}/abandon`: take no idempotency
  key, so the spoke forwards them at most once;
- `GET /runs/{id}/events?after=N` and `GET /runs/{id}`: the run's event
  pages and its record.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from miragen.daemon.spoke.deadline import DEADLINE, DeadlineTransport
from miragen.daemon.spoke.redact import scrub

TURN_KEY_MAX = 200  # TurnRequest.idempotency_key max_length
# RunStatus (miragen/models.py) values in which a run is not running: its
# event stream is complete until something resumes it.
STOPPED_RUN_STATUSES = frozenset({"succeeded", "failed", "interrupted", "suspended", "abandoned"})


class AgentRejected(Exception):
    """The agent answered 4xx: the request itself is wrong, not delivered."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code


class AgentUnreachable(Exception):
    """Nothing was delivered: the connection never opened."""


class AgentOutcomeUnknown(Exception):
    """The request may or may not have reached the agent (a timeout, a broken
    connection, a 5xx). For at-most-once kinds this is `uncertain`."""


class AgentClient:
    def __init__(self, *, timeout: float = 30.0, transport: httpx.BaseTransport | None = None,
                 monotonic: Callable[[], float] = time.monotonic):
        """`timeout` limits a whole request, its answer included."""
        self._client = httpx.Client(timeout=timeout, transport=transport or DeadlineTransport())
        self._timeout = timeout
        self._monotonic = monotonic
        self._until: float | None = None

    def close(self) -> None:
        self._client.close()

    @contextmanager
    def within(self, seconds: float) -> Iterator[None]:
        """Every request in the block together ends within `seconds`."""
        before, self._until = self._until, self._monotonic() + seconds
        try:
            yield
        finally:
            self._until = before

    def allow(self, seconds: float) -> None:
        """Inside `within`: time that went to something else."""
        if self._until is not None:
            self._until += seconds

    def _send(
        self, method: str, endpoint: str, path: str, token: str, **kwargs: Any
    ) -> httpx.Response:
        now = self._monotonic()
        until = now + self._timeout
        if self._until is not None:
            if now >= self._until:
                raise AgentUnreachable("no time left for this agent; not sent")
            until = min(until, self._until)
        try:
            response = self._client.request(
                method, endpoint.rstrip("/") + path,
                headers={"X-Miragen-Token": token}, extensions={DEADLINE: until}, **kwargs,
            )
        except httpx.ConnectError as exc:
            raise AgentUnreachable(type(exc).__name__) from exc
        except httpx.HTTPError as exc:
            raise AgentOutcomeUnknown(type(exc).__name__) from exc
        if response.status_code >= 500:
            raise AgentOutcomeUnknown(f"agent answered {response.status_code}")
        return response

    def start_turn(
        self,
        endpoint: str,
        token: str,
        *,
        instance: str,
        prompt: str,
        idempotency_key: str,
        provenance: dict[str, Any] | None = None,
        mirarun: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`credentials` is the turn's run-scoped `TurnCredentials`
        (`secret_env`, `repositories`): held by the agent for this turn only."""
        body: dict[str, Any] = {"prompt": prompt, "idempotency_key": idempotency_key}
        if credentials:
            body["credentials"] = credentials
        if provenance:
            body["provenance"] = provenance
        if mirarun:
            body["mirarun"] = mirarun
        response = self._send("POST", endpoint, f"/instances/{instance}/turns", token, json=body)
        if response.status_code not in (200, 202):
            raise AgentRejected(response.status_code, _detail(response))
        return _object(response)

    def put_model_credential(self, endpoint: str, token: str, credential: dict[str, str]) -> None:
        """Hand the agent its workload's refreshed model token."""
        response = self._send("PUT", endpoint, "/credentials/model", token, json=credential)
        if response.status_code not in (200, 204):
            raise AgentRejected(response.status_code, _detail(response))

    def discard_instance(self, endpoint: str, token: str, *, instance: str) -> None:
        response = self._send("DELETE", endpoint, f"/instances/{instance}", token)
        if response.status_code not in (200, 404):
            raise AgentRejected(response.status_code, _detail(response))

    def control_run(
        self, endpoint: str, token: str, run_id: str, action: str, **kwargs: Any
    ) -> dict[str, Any]:
        response = self._send("POST", endpoint, f"/runs/{run_id}/{action}", token, **kwargs)
        if response.status_code != 200:
            raise AgentRejected(response.status_code, _detail(response))
        return _object(response)

    def events(
        self, endpoint: str, token: str, run_id: str, *, after: int, limit: int = 200
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 1000))
        response = self._send(
            "GET", endpoint, f"/runs/{run_id}/events", token,
            params={"after": after, "limit": limit},
        )
        if response.status_code != 200:
            raise AgentRejected(response.status_code, _detail(response))
        return _object(response)

    def get_turn(
        self, endpoint: str, token: str, *, instance: str, turn_id: str
    ) -> dict[str, Any] | None:
        """`GET /instances/{instance}/turns/{id}`: the turn's record, unchanged;
        None when the agent has no such turn."""
        response = self._send("GET", endpoint, f"/instances/{instance}/turns/{turn_id}", token)
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise AgentRejected(response.status_code, _detail(response))
        return _object(response)

    def run_record(self, endpoint: str, token: str, run_id: str) -> dict[str, Any] | None:
        """`GET /runs/{id}`, unchanged; None when the agent has no such run."""
        response = self._send("GET", endpoint, f"/runs/{run_id}", token)
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise AgentRejected(response.status_code, _detail(response))
        return _object(response)


def _object(response: httpx.Response) -> dict[str, Any]:
    """The answer's JSON object. Anything else on a success (a proxy's page,
    an answer cut short) leaves the outcome unknown."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise AgentOutcomeUnknown(f"agent answered {response.status_code} without a JSON object")
    return body


def _detail(response: httpx.Response) -> str:
    """The peer's error detail, bounded and scrubbed of anything token-shaped."""
    try:
        body = response.json()
    except ValueError:
        return scrub(response.text[:200])
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return scrub(body["detail"][:200])
    return scrub(str(body)[:200])
