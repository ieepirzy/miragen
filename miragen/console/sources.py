"""Where the console's data comes from.

`LiveSources` reads miragend (agents, sessions, remote agents) and the local
agents' own APIs. Every row it returns says which source it came from and
whether the console may act on it: only local agents can be acted on;
remote agents are read through miragend and are read-only here.

`run_events` keeps each run's events in memory once read, so a poll fetches
only what is new (`after` cursor) and the phases are computed over the
whole stream, as miragen.activity expects.
"""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from miragen.activity import annotate

# Agent, instance and run segments as miragend and the agents accept them.
NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
SOURCES = ("local", "remote")


class SourceError(Exception):
    """A source answered badly or not at all. `status` is the HTTP status to give."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


class Sources(Protocol):
    mode: str

    async def overview(self) -> dict: ...
    async def runs(self, source: str, agent: str, limit: int) -> dict: ...
    async def run(self, source: str, agent: str, run_id: str) -> dict: ...
    async def events(self, source: str, agent: str, run_id: str, after: int) -> list[dict]: ...
    async def resolve_approval(self, agent: str, request_id: str, approved: bool,
                               note: str | None) -> dict: ...
    async def aclose(self) -> None: ...


@dataclass
class _RunCache:
    events: list[dict] = field(default_factory=list)
    last_seq: int = 0


class RunEvents:
    """Per-run event cache, bounded, oldest evicted first."""

    def __init__(self, keep: int = 64) -> None:
        self._keep = keep
        self._runs: OrderedDict[tuple[str, str, str], _RunCache] = OrderedDict()
        self._locks: dict[tuple[str, str, str], asyncio.Lock] = {}

    async def read(self, sources: Sources, source: str, agent: str, run_id: str,
                   after: int) -> dict:
        key = (source, agent, run_id)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cache = self._runs.pop(key, None) or _RunCache()
            self._runs[key] = cache
            while len(self._runs) > self._keep:
                old, _ = self._runs.popitem(last=False)
                self._locks.pop(old, None)
            fresh = await sources.events(source, agent, run_id, cache.last_seq)
            for event in fresh:
                seq = event.get("seq")
                # (run_id, seq) is the stream's dedup key: replay is idempotent.
                if isinstance(seq, int) and seq > cache.last_seq:
                    cache.events.append(event)
                    cache.last_seq = seq
            classified, phases = annotate(cache.events)
        return {
            "events": [e for e in classified if (e.get("seq") or 0) > after],
            "phases": phases,
            "last_seq": cache.last_seq,
        }


AGENT_RUNS = "agent-runs/v1"


class LiveSources:
    """Everything through miragend: its registry, sessions and remote agents,
    and local agents' runs and approvals through agent-runs/v1, so the
    console needs one address and one token. A daemon too old to serve
    agent-runs/v1 (or an explicit agent_url_template) means asking the
    agents directly, with their X-Miragen-Token."""

    mode = "live"

    def __init__(self, *, miragend_url: str, miragend_token: str | None = None,
                 agent_token: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
                 agent_url_template: str | None = None) -> None:
        headers = {"Authorization": f"Bearer {miragend_token}"} if miragend_token else {}
        self._daemon = httpx.AsyncClient(base_url=miragend_url, headers=headers, timeout=6,
                                         transport=transport, trust_env=False)
        self._agents = httpx.AsyncClient(
            headers={"X-Miragen-Token": agent_token} if agent_token else {},
            timeout=6, transport=transport, trust_env=False)
        self._agent_url_template = agent_url_template
        self._endpoints: dict[str, str] = {}
        # Learned from /health on each overview; True until a daemon says otherwise.
        self._via_daemon = True

    async def aclose(self) -> None:
        await self._daemon.aclose()
        await self._agents.aclose()

    async def _get(self, client: httpx.AsyncClient, url: str, **params: Any) -> Any:
        try:
            response = await client.get(url, params=params or None)
        except httpx.TimeoutException:
            raise SourceError("timed out", 504) from None
        except httpx.HTTPError:
            raise SourceError("unreachable") from None
        if response.status_code == 404:
            raise SourceError("not found", 404)
        if response.status_code in (401, 403):
            raise SourceError("refused the console's credentials")
        if response.is_error:
            raise SourceError(f"answered {response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise SourceError("answered with something that is not JSON") from None

    def _endpoint(self, agent: str) -> str:
        if self._agent_url_template:
            return self._agent_url_template.replace("{name}", agent)
        endpoint = self._endpoints.get(agent)
        if not endpoint:
            raise SourceError("this agent's address is not known yet", 404)
        return endpoint

    async def overview(self) -> dict:
        health, agents, remotes, sessions = await asyncio.gather(
            self._safe(self._get(self._daemon, "/health")),
            self._safe(self._get(self._daemon, "/agents")),
            self._safe(self._get(self._daemon, "/remote-agents")),
            self._safe(self._get(self._daemon, "/sessions/v1/sessions")),
        )
        sources = [_source("miragend", "miragend", health)]
        if isinstance(health, dict):
            self._via_daemon = AGENT_RUNS in (health.get("capabilities") or [])
        rows: list[dict] = []
        if isinstance(agents, dict):  # {count, agents}; a bare list from older daemons
            agents = agents.get("agents")
        if isinstance(agents, list):
            for agent in agents:
                if not isinstance(agent, dict) or not NAME.match(str(agent.get("name", ""))):
                    continue
                name = agent["name"]
                if isinstance(agent.get("endpoint"), str):
                    self._endpoints[name] = agent["endpoint"]
                rows.append({
                    "id": f"local:{name}", "source": "local", "name": name,
                    "status": agent.get("status") or "unknown", "mode": agent.get("mode") or "",
                    "model": agent.get("model") or "", "started_at": agent.get("started_at"),
                    "can_act": True, "busy": False,
                })
        if isinstance(remotes, dict):
            sources.append({"id": "remote", "label": "Remote agents",
                            "status": "ok", "detail": f"{remotes.get('count', 0)} connected"})
            for remote in remotes.get("agents") or []:
                if not isinstance(remote, dict) or not NAME.match(str(remote.get("name", ""))):
                    continue
                rows.append({
                    "id": f"remote:{remote['name']}", "source": "remote", "name": remote["name"],
                    "status": remote.get("status") or "unknown", "agent": remote.get("agent"),
                    "mode": "", "model": "", "can_act": False, "busy": False,
                })
        elif isinstance(remotes, SourceError) and remotes.status == 404:
            sources.append({"id": "remote", "label": "Remote agents", "status": "off",
                            "detail": "none configured"})
        session_rows = []
        if isinstance(sessions, dict):
            for s in (sessions.get("sessions") or [])[:200]:
                if isinstance(s, dict):
                    session_rows.append({k: s.get(k) for k in (
                        "key", "harness", "state", "cwd", "host", "remote", "agent",
                        "counters", "first_prompt", "started_at", "last_seen_at", "run_status")})
            sources.append({"id": "sessions", "label": "External sessions", "status": "ok",
                            "detail": f"{len(session_rows)} known"})
        elif isinstance(sessions, SourceError) and sessions.status == 404:
            sources.append({"id": "sessions", "label": "External sessions", "status": "off",
                            "detail": "not served by this miragend"})
        running = [r for r in rows if r["source"] == "local" and r["status"] == "running"]
        approvals, busy = await asyncio.gather(self._approvals(running), self._busy(running))
        for row, is_busy in zip(running, busy):
            row["busy"] = is_busy
        return {"mode": self.mode, "sources": sources, "agents": rows,
                "sessions": session_rows, "approvals": approvals}

    async def _approvals(self, agents: list[dict]) -> list[dict]:
        async def one(agent: dict) -> list[dict]:
            try:
                client, base = self._local_base(agent["name"])
                data = await self._get(client, f"{base}/approvals")
            except SourceError:
                return []
            out = []
            for pending in (data or {}).get("approvals") or []:
                request = (pending or {}).get("request") or {}
                out.append({
                    "agent": agent["name"], "source": "local",
                    "request_id": request.get("request_id"),
                    "tool_name": request.get("tool_name"),
                    "tool_args": request.get("tool_args"),
                    "tool_defaults": request.get("tool_defaults"),
                    "created_at": pending.get("created_at"),
                    "expires_at": pending.get("expires_at"),
                    "delivery": pending.get("delivery"),
                })
            return out
        results = await asyncio.gather(*(one(a) for a in agents))
        return [a for batch in results for a in batch]

    async def _busy(self, agents: list[dict]) -> list[bool]:
        """Mid-turn: the agent's newest run is still running."""
        async def one(agent: dict) -> bool:
            try:
                client, base = self._local_base(agent["name"])
                data = await self._get(client, f"{base}/runs", limit=1)
            except SourceError:
                return False
            runs = (data or {}).get("runs") if isinstance(data, dict) else None
            return bool(runs) and isinstance(runs[0], dict) and runs[0].get("status") == "running"
        return list(await asyncio.gather(*(one(a) for a in agents)))

    @staticmethod
    async def _safe(call: Any) -> Any:
        try:
            return await call
        except SourceError as error:
            return error

    def _local_base(self, agent: str) -> tuple[httpx.AsyncClient, str]:
        if self._via_daemon and not self._agent_url_template:
            return self._daemon, f"/agents/{agent}"
        return self._agents, self._endpoint(agent)

    def _run_base(self, source: str, agent: str) -> tuple[httpx.AsyncClient, str]:
        if source == "local":
            return self._local_base(agent)
        return self._daemon, f"/remote-agents/{agent}"

    async def runs(self, source: str, agent: str, limit: int) -> dict:
        client, base = self._run_base(source, agent)
        return await self._get(client, f"{base}/runs", limit=limit)

    async def run(self, source: str, agent: str, run_id: str) -> dict:
        client, base = self._run_base(source, agent)
        return await self._get(client, f"{base}/runs/{run_id}")

    async def events(self, source: str, agent: str, run_id: str, after: int) -> list[dict]:
        client, base = self._run_base(source, agent)
        out: list[dict] = []
        for _ in range(20):  # 20 pages of up to 1 000: plenty for one poll
            page = await self._get(client, f"{base}/runs/{run_id}/events", after=after, limit=1000)
            events = [e for e in (page or {}).get("events") or [] if isinstance(e, dict)]
            out.extend(events)
            if not page.get("has_more") or not events:
                break
            after = int(page.get("next_after") or events[-1].get("seq") or after)
        return out

    async def resolve_approval(self, agent: str, request_id: str, approved: bool,
                               note: str | None) -> dict:
        body: dict[str, Any] = {"approved": approved}
        if note:
            body["prompt"] = note
        client, base = self._local_base(agent)
        try:
            # miragend waits up to 120 s on the agent; an async approval runs its call first.
            response = await client.post(f"{base}/approvals/{request_id}", json=body, timeout=130)
        except httpx.HTTPError:
            raise SourceError("the agent did not answer") from None
        if response.status_code == 404:
            raise SourceError("already answered or expired", 404)
        if response.status_code == 405:
            raise SourceError("this miragend does not take answers (isolated agents)", 405)
        if response.is_error:
            raise SourceError(f"the agent answered {response.status_code}")
        return response.json()


def _source(source_id: str, label: str, result: Any) -> dict:
    if isinstance(result, SourceError):
        return {"id": source_id, "label": label, "status": "down", "detail": str(result)}
    return {"id": source_id, "label": label, "status": "ok", "detail": "reachable"}
