"""Local agents' runs and approvals, read through the daemon (agent-runs/v1).

An operator client (the local console, docs/console.md) asks miragend, not
each agent: the daemon knows every agent's internal address and its token,
and the host often cannot reach either (on Compose the address is a
container name on miragen-net). These routes sit on the daemon's own
lifecycle surface, under its bearer (MIRAGEND_TOKEN), like /agents/{name}/logs,
and forward to the agent with the shared X-Miragen-Token
(MIRAGEN_INTERNAL_TOKEN) that this daemon gives every agent it creates.

The shape mirrors remote-agents/v1 (miragen/daemon/remotes.py), so a client
reads a local agent and a remote one the same way. Only these paths are
forwarded; nothing else on the agent is reachable through here.

Answering an approval is the one write. It is audited like a lifecycle
action. An isolated daemon serves none of this: it shares no network with
its agents, and the control plane that drives them owns their decisions.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

AGENT_RUNS_CAPABILITY = "agent-runs/v1"

Segment = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}$")]


class ApprovalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool
    # Folded back into the agent's context, as the agent's own API takes it.
    prompt: str | None = Field(default=None, max_length=2000)


def register_agent_runs(app: FastAPI, core: Any, dependencies: list, *,
                        agent_token, transport=None) -> None:
    """`agent_token(name)` gives the X-Miragen-Token for that agent ('' = none)."""
    router = APIRouter(prefix="/agents/{name}", dependencies=dependencies)

    async def forward(name: str, method: str, path: str, *, params: dict | None = None,
                      body: dict | None = None, timeout: float = 15) -> JSONResponse:
        # Both touch the disk or, on Kubernetes, the API server: off the loop.
        await asyncio.to_thread(core._require_agent, name)  # unknown agent: the daemon's own 404
        endpoint = await asyncio.to_thread(core.endpoint, name)
        token = agent_token(name)
        headers = {"X-Miragen-Token": token} if token else {}
        try:
            async with httpx.AsyncClient(transport=transport, trust_env=False,
                                         timeout=timeout) as client:
                response = await client.request(
                    method, f"{endpoint}{path}", params=params, json=body,
                    headers=headers)
        except httpx.TimeoutException:
            raise HTTPException(504, f"agent '{name}' did not answer in time") from None
        except httpx.HTTPError:
            raise HTTPException(502, f"agent '{name}' is unreachable") from None
        if response.status_code in (401, 403):
            raise HTTPException(502, f"agent '{name}' refused the daemon's token")
        try:
            data = response.json()
        except ValueError:
            raise HTTPException(502, f"agent '{name}' answered with something that is not JSON") from None
        return JSONResponse(data, status_code=response.status_code)

    @router.get("/runs")
    async def runs(name: str, limit: int = Query(20, ge=1, le=100)):
        return await forward(name, "GET", "/runs", params={"limit": limit})

    @router.get("/runs/{run_id}")
    async def run(name: str, run_id: Segment):
        return await forward(name, "GET", f"/runs/{run_id}")

    @router.get("/runs/{run_id}/events")
    async def events(name: str, run_id: Segment, after: int = Query(0, ge=0),
                     limit: int = Query(200, ge=1, le=1000)):
        return await forward(name, "GET", f"/runs/{run_id}/events",
                             params={"after": after, "limit": limit})

    @router.get("/approvals")
    async def approvals(name: str):
        return await forward(name, "GET", "/approvals")

    @router.post("/approvals/{request_id}")
    async def answer(name: str, request_id: Segment, body: ApprovalAnswer, request: Request):
        client = request.client.host if request.client else None
        try:
            # An async approval runs its call before the agent answers.
            result = await forward(name, "POST", f"/approvals/{request_id}",
                                   body=body.model_dump(exclude_none=True), timeout=120)
        except HTTPException as error:
            core.audit.record("agent.approval.answer", outcome="failed", agent=name,
                              client=client, request_id=request_id, error=error.detail)
            raise
        outcome = "succeeded" if result.status_code < 400 else "refused"
        core.audit.record("agent.approval.answer", outcome=outcome, agent=name,
                          client=client, request_id=request_id, approved=body.approved)
        return result

    app.include_router(router)
