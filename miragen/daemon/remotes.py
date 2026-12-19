"""Operator-defined agent connections, independent of lifecycle ownership."""

import asyncio
from pathlib import Path
from typing import Annotated

import httpx
import yaml
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator

from miragen.daemon.core import AGENT_NAME_PATTERN

Alias = Annotated[str, Field(pattern=AGENT_NAME_PATTERN)]
Segment = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$")]


class Remote(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    url: HttpUrl
    token_file: Path

    @field_validator("url")
    @classmethod
    def origin_only(cls, url):
        if (url.username or url.password or url.query or url.fragment
                or url.path != "/"):
            raise ValueError("Expected an HTTP(S) origin")
        return url


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1, max_length=200)


def load_remotes(filename: str | None) -> dict[str, Remote]:
    if not filename:
        return {}
    path = Path(filename).absolute()
    entries = TypeAdapter(dict[Alias, Remote], config=ConfigDict(hide_input_in_errors=True))
    remotes = entries.validate_python(yaml.safe_load(path.read_text()))
    for remote in remotes.values():
        remote.token_file = path.parent / remote.token_file
    return remotes


def register_remotes(app: FastAPI, dependencies, remotes: dict[str, Remote], transport):
    router = APIRouter(prefix="/remote-agents", dependencies=dependencies)

    async def forward(alias: str, path: str, *, turn: Turn | None = None, **params):
        remote = remotes.get(alias)
        if remote is None:
            raise HTTPException(404, "Unknown remote agent")
        try:
            token = remote.token_file.read_text().strip()
            if not token or not token.isascii() or not token.isprintable():
                raise ValueError
        except (OSError, ValueError):
            raise HTTPException(503, "Remote credential unavailable") from None
        try:
            async with httpx.AsyncClient(
                base_url=str(remote.url), transport=transport, trust_env=False,
                headers={"X-Miragen-Token": token}, timeout=5,
            ) as client:
                async with asyncio.timeout(3 if path == "/health" else 15):
                    if turn is None:
                        result = await client.get(path, params=params)
                    else:
                        result = await client.post(path, json=turn.model_dump())
            if result.status_code in (401, 403):
                raise HTTPException(502, "Remote authentication failed")
            if result.is_client_error:
                raise HTTPException(result.status_code, "Remote rejected request")
            result.raise_for_status()
            data = result.json()
            if path == "/health":
                if not isinstance(data, dict) or data.get("status") != "ok":
                    raise HTTPException(502, "Invalid remote health")
                agent = data.get("agent")
                if not isinstance(agent, str) or not agent:
                    raise HTTPException(502, "Missing agent identity")
                return agent
            return JSONResponse(data, status_code=result.status_code)
        except (TimeoutError, httpx.TimeoutException):
            raise HTTPException(504, "Remote timeout") from None
        except (httpx.HTTPError, ValueError, RecursionError):
            raise HTTPException(502, "Remote unavailable") from None

    async def describe(alias: str):
        try:
            agent = await forward(alias, "/health")
            return {"name": alias, "agent": agent, "status": "online"}
        except HTTPException as error:
            if error.status_code == 503:
                return {"name": alias, "status": "credential_error"}
        return {"name": alias, "status": "offline"}

    @router.get("")
    async def directory():
        agents = await asyncio.gather(*(describe(alias) for alias in remotes))
        return {"count": len(agents), "agents": agents}

    @router.get("/{alias}/instances")
    async def instances(alias: str):
        return await forward(alias, "/instances")

    @router.get("/{alias}/history")
    async def history(alias: str, instance: str = "default", limit: int = Query(20, ge=1, le=100)):
        return await forward(alias, "/history", instance=instance, limit=limit)

    @router.post("/{alias}/instances/{instance}/turns", status_code=202)
    async def send(alias: str, instance: Segment, turn: Turn):
        return await forward(alias, f"/instances/{instance}/turns", turn=turn)

    @router.get("/{alias}/runs")
    async def runs(alias: str, limit: int = Query(20, ge=1, le=100)):
        return await forward(alias, "/runs", limit=limit)

    @router.get("/{alias}/runs/{run_id}")
    async def run(alias: str, run_id: Segment):
        return await forward(alias, f"/runs/{run_id}")

    @router.get("/{alias}/runs/{run_id}/events")
    async def events(alias: str, run_id: Segment, after: int = Query(0, ge=0)):
        return await forward(alias, f"/runs/{run_id}/events", after=after)

    app.include_router(router)
