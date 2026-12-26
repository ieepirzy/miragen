"""The console's HTTP process: the UI's API and the built UI, on loopback only.

A loopback port is still reachable from any web page the operator opens, so:

- every request must name this console as its Host (127.0.0.1, localhost or
  [::1] at our port), which stops DNS rebinding;
- a request that changes anything must come from our own Origin and carry
  the per-process token that only our own pages can read (no CORS headers
  are ever sent, so another origin cannot read /api/token);
- the pages ship a strict Content-Security-Policy and may not be framed.

Only local agents can be acted on. Remote agents (through miragend) and
anything another control plane owns stay read-only here.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.base import BaseHTTPMiddleware

from miragen.console.demo import DemoSources
from miragen.console.sources import (
    NAME,
    SOURCES,
    LiveSources,
    RunEvents,
    SourceError,
    Sources,
)

STATIC_DIR = Path(__file__).parent / "static"
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; font-src 'self' data:; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool
    note: str | None = Field(default=None, max_length=2000)


class _Guard(BaseHTTPMiddleware):
    def __init__(self, app, *, hosts: set[str], origins: set[str], token: str) -> None:
        super().__init__(app)
        self.hosts, self.origins, self.token = hosts, origins, token

    async def dispatch(self, request: Request, call_next):
        host = (request.headers.get("host") or "").lower()
        if host not in self.hosts:
            return JSONResponse({"detail": "unknown host"}, status_code=421)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "cross-site request"}, status_code=403)
        if request.method not in _SAFE_METHODS:
            origin = request.headers.get("origin")
            supplied = request.headers.get("x-console-token") or ""
            if origin not in self.origins:
                return JSONResponse({"detail": "unknown origin"}, status_code=403)
            if not hmac.compare_digest(supplied.encode(), self.token.encode()):
                return JSONResponse({"detail": "missing or wrong console token"}, status_code=403)
            if not (request.headers.get("content-type") or "").startswith("application/json"):
                return JSONResponse({"detail": "expected JSON"}, status_code=415)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = _CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def _check(source: str, agent: str, run_id: str | None = None) -> None:
    if source not in SOURCES or not NAME.match(agent) or (run_id is not None and not NAME.match(run_id)):
        raise HTTPException(404, "not found")


def create_app(sources: Sources, *, port: int, token: str | None = None,
               static_dir: Path = STATIC_DIR, extra_origins: tuple[str, ...] = ()) -> FastAPI:
    token = token or secrets.token_urlsafe(32)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    origins = {f"http://{h}" for h in hosts} | set(extra_origins)
    run_events = RunEvents()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await sources.aclose()

    app = FastAPI(title="miragen console", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.add_middleware(_Guard, hosts=hosts, origins=origins, token=token)

    @app.exception_handler(SourceError)
    async def source_error(_request: Request, error: SourceError):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.get("/api/token")
    async def get_token():
        return {"token": token}

    @app.get("/api/overview")
    async def overview():
        return await sources.overview()

    @app.get("/api/agents/{source}/{agent}/runs")
    async def runs(source: str, agent: str, limit: int = Query(20, ge=1, le=100)):
        _check(source, agent)
        return await sources.runs(source, agent, limit)

    @app.get("/api/agents/{source}/{agent}/runs/{run_id}")
    async def run(source: str, agent: str, run_id: str):
        _check(source, agent, run_id)
        return await sources.run(source, agent, run_id)

    @app.get("/api/agents/{source}/{agent}/runs/{run_id}/events")
    async def events(source: str, agent: str, run_id: str, after: int = Query(0, ge=0)):
        _check(source, agent, run_id)
        return await run_events.read(sources, source, agent, run_id, after)

    @app.post("/api/agents/local/{agent}/approvals/{request_id}")
    async def decide(agent: str, request_id: str, decision: Decision):
        _check("local", agent, request_id)
        return await sources.resolve_approval(agent, request_id, decision.approved, decision.note)

    @app.get("/api/{rest:path}")
    async def unknown_api(rest: str):
        raise HTTPException(404, "not found")

    index = static_dir / "index.html"

    @app.get("/{path:path}")
    async def ui(path: str):
        if not index.exists():
            return Response(
                "The console's UI is not built. Run `npm ci && npm run build` in console/, "
                "or `npm run dev` there for the development server.\n",
                media_type="text/plain", status_code=503)
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(static_dir.resolve()):
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-store"})

    return app


def _secret(name: str) -> str | None:
    """NAME, else the contents of the file NAME_FILE names."""
    value = os.environ.get(name)
    if value:
        return value.strip()
    path = os.environ.get(f"{name}_FILE")
    if path:
        return Path(path).read_text().strip() or None
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="miragen-console", description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="loopback address to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MIRAGEN_CONSOLE_PORT", "8430")))
    parser.add_argument("--miragend", default=os.environ.get("MIRAGEND_URL", "http://127.0.0.1:8420"))
    parser.add_argument("--agent-url", default=os.environ.get("MIRAGEN_CONSOLE_AGENT_URL"),
                        help="ask local agents directly at this address ({name} is replaced) instead of through miragend; needs MIRAGEN_INTERNAL_TOKEN")
    parser.add_argument("--demo", action="store_true", help="serve example data; no miragend needed")
    parser.add_argument("--dev-origin", action="append", default=[],
                        help="also accept writes from this origin (the Vite dev server)")
    args = parser.parse_args(argv)

    try:
        if not ipaddress.ip_address(args.host).is_loopback:
            sys.exit("miragen-console binds loopback only: it acts on your agents without a login.")
    except ValueError:
        sys.exit(f"--host must be a loopback IP address, not {args.host!r}")

    if args.demo:
        sources: Sources = DemoSources()
    else:
        sources = LiveSources(miragend_url=args.miragend, miragend_token=_secret("MIRAGEND_TOKEN"),
                              agent_token=_secret("MIRAGEN_INTERNAL_TOKEN"),
                              agent_url_template=args.agent_url)

    app = create_app(sources, port=args.port, extra_origins=tuple(args.dev_origin))
    print(f"miragen console: http://127.0.0.1:{args.port}/" + ("  (example data)" if args.demo else ""))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", proxy_headers=False)


if __name__ == "__main__":
    main()
