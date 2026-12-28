"""
miragend's HTTP API — the machine-facing surface of the lifecycle plane.

Clients: miragen-mcp (MCP adapter for AI clients) and mirarun (control
plane). Auth is a single bearer token (MIRAGEND_TOKEN); like the agents'
own MIRAGEN_INTERNAL_TOKEN, an empty token means "rely on Docker network
isolation" and is logged loudly. GET /health is never guarded — it is the
capability advertisement peers use to discover what this daemon serves.

Errors are structured: DaemonError subclasses map to their HTTP status with
a JSON body {"detail": str, "code": str, ...extra}. No LLM-facing guidance
strings here — that's the MCP adapter's job.
"""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from miragen.daemon.agent_runs import AGENT_RUNS_CAPABILITY, register_agent_runs
from miragen.daemon.contract import CONTRACT_CAPABILITIES, register_contract_routes
from miragen.daemon.core import (
    AGENT_NAME_PATTERN,
    DaemonError,
    LifecycleCore,
    validate_profile_text,
)
from miragen.daemon.remotes import Remote, load_remotes, register_remotes
from miragen.daemon.schedules import ScheduleStore
from miragen.daemon.sessions.plane import SessionPlane
from miragen.daemon.sessions.routes import SESSIONS_CAPABILITY, register_session_routes

logger = logging.getLogger(__name__)

# Contract capabilities this daemon serves, advertised on GET /health so
# clients (miragen-mcp, mirarun) can detect version skew instead of failing
# obscurely — the same pattern agents use for their executor contracts.
DAEMON_CAPABILITIES = (
    "lifecycle/v1",
    "registry/v1",
    "tools/v1",
    "files/v1",
    "transfer/v1",
    "schedules/v1",
    "validate/v1",
    AGENT_RUNS_CAPABILITY,
)


def _miragen_version() -> str:
    try:
        return version("miragen")
    except PackageNotFoundError:  # pragma: no cover - source checkout
        return "unknown"


class DaemonUnauthorized(DaemonError):
    status = 401
    code = "unauthorized"


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class CreateAgentBody(BaseModel):
    name: str = Field(pattern=AGENT_NAME_PATTERN)
    yaml_source: str = Field(min_length=1)
    # Optional tools.py contents, written instead of the empty placeholder.
    # Creation is refused when the profile names tools or on_complete handlers
    # this source does not define, so a control plane can provision a complete
    # agent — profile plus tools — in one call, and cannot accidentally create
    # one that fails on every boot.
    tools_source: str | None = None
    # Recorded on the spawned unit, forwarded verbatim to whichever spawn
    # driver is active, never interpreted by miragen — see core.py's
    # _validate_labels docstring. The orchestrator calling this endpoint
    # assigns whatever meaning these carry; miragen just carries them.
    labels: dict[str, str] = Field(default_factory=dict)


class YamlBody(BaseModel):
    yaml_source: str = Field(min_length=1)


class RegisterToolBody(BaseModel):
    tool_name: str = Field(min_length=1)
    source: str = Field(min_length=1)


class EditBody(BaseModel):
    old_str: str = Field(min_length=1)
    new_str: str


class WriteFileBody(BaseModel):
    path: str = Field(min_length=1)
    content: str


class EditFileBody(BaseModel):
    path: str = Field(min_length=1)
    old_str: str = Field(min_length=1)
    new_str: str


class ImportBody(BaseModel):
    name: str = Field(pattern=AGENT_NAME_PATTERN)
    archive_path: str = Field(min_length=1)
    start: bool = True


class ScheduleBody(BaseModel):
    agent: str = Field(pattern=AGENT_NAME_PATTERN)
    prompt: str = Field(min_length=1)
    delay_seconds: int | None = Field(default=None, ge=1)
    at: str | None = None


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    core: LifecycleCore | None,
    schedules: ScheduleStore | None = None,
    *,
    token: str = "",
    internal_token: str = "",
    contract_transport=None,
    remotes: dict[str, Remote] | None = None,
    remote_transport=None,
    sessions: SessionPlane | None = None,
    bridge_oauth: dict | None = None,
    bridge_run_tokens=None,
    harness_setup=None,
) -> FastAPI:
    """`core` is the Docker-bound lifecycle plane; `sessions` the external
    session plane (docs/design/external-sessions.md). Either may be absent:
    a developer-machine daemon runs sessions without Docker, a swarm host
    may run the lifecycle plane alone. /health advertises what is served.

    `bridge_oauth` (optional, with `sessions`): origo settings for the
    bridge MCP mount — {"base_url", "client_id", "client_secret",
    "auto_approve", "redirect_uris", "storage_path"}; None = bearer only.
    When set, /mcp takes origo tokens only and the daemon bearer stays the
    credential of the REST routes (see _BridgeMcpGuard).

    `bridge_run_tokens` (optional, with `sessions`): a RunTokenSettings
    (bridge_run_tokens_from_env) — /mcp also takes agents' run tokens.

    `harness_setup` (optional): a HarnessSetupService — the daemon keeps
    Grok Build / Codex on this machine joined (miragen/daemon/harness_setup.py);
    its status is on /health."""
    app = FastAPI(title="miragend", version=_miragen_version())
    isolated = bool(getattr(core, "isolated", False))

    async def require_token(request: Request) -> None:
        if not token:
            return
        # request.headers.get() returns a str that Starlette produced by
        # decoding the raw wire bytes as latin-1 (never raises, since
        # latin-1 maps every byte 0-255 to a codepoint). That decode is not
        # invertible via .encode("utf-8"): a client that sent a non-ASCII
        # token UTF-8-encoded on the wire ends up, after latin-1 decode,
        # with a str whose UTF-8 re-encoding does not reproduce the
        # original bytes — so no UTF-8 non-ASCII token could ever match,
        # even the correct one. Use request.headers.raw instead, which
        # exposes the untouched wire bytes directly (ASGI servers always
        # deliver header names lowercased), and compare those bytes as-is
        # against the configured token UTF-8-encoded (what a UTF-8-aware
        # client actually puts on the wire).
        supplied_bytes = b""
        for raw_name, raw_value in request.headers.raw:
            if raw_name == b"authorization":
                supplied_bytes = raw_value
                break
        expected_bytes = f"Bearer {token}".encode("utf-8")
        if not hmac.compare_digest(supplied_bytes, expected_bytes):
            raise DaemonUnauthorized("missing or invalid bearer token")

    guarded = [Depends(require_token)]

    @app.exception_handler(DaemonError)
    async def daemon_error_handler(_request: Request, exc: DaemonError) -> JSONResponse:
        body: dict = {"detail": str(exc), "code": exc.code}
        body.update(exc.extra)
        return JSONResponse(status_code=exc.status, content=body)

    # -- health (never guarded) ---------------------------------------------

    @app.get("/health")
    def health() -> dict:
        capabilities = list(DAEMON_CAPABILITIES) if core is not None else []
        if remotes:
            capabilities.append("remote-agents/v1")
        if isolated:
            # Neither schedules, the run-control contract nor agent-runs are served on an
            # isolated daemon (core.py ISOLATED_AGENTS_ENV).
            capabilities = [c for c in capabilities
                            if c not in ("schedules/v1", AGENT_RUNS_CAPABILITY)]
        if core is not None and internal_token and not isolated:
            # The run-control contract is served only when the shared agent
            # token exists to authenticate it (and to forward downstream), so
            # it is advertised only then — a capability string is a promise.
            capabilities += list(CONTRACT_CAPABILITIES)
        if sessions is not None:
            capabilities.append(SESSIONS_CAPABILITY)
            if sessions.config.mcp.enabled:
                capabilities.append(BRIDGE_MCP_CAPABILITY)
        body = {
            "status": "ok",
            "service": "miragend",
            "version": _miragen_version(),
            "capabilities": capabilities,
        }
        if sessions is not None:
            body["sessions"] = sessions.describe()
            body["sessions"]["mcp"]["oauth"] = bridge_oauth is not None
            body["sessions"]["mcp"]["run_tokens"] = bridge_run_tokens is not None
        if harness_setup is not None:
            body["harness_setup"] = harness_setup.describe()
        return body

    if harness_setup is not None:
        app.router.on_startup.append(harness_setup.start)
        app.router.on_shutdown.append(harness_setup.stop)

    if sessions is not None:
        register_session_routes(app, sessions, dependencies=guarded)

        # Registered on the router's handler lists directly (what
        # on_event does minus its deprecation warning) so main() can keep
        # adding the scheduler's handlers the same way.
        app.router.on_startup.append(sessions.start)
        app.router.on_shutdown.append(sessions.stop)

        if sessions.config.mcp.enabled:
            mount_bridge_mcp(app, sessions, token=token, oauth=bridge_oauth,
                             run_tokens=bridge_run_tokens)

    if remotes:
        if not token.strip():
            raise ValueError("Remote agents require MIRAGEND_TOKEN")
        register_remotes(app, guarded, remotes, remote_transport)

    if core is None:
        return app

    def audited(action: str, agent: str, request: Request, fn, **fields):
        """Run one lifecycle mutation and leave an audit record of it,
        whatever its outcome (miragen/daemon/audit.py)."""
        client = request.client.host if request.client else None
        try:
            result = fn()
        except DaemonError as exc:
            core.audit.record(action, outcome="refused", agent=agent, client=client,
                              code=exc.code, **fields)
            raise
        except Exception as exc:
            core.audit.record(action, outcome="failed", agent=agent, client=client,
                              error=type(exc).__name__, **fields)
            raise
        core.audit.record(action, agent=agent, client=client, **fields)
        return result

    # -- registry -----------------------------------------------------------

    @app.get("/agents", dependencies=guarded)
    def list_agents() -> dict:
        agents = core.list_agents()
        return {"count": len(agents), "agents": agents}

    @app.get("/agents/{name}", dependencies=guarded)
    def get_agent(name: str) -> dict:
        return core.get_agent(name)

    # -- runs and approvals, read through the daemon (agent_runs.py) ---------
    # Not on an isolated daemon: it shares no network with its agents.
    if not isolated:
        register_agent_runs(app, core, guarded, agent_token=lambda _name: internal_token,
                            transport=contract_transport)

    # -- lifecycle ----------------------------------------------------------

    @app.post("/agents", status_code=201, dependencies=guarded)
    def create_agent(body: CreateAgentBody, request: Request) -> dict:
        audited(
            "agent.create", body.name, request,
            lambda: core.create_agent(
                body.name, body.yaml_source, body.tools_source, labels=body.labels
            ),
        )
        return {"name": body.name, "status": core.container_status(body.name)}

    @app.put("/agents/{name}/config", dependencies=guarded)
    def update_agent_config(name: str, body: YamlBody, request: Request) -> dict:
        return audited("agent.config.update", name, request,
                       lambda: core.update_agent_config(name, body.yaml_source))

    @app.post("/agents/{name}/start", dependencies=guarded)
    def start_agent(name: str, request: Request) -> dict:
        audited("agent.start", name, request, lambda: core.start_agent(name))
        return {"name": name, "status": core.container_status(name)}

    @app.post("/agents/{name}/stop", dependencies=guarded)
    def stop_agent(name: str, request: Request) -> dict:
        audited("agent.stop", name, request, lambda: core.stop_agent(name))
        return {"name": name, "status": core.container_status(name)}

    @app.post("/agents/{name}/restart", dependencies=guarded)
    def restart_agent(name: str, request: Request) -> dict:
        audited("agent.restart", name, request, lambda: core.restart_agent(name))
        return {"name": name, "status": core.container_status(name)}

    @app.delete("/agents/{name}", dependencies=guarded)
    def delete_agent(name: str, request: Request) -> dict:
        audited("agent.delete", name, request, lambda: core.delete_agent(name))
        return {"name": name, "deleted": True}

    @app.get("/agents/{name}/logs", dependencies=guarded)
    def agent_logs(
        request: Request, name: str, tail: int = Query(default=50, ge=1, le=1000)
    ) -> dict:
        logs = audited("agent.logs.read", name, request,
                       lambda: core.agent_logs(name, tail=tail), tail=tail)
        return {"name": name, "logs": logs}

    # -- tool management ----------------------------------------------------

    @app.get("/agents/{name}/tools", dependencies=guarded)
    def list_tools(name: str) -> dict:
        tools = core.list_tools(name)
        return {"count": len(tools), "tools": tools}

    @app.get("/agents/{name}/tools/{tool_name}", dependencies=guarded)
    def tool_source(name: str, tool_name: str) -> dict:
        return {"tool_name": tool_name, "source": core.tool_source(name, tool_name)}

    @app.post("/agents/{name}/tools", status_code=201, dependencies=guarded)
    def register_tool(name: str, body: RegisterToolBody, request: Request) -> dict:
        audited("agent.tool.register", name, request,
                lambda: core.register_tool(name, body.tool_name, body.source),
                tool=body.tool_name)
        return {"tool_name": body.tool_name, "registered": True}

    @app.patch("/agents/{name}/tools/{tool_name}", dependencies=guarded)
    def edit_tool(name: str, tool_name: str, body: EditBody, request: Request) -> dict:
        audited("agent.tool.edit", name, request,
                lambda: core.edit_tool(name, tool_name, body.old_str, body.new_str),
                tool=tool_name)
        return {"tool_name": tool_name, "edited": True}

    @app.delete("/agents/{name}/tools/{tool_name}", dependencies=guarded)
    def delete_tool(name: str, tool_name: str, request: Request) -> dict:
        audited("agent.tool.delete", name, request,
                lambda: core.delete_tool(name, tool_name), tool=tool_name)
        return {"tool_name": tool_name, "deleted": True}

    # -- workspace files ----------------------------------------------------

    @app.get("/agents/{name}/files", dependencies=guarded)
    def read_file(request: Request, name: str, path: str = Query(min_length=1)) -> dict:
        content = audited("agent.file.read", name, request,
                          lambda: core.read_file(name, path), path=path)
        return {"path": path, "content": content}

    @app.put("/agents/{name}/files", dependencies=guarded)
    def write_file(name: str, body: WriteFileBody, request: Request) -> dict:
        audited("agent.file.write", name, request,
                lambda: core.write_file(name, body.path, body.content), path=body.path)
        return {"path": body.path, "written": True}

    @app.patch("/agents/{name}/files", dependencies=guarded)
    def edit_file(name: str, body: EditFileBody, request: Request) -> dict:
        audited("agent.file.edit", name, request,
                lambda: core.edit_file(name, body.path, body.old_str, body.new_str),
                path=body.path)
        return {"path": body.path, "edited": True}

    # -- export / import ----------------------------------------------------

    @app.post("/agents/{name}/export", dependencies=guarded)
    def export_agent(name: str, request: Request) -> dict:
        return audited("agent.export", name, request, lambda: core.export_agent(name))

    @app.post("/agents/import", status_code=201, dependencies=guarded)
    def import_agent(body: ImportBody, request: Request) -> dict:
        audited("agent.import", body.name, request,
                lambda: core.import_agent(body.name, body.archive_path, start=body.start),
                start=body.start)
        return {"name": body.name, "imported": True, "started": body.start}

    # -- validation ---------------------------------------------------------

    @app.post("/validate", dependencies=guarded)
    def validate(body: YamlBody) -> dict:
        # Against the lifecycle core's environment when there is one — the
        # mapping create checks against and forwards into containers.
        environ = core._environ if core is not None else None
        return {"valid": True, "profile": validate_profile_text(body.yaml_source, environ=environ)}

    # -- schedules ----------------------------------------------------------

    if schedules is not None and not isolated:

        @app.post("/schedules", status_code=201, dependencies=guarded)
        def set_schedule(body: ScheduleBody) -> dict:
            core.check_name(body.agent)
            return schedules.set(
                body.agent,
                body.prompt,
                delay_seconds=body.delay_seconds,
                at=body.at,
            )

        @app.get("/schedules", dependencies=guarded)
        def list_schedules(agent: str | None = Query(default=None)) -> dict:
            if agent is not None:
                core.check_name(agent)
            jobs = schedules.list(agent)
            return {"count": len(jobs), "retriggers": jobs}

        @app.delete("/schedules/{job_id}", dependencies=guarded)
        def cancel_schedule(job_id: str) -> dict:
            schedules.cancel(job_id)
            return {"job_id": job_id, "cancelled": True}

    # -- run-control contract (X-Miragen-Token, not the bearer) -------------
    # Registered even without an internal token so the routes answer 503
    # "unconfigured" rather than 404 — a client can tell "daemon too old"
    # from "daemon missing its token". Capabilities advertise only when
    # configured (see health()).
    # An isolated daemon (the agents host) serves none of it: its agents
    # are driven directly by the control plane through the gateway, and the
    # contract's shared-token routes are exactly what an agent could use to
    # run another agent's profile.
    if not isolated:
        register_contract_routes(
            app, core, internal_token=internal_token, transport=contract_transport
        )

    return app


# ---------------------------------------------------------------------------
# Bridge MCP mount (/mcp): origo OAuth when configured, else the bearer
# ---------------------------------------------------------------------------

BRIDGE_MCP_CAPABILITY = "bridge-mcp/v1"


class _BridgeMcpGuard:
    """ASGI guard for the mounted FastMCP app. Route dependencies don't
    reach a mounted sub-app, so the credential is checked here.

    - OAuth configured (`self.provider` set: MCP_BASE_URL with a client, or
      MCP_IDP_*): /mcp accepts an origo access token and nothing else. The
      daemon bearer is NOT an MCP credential then; it keeps opening the
      session API (/sessions/v1/*) and the other REST routes, which check it
      through their own dependency. A person reaches the tools by signing in.
    - No OAuth configured (a local or bearer-only daemon): unchanged. The
      daemon bearer opens /mcp, and an empty daemon token keeps the
      "network isolation" contract (the mount is open).

    Keyed on "any OAuth configured" rather than on MCP_IDP_* alone: once a
    sign-in exists, a shared static secret on the MCP would be a second,
    weaker way past it.

    Run tokens (`self.run_tokens` set: MCP_RUN_TOKEN_*) are one more
    credential for /mcp alone, in either mode: a short-lived ES256 JWT a
    control plane minted for an agent run (miragen.daemon.sessions.run_tokens).
    They change nothing above: the daemon bearer is still refused on /mcp once
    OAuth is configured, and a run token never opens the session API. The
    verified caller is put on the request scope (`state["bridge_caller"]`)
    for bridge_status and audit; a signed-in person's groups, as the verified
    token states them, are there too (`state["bridge_groups"]`) for the
    store_* tools' group check (MCP_STORE_GROUPS)."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.provider = None
        self.run_tokens = None
        self.inner = _bridge_not_ready

    async def _run_caller(self, auth_header: bytes):
        """The run token's caller, or None. The JWKS fetch may block, so the
        check runs in a worker thread; only JWT-shaped bearers get there."""
        if self.run_tokens is None:
            return None
        scheme, _, token = auth_header.decode("latin-1", "replace").partition(" ")
        if scheme.lower() != "bearer" or not self.run_tokens.looks_like_jwt(token):
            return None
        import anyio.to_thread

        return await anyio.to_thread.run_sync(self.run_tokens.caller, token)

    def _authorized(self, auth_header: bytes) -> dict | None:
        """What the credential proves (an OAuth token's verified claims, or
        nothing more for the daemon bearer), or None when it is refused."""
        if self.provider is not None:
            value = auth_header.decode("latin-1", "replace")
            scheme, _, token = value.partition(" ")
            if scheme.lower() != "bearer" or not token:
                return None
            return self.provider.verify_token(token, resource=self.provider.resource_identifier)
        if not self.token:
            return {}  # unguarded daemon, no OAuth: network isolation
        if hmac.compare_digest(auth_header, f"Bearer {self.token}".encode()):
            return {}
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            supplied = b""
            for raw_name, raw_value in scope.get("headers") or []:
                if raw_name == b"authorization":
                    supplied = raw_value
                    break
            verified = self._authorized(supplied)
            caller = await self._run_caller(supplied) if verified is None else None
            # Both are written on every request, so neither can be left over.
            state = scope.setdefault("state", {})
            state["bridge_caller"] = caller.describe() if caller is not None else None
            state["bridge_groups"] = list((verified or {}).get("groups") or [])
            if verified is None and caller is None:
                headers = [(b"content-type", b"application/json")]
                if self.provider is not None:
                    # RFC 9728 challenge: an OAuth-capable client discovers
                    # the authorization server from resource_metadata.
                    headers.append((b"www-authenticate", (
                        f'Bearer realm="{self.provider.base_url}", '
                        f'resource_metadata="{self.provider.protected_resource_metadata_url}"'
                    ).encode()))
                await send({"type": "http.response.start", "status": 401, "headers": headers})
                await send({"type": "http.response.body",
                            "body": b'{"detail": "missing or invalid bearer token", "code": "unauthorized"}'})
                return
        await self.inner(scope, receive, send)


async def _bridge_not_ready(scope, receive, send):
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 503,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body",
                    "body": b'{"detail": "bridge MCP not started", "code": "unavailable"}'})


def mount_bridge_mcp(
    app: FastAPI, sessions: SessionPlane, *, token: str, oauth: dict | None,
    run_tokens=None,
) -> None:
    from contextlib import AsyncExitStack

    from miragen.daemon.sessions.bridge_mcp import build_bridge_mcp

    guard = _BridgeMcpGuard(token)
    store_groups = list((oauth or {}).get("store_groups") or ())
    mcp = build_bridge_mcp(lambda: sessions, store_groups=store_groups)
    app.state.bridge_mcp = mcp

    if run_tokens is not None:
        from miragen.daemon.sessions.run_tokens import RunTokenSettings, RunTokenVerifier

        guard.run_tokens = (
            RunTokenVerifier(run_tokens) if isinstance(run_tokens, RunTokenSettings) else run_tokens
        )
        settings = guard.run_tokens.settings
        logger.info(
            "bridge MCP: run tokens accepted on /mcp (issuer %r, audience %r, tenant %r, "
            "%d agent principal(s))",
            settings.issuer, settings.audience, settings.tenant, len(settings.agents),
        )

    if oauth is not None:
        from origo import OAuthProvider

        provider = OAuthProvider(**bridge_oauth_provider_kwargs(oauth))
        guard.provider = provider
        # Adopt origo's flow routes AND its state (its endpoints read
        # request.app.state; the set grows between releases — README:
        # never hand-copy a subset).
        oauth_app = provider.asgi_app()
        for route in reversed(oauth_app.routes):
            app.router.routes.insert(0, route)
        for key, value in vars(oauth_app.state)["_state"].items():
            setattr(app.state, key, value)
        logger.info(
            "bridge MCP: origo OAuth enabled (static client %r, upstream sign-in %s, "
            "CIMD clients %d, managed sign-in %s, groups for store_* tools %s)",
            oauth.get("client_id"),
            "on" if oauth.get("idp") else "off",
            len(oauth.get("cimd_allowed_clients") or ()),
            "on" if oauth.get("managed_sign_in") else "off",
            ",".join(store_groups) or "none",
        )

    @app.middleware("http")
    async def _mcp_mount_slash(request: Request, call_next):
        # claude.ai's connector client POSTs to /mcp exactly and does not
        # follow the mount's 307 to /mcp/ (Loimi, observed live 2026-08-12).
        if request.scope["path"] == "/mcp":
            request.scope["path"] = "/mcp/"
        return await call_next(request)

    app.mount("/mcp", guard)

    stack = AsyncExitStack()

    async def _start() -> None:
        guard.inner = mcp.streamable_http_app()
        await stack.enter_async_context(mcp.session_manager.run())

    async def _stop() -> None:
        guard.inner = _bridge_not_ready
        await stack.aclose()

    app.router.on_startup.append(_start)
    app.router.on_shutdown.append(_stop)


class BridgeOAuthConfigError(RuntimeError):
    """A half-configured bridge sign-in: refuse to start rather than run open."""


BRIDGE_IDP_ENV = (
    "MCP_IDP_ISSUER",
    "MCP_IDP_CLIENT_ID",
    "MCP_IDP_CLIENT_SECRET",
    "MCP_IDP_CLIENT_SECRET_FILE",
    "MCP_IDP_ALLOWED_GROUPS",
    "MCP_IDP_GROUPS_CLAIM",
    "MCP_IDP_SCOPES",
    "MCP_IDP_RECHECK_ON_REFRESH",
    "MCP_IDP_TOKEN_KEY_FILES",
    "MCP_IDP_MAX_GRANT_AGE",
)


def _env_str(env: Mapping[str, str], name: str) -> str:
    # `or ""`: Compose interpolates a declared-but-unset variable to "".
    return (env.get(name) or "").strip()


def _env_csv(env: Mapping[str, str], name: str) -> list[str]:
    return [part.strip() for part in _env_str(env, name).split(",") if part.strip()]


def _env_flag(env: Mapping[str, str], name: str) -> bool:
    text = _env_str(env, name).lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise BridgeOAuthConfigError(f"{name} must be true or false, not {text!r}")


def _https_url(url: str, *, need_path: bool = False) -> bool:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        return False
    return bool(parts.path.strip("/")) or not need_path


def bridge_idp_from_env(env: Mapping[str, str]) -> dict | None:
    """MCP_IDP_*: people sign in to the bridge's OAuth flow at an upstream
    OIDC provider (such as Keycloak) behind a group gate. None when none of
    them is set (the pre-existing behaviour); any one set means every
    required one must be, or startup is refused."""
    if not any(_env_str(env, name) for name in BRIDGE_IDP_ENV):
        return None
    issuer = _env_str(env, "MCP_IDP_ISSUER")
    if not _https_url(issuer):
        raise BridgeOAuthConfigError("MCP_IDP_ISSUER must be an https URL")
    client_id = _env_str(env, "MCP_IDP_CLIENT_ID")
    if not client_id:
        raise BridgeOAuthConfigError("MCP_IDP_* needs MCP_IDP_CLIENT_ID")
    # miragend resolves every FOO_FILE into FOO at startup
    # (miragen.file_secrets.load_file_secrets) and drops FOO_FILE, so the
    # secret normally arrives here as MCP_IDP_CLIENT_SECRET. A still-present
    # MCP_IDP_CLIENT_SECRET_FILE (no loader ran) is read here instead.
    client_secret = _env_str(env, "MCP_IDP_CLIENT_SECRET")
    secret_file = _env_str(env, "MCP_IDP_CLIENT_SECRET_FILE")
    if client_secret and secret_file:
        raise BridgeOAuthConfigError(
            "MCP_IDP_CLIENT_SECRET and MCP_IDP_CLIENT_SECRET_FILE are both set; set one")
    if not client_secret:
        if not secret_file:
            raise BridgeOAuthConfigError(
                "MCP_IDP_* needs MCP_IDP_CLIENT_SECRET_FILE (a mounted secret file, resolved "
                "into MCP_IDP_CLIENT_SECRET at startup) or MCP_IDP_CLIENT_SECRET")
        try:
            client_secret = Path(secret_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise BridgeOAuthConfigError(
                f"MCP_IDP_CLIENT_SECRET_FILE {secret_file!r} is unreadable: {exc.strerror}") from None
        if not client_secret:
            raise BridgeOAuthConfigError(f"MCP_IDP_CLIENT_SECRET_FILE {secret_file!r} is empty")
    allowed_groups = _env_csv(env, "MCP_IDP_ALLOWED_GROUPS")
    if not allowed_groups:
        # Written out, never defaulted: without a gate every account the
        # provider knows could sign in.
        raise BridgeOAuthConfigError(
            "MCP_IDP_* needs MCP_IDP_ALLOWED_GROUPS: the group names exactly as the provider "
            "emits them (without a gate every account could sign in)")
    scopes_text = _env_str(env, "MCP_IDP_SCOPES")
    scopes = scopes_text.split() if scopes_text else None
    if scopes is not None and "openid" not in scopes:
        raise BridgeOAuthConfigError("MCP_IDP_SCOPES must include openid")
    max_age_text = _env_str(env, "MCP_IDP_MAX_GRANT_AGE")
    max_grant_age = None
    if max_age_text:
        try:
            max_grant_age = int(max_age_text)
        except ValueError:
            raise BridgeOAuthConfigError(
                f"MCP_IDP_MAX_GRANT_AGE must be whole seconds, not {max_age_text!r}") from None
        if max_grant_age <= 0:
            raise BridgeOAuthConfigError("MCP_IDP_MAX_GRANT_AGE must be a positive number of seconds")
    recheck = _env_flag(env, "MCP_IDP_RECHECK_ON_REFRESH")
    token_key_files = _env_csv(env, "MCP_IDP_TOKEN_KEY_FILES")
    if recheck and not token_key_files:
        raise BridgeOAuthConfigError(
            "MCP_IDP_RECHECK_ON_REFRESH needs MCP_IDP_TOKEN_KEY_FILES (keys sealing the kept "
            "upstream refresh tokens)")
    return {
        "issuer": issuer,
        "client_id": client_id,
        "client_secret": client_secret,
        "allowed_groups": allowed_groups,
        "groups_claim": _env_str(env, "MCP_IDP_GROUPS_CLAIM") or "groups",
        "scopes": scopes,
        "max_grant_age": max_grant_age,
        "recheck_on_refresh": recheck,
        "token_key_files": token_key_files,
    }


def bridge_managed_sign_in_from_env(env: Mapping[str, str]) -> dict | None:
    """MCP_MANAGED_SIGNIN_*: managed sign-in for a connector platform's
    organization members (ID-JAG assertions at /token as the jwt-bearer
    grant), with no browser sign-in. The platform signs a short-lived
    assertion naming the member's email; origo issues a token for the one
    enabled upstream user with that verified email, through the same group
    gate as an interactive sign-in. None when MCP_MANAGED_SIGNIN_ISSUER is
    unset; the other two without it refuse to start."""
    issuer = _env_str(env, "MCP_MANAGED_SIGNIN_ISSUER")
    tenant = _env_str(env, "MCP_MANAGED_SIGNIN_TENANT")
    directory_url = _env_str(env, "MCP_MANAGED_SIGNIN_DIRECTORY_URL")
    # True when the provider's sign-in emits groups as full paths ("/a/b"):
    # the lookup must then give the same form.
    group_paths = _env_flag(env, "MCP_MANAGED_SIGNIN_GROUP_PATHS")
    if not issuer:
        if tenant or directory_url or group_paths:
            raise BridgeOAuthConfigError(
                "MCP_MANAGED_SIGNIN_TENANT/_DIRECTORY_URL/_GROUP_PATHS are set without "
                "MCP_MANAGED_SIGNIN_ISSUER")
        return None
    if not _https_url(issuer):
        raise BridgeOAuthConfigError("MCP_MANAGED_SIGNIN_ISSUER must be an https URL")
    # The directory URL's own rules (https, or http to an in-cluster service
    # name; scheme, host and port only) are origo's, enforced when the
    # provider is built at startup.
    return {"issuer": issuer, "tenant": tenant or None, "directory_url": directory_url or None,
            "group_paths": group_paths}


def bridge_store_groups_from_env(
    env: Mapping[str, str], *, idp: dict | None, managed: dict | None,
) -> list[str]:
    """MCP_STORE_GROUPS: the groups that open the store_* tools to a
    signed-in person, besides the sign-in's own gate. Full paths only
    ("/staff/store"): a bare name would also match a group of that name
    elsewhere in the provider's tree. Empty when unset."""
    groups = _env_csv(env, "MCP_STORE_GROUPS")
    if not groups:
        return []
    for group in groups:
        if not group.startswith("/") or not group.strip("/"):
            raise BridgeOAuthConfigError(
                f"MCP_STORE_GROUPS: {group!r} is not a full group path (it starts with '/')")
    if idp is None:
        raise BridgeOAuthConfigError(
            "MCP_STORE_GROUPS needs MCP_IDP_*: groups come from the person's sign-in")
    if managed is not None and not managed["group_paths"]:
        raise BridgeOAuthConfigError(
            "MCP_STORE_GROUPS with managed sign-in needs MCP_MANAGED_SIGNIN_GROUP_PATHS=true: "
            "without it those sign-ins carry group names, never paths")
    return groups


BRIDGE_RUN_TOKEN_ENV = (
    "MCP_RUN_TOKEN_JWKS_URL",
    "MCP_RUN_TOKEN_JWKS_ALLOW_HTTP",
    "MCP_RUN_TOKEN_ISSUER",
    "MCP_RUN_TOKEN_AUDIENCE",
    "MCP_RUN_TOKEN_TENANT",
    "MCP_RUN_TOKEN_AGENTS",
)


def bridge_run_tokens_from_env(env: Mapping[str, str] | None = None):
    """MCP_RUN_TOKEN_*: /mcp also accepts agents' run tokens (see
    miragen.daemon.sessions.run_tokens). None when none of them is set; any
    one set makes every required one required, or startup is refused.

    - MCP_RUN_TOKEN_JWKS_URL: the issuer's public JWKS, https (plain http only
      with MCP_RUN_TOKEN_JWKS_ALLOW_HTTP=true, e.g. an in-cluster service).
    - MCP_RUN_TOKEN_ISSUER / _AUDIENCE: the exact `iss` / `aud`.
    - MCP_RUN_TOKEN_TENANT: the exact `tenant` claim.
    - MCP_RUN_TOKEN_AGENTS: comma-separated agent principals of that tenant
      (`agent.<tenant>.<class>.<name>[.<slot>]`) admitted; written out, never
      defaulted, so turning run tokens on names exactly who gets in.

    No name ends in _FILE: none of these is a secret, and the startup loader
    would read such a variable as a file path."""
    from miragen.daemon.sessions.run_tokens import TENANT_RE, RunTokenSettings, principal_re

    env = os.environ if env is None else env
    if not any(_env_str(env, name) for name in BRIDGE_RUN_TOKEN_ENV):
        return None
    url = _env_str(env, "MCP_RUN_TOKEN_JWKS_URL")
    allow_http = _env_flag(env, "MCP_RUN_TOKEN_JWKS_ALLOW_HTTP")
    parts = urlsplit(url)
    if not (parts.scheme == "https" or (allow_http and parts.scheme == "http")) \
            or not parts.hostname or parts.username or parts.password:
        raise BridgeOAuthConfigError(
            "MCP_RUN_TOKEN_JWKS_URL must be an https URL (plain http only with "
            "MCP_RUN_TOKEN_JWKS_ALLOW_HTTP=true)")
    issuer = _env_str(env, "MCP_RUN_TOKEN_ISSUER")
    audience = _env_str(env, "MCP_RUN_TOKEN_AUDIENCE")
    tenant = _env_str(env, "MCP_RUN_TOKEN_TENANT")
    missing = [name for name, value in (("MCP_RUN_TOKEN_ISSUER", issuer),
                                        ("MCP_RUN_TOKEN_AUDIENCE", audience),
                                        ("MCP_RUN_TOKEN_TENANT", tenant)) if not value]
    if missing:
        raise BridgeOAuthConfigError(f"MCP_RUN_TOKEN_* needs {', '.join(missing)}")
    if not TENANT_RE.fullmatch(tenant):
        raise BridgeOAuthConfigError(f"MCP_RUN_TOKEN_TENANT {tenant!r} is not a tenant id")
    agents = _env_csv(env, "MCP_RUN_TOKEN_AGENTS")
    if not agents:
        raise BridgeOAuthConfigError(
            "MCP_RUN_TOKEN_* needs MCP_RUN_TOKEN_AGENTS: the agent principals admitted, "
            f"comma-separated (agent.{tenant}.<class>.<name>)")
    pattern = principal_re(tenant)
    for agent in agents:
        if not pattern.fullmatch(agent):
            raise BridgeOAuthConfigError(
                f"MCP_RUN_TOKEN_AGENTS: {agent!r} is not an agent principal of {tenant!r} "
                f"(agent.{tenant}.<class>.<name>)")
    return RunTokenSettings(jwks_url=url, issuer=issuer, audience=audience, tenant=tenant,
                            agents=frozenset(agents))


def bridge_oauth_from_env(state_dir: Path, env: Mapping[str, str] | None = None) -> dict | None:
    """The bridge's OAuth settings, or None for bearer only.

    The static client: MCP_BASE_URL + MCP_CLIENT_ID + MCP_CLIENT_SECRET, all
    three or none. Optional upstream sign-in: MCP_IDP_* (see
    bridge_idp_from_env) and MCP_CIMD_ALLOWED_CLIENTS (exact https client_id
    URLs). Without any MCP_IDP_* / MCP_CIMD_* set this is exactly the
    static-client behaviour it always was. With them, anything half-set
    raises BridgeOAuthConfigError: fail closed, never run open. Token storage
    persists in the state dir so a restart does not log every connector out."""
    env = os.environ if env is None else env
    base_url = _env_str(env, "MCP_BASE_URL")
    client_id = _env_str(env, "MCP_CLIENT_ID")
    client_secret = _env_str(env, "MCP_CLIENT_SECRET")
    idp = bridge_idp_from_env(env)
    cimd = _env_csv(env, "MCP_CIMD_ALLOWED_CLIENTS")
    for url in cimd:
        if not _https_url(url, need_path=True):
            raise BridgeOAuthConfigError(
                f"MCP_CIMD_ALLOWED_CLIENTS: {url!r} is not an exact https client_id URL")
    if cimd and idp is None:
        raise BridgeOAuthConfigError(
            "MCP_CIMD_ALLOWED_CLIENTS without MCP_IDP_*: every account on the listed platform "
            "could get a token; set the identity provider too")
    managed = bridge_managed_sign_in_from_env(env)
    if managed is not None and (idp is None or not cimd):
        raise BridgeOAuthConfigError(
            "MCP_MANAGED_SIGNIN_ISSUER needs MCP_IDP_* (the person is looked up there) and "
            "MCP_CIMD_ALLOWED_CLIENTS (only those clients may present an assertion)")
    store_groups = bridge_store_groups_from_env(env, idp=idp, managed=managed)
    static = bool(client_id and client_secret)
    if idp is None:
        if not (base_url and static):
            if any((base_url, client_id, client_secret)):
                logger.warning("bridge MCP: MCP_BASE_URL/MCP_CLIENT_ID/MCP_CLIENT_SECRET are all "
                               "required together; OAuth disabled, bearer only")
            return None
    else:
        if not base_url:
            raise BridgeOAuthConfigError(
                "MCP_IDP_* needs MCP_BASE_URL: people sign in through /mcp's OAuth flow")
        if (client_id or client_secret) and not static:
            raise BridgeOAuthConfigError(
                "MCP_CLIENT_ID and MCP_CLIENT_SECRET are required together")
        if not (static or cimd):
            raise BridgeOAuthConfigError(
                "MCP_IDP_* needs a client to sign in with: MCP_CIMD_ALLOWED_CLIENTS or the "
                "MCP_CLIENT_ID/MCP_CLIENT_SECRET pair")
    extras = _env_csv(env, "MCP_CLIENT_REDIRECT_URIS")
    redirect_uris = list(BRIDGE_DEFAULT_REDIRECT_URIS) + [
        u for u in extras if u not in BRIDGE_DEFAULT_REDIRECT_URIS
    ]
    return {
        "base_url": base_url,
        "client_id": client_id if static else None,
        "client_secret": client_secret if static else None,
        "auto_approve": _env_str(env, "MCP_AUTO_APPROVE").lower() == "true",
        "redirect_uris": redirect_uris,
        "storage_path": str(state_dir / "oauth-state.sqlite"),
        "idp": idp,
        "cimd_allowed_clients": cimd,
        "managed_sign_in": managed,
        "store_groups": store_groups,
    }


def bridge_oauth_provider_kwargs(oauth: dict) -> dict:
    """origo's OAuthProvider arguments for the bridge settings `oauth`.

    Without an identity provider this is the static-client flow as before:
    the predefined confidential client, approve page (or auto_approve), and
    every newer origo option passed explicitly off.

    With one, people sign in at the upstream provider behind its group gate
    (origo then never shows the approve page); the static client keeps
    working alongside, and listed CIMD clients may come in by their URL."""
    client_id = oauth.get("client_id")
    kwargs: dict = {
        "base_url": oauth["base_url"],
        "clients": {},
        "client_redirect_uris": {},
        "auto_approve": bool(oauth.get("auto_approve", False)),
        "mcp_path": "/mcp",
        "storage_path": oauth.get("storage_path"),
        # origo >=0.4 refuses /authorize without an identity provider unless
        # this is on; the origo this ran on before (0.3) had no such gate and
        # behaved as if it were. On for the static-client path so an unset
        # MCP_IDP_* changes nothing: that client is confidential, so a code
        # from the approve page is useless without its secret at /token.
        # Passed explicitly (never left to origo's env var); False below once
        # people sign in upstream.
        "allow_unauthenticated_consent": True,
        # Explicitly off rather than left to origo's defaults: without
        # MCP_IDP_* nothing may enable registration, CIMD, upstream or
        # managed sign-in.
        "public_registration": False,
        "cimd_allowed_clients": None,
        "identity_provider": None,
        "managed_sign_in": None,
    }
    if client_id:
        kwargs["clients"] = {client_id: oauth["client_secret"]}
        kwargs["client_redirect_uris"] = {client_id: list(oauth["redirect_uris"])}
    idp = oauth.get("idp")
    if not idp:
        return kwargs

    from origo import IdentityProvider, ManagedSignIn

    kwargs["allow_unauthenticated_consent"] = False
    idp_kwargs: dict = {
        "issuer": idp["issuer"],
        "client_id": idp["client_id"],
        "client_secret": idp["client_secret"],
        "allowed_groups": list(idp["allowed_groups"]),
        "groups_claim": idp.get("groups_claim") or "groups",
        "recheck_on_refresh": bool(idp.get("recheck_on_refresh", False)),
        "token_key_files": list(idp.get("token_key_files") or ()) or None,
    }
    # Left out when unset so origo's own defaults apply.
    if idp.get("scopes"):
        idp_kwargs["scopes"] = list(idp["scopes"])
    if idp.get("max_grant_age"):
        idp_kwargs["max_grant_age"] = int(idp["max_grant_age"])
    kwargs["identity_provider"] = IdentityProvider(**idp_kwargs)
    cimd = list(oauth.get("cimd_allowed_clients") or ())
    if cimd:
        # origo resolves a CIMD client_id only in its public mode; with the
        # allowlist set it accepts just those URLs and turns /register off.
        kwargs["public_registration"] = True
        kwargs["cimd_allowed_clients"] = cimd
    managed = oauth.get("managed_sign_in")
    if managed:
        # group_paths follows the provider's own group form, so
        # MCP_IDP_ALLOWED_GROUPS and MCP_STORE_GROUPS mean the same on both
        # sign-in paths. directory_url None lets
        # origo fall back to its own env var, else the issuer's host.
        kwargs["managed_sign_in"] = ManagedSignIn(
            issuer=managed["issuer"], tenant=managed.get("tenant"),
            directory_url=managed.get("directory_url"),
            group_paths=bool(managed.get("group_paths")))
    return kwargs


BRIDGE_DEFAULT_REDIRECT_URIS = (
    "https://claude.ai/api/mcp/auth_callback",
    "https://claude.com/api/mcp/auth_callback",
)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_recall_selector(recall):
    """sessions.yaml `recall` → the selector, or None when the lane is off or
    no model is configured. Nothing heavy is imported: pydantic-ai loads on
    the first selection, and `claude-code:` only checks that the CLI and a
    subscription credential are visible (a warning — the lane fails closed)."""
    if not (recall.enabled and recall.model):
        return None
    from miragen.memory.selection import build_model_selector, selector_backend

    if selector_backend(recall.model) == "claude-code":
        from miragen.memory.claude_code import unavailable_reason

        reason = unavailable_reason()
        if reason:
            logger.warning(f"recall.model {recall.model}: {reason}; every selection "
                           "will fail and optional recall will inject nothing")
    return build_model_selector(
        recall.model, base_url=recall.base_url, api_key_env=recall.api_key_env,
        timeout_s=recall.timeout_s,
    )


def _build_session_plane(config_path: str):  # pragma: no cover - deployment wiring
    """The external-session plane from MIRAGEND_SESSIONS_CONFIG: secrets
    via the *_FILE loader, the recall selector only when a model is
    configured (pydantic-ai is imported lazily for it), OTLP telemetry
    under the daemon's own service name when MIRAGEN_OTLP_ENDPOINT is set."""
    from miragen.daemon.sessions.config import load_sessions_config

    config = load_sessions_config(config_path)
    selector = build_recall_selector(config.recall)
    telemetry = None
    otlp_endpoint = os.getenv("MIRAGEN_OTLP_ENDPOINT")
    if otlp_endpoint:
        from miragen.telemetry import MiragenTelemetry

        telemetry = MiragenTelemetry(
            endpoint=otlp_endpoint, agent_name="miragend", agent_mode="daemon",
            service_name="miragend", service_version=_miragen_version(),
            deployment_environment=os.getenv("MIRAGEN_DEPLOYMENT_ENV"),
            token=os.getenv("MIRAGEN_OTLP_TOKEN"), auth_header=os.getenv("MIRAGEN_OTLP_AUTH"),
        )
    plane = SessionPlane(config, selector=selector, telemetry=telemetry)
    logger.info(
        f"session plane enabled: principal={config.principal} state={plane.state_dir} "
        f"recall={f'on ({selector.backend})' if selector else 'off'} "
        f"provision={config.scopes.provision}"
    )
    return plane


def _build_harness_setup(sessions: SessionPlane | None):
    """The harness setup service from sessions.yaml's `harness_setup` block
    (+ MIRAGEND_HARNESS_SETUP_* env). A daemon without a session plane has
    no bridge to point harnesses at, and none is built."""
    if sessions is None:
        return None
    from miragen.daemon.harness_setup import HarnessSetupService, resolve_harness_setup

    return HarnessSetupService(resolve_harness_setup(sessions.config.harness_setup))


def main() -> None:  # pragma: no cover - exercised only in a real deployment
    import uvicorn

    logging.basicConfig(level=logging.INFO)

    # *_FILE secrets FIRST — before anything reads MIRAGEND_TOKEN or the
    # Loimi credentials. (Found live: a MIRAGEND_TOKEN_FILE resolved after
    # the token was read left the API unguarded while logging nothing
    # worse than the usual empty-token warning.)
    from miragen.file_secrets import load_file_secrets

    load_file_secrets()

    # Optional error reporting (miragen[sentry] + SENTRY_DSN); inert otherwise.
    # After the *_FILE resolution so SENTRY_DSN_FILE works either way.
    from miragen.observability import init_sentry

    init_sentry("miragend")

    token = os.getenv("MIRAGEND_TOKEN", "")
    if not token:
        logger.warning(
            "MIRAGEND_TOKEN is empty — the API is unguarded and relies entirely "
            "on network isolation (Docker network, or a loopback bind). Set "
            "MIRAGEND_TOKEN before exposing miragend beyond that."
        )

    sessions_config = os.getenv("MIRAGEND_SESSIONS_CONFIG")
    sessions = _build_session_plane(sessions_config) if sessions_config else None
    harness_setup = _build_harness_setup(sessions)

    remotes = load_remotes(os.getenv("MIRAGEND_REMOTES_CONFIG"))
    lifecycle_enabled = os.getenv("MIRAGEND_LIFECYCLE", "on").lower() not in (
        "off", "0", "false", "no",
    )
    if not lifecycle_enabled:
        if sessions is None and not remotes:
            raise SystemExit(
                "MIRAGEND_LIFECYCLE=off and no sessions or remotes configured: nothing to serve"
            )
        app = create_app(
            None, token=token, sessions=sessions, remotes=remotes,
            bridge_oauth=bridge_oauth_from_env(sessions.state_dir) if sessions and sessions.config.mcp.enabled else None,
            bridge_run_tokens=bridge_run_tokens_from_env() if sessions and sessions.config.mcp.enabled else None,
            harness_setup=harness_setup,
        )
        uvicorn.run(
            app,
            host=os.getenv("MIRAGEND_HOST", "127.0.0.1"),
            port=int(os.getenv("MIRAGEND_PORT", "8420")),
        )
        return

    try:
        import docker
    except ImportError as exc:
        raise SystemExit(
            "miragend requires the daemon extra: pip install miragen[daemon] "
            "(or set MIRAGEND_LIFECYCLE=off to run the session plane alone)"
        ) from exc

    from miragen.daemon.schedules import build_scheduler

    workspace = Path(os.getenv("MIRAGEN_WORKSPACE", "/opt/miragen"))

    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "agents").mkdir(parents=True, exist_ok=True)

    # Which substrate spawned agents run on — a miragend deployment-level
    # choice, orthogonal to which control plane (mirarun or otherwise) is
    # calling this daemon's API: every caller drives the same /agents
    # endpoints regardless. Image-contract validation still needs a Docker
    # client either way (see LifecycleCore.__init__), so docker.from_env()
    # runs unconditionally.
    substrate = os.getenv("MIRAGEN_SPAWN_SUBSTRATE", "docker-compose")
    spawn_driver = None
    if substrate == "kubernetes":
        from miragen.daemon.spawn.kubernetes import KubernetesSpawnDriver

        spawn_driver = KubernetesSpawnDriver.from_incluster_config()
    elif substrate != "docker-compose":
        raise SystemExit(
            f"MIRAGEN_SPAWN_SUBSTRATE={substrate!r} is not recognized "
            "(expected 'docker-compose' or 'kubernetes')"
        )

    core = LifecycleCore(
        workspace,
        docker.from_env(),
        base_image=os.getenv("MIRAGEN_BASE_IMAGE", "ghcr.io/ieepirzy/miragen:latest"),
        internal_token=os.getenv("MIRAGEN_INTERNAL_TOKEN", ""),
        spawn_driver=spawn_driver,
    )
    if core.isolated:
        from miragen.daemon.core import check_isolated_tokens

        check_isolated_tokens(token, os.getenv("MIRAGEN_INTERNAL_TOKEN", ""))
        core.start_peer_reconciler()
    core.ensure_network()

    import miragen.daemon.schedules as schedules_module

    schedules_module.set_endpoint_resolver(core.endpoint)

    # An isolated daemon shares no network with its agents, so a re-trigger
    # could never reach one: no schedules there.
    schedules = (
        None if core.isolated
        else ScheduleStore(build_scheduler(workspace / "retriggers.sqlite"))
    )
    app = create_app(
        core,
        schedules,
        remotes=remotes,
        token=token,
        internal_token=os.getenv("MIRAGEN_INTERNAL_TOKEN", ""),
        sessions=sessions,
        bridge_oauth=(
            bridge_oauth_from_env(sessions.state_dir)
            if sessions is not None and sessions.config.mcp.enabled else None
        ),
        bridge_run_tokens=(
            bridge_run_tokens_from_env()
            if sessions is not None and sessions.config.mcp.enabled else None
        ),
        harness_setup=harness_setup,
    )

    if schedules is not None:
        @app.router.on_event("startup")
        async def _start_scheduler() -> None:
            schedules.start()

        @app.router.on_event("shutdown")
        async def _stop_scheduler() -> None:
            schedules.shutdown()

    uvicorn.run(
        app,
        host=os.getenv("MIRAGEND_HOST", "0.0.0.0"),
        port=int(os.getenv("MIRAGEND_PORT", "8000")),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
