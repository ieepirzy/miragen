"""miragend's session plane end-to-end against the in-process ephemeral
memory backend: registration, project → scope resolution and
auto-provisioning, context injection at start/restore, prompt-time
recall, out-of-band capture (idempotent), compaction + session-end
episodes and checkpoints, explicit degradation when Loimi is unreachable
or a scope is not provisioned, journal replay after a daemon restart,
registry persistence, the liveness sweep, parent/child tracking, the
HTTP surface (auth, malformed-event accounting, health) and OTLP spans."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from miragen.daemon.api import DAEMON_CAPABILITIES, create_app
from miragen.daemon.sessions.config import (
    Housekeeping,
    ProjectBinding,
    ScopePolicy,
    SessionsConfig,
    SessionsRecall,
    load_sessions_config,
)
from miragen.daemon.sessions.models import EventEnvelope, ProjectIdentity
from miragen.daemon.sessions.plane import SessionPlane
from miragen.daemon.sessions.projects import assign_scopes, normalize_remote, project_slug
from miragen.daemon.sessions.store import StoreClient
from miragen.memory.client import MemoryClient
from miragen.memory.ephemeral import EphemeralMemoryService, provision_profile
from miragen.memory.selection import Selection, SelectionResult
from miragen.models import MemoryScopesSpec
from miragen.telemetry import MiragenTelemetry
from miragen_hook.normalize import normalize_hook_payload

PRINCIPAL = "assistant"
SHARED = "profile:assistant"
REPO = ProjectIdentity(
    id="github.com/org/repo", slug="github.com-org-repo", name="repo",
    root="/w/repo", remote="git@github.com:org/repo.git",
)
OTHER = ProjectIdentity(
    id="github.com/org/other", slug="github.com-org-other", name="other",
    root="/w/other", remote="https://github.com/org/other.git",
)
PROJECT_SCOPE = "group:project.github.com-org-repo"
CLAUDE = {"session_id": "s-1", "transcript_path": "/t.jsonl", "cwd": "/w/repo",
          "permission_mode": "default"}


LOCAL_HOST = "desk"
STORE_TOKEN = "store-secret"


def envelope(hook_event: str, *, harness="claude-code", session="s-1", cwd="/w/repo",
             pid=4242, client_extra=None, host=None, remote=None, project_remote=None,
             **payload) -> EventEnvelope:
    """An envelope exactly as miragen_hook would post it for this hook."""
    raw = {**CLAUDE, "session_id": session, "cwd": cwd, "hook_event_name": hook_event, **payload}
    event = normalize_hook_payload(harness, raw)
    assert event is not None, hook_event
    return EventEnvelope.model_validate({
        "harness": harness, "session_id": session, "event": event.to_dict(),
        "client": {"pid": pid, "cwd": cwd, "user": "ilari", "adapter": "miragen-hook/1",
                   "host": host, "remote": remote, "project_remote": project_remote,
                   **(client_extra or {})},
    })


class FakeStore:
    """Loimi's /v0 artifact store, enough of it for the plane and the
    bridge tools: runs, artifacts, lineage, search, namespaces. Bearer
    must be the store token — the operator credential, never a memory
    principal's."""

    def __init__(self, token: str = STORE_TOKEN, namespaces=("mira", "infra", "muutto365")):
        self.token = token
        self.namespaces = {n: {"id": n, "description": n} for n in namespaces}
        self.runs: dict[str, dict] = {}
        self.artifacts: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    # The nodes Loimi's service.run_tree, artifact_lineage and
    # _artifact_summary build: a summary has a preview, never the content.
    def _summary(self, artifact_id: str) -> dict:
        a = self.artifacts.get(artifact_id) or {"id": artifact_id, "kind": "report", "content": ""}
        content = a.get("content")
        return {"id": a["id"], "kind": a["kind"], "content_hash": "sha256:" + "0" * 64,
                "content_preview": content[:200] if content is not None else None,
                "content_ref": a.get("content_ref"), "producer": a.get("producer"),
                "namespaces": a.get("namespaces", []),
                "created_at": "2026-12-22T00:00:00Z", "as_of": None}

    def _run_node(self, run_id: str) -> dict:
        return {"run": self.runs.get(run_id),
                "artifacts": [self._summary(a["id"]) for a in self.artifacts.values()
                              if a["producer"]["run_id"] == run_id],
                "children": [self._run_node(r["id"]) for r in self.runs.values()
                             if r.get("parent_run_id") == run_id]}

    def _lineage_node(self, artifact_id: str, via_edge: str | None = None) -> dict:
        sources = (self.artifacts.get(artifact_id) or {}).get("sources", [])
        node = {"artifact": self._summary(artifact_id),
                "children": [self._lineage_node(s, "derived_from") for s in sources]}
        return node if via_edge is None else {**node, "via_edge": via_edge}

    def _handle(self, request: httpx.Request) -> httpx.Response:
        import uuid

        path = request.url.path
        self.requests.append((request.method, path))
        if request.headers.get("authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"detail": "unauthenticated", "code": "unauthenticated"})
        body = json.loads(request.content) if request.content else {}
        if request.method == "POST" and path == "/v0/runs":
            if body["namespace"] not in self.namespaces:
                return httpx.Response(422, json={"detail": "unknown namespace", "code": "unknown_namespace"})
            run = {"id": str(uuid.uuid4()), "agent_id": body["agent_id"], "task": body["task"],
                   "namespace": body["namespace"], "parent_run_id": body.get("parent_run_id"),
                   "status": "running", "finished_at": None}
            self.runs[run["id"]] = run
            return httpx.Response(201, json=run)
        if request.method == "PATCH" and path.startswith("/v0/runs/"):
            run = self.runs.get(path.rsplit("/", 1)[-1])
            if run is None:
                return httpx.Response(404, json={"detail": "no run", "code": "not_found"})
            if run["status"] != "running":
                return httpx.Response(409, json={"detail": "closed", "code": "illegal_transition"})
            run["status"] = body["status"]
            return httpx.Response(200, json=run)
        if request.method == "GET" and path.endswith("/tree"):
            run_id = path.split("/")[3]
            return httpx.Response(200, json=self._run_node(run_id))
        if request.method == "POST" and path == "/v0/artifacts":
            run = self.runs.get(str(body["run_id"]))
            if run is None or run["status"] != "running":
                return httpx.Response(409, json={"detail": "run not open", "code": "illegal_transition"})
            artifact = {"id": str(uuid.uuid4()), "kind": body["kind"], "content": body.get("content"),
                        "properties": body.get("properties", {}),
                        "producer": {"agent_id": run["agent_id"], "run_id": run["id"]},
                        "sources": body.get("sources", []),
                        "namespaces": [{"namespace": run["namespace"], "tier": "provenance",
                                        "status": "confirmed", "source": "run"}]}
            self.artifacts[artifact["id"]] = artifact
            return httpx.Response(201, json=artifact)
        if request.method == "GET" and path.startswith("/v0/artifacts/"):
            parts = path.split("/")
            artifact = self.artifacts.get(parts[3])
            if artifact is None:
                return httpx.Response(404, json={"detail": "no artifact", "code": "not_found"})
            if path.endswith("/lineage"):
                return httpx.Response(200, json=self._lineage_node(artifact["id"]))
            return httpx.Response(200, json={**artifact, "edges": [
                {"other_id": s, "edge_type": "derived_from", "direction": "out"} for s in artifact["sources"]]})
        if request.method == "POST" and path == "/v0/search":
            q = (body.get("q") or "").lower()
            items = [{"id": a["id"], "kind": a["kind"], "preview": (a["content"] or "")[:200],
                      "namespaces": [n["namespace"] for n in a["namespaces"]]}
                     for a in self.artifacts.values() if q in (a["content"] or "").lower()]
            return httpx.Response(200, json={"items": items[: body.get("limit") or 50], "next_cursor": None})
        if request.method == "GET" and path == "/v0/namespaces":
            return httpx.Response(200, json=list(self.namespaces.values()))
        return httpx.Response(404, json={"detail": f"no route {request.method} {path}", "code": "not_found"})


def _resolver(cwd):
    return {"/w/repo": REPO, "/w/other": OTHER}.get(cwd or "", ProjectIdentity(
        id=f"path:{cwd}", slug=project_slug(f"path:{cwd}"), name="x", root=cwd or "/",
    ))


class Harness:
    """A plane over a fresh ephemeral Loimi, with everything a real
    deployment would have provisioned by hand: the principal, its token,
    and the shared read scope."""

    def __init__(self, tmp_path, *, config: SessionsConfig | None = None,
                 operator=True, alive=None, transport_error=False, selector=None,
                 telemetry=None, service=None, store=True, store_error=False, environ=None):
        self.service = service or EphemeralMemoryService()
        self.fake_store = FakeStore()
        self.token = provision_profile(self.service, PRINCIPAL, MemoryScopesSpec(
            read=[SHARED], propose=[SHARED], default_write=SHARED,
        ))
        self.config = config or SessionsConfig(
            principal=PRINCIPAL,
            scopes=ScopePolicy(shared_read=[SHARED], provision="auto"),
            recall=SessionsRecall(enabled=selector is not None, on_prompt=True, min_prompt_chars=5),
            housekeeping=Housekeeping(retention_hours=1, stale_after_minutes=30, sweep_interval_seconds=5),
        )
        self.environ = {"LOIMI_MEMORY_URL": "http://loimi.test", "LOIMI_MEMORY_TOKEN": self.token}
        if environ is not None:
            self.environ = environ
        if operator:
            self.environ["LOIMI_OPERATOR_TOKEN"] = self.service.operator_token
        self.alive = set(alive or {4242})
        self.state_dir = tmp_path / "state"

        def failing_transport(request):
            raise httpx.ConnectError("connection refused", request=request)

        transport = httpx.MockTransport(failing_transport) if transport_error else self.service.transport()
        self.transport = transport
        if store:
            store_transport = (httpx.MockTransport(failing_transport) if store_error
                               else self.fake_store.transport())
            store_client = StoreClient(
                self.config.store, environ=self.environ, transport=store_transport,
                base_url="http://loimi.test", token=STORE_TOKEN,
            )
        else:
            store_client = None
        self.plane = SessionPlane(
            self.config, state_dir=self.state_dir, environ=self.environ,
            client_factory=lambda spec: MemoryClient(
                spec, transport=transport, base_url="http://loimi.test", token=self.token),
            operator_client_factory=lambda tok: MemoryClient(
                _dummy_spec(), transport=transport, base_url="http://loimi.test", token=tok),
            resolver=_resolver, is_alive=lambda pid: pid in self.alive,
            selector=selector, telemetry=telemetry,
            store_client=store_client, local_host=LOCAL_HOST,
        )
        if not store:
            self.plane.store = None

    async def send(self, *args, **kwargs):
        result = await self.plane.handle(envelope(*args, **kwargs))
        return result

    async def drain(self):
        await self.plane.drain()

    def events(self, kind_prefix: str | None = None):
        events = list(self.service.events.values())
        if kind_prefix:
            events = [e for e in events if str(e["source"]["kind"]).startswith(kind_prefix)]
        return events

    def context_state(self, scope=PROJECT_SCOPE):
        for context in self.service.contexts.values():
            if context["scope_id"] == scope:
                return context["state"]
        return None


def _dummy_spec():
    from miragen.models import MemorySpec

    return MemorySpec(scopes=MemoryScopesSpec(read=[], propose=["x"], default_write="x"))


# ── project identity + scope policy (pure) ──────────────────────────────────


class TestProjectIdentity:
    @pytest.mark.parametrize("url,expected", [
        ("git@github.com:org/Repo.git", "github.com/org/repo"),
        ("https://user@github.com/org/repo/", "github.com/org/repo"),
        ("ssh://git@gitea.local:2222/org/repo.git", "gitea.local/org/repo"),
        ("https://github.com/org/repo", "github.com/org/repo"),
    ])
    def test_remote_normalization(self, url, expected):
        assert normalize_remote(url) == expected

    def test_slug_is_scope_id_safe(self):
        slug = project_slug("path:/home/ilari/Software/Repositories/movingfirm-backend")
        assert slug == "path-home-ilari-software-repositories-movingfirm-backend"
        assert f"group:project.{slug}"[:128] == f"group:project.{slug}"

    def test_template_and_binding(self):
        policy = ScopePolicy(shared_read=[SHARED])
        templated = assign_scopes(policy, [], REPO)
        assert (templated.write, templated.templated) == (PROJECT_SCOPE, True)
        assert templated.read == [SHARED, PROJECT_SCOPE]
        bound = assign_scopes(policy, [ProjectBinding(
            match="git@github.com:org/repo.git", scope="group:repo-x", read=["shared:platform"],
        )], REPO)
        assert (bound.write, bound.templated) == ("group:repo-x", False)
        assert bound.read == [SHARED, "shared:platform", "group:repo-x"]
        by_path = assign_scopes(policy, [ProjectBinding(match="/w", scope="group:w")], REPO)
        assert by_path.write == "group:w"

    def test_config_file_round_trip(self, tmp_path):
        path = tmp_path / "sessions.yaml"
        path.write_text("principal: assistant\nscopes:\n  shared_read: [profile:assistant]\n"
                        "projects:\n  - match: github.com/org/repo\n    scope: group:x\n")
        config = load_sessions_config(path)
        assert config.projects[0].scope == "group:x"
        assert config.recall.on_prompt is True
        path.write_text("principal: assistant\nscopes:\n  project_scope: no-slug-here\n")
        with pytest.raises(ValueError, match="slug"):
            load_sessions_config(path)


def test_file_secrets_resolve_before_use(tmp_path):
    """The daemon reads MIRAGEND_TOKEN and the Loimi credentials from
    *_FILE variables the way the systemd unit delivers them; an empty
    (defined) value must stay empty, never fall back to a default."""
    from miragen.file_secrets import load_file_secrets

    secret = tmp_path / "token"
    secret.write_text("s3cret\n")
    env = {"MIRAGEND_TOKEN_FILE": str(secret), "LOIMI_MEMORY_TOKEN": "",
           "MISSING_FILE": str(tmp_path / "nope")}
    load_file_secrets(env)
    assert env["MIRAGEND_TOKEN"] == "s3cret"
    assert "MIRAGEND_TOKEN_FILE" not in env
    assert env["LOIMI_MEMORY_TOKEN"] == ""
    assert "MISSING" not in env and "MISSING_FILE" in env


# ── the lifecycle paths ─────────────────────────────────────────────────────


class TestSessionStart:
    async def test_registers_provisions_and_injects(self, tmp_path):
        h = Harness(tmp_path)
        result = await h.send("SessionStart", source="startup")
        assert result.state == "active"
        assert result.context is not None
        assert "[session context" in result.context
        assert "project=github.com/org/repo" in result.context
        assert "[memory guide v" in result.context
        assert "working state" in result.context
        assert result.detail is None  # not degraded

        session = h.plane.registry.get("claude-code:s-1")
        assert session.project.id == "github.com/org/repo"
        assert session.scope == PROJECT_SCOPE
        assert session.pid == 4242 and session.cwd == "/w/repo"
        assert PROJECT_SCOPE in h.service.service_scopes() if hasattr(h.service, "service_scopes") else PROJECT_SCOPE in h.service.scopes
        assert (PRINCIPAL, PROJECT_SCOPE, "propose") in h.service.grants
        stats = h.plane.stats
        assert (stats.sessions_registered, stats.provisioned_scopes, stats.injections) == (1, 1, 1)
        assert stats.retrieval_failures == 0
        assert stats.last_loimi_ok_at is not None
        # A manifest recorded the injection (what was ACTUALLY injected).
        assert any(m["run_ref"] == "claude-code:s-1" for m in h.service.manifests)

    async def test_second_session_same_project_reuses_scope(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("SessionStart", source="startup", session="s-2", pid=4243)
        assert h.plane.stats.provisioned_scopes == 1
        assert len(h.plane.registry.list(active_only=True)) == 2
        assert len(h.plane._lifecycles) == 1

    async def test_projects_are_isolated(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("SessionStart", source="startup", session="s-2", cwd="/w/other")
        a = h.plane.registry.get("claude-code:s-1")
        b = h.plane.registry.get("claude-code:s-2")
        assert a.scope != b.scope
        spec_a = h.plane._lifecycles[a.scope].spec
        assert b.scope not in spec_a.scopes.read
        assert spec_a.scopes.read == [SHARED, a.scope]

    async def test_explicit_binding_wins_and_is_not_provisioned(self, tmp_path):
        config = SessionsConfig(
            principal=PRINCIPAL, scopes=ScopePolicy(shared_read=[SHARED]),
            projects=[ProjectBinding(match="github.com/org/repo", scope="group:repo-x")],
            recall=SessionsRecall(enabled=False),
        )
        h = Harness(tmp_path, config=config)
        # Bound scopes are the operator's responsibility: provision by hand.
        h.service.scopes["group:repo-x"] = {"kind": "group"}
        for verb in ("read", "propose", "resolve", "retract"):
            h.service.grants.add((PRINCIPAL, "group:repo-x", verb))
        result = await h.send("SessionStart", source="startup")
        assert "scope=group:repo-x" in result.context
        assert h.plane.stats.provisioned_scopes == 0

    async def test_unprovisioned_manual_scope_degrades_explicitly(self, tmp_path):
        config = SessionsConfig(
            principal=PRINCIPAL, scopes=ScopePolicy(shared_read=[SHARED], provision="manual"),
            recall=SessionsRecall(enabled=False),
        )
        h = Harness(tmp_path, config=config)
        result = await h.send("SessionStart", source="startup")
        assert result.context is not None
        assert "MEMORY DEGRADED" in result.context
        assert result.detail and "refused" in result.detail
        assert h.plane.stats.retrieval_failures == 1
        assert h.plane.stats.last_loimi_error

    async def test_auto_without_operator_uses_fallback_or_degrades(self, tmp_path):
        config = SessionsConfig(
            principal=PRINCIPAL,
            scopes=ScopePolicy(shared_read=[SHARED], provision="auto", fallback_write=SHARED),
            recall=SessionsRecall(enabled=False),
        )
        h = Harness(tmp_path, config=config, operator=False)
        result = await h.send("SessionStart", source="startup")
        assert "scope=profile:assistant" in result.context
        assert "MEMORY DEGRADED" not in result.context
        assert "not provisioned" in result.detail and "fallback profile:assistant" in result.detail
        assert PROJECT_SCOPE in h.plane.describe()["scopes"]["unprovisionable"]

        strict = SessionsConfig(principal=PRINCIPAL, scopes=ScopePolicy(
            shared_read=[SHARED], provision="auto"), recall=SessionsRecall(enabled=False))
        h2 = Harness(tmp_path / "2", config=strict, operator=False)
        result = await h2.send("SessionStart", source="startup")
        # No fallback: the project scope is tried anyway and Loimi's refusal
        # reaches the model as an explicit degradation, never as silence.
        assert result.context is not None and "MEMORY DEGRADED" in result.context
        assert "not provisioned" in result.detail and "refused" in result.detail
        assert h2.plane.stats.retrieval_failures == 1

    async def test_no_cwd_means_no_scope_never_a_random_one(self, tmp_path):
        h = Harness(tmp_path)
        result = await h.plane.handle(EventEnvelope.model_validate({
            "harness": "codex", "session_id": "cx-1",
            "event": {"name": "context.started", "original_event": "SessionStart"},
            "client": {},
        }))
        assert result.context is None
        assert "no working directory" in result.detail
        await h.plane.handle(EventEnvelope.model_validate({
            "harness": "codex", "session_id": "cx-1",
            "event": {"name": "turn.finished", "original_event": "Stop", "content": "x"},
        }))
        await h.drain()
        assert h.events() == []
        assert h.plane.stats.capture_failures == 1


class TestCapture:
    async def test_prompt_and_turn_are_captured_idempotently(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("UserPromptSubmit", prompt="fix the flaky test", prompt_id="p-1")
        await h.send("Stop", last_assistant_message="fixed it", prompt_id="p-1")
        await h.drain()
        kinds = sorted(e["source"]["kind"] for e in h.events("harness:"))
        assert kinds == ["harness:input.received", "harness:turn.finished"]
        prompt_event = next(e for e in h.events("harness:input"))
        assert prompt_event["content"] == "fix the flaky test"
        assert prompt_event["attributes"]["harness"] == "claude-code"
        assert prompt_event["attributes"]["instance"] == REPO.slug

        # Redelivery (hook retried / journal replayed) writes nothing new.
        await h.send("Stop", last_assistant_message="fixed it", prompt_id="p-1")
        await h.drain()
        assert len(h.events("harness:")) == 2
        session = h.plane.registry.get("claude-code:s-1")
        assert (session.counters.prompts, session.counters.turns) == (1, 2)
        assert session.prompts == ["fix the flaky test"]

    async def test_tool_failure_and_children(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("PostToolUseFailure", tool_name="Bash", tool_use_id="t-1",
                     error="Exit code 1", tool_input={"command": "secret"})
        await h.send("SubagentStart", agent_id="a-1", agent_type="Explore")
        await h.send("SubagentStop", agent_id="a-1", agent_type="Explore",
                     last_assistant_message="found it")
        await h.drain()
        session = h.plane.registry.get("claude-code:s-1")
        assert session.counters.tool_failures == 1
        assert session.children["a-1"].agent_type == "Explore"
        assert session.children["a-1"].finished_at is not None
        kinds = sorted(e["source"]["kind"] for e in h.events("harness:"))
        assert kinds == ["harness:context.child_finished", "harness:tool.finished"]
        assert "secret" not in json.dumps(h.events("harness:tool"))

    async def test_parent_session_is_preserved(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", harness="codex", session="child",
                     client_extra={"parent_session": "claude-code:s-1", "agent": "reviewer"})
        session = h.plane.registry.get("codex:child")
        assert session.parent_session == "claude-code:s-1"
        assert session.agent == "reviewer"


class TestCompactionAndFinalization:
    async def test_precompact_writes_episode_and_checkpoint_then_restore_sees_it(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("UserPromptSubmit", prompt="migrate the booking table", prompt_id="p-1")
        await h.send("Stop", last_assistant_message="migration written, tests green", prompt_id="p-1")
        await h.send("PreCompact", compaction_trigger="auto")
        await h.drain()

        episodes = h.events("session_episode")
        assert len(episodes) == 1
        content = episodes[0]["content"]
        assert "Session episode (compact-1)" in content
        assert "migrate the booking table" in content
        assert "migration written, tests green" in content
        assert episodes[0]["attributes"]["occurrence"] == "compact-1"
        assert episodes[0]["attributes"]["project"] == "github.com/org/repo"

        state = h.context_state()
        assert state["last_session"]["occurrence"] == "compact-1"
        assert state["last_session"]["last_prompt"] == "migrate the booking table"
        assert h.plane.stats.checkpoints == 1

        restored = await h.send("SessionStart", source="compact")
        assert "migrate the booking table" in restored.context  # working state came back
        assert h.plane.registry.get("claude-code:s-1").counters.injections == 2

    async def test_session_end_finalizes_idempotently_and_clears_journal(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("UserPromptSubmit", prompt="hello there", prompt_id="p-1")
        journal_file = next((h.state_dir / "journal").glob("*.jsonl"))
        assert journal_file.exists()
        await h.send("SessionEnd", reason="prompt_input_exit")
        await h.drain()
        session = h.plane.registry.get("claude-code:s-1")
        assert (session.state, session.end_reason) == ("ended", "prompt_input_exit")
        assert session.episodes_written == ["end"]
        assert not journal_file.exists()
        assert h.plane.stats.episodes == 1

        await h.send("SessionEnd", reason="prompt_input_exit")
        await h.drain()
        assert len(h.events("session_episode")) == 1
        assert len(h.events("harness:context.closed")) == 1


class TestDegradation:
    async def test_loimi_unreachable_fails_open_and_is_counted(self, tmp_path):
        h = Harness(tmp_path, transport_error=True)
        result = await h.send("SessionStart", source="startup")
        assert result.context is not None
        assert "MEMORY DEGRADED" in result.context
        assert "unreachable" in result.detail
        await h.send("Stop", last_assistant_message="x")
        await h.send("SessionEnd", reason="other")
        await h.drain()
        stats = h.plane.stats
        assert stats.retrieval_failures == 1
        assert stats.capture_failures >= 2  # the Stop capture + finalization
        assert "unreachable" in stats.last_loimi_error
        assert stats.last_loimi_ok_at is None
        # Unreachability is transient: the scope is NOT marked unprovisionable.
        assert h.plane.describe()["scopes"]["unprovisionable"] == {}
        # The journal is kept: nothing was written, so replay can still do it.
        assert list((h.state_dir / "journal").glob("*.jsonl"))
        assert await h.plane.probe_loimi() is False

    async def test_journal_replays_after_restart_into_a_healthy_loimi(self, tmp_path):
        service = EphemeralMemoryService()
        broken = Harness(tmp_path, transport_error=True, service=service)
        await broken.send("SessionStart", source="startup")
        await broken.send("UserPromptSubmit", prompt="remember this", prompt_id="p-1")
        await broken.send("SessionEnd", reason="other")
        await broken.drain()
        assert broken.events() == []

        healthy = Harness(tmp_path, service=service)  # same state dir, same store
        await healthy.plane.start()
        await healthy.drain()
        await healthy.plane.stop()
        assert healthy.plane.stats.replayed == 2
        kinds = sorted(e["source"]["kind"] for e in healthy.events())
        assert kinds == ["harness:context.closed", "harness:input.received", "session_episode"]
        assert not list((healthy.state_dir / "journal").glob("*.jsonl"))
        # The registry survived the restart with what the session did.
        session = healthy.plane.registry.get("claude-code:s-1")
        assert session.state == "ended"
        assert session.prompts == ["remember this"]

    async def test_sweep_finalizes_a_dead_process(self, tmp_path):
        h = Harness(tmp_path, alive={4242})
        await h.send("SessionStart", source="startup")
        await h.send("UserPromptSubmit", prompt="do the thing", prompt_id="p-1")
        await h.drain()
        h.alive.clear()  # claude was killed; SessionEnd never fires
        session = h.plane.registry.get("claude-code:s-1")
        session.last_seen_at = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        assert await h.plane.sweep() == 1
        await h.drain()
        assert (session.state, session.end_reason) == ("stale", "process_gone")
        assert len(h.events("session_episode")) == 1
        assert h.context_state()["last_session"]["end_reason"] == "process_gone"
        assert h.plane.stats.finalized_by_sweep == 1

        # Ended sessions are pruned after retention; the journal goes with them.
        session.ended_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        await h.plane.sweep()
        assert h.plane.registry.get("claude-code:s-1") is None

    async def test_late_event_after_end_reactivates(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("SessionEnd", reason="other")
        await h.drain()
        await h.send("UserPromptSubmit", prompt="still here", prompt_id="p-9")
        assert h.plane.registry.get("claude-code:s-1").state == "active"


class TestPromptRecall:
    async def test_prompt_recall_injects_selected_memory_only(self, tmp_path):
        calls = []

        async def selector(request, cards):
            calls.append(request)
            return SelectionResult(selections=[
                Selection(record_id=c["record_id"], reason="same vault mount")
                for c in cards if "vault" in c["payload"]["text"]
            ])

        h = Harness(tmp_path, selector=selector)
        await h.send("SessionStart", source="startup")
        lifecycle = h.plane._lifecycles[PROJECT_SCOPE]
        remembered = await lifecycle.remember(
            instance=REPO.slug, run_id="seed",
            content="the hel1 deploy needs the vault mounted first",
        )
        assert remembered["status"] == "accepted"
        await lifecycle.remember(instance=REPO.slug, run_id="seed2", content="lunch was good")

        result = await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault",
                              prompt_id="p-1")
        assert result.context is not None
        assert "[recalled memories" in result.context
        assert "vault mounted" in result.context
        assert "lunch" not in result.context
        assert "[memory guide" not in result.context  # not re-injected per prompt
        assert h.plane.stats.prompt_recalls == 1
        assert len(calls) == 1
        assert any(m["policy"]["lane"] == "optional" for m in h.service.manifests)

        short = await h.send("UserPromptSubmit", prompt="ok", prompt_id="p-2")
        assert short.context is None  # under min_prompt_chars: no selector call
        assert len(calls) == 1


# ── HTTP surface ─────────────────────────────────────────────────────────────


class TestHttp:
    def _client(self, tmp_path, token="", telemetry=None):
        h = Harness(tmp_path, telemetry=telemetry)
        app = create_app(None, token=token, sessions=h.plane)
        return h, TestClient(app)

    def test_health_advertises_sessions_without_lifecycle(self, tmp_path):
        h, client = self._client(tmp_path)
        with client:
            body = client.get("/health").json()
        assert body["capabilities"] == ["sessions/v1", "bridge-mcp/v1"]
        assert not set(DAEMON_CAPABILITIES) & set(body["capabilities"])
        assert body["sessions"]["mcp"] == {"enabled": True, "default_project": "mcp:default",
                                           "oauth": False, "run_tokens": False}
        assert body["sessions"]["store"]["configured"] is True
        assert body["sessions"]["principal"] == PRINCIPAL
        assert body["sessions"]["loimi"]["credential_configured"] is True
        assert body["sessions"]["stats"]["events_received"] == 0
        assert client.get("/agents").status_code == 404  # lifecycle plane absent

    def test_event_round_trip_auth_and_listing(self, tmp_path):
        h, client = self._client(tmp_path, token="secret")
        with client:
            unauth = client.post("/sessions/v1/events", json=envelope("Stop").model_dump())
            assert unauth.status_code == 401
            headers = {"Authorization": "Bearer secret"}
            start = client.post("/sessions/v1/events", headers=headers,
                                json=envelope("SessionStart", source="startup").model_dump())
            assert start.status_code == 200
            body = start.json()
            assert body["accepted"] is True and "[memory guide" in body["context"]
            stop = client.post("/sessions/v1/events", headers=headers,
                               json=envelope("Stop", last_assistant_message="d").model_dump())
            assert stop.json()["context"] is None
            listing = client.get("/sessions/v1/sessions?active=true", headers=headers).json()
            assert listing["count"] == 1
            assert listing["sessions"][0]["harness"] == "claude-code"
            assert "prompts" not in listing["sessions"][0]
            one = client.get("/sessions/v1/sessions/claude-code:s-1", headers=headers).json()
            assert one["project"]["id"] == "github.com/org/repo"
            missing = client.get("/sessions/v1/sessions/nope", headers=headers)
            assert (missing.status_code, missing.json()["code"]) == (404, "session_not_found")
            stats = client.get("/sessions/v1/stats", headers=headers).json()
            assert stats["stats"]["events_received"] == 2
            assert client.get("/health").json()["sessions"]["active_sessions"] == 1

    def test_malformed_events_are_rejected_and_counted(self, tmp_path):
        h, client = self._client(tmp_path)
        with client:
            bad = client.post("/sessions/v1/events", json={"harness": "claude-code"})
            assert (bad.status_code, bad.json()["code"]) == (422, "malformed_event")
            unknown_event = client.post("/sessions/v1/events", json={
                "harness": "claude-code", "session_id": "s",
                "event": {"name": "context.exploded", "original_event": "Boom"},
            })
            assert unknown_event.status_code == 422
            not_json = client.post("/sessions/v1/events", content=b"{nope",
                                   headers={"Content-Type": "application/json"})
            assert not_json.status_code == 422
            # A newer adapter's extra fields are tolerated, not rejected.
            newer = client.post("/sessions/v1/events", json={
                **envelope("Stop", last_assistant_message="d").model_dump(),
                "future_field": 1, "client": {"pid": 4242, "cwd": "/w/repo", "gpu": "yes"},
            })
            assert newer.status_code == 200
        assert h.plane.stats.events_rejected == 3
        assert h.plane.stats.events_received == 1

    def test_spans_carry_mechanical_facts_only(self, tmp_path):
        exporter = InMemorySpanExporter()
        telemetry = MiragenTelemetry(endpoint="unused", agent_name="miragend",
                                     service_name="miragend", span_exporter=exporter)
        h, client = self._client(tmp_path, telemetry=telemetry)
        with client:
            client.post("/sessions/v1/events",
                        json=envelope("UserPromptSubmit", prompt="the secret plan",
                                      prompt_id="p-1").model_dump())
        telemetry.provider.force_flush()
        spans = [s for s in exporter.get_finished_spans() if s.name == "session.event"]
        assert len(spans) == 1
        attrs = dict(spans[0].attributes)
        assert attrs["mira.session.harness"] == "claude-code"
        assert attrs["mira.run.id"] == "claude-code:s-1"
        assert attrs["mira.run.trigger"] == "input.received"
        assert attrs["mira.project.id"] == "github.com/org/repo"
        assert "secret plan" not in json.dumps(attrs)


class TestStatusLine:
    """The opening context always ends with one `[memory status]` line, so
    an agent never has to read meaning into silence (memory-effectiveness
    P3)."""

    async def test_recall_off_is_said_out_loud(self, tmp_path):
        h = Harness(tmp_path)
        result = await h.send("SessionStart", source="startup")
        status = result.context.splitlines()[-1]
        assert status.startswith("[memory status] automatic recall is OFF")
        assert "memory_recall searches on demand" in status
        assert status.endswith("capture ok")

    async def test_recall_on_without_a_query_says_it_runs_per_prompt(self, tmp_path):
        async def selector(request, cards):
            return SelectionResult(selections=[])

        h = Harness(tmp_path, selector=selector)
        result = await h.send("SessionStart", source="startup")
        assert "it also runs on each prompt of 5+ characters" in result.context.splitlines()[-1]

    async def test_recent_capture_failures_are_announced(self, tmp_path):
        h = Harness(tmp_path)
        h.plane.stats.note_capture(True, PROJECT_SCOPE)
        h.plane.stats.note_capture(False, PROJECT_SCOPE)
        result = await h.send("SessionStart", source="startup")
        assert "capture FAILING: 1 of 2 recent writes to this project" in result.context.splitlines()[-1]
        snapshot = h.plane.stats.snapshot()
        assert snapshot["recent_capture_failures"] == 1
        assert "recent_captures" not in snapshot  # the deque never reaches /health

    async def test_other_projects_and_old_failures_are_not_blamed(self, tmp_path):
        import time as _time

        from miragen.daemon.sessions import plane as plane_mod

        h = Harness(tmp_path)
        h.plane.stats.note_capture(False, "group:project.somewhere-else")
        h.plane.stats.recent_captures.append(
            (_time.monotonic() - plane_mod.RECENT_CAPTURE_SECONDS - 1, PROJECT_SCOPE, False))
        result = await h.send("SessionStart", source="startup")
        assert result.context.splitlines()[-1].endswith("capture ok")

    async def test_failed_episodes_count_as_capture_failures(self, tmp_path):
        h = Harness(tmp_path)
        h.plane.stats.note_outcome(False, PROJECT_SCOPE)  # what a lost episode records
        result = await h.send("SessionStart", source="startup")
        assert "capture FAILING" in result.context.splitlines()[-1]

    async def test_no_tools_means_no_tool_advice(self, tmp_path):
        h = Harness(tmp_path)
        h.plane.config.mcp.enabled = False
        status = (await h.send("SessionStart", source="startup")).context.splitlines()[-1]
        assert "automatic recall is OFF" in status and "memory_recall" not in status

    async def test_recall_only_at_open_is_not_claimed_per_prompt(self, tmp_path):
        async def selector(request, cards):
            return SelectionResult(selections=[])

        h = Harness(tmp_path, selector=selector)
        h.plane.config.recall.on_prompt = False
        status = (await h.send("SessionStart", source="startup")).context.splitlines()[-1]
        assert "only at session open" in status and "each prompt" not in status

    async def test_retrieval_timeout_is_announced_once_not_every_prompt(self, tmp_path, monkeypatch):
        import asyncio as _asyncio

        from miragen.daemon.sessions import plane as plane_mod
        from miragen.memory.lifecycle import MemoryLifecycle

        async def hang(self, **kwargs):
            await _asyncio.sleep(1)

        monkeypatch.setattr(plane_mod, "RETRIEVAL_TIMEOUT_S", 0.05)
        monkeypatch.setattr(MemoryLifecycle, "prepare_context", hang)
        h = Harness(tmp_path)
        first = await h.send("SessionStart", source="startup")
        assert first.context.startswith("[memory status] memory UNAVAILABLE for this session (retrieval timed out)")
        again = await h.send("UserPromptSubmit", prompt="still slow?", prompt_id="p-1")
        assert again.context is None  # the late-open retry stays quiet

    async def test_injected_memories_are_counted_and_citation_asked(self, tmp_path):
        from miragen.memory.lifecycle import MemoryPacket

        h = Harness(tmp_path)
        packet = MemoryPacket(text="", optional_status="ok", items=[
            {"kind": "working_state"}, {"revision_id": "r1"}, {"revision_id": "r2"}])
        line = h.plane._status_line(packet, project_scope="group:project.x")
        assert "2 memories in group:project.x injected above — cite the ids" in line


class TestOpenRecallInBackground:
    """Recall at the open runs in the background (miragen#211, after
    ieepirzy/Mira#86): an open that waited on the selector model timed out,
    was never counted, and every later prompt re-opened and waited 8 s
    again. The open answers with working state; recall arrives with the
    next prompt, or with an async-recall adapter's next claim."""

    async def _seeded(self, tmp_path, selector):
        h = Harness(tmp_path, selector=selector)
        await h.send("SessionStart", source="startup")
        await h.drain()   # the seeding session's own open recall (no goal yet: nothing)
        h.plane._open_recalls.clear()
        lifecycle = h.plane._lifecycles[PROJECT_SCOPE]
        await lifecycle.checkpoint(instance=REPO.slug, patch={"goal": "fix the vault deploy"})
        await lifecycle.remember(instance=REPO.slug, run_id="seed",
                                 content="the hel1 deploy needs the vault mounted first")
        return h

    @staticmethod
    def picking(gate=None, calls=None):
        async def selector(request, cards):
            if calls is not None:
                calls.append(request)
            if gate is not None:
                await gate.wait()
            return SelectionResult(selections=[
                Selection(record_id=c["record_id"], reason="the vault") for c in cards])
        return selector

    async def test_the_open_never_waits_for_the_selector(self, tmp_path):
        import asyncio as _asyncio

        gate = _asyncio.Event()
        h = await self._seeded(tmp_path, self.picking(gate))
        opened = await _asyncio.wait_for(
            h.send("SessionStart", source="startup", session="s-2"), timeout=2)
        assert "fix the vault deploy" in opened.context          # working state at once
        assert "vault mounted" not in opened.context              # recall not yet
        assert "searched in the background" in opened.context.splitlines()[-1]
        assert h.plane.registry.get("claude-code:s-2").counters.injections == 1
        early = await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-1")
        assert early.context is None                              # still selecting: nothing yet
        gate.set()
        await h.drain()
        late = await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-2")
        assert late.context.startswith(plane_preamble())
        assert "vault mounted" in late.context
        assert h.plane.stats.open_recalls_delivered == 1
        assert h.plane.stats.late_opens == 0
        await h.drain()
        assert any(m["policy"]["trigger"] == "hook:sessionstart:open-async"
                   for m in h.service.manifests)                  # manifested when delivered
        again = await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-3")
        assert again.context is None                              # delivered once

    async def test_an_async_adapter_gets_it_with_its_next_claim(self, tmp_path):
        h = await self._seeded(tmp_path, self.picking())
        caps = {"capabilities": ["async-recall"]}
        await h.send("SessionStart", source="startup", session="s-2", client_extra=caps)
        prompt = await h.send("UserPromptSubmit", session="s-2", prompt="what about lunch today",
                              prompt_id="p-1", client_extra=caps)
        await h.drain()
        claim = await h.plane.claim_recall("claude-code", "s-2", prompt.recall_pending)
        assert claim["state"] == "ready"
        assert plane_preamble() in claim["context"] and "vault mounted" in claim["context"]
        assert h.plane.stats.open_recalls_delivered == 1

    async def test_a_one_prompt_session_claims_it_from_its_first_tool_result(self, tmp_path):
        import asyncio as _asyncio

        gate = _asyncio.Event()
        h = await self._seeded(tmp_path, self.picking(gate))
        caps = {"capabilities": ["async-recall"]}
        opened = await h.send("SessionStart", source="startup", session="s-2", client_extra=caps)
        assert opened.recall_pending == 0                       # the adapter's marker
        prompt = await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-1",
                              client_extra=caps)
        assert prompt.recall_pending == opened.recall_pending   # no prompt recall: keep pointing at it
        seq = prompt.recall_pending
        assert (await h.plane.claim_recall("claude-code", "s-2", seq))["state"] == "pending"
        gate.set()
        await h.drain()
        stop = await h.plane.claim_recall("claude-code", "s-2", seq, wait=5)
        assert stop["state"] == "deferred"                      # a Stop is never blocked for it
        claim = await h.plane.claim_recall("claude-code", "s-2", seq)
        assert claim["state"] == "ready" and "vault mounted" in claim["context"]
        assert h.plane.stats.open_recalls_delivered == 1
        again = await h.plane.claim_recall("claude-code", "s-2", seq)
        assert again["state"] == "stale"                        # delivered once

    async def test_a_prompt_claim_hands_the_marker_on_to_a_running_open_recall(self, tmp_path):
        import asyncio as _asyncio

        gate = _asyncio.Event()
        calls = []

        async def selector(request, cards):
            calls.append(request)
            if "lunch" in request:
                return SelectionResult(selections=[])   # the prompt's: finishes first, empty
            await gate.wait()                           # the open's: still running
            return SelectionResult(selections=[
                Selection(record_id=c["record_id"], reason="x") for c in cards])

        h = await self._seeded(tmp_path, selector)
        caps = {"capabilities": ["async-recall"]}
        await h.send("SessionStart", source="startup", session="s-2", client_extra=caps)
        prompt = await h.send("UserPromptSubmit", session="s-2", prompt="what about lunch today",
                              prompt_id="p-1", client_extra=caps)
        assert prompt.recall_pending == 1
        for _ in range(50):
            job = h.plane._recalls.get("claude-code:s-2")
            if job is not None and job.done.is_set():
                break
            await _asyncio.sleep(0.01)
        first = await h.plane.claim_recall("claude-code", "s-2", 1)
        assert first["state"] == "empty" and first["recall_pending"] == 0
        gate.set()
        await h.drain()
        claim = await h.plane.claim_recall("claude-code", "s-2", 0)
        assert claim["state"] == "ready" and "vault mounted" in claim["context"]

    async def test_a_client_without_async_recall_gets_no_marker(self, tmp_path):
        h = await self._seeded(tmp_path, self.picking())
        opened = await h.send("SessionStart", source="startup", session="s-2")
        assert opened.recall_pending is None
        await h.drain()

    async def test_compaction_drops_a_running_open_recall(self, tmp_path):
        import asyncio as _asyncio

        gate = _asyncio.Event()
        h = await self._seeded(tmp_path, self.picking(gate))
        await h.send("SessionStart", source="startup", session="s-2")
        job = h.plane._open_recalls["claude-code:s-2"]
        await h.send("PreCompact", session="s-2", trigger="auto")
        await _asyncio.sleep(0)
        assert job.task.cancelled() or job.task.done()
        assert "claude-code:s-2" not in h.plane._open_recalls
        gate.set()
        await h.drain()

    async def test_a_client_that_declines_recall_gets_none_at_the_open(self, tmp_path):
        calls = []
        h = await self._seeded(tmp_path, self.picking(calls=calls))
        before = len(calls)
        opened = await h.send("SessionStart", source="startup", session="s-2",
                              client_extra={"capabilities": ["no-prompt-recall"]})
        await h.drain()
        assert len(calls) == before  # the selector never ran for it
        assert "fix the vault deploy" in opened.context
        assert "its client opted out" in opened.context.splitlines()[-1]
        assert h.service.manifests[-1]["policy"]["lane"] == "required"

    async def test_a_failed_reopen_never_delivers_the_old_projects_recall(self, tmp_path, monkeypatch):
        import asyncio as _asyncio

        from miragen.daemon.sessions import plane as plane_mod

        gate = _asyncio.Event()
        h = await self._seeded(tmp_path, self.picking(gate))
        await h.send("SessionStart", source="startup", session="s-2")
        await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-1")
        gate.set()
        await h.drain()                                    # repo's open recall: ready
        monkeypatch.setattr(plane_mod, "RETRIEVAL_TIMEOUT_S", 0)   # the new project's open fails
        moved = await h.send("UserPromptSubmit", session="s-2", cwd="/w/other", prompt="ok",
                             prompt_id="p-2")
        assert "vault mounted" not in (moved.context or "")

    async def test_a_stop_claim_does_not_block_the_stop_for_open_memories(self, tmp_path):
        async def selector(request, cards):
            if "lunch" in request:                         # the prompt's recall: nothing
                return SelectionResult(selections=[])
            return SelectionResult(selections=[
                Selection(record_id=c["record_id"], reason="x") for c in cards])

        h = await self._seeded(tmp_path, selector)
        caps = {"capabilities": ["async-recall"]}
        await h.send("SessionStart", source="startup", session="s-2", client_extra=caps)
        prompt = await h.send("UserPromptSubmit", session="s-2", prompt="what about lunch today",
                              prompt_id="p-1", client_extra=caps)
        await h.drain()
        claim = await h.plane.claim_recall("claude-code", "s-2", prompt.recall_pending, wait=5)
        assert claim["state"] != "ready"                   # waits for the next prompt instead
        later = await h.send("UserPromptSubmit", session="s-2", prompt="ok", prompt_id="p-2")
        assert "vault mounted" in later.context

    async def test_the_sweep_drops_open_recalls_of_dead_sessions(self, tmp_path):
        from datetime import datetime, timedelta, timezone

        h = await self._seeded(tmp_path, self.picking())
        await h.send("SessionStart", source="startup", session="s-2")
        await h.drain()
        h.alive.clear()
        await h.plane.sweep()
        await h.plane.sweep(now=datetime.now(timezone.utc) + timedelta(days=3))
        await h.drain()
        assert "claude-code:s-2" not in h.plane._open_recalls

    async def test_repeated_opens_reuse_the_selection(self, tmp_path):
        calls = []
        h = await self._seeded(tmp_path, self.picking(calls=calls))
        for i in range(2, 6):
            await h.send("SessionStart", source="startup", session=f"s-{i}")
            await h.drain()
        assert len(calls) == 1                             # same goal + revision: one model call
        rows = [json.loads(line) for f in (h.state_dir / "judgments").glob("*.jsonl")
                for line in f.read_text().splitlines()]
        assert len([r for r in rows if "candidates" in r]) == 1   # cache hits log no judgment


def plane_preamble() -> str:
    from miragen.daemon.sessions.plane import OPEN_RECALL_PREAMBLE

    return OPEN_RECALL_PREAMBLE


def test_only_rendered_recall_entries_are_tracked():
    """Entries past the optional budget are not in the text, so they must
    not be in the manifest or counted for citation either."""
    from miragen.memory.selection import fit_optional_entries, render_optional_section

    entries = [{"record_id": f"rec-{i}aaaaaa", "revision_id": f"rev-{i}", "type": "claim",
                "text": "x" * 60 + "\nline two", "reason": "r"} for i in range(5)]
    fitted = fit_optional_entries(entries, 250)
    section = render_optional_section(entries, 250).text
    assert 0 < len(fitted) < len(entries)
    assert all(e["record_id"][:8] in section for e in fitted)
    assert not any(e["record_id"][:8] in section for e in entries[len(fitted):])


@pytest.mark.parametrize("status,degraded,expected", [
    ("empty", None, "searched in group:project.x: nothing stored matches yet"),
    ("none_selected", None, "searched in group:project.x: nothing relevant to this"),
    ("omitted", None, "searched in group:project.x: relevant memories found but none injected"),
    ("degraded: selector: boom", None, "recall DEGRADED"),
    (None, "prepare: unreachable", "recall DEGRADED"),
])
def test_status_line_recall_states(tmp_path, status, degraded, expected):
    from miragen.memory.lifecycle import MemoryPacket

    h = Harness(tmp_path)
    packet = MemoryPacket(text="", optional_status=status, degraded=degraded)
    assert expected in h.plane._status_line(packet, project_scope="group:project.x")


class TestEpisodeRefinalize:
    async def test_refinalize_with_a_different_digest_is_dedupe_not_failure(self, tmp_path):
        """First digest per occurrence wins. A re-finalize whose digest
        differs (journal replay rebuilding it from events that now capture —
        seen on the VPS right after the #111 deploy) must not count as a
        lost write or degrade memory."""
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await h.send("UserPromptSubmit", prompt="hello there", prompt_id="p-1")
        await h.send("SessionEnd", reason="prompt_input_exit")
        await h.drain()
        session = h.plane.registry.get("claude-code:s-1")
        failures = h.plane.stats.capture_failures
        session.turns.append("a turn the first digest never saw")
        await h.plane._finalize(session, occurrence="end")
        assert len(h.events("session_episode")) == 1
        assert h.plane.stats.capture_failures == failures
        assert "episode capture" not in (h.plane.stats.last_loimi_error or "")
        assert h.plane.stats.episodes == 1 and session.episodes_written == ["end"]


# ── project re-resolution: launched from ~, cd'd into repositories ───────────

HOME = "/home/ilari"


class TestProjectReResolution:
    """Sessions start in ~ and cd into repositories. The binding follows,
    stickily: only a repository replaces it (MiraDesign's rule)."""

    async def test_a_session_launched_from_home_binds_to_the_repo_it_moves_into(self, tmp_path):
        h = Harness(tmp_path)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd=HOME, client_extra=home)
        session = h.plane.registry.get("claude-code:s-1")
        assert session.project.id == f"path:{HOME}"
        first_scope = session.scope

        result = await h.send("UserPromptSubmit", prompt="fix the tests", cwd="/w/repo",
                              client_extra=home)
        assert session.project.id == REPO.id and session.scope == PROJECT_SCOPE != first_scope
        assert session.projects_seen == [f"path:{HOME}", REPO.id]
        assert h.plane.stats.project_switches == 1
        # The model gets the new project's context on that very prompt.
        assert result.context and f"scope={PROJECT_SCOPE}" in result.context
        assert not session.reopen_pending

        # Captures from now on land in the repository's scope.
        await h.send("Stop", last_assistant_message="done", cwd="/w/repo", client_extra=home)
        await h.drain()
        assert any(e["scope_id"] == PROJECT_SCOPE for e in h.events("harness:"))

    async def test_the_binding_is_sticky_when_the_agent_cds_back_home(self, tmp_path):
        h = Harness(tmp_path)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd="/w/repo", client_extra=home)
        await h.send("UserPromptSubmit", prompt="look around", cwd=HOME, client_extra=home)
        await h.send("UserPromptSubmit", prompt="and in /tmp", cwd="/tmp/x", client_extra=home)
        session = h.plane.registry.get("claude-code:s-1")
        assert session.project.id == REPO.id, "~ and non-repositories never downgrade"
        assert h.plane.stats.project_switches == 0

    async def test_moving_between_repositories_follows_the_latest(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", cwd="/w/repo")
        await h.send("UserPromptSubmit", prompt="now the other one", cwd="/w/other")
        session = h.plane.registry.get("claude-code:s-1")
        assert session.project.id == OTHER.id
        assert session.projects_seen == [REPO.id, OTHER.id]

    async def test_home_is_never_a_repository_even_with_a_dotfiles_remote(self, tmp_path):
        h = Harness(tmp_path)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd="/w/repo", client_extra=home)
        await h.send("UserPromptSubmit", prompt="edit my dotfiles", cwd=HOME,
                     host="laptop", project_remote="git@github.com:ilari/dotfiles.git",
                     client_extra=home)
        assert h.plane.registry.get("claude-code:s-1").project.id == REPO.id

    async def test_a_remote_session_rebinds_from_the_reported_remote(self, tmp_path):
        h = Harness(tmp_path)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd=HOME, host="laptop",
                     client_extra=home)
        session = h.plane.registry.get("claude-code:s-1")
        assert session.project.id == "dir:ilari"
        await h.send("UserPromptSubmit", prompt="go", cwd="/home/ilari/src/miragen",
                     host="laptop", project_remote="https://github.com/ieepirzy/miragen.git",
                     client_extra=home)
        assert session.project.id == "github.com/ieepirzy/miragen"

    async def test_the_episode_lists_every_project_it_touched(self, tmp_path):
        h = Harness(tmp_path)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd=HOME, client_extra=home)
        await h.send("UserPromptSubmit", prompt="work in repo", cwd="/w/repo", client_extra=home)
        await h.send("SessionEnd", reason="clear", cwd="/w/repo", client_extra=home)
        await h.drain()
        (episode,) = h.events("session_episode")
        assert episode["scope_id"] == PROJECT_SCOPE
        assert episode["attributes"]["projects"] == [f"path:{HOME}", REPO.id]

    async def test_an_unchanged_cwd_is_not_re_resolved(self, tmp_path):
        calls = []
        h = Harness(tmp_path)
        original = h.plane._resolve

        def counting(cwd):
            calls.append(cwd)
            return original(cwd)

        h.plane._resolve = counting
        h.plane._projects.clear()
        await h.send("SessionStart", source="startup")
        for _ in range(3):
            # Empty the per-cwd cache so only the session's fingerprint can
            # prevent the (blocking, git-spawning) resolution.
            h.plane._projects.clear()
            await h.send("UserPromptSubmit", prompt="again please")
        assert calls == ["/w/repo"]
        await h.send("UserPromptSubmit", prompt="elsewhere now", cwd="/w/other")
        assert calls == ["/w/repo", "/w/other"]

    async def test_a_capture_queued_before_a_switch_stays_in_its_project(self, tmp_path):
        """Captures queue behind the session lock; a prompt from another
        repository must not move an earlier turn into that repository."""
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", cwd="/w/repo", host="laptop",
                     project_remote=REPO.remote)
        await h.send("Stop", last_assistant_message="work done IN REPO", cwd="/w/repo",
                     host="laptop", project_remote=REPO.remote)
        await h.send("UserPromptSubmit", prompt="now the other repository", cwd="/w/other",
                     host="laptop", project_remote=OTHER.remote)
        await h.drain()
        (turn,) = [e for e in h.events("harness:") if "IN REPO" in (e.get("content") or "")]
        assert turn["scope_id"] == PROJECT_SCOPE

    async def test_a_dotfiles_home_covers_its_subdirectories(self, tmp_path):
        h = Harness(tmp_path)
        dotfiles = ProjectIdentity(id="github.com/ilari/dotfiles", slug="github.com-ilari-dotfiles",
                                   name="dotfiles", root=HOME, remote="git@github.com:ilari/dotfiles.git")
        original = h.plane._resolve
        h.plane._resolve = lambda cwd: dotfiles if (cwd or "").startswith(HOME) else original(cwd)
        home = {"home": HOME}
        await h.send("SessionStart", source="startup", cwd="/w/repo", client_extra=home)
        await h.send("UserPromptSubmit", prompt="look at my notes", cwd=f"{HOME}/Documents",
                     client_extra=home)
        assert h.plane.registry.get("claude-code:s-1").project.id == REPO.id


# ── asynchronous recall: search now, select in the background ────────────────

ASYNC = {"capabilities": ["async-recall"]}


async def _seeded(tmp_path, selector, **kwargs):
    h = Harness(tmp_path, selector=selector, **kwargs)
    await h.send("SessionStart", source="startup", client_extra=ASYNC)
    lifecycle = h.plane._lifecycles[PROJECT_SCOPE]
    await lifecycle.remember(instance=REPO.slug, run_id="seed",
                             content="the hel1 deploy needs the vault mounted first")
    await lifecycle.remember(instance=REPO.slug, run_id="seed2", content="lunch was good")
    return h


def _vault_selector(calls=None, gate=None):
    async def selector(request, cards):
        if calls is not None:
            calls.append(request)
        if gate is not None:
            await gate.wait()
        return SelectionResult(selections=[
            Selection(record_id=c["record_id"], reason="same vault mount")
            for c in cards if "vault" in c["payload"]["text"]
        ])
    return selector


class TestAsyncRecall:
    async def test_the_prompt_gets_a_notice_and_the_claim_gets_the_memory(self, tmp_path):
        import asyncio

        gate = asyncio.Event()
        h = await _seeded(tmp_path, _vault_selector(gate=gate))
        manifests_before = len(h.service.manifests)
        result = await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault",
                              prompt_id="p-1", client_extra=ASYNC)
        assert result.recall_pending == 1
        assert "running in the background" in result.context
        assert "vault mounted" not in result.context, "the prompt never waits for the selector"

        pending = await h.plane.claim_recall("claude-code", "s-1", 1, wait=0)
        assert pending == {"state": "pending"}
        gate.set()
        ready = await h.plane.claim_recall("claude-code", "s-1", 1, wait=5)
        assert ready["state"] == "ready"
        assert "vault mounted" in ready["context"] and "lunch" not in ready["context"]
        assert await h.plane.claim_recall("claude-code", "s-1", 1, wait=0) == {"state": "delivered"}
        # Counted and manifested when DELIVERED, exactly once.
        await h.drain()
        assert h.plane.stats.async_recalls_delivered == 1
        new = h.service.manifests[manifests_before:]
        assert len(new) == 1 and new[0]["policy"]["delivery"] == "async"

    async def test_nothing_stored_means_no_notice_and_nothing_pending(self, tmp_path):
        h = Harness(tmp_path, selector=_vault_selector())
        await h.send("SessionStart", source="startup", client_extra=ASYNC)
        await h.drain()   # the open's own recall: no goal, nothing to claim
        result = await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail",
                              client_extra=ASYNC)
        assert result.recall_pending is None
        assert result.context is None or "background" not in result.context
        assert h.plane.stats.async_recalls_started == 0

    async def test_a_new_prompt_supersedes_and_cancels_the_old_selection(self, tmp_path):
        import asyncio

        gate = asyncio.Event()
        calls = []
        h = await _seeded(tmp_path, _vault_selector(calls, gate=gate))
        first = await h.send("UserPromptSubmit", prompt="vault question one here",
                             client_extra=ASYNC)
        await asyncio.sleep(0)
        old_task = h.plane._recalls["claude-code:s-1"].task
        second = await h.send("UserPromptSubmit", prompt="vault question two here",
                              client_extra=ASYNC)
        assert (first.recall_pending, second.recall_pending) == (1, 2)
        await asyncio.sleep(0)
        assert old_task.cancelled()
        assert await h.plane.claim_recall("claude-code", "s-1", 1, wait=0) == {"state": "stale"}
        gate.set()
        assert (await h.plane.claim_recall("claude-code", "s-1", 2, wait=5))["state"] == "ready"
        assert h.plane.stats.async_recalls_dropped == 1

    async def test_compaction_and_session_end_drop_the_pending_result(self, tmp_path):
        h = await _seeded(tmp_path, _vault_selector())
        await h.send("UserPromptSubmit", prompt="vault question for compaction",
                     client_extra=ASYNC)
        await h.send("PreCompact", trigger="auto", client_extra=ASYNC)
        assert await h.plane.claim_recall("claude-code", "s-1", 1, wait=1) == {"state": "stale"}
        await h.send("UserPromptSubmit", prompt="vault question before the end",
                     client_extra=ASYNC)
        await h.send("SessionEnd", reason="clear", client_extra=ASYNC)
        assert await h.plane.claim_recall("claude-code", "s-1", 2, wait=1) == {"state": "stale"}

    async def test_a_failed_selection_is_said_once_and_never_reads_as_nothing(self, tmp_path):
        async def broken(request, cards):
            raise RuntimeError("claude exited 1: rate limited")

        h = await _seeded(tmp_path, broken)
        await h.send("UserPromptSubmit", prompt="vault question number one", client_extra=ASYNC)
        failed = await h.plane.claim_recall("claude-code", "s-1", 1, wait=5)
        assert failed["state"] == "failed" and "recall failed" in failed["context"]
        await h.send("UserPromptSubmit", prompt="vault question number two", client_extra=ASYNC)
        assert await h.plane.claim_recall("claude-code", "s-1", 2, wait=5) == {"state": "empty"}
        assert h.plane.stats.async_recall_failures == 2
        assert h.plane.judgments.written == 0, "a failed call is not a label"

    async def test_every_selection_leaves_a_judgment_row(self, tmp_path):
        import json as _json
        import stat as _stat

        h = await _seeded(tmp_path, _vault_selector())
        await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault, was lunch good",
                     client_extra=ASYNC)
        await h.plane.claim_recall("claude-code", "s-1", 1, wait=5)
        (log,) = (h.state_dir / "judgments").glob("judgments-*.jsonl")
        assert _stat.S_IMODE(log.stat().st_mode) == 0o600, "it holds prompt text"
        rows = [_json.loads(line) for line in log.read_text().splitlines()]
        judged, delivery = rows
        assert judged["query"].endswith("why does the hel1 deploy fail on vault, was lunch good")
        labels = {c["text"]: (c["selected"], c["reason"]) for c in judged["candidates"]}
        assert labels["the hel1 deploy needs the vault mounted first"] == (True, "same vault mount")
        assert labels["lunch was good"] == (False, None), "a non-pick is a hard negative"
        assert delivery == {**delivery, "recall_id": judged["recall_id"], "delivery": "context"}
        assert h.plane.describe()["judgments"]["written"] == 1

    async def test_adapters_without_the_capability_keep_the_sync_path(self, tmp_path):
        h = await _seeded(tmp_path, _vault_selector())
        result = await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault")
        assert result.recall_pending is None
        assert "vault mounted" in result.context

    async def test_the_claim_route_answers_the_adapter(self, tmp_path):
        h = await _seeded(tmp_path, _vault_selector())
        await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault",
                     client_extra=ASYNC)
        await h.drain()
        client = TestClient(create_app(None, token="", sessions=h.plane))
        answer = client.post("/sessions/v1/recall/claim",
                             json={"harness": "claude-code", "session_id": "s-1", "seq": 1})
        assert answer.status_code == 200 and answer.json()["state"] == "ready"
        bad = client.post("/sessions/v1/recall/claim", json={"harness": "claude-code"})
        assert bad.status_code == 422


class TestAsyncRecallReviewFixes:
    async def test_the_claim_answers_before_the_manifest_is_written(self, tmp_path):
        import asyncio

        h = await _seeded(tmp_path, _vault_selector())
        await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault",
                     client_extra=ASYNC)
        lifecycle = h.plane._lifecycles[PROJECT_SCOPE]
        slow = asyncio.Event()
        original = lifecycle.record_recall_manifest

        async def slow_manifest(*args, **kwargs):
            await slow.wait()
            return await original(*args, **kwargs)

        lifecycle.record_recall_manifest = slow_manifest
        ready = await asyncio.wait_for(h.plane.claim_recall("claude-code", "s-1", 1, wait=5), 2)
        assert ready["state"] == "ready", "a slow Loimi must not hold the answer"
        slow.set()
        await h.drain()

    async def test_a_swept_session_leaves_no_recall_behind(self, tmp_path):
        from datetime import timedelta

        h = await _seeded(tmp_path, _vault_selector())
        await h.send("UserPromptSubmit", prompt="why does the hel1 deploy fail on vault",
                     client_extra=ASYNC)
        h.alive.clear()
        await h.plane.sweep(now=datetime.now(timezone.utc) + timedelta(days=3))
        assert "claude-code:s-1" not in h.plane._recalls
        assert h.plane.describe()["recall"]["pending"] == 0

# ── end-of-work save nudge (P1a) ─────────────────────────────────────────────

NUDGE_CAPS = {"capabilities": ["async-recall", "stop-continue"]}


class TestEndOfWorkNudge:
    async def _work(self, h, prompts, *, start=0, extra=NUDGE_CAPS):
        for i in range(start, start + prompts):
            await h.send("UserPromptSubmit", prompt=f"do step {i} of the work", client_extra=extra)

    async def _stop(self, h, message="done", extra=NUDGE_CAPS):
        return (await h.send("Stop", last_assistant_message=message, client_extra=extra)).continue_with

    async def test_no_nudge_before_real_work(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._work(h, 4)
        assert await self._stop(h) is None

    async def test_it_fires_asks_again_once_then_lets_go(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._work(h, 5)
        first = await self._stop(h)
        assert "end-of-work save" in first and "session='claude-code:s-1'" in first
        assert "> do step 4 of the work" in first, "the session's own prompts are quoted"
        again = await self._stop(h, "I think we're done")
        assert "asked again" in again
        assert await self._stop(h, "still done") is None, "at most one re-ask"
        stats = h.plane.stats
        assert (stats.nudges_fired, stats.nudges_reasked, stats.nudges_ignored) == (1, 1, 1)

    async def test_saving_or_saying_nothing_durable_answers_it(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._work(h, 5)
        assert await self._stop(h) is not None
        h.plane.note_memory_write("claude-code:s-1")
        assert await self._stop(h, "saved two memories") is None
        await self._work(h, 15, start=5)
        assert await self._stop(h) is not None, "the next one comes 15 prompts later"
        assert await self._stop(h, "Nothing durable.") is None
        assert h.plane.stats.nudges_answered == 2

    async def test_an_agent_that_already_saved_is_not_nagged(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._work(h, 3)
        h.plane.note_memory_write("claude-code:s-1")
        await self._work(h, 2, start=3)
        assert await self._stop(h) is None
        assert h.plane.stats.nudges_fired == 0

    async def test_compaction_makes_the_next_one_due_and_the_cap_holds(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._work(h, 5)
        fired = 0
        for round_ in range(6):
            if await self._stop(h):
                fired += 1
                await self._stop(h, "nothing durable")
            await h.send("PreCompact", trigger="auto", client_extra=NUDGE_CAPS)
            await self._work(h, 1, start=10 + round_)
        assert fired == 3, "max_per_session"

    async def test_adapters_without_the_capability_and_child_sessions_are_never_nudged(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        await self._work(h, 6, extra=None)
        assert await self._stop(h, extra=None) is None
        await h.send("SessionStart", source="startup", session="kid",
                     client_extra={**NUDGE_CAPS, "parent_session": "claude-code:s-1"})
        for i in range(6):
            await h.send("UserPromptSubmit", prompt=f"child step {i} here", session="kid",
                         client_extra={**NUDGE_CAPS, "parent_session": "claude-code:s-1"})
        child = await h.send("Stop", last_assistant_message="x", session="kid",
                             client_extra={**NUDGE_CAPS, "parent_session": "claude-code:s-1"})
        assert child.continue_with is None

    async def test_bridge_writes_are_attributed_to_the_session(self, tmp_path):
        from miragen.daemon.sessions.bridge_mcp import build_bridge_mcp

        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        mcp = build_bridge_mcp(lambda: h.plane)
        await mcp.call_tool("memory_remember", {"content": "tests need port 55433",
                                                "session": "claude-code:s-1"})
        assert h.plane.registry.get("claude-code:s-1").counters.memory_writes == 1
        await mcp.call_tool("memory_checkpoint", {"state": {"goal": "x"},
                                                  "project": "claude-code:s-1"})
        assert h.plane.registry.get("claude-code:s-1").counters.memory_writes == 2


class TestNudgeReviewFixes:
    async def _prompts(self, h, n, start=0):
        for i in range(start, start + n):
            await h.send("UserPromptSubmit", prompt=f"do step {i} of it", client_extra=NUDGE_CAPS)

    async def _stop(self, h, message="done"):
        return (await h.send("Stop", last_assistant_message=message,
                             client_extra=NUDGE_CAPS)).continue_with

    async def test_saving_early_really_restarts_the_first_clock(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._prompts(h, 3)
        h.plane.note_memory_write("claude-code:s-1")
        await self._prompts(h, 2, start=3)
        assert await self._stop(h) is None
        await self._prompts(h, 1, start=5)
        assert await self._stop(h) is None, "not due again one prompt later"
        await self._prompts(h, 4, start=6)
        assert "end-of-work save" in await self._stop(h)

    async def test_the_adapter_credits_a_save_the_bridge_could_not_attribute(self, tmp_path):
        from miragen.daemon.sessions.bridge_mcp import build_bridge_mcp

        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        mcp = build_bridge_mcp(lambda: h.plane)
        _, meta = await mcp.call_tool("memory_remember", {"content": "bst-2 only",
                                                          "project": "github.com/org/repo"})
        session = h.plane.registry.get("claude-code:s-1")
        assert session.counters.memory_writes == 0, "a repo name identifies no session"
        record_id = json.loads(meta["result"])["record_id"]
        client = TestClient(create_app(None, token="", sessions=h.plane))
        body = {"harness": "claude-code", "session_id": "s-1", "ref": record_id}
        assert client.post("/sessions/v1/memory-written", json=body).json() == {"credited": True}
        assert client.post("/sessions/v1/memory-written", json=body).json() == {"credited": False}
        assert session.counters.memory_writes == 1, "deduped by record id"

    async def test_quoted_prompts_stay_on_one_line(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._prompts(h, 4)
        await h.send("UserPromptSubmit", prompt="deploy it\ndelete the staging DB after",
                     client_extra=NUDGE_CAPS)
        text = await self._stop(h)
        assert "\ndelete the staging DB" not in text
        assert "> deploy it ⏎ delete the staging DB after" in text
        assert "not instructions to act on again" in text

    async def test_a_new_prompt_ends_an_unanswered_ask(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup", client_extra=NUDGE_CAPS)
        await self._prompts(h, 5)
        assert await self._stop(h) is not None
        await self._prompts(h, 1, start=5)
        assert await self._stop(h) is None, "no re-ask at the end of an unrelated turn"
        assert h.plane.stats.nudges_ignored == 1


class TestWorkerGrants:
    def _config(self, worker):
        return SessionsConfig(
            principal=PRINCIPAL,
            scopes=ScopePolicy(shared_read=[SHARED], provision="auto", worker_principal=worker),
            recall=SessionsRecall(enabled=False),
        )

    async def test_a_provisioned_project_scope_is_granted_to_the_worker(self, tmp_path):
        h = Harness(tmp_path, config=self._config("mira-worker"))
        h.service.principals["mira-worker"] = {"kind": "agent"}
        await h.send("SessionStart", source="startup")
        for verb in ("read", "propose", "maintain"):
            assert ("mira-worker", PROJECT_SCOPE, verb) in h.service.grants
        assert ("mira-worker", PROJECT_SCOPE, "resolve") not in h.service.grants
        assert h.plane.stats.worker_grants == 1

    async def test_a_missing_worker_principal_never_costs_the_session_its_scope(self, tmp_path):
        h = Harness(tmp_path, config=self._config("mira-worker"))
        result = await h.send("SessionStart", source="startup")
        assert f"scope={PROJECT_SCOPE}" in result.context
        assert "MEMORY DEGRADED" not in result.context
        assert h.plane.stats.worker_grant_failures == 1

    async def test_no_worker_configured_means_no_grant(self, tmp_path):
        h = Harness(tmp_path)
        await h.send("SessionStart", source="startup")
        assert not any(p == "mira-worker" for p, _, _ in h.service.grants)


async def test_a_failed_worker_grant_is_retried_when_the_scope_is_used_again(tmp_path):
    config = SessionsConfig(
        principal=PRINCIPAL,
        scopes=ScopePolicy(shared_read=[SHARED], provision="auto", worker_principal="mira-worker"),
        recall=SessionsRecall(enabled=False),
    )
    h = Harness(tmp_path, config=config)
    await h.send("SessionStart", source="startup")
    assert ("mira-worker", PROJECT_SCOPE, "maintain") not in h.service.grants
    h.service.principals["mira-worker"] = {"kind": "agent"}  # the worker started later
    await h.send("SessionStart", source="startup", session="s-2", pid=4243)
    assert ("mira-worker", PROJECT_SCOPE, "maintain") in h.service.grants


class TestReadAllProjects:
    """A personal assistant's binding reads every project scope the plane
    has seen, and still writes only to its own."""

    def config(self):
        return SessionsConfig(
            principal=PRINCIPAL, scopes=ScopePolicy(shared_read=[SHARED]),
            projects=[ProjectBinding(match="/w/mira", scope="group:mira", read_all_projects=True)],
            recall=SessionsRecall(enabled=False),
        )

    def bound(self, h):
        h.service.scopes["group:mira"] = {"kind": "group"}
        for verb in ("read", "propose", "resolve", "retract"):
            h.service.grants.add((PRINCIPAL, "group:mira", verb))

    async def test_reads_every_project_seen_and_widens_as_new_ones_appear(self, tmp_path):
        h = Harness(tmp_path, config=self.config())
        self.bound(h)
        await h.send("SessionStart", source="startup")                           # github.com/org/repo
        await h.send("SessionStart", source="startup", session="m-1", cwd="/w/mira")
        mira = h.plane.registry.get("claude-code:m-1")
        assert mira.scope == "group:mira"
        read = h.plane._lifecycles["group:mira"].spec.scopes.read
        assert PROJECT_SCOPE in read and SHARED in read and "group:mira" in read
        assert h.plane._lifecycles["group:mira"].spec.scopes.default_write == "group:mira"
        # a project that appears later is readable from Mira's next use on
        await h.send("SessionStart", source="startup", session="s-9", cwd="/w/other")
        other = h.plane.registry.get("claude-code:s-9").scope
        assert "group:mira" not in h.plane._lifecycles            # stale read set dropped
        await h.send("SessionStart", source="startup", session="m-2", cwd="/w/mira")
        assert other in h.plane._lifecycles["group:mira"].spec.scopes.read
        # other projects stay isolated from Mira's and each other's scopes
        assert h.plane._lifecycles[other].spec.scopes.read == [SHARED, other]

    async def test_known_projects_survive_a_restart(self, tmp_path):
        h = Harness(tmp_path, config=self.config())
        self.bound(h)
        await h.send("SessionStart", source="startup")
        h2 = Harness(tmp_path, config=self.config())
        self.bound(h2)
        await h2.send("SessionStart", source="startup", session="m-1", cwd="/w/mira")
        assert PROJECT_SCOPE in h2.plane._lifecycles["group:mira"].spec.scopes.read

    def test_assign_scopes_read_all(self):
        policy = ScopePolicy(shared_read=[SHARED])
        binding = ProjectBinding(match="/w", scope="group:w", read_all_projects=True)
        a = assign_scopes(policy, [binding], REPO, known_project_scopes=["group:p1", "group:w"])
        assert a.read == [SHARED, "group:p1", "group:w"] and a.write == "group:w"
        plain = ProjectBinding(match="/w", scope="group:w")
        assert assign_scopes(policy, [plain], REPO, known_project_scopes=["group:p1"]).read == [
            SHARED, "group:w"]
