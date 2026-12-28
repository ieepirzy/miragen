"""The local console's process: its guard, its proxying and its example data."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from miragen.console.demo import DemoSources
from miragen.console.server import create_app, main
from miragen.console.sources import LiveSources

PORT = 8430
HOST = {"host": f"127.0.0.1:{PORT}"}
ORIGIN = f"http://127.0.0.1:{PORT}"


def _client(sources=None, tmp_path=None):
    static = tmp_path if tmp_path is not None else None
    kwargs = {"static_dir": static} if static is not None else {}
    app = create_app(sources or DemoSources(), port=PORT, token="tok", **kwargs)
    return TestClient(app, base_url=f"http://127.0.0.1:{PORT}")


def test_a_foreign_host_is_refused():
    client = _client()
    assert client.get("/api/overview", headers={"host": "evil.example:8430"}).status_code == 421
    assert client.get("/api/token", headers={"host": "127.0.0.1:9999"}).status_code == 421
    assert client.get("/api/overview").status_code == 200


def test_cross_site_fetches_are_refused():
    assert _client().get("/api/token", headers={"sec-fetch-site": "cross-site"}).status_code == 403


def test_writes_need_our_origin_our_token_and_json():
    client = _client()
    url = "/api/agents/local/nightly-pr-review/approvals/3f2a9c1e-demo"
    body = json.dumps({"approved": False})
    good = {"origin": ORIGIN, "x-console-token": "tok", "content-type": "application/json"}
    assert client.post(url, content=body, headers={**good, "origin": "http://evil.example"}).status_code == 403
    assert client.post(url, content=body, headers={k: v for k, v in good.items() if k != "origin"}).status_code == 403
    assert client.post(url, content=body, headers={**good, "x-console-token": "nope"}).status_code == 403
    assert client.post(url, content=body, headers={**good, "content-type": "text/plain"}).status_code == 415
    answer = client.post(url, content=body, headers=good)
    assert answer.status_code == 200 and answer.json() == {"resolved": True}
    # Answered once: a second answer is a 404, not a second decision.
    assert client.post(url, content=body, headers=good).status_code == 404


def test_responses_carry_the_page_policy():
    response = _client().get("/api/overview")
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in response.headers


def test_bad_segments_are_not_forwarded():
    client = _client()
    assert client.get("/api/agents/elsewhere/x/runs").status_code == 404
    assert client.get("/api/agents/local/..%2fetc/runs").status_code == 404


def test_demo_events_come_classified_with_phases():
    client = _client()
    data = client.get("/api/agents/local/inbox-triage/runs/c4e8f1029b3d/events").json()
    classes = [e.get("class") for e in data["events"]]
    assert classes[0] == "tool" and "ask" in classes and classes[-1] == "turn_end"
    assert [p["phase"] for p in data["phases"]][-1] == "done"
    later = client.get("/api/agents/local/inbox-triage/runs/c4e8f1029b3d/events",
                       params={"after": data["last_seq"] - 2}).json()
    assert len(later["events"]) == 2 and later["phases"] == data["phases"]


def test_the_ui_is_served_with_an_spa_fallback(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>console</title>")
    (tmp_path / "app.js").write_text("1")
    client = _client(tmp_path=tmp_path)
    assert client.get("/tail/local/x").text.startswith("<!doctype html>")
    assert client.get("/app.js").text == "1"
    assert client.get("/../pyproject.toml").text.startswith("<!doctype html>")


def test_an_unbuilt_ui_says_how_to_build_it(tmp_path):
    assert _client(tmp_path=tmp_path).get("/").status_code == 503


def _live(handler):
    return LiveSources(miragend_url="http://miragend", miragend_token="d-tok", agent_token="a-tok",
                       transport=httpx.MockTransport(handler))


async def test_an_older_miragend_means_asking_local_agents_directly():
    """No agent-runs/v1 on /health and a bare /agents list: a daemon from
    before the proxy. Local approvals come from the agent itself."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.path, dict(request.headers)))
        path = request.url.path
        if request.url.host == "miragend":
            assert request.headers["authorization"] == "Bearer d-tok"
            if path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if path == "/agents":
                return httpx.Response(200, json=[
                    {"name": "triage", "status": "running", "endpoint": "http://triage:8000"},
                    {"name": "../bad", "status": "running", "endpoint": "http://x"}])
            if path == "/remote-agents":
                return httpx.Response(200, json={"count": 1, "agents": [{"name": "desk", "status": "online"}]})
            if path == "/sessions/v1/sessions":
                return httpx.Response(200, json={"count": 1, "sessions": [
                    {"key": "claude-code:1", "harness": "claude-code", "prompts": ["secret"]}]})
        if request.url.host == "triage" and path == "/approvals":
            assert request.headers["x-miragen-token"] == "a-tok"
            return httpx.Response(200, json={"approvals": [{"request": {
                "request_id": "r1", "tool_name": "merge", "tool_args": {}, "agent_name": "triage",
                "tool_defaults": {"squash": True}},
                "created_at": "t", "expires_at": "t"}]})
        return httpx.Response(404)

    sources = _live(handler)
    data = await sources.overview()
    await sources.aclose()
    assert [a["id"] for a in data["agents"]] == ["local:triage", "remote:desk"]
    assert [a["can_act"] for a in data["agents"]] == [True, False]
    assert data["approvals"][0]["request_id"] == "r1"
    assert data["approvals"][0]["tool_defaults"] == {"squash": True}
    assert "prompts" not in data["sessions"][0]
    assert {s["id"]: s["status"] for s in data["sources"]} == {"miragend": "ok", "remote": "ok", "sessions": "ok"}


async def test_live_remote_runs_go_through_miragend_and_page_events():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "miragend"
        assert request.url.path == "/remote-agents/desk/runs/r1/events"
        after = int(request.url.params["after"])
        if after == 0:
            return httpx.Response(200, json={"events": [{"seq": 1, "type": "turn.completed"}],
                                             "has_more": True, "next_after": 1})
        return httpx.Response(200, json={"events": [{"seq": 2, "type": "turn.completed"}], "has_more": False})

    sources = _live(handler)
    events = await sources.events("remote", "desk", "r1", 0)
    await sources.aclose()
    assert [e["seq"] for e in events] == [1, 2]


async def test_a_down_miragend_is_a_down_source_not_an_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    sources = _live(handler)
    data = await sources.overview()
    await sources.aclose()
    assert data["sources"][0]["status"] == "down" and data["agents"] == []


def _miragend(seen):
    """miragend as it answers today: {count, agents}, agent-runs/v1 advertised."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.host, request.url.path))
        assert request.url.host == "miragend", "the console must not reach an agent directly"
        assert request.headers["authorization"] == "Bearer d-tok"
        assert "x-miragen-token" not in request.headers
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "capabilities": ["lifecycle/v1", "agent-runs/v1"]})
        if path == "/agents":
            return httpx.Response(200, json={"count": 2, "agents": [
                {"name": "triage", "status": "running", "endpoint": "http://triage:8000"},
                {"name": "idle", "status": "exited", "endpoint": "http://idle:8000"}]})
        if path == "/agents/triage/approvals":
            return httpx.Response(200, json={"count": 1, "version": 1, "approvals": [{"request": {
                "request_id": "r1", "tool_name": "merge", "tool_args": {}, "agent_name": "triage"},
                "created_at": "t", "expires_at": "t"}]})
        if path == "/agents/triage/runs":
            return httpx.Response(200, json={"count": 1, "runs": [{"run_id": "run1", "status": "running"}]})
        if path == "/agents/triage/runs/run1/events":
            return httpx.Response(200, json={"events": [{"seq": 1, "type": "turn.completed"}], "has_more": False})
        if path == "/agents/triage/approvals/r1" and request.method == "POST":
            assert json.loads(request.content) == {"approved": True, "prompt": "ok"}
            return httpx.Response(200, json={"resolved": True})
        return httpx.Response(404, json={"detail": "not found"})
    return handler


async def test_local_agents_are_read_and_answered_through_miragend():
    seen: list = []
    sources = _live(_miragend(seen))
    data = await sources.overview()
    assert [a["id"] for a in data["agents"]] == ["local:triage", "local:idle"]
    assert [a["busy"] for a in data["agents"]] == [True, False]
    assert data["approvals"][0]["request_id"] == "r1"
    assert (await sources.runs("local", "triage", 5))["runs"][0]["run_id"] == "run1"
    assert [e["seq"] for e in await sources.events("local", "triage", "run1", 0)] == [1]
    assert await sources.resolve_approval("triage", "r1", True, "ok") == {"resolved": True}
    await sources.aclose()
    assert {x["id"]: x["status"] for x in data["sources"]}["sessions"] == "off"
    # Only running agents are asked for approvals.
    assert ("GET", "miragend", "/agents/idle/approvals") not in seen


async def test_an_agent_url_template_still_goes_direct():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "miragend":
            return httpx.Response(200, json={"capabilities": ["agent-runs/v1"]})
        assert request.url.host == "localhost" and request.url.port == 18000
        assert request.headers["x-miragen-token"] == "a-tok"
        return httpx.Response(200, json={"count": 0, "runs": []})

    sources = LiveSources(miragend_url="http://miragend", miragend_token="d-tok", agent_token="a-tok",
                          agent_url_template="http://localhost:18000",
                          transport=httpx.MockTransport(handler))
    assert (await sources.runs("local", "triage", 5))["count"] == 0
    await sources.aclose()


def test_main_refuses_a_non_loopback_bind():
    with pytest.raises(SystemExit):
        main(["--host", "0.0.0.0", "--demo"])
