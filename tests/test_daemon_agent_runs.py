"""agent-runs/v1: local agents' runs and approvals, read through miragend."""

import json

import httpx
from fastapi.testclient import TestClient

from miragen.daemon.agent_runs import AGENT_RUNS_CAPABILITY
from miragen.daemon.api import create_app
from tests.test_daemon_api import _make_core
from tests.test_daemon_core import VALID_YAML

INTERNAL = "shared-internal-token"
BEARER = {"Authorization": "Bearer daemon-token"}


class Agents(httpx.MockTransport):
    def __init__(self, expect_token=INTERNAL):
        self.calls: list[tuple[str, str, str, dict]] = []
        self.expect_token = expect_token
        super().__init__(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, request.url.host, request.url.path, dict(request.url.params)))
        expected = self.expect_token(request.url.host) if callable(self.expect_token) else self.expect_token
        assert request.headers.get("x-miragen-token") == expected
        path = request.url.path
        if path == "/runs":
            return httpx.Response(200, json={"count": 1, "runs": [{"run_id": "r1"}]})
        if path == "/runs/r1":
            return httpx.Response(200, json={"run_id": "r1", "status": "running"})
        if path == "/runs/r1/events":
            return httpx.Response(200, json={"events": [{"seq": 1, "type": "turn.completed"}],
                                             "has_more": False})
        if path == "/approvals":
            return httpx.Response(200, json={"count": 0, "approvals": [], "version": 3})
        if path == "/approvals/a1" and request.method == "POST":
            assert body == {"approved": True, "prompt": "go ahead"}
            return httpx.Response(200, json={"resolved": True})
        return httpx.Response(404, json={"detail": "nope"})


def _client(tmp_path, transport, *, isolated=False, agents=("scribe",)):
    core = _make_core(tmp_path)
    for name in agents:
        core.create_agent(name, VALID_YAML.format(name=name))
    # Isolation's network setup is covered in test_daemon_agents_host; here
    # only the routing decision matters, which create_app reads from the core.
    core.isolated = isolated
    app = create_app(core, token="daemon-token", internal_token=INTERNAL, contract_transport=transport)
    return TestClient(app), core


def test_reads_are_forwarded_with_the_agents_token(tmp_path):
    transport = Agents()
    client, _ = _client(tmp_path, transport)
    assert client.get("/agents/scribe/runs", params={"limit": 5}, headers=BEARER).json()["runs"][0]["run_id"] == "r1"
    assert client.get("/agents/scribe/runs/r1", headers=BEARER).json()["status"] == "running"
    page = client.get("/agents/scribe/runs/r1/events", params={"after": 0}, headers=BEARER).json()
    assert page["events"][0]["seq"] == 1
    assert client.get("/agents/scribe/approvals", headers=BEARER).json()["version"] == 3
    assert [c[2] for c in transport.calls] == ["/runs", "/runs/r1", "/runs/r1/events", "/approvals"]
    assert transport.calls[0][3] == {"limit": "5"}
    assert transport.calls[2][3] == {"after": "0", "limit": "200"}


def test_the_daemon_bearer_is_required(tmp_path):
    client, _ = _client(tmp_path, Agents())
    assert client.get("/agents/scribe/runs").status_code == 401


def test_unknown_agents_and_odd_segments_never_reach_an_agent(tmp_path):
    transport = Agents()
    client, _ = _client(tmp_path, transport)
    assert client.get("/agents/ghost/runs", headers=BEARER).status_code == 404
    assert client.get("/agents/scribe/runs/..%2f..%2fapprovals", headers=BEARER).status_code in (404, 422)
    assert transport.calls == []


def test_an_answer_is_forwarded_and_audited(tmp_path):
    transport = Agents()
    client, core = _client(tmp_path, transport)
    recorded = []
    core.audit.record = lambda action, **fields: recorded.append((action, fields))
    answer = client.post("/agents/scribe/approvals/a1", json={"approved": True, "prompt": "go ahead"},
                         headers=BEARER)
    assert answer.status_code == 200 and answer.json() == {"resolved": True}
    assert recorded[0][0] == "agent.approval.answer"
    assert recorded[0][1]["outcome"] == "succeeded" and recorded[0][1]["approved"] is True
    gone = client.post("/agents/scribe/approvals/zz", json={"approved": False}, headers=BEARER)
    assert gone.status_code == 404 and recorded[1][1]["outcome"] == "refused"


def test_an_unreachable_agent_is_a_502(tmp_path):
    def down(request):
        raise httpx.ConnectError("refused")

    client, _ = _client(tmp_path, httpx.MockTransport(down))
    assert client.get("/agents/scribe/runs", headers=BEARER).status_code == 502


def test_advertised_on_health(tmp_path):
    client, _ = _client(tmp_path, Agents(), agents=())
    assert AGENT_RUNS_CAPABILITY in client.get("/health").json()["capabilities"]


def test_an_isolated_daemon_serves_none_of_it(tmp_path):
    """It shares no network with its agents: a read could only ever be a 502."""
    transport = Agents()
    client, _ = _client(tmp_path, transport, isolated=True)
    assert client.get("/agents/scribe/runs", headers=BEARER).status_code == 404
    assert client.post("/agents/scribe/approvals/a1", json={"approved": True},
                       headers=BEARER).status_code in (404, 405)
    assert AGENT_RUNS_CAPABILITY not in client.get("/health").json()["capabilities"]
    assert transport.calls == []
