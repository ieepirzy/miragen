import json

import httpx
import pytest
from fastapi.testclient import TestClient

from miragen.daemon.api import create_app
from miragen.daemon.remotes import load_remotes


def test_remote_directory(tmp_path):
    config = tmp_path / "agents.yaml"
    config.write_text(
        "home: {url: 'http://192.168.1.3:8000', token_file: key}\n"
        "cloud: {url: 'https://agent.example.ts.net', token_file: key}\n"
    )
    key = tmp_path / "key"
    key.write_text("first")
    remotes = load_remotes(str(config))
    with pytest.raises(ValueError):
        create_app(None, remotes=remotes)

    def serve(request):
        assert request.headers["X-Miragen-Token"] == key.read_text()
        assert "authorization" not in request.headers
        if request.url.host != "192.168.1.3":
            raise httpx.ConnectError("offline")
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "agent": "mira"})
        if request.method == "POST":
            assert request.url.path == "/instances/default/turns"
            assert json.loads(request.content) == turn
            return httpx.Response(202, json={"turn_id": "abc", "instance": "default"})
        if request.url.path == "/runs/redirect":
            return httpx.Response(302, headers={"Location": "https://other.invalid"})
        return httpx.Response(200, json={"path": str(request.url)})

    client = TestClient(create_app(None, token="pc", remotes=remotes,
                                   remote_transport=httpx.MockTransport(serve)))
    assert "remote-agents/v1" in client.get("/health").json()["capabilities"]
    assert client.get("/remote-agents").status_code == 401
    client.headers["Authorization"] = "Bearer pc"
    assert client.get("/remote-agents").json()["agents"] == [
        {"name": "home", "agent": "mira", "status": "online"},
        {"name": "cloud", "status": "offline"},
    ]
    key.write_text("second")
    base = "/remote-agents/home"
    turn = {"prompt": "hello", "idempotency_key": "one"}
    path = base + "/instances/default/turns"
    response = client.post(path, json=turn)
    assert response.status_code == 202
    assert response.json()["turn_id"] == "abc"
    assert client.post(path, json={**turn, "credentials": {}}).status_code == 422
    for suffix in ["/runs/abc/events?after=4", "/history?instance=x&limit=5",
                   "/runs/abc", "/instances", "/runs?limit=1"]:
        assert client.get(base + suffix).json()["path"] == "http://192.168.1.3:8000" + suffix
    assert client.get(base + "/runs/redirect").status_code == 502
    assert client.get("/remote-agents/unknown/runs").status_code == 404
    assert client.get("/agents").status_code == 404
    key.write_text("")
    assert client.get(base + "/runs").status_code == 503
