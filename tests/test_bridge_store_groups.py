"""MCP_STORE_GROUPS: the store_* tools need a group of their own. Driven over
HTTP through the real mount guard; only the token lookup is replaced."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from miragen.daemon.api import (
    BridgeOAuthConfigError,
    bridge_oauth_from_env,
    bridge_oauth_provider_kwargs,
    create_app,
)
from tests.test_bridge_run_tokens import ACCEPT, _token, _verifier
from tests.test_sessions_plane import Harness

NEEDED = "/staff/store"
CIMD = "https://claude.ai/oauth/mcp-oauth-client-metadata"
ISSUER = "https://issuer.example/issuers/iss_123"

PEOPLE = {
    "member": {"sub": "p1", "groups": ["/bridge", NEEDED]},
    "outsider": {"sub": "p2", "groups": ["/bridge"]},
    "bare-name": {"sub": "p3", "groups": ["/bridge", "store"]},
    "same-name-elsewhere": {"sub": "p4", "groups": ["/bridge", "/partners/staff/store"]},
    "parent-group": {"sub": "p5", "groups": ["/bridge", "/staff"]},
    "no-groups": {"sub": "p6"},
}

STORE_CALLS = {
    "store_open_run": {"task": "t", "namespace": "n"},
    "store_close_run": {"run_id": "r"},
    "store_put_artifact": {"kind": "note", "content": "c", "run_id": "r"},
    "store_get_artifact": {"artifact_id": "a"},
    "store_lineage": {"artifact_id": "a"},
    "store_search": {"q": "x"},
    "store_list_namespaces": {},
    "store_run_tree": {"run_id": "r"},
}


@pytest.fixture
def env(tmp_path):
    secret = tmp_path / "idp-secret"
    secret.write_text("upstream-secret\n")
    return {
        "MCP_BASE_URL": "https://bridge.example",
        "MCP_IDP_ISSUER": "https://id.example/realms/staff",
        "MCP_IDP_CLIENT_ID": "bridge",
        "MCP_IDP_CLIENT_SECRET_FILE": str(secret),
        "MCP_IDP_ALLOWED_GROUPS": "/bridge",
        "MCP_CIMD_ALLOWED_CLIENTS": CIMD,
        "MCP_STORE_GROUPS": NEEDED,
    }


@pytest.fixture
def bridge(tmp_path, env, monkeypatch):
    """call(credential, tool, arguments) -> the tool result, and the requests
    that reached the store."""
    import origo

    monkeypatch.setattr(origo.OAuthProvider, "verify_token",
                        lambda self, token, resource=None: PEOPLE.get(token))
    reached: list[tuple[str, str]] = []

    def start(**overrides):
        plane = Harness(tmp_path).plane

        async def request(method, path, **kwargs):
            reached.append((method, path))
            return {"id": "x", "items": []}

        monkeypatch.setattr(plane.store, "configured", lambda: True)
        monkeypatch.setattr(plane.store, "_request", request)
        oauth = bridge_oauth_from_env(tmp_path, {**env, **overrides})
        return TestClient(create_app(None, token="secret", sessions=plane, bridge_oauth=oauth,
                                     bridge_run_tokens=_verifier()))

    def call(client, credential, tool, arguments):
        res = client.post("/mcp", headers={**ACCEPT, "Authorization": f"Bearer {credential}"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments}})
        assert res.status_code == 200, res.text
        return res.json()["result"]

    start.call, start.reached = call, reached
    return start


def test_every_store_tool_is_covered_here(bridge):
    with bridge() as client:
        res = client.post("/mcp", headers={**ACCEPT, "Authorization": "Bearer member"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = {t["name"] for t in res.json()["result"]["tools"]}
    assert {n for n in names if n.startswith("store_")} == set(STORE_CALLS)


@pytest.mark.parametrize("tool", sorted(STORE_CALLS))
def test_a_store_tool_needs_the_group(bridge, tool):
    with bridge() as client:
        refused = bridge.call(client, "outsider", tool, STORE_CALLS[tool])
        assert refused["isError"] is True
        assert NEEDED in refused["content"][0]["text"]
        assert bridge.reached == []
        allowed = bridge.call(client, "member", tool, STORE_CALLS[tool])
        assert allowed.get("isError") is not True, allowed
        assert bridge.reached


@pytest.mark.parametrize("person", ["bare-name", "same-name-elsewhere", "parent-group", "no-groups"])
def test_only_the_exact_path_counts(bridge, person):
    with bridge() as client:
        refused = bridge.call(client, person, "store_search", {"q": "x"})
    assert refused["isError"] is True and bridge.reached == []


def test_other_tools_stay_open_to_every_signed_in_person(bridge):
    with bridge() as client:
        assert bridge.call(client, "outsider", "bridge_status", {}).get("isError") is not True


def test_an_admitted_agent_run_keeps_the_store_tools(bridge):
    with bridge() as client:
        result = bridge.call(client, _token(), "store_search", {"q": "x"})
    assert result.get("isError") is not True and bridge.reached


def test_unset_leaves_signing_in_enough(bridge):
    with bridge(MCP_STORE_GROUPS="") as client:
        result = bridge.call(client, "outsider", "store_search", {"q": "x"})
    assert result.get("isError") is not True and bridge.reached


@pytest.mark.parametrize("overrides, message", [
    ({"MCP_STORE_GROUPS": "store"}, "full group path"),
    ({"MCP_STORE_GROUPS": "/"}, "full group path"),
    ({"MCP_MANAGED_SIGNIN_ISSUER": ISSUER}, "MCP_MANAGED_SIGNIN_GROUP_PATHS"),
])
def test_settings_that_could_never_match_refuse_to_start(tmp_path, env, overrides, message):
    with pytest.raises(BridgeOAuthConfigError, match=message):
        bridge_oauth_from_env(tmp_path, {**env, **overrides})


@pytest.mark.parametrize("static", [
    {},
    {"MCP_BASE_URL": "https://bridge.example", "MCP_CLIENT_ID": "c", "MCP_CLIENT_SECRET": "s"},
])
def test_without_sign_in_there_are_no_groups_to_check(tmp_path, static):
    with pytest.raises(BridgeOAuthConfigError, match="needs MCP_IDP_"):
        bridge_oauth_from_env(tmp_path, {**static, "MCP_STORE_GROUPS": NEEDED})


def test_managed_sign_in_gives_full_paths_when_asked(tmp_path, env, monkeypatch):
    monkeypatch.delenv("ORIGO_MANAGED_SIGNIN_DIRECTORY_URL", raising=False)
    oauth = bridge_oauth_from_env(tmp_path, {
        **env, "MCP_MANAGED_SIGNIN_ISSUER": ISSUER, "MCP_MANAGED_SIGNIN_GROUP_PATHS": "true"})
    assert bridge_oauth_provider_kwargs(oauth)["managed_sign_in"].group_paths is True
