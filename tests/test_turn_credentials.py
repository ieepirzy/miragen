"""A base-tier turn's run-scoped credentials (MiraRun ADR-021, ADR-045 §5):
they reach the run, never the run record or the logs, and end with the turn.
The tool gateway uses them for the matching upstream during that turn only."""

from __future__ import annotations

import asyncio
import contextlib
import logging

import pytest
from httpx import ASGITransport, AsyncClient
from mcp.server.fastmcp import FastMCP

import miragen.app as app_module
from miragen.app import app
from miragen.harness.gateway import ToolGateway
from miragen.models import AgentProfile
from miragen.runs import RunStore
from tests.test_tool_gateway import memory_client_factory, text, upstream_server

SECRET = "run-scoped-bearer-7f3a9c"


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    app_module._profile = AgentProfile.model_validate({
        "name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "test", "instructions": "hi"}})
    app_module._run_store = RunStore(root=tmp_path / "runs")
    seen: dict = {}

    async def fake_run_agent(prompt, *, record=None, repositories=None, mcp_secret_env=None,
                             use_history=False, instance=None, effort=None):
        seen["value"] = dict(mcp_secret_env or {})
        seen["dict"] = mcp_secret_env
        logging.getLogger("miragen.test").info("running %s", prompt)
        app_module._run_store.finish(record, status="succeeded", output="ok")
        return "ok"

    monkeypatch.setattr(app_module, "run_agent", fake_run_agent)
    monkeypatch.setattr(app_module, "_model_ready", lambda: True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c, seen, tmp_path
    app_module._profile = None
    app_module._run_store = None
    app_module._busy_instances.clear()
    app_module._active_runs = 0


async def _finished(c, run_id):
    for _ in range(200):
        rec = (await c.get(f"/runs/{run_id}")).json()
        if rec["status"] != "running":
            return rec
        await asyncio.sleep(0.01)
    raise AssertionError("run did not finish")


def _turn(**extra):
    return {"prompt": "p", "idempotency_key": "k-1", **extra}


async def test_credentials_reach_the_run_and_never_the_record_or_the_logs(client, caplog):
    c, seen, tmp_path = client
    caplog.set_level(logging.DEBUG)
    r = await c.post("/instances/main/turns",
                     json=_turn(credentials={"secret_env": {"MIRARUN_MCP_TOKEN": SECRET}}))
    assert r.status_code == 202, r.text
    record = await _finished(c, r.json()["turn_id"])
    assert seen["value"] == {"MIRARUN_MCP_TOKEN": SECRET}
    # Never persisted: not in the record the API serves, nor in any file
    # the run store or the histories wrote.
    assert SECRET not in str(record)
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written, "the run store wrote nothing to check"
    for path in written:
        assert SECRET not in path.read_text(errors="replace"), path
    # Never logged.
    assert SECRET not in caplog.text
    # Dropped when the turn ended.
    assert seen["dict"] == {}


async def test_repository_bindings_are_refused_on_the_base_tier(client):
    c, seen, _ = client
    r = await c.post("/instances/main/turns",
                     json=_turn(credentials={"repositories": {"app": {"clone_url": "x"}}}))
    assert r.status_code == 422
    assert "value" not in seen


async def test_a_bad_variable_name_is_refused(client):
    c, _, _ = client
    r = await c.post("/instances/main/turns",
                     json=_turn(credentials={"secret_env": {"not-a-name": SECRET}}))
    assert r.status_code == 422
    assert SECRET not in r.text


async def test_the_executor_route_does_not_take_turn_credentials(client):
    c, seen, _ = client
    r = await c.post("/runs", json=_turn(
        instance="main", use_history=True,
        credentials={"secret_env": {"MIRARUN_MCP_TOKEN": SECRET}}))
    assert r.status_code == 202, r.text
    await _finished(c, r.json()["run_id"])
    assert seen["value"] == {}


def _profile(**cap) -> AgentProfile:
    return AgentProfile.model_validate({
        "name": "g", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "grok-build:x", "instructions": "i",
                 "capabilities": [{"MCP": {"url": "https://db.example/mcp", "name": "db", **cap}}]}})


async def test_the_gateway_uses_the_turns_credential_for_that_turn_only():
    seen = []
    gw = ToolGateway(_profile(bearer_token_env="DB_TOKEN"), env={"DB_TOKEN": "deployment"},
                     upstream_client=memory_client_factory(upstream_server(), seen))
    with gw.turn("conv_1", "r1", secret_env={"DB_TOKEN": SECRET}) as log:
        res = await gw.call_tool("db_lookup", {"key": "k"}, instance="conv_1")
        assert text(res) == "value-of-k"
        assert SECRET not in repr(log)
    assert seen[-1][1]["Authorization"] == f"Bearer {SECRET}"
    assert log.secret_env is None
    with gw.turn("conv_1", "r2"):
        await gw.call_tool("db_lookup", {"key": "k"}, instance="conv_1")
    assert seen[-1][1]["Authorization"] == "Bearer deployment"


async def test_the_gateway_lists_tools_with_the_turns_credential(monkeypatch):
    """An upstream may accept only the run's credential: then a listing
    without it is refused, and the agent has no tools."""
    seen = []
    gw = ToolGateway(_profile(bearer_token_env="DB_TOKEN"), env={},
                     upstream_client=memory_client_factory(upstream_server(), seen))
    monkeypatch.setattr(gw, "_caller_instance", lambda: "conv_1")
    with gw.turn("conv_1", "r1", secret_env={"DB_TOKEN": SECRET}):
        assert "db_lookup" in {t.name for t in await gw._list_tools()}
    assert seen[-1][1]["Authorization"] == f"Bearer {SECRET}"
    # Not after the turn.
    gw._upstreams["db"].shared.tools = []
    await gw._list_tools()
    assert "Authorization" not in seen[-1][1]


# ── one gateway, several credentials ────────────────────────────────────────

def _rights(tools: dict[str, list[str]], asked: list[str]):
    """An upstream that shows each bearer its own tools and refuses others."""
    @contextlib.asynccontextmanager
    async def client(url, headers=None):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        asked.append(token)
        if token not in tools:
            raise PermissionError("401")
        server = FastMCP("db")
        for name in tools[token]:
            server.add_tool(lambda: "done", name=name)
        async with memory_client_factory(server, [])(url, headers) as streams:
            yield streams
    return client


def _several(tools, monkeypatch):
    asked: list[str] = []
    gw = ToolGateway(_profile(bearer_token_env="T"), env={}, upstream_client=_rights(tools, asked))

    async def names(instance):
        with monkeypatch.context() as patch:
            patch.setattr(gw, "_caller_instance", lambda: instance)
            return sorted(t.name for t in await gw._list_tools())
    return gw, asked, names


async def test_each_credential_has_its_own_tool_list(monkeypatch):
    gw, asked, names = _several({"wide": ["read", "write"], "narrow": ["read"]}, monkeypatch)
    with gw.turn("a", "r1", secret_env={"T": "wide"}), gw.turn("b", "r2", secret_env={"T": "narrow"}):
        assert await names("a") == ["db_read", "db_write"]
        assert await names("b") == ["db_read"]
        assert await names("a") == ["db_read", "db_write"] and asked == ["wide", "narrow"]
        assert text(await gw.call_tool("db_write", {}, instance="a")) == "done"
        refused = await gw.call_tool("db_write", {}, instance="b")
        assert refused.isError and "unknown tool" in text(refused)


async def test_a_refused_credential_does_not_block_the_others(monkeypatch):
    gw, asked, names = _several({"good": ["read"]}, monkeypatch)
    with gw.turn("a", "r1", secret_env={"T": "bad"}), gw.turn("b", "r2", secret_env={"T": "good"}):
        assert await names("a") == []
        assert await names("a") == [] and asked == ["bad"]  # its own pause
        assert await names("b") == ["db_read"]
        assert gw.upstreams_without_tools("a") == ["db"] and gw.upstreams_without_tools("b") == []
        assert not await gw.list_again("a") and await gw.list_again("b")
        assert asked == ["bad", "good", "bad"]


async def test_a_listing_goes_with_its_turn_and_names_no_credential(monkeypatch):
    gw, asked, names = _several({"one": ["read"], "two": ["read", "write"]}, monkeypatch)
    up = gw._upstreams["db"]
    with gw.turn("a", "r1", secret_env={"T": "one"}):
        await names("a")
        assert len(up.own) == 1 and "one" not in up.own
    assert up.own == {}
    with gw.turn("a", "r2", secret_env={"T": "two"}):
        # The process goes by what it was given before, until it asks again.
        assert "unknown tool" in text(await gw.call_tool("db_write", {}, instance="a"))
        assert await names("a") == ["db_read", "db_write"]
        assert text(await gw.call_tool("db_write", {}, instance="a")) == "done"


async def test_the_kept_listings_are_bounded(monkeypatch):
    monkeypatch.setattr("miragen.harness.gateway._LISTINGS_MAX", 3)
    gw, _, names = _several({f"t{i}": ["read"] for i in range(6)}, monkeypatch)
    with contextlib.ExitStack() as turns:
        for i in range(6):
            turns.enter_context(gw.turn(f"i{i}", f"r{i}", secret_env={"T": f"t{i}"}))
            await names(f"i{i}")
        assert len(gw._upstreams["db"].own) == 3
        assert list(gw._upstreams["db"].shown) == ["i3", "i4", "i5"]
        assert text(await gw.call_tool("db_read", {}, instance="i0")) == "done"
