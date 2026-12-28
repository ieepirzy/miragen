"""The native harness and the tools of MCP servers: whose credential lists and
calls them, and what a turn does when there are none."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP

from miragen.harness.base import TurnStopped
from miragen.harness.gateway import GatewayConfigError
from miragen.harness.native import calls
from tests.native_fakes import Agent, call, reply
from tests.test_tool_gateway import memory_client_factory


class Servers:
    """MCP servers by name. `tools`: what each shows to whom; None: to nobody."""

    def __init__(self, **tools):
        self.tools, self.asked, self.hangs = tools, [], set()

    @contextlib.asynccontextmanager
    async def client(self, url, headers=None):
        name = url.split("/")[2].partition(".")[0]
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        self.asked.append((name, token))
        if name in self.hangs:
            await asyncio.Event().wait()
        shown = self.tools[name]
        if isinstance(shown, dict):
            shown = shown.get(token)
        if shown is None:
            raise ConnectionError("not there")
        server = FastMCP(name)
        for tool in shown:
            server.add_tool(lambda: f"done with {token or 'nothing'}", name=tool)
        async with memory_client_factory(server, [])(url, headers) as streams:
            yield streams


@pytest.fixture
def agent(tmp_path, monkeypatch):
    made = Agent(tmp_path, monkeypatch)

    def serve(servers: Servers, *local, **optional):
        made.tools = list(local)
        made.spec["capabilities"] = [{"MCP": {
            "name": name, "url": f"http://{name}.invalid/",
            **({"optional": True} if name in optional else {"bearer_token_env": "T"})}}
            for name in servers.tools]
        made.harness
        made.gateway._client_factory = servers.client
        return servers
    made.serve = serve
    made.listed = lambda: [t.name for t in made.requests[-1].tools]
    return made


def note() -> str:
    """Note."""
    return "noted"


async def test_a_server_is_listed_and_called_with_the_turns_own_credential(agent):
    servers = agent.serve(Servers(db={"wide-1": ["read", "write"], "narrow-1": ["read"]}))
    result = await agent.run(reply("", call("db_write")), reply("ok"),
                             turn=agent.turn(secret_env={"T": "wide-1"}))
    assert agent.listed() == ["db_read", "db_write"] and agent.sent()[-1] == "done with wide-1"
    assert [(c.tool_name, c.ok) for c in result.tool_calls] == [("db_write", True)]
    await agent.run(reply("", call("db_write", "c2")), reply("ok"),
                    turn=agent.turn(secret_env={"T": "narrow-1"}))
    assert agent.listed() == ["db_read"] and "there is no such tool" in agent.sent()[-1]
    assert {token for _, token in servers.asked} == {"wide-1", "narrow-1"}


async def test_a_server_that_does_not_answer_now_keeps_the_tools_it_had(agent):
    servers = agent.serve(Servers(db=["read"], web=["get"]))
    await agent.run(reply("ok"))
    servers.tools["db"] = None
    for up in agent.gateway._upstreams.values():
        up.shared.fresh_until = 0
    await agent.run(reply("", call("db_read")), reply("ok"))
    assert agent.listed() == ["db_read", "web_get"]
    assert [r["ok"] for r in agent.lines("entry") if r["role"] == "tool"] == [False]


async def test_what_another_instance_was_refused_says_nothing_about_this_one():
    async def tools_for(instance):
        gateway.listings.append({"upstream": "db", "start": float("inf"), "instance": "b",
                                 "ok": False})
        return []
    gateway = SimpleNamespace(tools_for=tools_for, listings=[], needs_tools=False)
    old = [{"name": "db_gone", "description": "", "parameters": {}}]
    assert await calls.list_tools(gateway, "a", old) == []
    assert await calls.list_tools(gateway, "b", old) == old


@pytest.mark.parametrize("how", ["does not answer", "has none", "never ends its answer"])
async def test_an_agent_without_any_of_its_tools_gets_no_turn(agent, monkeypatch, how):
    """Its model would answer without them, and the run would count as a success."""
    monkeypatch.setattr(calls, "LISTING_S", 0.3)
    servers = agent.serve(Servers(db=["read"], extra=["more"]), extra=True)
    await agent.run(reply("ok"))
    servers.tools.update(db=None if how == "does not answer" else [], extra=None)
    if "never" in how:
        servers.hangs.add("db")
    for up in agent.gateway._upstreams.values():
        up.shared.fresh_until = 0
    before = agent.lines()
    for _ in range(2):
        with pytest.raises(TurnStopped, match="no turn was started .none from: db, extra.") as no:
            await agent.run()
        assert no.value.reason == "no_tools" and no.value.exit_reason == "error"
    assert agent.lines() == before
    # Asked again at once when it is back, whatever pause the gateway makes.
    servers.tools["db"], servers.hangs = ["read"], set()
    await agent.run(reply("ok"))
    assert agent.listed() == ["db_read", "extra_more"]  # the second as it was before
    assert agent.sent() == ["go", "ok", "go"]


@pytest.mark.parametrize("why", ["a tool of its own is there", "it was optional", "it has none"])
async def test_a_turn_goes_on_when_there_is_nothing_it_must_wait_for(agent, why):
    if why == "it has none":
        agent.serve(Servers())
    elif why == "it was optional":
        agent.serve(Servers(db=None), db=True)
    else:
        agent.serve(Servers(db=None), note)
    assert (await agent.run(reply("ok"))).output == "ok"
    assert agent.listed() == (["note"] if "own" in why else [])
    assert len(agent.gateway._upstreams) == (0 if why == "it has none" else 1)


@pytest.mark.parametrize("name", ["WebSearch", "WebFetch"])
def test_there_are_no_web_tools_but_those_of_a_server_or_a_plugin_it_names(agent, name):
    """The harness has none of its own, so a profile that counts on one is refused."""
    agent.spec["capabilities"] = [name]
    with pytest.raises(GatewayConfigError, match=name):
        agent.harness
