"""A turn starts only when Claude Code has the profile's tools: against a
scripted client, and against the real bundled CLI (no prompt is sent to it,
so it needs no credential and calls no model)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

import uvicorn  # noqa: E402

from miragen.harness import claude_code  # noqa: E402
from miragen.harness import gateway as gateway_module  # noqa: E402
from miragen.harness.claude_code import (  # noqa: E402
    ClaudeCodeHarness, ClaudeCodeHarnessError, ClaudeCodeSettings, bundled_cli,
)
from miragen.harness.gateway import ToolGateway  # noqa: E402
from tests import claude_code_snapshot as snap  # noqa: E402
from tests.test_claude_code_harness import Env, FakeClient, env, profile, turn  # noqa: E402, F401
from tests.test_tool_gateway import memory_client_factory, upstream_server  # noqa: E402

TOOLS = [{"MCP": {"name": "docs", "url": "http://docs.invalid/mcp"}}]
PENDING = {"name": "gw", "status": "pending"}
FAILED = {"name": "gw", "status": "failed", "error": "ECONNREFUSED: Unable to connect."}
CONNECTED = {"name": "gw", "status": "connected", "tools": [{"name": "docs_search"}]}


@pytest.fixture
def statuses(monkeypatch):
    """Script what get_mcp_status answers, one entry per call; the last one stays."""
    monkeypatch.setattr(claude_code, "TOOL_SERVER_WAIT_S", 0.3)
    monkeypatch.setattr(claude_code, "TOOL_SERVER_POLL_S", 0.01)
    asked: list[dict] = []

    def script(*servers):
        async def get_mcp_status(self):
            answer = servers[min(len(asked), len(servers) - 1)]
            asked.append(answer)
            if isinstance(answer, Exception):
                raise answer
            return {"mcpServers": [answer] if answer else []}
        monkeypatch.setattr(FakeClient, "get_mcp_status", get_mcp_status)
        return asked
    return script


async def test_a_connected_tool_server_lets_the_turn_start(env, statuses):  # noqa: F811
    asked = statuses(CONNECTED)
    assert (await env.harness(profile(TOOLS)).run(turn("hi"))).output == "echo: hi"
    assert len(asked) == 1


@pytest.mark.parametrize("before", [PENDING, FAILED, None])
async def test_a_late_tool_server_is_waited_for(env, statuses, before):  # noqa: F811
    """`failed` too: Claude Code retries, and can still connect."""
    asked = statuses(before, before, CONNECTED)
    assert (await env.harness(profile(TOOLS)).run(turn("hi"))).output == "echo: hi"
    assert len(asked) == 3 and FakeClient.instances[0].prompts == ["hi"]


@pytest.mark.parametrize(("status", "reason"), [
    (PENDING, r"\(pending\)"),
    (FAILED, r"\(failed: ECONNREFUSED: Unable to connect\.\)"),
    ({"name": "gw", "status": "needs-auth"}, r"\(needs-auth\)"),
    ({"name": "other", "status": "connected"}, r"\(not configured\)"),
])
async def test_a_tool_server_that_never_connects_ends_the_run(env, statuses, status, reason):  # noqa: F811
    statuses(status)
    h = env.harness(profile(TOOLS))
    with pytest.raises(ClaudeCodeHarnessError, match=f"'gw' was not connected after .*{reason}"):
        await h.run(turn("hi"))
    client = FakeClient.instances[0]
    assert client.prompts == [] and client.disconnected
    # The next turn starts a new process instead of asking the broken one.
    statuses(CONNECTED)
    assert (await h.run(turn("again", run_id="r2"))).output == "echo: again"
    assert len(FakeClient.instances) == 2 and client.prompts == []


async def test_a_status_that_never_comes_ends_the_run(env, statuses, monkeypatch):  # noqa: F811
    statuses(PENDING)

    async def hangs(self):
        await asyncio.Event().wait()

    monkeypatch.setattr(FakeClient, "get_mcp_status", hangs)
    with pytest.raises(ClaudeCodeHarnessError, match=r"not connected after .*\(no status\)"):
        await env.harness(profile(TOOLS)).run(turn("hi"))
    assert FakeClient.instances[0].prompts == []


async def test_a_status_that_cannot_be_read_ends_the_run(env, statuses):  # noqa: F811
    statuses(RuntimeError("the process is gone"))
    with pytest.raises(ClaudeCodeHarnessError, match="status: the process is gone"):
        await env.harness(profile(TOOLS)).run(turn("hi"))
    assert FakeClient.instances[0].prompts == []


@pytest.mark.parametrize("during", ["the pause", "a status request", "the second listing"])
async def test_a_stop_during_the_wait(env, statuses, monkeypatch, during):  # noqa: F811
    """At once, with nothing sent to the model, and the next turn runs in a new
    process: this one would get its tools after the turn, without its credential."""
    monkeypatch.setattr(claude_code, "TOOL_SERVER_WAIT_S", 30.0)
    asked = statuses({**CONNECTED, "tools": []} if during == "the second listing" else PENDING)
    h, waiting = env.harness(profile(TOOLS)), asyncio.Event()

    async def hang(*args, **kwargs):
        waiting.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        if during == "the pause":
            patch.setattr(claude_code, "TOOL_SERVER_POLL_S", 30.0)
        elif during == "a status request":
            patch.setattr(FakeClient, "get_mcp_status", hang)
        else:
            patch.setattr(h.gateway, "_upstream_tools", hang)
        run = asyncio.create_task(h.run(turn("hi")))
        async with asyncio.timeout(5):
            while not (asked if during == "the pause" else waiting.is_set()):
                await asyncio.sleep(0.01)
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
    assert FakeClient.instances[0].prompts == [] and not h.gateway._active
    asked.clear()
    statuses(CONNECTED)
    async with asyncio.timeout(5):
        assert (await h.run(turn("again", run_id="r2"))).output == "echo: again"
    assert [c.prompts for c in FakeClient.instances] == [[], ["again"]]


async def test_the_tools_of_a_turn_are_recorded_by_name_only(env, statuses, caplog):  # noqa: F811
    """Once per turn, in the log and the run's events, within the limits."""
    many = [{"name": f"docs_{n}", "description": "SECRET", "annotations": {"title": "SECRET"}}
            for n in range(claude_code.TOOLS_LISTED_MAX + 3)]
    many[0]["name"] = "x" * 500
    statuses(PENDING, {**CONNECTED, "tools": many, "config": {"url": "http://SECRET"}})
    h, events = env.harness(profile(TOOLS)), []
    h.on_run_event = lambda run_id, event: events.append((run_id, event))
    with caplog.at_level("INFO", logger="miragen.harness.claude_code"):
        await h.run(turn("hi", run_id="r1"))
        [line] = [r.getMessage() for r in caplog.records if "tools listed" in r.getMessage()]
        await h.run(turn("again", run_id="r2"))  # the same process, a turn of its own
    assert [run_id for run_id, _ in events] == ["r1", "r2"]
    event = events[0][1]
    assert event == {
        "type": "tools.listed", "server": "gw", "count": claude_code.TOOLS_LISTED_MAX + 3,
        "tools": ["x" * claude_code.TOOL_NAME_MAX,
                  *(f"docs_{n}" for n in range(1, claude_code.TOOLS_LISTED_MAX))],
        "omitted": 3, "waited_s": event["waited_s"],
    }
    assert 0.01 <= event["waited_s"] < 0.3  # the pause after PENDING; at most the limit
    logged = json.loads(line.split("tools listed ", 1)[1])
    assert logged == {"run_id": "r1", **{k: v for k, v in event.items() if k != "type"}}
    assert "SECRET" not in caplog.text + repr(events)


async def test_an_unknown_tool_list_is_recorded_as_unknown(env, statuses):  # noqa: F811
    statuses({"name": "gw", "status": "connected"})
    h, events = env.harness(profile(TOOLS)), []
    h.on_run_event = lambda run_id, event: events.append(event)
    await h.run(turn("hi"))
    assert [(e["count"], e["tools"]) for e in events] == [(None, [])]


async def test_a_turn_that_does_not_start_records_no_tools(env, statuses):  # noqa: F811
    statuses({**CONNECTED, "tools": []})
    h, events = env.harness(profile(TOOLS)), []
    h.on_run_event = lambda run_id, event: events.append(event)
    with pytest.raises(ClaudeCodeHarnessError, match="lists no tools"):
        await h.run(turn("hi"))
    assert events == []


async def test_the_tools_are_in_the_events_the_api_serves(  # noqa: F811
        env, statuses, tmp_path, monkeypatch):
    """The app connects the harness it builds to the run's event stream."""
    from httpx import ASGITransport, AsyncClient

    import miragen.app as app_module
    from miragen.runs import RunStore

    statuses(CONNECTED)
    h = env.harness(profile(TOOLS))
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_profile", h.profile)
    monkeypatch.setattr(app_module, "_agent", None)
    monkeypatch.setattr(app_module, "_harness", h)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "runs"))
    app_module._connect_run_events(h)
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
        run_id = (await c.post("/run", json={"prompt": "hi"})).json()["run_id"]
        page = (await c.get(f"/runs/{run_id}/events", params={"after": 0})).json()
    first, *rest = page["events"]
    assert (first["type"], first["seq"], first["count"], first["tools"]) == (
        "tools.listed", 1, 1, ["docs_search"])
    assert "tools.listed" not in [e["type"] for e in rest] and rest[-1]["type"] == "turn.completed"


async def test_a_connected_server_without_tools_ends_the_run(env, statuses):  # noqa: F811
    statuses({**CONNECTED, "tools": []})
    with pytest.raises(ClaudeCodeHarnessError, match=r"lists no tools \(none from: docs\)"):
        await env.harness(profile(TOOLS)).run(turn("hi"))
    assert FakeClient.instances[0].prompts == [] and FakeClient.instances[0].disconnected


def upstream_that(outcomes):
    """An MCP client whose listings go as scripted: an exception, or tools.
    The last outcome stays. `asked` collects the headers of each attempt,
    `most_at_once` how many were under way together."""
    up, asked = memory_client_factory(upstream_server(), []), []

    @contextlib.asynccontextmanager
    async def client(url, headers=None):
        asked.append(headers)
        outcome = outcomes[min(len(asked), len(outcomes)) - 1]
        client.now += 1
        client.most_at_once = max(client.most_at_once, client.now)
        await asyncio.sleep(0.02)
        client.now -= 1
        if isinstance(outcome, Exception):
            raise outcome
        async with up(url, headers) as streams:
            yield streams
    client.asked, client.now, client.most_at_once = asked, 0, 0
    return client


async def test_a_short_outage_does_not_end_the_run(env, statuses):  # noqa: F811
    """The listing failed, so the gateway would leave the upstream alone for
    two minutes. It is back: the turn asks again and starts."""
    asked = statuses({**CONNECTED, "tools": []}, CONNECTED)
    h = env.harness(profile(TOOLS))
    h.gateway._client_factory = client = upstream_that([ConnectionError("down"), None])
    assert await h.gateway._list_tools() == []
    assert (await h.run(turn("hi"))).output == "echo: hi"
    assert len(client.asked) == 2 and len(asked) == 2
    assert FakeClient.instances[0].reconnects == ["gw"]


async def test_an_outage_after_an_earlier_success_does_not_end_the_run(env, statuses):  # noqa: F811
    """The old tools are kept for calls, but they don't count as a listing."""
    statuses({**CONNECTED, "tools": []}, CONNECTED)
    h = env.harness(profile(TOOLS))
    h.gateway._client_factory = client = upstream_that([None, ConnectionError("down"), None])
    assert await h.gateway._list_tools() != []
    h.gateway._upstreams["docs"].shared.fresh_until = 0.0  # five minutes later
    assert await h.gateway._list_tools() == []
    assert h.gateway.upstreams_without_tools("chat") == ["docs"]
    assert h.gateway._resolve("docs_lookup")[2] == "lookup"
    assert (await h.run(turn("hi"))).output == "echo: hi"
    assert len(client.asked) == 3 and FakeClient.instances[0].reconnects == ["gw"]


async def test_an_ordinary_turn_does_not_ask_again(env, statuses):  # noqa: F811
    statuses(CONNECTED)
    h = env.harness(profile(TOOLS))
    h.gateway._client_factory = client = upstream_that([ConnectionError("down")])
    await h.gateway._list_tools()
    await h.run(turn("hi"))
    assert len(client.asked) == 1 and FakeClient.instances[0].reconnects == []


async def test_the_second_attempt_shares_the_time_limit(env, statuses):  # noqa: F811
    statuses({**CONNECTED, "tools": []})
    h = env.harness(profile(TOOLS))

    async def never(instance):
        await asyncio.Event().wait()

    h.gateway.list_again = never
    async with asyncio.timeout(5):
        with pytest.raises(ClaudeCodeHarnessError, match="lists no tools"):
            await h.run(turn("hi"))
    assert FakeClient.instances[0].prompts == []


@pytest.mark.parametrize(("credentials", "attempts"), [
    (["a"] * 6, 1),
    # One credential may be refused where another isn't: never shared.
    (["a", "a", "b", "b"], 2),
])
async def test_turns_that_ask_at_once_do_not_flood_the_upstream(credentials, attempts):
    client = upstream_that([ConnectionError("down")])
    gateway = ToolGateway(profile([{"MCP": {**TOOLS[0]["MCP"], "bearer_token_env": "T"}}]),
                          env={}, upstream_client=client)
    await gateway._list_tools()
    client.asked.clear()
    with contextlib.ExitStack() as turns:
        for i, credential in enumerate(credentials):
            turns.enter_context(gateway.turn(f"i{i}", f"r{i}", secret_env={"T": credential}))
        asking = [gateway.list_again(f"i{i}") for i in range(len(credentials))]
        assert not any(await asyncio.gather(*asking))
        assert [h["Authorization"] for h in client.asked] == [
            f"Bearer {c}" for c in sorted(set(credentials))]
        # Side by side: nobody waits for the attempt of another credential.
        assert len(client.asked) == attempts == client.most_at_once
        # A later turn does ask.
        assert not await gateway.list_again("i0")
        assert len(client.asked) == attempts + 1


async def test_a_process_fetches_its_list_again_when_there_is_more(env, statuses):  # noqa: F811
    """Not one that has just started: it is fetching its first."""
    statuses(CONNECTED)
    h, more = env.harness(profile(TOOLS)), [True, False]

    async def lists_more(instance):
        assert instance == "chat" and "chat" in h.gateway._active
        await asyncio.sleep(0.05)
        return more.pop(0)

    h.gateway.lists_more = lists_more
    reconnects, waited = [], []
    h.on_run_event = lambda run_id, event: waited.append(event["waited_s"])
    for i in range(3):
        await h.run(turn(f"{i}", run_id=f"r{i}"))
        reconnects.append(list(FakeClient.instances[0].reconnects))
    assert reconnects == [[], ["gw"], ["gw"]] and len(FakeClient.instances) == 1
    assert len(waited) == 3 and min(waited[1:]) >= 0.05


@pytest.mark.parametrize("stopped_at", ["asking the servers", "reconnecting", "a status after it"])
async def test_a_stop_while_the_list_is_fetched_again(env, statuses, monkeypatch, stopped_at):  # noqa: F811
    """The process would fetch it after the turn, without the turn's credential."""
    statuses(CONNECTED)
    h, waiting = env.harness(profile(TOOLS)), asyncio.Event()

    async def hang(*args):
        waiting.set()
        await asyncio.Event().wait()

    async def lists_more(instance):
        return True

    await h.run(turn("one"))
    with monkeypatch.context() as patch:
        patch.setattr(h.gateway, "lists_more", hang if stopped_at == "asking the servers" else lists_more)
        if stopped_at == "reconnecting":
            patch.setattr(FakeClient, "reconnect_mcp_server", hang)
        elif stopped_at == "a status after it":
            patch.setattr(FakeClient, "get_mcp_status", hang)
        run = asyncio.create_task(h.run(turn("two", run_id="r2")))
        async with asyncio.timeout(5):
            await waiting.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
    assert (await h.run(turn("three", run_id="r3"))).output == "echo: three"
    # While the servers are only being asked, the process still has its list.
    assert len(FakeClient.instances) == (1 if stopped_at == "asking the servers" else 2)


def test_a_server_can_be_asked_twice_within_the_wait_for_the_tools():
    assert 2 * gateway_module._LISTING_S < claude_code.TOOL_SERVER_WAIT_S


async def test_a_status_without_a_tool_list_is_enough(env, statuses):  # noqa: F811
    statuses({"name": "gw", "status": "connected"})
    assert (await env.harness(profile(TOOLS)).run(turn("hi"))).output == "echo: hi"


@pytest.mark.parametrize("capabilities", [
    None, ["WebFetch"], [{"MCP": {**TOOLS[0]["MCP"], "optional": True}}]])
async def test_a_profile_that_needs_no_tool_server_is_not_checked(env, statuses, capabilities):  # noqa: F811
    asked = statuses(FAILED)
    assert (await env.harness(profile(capabilities)).run(turn("hi"))).output == "echo: hi"
    assert asked == []


async def test_a_new_process_connects_inside_the_gateway_turn(env, statuses, monkeypatch):  # noqa: F811
    """Claude Code asks for the tools as soon as it starts."""
    statuses(CONNECTED)
    h, seen, connect = env.harness(profile(TOOLS)), [], FakeClient.connect

    async def recording(self):
        seen.append(dict(h.gateway._active["chat"].secret_env))
        await connect(self)

    monkeypatch.setattr(FakeClient, "connect", recording)
    await h.run(turn("hi", secret_env={"DOCS_TOKEN": "t"}))
    assert seen == [{"DOCS_TOKEN": "t"}] and not h.gateway._active


async def test_a_process_that_does_not_start_closes_the_gateway_turn(env, monkeypatch):  # noqa: F811
    h = env.harness(profile(TOOLS))

    async def broken(self):
        raise RuntimeError("no such file")

    monkeypatch.setattr(FakeClient, "connect", broken)
    with pytest.raises(RuntimeError, match="no such file"):
        await h.run(turn("hi", secret_env={"DOCS_TOKEN": "t"}))
    assert not h.gateway._active


async def test_two_turns_of_one_instance_still_wait_for_each_other(env, statuses):  # noqa: F811
    statuses(CONNECTED)
    h = env.harness(profile(TOOLS))
    out = await asyncio.gather(h.run(turn("a")), h.run(turn("b", run_id="r2")))
    assert [r.output for r in out] == ["echo: a", "echo: b"]
    assert len(FakeClient.instances) == 1 and not h.gateway._active


async def test_the_check_runs_inside_the_gateway_turn(env, statuses, monkeypatch):  # noqa: F811
    """The gateway lists an upstream with the turn's own credential, so the
    turn has to be open while Claude Code connects."""
    statuses(CONNECTED)
    h, seen = env.harness(profile(TOOLS)), []

    async def get_mcp_status(self):
        seen.append(dict(h.gateway._active["chat"].secret_env))
        return {"mcpServers": [CONNECTED]}

    monkeypatch.setattr(FakeClient, "get_mcp_status", get_mcp_status)
    await h.run(turn("hi", secret_env={"DOCS_TOKEN": "t"}))
    assert seen == [{"DOCS_TOKEN": "t"}]


# ── the real CLI ────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def served(app):
    """`app` on a free local port; None leaves the port closed."""
    sock = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp/gateway/"
    if app is None:
        sock.close()
        yield url
        return
    server = uvicorn.Server(uvicorn.Config(app, interface="asgi3", log_level="warning",
                                           lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield url
    finally:
        server.should_exit = True
        await task


@pytest.mark.skipif(bundled_cli() is None, reason="no CLI bundled with claude-agent-sdk")
@pytest.mark.parametrize("posture", ["engineer", "locked"])
@pytest.mark.parametrize("capabilities", [[], ["WebFetch", "WebSearch"]])
async def test_the_real_cli_has_only_the_web_tools_the_profile_names(
        tmp_path, monkeypatch, posture, capabilities):
    """The CLI's own word, from the first message of a session: `tools.listed`
    holds the gateway's tools only. The prompt reaches no model."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    prof = snap.profile({"capabilities": capabilities} if capabilities else {},
                        harness={"posture": posture})
    gateway = ToolGateway(prof, native_capabilities=ClaudeCodeHarness.native_capabilities)
    async with gateway.running(), served(gateway.asgi) as url:
        h = ClaudeCodeHarness(prof, gateway, ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", gateway_url=url))
        agent = await h._agent_for("chat", ephemeral=False)
        try:
            async with asyncio.timeout(30):
                await agent.client.query("hi")
                async for message in agent.client.receive_messages():
                    if isinstance(message, sdk.SystemMessage) and message.subtype == "init":
                        break
        finally:
            agent.reserved -= 1
            await h._drop("chat")
            await h.aclose()
    tools = set(message.data["tools"])
    assert tools & {"WebFetch", "WebSearch"} == set(capabilities)
    assert ("Bash" in tools) is (posture == "engineer")


@pytest.mark.skipif(bundled_cli() is None, reason="no CLI bundled with claude-agent-sdk")
@pytest.mark.parametrize(("case", "error"), [
    ("connected", None),
    ("refused", r"'gw' was not connected after .*\(failed: "),
    ("empty", r"lists no tools \(none from: docs\)"),
    ("back again", None),
])
async def test_what_the_real_cli_reports(tmp_path, monkeypatch, case, error):
    monkeypatch.setattr(claude_code, "TOOL_SERVER_WAIT_S", 30.0 if case != "refused" else 3.0)
    # Nothing but this machine can be reached, whatever the CLI tries.
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    up, asked = memory_client_factory(upstream_server(), []), []

    def upstream(url, headers=None):
        asked.append(url)
        if case == "empty" or (case == "back again" and len(asked) == 1):
            raise ConnectionError("down")
        return up(url, headers)

    prof = profile(TOOLS)
    gateway = ToolGateway(prof, upstream_client=upstream)
    async with gateway.running(), served(None if case == "refused" else gateway.asgi) as url:
        h = ClaudeCodeHarness(prof, gateway, ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", gateway_url=url))
        noted = []
        h.on_run_event = lambda run_id, event: noted.append((run_id, event["count"], event["tools"]))
        # Twice: the second process must not report a tool list cached by the first.
        for _ in range(2 if case == "connected" else 1):
            agent = await h._agent_for("chat", ephemeral=False)
            try:
                with gateway.turn("chat", "r1"):
                    if error is None:
                        await h._require_tools(agent, "r1")
                    else:
                        with pytest.raises(ClaudeCodeHarnessError, match=error):
                            await h._require_tools(agent, "r1")
            finally:
                agent.reserved -= 1
                await h._drop("chat")
        assert len(asked) == {"refused": 0, "connected": 1}.get(case, 2)
        # The names as the CLI reports them.
        listed = [t.name for t in await gateway._list_tools()] if error is None else []
        assert noted == [("r1", len(listed), listed)] * {"connected": 2, "back again": 1}.get(case, 0)
        await h.aclose()


@pytest.mark.skipif(bundled_cli() is None, reason="no CLI bundled with claude-agent-sdk")
@pytest.mark.parametrize("names", [("silent", "docs"), ("docs", "silent"), ("refusing", "docs")])
async def test_the_real_cli_gets_the_tools_of_a_server_that_is_back(tmp_path, monkeypatch, names):
    """One server accepts the connection and never answers, or refuses it: the
    others' tools are there. In the third turn it is back, and the same process
    has them all."""
    monkeypatch.setattr(gateway_module, "_LISTING_S", 1.0)
    monkeypatch.setattr(gateway_module, "_UPSTREAM_BACKOFF_S", 0.0)
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    up, down = memory_client_factory(upstream_server(), []), True

    @contextlib.asynccontextmanager
    async def upstream(url, headers=None):
        if "silent" in url and down:
            await asyncio.Event().wait()
        if "refusing" in url and down:
            raise ConnectionError("down")
        async with up(url, headers) as streams:
            yield streams

    prof = profile([{"MCP": {"name": n, "url": f"http://{n}.invalid/mcp"}} for n in names])
    gateway = ToolGateway(prof, upstream_client=upstream)
    async with gateway.running(), served(gateway.asgi) as url:
        h = ClaudeCodeHarness(prof, gateway, ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", gateway_url=url))
        noted = []
        h.on_run_event = lambda run_id, event: noted.append(event["tools"])
        agent = await h._agent_for("chat", ephemeral=False)
        try:
            for i in range(3):
                down = i < 2
                with gateway.turn("chat", f"r{i}"):
                    await h._require_tools(agent, f"r{i}")
            # What the model gets, by the first message of a turn.
            async with asyncio.timeout(30):
                await agent.client.query("hi")
                async for message in agent.client.receive_messages():
                    if isinstance(message, sdk.SystemMessage) and message.subtype == "init":
                        break
        finally:
            agent.reserved -= 1
            await h._drop("chat")
            await h.aclose()
    docs, everything = (sorted(f"{name}_{tool}" for name in some
                               for tool in ("lookup", "delete_everything"))
                        for some in (["docs"], names))
    assert [sorted(tools) for tools in noted] == [docs, docs, everything]
    assert {t for t in message.data["tools"] if "gw" in t} == {f"mcp__gw__{t}" for t in everything}
