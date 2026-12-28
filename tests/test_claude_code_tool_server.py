"""A turn starts only when Claude Code has the profile's tools: against a
scripted client, and against the real bundled CLI (no prompt is sent to it,
so it needs no credential and calls no model)."""

from __future__ import annotations

import asyncio
import contextlib
import socket

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

import uvicorn  # noqa: E402

from miragen.harness import claude_code  # noqa: E402
from miragen.harness.claude_code import (  # noqa: E402
    ClaudeCodeHarness, ClaudeCodeHarnessError, ClaudeCodeSettings, bundled_cli,
)
from miragen.harness.gateway import ToolGateway  # noqa: E402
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


async def test_a_connected_server_without_tools_ends_the_run(env, statuses):  # noqa: F811
    statuses({**CONNECTED, "tools": []})
    with pytest.raises(ClaudeCodeHarnessError, match=r"lists no tools \(none from: docs\)"):
        await env.harness(profile(TOOLS)).run(turn("hi"))
    assert FakeClient.instances[0].prompts == [] and FakeClient.instances[0].disconnected


async def test_a_status_without_a_tool_list_is_enough(env, statuses):  # noqa: F811
    statuses({"name": "gw", "status": "connected"})
    assert (await env.harness(profile(TOOLS)).run(turn("hi"))).output == "echo: hi"


@pytest.mark.parametrize("capabilities", [
    None, ["WebFetch"], [{"MCP": {**TOOLS[0]["MCP"], "optional": True}}]])
async def test_a_profile_that_needs_no_tool_server_is_not_checked(env, statuses, capabilities):  # noqa: F811
    asked = statuses(FAILED)
    assert (await env.harness(profile(capabilities)).run(turn("hi"))).output == "echo: hi"
    assert asked == []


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
@pytest.mark.parametrize(("case", "error"), [
    ("connected", None),
    ("refused", r"'gw' was not connected after .*\(failed: "),
    ("empty", r"lists no tools \(none from: docs\)"),
])
async def test_what_the_real_cli_reports(tmp_path, monkeypatch, case, error):
    monkeypatch.setattr(claude_code, "TOOL_SERVER_WAIT_S", 30.0 if case != "refused" else 3.0)
    # Nothing but this machine can be reached, whatever the CLI tries.
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    def unreachable(url, headers=None):
        raise ConnectionError("down")

    prof = profile(TOOLS)
    gateway = ToolGateway(prof, upstream_client=(
        unreachable if case == "empty" else memory_client_factory(upstream_server(), [])))
    async with gateway.running(), served(None if case == "refused" else gateway.asgi) as url:
        h = ClaudeCodeHarness(prof, gateway, ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", gateway_url=url))
        # Twice: the second process must not report a tool list cached by the first.
        for _ in range(2 if case == "connected" else 1):
            agent = await h._agent_for("chat", ephemeral=False)
            try:
                with gateway.turn("chat", "r1"):
                    if error is None:
                        await h._require_tools(agent)
                    else:
                        with pytest.raises(ClaudeCodeHarnessError, match=error):
                            await h._require_tools(agent)
            finally:
                agent.reserved -= 1
                await h._drop("chat")
        await h.aclose()
