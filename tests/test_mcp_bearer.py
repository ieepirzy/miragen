"""An MCP capability's credential on both paths: the connection miragen opens
itself, against a localhost server that requires ``Bearer``, and the bare
token the model provider is given."""

import json
import logging
import threading
import time
import traceback
import socket

import httpx
import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from miragen.factory import build_agent
from miragen.load import _mcp_credential, resolve_capabilities
from miragen.models import AgentProfile

TOKEN = "s3cret-tok"


@pytest.fixture(scope="module")
def server():
    """Yields (url, the Authorization values received, the tool calls)."""
    seen, calls = [], []
    app = FastMCP("crm", stateless_http=True, json_response=True)

    @app.tool()
    def ping() -> str:
        calls.append("ping")
        return "pong"

    inner = app.streamable_http_app()

    async def bearer_only(scope, receive, send):
        if scope["type"] == "http":
            seen.append(dict(scope["headers"]).get(b"authorization", b"").decode())
            if seen[-1] != f"Bearer {TOKEN}":
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b""})
                return
        await inner(scope, receive, send)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    uv = uvicorn.Server(uvicorn.Config(bearer_only, log_level="error", lifespan="on"))
    thread = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not uv.started:
        assert time.monotonic() < deadline, "MCP server did not start"
        time.sleep(0.02)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/mcp", seen, calls
    uv.should_exit = True
    thread.join(10)


@pytest.fixture(autouse=True)
def _env(monkeypatch, server):
    server[1].clear()
    server[2].clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")


async def run(kind: str, url: str, **build) -> list[dict]:
    """One run on a mocked provider; the request bodies it was sent."""
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if kind == "anthropic":
            return httpx.Response(200, json={
                "id": "m", "type": "message", "role": "assistant", "model": "m",
                "content": [{"type": "text", "text": "end"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}})
        if kind == "openai-responses":
            return httpx.Response(200, json={
                "id": "r", "object": "response", "created_at": 1, "model": "m",
                "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto",
                "tools": [], "output": [{
                    "type": "message", "id": "t", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "end", "annotations": []}]}]})
        # Chat Completions has no native MCP: miragen makes the call.
        message = {"role": "assistant", "content": "end"} if len(bodies) > 1 else {
            "role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]}
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "stop" if len(bodies) > 1 else "tool_calls"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    model = {
        "anthropic": lambda: AnthropicModel("claude-sonnet-4-5", provider=AnthropicProvider(
            api_key="x", http_client=client)),
        "openai-responses": lambda: OpenAIResponsesModel("gpt-5", provider=OpenAIProvider(
            api_key="x", http_client=client)),
        "openai-chat": lambda: OpenAIChatModel("gpt-5", provider=OpenAIProvider(
            api_key="x", http_client=client)),
    }[kind]()
    agent, _ = build_agent(AgentProfile.model_validate({
        "name": "t", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "anthropic:claude-sonnet-4-5", "instructions": "i", "capabilities": [
            {"MCP": {"url": url, "name": "crm", "bearer_token_env": "CRM_TOKEN"}}]}}), **build)
    assert (await agent.run("go", model=model)).output == "end"
    return bodies


WRITTEN = pytest.mark.parametrize(
    "value", [TOKEN, f"Bearer {TOKEN}", f"bearer  {TOKEN}", f"{TOKEN}\n"])


@WRITTEN
@pytest.mark.parametrize("kind", ["anthropic", "openai-responses", "openai-chat"])
async def test_both_paths_get_the_token_however_it_is_written(server, monkeypatch, kind, value):
    url, seen, calls = server
    monkeypatch.setenv("CRM_TOKEN", value)
    bodies = await run(kind, url)
    assert set(seen) == {f"Bearer {TOKEN}"}
    if kind == "anthropic":
        assert [s["authorization_token"] for s in bodies[0]["mcp_servers"]] == [TOKEN]
    elif kind == "openai-responses":
        assert [t["authorization"] for t in bodies[0]["tools"] if t["type"] == "mcp"] == [TOKEN]
    else:
        assert calls == ["ping"]


async def test_a_run_scoped_token_is_sent_as_a_bearer_too(server, monkeypatch):
    url, seen, _ = server
    monkeypatch.setenv("CRM_TOKEN", "deployment")
    await run("anthropic", url, secret_env={"CRM_TOKEN": TOKEN})
    assert set(seen) == {f"Bearer {TOKEN}"}


async def test_a_refused_token_is_in_no_log_or_error(server, monkeypatch, caplog):
    url, seen, _ = server
    monkeypatch.setenv("CRM_TOKEN", "wrong-s3cret")
    with caplog.at_level(logging.DEBUG), pytest.raises(Exception) as failed:
        await run("anthropic", url)
    assert "Bearer wrong-s3cret" in seen
    text = "".join(traceback.format_exception(failed.value)) + caplog.text
    assert "401" in text
    assert "wrong-s3cret" not in text


@pytest.mark.parametrize("value", ["a\nb-s3cret", "s3cret-ä", "Bearer", "Bearer "])
def test_an_unusable_value_is_refused_without_quoting_it(value):
    with pytest.raises(ValueError, match="not a usable Authorization value") as refused:
        resolve_capabilities([{"MCP": {"url": "http://x/mcp", "bearer_token_env": "T"}}],
                             secret_env={"T": value})
    assert "s3cret" not in "".join(traceback.format_exception(refused.value))


def test_another_scheme_is_left_alone():
    assert _mcp_credential("Basic dTpw") == ("Basic dTpw", "Basic dTpw")


@pytest.mark.parametrize("value", [None, "", " \n"])
def test_no_value_means_no_credential(value):
    assert _mcp_credential(value) == (None, None)
    (capability,) = resolve_capabilities(
        [{"MCP": {"url": "http://x/mcp", "bearer_token_env": "UNSET_T"}}],
        secret_env={"UNSET_T": value} if value else None)
    assert capability.authorization_token is None


def test_allowed_tools_and_deferral_survive_with_a_token():
    (capability,) = resolve_capabilities(
        [{"MCP": {"url": "http://x/mcp", "name": "crm", "bearer_token_env": "T",
                  "allowed_tools": ["ping"], "defer_loading": True}}], secret_env={"T": TOKEN})
    assert capability.get_native_tools()[0].allowed_tools == ["ping"]
    assert capability.defer_loading is True
    assert type(capability.get_toolset()).__name__ == "FilteredToolset"
