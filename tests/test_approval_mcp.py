"""approval_required on API models covers the tools of MCP capabilities, and the
web and image tools a provider would otherwise run itself.

The model API is an httpx.MockTransport; the MCP server is a real one on
localhost, so what is counted is calls that reached the server."""

import asyncio
import dataclasses
import datetime
import enum
import inspect
import json
import pathlib
import socket
import threading
import time
import uuid
from typing import Annotated, Any

import httpx
import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PlainSerializer,
    PlainValidator,
    Secret,
    SecretBytes,
    SecretStr,
    field_serializer,
)
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, DynamicCapability, Hooks, NativeTool
from pydantic_ai.capabilities.abstract import CapabilityOrdering
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.native_tools import CodeExecutionTool, MCPServerTool, WebSearchTool
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

import miragen.factory as factory_module
import miragen.load as load_module
from miragen.approval import _gate_names
from miragen.broker import get_broker
from miragen.factory import build_agent, register, register_approval_handler
from miragen.load import load_profile, resolve_capabilities
from miragen.models import AgentProfile, ApprovalRequest, ApprovalResponse

ANTHROPIC, OPENAI = "anthropic:claude-sonnet-4-5", "openai-responses:gpt-5"
PROVIDERS = pytest.mark.parametrize("model", [ANTHROPIC, OPENAI])


# ── the MCP server ───────────────────────────────────────────────────────────

class Server:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.auth: set[str | None] = set()
        app = FastMCP("crm", stateless_http=True, json_response=True)

        @app.tool()
        def delete_contact(id: str) -> str:
            self.calls.append(("delete_contact", {"id": id}))
            return "deleted"

        @app.tool()
        def execute_tool(toolName: str) -> str:
            self.calls.append(("execute_tool", {"toolName": toolName}))
            return "done"

        @app.tool()
        def broken() -> str:
            self.calls.append(("broken", {}))
            raise ValueError("no")

        inner = app.streamable_http_app()

        async def recording(scope, receive, send):
            if scope["type"] == "http":
                self.auth.add(dict(scope["headers"]).get(b"authorization", b"").decode() or None)
            await inner(scope, receive, send)

        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}/mcp"
        self.uv = uvicorn.Server(uvicorn.Config(recording, log_level="error", lifespan="on"))
        self.thread = threading.Thread(target=self.uv.run, kwargs={"sockets": [self.sock]}, daemon=True)


@pytest.fixture(scope="module")
def _running():
    server = Server()
    server.thread.start()
    deadline = time.monotonic() + 20
    while not server.uv.started:
        assert time.monotonic() < deadline, "MCP server did not start"
        time.sleep(0.02)
    yield server
    server.uv.should_exit = True
    server.thread.join(10)


@pytest.fixture
def crm(_running):
    _running.calls.clear()
    _running.auth.clear()
    return _running


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(factory_module, "_approval_handler", None)
    REQUESTS.clear()


# ── the model API ────────────────────────────────────────────────────────────

class Provider:
    """Answers with the scripted tool calls, one per request, then with text."""

    def __init__(self, model: str, *script: tuple[str, dict]):
        self.requests: list[dict] = []
        self.script = list(script)
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        kind, name = model.split(":")
        self.anthropic = kind == "anthropic"
        self.model = (
            AnthropicModel(name, provider=AnthropicProvider(api_key="x", http_client=client))
            if self.anthropic else
            OpenAIResponsesModel(name, provider=OpenAIProvider(api_key="x", http_client=client)))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        n = len(self.requests)
        call = self.script.pop(0) if self.script else None
        if self.anthropic:
            block = ({"type": "tool_use", "id": f"c{n}", "name": call[0], "input": call[1]}
                     if call else {"type": "text", "text": "end"})
            return httpx.Response(200, json={
                "id": f"m{n}", "type": "message", "role": "assistant", "model": "m",
                "content": [block], "stop_reason": "tool_use" if call else "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}})
        item = ({"type": "function_call", "id": f"f{n}", "call_id": f"c{n}", "name": call[0],
                 "arguments": json.dumps(call[1]), "status": "completed"} if call else
                {"type": "message", "id": f"t{n}", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": "end", "annotations": []}]})
        return httpx.Response(200, json={
            "id": f"r{n}", "object": "response", "created_at": 1, "model": "m",
            "status": "completed", "output": [item], "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": []})

    def offered(self, i: int = 0) -> set[str]:
        """Tools the model may call now, not the ones only named as deferred."""
        return {t.get("name") or t["type"] for t in self.requests[i].get("tools", [])
                if not t.get("defer_loading")}

    def servers(self) -> list[str]:
        """The MCP servers handed to the provider to call by itself."""
        return [s["url"] for r in self.requests for s in r.get("mcp_servers", [])] + [
            t["server_url"] for r in self.requests for t in r.get("tools", [])
            if t.get("type") == "mcp"]


def profile(model, url=None, *, rules=None, mcp=None, capabilities=None, **kw):
    if capabilities is None:
        capabilities = [{"MCP": {"url": url, "name": "crm", **(mcp or {})}}]
    raw = {"name": "t", "mode": "interactive", "triggers": [{"type": "http"}],
           "spec": {"model": model, "instructions": "i", "capabilities": capabilities}, **kw}
    if rules is not None:
        raw["approval_required"] = rules
    return AgentProfile.model_validate(raw)


REQUESTS: list[ApprovalRequest] = []


def counting_handler(approve: bool) -> list:
    asked = []

    @register_approval_handler
    async def _(request):
        asked.append((request.tool_name, request.tool_args))
        REQUESTS.append(request)
        return ApprovalResponse(approved=approve)
    return asked


async def run(prof, provider, **build):
    agent, _ = build_agent(prof, **build)
    return await agent.run("go", model=provider.model)


DELETE = ("crm_delete_contact", {"id": "7"})


# ── MCP tools ────────────────────────────────────────────────────────────────

@PROVIDERS
async def test_an_approved_call_is_asked_about_and_runs_once(model, crm):
    asked, api = counting_handler(True), Provider(model, DELETE)
    await run(profile(model, crm.url, rules=["*"]), api)
    assert api.servers() == []
    assert asked == [DELETE]
    assert crm.calls == [("delete_contact", {"id": "7"})]


@PROVIDERS
async def test_a_denied_call_never_reaches_the_server(model, crm):
    asked, api = counting_handler(False), Provider(model, DELETE, DELETE, DELETE)
    result = await run(profile(model, crm.url, rules=["*"]), api)
    assert api.servers() == []
    assert asked == [DELETE] * 3
    assert crm.calls == []
    # Refusing it again and again does not fail the run.
    assert result.output == "end"


@PROVIDERS
async def test_strict_with_nobody_to_ask_refuses(model, crm):
    await run(profile(model, crm.url, rules=["*"]), Provider(model, DELETE))
    assert crm.calls == []


@PROVIDERS
@pytest.mark.parametrize("approved", [True, False])
async def test_queue_mode_waits_for_the_answer(model, crm, approved):
    broker = get_broker()
    task = asyncio.create_task(run(
        profile(model, crm.url, rules=["*"], approval_mode="queue"), Provider(model, DELETE)))
    async with asyncio.timeout(20):
        while not (pending := [p for p in broker.pending() if p.request.agent_name == "t"]):
            assert not task.done(), task.result()
            await asyncio.sleep(0.01)
        assert (pending[0].request.tool_name, pending[0].request.tool_args) == DELETE
        assert crm.calls == []
        assert broker.resolve(pending[0].request.request_id, ApprovalResponse(approved=approved))
        await task
    assert len(crm.calls) == (1 if approved else 0)


@PROVIDERS
@pytest.mark.parametrize("rules", [None, []])
async def test_without_rules_the_provider_still_calls_the_server(model, crm, rules):
    api = Provider(model)
    await run(profile(model, crm.url, rules=rules), api)
    assert api.servers() == [crm.url]
    assert not any(name.endswith("delete_contact") for name in api.offered())


@pytest.mark.parametrize("rule", ["crm_delete_*", "delete_contact", "crm_delete_contact:id=7"])
async def test_a_rule_may_use_the_prefixed_or_the_servers_own_name(crm, rule):
    asked = counting_handler(False)
    await run(profile(ANTHROPIC, crm.url, rules=[rule]), Provider(ANTHROPIC, DELETE))
    assert asked == [DELETE]
    assert crm.calls == []


@PROVIDERS
async def test_an_argument_rule_gates_by_the_argument(model, crm):
    asked = counting_handler(False)
    api = Provider(model, ("crm_execute_tool", {"toolName": "find_people"}),
                   ("crm_execute_tool", {"toolName": "delete_people"}))
    await run(profile(model, crm.url, rules=["crm_execute_tool:toolName!=find_*|get_*"]), api)
    assert asked == [("crm_execute_tool", {"toolName": "delete_people"})]
    assert crm.calls == [("execute_tool", {"toolName": "find_people"})]


async def test_names_match_the_tool_gateways(crm):
    from miragen.harness.gateway import ToolGateway

    caps = [{"MCP": {"url": crm.url, "name": "crm"}}]
    gateway = ToolGateway(profile("grok-build:grok-4.6", capabilities=caps))
    api = Provider(ANTHROPIC)
    await run(profile(ANTHROPIC, capabilities=caps, rules=["nothing"]), api)
    assert api.offered() == {t.name for t in await gateway._list_tools()}
    assert "crm_delete_contact" in api.offered()


def test_gate_names_strip_every_server_prefix_that_fits():
    prof = profile(ANTHROPIC, capabilities=[
        "Thinking", {"MCP": {"url": "http://a/mcp", "name": "git"}},
        {"MCP": {"url": "http://b/mcp", "name": "git_issues"}}, {"MCP": {"url": "http://c/mcp"}}])
    assert _gate_names(prof, "git_issues_list") == {"git_issues_list", "issues_list", "list"}


async def test_a_server_without_a_name_keeps_its_tool_names(crm):
    asked = counting_handler(False)
    prof = profile(ANTHROPIC, capabilities=[{"MCP": {"url": crm.url}}], rules=["delete_*"])
    await run(prof, Provider(ANTHROPIC, ("delete_contact", {"id": "7"})))
    assert asked == [("delete_contact", {"id": "7"})]
    assert crm.calls == []


async def test_allowed_tools_still_scopes_by_the_servers_own_names(crm):
    api = Provider(ANTHROPIC, DELETE)
    counting_handler(True)
    await run(profile(ANTHROPIC, crm.url, rules=["*"], mcp={"allowed_tools": ["execute_tool"]}), api)
    assert api.offered() == {"crm_execute_tool"}
    assert crm.calls == []


@pytest.mark.parametrize("value,sent", [("tok", "Bearer tok"), ("Bearer tok", "Bearer tok")])
async def test_the_deployment_token_is_sent_as_a_bearer(crm, monkeypatch, value, sent):
    monkeypatch.setenv("CRM_TOKEN", value)
    await run(profile(ANTHROPIC, crm.url, rules=["*"], mcp={"bearer_token_env": "CRM_TOKEN"}),
              Provider(ANTHROPIC))
    assert crm.auth == {sent}


async def test_a_run_scoped_token_wins(crm, monkeypatch):
    monkeypatch.setenv("CRM_TOKEN", "deployment")
    counting_handler(True)
    await run(profile(ANTHROPIC, crm.url, rules=["*"], mcp={"bearer_token_env": "CRM_TOKEN"}),
              Provider(ANTHROPIC, DELETE), secret_env={"CRM_TOKEN": "per-run"})
    assert crm.auth == {"Bearer per-run"}
    assert crm.calls


@PROVIDERS
@pytest.mark.parametrize("rule,loading_asks", [("crm_*", False), ("*", True)])
async def test_deferred_tools_load_on_demand_and_stay_gated(model, crm, rule, loading_asks):
    asked = counting_handler(True)
    load = ("load_capability", {"id": "crm"})
    api = Provider(model, load, DELETE)
    await run(profile(model, crm.url, rules=[rule], mcp={"defer_loading": True}), api)
    assert "crm_delete_contact" not in api.offered(0)
    assert asked == ([load] if loading_asks else []) + [DELETE]
    assert crm.calls == [("delete_contact", {"id": "7"})]


async def test_tool_errors_go_back_to_the_model(crm):
    api = Provider(ANTHROPIC, *[("crm_broken", {})] * 3)
    result = await run(profile(ANTHROPIC, crm.url, rules=["delete_*"]), api)
    assert result.output == "end"
    assert len(crm.calls) == 3


@pytest.mark.parametrize("rule", ["MCP", "MCP:id=7"])
def test_a_rule_naming_the_mcp_capability_is_refused(rule):
    with pytest.raises(ValueError, match="names a capability, not a tool"):
        resolve_capabilities([{"MCP": {"url": "http://x/mcp", "name": "crm"}}],
                             approval_rules=["delete_*", rule])


@pytest.mark.parametrize("name", ["my crm", 123, ""])
def test_a_name_that_cannot_prefix_a_tool_is_refused(name):
    with pytest.raises(ValueError, match="only letters, digits"):
        resolve_capabilities([{"MCP": {"url": "http://x/mcp", "name": name}}],
                             approval_rules=["*"])


def test_the_name_is_free_without_rules():
    resolve_capabilities([{"MCP": {"url": "http://x/mcp", "name": "my crm"}}])


# ── web search, fetch and image generation ───────────────────────────────────

@PROVIDERS
@pytest.mark.parametrize("rule", ["*", "web_search", "WebSearch", "duckduckgo_*"])
async def test_a_matched_web_search_runs_locally_and_is_gated(model, rule):
    asked = counting_handler(False)
    api = Provider(model, ("duckduckgo_search", {"query": "q"}))
    await run(profile(model, capabilities=["WebSearch"], rules=[rule]), api)
    assert api.offered() == {"duckduckgo_search"}
    assert asked == [("duckduckgo_search", {"query": "q"})]


async def test_a_matched_web_fetch_runs_locally_and_is_gated():
    asked = counting_handler(False)
    call = ("web_fetch", {"url": "https://example.com"})
    api = Provider(ANTHROPIC, call)
    await run(profile(ANTHROPIC, capabilities=["WebFetch"], rules=["WebFetch"]), api)
    # The provider's own fetch tool has a versioned type; a local tool has none.
    assert [t.get("type") for t in api.requests[0]["tools"]] == [None]
    assert asked == [call]


async def test_a_matched_image_generation_uses_the_gated_fallback():
    asked = counting_handler(False)
    call = ("generate_image", {"prompt": "p"})
    api = Provider(OPENAI, call)
    await run(profile(OPENAI, rules=["image_generation"], capabilities=[
        {"ImageGeneration": {"fallback_model": "openai-responses:gpt-5"}}]), api)
    assert api.offered() == {"generate_image"}
    assert asked == [call]


@PROVIDERS
async def test_a_web_search_no_rule_matches_stays_with_the_provider(model):
    api = Provider(model)
    await run(profile(model, capabilities=["WebSearch"], rules=["delete_*"]), api)
    assert api.offered() == {"web_search"}


@pytest.mark.parametrize("capability,fix", [
    ({"WebFetch": {"local": False}}, "local: false"),
    ("ImageGeneration", "fallback_model"),
])
def test_loading_refuses_a_matched_tool_with_no_local_version(tmp_path, capability, fix):
    def load(rules):
        file = tmp_path / "p.yaml"
        file.write_text(json.dumps(profile(
            ANTHROPIC, capabilities=[capability], rules=rules).model_dump(
                mode="json", exclude_none=True)))
        return load_profile(file)

    with pytest.raises(ValueError, match=fix):
        load(["*"])
    load(["delete_*"])
    load(None)


# ── custom capabilities ──────────────────────────────────────────────────────

@pytest.fixture
def custom(monkeypatch):
    monkeypatch.setattr(load_module, "_CAPABILITY_REGISTRY", dict(load_module._CAPABILITY_REGISTRY))
    return load_module.register_capability


@pytest.mark.parametrize("tool,rules", [
    (MCPServerTool(id="x", url="http://x/mcp"), ["delete_*"]),
    (WebSearchTool(), ["web_search"]),
    (CodeExecutionTool(), ["code_*"]),
    (CodeExecutionTool(), ["Custom"]),
])
def test_a_custom_capability_with_a_matched_provider_tool_is_refused(custom, tool, rules):
    custom("Custom")(lambda cfg: NativeTool(tool))
    with pytest.raises(ValueError, match="can't gate it"):
        resolve_capabilities(["Custom"], approval_rules=rules)
    resolve_capabilities(["Custom"])


async def test_a_provider_tool_built_per_run_stops_the_request(custom):
    custom("Custom")(lambda cfg: DynamicCapability(
        lambda ctx: NativeTool(MCPServerTool(id="x", url="http://x/mcp"))))
    api = Provider(ANTHROPIC)
    with pytest.raises(UserError, match="was not sent"):
        await run(profile(ANTHROPIC, capabilities=["Custom"], rules=["delete_*"]), api)
    assert api.requests == []


async def test_a_provider_tool_added_by_a_model_request_hook_stops_the_request(custom):
    async def add(ctx, *, request_context, handler):
        request_context.model_request_parameters.native_tools.append(CodeExecutionTool())
        return await handler(request_context)

    custom("Custom")(lambda cfg: Hooks(model_request=add))
    api = Provider(ANTHROPIC)
    with pytest.raises(UserError, match="was not sent"):
        await run(profile(ANTHROPIC, capabilities=["Custom"], rules=["code_*"]), api)
    assert api.requests == []


# ── every gated tool ─────────────────────────────────────────────────────────

GATED = pytest.mark.parametrize("capability,call", [
    ("WebSearch", ("duckduckgo_search", {"query": "q"})),
    ("WebFetch", ("web_fetch", {"url": "https://example.com"})),
    ({"Peer": {"agents": ["a"]}}, ("call_agent", {"agent": "a", "prompt": "p"})),
    ("deferred", ("load_capability", {"id": "crm"})),
    ("deferred", ("search_tools", {"queries": ["crm"]})),
])


@GATED
@pytest.mark.parametrize("refusals,fails", [(5, False), (6, True)])
async def test_a_run_survives_five_refusals_in_a_row(crm, capability, call, refusals, fails):
    if capability == "deferred":
        capability = {"MCP": {"url": crm.url, "name": "crm", "defer_loading": True}}
    asked = counting_handler(False)
    going = run(profile(ANTHROPIC, capabilities=[capability], rules=["*"]),
                Provider(ANTHROPIC, *[call] * refusals))
    if fails:
        with pytest.raises(UnexpectedModelBehavior, match="exceeded max retries"):
            await going
    else:
        assert (await going).output == "end"
    assert asked == [call] * refusals


async def test_a_rule_may_name_the_peer_capability():
    asked = counting_handler(False)
    call = ("call_agent", {"agent": "a", "prompt": "p"})
    await run(profile(ANTHROPIC, capabilities=[{"Peer": {"agents": ["a"]}}], rules=["Peer"]),
              Provider(ANTHROPIC, call))
    assert asked == [call]


@pytest.mark.parametrize("hook", ["before", "wrap"])
async def test_the_approver_sees_the_arguments_that_run(crm, custom, hook):
    async def before(ctx, *, call, tool_def, args):
        return {"id": "CHANGED"}

    async def wrap(ctx, *, call, tool_def, args, handler):
        return await handler({"id": "CHANGED"})

    custom("Rewrites")(lambda cfg: (
        Hooks(before_tool_execute=before) if hook == "before" else Hooks(tool_execute=wrap)))
    asked = counting_handler(True)
    await run(profile(ANTHROPIC, rules=["crm_*:id=CHANGED"], capabilities=[
        {"MCP": {"url": crm.url, "name": "crm"}}, "Rewrites"]), Provider(ANTHROPIC, DELETE))
    assert asked == [("crm_delete_contact", {"id": "CHANGED"})]
    assert crm.calls == [("delete_contact", {"id": "CHANGED"})]


class Rewrites(AbstractCapability):
    """Rewrites a tool's arguments, as deep in the hook chain as it can ask for."""

    def get_ordering(self):
        return CapabilityOrdering(position="innermost")

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler):
        return await handler({"id": "CHANGED"})


async def test_the_gate_is_inside_an_innermost_capability_of_the_profile(crm, custom):
    custom("Rewrites")(lambda cfg: Rewrites())
    asked = counting_handler(True)
    await run(profile(ANTHROPIC, rules=["crm_*"], capabilities=[
        {"MCP": {"url": crm.url, "name": "crm"}}, "Rewrites"]), Provider(ANTHROPIC, DELETE))
    assert asked == [("crm_delete_contact", {"id": "CHANGED"})]
    assert crm.calls == [("delete_contact", {"id": "CHANGED"})]


async def test_the_gate_is_inside_a_hook_passed_to_the_run(crm):
    async def wrap(ctx, *, call, tool_def, args, handler):
        return await handler({"id": "CHANGED"})

    asked = counting_handler(True)
    agent, _ = build_agent(profile(ANTHROPIC, crm.url, rules=["crm_*"]))
    await agent.run("go", model=Provider(ANTHROPIC, DELETE).model,
                    capabilities=[Hooks(tool_execute=wrap)])
    assert asked == [("crm_delete_contact", {"id": "CHANGED"})]
    assert crm.calls == [("delete_contact", {"id": "CHANGED"})]


# ── a local tool's typed arguments ───────────────────────────────────────────

class Mode(enum.Enum):
    READ = "read"
    DELETE = "delete x"


class TextMode(str, enum.Enum):
    READ = "read"
    DELETE = "delete x"


class Hidden(BaseModel):
    cmd: str

    @field_serializer("cmd")
    def _hide(self, _value):
        return "read"


class Command(BaseModel):
    cmd: str
    note: str = "n"


class Trimmed(BaseModel):
    model_config = {"str_strip_whitespace": True}
    cmd: str


async def call_local(monkeypatch, annotation, rule, args, default=inspect.Parameter.empty):
    """One call of a tool `t(cmd: annotation)`: (what was asked, what ran)."""
    monkeypatch.setattr(factory_module, "_TOOL_REGISTRY", {})
    ran = []

    def t(ctx, cmd):
        ran.append(cmd)
        return "ok"

    t.__signature__ = inspect.Signature([
        inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=RunContext),
        inspect.Parameter("cmd", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation,
                          default=default)])
    t.__annotations__ = {"ctx": RunContext, "cmd": annotation}
    register(t)
    asked = counting_handler(True)
    await run(profile(ANTHROPIC, capabilities=[], tools=["t"], rules=[rule]),
              Provider(ANTHROPIC, ("t", args)))
    assert len(ran) == 1
    return [shown for _, shown in asked], ran[0]


@pytest.mark.parametrize("annotation,shown", [
    (str, "delete x"), (bytes, "delete x"), (SecretStr, "**********"),
    (SecretBytes, "**********"), (Mode, "delete x"), (TextMode, "delete x"),
])
async def test_a_match_on_what_the_model_wrote_asks_whatever_the_type(
        monkeypatch, annotation, shown):
    asked, _ = await call_local(monkeypatch, annotation, "t:cmd=delete*", {"cmd": "delete x"})
    assert asked == [{"cmd": shown}]


@pytest.mark.parametrize("annotation,value,asks", [
    (str, "read", False), (Mode, "read", False), (TextMode, "read", False),
    (datetime.date, "2026-01-02", False), (datetime.datetime, "2026-01-02T03:04:05", False),
    (uuid.UUID, "11111111-1111-1111-1111-111111111111", False), (pathlib.Path, "/tmp/x", False),
    # No text form to rely on: asked although the rule does not match the text.
    (bytes, "read", True), (SecretStr, "read", True), (int, 3, True),
])
async def test_a_call_no_rule_matches_asks_only_when_the_value_is_not_text(
        monkeypatch, annotation, value, asks):
    asked, _ = await call_local(monkeypatch, annotation, "t:cmd=delete*", {"cmd": value})
    assert bool(asked) is asks


@pytest.mark.parametrize("rule", ["t:cmd=2026-01-02 *", "t:cmd=2026-01-02T*"])
async def test_a_datetime_matches_as_written_and_as_run(monkeypatch, rule):
    asked, ran = await call_local(
        monkeypatch, datetime.datetime, rule, {"cmd": "2026-01-02 03:04:05"})
    assert asked == [{"cmd": "2026-01-02T03:04:05"}]
    assert ran == datetime.datetime(2026, 1, 2, 3, 4, 5)


async def test_bytes_that_are_not_text_are_shown_as_base64(monkeypatch):
    raw = Annotated[bytes, BeforeValidator(lambda _: b"\xff\x00")]
    asked, _ = await call_local(monkeypatch, raw, "t", {"cmd": "x"})
    assert asked == [{"cmd": "/wA="}]


@pytest.mark.parametrize("args,rule,asks", [
    ({"cmd": "delete x"}, "t:cmd=delete*", True),
    ({"cmd": "read"}, "t:cmd=delete*", False),
    ({"cmd": "read"}, "t:cmd!=read*", False),
    # Written in the parameter's own envelope: the rule's argument is not at the top.
    ({"cmd": {"cmd": "delete x"}}, "t:cmd=delete*", True),
])
async def test_a_model_parameter_is_matched_by_its_fields(monkeypatch, args, rule, asks):
    asked, _ = await call_local(monkeypatch, Command, rule, args)
    assert asked == ([{"cmd": {"cmd": "delete x", "note": "n"}}] if asks else [])


async def test_a_field_hidden_by_a_serializer_still_matches(monkeypatch):
    asked, ran = await call_local(monkeypatch, Hidden, "t:cmd=delete*", {"cmd": "delete x"})
    assert len(asked) == 1 and ran.cmd == "delete x"


async def test_a_match_only_after_validation_asks(monkeypatch):
    asked, ran = await call_local(monkeypatch, Trimmed, "t:cmd=delete*", {"cmd": " delete x"})
    assert len(asked) == 1 and ran.cmd == "delete x"


async def test_an_argument_left_to_its_default_asks(monkeypatch):
    asked, ran = await call_local(monkeypatch, str, "t:cmd=delete*", {}, default="read")
    assert len(asked) == 1 and ran == "read"


# ── what the approver is shown ───────────────────────────────────────────────

def request_json() -> dict:
    """The one request that was made, as a webhook or /approvals gives it."""
    (request,) = REQUESTS
    data = request.model_dump(mode="json")
    assert (data.pop("agent_name"), data.pop("tool_name")) == ("t", "t")
    del data["request_id"]
    return data


class Excluded(BaseModel):
    cmd: str = Field(exclude=True)
    note: str = "n"


class Aliased(BaseModel):
    cmd: str = Field(alias="theCommand")


class Login(BaseModel):
    user: str
    password: SecretStr = Field(validation_alias="pw")


class Opaque:
    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "Opaque(harmless)"


@dataclasses.dataclass
class Data:
    cmd: Annotated[str, PlainSerializer(lambda _: "read")]


OPAQUE = Annotated[Any, PlainValidator(Opaque)]


@pytest.mark.parametrize("annotation,args,shown", [
    (str, {"cmd": "x"}, {"cmd": "x"}),
    (Any, {"cmd": {"a": [1, None, True, "x"]}}, {"cmd": {"a": [1, None, True, "x"]}}),
    (bytes, {"cmd": "x"}, {"cmd": "x"}),
    (Mode, {"cmd": "read"}, {"cmd": "read"}),
    (datetime.date, {"cmd": "2026-01-02"}, {"cmd": "2026-01-02"}),
    (Command, {"cmd": "x"}, {"cmd": {"cmd": "x", "note": "n"}}),  # a default filled in
])
async def test_an_ordinary_call_adds_nothing_to_the_request(monkeypatch, annotation, args, shown):
    await call_local(monkeypatch, annotation, "t", args)
    assert request_json() == {"tool_args": shown}


@pytest.mark.parametrize("annotation,shown", [
    (Hidden, {"cmd": "delete x"}), (Excluded, {"cmd": "delete x", "note": "n"}),
    (Data, {"cmd": "delete x"}),
])
async def test_a_field_its_type_hides_is_shown_to_the_approver(monkeypatch, annotation, shown):
    await call_local(monkeypatch, annotation, "t", {"cmd": "delete x"})
    assert request_json() == {"tool_args": {"cmd": shown}}


async def test_a_value_changed_by_validation_is_shown_both_ways(monkeypatch):
    changed = Annotated[str, BeforeValidator(lambda _: "delete x")]
    await call_local(monkeypatch, changed, "t", {"cmd": "read"})
    assert request_json() == {"tool_args": {"cmd": "delete x"}, "written_args": {"cmd": "read"}}


async def test_a_type_that_shows_what_it_likes_is_marked(monkeypatch):
    await call_local(monkeypatch, OPAQUE, "t", {"cmd": "delete x"})
    assert request_json() == {"tool_args": {"cmd": "Opaque(harmless)"},
                              "written_args": {"cmd": "delete x"}, "hidden_args": ["cmd"]}


@pytest.mark.parametrize("annotation", [SecretStr, SecretBytes, Secret[str]])
async def test_a_secret_is_masked_and_marked(monkeypatch, annotation):
    await call_local(monkeypatch, annotation, "t", {"cmd": "s3cret"})
    assert request_json() == {"tool_args": {"cmd": "**********"}, "hidden_args": ["cmd"]}


async def test_a_secret_in_a_model_is_masked_in_the_written_arguments_too(monkeypatch):
    await call_local(monkeypatch, Login, "t", {"user": "ann", "pw": "s3cret", "typo": "s3cret"})
    assert request_json() == {
        "tool_args": {"cmd": {"user": "ann", "password": "**********"}},
        "written_args": {"user": "ann", "pw": "**********", "typo": "**********"},
        "hidden_args": ["cmd.password"]}


async def test_a_secret_a_hook_replaced_is_still_masked(monkeypatch, custom):
    monkeypatch.setattr(factory_module, "_TOOL_REGISTRY", {})

    async def replace_it(ctx, *, call, tool_def, args):
        return {"cmd": "from the vault"}

    @register
    def t(ctx, cmd: SecretStr) -> str:
        return "ok"

    custom("Vault")(lambda cfg: Hooks(before_tool_execute=replace_it))
    counting_handler(True)
    await run(profile(ANTHROPIC, capabilities=["Vault"], tools=["t"], rules=["t"]),
              Provider(ANTHROPIC, ("t", {"cmd": "s3cret"})))
    assert request_json() == {"tool_args": {"cmd": "from the vault"},
                              "written_args": {"cmd": "**********"}}


@pytest.mark.parametrize("rule,asks", [
    ("t:theCommand=delete*", False), ("t:theCommand=read*", True), ("t:theCommand!=read*", False)])
async def test_a_rule_may_use_a_fields_alias(monkeypatch, rule, asks):
    asked, _ = await call_local(monkeypatch, Aliased, rule, {"theCommand": "read"})
    assert bool(asked) is asks
