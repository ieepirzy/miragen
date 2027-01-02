"""The tool gateway: one MCP endpoint serving an agent's tools to a foreign
harness, with approvals and tool-call records held by the host."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
from types import SimpleNamespace

import anyio
import httpx
import pytest
from mcp import types
from mcp.server.fastmcp import Context, FastMCP
from mcp.shared.memory import create_client_server_memory_streams

from miragen.approval import ApprovalDenied  # noqa: F401  (import path is public)
from miragen.factory import register_approval_handler
from miragen.harness import gateway as gateway_module
from miragen.harness.gateway import GatewayConfigError, GatewayRunContext, ToolGateway
from miragen.harness.preflight import event, failed, overall
from miragen.harness.upstream_auth import UpstreamAuthError
from miragen.models import AgentProfile, ApprovalResponse


def upstream_server() -> FastMCP:
    up = FastMCP("upstream")

    @up.tool()
    def lookup(key: str) -> str:
        """Look a key up."""
        return f"value-of-{key}"

    @up.tool()
    def delete_everything() -> str:
        """Dangerous."""
        return "deleted"
    return up


def memory_client_factory(server: FastMCP, seen_headers: list):
    @contextlib.asynccontextmanager
    async def factory(url, headers=None):
        seen_headers.append((url, headers))
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tg:
                low = server._mcp_server
                tg.start_soon(lambda: low.run(server_streams[0], server_streams[1],
                                              low.create_initialization_options()))
                yield client_streams[0], client_streams[1], lambda: None
                tg.cancel_scope.cancel()
    return factory


def profile(**over) -> AgentProfile:
    body = {
        "name": "g", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "grok-build:grok-4.6", "instructions": "hi",
                 "capabilities": [{"MCP": {"url": "http://up/mcp", "name": "home",
                                           "bearer_token_env": "HOME_TOKEN",
                                           "allowed_tools": ["lookup"]}}]},
    }
    body.update(over)
    return AgentProfile.model_validate(body)


def speak(text: str) -> str:
    """Say something."""
    return f"spoke:{text}"


def tools_py_tool(ctx, city: str) -> str:
    """A @register tool that reads the run context."""
    return f"{city}|{ctx.run_id}|{ctx.instance}|{isinstance(ctx, GatewayRunContext)}"


@pytest.fixture
def seen():
    return []


def make(seen, **kw) -> ToolGateway:
    bound = kw.pop("bound", [])

    @contextlib.contextmanager
    def bind(run_id, instance):
        bound.append((run_id, instance))
        yield
    return ToolGateway(
        kw.pop("profile", profile()), runtime_tools=[speak],
        registered_tools={"weather": tools_py_tool}, bind_context=bind,
        env={"HOME_TOKEN": "upstream-secret"},
        upstream_client=memory_client_factory(upstream_server(), seen), **kw)


def text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def test_lists_runtime_and_upstream_tools_namespaced_and_filtered(seen):
    gw = make(seen)
    names = {t.name for t in await gw._list_tools()}
    assert names == {"speak", "home_lookup"}  # delete_everything not in allowed_tools
    # miragen authenticates upstream with its own credential
    assert seen[0] == ("http://up/mcp", {"Authorization": "Bearer upstream-secret",
                                         "X-Miragen-Agent": "g"})


async def test_registered_tool_is_served_with_a_run_context_shim(seen):
    gw = make(seen, profile=profile(tools=["weather"]))
    tool = next(t for t in await gw._list_tools() if t.name == "weather")
    assert list(tool.inputSchema["properties"]) == ["city"]   # ctx hidden from the schema
    with gw.turn("inst", "run-1") as log:
        res = await gw.call_tool("weather", {"city": "Oulu"}, instance="inst")
    assert text(res) == "Oulu|run-1|inst|True" and log.calls[0].ok


async def test_fails_closed_without_credential_or_turn(seen):
    gw = make(seen)
    res = await gw.call_tool("speak", {"text": "x"}, instance=None)
    assert res.isError and "credential" in text(res)
    res = await gw.call_tool("speak", {"text": "x"}, instance="inst")
    assert res.isError and "no turn in progress" in text(res)


async def test_runtime_tool_runs_with_app_context_bound_and_is_recorded(seen):
    bound = []
    gw = make(seen, bound=bound)
    with gw.turn("inst", "run-7") as log:
        res = await gw.call_tool("speak", {"text": "moi"}, instance="inst")
    assert text(res) == "spoke:moi" and bound == [("run-7", "inst")]
    assert [(c.tool_name, json.loads(c.args), c.ok) for c in log.calls] == [
        ("speak", {"text": "moi"}, True)]


async def test_upstream_calls_carry_run_and_instance_identity(seen):
    gw = make(seen)
    with gw.turn("tg-111", "run-42"):
        await gw.call_tool("home_lookup", {"key": "k"}, instance="tg-111")
    url, headers = seen[-1]
    assert headers["X-Miragen-Run-Id"] == "run-42" and headers["X-Miragen-Instance"] == "tg-111"
    assert headers["Authorization"] == "Bearer upstream-secret"  # miragen's own credential


def test_native_capabilities_are_left_to_the_harness(seen):
    p = profile(spec={"model": "grok-build:x", "instructions": "i",
                      "capabilities": ["WebSearch", "WebFetch"]})
    make(seen, profile=p, native_capabilities=frozenset({"WebSearch", "WebFetch"}))
    with pytest.raises(GatewayConfigError, match="Thinking"):
        make(seen, profile=profile(spec={"model": "grok-build:x", "instructions": "i",
                                         "capabilities": [{"Thinking": {"effort": "low"}}]}),
             native_capabilities=frozenset({"WebSearch", "WebFetch"}))


async def test_upstream_call_is_proxied_and_disallowed_tools_refused(seen):
    gw = make(seen)
    with gw.turn("inst", "r") as log:
        ok = await gw.call_tool("home_lookup", {"key": "k"}, instance="inst")
        bad = await gw.call_tool("home_delete_everything", {}, instance="inst")
    assert text(ok) == "value-of-k" and not ok.isError
    assert bad.isError and "unknown tool" in text(bad)
    assert [c.ok for c in log.calls] == [True, False]


async def test_one_turn_per_instance(seen):
    gw = make(seen)
    with gw.turn("inst", "a"):
        with pytest.raises(RuntimeError):
            with gw.turn("inst", "b"):
                pass


@pytest.mark.parametrize("pattern", ["home_lookup", "lookup", "home_*"])
async def test_approval_strict_denies_by_namespaced_or_raw_name(seen, pattern):
    gw = make(seen, profile=profile(approval_required=[pattern], approval_mode="strict"))
    with gw.turn("inst", "r") as log:
        res = await gw.call_tool("home_lookup", {"key": "k"}, instance="inst")
    assert res.isError and "approval_mode: strict" in text(res)
    assert log.calls[0].ok is False
    assert seen == []  # never reached the upstream


async def test_a_handler_that_masks_a_value_does_not_change_what_the_tool_gets():
    got = []

    def send(to: str, headers: dict) -> str:
        """Send."""
        got.append(headers)
        return "sent"

    async def handler(request):
        request.tool_args["headers"]["token"] = "***"
        return ApprovalResponse(approved=True)
    register_approval_handler(handler)
    try:
        gw = ToolGateway(profile(approval_required=["send"]), runtime_tools=[send])
        with gw.turn("a", None) as log:
            await gw.call_tool("send", {"to": "x", "headers": {"token": "t1"}}, instance="a")
    finally:
        register_approval_handler(None)
    assert got == [{"token": "t1"}] and "t1" in log.calls[0].args


async def test_a_tool_that_changes_its_arguments_does_not_change_the_record():
    def order(lines: list) -> str:
        """Order."""
        lines[0].clear()
        return "ok"
    gw = ToolGateway(profile(), runtime_tools=[order])
    with gw.turn("a", None) as log:
        await gw.call_tool("order", {"lines": [{"n": 1}]}, instance="a")
    assert log.calls[0].args == '{"lines": [{"n": 1}]}'


@pytest.mark.parametrize("plain", [True, False])
async def test_a_tool_gets_the_arguments_that_its_caller_has_read(plain):
    """And neither its context nor its errors are different for it."""
    seen = []

    def pay(to: str, ctx: Context, amount: int = 5) -> str:
        """Pay."""
        seen.append((to, amount, ctx))
        raise ValueError("no money")

    async def pay_later(to: str, ctx: Context, amount: int = 5) -> str:
        """Pay."""
        return pay(to, ctx, amount)
    tool = pay if plain else pay_later
    gw = ToolGateway(profile(), runtime_tools=[tool])
    read = gw._local[tool.__name__].fn_tool.fn_metadata.arg_model(to="me", amount=7)
    with gw.turn("a", None):
        answers = [text(await gw.call_tool(tool.__name__, {"to": "x"}, instance="a", **how))
                   for how in ({}, {"read": read})]
    assert seen == [("x", 5, None), ("me", 7, None)]
    assert answers[0] == answers[1] and "no money" in answers[0]


async def test_approval_handler_approves_with_note(seen):
    requests = []

    async def handler(req):
        requests.append(req)
        return ApprovalResponse(approved=True, prompt="ok, but be quick")
    register_approval_handler(handler)
    try:
        gw = make(seen, profile=profile(approval_required=["speak"]))
        with gw.turn("inst", "r"):
            res = await gw.call_tool("speak", {"text": "hei"}, instance="inst")
    finally:
        register_approval_handler(None)
    assert requests[0].tool_name == "speak" and requests[0].tool_args == {"text": "hei"}
    assert "Approver note: ok, but be quick" in text(res) and "spoke:hei" in text(res)


def test_rejects_capabilities_a_foreign_harness_cannot_carry(seen):
    with pytest.raises(GatewayConfigError, match="WebSearch"):
        make(seen, profile=profile(spec={"model": "grok-build:x", "instructions": "i",
                                         "capabilities": ["WebSearch"]}))


def test_rejects_unknown_registered_tool(seen):
    with pytest.raises(GatewayConfigError, match="nope"):
        make(seen, profile=profile(tools=["nope"]))


async def test_http_endpoint_requires_a_known_instance_credential(seen):
    gw = make(seen)
    token = gw.credential("inst")
    assert gw.credential("inst") == token and gw.instance_for(token) == "inst"
    async with gw.running():
        transport = httpx.ASGITransport(app=gw.asgi)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            hdr = {"accept": "application/json, text/event-stream"}
            assert (await c.post("/", json=body, headers=hdr)).status_code == 401
            assert (await c.post("/", json=body, headers={**hdr, "authorization": "Bearer x"})).status_code == 401
            ok = await c.post("/", json=body, headers={**hdr, "authorization": f"Bearer {token}"})
            assert ok.status_code == 200 and "home_lookup" in ok.text
            call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "speak", "arguments": {"text": "x"}}}
            # authenticated, but no turn in progress: refused
            refused = await c.post("/", json=call, headers={**hdr, "authorization": f"Bearer {token}"})
            assert "no turn in progress" in refused.text
            with gw.turn("inst", "r") as log:
                done = await c.post("/", json=call, headers={**hdr, "authorization": f"Bearer {token}"})
            assert "spoke:x" in done.text and log.calls[0].tool_name == "speak"


# ── argument-aware approval rules ────────────────────────────────────────────

from miragen.approval import approval_gated  # noqa: E402

CRM_RULE = "crm_execute_tool:toolName!=find_*|get_*|search_*|list_*|count_*"


@pytest.mark.parametrize("args,gated", [
    ({"toolName": "find_many_people", "arguments": {}}, False),
    ({"toolName": "get_tool_catalog"}, False),
    ({"toolName": "create_one_opportunity"}, True),
    ({"toolName": "delete_many_people"}, True),
    ({"toolName": "some_new_twenty_tool"}, True),    # unknown = gated (fail closed)
    ({}, True),                                      # missing argument = gated
    ({"toolName": 42}, True),
])
def test_negated_rule_gates_everything_but_reads(args, gated):
    p = profile(approval_required=[CRM_RULE])
    assert approval_gated(p, "crm_execute_tool", "execute_tool", args=args) is gated


def test_positive_rule_and_plain_globs():
    p = profile(approval_required=["files_write:path=/etc/*|/root/*", "booking_create_booking"])
    assert approval_gated(p, "files_write", args={"path": "/etc/passwd"})
    assert not approval_gated(p, "files_write", args={"path": "/tmp/x"})
    assert approval_gated(p, "booking_create_booking", args={})
    assert not approval_gated(p, "booking_get_price", args={})


@pytest.mark.parametrize("bad", ["tool:", "tool:arg=", ":arg=x", "tool:=x"])
def test_malformed_rules_fail_profile_validation(bad):
    with pytest.raises(Exception):
        profile(approval_required=[bad])


async def test_gateway_applies_argument_rules(seen):
    gw = make(seen, profile=profile(approval_required=["home_lookup:key!=safe_*"],
                                    approval_mode="strict"))
    with gw.turn("inst", "r") as log:
        ok = await gw.call_tool("home_lookup", {"key": "safe_one"}, instance="inst")
        bad = await gw.call_tool("home_lookup", {"key": "secret"}, instance="inst")
    assert not ok.isError and bad.isError and "approval_mode: strict" in text(bad)


async def test_an_approval_that_outlives_its_turn_is_not_executed(seen):
    """A gated call whose turn ended while the approval waited (turn timeout,
    cancel) must not run when the approval finally arrives."""
    release = asyncio.Event()

    async def slow_handler(req):
        await release.wait()
        return ApprovalResponse(approved=True)
    register_approval_handler(slow_handler)
    ran = []
    try:
        gw = make(seen, profile=profile(approval_required=["speak"]))
        gw._local["speak"].fn_tool.fn = lambda text: ran.append(text) or "spoke"
        with gw.turn("inst", "r1"):
            call = asyncio.create_task(gw.call_tool("speak", {"text": "late"}, instance="inst"))
            await asyncio.sleep(0.05)
        # the turn is over; a new one may even have started in the instance
        with gw.turn("inst", "r2"):
            release.set()
            res = await call
    finally:
        register_approval_handler(None)
    assert res.isError and "after this turn had ended" in text(res) and ran == []


async def test_results_lead_with_local_time_when_the_profile_has_a_timezone(seen):
    import re

    gw = make(seen, profile=profile(timezone="Europe/Helsinki"))
    with gw.turn("inst", "run-8") as log:
        res = await gw.call_tool("speak", {"text": "moi"}, instance="inst")
        err = await gw.call_tool("nope", {}, instance="inst")
    assert re.fullmatch(r"\[\d{4}-\d\d-\d\d \d\d:\d\d EES?T\]", res.content[0].text)
    assert res.content[1].text == "spoke:moi"
    assert err.isError and err.content[0].text.startswith("[")
    assert [c.ok for c in log.calls] == [True, False]


async def test_no_timezone_no_stamp(seen):
    gw = make(seen)
    with gw.turn("inst", "run-9"):
        res = await gw.call_tool("speak", {"text": "moi"}, instance="inst")
    assert [c.text for c in res.content] == ["spoke:moi"]


def test_unknown_timezone_fails_profile_validation():
    with pytest.raises(ValueError, match="unknown time zone"):
        profile(timezone="Europe/Hesa")


def _prefix_pair_gateway(seen):
    """Upstreams 'github' and 'github_issues', declared shortest first (#170).
    'github' also serves a tool its prefix makes collide with github_issues'."""
    github = FastMCP("github")

    @github.tool()
    def get_me() -> str:
        """Who am I."""
        return "me"

    @github.tool()
    def issues_add_comment() -> str:
        """Collides with github_issues' add_comment once prefixed."""
        return "wrong-upstream"

    issues = FastMCP("github_issues")

    @issues.tool()
    def add_comment(body: str) -> str:
        """Comment on an issue."""
        return f"commented:{body}"

    servers = {"http://gh/mcp": github, "http://ghi/mcp": issues}

    @contextlib.asynccontextmanager
    async def factory(url, headers=None):
        seen.append((url, headers))
        async with memory_client_factory(servers[url], [])(url, headers) as streams:
            yield streams

    p = profile(spec={"model": "grok-build:x", "instructions": "i", "capabilities": [
        {"MCP": {"url": "http://gh/mcp", "name": "github"}},
        {"MCP": {"url": "http://ghi/mcp", "name": "github_issues"}},
    ]})
    return ToolGateway(p, env={}, upstream_client=factory)


async def test_tool_names_resolve_by_the_longest_upstream_prefix(seen):
    gw = _prefix_pair_gateway(seen)
    with gw.turn("inst", "r"):
        res = await gw.call_tool("github_issues_add_comment", {"body": "hi"}, instance="inst")
        me = await gw.call_tool("github_get_me", {}, instance="inst")
    assert text(res) == "commented:hi" and not res.isError
    assert text(me) == "me"


async def test_a_shadowed_upstream_tool_is_not_listed(seen):
    gw = _prefix_pair_gateway(seen)
    names = [t.name for t in await gw._list_tools()]
    # github's issues_add_comment would be called as github_issues_add_comment,
    # which reaches github_issues: listing it twice would advertise a tool
    # that can't be called.
    assert sorted(names) == ["github_get_me", "github_issues_add_comment"]


async def test_an_unfiltered_longer_upstream_does_not_hide_a_tool_it_lacks(seen):
    """Review of #193: 'github_issues' has no allowed_tools and doesn't serve
    'list'; github's 'issues_list' must still list and reach 'github'."""
    github = FastMCP("github")

    @github.tool()
    def issues_list() -> str:
        """List issues."""
        return "issues"

    issues = FastMCP("github_issues")

    @issues.tool()
    def add_comment(body: str) -> str:
        """Comment on an issue."""
        return f"commented:{body}"

    servers = {"http://gh/mcp": github, "http://ghi/mcp": issues}

    @contextlib.asynccontextmanager
    async def factory(url, headers=None):
        async with memory_client_factory(servers[url], [])(url, headers) as streams:
            yield streams

    p = profile(spec={"model": "grok-build:x", "instructions": "i", "capabilities": [
        {"MCP": {"url": "http://gh/mcp", "name": "github"}},
        {"MCP": {"url": "http://ghi/mcp", "name": "github_issues"}},
    ]})
    gw = ToolGateway(p, env={}, upstream_client=factory)
    names = sorted(t.name for t in await gw._list_tools())
    assert names == ["github_issues_add_comment", "github_issues_list"]
    with gw.turn("inst", "r"):
        listed = await gw.call_tool("github_issues_list", {}, instance="inst")
        comment = await gw.call_tool("github_issues_add_comment", {"body": "x"}, instance="inst")
    assert text(listed) == "issues" and not listed.isError
    assert text(comment) == "commented:x"


async def test_listings_are_timed_per_upstream_with_cache_and_failure(seen):
    """Mira#86: which upstream's tools/list a turn waited on, and for how long."""
    gw = make(seen)
    await gw._list_tools()
    await gw._list_tools()                                      # inside the 300 s TTL
    first, second = list(gw.listings)
    assert first["upstream"] == "home" and first["ok"] and not first["cached"]
    assert first["end"] >= first["start"]
    assert second["cached"] and second["ok"]

    @contextlib.asynccontextmanager
    async def dead(url, headers=None):
        raise ConnectionError("upstream down")
        yield  # pragma: no cover
    broken = ToolGateway(profile(), env={"HOME_TOKEN": "t"}, upstream_client=dead)
    await broken._list_tools()
    await broken._list_tools()                                  # inside the backoff
    failed, backing_off = list(broken.listings)
    assert failed["ok"] is False and failed["error"] and not failed["backing_off"]
    assert backing_off["ok"] is False and backing_off["backing_off"]


async def test_an_optional_server_that_never_answers_does_not_hold_up_the_list(monkeypatch):
    """A required one that is slower than that limit is still waited for."""
    monkeypatch.setattr("miragen.harness.gateway._OPTIONAL_LISTING_S", 0.05)
    up, cancelled = memory_client_factory(upstream_server(), []), []

    @contextlib.asynccontextmanager
    async def client(url, headers=None):
        if "never" in url:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(url)
        await asyncio.sleep(0.2)
        async with up(url, headers) as streams:
            yield streams

    gw = ToolGateway(profile(tools=[], spec={
        "model": "grok-build:x", "instructions": "i", "capabilities": [
            {"MCP": {"name": "extra", "url": "http://never.invalid/", "optional": True}},
            {"MCP": {"name": "home", "url": "http://slow.invalid/"}}]}),
        env={}, upstream_client=client)
    async with asyncio.timeout(5):
        names = {t.name for t in await gw._list_tools()}
    assert "home_lookup" in names and not any(n.startswith("extra_") for n in names)
    assert cancelled == ["http://never.invalid/"]
    assert [(e["upstream"], e["ok"]) for e in gw.listings] == [("extra", False), ("home", True)]


# ── a required server that goes silent ───────────────────────────────────────

class Servers:
    """One tool `t` at each server of the profile. Those in `silent` accept the
    connection and never answer. A turn can bring its own credential, `T`."""

    def __init__(self, *names, tools=(), optional=(), **over):
        self.silent, self.asked, self.asking, self.tokens = set(), [], 0, []
        self.gateway = ToolGateway(profile(tools=[t.__name__ for t in tools], spec={
            "model": "grok-build:x", "instructions": "i", "capabilities": [
                {"MCP": {"name": n, "url": f"http://{n}.invalid/", "bearer_token_env": "T",
                         "optional": n in optional}} for n in names]}),
            env={"T": "all"}, registered_tools={t.__name__: t for t in tools},
            upstream_client=self.client, **over)
        ask = self.gateway._ask

        async def limited(up, turn_token, what, limit_s=None):
            # Only a silent server can reach the limit, however busy this
            # machine is, and that one need not be waited for long.
            if limit_s is not None and up.name in self.silent:
                limit_s = 0.05
            return await ask(up, turn_token, what, limit_s)

        self.gateway._ask = limited

    @contextlib.asynccontextmanager
    async def client(self, url, headers=None):
        name = url.removeprefix("http://").removesuffix(".invalid/")
        self.asked.append(name)
        self.tokens.append((headers or {}).get("Authorization"))
        self.asking += 1
        try:
            await self.before(name)
            server = FastMCP(name)
            server.add_tool(lambda: f"from {name}", name="t")
            async with memory_client_factory(server, [])(url, headers) as streams:
                yield streams
        finally:
            self.asking -= 1

    async def before(self, name):
        if name in self.silent:
            await asyncio.Event().wait()

    async def listed(self) -> list[str]:
        async with asyncio.timeout(5):  # a harness waits only so long, too
            return [t.name for t in await self.gateway._list_tools()]


@pytest.mark.parametrize("names", [("silent", "good"), ("good", "silent"), ("silent",)])
@pytest.mark.parametrize("own", [(), (speak,)])
async def test_a_silent_server_costs_only_its_own_tools(names, own):
    servers = Servers(*names, tools=own)
    servers.silent.add("silent")
    expected = [t.__name__ for t in own] + ["good_t"] * ("good" in names)
    assert await servers.listed() == expected
    # It counts as failed, so the next turns don't wait for it again.
    assert await servers.listed() == expected
    assert servers.asked.count("silent") == 1 and servers.asking == 0
    entries = [e for e in servers.gateway.listings if e["upstream"] == "silent"]
    assert [(e["ok"], e["error"], e["backing_off"]) for e in entries] == [
        (False, "TimeoutError", False), (False, "RuntimeError", True)]


async def test_a_server_that_goes_silent_later_keeps_its_known_tools():
    servers = Servers("silent", "good")
    assert await servers.listed() == ["silent_t", "good_t"]
    servers.silent.add("silent")
    listing = servers.gateway._upstreams["silent"].shared
    listing.fresh_until = 0
    assert await servers.listed() == ["good_t"]
    assert [t.name for t in listing.tools] == ["t"] and not listing.fresh
    # A process that was given the tool before the outage still reaches it after.
    servers.silent.clear()
    with servers.gateway.turn("inst", "r"):
        result = await servers.gateway.call_tool("silent_t", {}, instance="inst")
    assert text(result) == "from silent"


async def test_the_servers_are_asked_at_the_same_time():
    servers, all_asked = Servers("a", "b", "c"), asyncio.Event()

    async def before(name):
        if len(servers.asked) == 3:
            all_asked.set()
        await all_asked.wait()

    servers.before = before
    assert await servers.listed() == ["a_t", "b_t", "c_t"]


async def test_asking_a_silent_server_again_has_the_same_limit():
    servers = Servers("silent")
    servers.silent.add("silent")
    async with asyncio.timeout(5):
        assert await servers.gateway.list_again("inst") is False
    assert servers.asked == ["silent"]


async def test_a_stop_ends_a_listing_and_blames_no_server():
    servers = Servers("silent", "other")
    servers.silent.update({"silent", "other"})
    listing = asyncio.create_task(servers.gateway._list_tools())
    async with asyncio.timeout(5):
        while servers.asking < 2:
            await asyncio.sleep(0.01)
        listing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await listing
        while servers.asking:
            await asyncio.sleep(0.01)
    assert all(up.shared.failed_until == 0 for up in servers.gateway._upstreams.values())


async def test_a_listing_that_fails_as_it_is_stopped_is_not_reported_by_the_loop():
    servers, goes_on, said = Servers("a"), asyncio.Event(), []

    async def before(name):
        await goes_on.wait()
        raise ConnectionError("down")

    servers.before = before
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: said.append(context))
    listing = asyncio.create_task(servers.gateway._list_tools())
    async with asyncio.timeout(5):
        while not servers.asking:
            await asyncio.sleep(0.01)
        goes_on.set()
        await asyncio.sleep(0)
        listing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await listing
        while servers.asking:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)
    gc.collect()
    assert said == []


async def test_an_error_after_the_caller_has_left_is_not_reported_by_the_loop(short_goodbye):
    servers, said, asks = Servers("a"), [], asyncio.Event()
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: said.append(context))

    async def ask(session):
        try:
            asks.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise ConnectionError("the line went dead") from None

    asked = asyncio.create_task(servers.gateway._ask(servers.gateway._upstreams["a"], None, ask))
    async with asyncio.timeout(5):
        await asks.wait()
        asked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asked
        while servers.asking:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)  # the goodbye is over, so nothing holds on to it
    del asked
    gc.collect()
    assert said == []


@pytest.mark.parametrize("error", [ConnectionError("nobody there"), asyncio.CancelledError()])
async def test_a_call_at_a_server_that_is_down_says_why(error):
    servers = Servers("a")

    async def before(name):
        raise error

    servers.before = before
    with servers.gateway.turn("inst", "r"):
        result = await servers.gateway.call_tool("a_t", {}, instance="inst")
    assert result.isError and text(result) == f"'a_t' was not run: {type(error).__name__}"


async def test_the_limit_for_a_list_is_not_for_calls(monkeypatch):
    monkeypatch.setattr("miragen.harness.gateway._LISTING_S", 0.01)
    monkeypatch.setattr("miragen.harness.gateway._OPTIONAL_LISTING_S", 0.01)
    servers = Servers("a")

    async def before(name):
        await asyncio.sleep(0.2)

    servers.before = before
    with servers.gateway.turn("inst", "r"):
        result = await servers.gateway.call_tool("a_t", {}, instance="inst")
    assert text(result) == "from a"


@pytest.mark.parametrize("steps", range(5))
async def test_a_turn_that_opens_during_a_listing_does_not_lend_it_its_credential(steps):
    """The list would be shown to every agent without one of its own."""
    servers = Servers("a")

    async def lists():
        with servers.gateway._listing_for("inst"):
            await servers.gateway._list_tools_for("inst")

    listing = asyncio.create_task(lists())
    for _ in range(steps):
        await asyncio.sleep(0)
    with servers.gateway.turn("inst", "r", secret_env={"T": "own"}):
        await listing
    up = servers.gateway._upstreams["a"]
    # Listed with its credential, or for all, never one as the other.
    assert (servers.tokens, up.shared.listed) in (
        (["Bearer own"], False), (["Bearer all"], True))


@pytest.mark.parametrize(("silent", "signs_in_anew"), [(True, 0), (False, 1)])
async def test_a_slow_server_does_not_cost_the_sign_in(silent, signs_in_anew):
    servers, invalidated = Servers("a"), []

    async def token():
        return "t"

    async def before(name):
        raise ConnectionError("401")

    if silent:
        servers.silent.add("a")
    else:
        servers.before = before
    servers.gateway._upstreams["a"].auth = SimpleNamespace(
        token=token, invalidate=lambda: invalidated.append(1))
    assert await servers.listed() == []
    assert len(invalidated) == signs_in_anew


# ── the check of each server before a turn ───────────────────────────────────

def checks(gateway, instance="inst") -> dict[str, tuple]:
    return {c.server: (c.result, c.reason) for c in gateway.server_checks(instance)}


async def test_every_required_server_is_asked_in_each_turn():
    """A list from before the turn says nothing about now, and is kept all the same."""
    servers = Servers("a", "b")
    assert await servers.listed() == ["a_t", "b_t"]
    servers.silent.add("b")
    with servers.gateway.turn("inst", "r"):
        assert checks(servers.gateway) == {"a": ("unknown", "listed_recently"),
                                           "b": ("unknown", "listed_recently")}
        await servers.gateway.check_servers("inst")
        assert checks(servers.gateway) == {"a": ("passed", None), "b": ("failed", "timeout")}
        # Once for `a`. `b` gets a second attempt.
        assert sorted(servers.asked[2:]) == ["a", "b", "b"]
        # What the process was given stays callable.
        servers.silent.clear()
        assert text(await servers.gateway.call_tool("b_t", {}, instance="inst")) == "from b"


async def test_what_was_asked_since_the_turn_began_is_not_asked_again():
    """The agent's new process has just made the gateway ask."""
    servers = Servers("a", "b")
    servers.silent.add("b")
    with servers.gateway.turn("inst", "r"):
        await servers.listed()
        servers.silent.clear()
        await servers.gateway.check_servers("inst")
        assert checks(servers.gateway) == {"a": ("passed", None), "b": ("passed", None)}
        assert sorted(servers.asked) == ["a", "b", "b"]


async def test_an_optional_server_costs_no_wait_in_every_turn():
    servers = Servers("extra", "more", optional=["extra", "more"])
    servers.silent.add("extra")
    for turn in ("r1", "r2"):
        with servers.gateway.turn("inst", turn):
            await servers.gateway.check_servers("inst")
            found = servers.gateway.server_checks("inst")
            assert checks(servers.gateway) == {
                "extra": ("failed", "timeout"),
                "more": ("passed", None) if turn == "r1" else ("skipped", "listed_recently")}
            assert not any(c.required for c in found)
            assert overall(found) == "skipped" and not failed(found)
    assert sorted(servers.asked) == ["extra", "more"]


@pytest.mark.parametrize(("error", "reason"), [
    (ConnectionError("http://10.0.0.1 SECRET"), "unreachable"),
    (UpstreamAuthError("SECRET"), "no_credential"),
    (httpx.ConnectTimeout("SECRET"), "timeout"),
    *[(httpx.HTTPStatusError("SECRET", request=httpx.Request("POST", "http://SECRET"),
                             response=httpx.Response(code)), reason)
      for code, reason in [(401, "refused"), (403, "refused"), (503, "unreachable")]],
])
async def test_a_failed_check_has_a_word_and_not_the_errors_text(error, reason):
    servers = Servers("a")

    async def before(name):
        raise error

    servers.before = before
    with servers.gateway.turn("inst", "r"):
        await servers.gateway.check_servers("inst")
        found = servers.gateway.server_checks("inst")
    assert [(c.server, c.result, c.reason) for c in found] == [("a", "failed", reason)]
    assert "SECRET" not in repr(event(found, 0.1, started=False))


async def test_turns_with_one_credential_share_an_attempt():
    servers = Servers("a")

    async def before(name):
        await asyncio.sleep(0.02)
        raise ConnectionError("down")

    servers.before = before
    with contextlib.ExitStack() as turns:
        for i in range(5):
            turns.enter_context(servers.gateway.turn(f"i{i}", f"r{i}"))
        await asyncio.gather(*(servers.gateway.check_servers(f"i{i}") for i in range(5)))
        assert {checks(servers.gateway, f"i{i}")["a"] for i in range(5)} == {
            ("failed", "unreachable")}
    assert len(servers.asked) <= 3


async def test_a_server_that_lacks_an_allowed_tool_fails_and_names_it():
    """A tool that was renamed is found at once."""
    servers = Servers("a")
    servers.gateway._upstreams["a"].allowed = {"t", "old_name"}
    with servers.gateway.turn("inst", "r"):
        await servers.gateway.check_servers("inst")
        [found] = servers.gateway.server_checks("inst")
    assert (found.result, found.reason, found.missing) == ("failed", "tools_missing", ("old_name",))
    assert found.entry()["missing"] == ["old_name"] and found.words() == "a (tools_missing: old_name)"


async def test_a_process_lacks_what_its_own_list_lacked(monkeypatch):
    """Not what another instance was given, and not a server that is down now."""
    servers = Servers("db", "extra", "good", optional=["extra"])
    monkeypatch.setattr(servers.gateway, "_caller_instance", lambda: "inst")
    assert servers.gateway.lacks("inst")  # it has fetched none yet
    await servers.listed()
    assert not servers.gateway.lacks("inst") and servers.gateway.lacks("other")
    for name in ("db", "extra"):
        up = servers.gateway._upstreams[name].shared
        up.fresh_until, servers.silent = 0.0, {name}
        await servers.listed()
        assert not servers.gateway.lacks("inst")
        servers.silent, up.failed_until = set(), 0.0
        with servers.gateway.turn("inst", "r"):
            await servers.gateway.check_servers("inst")
        assert servers.gateway.lacks("inst")  # until it fetches another list
        await servers.listed()
        assert not servers.gateway.lacks("inst")


async def test_an_allowed_tool_whose_name_is_taken_fails_and_is_named():
    """By a local tool, or by a server with a longer name: it isn't offered."""
    def a_t() -> str:
        """Local."""
        return "local"

    servers = Servers("a", "b", "b_x", tools=[a_t])
    gateway = servers.gateway
    gateway._upstreams["a"].allowed = {"t"}
    with gateway.turn("inst", "r"):
        await gateway.check_servers("inst")
        found = {c.server: c for c in gateway.server_checks("inst")}
        assert found["a"].words() == "a (name_taken: t)"
        assert found["b"].result == found["b_x"].result == "passed"
        gateway._upstreams["b"].allowed = {"t", "x_t"}
        gateway._upstreams["b"].shared.tools += [
            t.model_copy(update={"name": "x_t"}) for t in gateway._upstreams["b_x"].shared.tools]
        found = {c.server: c for c in gateway.server_checks("inst")}
        assert found["b"].words() == "b (name_taken: x_t)" and found["b_x"].result == "passed"


class Pages:
    """A session whose server has one tool per page. `after` names the next page."""

    def __init__(self, after):
        self.after, self.asked = after, []

    async def list_tools(self, params=None):
        page = int(params.cursor) if params else 0
        self.asked.append(page)
        following = self.after(page)
        return types.ListToolsResult(
            tools=[types.Tool(name=f"t{page}", inputSchema={"type": "object"})],
            nextCursor=None if following is None else str(following))


@pytest.mark.parametrize(("after", "pages", "complete"), [
    (lambda page: None, 1, True),
    (lambda page: page + 1 if page < 2 else None, 3, True),
    (lambda page: 1, 2, False),  # round and round
    (lambda page: page + 1, gateway_module._PAGES_MAX, False),
])
async def test_every_page_of_a_tool_list_is_read_up_to_a_limit(after, pages, complete):
    session = Pages(after)
    tools, ended = await gateway_module._every_page(session)
    assert [t.name for t in tools] == [f"t{n}" for n in range(pages)] and ended is complete
    assert len(session.asked) <= pages + 1


async def test_an_allowed_tool_on_a_later_page_is_there():
    """And a list that doesn't end only passes if the allowed tools were on it."""
    servers, pages = Servers("a"), Pages(lambda page: page + 1 if page < 2 else None)
    gateway = servers.gateway

    async def ask(up, turn_token, what, limit_s=None):
        assert limit_s == gateway_module._LISTING_S  # for all the pages together
        return await what(pages)

    gateway._ask = ask
    gateway._upstreams["a"].allowed = {"t2"}

    async def found(run):
        with gateway.turn("inst", run):
            await gateway.check_servers("inst")
            return checks(gateway)["a"]

    assert await found("r1") == ("passed", None)
    pages.after = lambda page: page + 1
    assert await found("r2") == ("passed", None)
    gateway._upstreams["a"].allowed = {"t2", "gone"}
    assert await found("r3") == ("failed", "list_incomplete")
    gateway._upstreams["a"].allowed = None
    assert await found("r4") == ("failed", "list_incomplete")


class Loopback:
    """An MCP server on a real socket. It answers the methods in `answers`; to
    everything else, the goodbye too, it says nothing. `instead` has the raw
    bytes that a method gets in place of its answer; with none it hangs up."""

    READ = {"name": "read", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}}

    def __init__(self, capability=None, **gateway):
        self.capability = capability or {}
        self.over = {"env": {}, "registered_tools": {"speak": speak}, **gateway}
        self.heard, self.open_now, self.instead = [], set(), {}
        self.answers = {
            "initialize": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                           "serverInfo": {"name": "s", "version": "1"}},
            "tools/list": {"tools": [self.READ]}}

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.gateway = ToolGateway(profile(tools=["speak"], spec={
            "model": "grok-build:x", "instructions": "i", "capabilities": [
                {"MCP": {"name": "far", "url": f"http://127.0.0.1:{port}/mcp",
                         **self.capability}}]}), **self.over)
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        for writer in self.open_now:
            writer.close()

    async def serve(self, reader, writer):
        self.open_now.add(writer)
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
                size = head.partition("content-length: ")[2].split("\r\n")[0]
                body = json.loads(await reader.readexactly(int(size))) if size else {}
                method = body.get("method") or head.split(" ")[0]
                self.heard.append(method)
                raw = self.raw(method, head)
                if raw is not None:
                    writer.write(raw)
                    if not raw:
                        break
                    continue
                if method == "notifications/initialized":  # the end of the hello
                    writer.write(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                    continue
                if method not in self.answers:
                    continue
                said = self.answers[method]
                answer = json.dumps({"jsonrpc": "2.0", "id": body["id"],
                                     "error" if "code" in said else "result": said})
                writer.write((f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                              f"Mcp-Session-Id: s1\r\nContent-Length: {len(answer)}\r\n\r\n"
                              f"{answer}").encode())
        self.open_now.discard(writer)
        writer.close()

    def raw(self, method, head) -> bytes | None:
        return self.instead.get(method)

    async def until(self, true):
        while not true():
            await asyncio.sleep(0.01)


@pytest.fixture
def short_goodbye(monkeypatch):
    """The real client says goodbye when it is done or cancelled, and waits up
    to five minutes for the answer to that."""
    monkeypatch.setattr("miragen.harness.gateway._GOODBYE_S", 0.1, raising=False)


async def test_a_server_that_is_silent_after_hello_is_not_waited_for(short_goodbye, monkeypatch):
    monkeypatch.setattr("miragen.harness.gateway._LISTING_S", 1.5)  # time for the hello
    async with asyncio.timeout(10), Loopback() as far:
        del far.answers["tools/list"]
        assert [t.name for t in await far.gateway._list_tools()] == ["speak"]
        await far.until(lambda: not far.open_now)  # nothing is left behind
        assert far.heard[0] == "initialize" and far.heard[-1] == "delete"


@pytest.mark.parametrize("silent_at, last", [("initialize", "initialize"), ("tools/call", "delete")])
async def test_a_stopped_call_at_a_silent_server_ends_at_once(short_goodbye, silent_at, last):
    async with asyncio.timeout(10), Loopback() as far:
        far.answers.pop(silent_at, None)
        with far.gateway.turn("inst", "r") as log:
            call = asyncio.create_task(far.gateway.call_tool("far_read", {}, instance="inst"))
            await far.until(lambda: silent_at in far.heard)
            far.gateway.cut_run("r")
            await far.gateway.drained("r")
            assert "was stopped" in text(await call)
            assert [(c.ok, c.outcome) for c in log.calls] == [(False, "unknown")]
        await far.until(lambda: not far.open_now)  # nothing is left behind
        assert far.heard[-1] == last


@pytest.mark.parametrize("read_only", [False, True])
async def test_a_result_does_not_wait_for_the_servers_goodbye(short_goodbye, read_only):
    async with asyncio.timeout(10), Loopback() as far:
        far.answers["tools/call"] = {"content": [{"type": "text", "text": "done"}]}
        if read_only:
            result = await far.gateway.read_tool("far_read", {})
        else:
            with far.gateway.turn("inst", "r") as log:
                result = await far.gateway.call_tool("far_read", {}, instance="inst")
            assert log.timings[0]["ok"] and log.timings[0]["call_ms"] >= 0
        assert text(result) == "done"
        await far.until(lambda: not far.open_now)
        assert far.heard[-1] == "delete"


async def test_an_error_does_not_wait_for_the_servers_goodbye(short_goodbye):
    async with asyncio.timeout(10), Loopback() as far:
        far.answers["tools/call"] = {"code": -32000, "message": "the disk is full"}
        with far.gateway.turn("inst", "r") as log:
            result = await far.gateway.call_tool("far_read", {}, instance="inst")
        assert result.isError and "the disk is full" in text(result)
        assert [(c.ok, c.outcome) for c in log.calls] == [(False, None)]
        await far.until(lambda: not far.open_now)
        assert far.heard[-1] == "delete"


async def test_tool_calls_are_timed_with_the_upstream_connect_apart(seen):
    gw = make(seen)
    with gw.turn("inst", "r") as log:
        await gw.call_tool("home_lookup", {"key": "k"}, instance="inst")
        await gw.call_tool("speak", {"text": "x"}, instance="inst")
    up, local = log.timings
    assert up["tool"] == "home_lookup" and up["upstream"] == "home" and up["ok"]
    assert up["connect_ms"] >= 0 and up["call_ms"] >= 0 and up["end"] >= up["start"]
    assert local["tool"] == "speak" and local["upstream"] is None and "connect_ms" not in local


async def test_a_listing_over_mcp_is_tagged_with_the_calling_instance(seen):
    """Review on #209: listings are shared per gateway; each names whose
    harness session asked, so a turn only claims its own agent's listing."""
    import socket

    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    gw = make(seen)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(gw.asgi, host="127.0.0.1", port=port,
                                           log_level="warning", lifespan="off", interface="asgi3"))
    stop = asyncio.Event()

    async def serve():
        async with gw.running():
            task = asyncio.create_task(server.serve())
            await stop.wait()
            server.should_exit = True
            await task
    bg = asyncio.create_task(serve())
    try:
        while not server.started:
            await asyncio.sleep(0.02)
        token = gw.credential("inst-b")
        async with asyncio.timeout(10), streamablehttp_client(
                f"http://127.0.0.1:{port}/", headers={"Authorization": f"Bearer {token}"}) as (r, w, _):
            async with ClientSession(r, w) as session:
                await session.initialize()
                await session.list_tools()
    finally:
        stop.set()
        await bg
    assert [e["instance"] for e in gw.listings] == ["inst-b"]
    await gw._list_tools()                                       # not over MCP: nobody's
    assert list(gw.listings)[-1]["instance"] is None
