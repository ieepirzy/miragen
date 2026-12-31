"""What a Claude Code turn used (issue #355): the main agent's requests, its
helpers' and the ones that compact the conversation, each counted once.

The shapes are those of CLI 2.1.316: a result's `usage` is the main agent's
alone, `model_usage` is everything and runs on from turn to turn. The last test
asks the real CLI."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import StreamingResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from miragen.harness.claude_code import (  # noqa: E402
    ClaudeCodeHarness, ClaudeCodeSettings, bundled_cli,
)
from miragen.harness.gateway import ToolGateway  # noqa: E402
from miragen.models import RunUsage, budget_tokens  # noqa: E402
from tests import claude_code_snapshot as snap  # noqa: E402
from tests import test_claude_code_harness as claude  # noqa: E402
from tests.test_claude_code_tool_server import served  # noqa: E402

env, per_model = claude.env, claude.per_model

# One request each, as the Messages API reports it. The digits say whose tokens
# a total is made of. With the cache: 1,110 and 22,200 in.
MAIN = {"input_tokens": 1000, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 10,
        "output_tokens": 7}
HELPER = {"input_tokens": 20000, "cache_read_input_tokens": 2000,
          "cache_creation_input_tokens": 200, "output_tokens": 50}
COMPACTING = {"input_tokens": 300000, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0, "output_tokens": 900}


def says(message_id: str, usage: dict, *, parent: str | None = None, model: str = "big"):
    """A streamed request: its output is still provisional."""
    return sdk.AssistantMessage(content=[sdk.TextBlock(text=message_id)], model=model,
                                usage={**usage, "output_tokens": 1}, message_id=message_id,
                                parent_tool_use_id=parent)


def helper_answer(usage: dict | None, model: str = "small"):
    """The result of an Agent call: with a usage once the helper is done,
    without one while it works in the background."""
    return sdk.UserMessage(
        content=[sdk.ToolResultBlock(tool_use_id="toolu_1", content="found it")],
        tool_use_result={"agentId": "a1", "resolvedModel": model, "usage": usage})


def ends(client, main: list[dict], counted: dict | None):
    return claude._final(client.session_id, {key: sum(r[key] for r in main) for key in MAIN},
                         counted)


def tokens(usage: RunUsage) -> tuple:
    return (usage.requests, usage.input_tokens, usage.cached_input_tokens,
            usage.cache_write_tokens, usage.output_tokens)


def turns(env, *scripts):
    """Each turn of the harness gets the next script."""
    left = list(scripts)
    env.script = lambda client, _prompt: left.pop(0)(client)


def with_a_helper(client) -> Iterator:
    """The main agent waits for a helper, which makes two requests."""
    yield says("m1", MAIN)
    yield says("h1", HELPER, parent="toolu_1", model="small")
    yield helper_answer(HELPER)
    yield says("m2", MAIN)
    yield ends(client, [MAIN] * 2, per_model(big=[MAIN] * 2, small=[HELPER] * 2))


async def test_a_helpers_requests_count_and_so_does_the_budget(env):
    turns(env, with_a_helper)
    usage = (await env.harness().run(claude.turn("hi"))).usage
    assert tokens(usage) == (4, 2 * 1110 + 2 * 22200, 4200, 420, 2 * 7 + 2 * 50)
    # Each at its own model's price: what the breakdown is for.
    assert [(c.model, c.input_tokens) for c in usage.calls] == [
        ("big", 1110), ("small", 22200), ("small", 22200), ("big", 1110)]
    main = RunUsage(requests=2, input_tokens=2220, cached_input_tokens=200, cache_write_tokens=20,
                    output_tokens=14)
    assert budget_tokens(usage, "claude-code:big") > budget_tokens(main, "claude-code:big") + 40000


async def test_a_turn_does_not_count_the_turns_before_it(env):
    def plain(client):
        yield says("m3", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN] * 3, small=[HELPER] * 2))

    turns(env, with_a_helper, plain)
    h = env.harness()
    await h.run(claude.turn("hi"))
    usage = (await h.run(claude.turn("again", run_id="r2"))).usage
    assert tokens(usage) == (1, 1110, 100, 10, 7) and len(usage.calls) == 1


async def test_a_helper_in_the_background_counts_once_when_it_goes_on(env):
    """One request before the turn's end, one after: the next turn has it."""
    def starts(client):
        yield says("m1", MAIN)
        yield helper_answer(None)
        yield says("h1", HELPER, parent="toolu_1", model="small")
        yield says("m2", MAIN)
        yield ends(client, [MAIN] * 2, per_model(big=[MAIN] * 2, small=[HELPER]))

    def goes_on(client):
        yield says("h2", HELPER, parent="toolu_1", model="small")
        yield says("m3", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN] * 3, small=[HELPER] * 2))

    turns(env, starts, goes_on)
    h = env.harness()
    first = (await h.run(claude.turn("hi"))).usage
    second = (await h.run(claude.turn("again", run_id="r2"))).usage
    assert tokens(first) == (3, 2 * 1110 + 22200, 2200, 220, 2 * 7 + 50)
    assert tokens(second) == (2, 1110 + 22200, 2100, 210, 7 + 50)


async def test_compacting_the_conversation_counts(env):
    """No message of the stream has it, so there is no breakdown."""
    def script(client):
        yield says("m1", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN, COMPACTING]))

    turns(env, script)
    usage = (await env.harness().run(claude.turn("hi"))).usage
    assert tokens(usage) == (1, 1110 + 300000, 100, 10, 7 + 900) and usage.calls is None


@pytest.mark.parametrize("counted", [None, {"big": {"inputTokens": 5}}],
                         ids=["not there", "not whole"])
async def test_without_a_count_what_a_helper_put_out_is_unknown(env, counted):
    """Its input is in the stream. The next turn has nothing to start from, so
    it is as careful, and the one after it counts again."""
    def one(client, count, n):
        yield says(f"m{n}", MAIN)
        yield says(f"h{n}", HELPER, parent=f"toolu_{n}", model="small")
        yield ends(client, [MAIN], count)

    turns(env, lambda c: one(c, counted, 1),
          lambda c: one(c, per_model(big=[MAIN] * 2, small=[HELPER] * 2), 2),
          lambda c: one(c, per_model(big=[MAIN] * 3, small=[HELPER] * 3), 3))
    h = env.harness()
    usages = [(await h.run(claude.turn("hi", run_id=f"r{n}"))).usage for n in range(3)]
    unknown, known = (2, 1110 + 22200, 2100, 210, None), (2, 1110 + 22200, 2100, 210, 57)
    assert [tokens(u) for u in usages] == [unknown, unknown, known]


async def test_a_turn_without_a_helper_needs_no_count(env):
    def script(client):
        yield says("m1", MAIN)
        yield ends(client, [MAIN], None)

    turns(env, script)
    assert tokens((await env.harness().run(claude.turn("hi"))).usage) == (1, 1110, 100, 10, 7)


# ── a process that resumes the session ──────────────────────────────────────

def cost_state(counted: dict) -> str:
    return json.dumps({"type": "cost-state", "sessionId": "s", "modelUsage": counted}) + "\n"


@pytest.mark.parametrize(("lines", "starts_from", "output"), [
    # The last one is what Claude Code starts from.
    ([cost_state(per_model(big=[MAIN])), cost_state(per_model(big=[MAIN] * 5))], [MAIN] * 5, 57),
    # A person's words are not a count, nor is half a line.
    ([cost_state(per_model(big=[MAIN] * 5)),
      json.dumps({"type": "user", "message": {"cost-state": 1, "modelUsage": {}}}) + "\n",
      '{"type":"cost-state","modelUs\n'], [MAIN] * 5, 57),
    ([], [], None),
], ids=["the last count", "other lines", "none"])
async def test_a_resumed_session_counts_from_where_claude_code_does(env, lines, starts_from, output):
    def first(client):
        yield says("m1", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN]))

    def second(client):
        yield says("m2", MAIN)
        yield says("h2", HELPER, parent="toolu_1", model="small")
        yield ends(client, [MAIN], per_model(big=[*starts_from, MAIN], small=[HELPER]))

    turns(env, first, second)
    h = env.harness()
    await h.run(claude.turn("hi"))
    session = h._session_file(claude.FakeClient.instances[0].session_id)
    await h._drop("chat")
    session.write_text("".join(lines))
    usage = (await h.run(claude.turn("again", run_id="r2"))).usage
    assert claude.FakeClient.instances[1].options.resume
    assert tokens(usage) == (2, 1110 + 22200, 2100, 210, output)


async def test_a_count_that_started_elsewhere_is_not_used(env):
    """Smaller than what the main agent alone used: it isn't this turn's."""
    def first(client):
        yield says("m1", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN] * 9))

    def second(client):
        yield says("m2", MAIN)
        yield ends(client, [MAIN], per_model(big=[MAIN]))

    turns(env, first, second)
    h = env.harness()
    await h.run(claude.turn("hi"))
    assert tokens((await h.run(claude.turn("again", run_id="r2"))).usage) == (1, 1110, 100, 10, 7)


# ── the real CLI ────────────────────────────────────────────────────────────

def _event(kind: str, **fields) -> str:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"


async def _messages(request: Request) -> StreamingResponse:
    """A model that sends a helper to look something up when asked to."""
    body = await request.json()
    said = [json.dumps(m["content"]) for m in body["messages"] if m["role"] == "user"]
    usage, block = MAIN, {"type": "text", "text": "done"}
    if "LOOK IT UP" in said[0]:
        usage = HELPER
        if len(said) == 1:
            block = {"type": "tool_use", "id": f"toolu_{len(body['messages'])}", "name": "Bash",
                     "input": {"command": "echo found", "description": "look"}}
    elif "ASK A HELPER" in said[-1]:
        block = {"type": "tool_use", "id": f"toolu_h{len(said)}", "name": "Agent", "input": {
            "description": "look", "prompt": "LOOK IT UP", "subagent_type": "general-purpose",
            "run_in_background": False}}
    request.app.state.asked.append(usage)
    text = block["type"] == "text"
    message = {"id": f"msg_{len(request.app.state.asked)}", "type": "message", "role": "assistant",
               "model": body["model"], "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {**usage, "output_tokens": 1}}
    return StreamingResponse(iter([
        _event("message_start", message=message),
        _event("content_block_start", index=0,
               content_block={**block, **({"text": ""} if text else {"input": {}})}),
        _event("content_block_delta", index=0, delta=(
            {"type": "text_delta", "text": block["text"]} if text else
            {"type": "input_json_delta", "partial_json": json.dumps(block["input"])})),
        _event("content_block_stop", index=0),
        _event("message_delta", usage={"output_tokens": usage["output_tokens"]},
               delta={"stop_reason": "end_turn" if text else "tool_use", "stop_sequence": None}),
        _event("message_stop"),
    ]), media_type="text/event-stream")


@pytest.mark.skipif(bundled_cli() is None, reason="no CLI bundled with claude-agent-sdk")
async def test_what_the_real_cli_counts(tmp_path, monkeypatch):
    """Against a stand-in for the Messages API on this machine: what the turns
    used together is what it was asked for, across a restart too."""
    api = Starlette(routes=[Route("/v1/messages", _messages, methods=["POST"])])
    api.state.asked = asked = []
    prof = snap.profile({}, harness={"posture": "engineer"})
    async with served(api) as url:
        cli = tmp_path / "claude"
        cli.write_text(f"""#!{sys.executable}
import os, sys
os.environ.update(ANTHROPIC_BASE_URL={url.split('/mcp')[0]!r}, ANTHROPIC_API_KEY="none",
                  HTTPS_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1", IS_SANDBOX="1")
os.execv({bundled_cli()!r}, [{bundled_cli()!r}, *sys.argv[1:]])
""")
        cli.chmod(0o700)
        h = ClaudeCodeHarness(prof, ToolGateway(prof), ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", cli_path=str(cli),
            gateway_url="http://127.0.0.1:1/mcp/gateway/"))
        used = []
        for n, prompt in enumerate(["hi", "ASK A HELPER", "RESTART", "ASK A HELPER", "bye"]):
            if prompt == "RESTART":
                await h._drop("chat")
                continue
            before = len(asked)
            usage = (await h.run(claude.turn(prompt, run_id=f"r{n}"))).usage
            want = asked[before:]
            used.append(len(want))
            assert (usage.input_tokens, usage.output_tokens) == (
                sum(r["input_tokens"] + r["cache_read_input_tokens"]
                    + r["cache_creation_input_tokens"] for r in want),
                sum(r["output_tokens"] for r in want))
            assert usage.requests == len(usage.calls) == len(want)
        await h.aclose()
    assert used == [1, 4, 4, 1]
