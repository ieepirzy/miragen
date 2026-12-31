"""What a CLI harness's turn had spent and done, when it ends with an error:
real subprocesses (scripted grok and codex), and a scripted SDK client for
Claude Code. tests/test_failed_run_record.py has the app's side of it."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress

import pytest

pytest.importorskip("grok_build_client")
sdk = pytest.importorskip("claude_agent_sdk")

from miragen.harness.claude_code import ClaudeCodeHarnessError
from miragen.harness.codex import CodexHarnessError
from miragen.harness.gateway import ToolGateway
from miragen.harness.grok import GrokHarnessError
from tests import test_claude_code_harness as claude
from tests import test_codex_harness as codex
from tests import test_grok_harness as grok

claude_env = claude.env
codex_env, codex_bin = codex.env, codex.codex_bin
grok_env, grok_bin, home = grok.env, grok.grok_bin, grok.home


async def fails(harness, turn, error, match):
    """What the harness says of the turn, which has to end with `error`."""
    with pytest.raises(error, match=match) as err:
        await harness.run(turn)
    return turn.partial.result, getattr(err.value, "exit_reason", None)


def calls(result) -> list[tuple]:
    return [(c.tool_name, c.ok, c.outcome) for c in result.tool_calls]


async def slow(text: str) -> str:
    """Say something, slowly."""
    await asyncio.sleep(600)


slow.__name__ = "speak"


# ── Claude Code ──────────────────────────────────────────────────────────

# What a helper asked for, once it is counted.
HELPER = {**claude._CALL_2, "output_tokens": 50}
ANSWERED = claude._CALL_1["input_tokens"] + 11447 + 16500


async def test_claude_error_result_keeps_its_usage(claude_env):
    """Also when it counts a request that never came through the stream."""
    def script(c, _prompt):
        yield claude._block("Working on it.", "msg_1", claude._CALL_1)
        end = claude.result(c.session_id, is_error=True, subtype="error_during_execution",
                            result_text="Claude usage limit reached")
        end.usage = claude._TOTAL
        yield end

    claude_env.script = script
    result, reason = await fails(claude_env.harness(), claude.turn("hi"),
                                 ClaudeCodeHarnessError, "usage limit")
    assert (result.usage.input_tokens, result.usage.output_tokens) == (4 + 18053 + 39394, 123)
    assert result.output == "Working on it." and reason is None


async def test_claude_error_result_without_a_total_keeps_the_answered_requests(claude_env):
    def script(c, _prompt):
        yield claude._block("Working on it.", "msg_1", claude._CALL_1)
        end = claude.result(c.session_id, is_error=True, result_text="API error")
        end.usage = {"input_tokens": 0, "output_tokens": 0}
        yield end

    claude_env.script = script
    result, _ = await fails(claude_env.harness(), claude.turn("hi"),
                            ClaudeCodeHarnessError, "API error")
    # Its output tokens are provisional in the stream: unknown, not 0.
    assert (result.usage.requests, result.usage.input_tokens, result.usage.output_tokens) == (
        1, ANSWERED, None)


async def test_claude_that_dies_keeps_the_answered_requests(claude_env):
    def script(_c, _prompt):
        yield claude._block("Working on it.", "msg_1", claude._CALL_1)
        yield claude._block("a helper's words", "msg_2", claude._CALL_2, parent="toolu_1")
        raise RuntimeError("the process is gone")

    claude_env.script = script
    result, reason = await fails(claude_env.harness(), claude.turn("hi"),
                                 ClaudeCodeHarnessError, "the process is gone")
    assert (result.usage.requests, result.usage.input_tokens, result.usage.output_tokens) == (
        2, ANSWERED + 2 + 1553 + 27947, None)
    assert result.output == "Working on it." and reason is None


@pytest.mark.parametrize("reports", [True, False])
async def test_claude_that_runs_out_of_time_keeps_what_it_did(claude_env, reports):
    """The interrupted turn's own result, when the CLI still gives one."""
    asked = []

    async def script(c, _prompt):
        asked.append(1)
        if len(asked) == 1:
            yield claude._block("Working on it.", "msg_1", claude._CALL_1)
            await asyncio.sleep(600)
        elif reports:
            yield claude._final(c.session_id, {**claude._CALL_1, "output_tokens": 77})

    claude_env.script = script
    result, reason = await fails(claude_env.harness(turn_timeout_s=0.3), claude.turn("hi"),
                                 ClaudeCodeHarnessError, "exceeded")
    assert reason == "timeout" and result.output == "Working on it."
    assert (result.usage.input_tokens, result.usage.output_tokens) == (
        ANSWERED, 77 if reports else None)
    assert bool(result.usage.calls) is reports  # the result adds up: its breakdown stays


@pytest.mark.parametrize("cut", ["it runs out of time", "a person stops it"])
async def test_claude_that_is_cut_keeps_what_it_says_after_the_interrupt(claude_env, cut):
    """The text still under way, and the result behind it, which has the real usage."""
    asked = []

    async def script(c, _prompt):
        asked.append(1)
        if len(asked) == 1:
            yield claude._block("Working on it.", "msg_1", claude._CALL_1)
            await asyncio.sleep(600)
        yield claude._block(" Looked at", "msg_2", claude._CALL_2)
        yield claude._block("a helper's words", "msg_3", claude._CALL_2, parent="toolu_1")
        yield claude._block(" two files.", "msg_2", claude._CALL_2)
        yield claude._final(c.session_id, claude._TOTAL,
                            claude.per_model(small=[claude._TOTAL, HELPER]))

    claude_env.script = script
    turn = claude.turn("hi")
    if cut == "it runs out of time":
        await fails(claude_env.harness(turn_timeout_s=0.3), turn, ClaudeCodeHarnessError, "exceeded")
    else:
        run = asyncio.create_task(claude_env.harness().run(turn))
        async with asyncio.timeout(10):
            while not asked:
                await asyncio.sleep(0.01)
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
    result = turn.partial.result
    assert result.output == "Working on it. Looked at two files."
    assert (result.usage.input_tokens, result.usage.output_tokens) == (
        4 + 18053 + 39394 + 2 + 1553 + 27947, 123 + 50)


async def test_claude_does_not_stream_what_it_says_after_the_interrupt(claude_env):
    """The stream has ended with the time limit. The run's record has it."""
    asked = []

    async def script(c, _prompt):
        asked.append(1)
        if len(asked) == 1:
            yield claude._block("Working on it.", "msg_1", claude._CALL_1)
            await asyncio.sleep(600)
        yield claude._block(" Looked at two files.", "msg_2", claude._CALL_2)
        yield claude._final(c.session_id, claude._TOTAL)

    claude_env.script = script
    turn, told = claude.turn("hi"), []
    with pytest.raises(ClaudeCodeHarnessError, match="exceeded"):
        async with claude_env.harness(turn_timeout_s=0.3).stream(turn) as stream:
            async for text in stream:
                told.append(text)
    assert told == ["Working on it."]
    assert turn.partial.result.output == "Working on it. Looked at two files."


@pytest.mark.parametrize("cut_in", ["its text", "a tool's input"])
async def test_claude_counts_the_request_that_was_cut(claude_env, cut_in):
    """As the CLI does it: its result has only the finished requests. The text
    of a cut answer comes after the interrupt, unless its block was complete."""
    asked = []
    second = claude._block("Here is the", "msg_2", claude._CALL_2)

    async def script(c, _prompt):
        asked.append(1)
        if len(asked) == 1:
            yield claude._block("Let me look.", "msg_1", claude._CALL_1)
            yield claude._tool_use("msg_1", claude._CALL_1)
            yield claude._block("a helper's words", "msg_3", claude._CALL_2, parent="toolu_1")
            if cut_in == "a tool's input":
                yield second
            await asyncio.sleep(600)
        if cut_in == "its text":
            yield second
        finished = {**claude._CALL_1, "output_tokens": 77}
        yield claude._final(c.session_id, finished, claude.per_model(small=[finished, HELPER]))

    claude_env.script = script
    result, _ = await fails(claude_env.harness(turn_timeout_s=0.3), claude.turn("hi"),
                            ClaudeCodeHarnessError, "exceeded")
    # The text after a tool call is a paragraph of its own.
    assert result.output == "Let me look.\n\nHere is the"
    usage = result.usage
    # Three requests: the cut one, the one before it and the helper's.
    assert usage.calls is None and (usage.requests, usage.input_tokens, usage.output_tokens) == (
        3, 4 + 18053 + 39394 + 2 + 1553 + 27947, 77 + 50)
    assert (usage.cached_input_tokens, usage.cache_write_tokens,
            usage.cache_write_1h_tokens) == (39394 + 27947, 18053 + 1553, 18053 + 1553)


async def test_claude_leaves_unreported_what_a_cut_turn_did_not_report(claude_env):
    async def script(c, _prompt):
        yield claude._block("Let me look.", "msg_1", {"input_tokens": 5})
        yield claude._block("Here is the", "msg_2", {"input_tokens": 8})
        if not c.prompts[1:]:
            c.prompts.append("asked once")
            await asyncio.sleep(600)
        yield claude._final(c.session_id, {"input_tokens": 5, "output_tokens": 7})

    claude_env.script = script
    result, _ = await fails(claude_env.harness(turn_timeout_s=0.3), claude.turn("hi"),
                            ClaudeCodeHarnessError, "exceeded")
    usage = result.usage
    assert (usage.requests, usage.input_tokens, usage.output_tokens) == (2, 13, 7)
    assert (usage.cached_input_tokens, usage.cache_write_tokens,
            usage.cache_write_1h_tokens) == (None, None, None)


# ── Codex ────────────────────────────────────────────────────────────────
async def test_codex_failed_turn_keeps_its_usage(codex_env):
    result, reason = await fails(codex_env.harness(), codex.turn("FAIL"),
                                 CodexHarnessError, "usage limit")
    assert (result.usage.requests, result.usage.input_tokens, result.usage.cached_input_tokens,
            result.usage.output_tokens) == (2, 900, 400, 20)
    assert result.output == "working on it" and reason is None


async def test_codex_that_dies_leaves_its_usage_unknown(codex_env):
    result, _ = await fails(codex_env.harness(), codex.turn("DIE"), CodexHarnessError, "")
    assert result.usage is None and result.output == "working on it"
    assert result.tool_calls == []


async def test_codex_that_runs_out_of_time_in_a_tool_says_so(codex_env, monkeypatch):
    monkeypatch.setattr(codex, "speak", slow)
    result, reason = await fails(codex_env.harness(turn_timeout_s=2),
                                 codex.turn('CALL speak {"text": "moi"}'),
                                 CodexHarnessError, "exceeded")
    assert reason == "timeout" and result.usage is None
    assert calls(result) == [("speak", False, "unknown")]


# ── Grok ─────────────────────────────────────────────────────────────────
async def test_grok_that_runs_out_of_time_keeps_what_it_did(grok_env):
    result, reason = await fails(
        grok_env.harness(turn_timeout_s=3),
        grok.turn('SAY Looking.\nROUND\nCALL speak {"text": "moi"}\nROUND\nSLEEP'),
        GrokHarnessError, "exceeded")
    assert reason == "timeout" and result.output.startswith("Looking.")
    assert calls(result) == [("speak", True, None)]
    assert (result.usage.requests, result.usage.output_tokens) == (2, 10)
    assert result.usage.input_tokens


async def test_grok_that_runs_out_of_time_in_a_tool_says_so(grok_env):
    grok_env.gateway = ToolGateway(grok.profile(), runtime_tools=[slow])
    harness = grok_env.harness(turn_timeout_s=3)

    # The fake would make the call over HTTP, to the fixture's own gateway.
    async def call():
        while "chat" not in harness.gateway._active:
            await asyncio.sleep(0.01)
        await harness.gateway.call_tool("speak", {"text": "moi"}, instance="chat")

    carried = asyncio.create_task(call())
    try:
        result, reason = await fails(harness, grok.turn("ROUND\nSLEEP"),
                                     GrokHarnessError, "exceeded")
    finally:
        carried.cancel()
    assert reason == "timeout" and calls(result) == [("speak", False, "unknown")]
    assert result.usage.requests == 1


async def test_grok_that_dies_in_a_turn_fails_it(grok_env):
    """Not a success with the text there was so far."""
    harness = grok_env.harness()
    result, _ = await fails(harness, grok.turn("SAY Looking.\nROUND\nSTDERR out of memory\nDIE"),
                            GrokHarnessError, r"^grok: ACP agent closed \(exit 4\); stderr: out of memory$")
    assert result.output == "Looking."
    assert (result.usage.requests, result.usage.output_tokens) == (1, 5)
    assert (await harness.run(grok.turn("hi", run_id="r2"))).output == "echo: hi\n"


async def test_grok_failed_turn_keeps_its_answered_requests(grok_env):
    result, reason = await fails(grok_env.harness(), grok.turn("SAY Looking.\nROUND\nFAIL"),
                                 GrokHarnessError, "Internal error")
    assert (result.usage.requests, result.usage.output_tokens) == (1, 5)
    assert result.output == "Looking." and reason is None


@pytest.mark.parametrize("total, expected", [
    ({"inputTokens": 1234, "outputTokens": 56}, (1234, 56)),
    ({"inputTokens": 0, "outputTokens": 0}, None),  # not reported: the answered requests
])
async def test_grok_refused_turn_keeps_the_usage_it_reports(grok_env, total, expected):
    (grok_env.home / "fake-end-usage.json").write_text(json.dumps(total))
    result, _ = await fails(grok_env.harness(), grok.turn("SAY I will not.\nREFUSE"),
                            GrokHarnessError, "refused")
    assert result.output == "I will not."
    tokens = (result.usage.input_tokens, result.usage.output_tokens)
    if expected is None:
        assert tokens[0] and tokens[1] == 5
    else:
        assert tokens == expected


async def test_grok_that_never_answered_leaves_it_unknown(grok_env):
    result, _ = await fails(grok_env.harness(), grok.turn("FAIL"), GrokHarnessError, "")
    assert result.usage is None and result.tool_calls == []


# ── the gateway ──────────────────────────────────────────────────────────
async def test_a_call_whose_carrier_is_gone_is_in_the_record():
    """The agent's process ended while its call was being served."""
    gateway = ToolGateway(grok.profile(), runtime_tools=[slow])
    with gateway.turn("chat", "r1") as log:
        carrier = asyncio.create_task(
            gateway.call_tool("speak", {"text": "moi"}, instance="chat"))
        while not any(call.running for call in gateway._in_flight):
            await asyncio.sleep(0)
        assert [(c.tool_name, c.outcome) for c in gateway.calls_so_far(log)] == [
            ("speak", "unknown")]
        carrier.cancel()
        with pytest.raises(asyncio.CancelledError):
            await carrier
        assert [(c.tool_name, c.ok, c.outcome) for c in log.calls] == [("speak", False, "unknown")]
        assert gateway.calls_so_far(log) == log.calls


@pytest.mark.parametrize("carrier_goes_too", [False, True])
async def test_a_stopped_runs_calls_are_not_recorded_twice(carrier_goes_too):
    gateway = ToolGateway(grok.profile(), runtime_tools=[slow])
    with gateway.turn("chat", "r1") as log:
        carrier = asyncio.create_task(
            gateway.call_tool("speak", {"text": "moi"}, instance="chat"))
        while not any(call.running for call in gateway._in_flight):
            await asyncio.sleep(0)
        gateway.cut_run("r1")
        assert len(gateway.calls_so_far(log)) == 1
        if carrier_goes_too:  # the stop ends the agent's process as well
            carrier.cancel()
        with suppress(asyncio.CancelledError):
            await carrier
        assert carrier.cancelled() is carrier_goes_too
        assert len(log.calls) == len(gateway.calls_so_far(log)) == 1
