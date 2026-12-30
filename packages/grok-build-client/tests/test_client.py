"""Unit tests for grok-build-client (no live grok required)."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from grok_build_client import (
    AcpSession,
    build_headless_argv,
    normalize_acp_update,
    normalize_headless_event,
)


def test_normalize_headless_text_end_error():
    assert normalize_headless_event({"type": "text", "data": "hi"})[0]["type"] == "text"
    end = normalize_headless_event({
        "type": "end",
        "sessionId": "s",
        "usage": {"input_tokens": 1, "output_tokens": 2},
    })[0]
    assert end["type"] == "end" and end["sessionId"] == "s"
    assert normalize_headless_event({"type": "error", "message": "x"})[0]["message"] == "x"


def test_normalize_acp_message_chunk():
    events = normalize_acp_update({
        "update": {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": "hello"},
        }
    })
    assert events == [{"type": "text", "data": "hello", "raw": events[0]["raw"]}]


def test_build_headless_argv_resume_and_flags():
    argv = build_headless_argv(
        "grok", "do it", cwd="/ws", session_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        resume=False, always_approve=True, web_search=False,
    )
    assert "-s" in argv and "--always-approve" in argv and "--disable-web-search" in argv
    argv_r = build_headless_argv(
        "grok", "more", cwd="/ws", session_id="bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
        resume=True, always_approve=False, web_search=True,
    )
    assert "-r" in argv_r and "--always-approve" not in argv_r


def test_build_headless_argv_tool_surface_flags():
    argv = build_headless_argv(
        "grok", "go", cwd="/ws", always_approve=True,
        tools=["search_tool", "use_tool"],
        disallowed_tools=["Agent"],
        permission_mode="dontAsk",
        allow=["MCPTool(probe__get_magic_word)", "MCPTool(probe__ping)"],
        deny=["Bash", "Read"],
        max_turns=6,
    )
    # permission_mode replaces the always-approve shorthand, never both.
    assert "--always-approve" not in argv
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--tools") + 1] == "search_tool,use_tool"
    assert argv[argv.index("--disallowed-tools") + 1] == "Agent"
    allows = [argv[i + 1] for i, a in enumerate(argv) if a == "--allow"]
    denies = [argv[i + 1] for i, a in enumerate(argv) if a == "--deny"]
    assert allows == ["MCPTool(probe__get_magic_word)", "MCPTool(probe__ping)"]
    assert denies == ["Bash", "Read"]
    assert argv[argv.index("--max-turns") + 1] == "6"


def test_build_headless_argv_defaults_unchanged():
    argv = build_headless_argv("grok", "go", cwd="/ws")
    for flag in ("--tools", "--disallowed-tools", "--permission-mode", "--allow",
                 "--deny", "--max-turns"):
        assert flag not in argv
    assert "--always-approve" in argv


def test_build_headless_argv_refuses_ambiguous_tool_lists():
    import pytest

    with pytest.raises(ValueError):
        build_headless_argv("grok", "go", cwd="/ws", tools=[])
    with pytest.raises(ValueError):
        build_headless_argv("grok", "go", cwd="/ws", tools=["read_file,run_terminal_cmd"])
    with pytest.raises(TypeError):
        build_headless_argv("grok", "go", cwd="/ws", tools="search_tool")
    with pytest.raises(ValueError):
        build_headless_argv("grok", "go", cwd="/ws", max_turns=0)


async def test_headless_session_passes_flags_and_env_to_the_process(tmp_path):
    """The real spawn path: a fake `grok` records argv + env, emits an end."""
    import json
    import os
    import stat

    from grok_build_client import HeadlessSession

    record = tmp_path / "record.json"
    fake = tmp_path / "grok"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"json.dump({{'argv': sys.argv[1:], 'env': dict(os.environ)}}, open({str(record)!r}, 'w'))\n"
        "print(json.dumps({'type': 'end', 'sessionId': 's', 'usage': {}}))\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    session = HeadlessSession(
        prompt="go", cwd=str(tmp_path), grok_bin=str(fake), grok_home="/gh",
        env={"PATH": os.environ.get("PATH", ""), "ONLY": "1"},
        tools=["search_tool", "use_tool"], permission_mode="dontAsk",
        deny=["Bash"], max_turns=3,
    )
    events = [e async for e in session.run()]
    assert events[-1]["type"] == "end"
    seen = json.loads(record.read_text())
    assert seen["env"]["ONLY"] == "1" and seen["env"]["GROK_HOME"] == "/gh"
    assert seen["argv"][seen["argv"].index("--tools") + 1] == "search_tool,use_tool"
    assert "--always-approve" not in seen["argv"]
    assert seen["argv"][seen["argv"].index("--max-turns") + 1] == "3"


async def test_acp_agent_dying_before_initialize_reports_exit_and_stderr(tmp_path):
    """A `grok agent` that exits at startup: the error names the exit code and
    its last stderr lines (ANSI stripped), not just "ACP agent closed"."""
    import asyncio
    import os
    import stat

    import pytest

    from grok_build_client import AcpSession

    fake = tmp_path / "grok"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.write('booting\\n\\x1b[31mERROR\\x1b[0m config.toml: unknown field `x`\\n')\n"
        "sys.exit(3)\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    acp = AcpSession(grok_bin=str(fake), env={"PATH": os.environ.get("PATH", "")}, cwd=str(tmp_path))
    with pytest.raises(ConnectionError) as err:
        await asyncio.wait_for(acp.start(), timeout=10)
    await acp.close()
    assert str(err.value) == (
        "ACP agent closed (exit 3); stderr: booting | ERROR config.toml: unknown field `x`")
    assert acp.close_reason == str(err.value)


def _fake_grok(tmp_path, body: str):
    import stat

    fake = tmp_path / "grok"
    fake.write_text("#!/usr/bin/env python3\nimport os, sys, time\n" + body)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return str(fake)


# Dies with status 3. Its child holds stderr open, so finding out why takes a second.
_DIE = ("sys.stderr.write('no threads left\\n'); sys.stderr.flush()\n"
        "if os.fork() == 0:\n"
        "    os.close(0); os.close(1); time.sleep(5); os._exit(0)\n"
        "os._exit(3)\n")
_WHY = "ACP agent closed (exit 3); stderr: no threads left"


async def _started(tmp_path, body: str) -> AcpSession:
    """The session of a scripted agent, without the handshake."""
    acp = AcpSession(grok_bin=_fake_grok(tmp_path, body), cwd=str(tmp_path),
                     env={"PATH": os.environ.get("PATH", "")})

    async def no_handshake():
        pass

    acp._handshake = no_handshake
    await acp.start()
    return acp


async def _gone(acp: AcpSession, *, known: bool) -> None:
    """Wait until the agent has gone, and until it is `known` why."""
    async with asyncio.timeout(10):
        while not acp._writer.transport.is_closing():
            await asyncio.sleep(0.01)
        if known:
            await asyncio.wait({acp._reader_task})
        else:
            await asyncio.sleep(0.05)
            assert not acp._reader_task.done()


@pytest.mark.parametrize("known", [False, True], ids=["while it is found out", "already known"])
async def test_acp_request_to_an_agent_that_is_gone_says_why(tmp_path, known):
    """An agent can be gone before the request is written. The pipe then says
    "Connection lost", which must not take the place of the reason."""
    acp = await _started(tmp_path, _DIE)
    await _gone(acp, known=known)
    with pytest.raises(ConnectionError) as err:
        await asyncio.wait_for(acp.request("initialize"), timeout=10)
    assert str(err.value) == _WHY
    assert acp._pending == {}
    await acp.close()


@pytest.mark.parametrize("when", ["while it is found out", "already known", "in the middle"])
async def test_acp_prompt_to_an_agent_that_goes_away_ends_with_the_reason(tmp_path, when):
    """Never just the end of the stream: that reads as an answer that is complete."""
    says = {"method": "session/update", "params": {"sessionId": "s", "update": {
        "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Looking."}}}}
    middle = f"sys.stdin.readline()\nprint({json.dumps(says)!r}, flush=True)\n"
    acp = await _started(tmp_path, (middle if when == "in the middle" else "") + _DIE)
    if when != "in the middle":
        await _gone(acp, known=when == "already known")
    async with asyncio.timeout(10):
        updates = [u async for u in acp.prompt("s", "hi")]
    assert updates[-1] == {"type": "error", "message": _WHY, "code": None}
    assert [u.get("data") for u in updates[:-1]] == (["Looking."] if when == "in the middle" else [])
    await acp.close()


@pytest.mark.parametrize("does", ["no longer reads", "no longer answers", "does neither"])
async def test_acp_request_to_an_agent_that_lives_on_does_not_wait_long(tmp_path, does):
    """It closed one of its pipes, so no answer can come, and no reason either."""
    acp = await _started(tmp_path, {
        "no longer reads": "os.close(0)\ntime.sleep(30)\n",
        "no longer answers": "os.close(1)\nsys.stdin.read()\n",
        "does neither": "sys.stdin.readline()\nos.close(1)\ntime.sleep(30)\n"}[does])
    big = {}
    if does == "no longer reads":
        await _gone(acp, known=False)
    elif does == "no longer answers":
        await asyncio.wait({acp._reader_task}, timeout=10)
    else:  # and the request does not fit into the pipe
        await acp._send({"go": "on"})
        big = {"text": "x" * 1_000_000}
    with pytest.raises(ConnectionError) as err:
        await asyncio.wait_for(acp.request("initialize", big), timeout=10)
    assert str(err.value) == "ACP agent closed"
    assert acp._pending == {}
    await acp.close()


async def test_acp_close_during_death_grace_still_fails_waiters(tmp_path):
    """close() landing while the reader gathers the death reason (a grandchild
    holds stderr open, so the drain waits the full grace) must not leave
    start() hanging: the waiters still fail, with the plain reason."""
    import asyncio
    import os

    import pytest

    from grok_build_client import AcpSession

    grok = _fake_grok(tmp_path, (
        "if os.fork() == 0:\n"
        "    os.close(1); time.sleep(5); os._exit(0)\n"
        "sys.stdin.readline()\n"
        "sys.stderr.write('dying\\n'); sys.stderr.flush()\n"
        "os._exit(3)\n"))
    acp = AcpSession(grok_bin=grok, env={"PATH": os.environ.get("PATH", "")}, cwd=str(tmp_path))
    start = asyncio.create_task(acp.start())
    await asyncio.sleep(0.4)  # the agent has died; the reader is in its grace window
    await acp.close()
    with pytest.raises(ConnectionError) as err:
        await asyncio.wait_for(start, timeout=3)
    assert str(err.value) == "ACP agent closed"
    assert acp.close_reason is None


async def test_acp_our_own_close_is_not_reported_as_a_death(tmp_path):
    """A close() we make is not the agent dying: no exit/stderr gathering,
    no close_reason, and a pending request fails with the plain reason."""
    import asyncio
    import os

    import pytest

    from grok_build_client import AcpSession

    grok = _fake_grok(tmp_path, (
        "sys.stderr.write('noise on stderr\\n'); sys.stderr.flush()\n"
        "sys.stdin.readline()\n"
        "time.sleep(30)\n"))
    acp = AcpSession(grok_bin=grok, env={"PATH": os.environ.get("PATH", "")}, cwd=str(tmp_path))
    start = asyncio.create_task(acp.start())
    await asyncio.sleep(0.4)  # initialize sent, never answered
    await asyncio.wait_for(acp.close(), timeout=10)
    with pytest.raises((ConnectionError, asyncio.CancelledError)) as err:
        await asyncio.wait_for(start, timeout=3)
    if isinstance(err.value, ConnectionError):
        assert str(err.value) == "ACP agent closed"
    assert acp.close_reason is None


async def test_acp_stderr_since_counts_lines_not_content():
    """A mark says which tail lines came after it, even when the bounded tail
    is full of the same block repeated (a diff of two tails sees nothing new)."""
    import asyncio

    from grok_build_client import AcpSession

    acp = AcpSession()
    first = asyncio.StreamReader()
    first.feed_data(b"a\nb\n" * 25)
    first.feed_eof()
    await acp._drain_stderr(first)
    mark = acp.stderr_mark()
    assert acp.stderr_since(mark) == []
    again = asyncio.StreamReader()
    again.feed_data(b"a\nb\n")
    again.feed_eof()
    await acp._drain_stderr(again)
    assert acp.stderr_tail() == ["a", "b"] * 25          # the tail looks unchanged
    assert acp.stderr_since(mark) == ["a", "b"]
    more = asyncio.StreamReader()
    more.feed_data(b"".join(b"%d\n" % i for i in range(60)))
    more.feed_eof()
    await acp._drain_stderr(more)
    assert acp.stderr_since(mark) == [str(i) for i in range(10, 60)]   # bounded by the tail


async def test_acp_request_error_keeps_its_jsonrpc_code():
    """An error answer is an AcpRequestError carrying the JSON-RPC code, so a
    caller can tell it from the agent going away (a ConnectionError)."""
    import asyncio

    import pytest

    from grok_build_client import AcpRequestError, AcpSession

    acp = AcpSession()
    fut = asyncio.get_running_loop().create_future()
    acp._pending[7] = fut
    await acp._dispatch({"jsonrpc": "2.0", "id": 7,
                         "error": {"code": -32603, "message": "Internal error"}})
    with pytest.raises(AcpRequestError) as err:
        await fut
    assert str(err.value) == "Internal error" and err.value.code == -32603
    assert isinstance(err.value, RuntimeError)


def _config_agent(accepts: str, calls: list):
    """A stand-in for AcpSession.request that takes set_config_option values
    in one shape ("bare" or "wrapped") and answers the other with invalid
    params, the way an agent with a strict schema does."""
    from grok_build_client import AcpRequestError

    async def request(method, params=None, *, timeout=3600):
        calls.append((method, params, timeout))
        value = params["value"]
        if isinstance(value, dict) != (accepts == "wrapped"):
            raise AcpRequestError("Invalid params", code=-32602)
        level = value["value"] if isinstance(value, dict) else value
        return {"configOptions": [{"id": "reasoning_effort", "currentValue": level}]}
    return request


async def test_set_config_option_sends_the_bare_value_first():
    """ACP's schema: `value` is the bare id. An agent that takes it gets one
    request, and the answer's option list is kept for the session."""
    from grok_build_client import AcpSession

    acp, calls = AcpSession(), []
    acp.request = _config_agent("bare", calls)
    options = await acp.set_config_option("s1", "reasoning_effort", "low", timeout=5)
    assert [c[1] for c in calls] == [
        {"sessionId": "s1", "configId": "reasoning_effort", "value": "low"}]
    assert options == [{"id": "reasoning_effort", "currentValue": "low"}]
    assert acp.config_options["s1"] == options


async def test_set_config_option_retries_once_with_the_wrapped_value():
    """grok's user guide example wraps it ({"value": id}). Invalid params for
    the bare id is retried once wrapped, within the same timeout, and the
    shape that worked goes first from then on."""
    from grok_build_client import AcpSession

    acp, calls = AcpSession(), []
    acp.request = _config_agent("wrapped", calls)
    options = await acp.set_config_option("s1", "reasoning_effort", "low", timeout=5)
    assert [c[1]["value"] for c in calls] == ["low", {"value": "low"}]
    assert all(0 < c[2] <= 5 for c in calls)
    assert options == [{"id": "reasoning_effort", "currentValue": "low"}]
    calls.clear()
    await acp.set_config_option("s1", "reasoning_effort", "high", timeout=5)
    assert [c[1]["value"] for c in calls] == [{"value": "high"}]


async def test_set_config_option_raises_other_errors_without_retrying():
    """An error that is not invalid params is not a shape problem: no retry.
    Invalid params for both shapes raises the second answer."""
    import pytest

    from grok_build_client import AcpRequestError, AcpSession

    acp, calls = AcpSession(), []

    async def failing(method, params=None, *, timeout=3600):
        calls.append(params)
        raise AcpRequestError("Internal error", code=-32603)
    acp.request = failing
    with pytest.raises(AcpRequestError) as err:
        await acp.set_config_option("s1", "reasoning_effort", "low")
    assert err.value.code == -32603 and len(calls) == 1

    calls.clear()

    async def refusing(method, params=None, *, timeout=3600):
        calls.append(params)
        raise AcpRequestError("Invalid params", code=-32602)
    acp.request = refusing
    with pytest.raises(AcpRequestError) as err:
        await acp.set_config_option("s1", "reasoning_effort", "max")
    assert err.value.code == -32602
    assert [c["value"] for c in calls] == ["max", {"value": "max"}]
    assert "s1" not in acp.config_options
