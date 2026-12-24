"""A stopped run's child process really ends, on each CLI harness, through
the app: real subprocesses (scripted grok and codex; for Claude Code the real
SDK talking to a scripted CLI)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

pytest.importorskip("grok_build_client")
pytest.importorskip("claude_agent_sdk")

import miragen.app as app_module
from miragen.harness.claude_code import ClaudeCodeHarness, ClaudeCodeSettings
from miragen.harness.gateway import ToolGateway
from miragen.runs import RunStore
from tests import test_codex_harness as codex
from tests import test_grok_harness as grok
from tests.test_claude_code_harness import profile as claude_profile

codex_env, codex_bin = codex.env, codex.codex_bin
grok_env, grok_bin, home = grok.env, grok.grok_bin, grok.home

# An agent CLI that takes a turn, starts a command, and then ignores every
# request to stop, end of input and SIGTERM included.
STUBBORN_CLI = """
import json, os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "-v" in sys.argv or "--version" in sys.argv:
    print("9.9.9 (Claude Code)"); sys.exit()
def send(o): print(json.dumps(o), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request" and msg["request"]["subtype"] == "initialize":
        send({"type": "control_response", "response": {
            "subtype": "success", "request_id": msg["request_id"], "response": {}}})
    elif msg.get("type") == "user":
        child = subprocess.Popen(["sleep", "300"], start_new_session=True)
        send({"type": "assistant", "session_id": "s", "parent_tool_use_id": None, "message": {
            "id": "m1", "role": "assistant", "model": "sonnet",
            "content": [{"type": "text", "text": "Working on it."}],
            "usage": {"input_tokens": 7, "cache_read_input_tokens": 100, "output_tokens": 1}}})
        open(PIDS, "w").write(json.dumps([os.getpid(), child.pid]))
        while True: time.sleep(1)
"""


def _running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(app_module, "_agent", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(root=tmp_path / "app-runs"))
    monkeypatch.setattr(app_module, "_live_runs", {})
    # Long enough for each harness's own bounded steps on a loaded machine.
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 60)

    def use(harness):
        monkeypatch.setattr(app_module, "_harness", harness)
        monkeypatch.setattr(app_module, "_profile", harness.profile)

    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t",
                           timeout=90) as c:
        c.use = use
        yield c


async def _launch(client, prompt: str, key: str = "k") -> str:
    answer = await client.post("/instances/chat/turns",
                               json={"prompt": prompt, "idempotency_key": key})
    assert answer.status_code == 202, answer.text
    return answer.json()["turn_id"]


async def _until(ready):
    async with asyncio.timeout(60):
        while not (found := ready()):
            await asyncio.sleep(0.05)
    return found


async def _ended(client, run_id: str) -> dict:
    async with asyncio.timeout(60):
        while (r := (await client.get(f"/runs/{run_id}")).json())["status"] == "running":
            await asyncio.sleep(0.05)
    return r


async def test_grok_stops_its_turn_and_process_and_the_session_survives(client, grok_env):
    harness = grok_env.harness()
    client.use(harness)
    run_id = await _launch(client, "SAY half a reply\nROUND\nSLEEP\nSLOWSAVE")
    live = app_module._live_runs[run_id]
    agent = await _until(lambda: harness._agents.get("chat"))
    pid = agent.acp._proc.pid
    await _until(lambda: any("prompt_effort" in e for e in grok_env.log()))
    await asyncio.sleep(0.5)  # the reply's first part is on the stream
    assert _running(pid) and not live.requested
    record = (await client.post(f"/runs/{run_id}/abandon")).json()
    assert (record["status"], record["exit_reason"]) == ("abandoned", "cancelled")
    assert record["output"] == "half a reply" and record["usage"]["requests"] == 1
    # The time it had spent is measured, not lost with the turn.
    assert record["timings"]["total_ms"] > 0
    assert "first_update" in [s["name"] for s in record["timings"]["spans"]]
    assert not _running(pid) and harness.status()["processes"] == []
    # The process was killed only after grok had saved the session.
    after = await _ended(client, await _launch(client, "HISTORY", key="k2"))
    assert after["status"] == "succeeded" and after["output"].startswith("turns=2 ")


async def test_a_tool_call_grok_made_over_http_is_cut_with_its_run(client, grok_env):
    started, ended = asyncio.Event(), []

    async def work(text: str) -> str:
        """Work."""
        started.set()
        try:
            await asyncio.sleep(60)
            ended.append("completed")
        finally:
            ended.append("over")
        return "ok"

    grok_env.gateway._add_local("work", work, runtime=True)
    harness = grok_env.harness()
    client.use(harness)
    run_id = await _launch(client, 'CALL work {"text": "x"}')
    await started.wait()
    record = (await client.post(f"/runs/{run_id}/abandon")).json()
    assert record["status"] == "abandoned" and ended == ["over"]
    assert [(c["tool_name"], c["outcome"]) for c in record["tool_calls"]] == [("work", "unknown")]
    assert harness.status()["processes"] == []


async def test_codex_stops_its_process(client, codex_env):
    harness = codex_env.harness()
    client.use(harness)
    run_id = await _launch(client, "SLOWCALL 300")  # deaf to turn/interrupt meanwhile
    agent = await _until(lambda: harness._agents.get("chat"))
    pid = agent.server.proc.pid
    await _until(lambda: any("turn_start" in e for e in codex_env.log()))
    await asyncio.sleep(0.5)
    assert _running(pid)
    record = (await client.post(f"/runs/{run_id}/abandon")).json()
    assert record["status"] == "abandoned" and record["output"] == "working on it"
    assert not _running(pid) and harness.status()["processes"] == []


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
async def test_claude_code_and_the_commands_it_started_end_even_when_it_is_deaf(
        client, tmp_path, monkeypatch):
    pids = tmp_path / "pids.json"
    cli = tmp_path / "claude"
    cli.write_text(f"#!{sys.executable}\nPIDS = {str(pids)!r}\n{STUBBORN_CLI}")
    cli.chmod(0o755)
    monkeypatch.setattr("miragen.harness.claude_code.INTERRUPT_S", 0.5)
    profile = claude_profile()
    harness = ClaudeCodeHarness(profile, ToolGateway(profile), ClaudeCodeSettings(
        claude_home=tmp_path / "claude-home", workdirs=tmp_path / "work",
        gateway_url="http://127.0.0.1:9/", cli_path=str(cli)))
    client.use(harness)
    try:
        run_id = await _launch(client, "go")
        await _until(lambda: pids.exists() and pids.read_text())
        cli_pid, command_pid = json.loads(pids.read_text())
        await asyncio.sleep(0.5)
        assert _running(cli_pid) and _running(command_pid)
        record = (await client.post(f"/runs/{run_id}/abandon")).json()
        assert record["status"] == "abandoned", record
        assert record["output"] == "Working on it."
        assert record["usage"]["input_tokens"] == 107
        assert record["usage"]["output_tokens"] is None  # provisional: not claimed
        await _until(lambda: not _running(cli_pid) and not _running(command_pid))
    finally:
        await harness.aclose()
        for pid in json.loads(pids.read_text()) if pids.exists() else []:
            if _running(pid):
                os.kill(pid, 9)
