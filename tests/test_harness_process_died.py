"""An agent CLI that exits in the middle of a turn, while a command it started
lives on and holds its output: that output never ends then, and the turn must
end all the same. Real processes for all three harnesses."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("grok_build_client")
pytest.importorskip("claude_agent_sdk")

from grok_build_client import util as grok_util

from miragen.harness import procs
from miragen.harness.base import HarnessTurn
from miragen.harness.claude_code import _while_it_runs
from tests import test_run_cancel_harnesses as cancel

codex_env, codex_bin = cancel.codex_env, cancel.codex_bin
grok_env, grok_bin, home = cancel.grok_env, cancel.grok_bin, cancel.home
pids = cancel.pids


# Writes more than a pipe takes at once and exits, with a last line that isn't
# finished. The command it started goes on writing to the same output.
LAST_LINES = """
import os, time
if os.fork() == 0:
    while True:
        os.write(1, b"not from the agent\\n")
        time.sleep(0.01)
os.write(1, b"".join(b"%d %s\\n" % (i, b"x" * 1000) for i in range(3000)))
os.write(1, b"unfinis")
os._exit(5)
"""


def _dying(name: str, codex_env, grok_env, tmp_path, pid_file):
    """(harness, a prompt it dies on, what it says before, why the turn ended)"""
    if name == "claude-code":
        return cancel._claude(tmp_path, "dies with a command running"), "go", "Working on it.", "exit 3"
    if name == "codex":
        return (codex_env.harness(), f"SPAWN {pid_file} DIE", "working on it\n\nlast words",
                "exited mid-turn")
    return (grok_env.harness(), f"SPAWN {pid_file}\nSAY Working on it.\nDIE",
            "Working on it.", r"exit 4")


@cancel.needs_proc
@cancel.HARNESSES
async def test_a_turn_ends_soon_after_its_process_has_exited(
        codex_env, grok_env, tmp_path, pids, name):
    harness, prompt, said, why = _dying(name, codex_env, grok_env, tmp_path, pids.path)
    harness.settings.turn_timeout_s = 30
    turn = HarnessTurn(prompt=prompt, run_id="r1", instance="chat", use_history=True)
    try:
        with pytest.raises(RuntimeError, match=why) as err:
            await harness.run(turn)
        # It writes the file right before it exits.
        took = time.time() - pids.path.stat().st_mtime
        assert took < 15
        assert turn.partial.result.output == said
        assert getattr(err.value, "exit_reason", None) is None
        assert harness.status()["processes"] == []
        # The last one has nothing to find it by once the CLI is gone.
        cli, holds_its_output, detached, _bare = json.loads(pids.path.read_text())
        assert not any(map(cancel._running, (cli, holds_its_output, detached)))
        if name != "claude-code":  # this one dies in every turn
            after = HarnessTurn(prompt="hi", run_id="r2", instance="chat", use_history=True)
            assert "echo: hi" in (await harness.run(after)).output
    finally:
        await harness.aclose()


@pytest.mark.parametrize("read", [
    lambda proc: grok_util.read_lines(proc.stdout, proc), procs.read_lines], ids=["grok", "codex"])
@pytest.mark.parametrize("reader", ["at once", "late", "slow"])
async def test_nothing_the_process_wrote_before_it_exited_is_lost(read, reader):
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", LAST_LINES, stdout=asyncio.subprocess.PIPE, start_new_session=True,
        limit=2 ** 24)  # as for the real ones: it can write all of this unread
    try:
        if reader == "late":
            async with asyncio.timeout(30):
                await procs.exited(proc)
        seen = []
        async with asyncio.timeout(20):
            async for line in read(proc):
                if line[:1].isdigit():
                    seen.append(int(line.split()[0]))
                    if reader == "slow" and seen[-1] % 1000 == 0:  # past the last second
                        await asyncio.sleep(0.7)
        assert seen == list(range(3000)) and proc.returncode == 5
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        await proc.stdout.read()


async def test_a_process_that_says_nothing_for_long_is_waited_for(monkeypatch):
    """As long as it runs: only its exit counts, not the silence."""
    for module in (grok_util, procs):
        monkeypatch.setattr(module, "_EXIT_POLL_S", 0.05)
    script = "import time; print('first', flush=True); time.sleep(1); print('last', flush=True)"
    for read in (lambda proc: grok_util.read_lines(proc.stdout, proc), procs.read_lines):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE)
        assert [line async for line in read(proc)] == [b"first\n", b"last\n"]
        await proc.wait()


async def test_the_last_messages_of_a_claude_code_that_exited_may_still_arrive():
    """The SDK reads them, so here only the time can be given."""
    async with _while_it_runs(SimpleNamespace(returncode=3)):
        await asyncio.sleep(0.3)
    async with asyncio.timeout(15):
        with pytest.raises(ConnectionError, match=r"^the process exited \(exit 3\)$"):
            async with _while_it_runs(SimpleNamespace(returncode=3)):
                await asyncio.sleep(60)


async def test_a_codex_that_is_gone_is_asked_nothing(codex_env, tmp_path, pids):
    """The command it left behind could hold its input as well: a request would
    be written, and nobody would read it."""
    harness = codex_env.harness()
    try:
        await harness.run(HarnessTurn(prompt=f"SPAWN {pids.path} DONE", run_id="r1",
                                      instance="chat", use_history=True))
        server = harness._agents["chat"].server
        os.kill(server.proc.pid, signal.SIGKILL)
        async with asyncio.timeout(10):
            await asyncio.wait({server._tasks[0]})
            with pytest.raises(RuntimeError, match="exited"):
                await server.request("thread/start", {})
    finally:
        await harness.aclose()


async def test_a_grok_that_died_between_two_turns_is_not_given_the_next(grok_env, pids):
    harness = grok_env.harness()
    turns = [HarnessTurn(prompt=prompt, run_id=f"r{n}", instance="chat", use_history=True)
             for n, prompt in enumerate([f"SPAWN {pids.path}\nSAY Started.", "hi"])]
    try:
        await harness.run(turns[0])
        acp = harness._agents["chat"].acp
        os.kill(acp._proc.pid, signal.SIGKILL)
        async with asyncio.timeout(10):
            while acp.alive:
                await asyncio.sleep(0.05)
        assert "echo: hi" in (await harness.run(turns[1])).output
    finally:
        await harness.aclose()
