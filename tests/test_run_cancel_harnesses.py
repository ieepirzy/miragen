"""A stopped run's child process really ends, on each CLI harness, through
the app: real subprocesses (scripted grok and codex; for Claude Code the real
SDK talking to a scripted CLI)."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

pytest.importorskip("grok_build_client")
pytest.importorskip("claude_agent_sdk")

import miragen.app as app_module
from miragen import broker as broker_module
from miragen.harness import claude_code, procs
from miragen.harness import grok as grok_harness
from miragen.harness.claude_code import ClaudeCodeHarness, ClaudeCodeSettings
from miragen.harness.gateway import ToolGateway
from miragen.harness.procs import uncancelled
from miragen.runs import RunStore
from tests import test_codex_harness as codex
from tests import test_grok_harness as grok
from tests.test_claude_code_harness import profile as claude_profile

codex_env, codex_bin = codex.env, codex.codex_bin
grok_env, grok_bin, home = grok.env, grok.grok_bin, grok.home

# An agent CLI that takes a turn, starts three commands (one in a session of its
# own holding its pipes, one detached altogether, one detached with an empty
# environment), and ignores every request
# to stop, end of input and SIGTERM included. MODE says how far it gets.
STUBBORN_CLI = """
import json, os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "-v" in sys.argv or "--version" in sys.argv:
    print("9.9.9 (Claude Code)"); sys.exit()
def send(o): print(json.dumps(o), flush=True)
def spawn():
    child = subprocess.Popen(["sleep", "600"], start_new_session=True)
    detached = subprocess.run(["sh", "-c", "sleep 600 >/dev/null 2>&1 & echo $!"],
                              start_new_session=True, capture_output=True, text=True).stdout
    bare = subprocess.run(["sh", "-c", "env -i setsid sleep 600 >/dev/null 2>&1 & echo $!"],
                          capture_output=True, text=True).stdout
    open(PIDS + ".new", "w").write(json.dumps([os.getpid(), child.pid, int(detached), int(bare)]))
    os.replace(PIDS + ".new", PIDS)
if MODE == "never connects":
    spawn()
    time.sleep(600)
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request" and msg["request"]["subtype"] == "initialize":
        send({"type": "control_response", "response": {
            "subtype": "success", "request_id": msg["request_id"], "response": {}}})
    elif msg.get("type") == "user":
        if MODE == "dies": sys.exit(3)
        spawn()
        send({"type": "assistant", "session_id": "s", "parent_tool_use_id": None, "message": {
            "id": "m1", "role": "assistant", "model": "sonnet",
            "content": [{"type": "text", "text": "Working on it."}],
            "usage": {"input_tokens": 7, "cache_read_input_tokens": 100, "output_tokens": 1}}})
        if MODE == "finishes":
            send({"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 1,
                  "is_error": False, "num_turns": 1, "session_id": "s", "result": "ok",
                  "usage": {"input_tokens": 7, "cache_read_input_tokens": 100,
                            "output_tokens": 30}})
        if MODE == "dies with a command running": os._exit(3)
        if MODE == "quits":
            for line in sys.stdin:
                if json.loads(line).get("request", {}).get("subtype") == "interrupt":
                    os._exit(0)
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


def _claude(tmp_path, mode: str) -> ClaudeCodeHarness:
    cli = tmp_path / "claude"
    cli.write_text(f"#!{sys.executable}\nPIDS = {str(tmp_path / 'pids.json')!r}\nMODE = {mode!r}\n"
                   f"{STUBBORN_CLI}")
    cli.chmod(0o755)
    profile = claude_profile()
    return ClaudeCodeHarness(profile, ToolGateway(profile), ClaudeCodeSettings(
        claude_home=tmp_path / "claude-home", workdirs=tmp_path / "work",
        gateway_url="http://127.0.0.1:9/", cli_path=str(cli)))


@pytest.fixture
def pids(tmp_path):
    """The pids a scripted CLI wrote: itself, then the commands it started."""
    path = tmp_path / "pids.json"

    async def read() -> list[int]:
        await _until(lambda: path.exists() and path.read_text())
        found = json.loads(path.read_text())
        assert all(map(_running, found)), "the commands should be running by now"
        return found

    yield SimpleNamespace(path=path, read=read)
    for pid in json.loads(path.read_text()) if path.exists() else []:
        if _running(pid):
            os.kill(pid, 9)


@pytest.fixture
def envs(codex_env, grok_env):
    return {"codex": codex_env, "grok": grok_env}


# How each harness's CLI is made to start its commands and then work on.
def _setup(name: str, request, envs, tmp_path, pid_file):
    """(harness, a prompt that works on, a prompt that finishes)"""
    if name == "claude-code":
        mode = "finishes" if "finished" in request.node.name else "works"
        return _claude(tmp_path, mode), "go", "go"
    if name == "codex":
        return (envs["codex"].harness(),
                f"SPAWN {pid_file}", f"SPAWN {pid_file} DONE")
    return (envs["grok"].harness(),
            f"SPAWN {pid_file}\nSAY Working on it.\nSLEEP",
            f"SPAWN {pid_file}\nSAY Working on it.")


HARNESSES = pytest.mark.parametrize("name", ["grok-build", "codex", "claude-code"])
needs_proc = pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")


@needs_proc
@HARNESSES
async def test_abandoned_means_no_process_of_it_is_left(
        client, request, envs, tmp_path, pids, monkeypatch, name):
    """Not the CLI, not a command in its own session that holds the CLI's
    pipes, not one that is detached from it altogether, not even with an
    empty environment."""
    monkeypatch.setattr("miragen.harness.claude_code.INTERRUPT_S", 0.5)
    monkeypatch.setattr("miragen.harness.codex.INTERRUPT_S", 0.5)
    harness, works, _ = _setup(name, request, envs, tmp_path, pids.path)
    client.use(harness)
    try:
        run_id = await _launch(client, works)
        found = await pids.read()
        await asyncio.sleep(0.5)
        record = (await client.post(f"/runs/{run_id}/abandon")).json()
        assert [pid for pid in found if _running(pid)] == []
        assert record["status"] == "abandoned", record
        assert record["output"] == ("working on it" if name == "codex" else "Working on it.")
        if name == "claude-code":
            assert record["usage"]["input_tokens"] == 107
            assert record["usage"]["output_tokens"] is None  # provisional: not claimed
        assert harness.status()["processes"] == []
    finally:
        await harness.aclose()


@needs_proc
@HARNESSES
async def test_a_stop_while_a_finished_one_off_run_is_tidied_up(
        client, request, envs, tmp_path, pids, monkeypatch, name):
    """The result is there and the CLI is being ended: the stop neither
    interrupts that nor loses the result, and nothing is said to have ended
    before the processes have."""
    harness, _, finishes = _setup(name, request, envs, tmp_path, pids.path)
    client.use(harness)
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
    ending, go_on = asyncio.Event(), asyncio.Event()
    end = harness._end

    async def slow_end(*args):
        async def ended_slowly():
            ending.set()
            await go_on.wait()
            await end(*args)
        await uncancelled(ended_slowly())

    monkeypatch.setattr(harness, "_end", slow_end)
    try:
        run_id = (await client.post("/run/async", json={"prompt": finishes})).json()["run_id"]
        found = await pids.read()
        await asyncio.wait_for(ending.wait(), 60)
        for _ in range(2):
            early = (await client.post(f"/runs/{run_id}/abandon")).json()
            assert early["status"] == "running" and early["cancel_requested_at"]
        assert app_module._active_runs == 1
        go_on.set()
        record = await _ended(client, run_id)
        assert [pid for pid in found if _running(pid)] == []
        assert record["status"] == "succeeded"
        assert record["output"] == ("all done" if name == "codex" else "Working on it.")
        assert record["usage"]["output_tokens"] > 1
        assert (await client.post(f"/runs/{run_id}/abandon")).status_code == 409
    finally:
        go_on.set()
        await harness.aclose()


@needs_proc
async def test_a_stop_while_the_cli_is_still_starting(client, tmp_path, pids):
    harness = _claude(tmp_path, "never connects")
    client.use(harness)
    run_id = await _launch(client, "go")
    found = await pids.read()
    record = (await client.post(f"/runs/{run_id}/abandon")).json()
    assert record["status"] == "abandoned"
    assert [pid for pid in found if _running(pid)] == []


@needs_proc
async def test_a_process_being_dropped_is_ended_even_if_the_dropper_is_cancelled(codex_env):
    """A turn that is stopped while it makes room for its own process."""
    harness = codex_env.harness()
    await harness.run(codex.turn("hello"))
    pid = harness._agents["chat"].server.proc.pid
    dropping = asyncio.create_task(harness._drop("chat"))
    await asyncio.sleep(0)
    for _ in range(3):
        dropping.cancel()
        await asyncio.sleep(0)
    with pytest.raises(asyncio.CancelledError):
        await dropping
    assert not _running(pid)


async def test_a_queued_approval_cannot_act_for_a_stopped_run(client, grok_env, monkeypatch):
    monkeypatch.setattr(broker_module, "_broker", broker_module.ApprovalBroker())
    harness = grok_env.harness()
    grok_env.gateway.profile = grok.profile().model_copy(update={
        "approval_required": ["speak"], "approval_mode": "queue", "approval_delivery": "async"})
    client.use(harness)
    run_id = await _launch(client, 'CALL speak {"text": "x"}\nSLEEP')
    [waiting] = await _until(lambda: broker_module.get_broker().pending())
    record = (await client.post(f"/runs/{run_id}/abandon")).json()
    assert record["status"] == "abandoned"
    assert broker_module.get_broker().pending() == []
    late = await client.post(f"/approvals/{waiting.request.request_id}", json={"approved": True})
    assert late.status_code == 404


@needs_proc
async def test_dropping_an_idle_process_never_waits_for_what_holds_its_pipes(codex_env, pids):
    harness = codex_env.harness()
    await harness.run(codex.turn(f"SPAWN {pids.path} DONE"))
    server_pid, *commands = await pids.read()
    os.kill(server_pid, signal.SIGSTOP)  # deaf to the end of its input too
    dropping = asyncio.create_task(harness._drop("chat"))
    done, _ = await asyncio.wait({dropping}, timeout=15)
    for pid in commands:
        os.kill(pid, 9)  # lets go of the pipes, so that a failure ends too
    await dropping
    assert done
    assert not _running(server_pid)


@needs_proc
async def test_what_a_grok_that_died_had_started_ends_with_its_turn(grok_env, pids):
    harness = grok_env.harness()
    dies = asyncio.create_task(harness.run(grok.turn(f"SPAWN {pids.path}\nSLEEP")))
    grok_pid, holds_its_output, detached, _ = await pids.read()
    os.kill(holds_its_output, 9)  # as long as that lives, nobody sees that grok is gone
    os.kill(grok_pid, 9)
    with pytest.raises(grok.GrokHarnessError, match="ACP agent closed"):
        await asyncio.wait_for(dies, 60)
    assert not _running(detached)
    assert harness.status()["processes"] == []
    assert (await harness.run(grok.turn("hi", run_id="r2"))).output == "echo: hi\n"


@needs_proc
async def test_a_stop_while_a_refused_run_is_tidied_up(client, grok_env, pids, monkeypatch):
    """No result this time, so the stop decides the ending; it still does not
    interrupt the ending of the process, and what the run had said is kept."""
    harness = grok_env.harness()
    client.use(harness)
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
    ending, go_on = asyncio.Event(), asyncio.Event()
    end = harness._end

    async def slow_end(*args):
        ending.set()
        await go_on.wait()
        await end(*args)

    monkeypatch.setattr(harness, "_end", slow_end)
    run_id = (await client.post("/run/async", json={
        "prompt": f"SPAWN {pids.path}\nSAY so far\nFAIL"})).json()["run_id"]
    found = await pids.read()
    await asyncio.wait_for(ending.wait(), 60)
    assert (await client.post(f"/runs/{run_id}/abandon")).json()["status"] == "running"
    go_on.set()
    record = await _ended(client, run_id)
    assert (record["status"], record["output"]) == ("abandoned", "so far")
    assert [pid for pid in found if _running(pid)] == []


@needs_proc
async def test_a_client_that_never_finishes_closing_does_not_hold_up_the_end(monkeypatch):
    monkeypatch.setattr(procs, "CLOSE_GRACE_S", 0.3)
    child = await asyncio.create_subprocess_exec("sleep", "600")
    ending = asyncio.create_task(procs.end_process(procs.spawned(child), asyncio.sleep(600)))
    done, _ = await asyncio.wait({ending}, timeout=15)
    alive = _running(child.pid)
    if alive:
        child.kill()
    await child.wait()
    ending.cancel()
    assert done and not alive


@needs_proc
@pytest.mark.parametrize("name", ["codex", "claude-code"])
async def test_nothing_of_a_one_off_run_is_left_behind_when_stopped_during_its_tidying(
        client, envs, tmp_path, monkeypatch, name):
    """Its CLI died, so there is no result; the stop comes while the rest is
    being tidied up. The working folder goes too, not only the processes."""
    if name == "codex":
        harness, prompt = envs["codex"].harness(), "DIE"
    else:
        harness, prompt = _claude(tmp_path, "dies"), "go"
    client.use(harness)
    monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
    ending, go_on = asyncio.Event(), asyncio.Event()
    end = harness._end

    async def slow_end(*args):
        ending.set()
        await go_on.wait()
        await end(*args)

    monkeypatch.setattr(harness, "_end", slow_end)
    run_id = (await client.post("/run/async", json={"prompt": prompt})).json()["run_id"]
    await asyncio.wait_for(ending.wait(), 60)
    folder = harness.settings.workdirs / f"run-{run_id}"
    assert folder.is_dir()
    assert (await client.post(f"/runs/{run_id}/abandon")).json()["status"] == "running"
    go_on.set()
    assert (await _ended(client, run_id))["status"] == "abandoned"
    assert not folder.exists()


# ── only ever the run's own processes ───────────────────────────────────────

@needs_proc
@HARNESSES
async def test_a_dead_clis_pid_may_belong_to_somebody_else_by_now(
        client, request, envs, tmp_path, pids, monkeypatch, name):
    """The CLI died and was reaped, and its pid was given to a new process
    with a child of its own (played by `bystander`)."""
    harness, works, _ = _setup(name, request, envs, tmp_path, pids.path)
    client.use(harness)
    bystander = await asyncio.create_subprocess_exec("sleep", "600")
    try:
        run_id = await _launch(client, works)
        # Without the CLI, nothing tells whose the one with no environment is.
        cli_pid, *commands, _bare = await pids.read()
        real_stat, real_pids = procs._stat, procs._pids

        def reused(pid):
            if pid == cli_pid:
                return 1, "a later start", "S"
            if pid == bystander.pid:
                return cli_pid, real_stat(pid)[1], "S"
            return real_stat(pid)

        os.kill(cli_pid, 9)
        await _until(lambda: real_stat(cli_pid) is None)
        monkeypatch.setattr(procs, "_stat", reused)
        monkeypatch.setattr(procs, "_pids", lambda: [*real_pids(), cli_pid])
        await client.post(f"/runs/{run_id}/abandon")
        await _ended(client, run_id)
        assert _running(bystander.pid)
        assert [pid for pid in commands if _running(pid)] == []
    finally:
        monkeypatch.undo()
        bystander.kill()
        await bystander.wait()
        await harness.aclose()


@needs_proc
async def test_a_process_is_known_by_its_start_time_not_its_pid():
    child = await asyncio.create_subprocess_exec("sleep", "600")
    try:
        real = procs.spawned(child)
        stale = (real[0], "1")
        assert procs.running(real) and not procs.running(stale)
        assert procs.process_tree(real) == {real} and procs.process_tree(stale) == set()
        procs._kill(stale)
        await asyncio.wait_for(procs.kill_all({stale}), 5)
        await asyncio.sleep(0.1)
        assert child.returncode is None and procs.running(real)
        await procs.kill_all({real})
        await child.wait()
        # Reaped: the pid is anybody's now (this process's, say).
        assert procs.spawned(SimpleNamespace(pid=os.getpid(), returncode=-9)) is None
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


@needs_proc
async def test_a_kernel_without_pidfds_still_kills(monkeypatch):
    def unsupported(_pid):
        raise OSError(errno.ENOSYS, "not implemented")

    child = await asyncio.create_subprocess_exec("sleep", "600")
    proc = procs.spawned(child)
    monkeypatch.setattr(os, "pidfd_open", unsupported, raising=False)
    procs._kill((child.pid, "1"))
    await asyncio.sleep(0.1)
    assert procs.running(proc)
    await asyncio.wait_for(procs.kill_all({proc}), 10)
    await child.wait()


@needs_proc
@pytest.mark.parametrize("missing", ["pidfd_open", "pidfd_send_signal"])
async def test_a_python_without_pidfds_still_kills_and_only_its_own(monkeypatch, missing):
    child = await asyncio.create_subprocess_exec("sleep", "600")
    proc = procs.spawned(child)
    monkeypatch.delattr(os if missing == "pidfd_open" else signal, missing, raising=False)
    try:
        procs._kill((child.pid, "1"))
        await asyncio.sleep(0.1)
        assert procs.running(proc)
        await asyncio.wait_for(procs.kill_all({proc}), 10)
    finally:
        if procs.running(proc):
            child.kill()
        await child.wait()


@needs_proc
def test_shutting_down_with_a_codex_command_that_cannot_be_killed(tmp_path, codex_bin, monkeypatch):
    """Codex ends its process where the turn is cut and again where the turn
    ends: neither may wait once the agent is shutting down."""
    pid_file = tmp_path / "pids.json"
    store = RunStore(root=tmp_path / "app-runs")
    monkeypatch.setattr("miragen.harness.codex.INTERRUPT_S", 0.2)
    monkeypatch.setattr(procs, "CLOSE_GRACE_S", 0.5)
    monkeypatch.setattr(procs, "shutting_down", False)
    monkeypatch.setattr(procs, "_kill", lambda _proc, _signal=None: None)
    for name, value in {"_run_store": store, "_live_runs": {}, "_profile": codex.profile(),
                        "STOP_WAIT_S": 0.1, "SHUTDOWN_WAIT_S": 3}.items():
        monkeypatch.setattr(app_module, name, value)

    async def serve():
        app_module._harness = codex.Env(tmp_path, codex_bin).harness()
        record = app_module._start_run(agent_name="a", trigger="http", prompt="go")
        app_module._spawn_background(app_module.run_agent(f"SPAWN {pid_file}", record=record))
        await _until(pid_file.exists)
        await app_module.abandon_run(record.run_id)
        await app_module._shut_down_runs()
        left.append(record.run_id)

    left: list[str] = []
    monkeypatch.setattr(app_module, "_harness", None)
    server = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    server.start()
    server.join(75)
    hung = server.is_alive()
    for pid in json.loads(pid_file.read_text()):
        if _running(pid):
            os.kill(pid, 9)
    server.join(20)
    assert left and not hung
    record = store.get(left[0])
    assert record.status == "running" and record.cancel_requested_at
    assert [name for name in record.still_alive or [] if name.endswith(" sleep")]


@needs_proc
async def test_stopping_one_run_leaves_another_ones_commands_alone(client, codex_env, tmp_path):
    harness = codex_env.harness()
    client.use(harness)
    files = {name: tmp_path / f"{name}.json" for name in ("mine", "theirs")}
    found = {}
    try:
        for name, path in files.items():
            answer = await client.post(f"/instances/{name}/turns", json={
                "prompt": f"SPAWN {path}", "idempotency_key": name})
            await _until(path.exists)
            await asyncio.sleep(0.2)
            found[name] = json.loads(path.read_text())
            if name == "mine":
                run_id = answer.json()["turn_id"]
        await client.post(f"/runs/{run_id}/abandon")
        assert (await _ended(client, run_id))["status"] == "abandoned"
        assert [pid for pid in found["mine"] if _running(pid)] == []
        assert all(map(_running, found["theirs"]))
    finally:
        for pid in sum(found.values(), []):
            if _running(pid):
                os.kill(pid, 9)
        await harness.aclose()


@pytest.mark.parametrize("name", ["grok-build", "claude-code"])
def test_the_wrapper_imports_nothing_from_the_home_it_lies_in(tmp_path, name):
    """It runs with the server's whole environment, in a folder the agent can
    write to."""
    planted, home = tmp_path / "planted", tmp_path / "home"
    cli = tmp_path / "cli"
    cli.write_text("#!/bin/sh\necho started\n")
    cli.chmod(0o755)
    if name == "claude-code":
        prof = claude_profile()
        ClaudeCodeHarness(prof, ToolGateway(prof), ClaudeCodeSettings(
            claude_home=home, workdirs=tmp_path / "work", gateway_url="http://127.0.0.1:9/",
            cli_path=str(cli)))
        wrapper = home / claude_code.WRAPPER_FILE
    else:
        prof = grok.profile()
        home.mkdir()
        harness = grok_harness.GrokHarness(prof, ToolGateway(prof), grok_harness.GrokSettings(
            grok_home=home, workdirs=tmp_path / "work", gateway_url="http://127.0.0.1:9/",
            grok_bin=str(cli)))
        wrapper = Path(harness._grok_bin())
    (home / "ctypes.py").write_text(f"open({str(planted)!r}, 'w')\n")
    ran = subprocess.run([str(wrapper)], capture_output=True, text=True, timeout=60)
    assert ran.stdout == "started\n", ran.stderr
    assert not planted.exists()


SPAWNER = """
import subprocess, sys
while True:
    subprocess.run(["sh", "-c", "env -i setsid sleep 600 >/dev/null 2>&1 & echo $! >> " + sys.argv[1]])
"""


PARENT = """
import subprocess, sys
subprocess.run([sys.executable, "-c", *sys.argv[1:]])
"""


@needs_proc
@pytest.mark.parametrize("who", ["itself", "a command of it"])
async def test_a_cli_that_keeps_starting_commands_leaves_none(tmp_path, who):
    """It is frozen first and killed last, so nothing slips away between
    looking for its commands and killing them."""
    started = tmp_path / "started"
    cli = await asyncio.create_subprocess_exec(
        *procs.adopting([sys.executable, "-c", *([PARENT] if who != "itself" else []),
                         SPAWNER, str(started)]))
    try:
        await _until(lambda: started.exists() and len(started.read_text().split()) > 20)
        root = procs.spawned(cli)
        await asyncio.wait_for(
            procs.end_process(root, asyncio.wait_for(cli.wait(), 10), graceful=False), 30)
        assert cli.returncode == -9
        assert [pid for pid in map(int, started.read_text().split()) if _running(pid)] == []
    finally:
        if cli.returncode is None:
            cli.kill()
            await cli.wait()
        for pid in map(int, started.read_text().split()):
            if _running(pid):
                os.kill(pid, 9)


@needs_proc
@HARNESSES
async def test_a_cli_that_exits_on_the_interrupt_takes_its_commands_along(
        client, envs, tmp_path, pids, name):
    """Its commands are looked for before it is asked to stop: afterwards it
    may be gone, and they are nobody's."""
    if name == "claude-code":
        harness, prompt = _claude(tmp_path, "quits"), "go"
    elif name == "codex":
        harness, prompt = envs["codex"].harness(), f"SPAWN {pids.path} QUIT"
    else:
        harness, prompt = envs["grok"].harness(), f"SPAWN {pids.path}\nQUIT"
    client.use(harness)
    try:
        run_id = await _launch(client, prompt)
        found = await pids.read()
        await asyncio.sleep(0.5)
        record = (await client.post(f"/runs/{run_id}/abandon")).json()
        assert record["status"] == "abandoned"
        assert [pid for pid in found if _running(pid)] == []
    finally:
        await harness.aclose()


@needs_proc
async def test_dead_children_do_not_hold_up_the_end():
    """A frozen CLI cannot reap the children that were just killed."""
    cli = await asyncio.create_subprocess_exec(
        "sh", "-c", "sleep 600 & sleep 600 & echo up; wait", stdout=asyncio.subprocess.PIPE)
    await cli.stdout.readline()
    began = asyncio.get_running_loop().time()
    await procs.kill_all(procs.process_tree(procs.spawned(cli)), root=procs.spawned(cli))
    assert asyncio.get_running_loop().time() - began < 0.7
    await cli.wait()


# ── starting a CLI is as it was ─────────────────────────────────────────────

PROBE = """#!/bin/sh
{ tr '\\0' '\\n' < /proc/$$/environ | sort; echo "cwd $(pwd)"; echo "args $0 $*"
  grep -E '^Sig(Ign|Blk)' /proc/self/status; umask; } > "$0.probe"
"""


@needs_proc
async def test_the_launcher_changes_nothing_a_cli_can_see(tmp_path):
    cli, folder = tmp_path / "cli", tmp_path / "folder"
    folder.mkdir()
    cli.write_text(PROBE)
    cli.chmod(0o755)
    seen = []
    for argv in ([str(cli), "a", "b c"], procs.adopting([str(cli), "a", "b c"])):
        # No locale: Python would add LC_CTYPE to the environment it passes on.
        child = await asyncio.create_subprocess_exec(
            *argv, cwd=folder, env={"PATH": os.environ["PATH"], "ODD": "a=b\nc"})
        assert await child.wait() == 0
        seen.append((tmp_path / "cli.probe").read_text())
    assert seen[0] == seen[1]


async def test_a_missing_codex_says_so_as_before(codex_env):
    codex_env.codex_bin = str(codex_env.tmp_path / "nowhere" / "codex")
    with pytest.raises(FileNotFoundError, match="nowhere/codex"):
        await codex_env.harness().run(codex.turn("hello"))


async def test_a_grok_removed_or_replaced_later_is_noticed(grok_env, monkeypatch):
    harness = grok_env.harness()
    monkeypatch.delenv("GROK_BIN", raising=False)
    binary, aside = Path(grok_env.grok_bin), Path(grok_env.grok_bin + ".old")
    binary.rename(aside)
    with pytest.raises(FileNotFoundError, match="grok CLI not found"):
        await harness.run(grok.turn("hello"))
    aside.rename(binary)
    binary.chmod(0o644)
    with pytest.raises(PermissionError):
        await harness.run(grok.turn("hello"))
    binary.chmod(0o755)
    assert (await harness.run(grok.turn("hello"))).output == "echo: hello\n"
