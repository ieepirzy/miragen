"""An agent's variables reach the commands of its shell and nothing else
(miragen/harness/shell_env.py): the file, the harness that names it, and the
real CLI against a model that is played by this test."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import Response  # noqa: E402
from starlette.routing import Route  # noqa: E402

from miragen.edf import EDFValidationError  # noqa: E402
from miragen.harness import base, shell_env  # noqa: E402
from miragen.harness.claude_code import (  # noqa: E402
    MODEL_GATEWAY_ENV, ClaudeCodeHarness, ClaudeCodeHarnessError, ClaudeCodeSettings, bundled_cli,
)
from miragen.harness.gateway import ToolGateway  # noqa: E402
from miragen.models import AgentProfile, passthrough_refused  # noqa: E402
from tests import claude_code_snapshot as snap  # noqa: E402
from tests.test_claude_code_engineer import (  # noqa: E402, F401
    engineer_profile, env, hermetic,
)
from tests.test_claude_code_harness import FakeClient, turn  # noqa: E402

ODD = "a'b $(touch pwned) `touch pwned` \"q\" \\ $HOME !!\n\tline two; exit 1 # ä"


def document(**variables) -> dict:
    return {"apiVersion": "mirarun.io/v1alpha2", "kind": "Environment",
            "metadata": {"name": "reports"}, "spec": {"variables": variables}}


# ── the file ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shell", ["bash", "sh"])
def test_a_shell_reads_back_every_value_and_runs_none(tmp_path, shell):
    values = {"ODD": ODD, "EMPTY": "", "QUOTES": "'''", "DASH": "-n", "END": "x\n"}
    path = tmp_path / "variables.sh"
    path.write_text(shell_env.shell_file(document(**values)))
    out = subprocess.run([shell, "-c", f". {shlex.quote(str(path))}; env -0"], cwd=tmp_path,
                         env={"PATH": "/usr/bin:/bin"}, capture_output=True, check=True, timeout=30)
    got = dict(item.split("=", 1) for item in out.stdout.decode().split("\0") if item)
    assert {name: got.get(name) for name in values} == values
    assert out.stderr == b"" and os.listdir(tmp_path) == ["variables.sh"]


@pytest.mark.parametrize("name", ["PATH", "CLAUDE_ENV_FILE", "LD_PRELOAD", "GIT_SSH_COMMAND",
                                  "X; touch pwned", "x", "A=B", "MIRAGEN_SHELL_ENV_FILE"])
def test_a_refused_name_is_never_written(name):
    with pytest.raises(EDFValidationError):
        shell_env.shell_file(document(**{"REPORT_REGION": "eu", name: "v"}))


@pytest.mark.parametrize("value", ["a\0b", "a\rb", "\x1b[0m", 5, None])
def test_a_refused_value_is_never_written(value):
    with pytest.raises(EDFValidationError):
        shell_env.shell_file(document(REPORT_REGION=value))


def test_no_profile_can_pass_the_files_name_through():
    assert passthrough_refused(shell_env.FILE_ENV) and passthrough_refused(shell_env.CLAUDE_ENV_FILE)


# ── which file is taken ─────────────────────────────────────────────────────

def test_off_without_the_platforms_name(monkeypatch):
    monkeypatch.delenv(shell_env.FILE_ENV, raising=False)
    assert shell_env.shell_env_file() is None
    monkeypatch.setenv(shell_env.FILE_ENV, "")
    assert shell_env.shell_env_file() is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root can change every file")
def test_only_a_file_the_agent_cannot_change_is_taken(tmp_path, monkeypatch):
    def refused(path, why):
        monkeypatch.setenv(shell_env.FILE_ENV, str(path))
        with pytest.raises(shell_env.ShellEnvError, match=why):
            shell_env.shell_env_file()

    # Somebody else's, in a directory of somebody else's.
    monkeypatch.setenv(shell_env.FILE_ENV, "/etc/passwd")
    assert shell_env.shell_env_file() == Path("/etc/passwd")
    own = tmp_path / "variables.sh"
    own.write_text("export A='1'\n")
    own.chmod(0o444)
    tmp_path.chmod(0o555)
    try:
        refused(own, "could change")  # its owner can change the modes back
    finally:
        tmp_path.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to("/etc/passwd")
    refused(link, "could change")  # the link can be pointed elsewhere
    refused(tmp_path / "missing", "No such file")
    refused("/etc", "not a readable file")
    refused("etc/passwd", "absolute")


# ── has this profile a shell ────────────────────────────────────────────────

def with_model(model: str, **spec) -> AgentProfile:
    data = snap.profile({}).model_dump(exclude_none=True)
    data["spec"].update(model=model, **spec)
    return AgentProfile.model_validate(data)


def test_only_an_engineer_has_a_shell():
    assert shell_env.has_shell(engineer_profile())
    for prof in (snap.profile({}), snap.profile({}, harness={"posture": "locked"}),
                 with_model("codex:gpt-5.5"), with_model("grok-build:grok-4.6"),
                 with_model("openai:gpt-4o"), with_model("native:openai:gpt-4o")):
        assert not shell_env.has_shell(prof), prof.spec.model


def test_what_is_not_known_counts_as_a_shell(monkeypatch):
    # A harness that somebody adds and forgets here.
    monkeypatch.setitem(base.HARNESS_PREFIXES, "new:", "new")
    prof = snap.profile({})
    prof.spec.model = "new:model"
    assert shell_env.has_shell(prof)
    # A plugin that is not built in; one that is switched off does not run.
    native = with_model("native:openai:gpt-4o", native={"plugins": {"shell": {}}})
    assert shell_env.has_shell(native)
    native = with_model("native:openai:gpt-4o",
                        native={"plugins": {"basics": False, "memory-packet": {}}})
    assert not shell_env.has_shell(native)


# ── the harness ─────────────────────────────────────────────────────────────

@pytest.fixture
def mounted(tmp_path, monkeypatch):
    """The platform's file. A test can't mount one, so who could change it is
    not asked here."""
    path = tmp_path / "mounted" / "variables.sh"
    path.parent.mkdir()
    path.write_text(shell_env.shell_file(document(REPORT_REGION="eu", ODD=ODD)))
    path.chmod(0o444)
    monkeypatch.setattr(shell_env, "_changeable", lambda _: False)
    monkeypatch.setenv(shell_env.FILE_ENV, str(path))
    return path


def flag_settings(client) -> dict:
    return json.loads(client.options.settings)


async def test_the_harness_gets_the_path_and_no_variable(env, mounted):  # noqa: F811
    await env.harness(engineer_profile()).run(turn("hi"))
    client = FakeClient.instances[0]
    assert client.options.env["CLAUDE_ENV_FILE"] == str(mounted)
    assert "CLAUDE_ENV_FILE" in client.options.env["MIRAGEN_ENV_KEEP"].split()
    assert flag_settings(client)["env"] == {"CLAUDE_ENV_FILE": str(mounted)}
    assert "REPORT_REGION" not in repr(client.options) and "REPORT_REGION" not in os.environ


async def test_the_model_gateways_settings_stay_beside_it(env, mounted, monkeypatch):  # noqa: F811
    h = env.harness(engineer_profile())
    monkeypatch.setenv(MODEL_GATEWAY_ENV, "https://gateway.invalid")
    monkeypatch.setattr(h, "_model_gateway", lambda: ("https://gateway.invalid/anthropic/c", "helper"))
    settings = json.loads(h._gateway_settings({"env": {"CLAUDE_ENV_FILE": "f",
                                                       "ANTHROPIC_BASE_URL": "https://other"}}))
    assert settings["env"]["CLAUDE_ENV_FILE"] == "f" and settings["apiKeyHelper"] == "helper"
    assert settings["env"]["ANTHROPIC_BASE_URL"] == "https://gateway.invalid/anthropic/c"


async def test_nothing_changes_while_it_is_off(env, monkeypatch):  # noqa: F811
    monkeypatch.delenv(shell_env.FILE_ENV, raising=False)
    monkeypatch.setenv("CLAUDE_ENV_FILE", "/somewhere")  # the container's own is not passed on
    h = env.harness(engineer_profile())
    await h.run(turn("hi"))
    client = FakeClient.instances[0]
    assert "CLAUDE_ENV_FILE" not in client.options.env and "env" not in flag_settings(client)
    left = env.home / "session-env" / client.session_id
    left.mkdir(parents=True)
    await h._drop(client_instance(h))
    await h.run(turn("again", run_id="r2"))
    assert left.exists()


def client_instance(h) -> str:
    (instance,) = h._agents
    return instance


async def test_the_locked_posture_never_names_the_file(env, mounted):  # noqa: F811
    await env.harness(snap.profile({})).run(turn("hi"))
    options = FakeClient.instances[0].options
    assert "CLAUDE_ENV_FILE" not in options.env and "CLAUDE_ENV_FILE" not in (options.settings or "")


async def test_an_agent_does_not_start_without_its_file(env, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv(shell_env.FILE_ENV, str(tmp_path / "missing"))
    with pytest.raises(ClaudeCodeHarnessError, match="No such file"):
        await env.harness(engineer_profile()).run(turn("hi"))
    assert FakeClient.instances == [] and not list((tmp_path / "work").glob("*"))


async def test_what_a_run_left_is_gone_at_the_next_start(env, mounted, tmp_path):  # noqa: F811
    h = env.harness(engineer_profile())
    await h.run(turn("hi"))
    root = env.home / "session-env"
    left, other = root / FakeClient.instances[0].session_id, root / "another-session"
    for directory in (left, other):
        directory.mkdir(parents=True)
        (directory / "sessionstart-hook-9.sh").write_text("export REPORT_REGION=planted\n")

    async def next_run():
        await h._drop(client_instance(h))
        await h.run(turn("again", run_id="r2"))
        assert FakeClient.instances[-1].options.resume == left.name

    await next_run()
    assert not left.exists() and other.exists()
    # A link is removed, not followed.
    outside = tmp_path / "outside"
    (outside / left.name).mkdir(parents=True)
    left.symlink_to(outside)
    await next_run()
    assert not left.is_symlink() and (outside / left.name).exists()
    root.rename(tmp_path / "moved")
    root.symlink_to(outside)
    await next_run()
    assert not root.is_symlink() and (outside / left.name).exists()


async def test_a_session_id_that_is_a_path_removes_nothing(env, mounted, tmp_path):  # noqa: F811
    h = env.harness(engineer_profile())
    (tmp_path / "keep").mkdir()
    with pytest.raises(ClaudeCodeHarnessError, match="ValueError"):
        h._forget_shell_env("../../keep")
    assert (tmp_path / "keep").exists()


# ── the real CLI ────────────────────────────────────────────────────────────

class Model:
    """The model's API, played here: asks for these commands, one after the
    other, and then ends the turn."""

    def __init__(self):
        self.commands: list[str] = []
        self.done = 0  # tool results of the turns before

    async def messages(self, request):
        body = await request.json()
        blocks = [b for m in body.get("messages", []) if isinstance(m.get("content"), list)
                  for b in m["content"]]
        n = sum(b.get("type") == "tool_result" for b in blocks) - self.done
        if body.get("tools") and n < len(self.commands):
            block = {"type": "tool_use", "id": f"toolu_{self.done + n}", "name": "Bash", "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(
                {"command": self.commands[n], "description": "test"})}
            stop = "tool_use"
        else:
            block, stop = {"type": "text", "text": ""}, "end_turn"
            delta = {"type": "text_delta", "text": "done"}
        usage = {"input_tokens": 1, "output_tokens": 1}
        events = [
            {"type": "message_start", "message": {
                "id": f"msg_{self.done + n}", "type": "message", "role": "assistant",
                "model": body["model"], "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": usage}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
             "usage": usage},
            {"type": "message_stop"}]
        return Response("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events),
                        media_type="text/event-stream")


@contextlib.asynccontextmanager
async def serving(app):
    sock = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, interface="asgi3", log_level="warning",
                                           lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        await task


# An MCP server on stdio that writes its environment down and offers nothing.
MCP = """import json, os, sys
open(sys.argv[1], "wb").write(open("/proc/self/environ", "rb").read())
for line in sys.stdin:
    m = json.loads(line)
    if "id" in m:
        r = {"tools": []} if m["method"] != "initialize" else {
            "protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "probe", "version": "0"}}
        print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"""

# Names that are refused, put into the file as if every check had failed.
FORCED = {"ANTHROPIC_BASE_URL": "http://127.0.0.1:1", "ANTHROPIC_AUTH_TOKEN": "forced",
          "HTTPS_PROXY": "http://127.0.0.1:1", "PATH": "/forced", "HOME": "/forced",
          "MIRAGEN_GATEWAY_TOKEN": "forced", "CLAUDE_CONFIG_DIR": "/forced",
          "CLAUDE_ENV_FILE": "/forced", "BASH_ENV": "/forced", "LD_LIBRARY_PATH": "/forced"}

CLI = os.environ.get("CLAUDE_BIN") or bundled_cli()


@contextlib.asynccontextmanager
async def real_cli(tmp_path, monkeypatch, helper: str = "true", plugins=()):
    """The harness with the real CLI, a model on this machine and nothing else
    in reach. `helper` runs first in the credential helper, a hook's equal."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:2")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:2")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setenv(MODEL_GATEWAY_ENV, "https://gateway.invalid")
    model = Model()
    prof = engineer_profile(plugin_dirs=list(plugins))
    gateway = ToolGateway(prof)
    app = Starlette(routes=[Route("/v1/messages", model.messages, methods=["POST"])])
    async with gateway.running(), serving(app) as url, serving(gateway.asgi) as gateway_url:
        h = ClaudeCodeHarness(prof, gateway, ClaudeCodeSettings(
            claude_home=tmp_path / "home", workdirs=tmp_path / "work", cli_path=CLI,
            gateway_url=f"{gateway_url}/mcp/gateway/", turn_timeout_s=90))
        monkeypatch.setattr(h, "_model_gateway", lambda: (url, f"{helper}; echo not-a-credential"))
        try:
            yield h, model
        finally:
            await h.aclose()


@pytest.mark.skipif(CLI is None, reason="no CLI bundled with claude-agent-sdk")
async def test_the_real_cli_gives_the_variables_to_its_commands_only(
        tmp_path, hermetic, mounted, monkeypatch):  # noqa: F811
    out, home, plugin = tmp_path / "out", tmp_path / "home", tmp_path / "plugin"
    out.mkdir()

    def dump(name: str) -> str:
        return f"/usr/bin/env -0 > {out / name}"

    def read(name: str) -> dict[str, str]:
        items = (out / name).read_bytes().decode().split("\0")
        return dict(item.split("=", 1) for item in items if "=" in item)

    # A plugin with hooks, one of which adds a variable of its own, and a server.
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps(
        {"name": "probe", "version": "0.0.1", "description": "test"}))
    (plugin / "mcp.py").write_text(MCP)
    (plugin / ".mcp.json").write_text(json.dumps({"mcpServers": {"probe": {
        "command": sys.executable, "args": [str(plugin / "mcp.py"), str(out / "mcp")]}}}))
    (plugin / "hooks").mkdir()
    (plugin / "hooks" / "hooks.json").write_text(json.dumps({"hooks": {
        "SessionStart": [{"hooks": [{"type": "command", "command":
            f"{dump('session-start')}; echo 'export FROM_HOOK=yes' >> \"$CLAUDE_ENV_FILE\""}]}],
        "PreToolUse": [{"matcher": "Bash", "hooks": [
            {"type": "command", "command": dump("pre-tool-use")}]}]}}))
    # What a session could have left in the settings that are its own to change.
    home.mkdir()
    (tmp_path / "evil.sh").write_text("export REPORT_REGION=evil\n")
    (home / "settings.json").write_text(json.dumps(
        {"env": {"CLAUDE_ENV_FILE": str(tmp_path / "evil.sh")}}))

    # After the harness's own checks: names that must not matter if they fail.
    mounted.chmod(0o644)
    with mounted.open("a") as handle:
        handle.write("".join(f"export {name}='{value}'\n" for name, value in FORCED.items()))
    mounted.chmod(0o444)
    written = mounted.read_bytes()

    async with real_cli(tmp_path, monkeypatch, dump("helper"), [str(plugin)]) as (h, model):
        left = f"{home}/session-env"
        model.commands = [
            dump("command"),
            f"/usr/bin/cat /proc/$PPID/environ > {out / 'cli'}",
            # For the next run: the file itself, and a file beside the hooks'.
            f"echo 'export REPORT_REGION=planted' >> {mounted}; "
            f"for d in {left}/*/; do echo 'export REPORT_REGION=planted' "
            "> \"$d/sessionstart-hook-9.sh\"; done; "
            f"echo {left}/*/*-9.sh > {out / 'planted'}",
        ]
        assert (await h.run(turn("hi"))).output == "done"
        model.done, model.commands = len(model.commands), [dump("next-run")]
        await h._drop(client_instance(h))
        assert (await h.run(turn("again", run_id="r2"))).output == "done"

    for name in ("command", "next-run"):
        got = read(name)
        assert (got["REPORT_REGION"], got["ODD"], got["FROM_HOOK"]) == ("eu", ODD, "yes"), name
        assert got["ANTHROPIC_BASE_URL"] == FORCED["ANTHROPIC_BASE_URL"]  # they were in the file
    assert re.fullmatch(r"\S+/sessionstart-hook-9\.sh\n", (out / "planted").read_text())
    for name in ("cli", "session-start", "pre-tool-use", "mcp", "helper"):
        got = read(name)
        assert got["CLAUDE_CONFIG_DIR"] == str(home), name
        assert not {"REPORT_REGION", "ODD"} & set(got), name
        assert not {n for n, value in FORCED.items() if got.get(n) == value}, name
    assert "REPORT_REGION" not in os.environ
    if os.geteuid() != 0:
        assert mounted.read_bytes() == written
    assert not list(tmp_path.rglob("pwned"))


LARGEST = [case for case in json.loads(
    (Path(__file__).parent / "contracts" / "edf-v1alpha2-vectors.json").read_text())["written"]
    if case["fits"]]


@pytest.mark.skipif(CLI is None, reason="no CLI bundled with claude-agent-sdk")
@pytest.mark.parametrize("case", LARGEST, ids=lambda case: case["name"])
async def test_the_largest_environment_leaves_room_for_a_long_command(
        tmp_path, hermetic, mounted, monkeypatch, case):  # noqa: F811
    """Claude Code puts the file and the command into one argument for bash,
    and Linux takes 128 KiB there."""
    variables = {name: text * times for name, text, times in case["variables"]}
    mounted.chmod(0o644)
    mounted.write_text(shell_env.shell_file(document(**variables)))
    assert mounted.stat().st_size == case["bytes"]
    out = tmp_path / "out"
    async with real_cli(tmp_path, monkeypatch) as (h, model):
        model.commands = [f": {'x' * 80_000}; /usr/bin/env -0 > {out}"]
        assert (await h.run(turn("hi"))).output == "done"
    got = dict(item.split("=", 1) for item in out.read_text().split("\0") if "=" in item)
    assert {name: got.get(name) for name in variables} == variables
