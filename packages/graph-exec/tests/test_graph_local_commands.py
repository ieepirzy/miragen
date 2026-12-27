"""What an operator allows, and that nothing of it stays behind."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

from graph_exec import Limits, ToolCall, run_graph
from graph_exec.local import procs
from graph_exec.local.config import Command, Config, ConfigError, load
from graph_exec.local.tools import TOKEN_ENV, LocalTools


def write(tmp_path, text):
    path = tmp_path / "graph.toml"
    path.write_text(text)
    return path


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


async def pids(folder: Path, count: int) -> list[int]:
    """The ids the started programs wrote down, when all are there."""
    for _ in range(500):
        found = [path.read_text() for path in folder.glob("*.pid")]
        if len(found) == count and all(found):
            return [int(one) for one in found]
        await asyncio.sleep(0.02)
    raise AssertionError(f"{count} programs should have started: {found}")


# Starts a child in its group and one that leaves it, then sleeps.
FAMILY = """
import os, subprocess, sys, time
folder = sys.argv[1]
def note(name): open(f"{folder}/{name}.pid", "w").write(str(os.getpid()))
if len(sys.argv) == 2:
    subprocess.Popen([sys.executable, __file__, folder, "child"])
    subprocess.Popen([sys.executable, __file__, folder, "away"], start_new_session=True)
note(sys.argv[2] if len(sys.argv) > 2 else "first")
print("started", flush=True)
if len(sys.argv) > 2 or not os.path.exists(f"{folder}/leave"):
    time.sleep(60)
while len([n for n in os.listdir(folder) if n.endswith(".pid")]) < 3:
    time.sleep(0.01)
"""


@pytest.fixture
def family(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    program = tmp_path / "family.py"
    program.write_text(FAMILY)
    command = Command("family", (sys.executable, str(program), str(tmp_path)))
    return LocalTools(Config(roots=(root,), commands=(command,)))


GRAPH = {"nodes": [{"id": "a", "tool": "family"}, {"id": "b", "tool": "list"}]}


async def test_a_cancelled_command_leaves_nothing_running(family, tmp_path):
    task = asyncio.create_task(run_graph(GRAPH, family))
    started = await pids(tmp_path, 3)
    assert all(alive(pid) for pid in started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not any(alive(pid) for pid in started)


async def test_a_command_over_its_time_leaves_nothing_running(family, tmp_path):
    began = time.monotonic()
    result = await run_graph(GRAPH, family, Limits(node_timeout_s=1.5))
    assert [node.status for node in result.run.nodes] == ["timeout", "ok"]
    assert "it may have taken effect" in result.text
    assert not any(alive(pid) for pid in await pids(tmp_path, 3))
    assert time.monotonic() - began < 20


async def test_what_a_command_leaves_in_the_background_ends_with_it(family, tmp_path):
    (tmp_path / "leave").write_text("")
    began = time.monotonic()
    result = await run_graph(GRAPH, family)
    assert result.ok and "started" in result.text
    assert not any(alive(pid) for pid in await pids(tmp_path, 3))
    assert time.monotonic() - began < 20


async def test_a_command_and_its_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "not for the command")
    show = "import os, sys; print(sys.argv[1:], os.environ.get('GRAPH_EXEC_TOKEN')); sys.exit(len(sys.argv) - 1)"
    tools = LocalTools(Config(roots=(tmp_path,), commands=(
        Command("show", (sys.executable, "-c", show), (re.compile(r"[\w/.;$() -]+"), re.compile("-k"))),
        Command("plain", (sys.executable, "-c", show), read_only=True))))

    async def call(tool, *args):
        return await tools.call(ToolCall(tool, {"args": list(args)} if args else {}, "g", "n", None, ""))

    result = await call("plain")
    assert (result.status, result.text, result.reason) == ("ok", "[] None\n", "")
    result = await call("show", "-k", "$(id); x")  # no shell reads it
    assert (result.status, result.reason) == ("failed", "exit 2")
    assert result.text == "['-k', '$(id); x'] None\n"
    for tool, arg in (("plain", "x"), ("show", "a\nb"), ("show", "--config=x"), ("show", "")):
        result = await call(tool, arg)
        assert result.status == "denied" and not result.text
    assert tools.traits("plain").read_only and not tools.traits("show").read_only
    assert not tools.read_only
    assert LocalTools(Config(roots=(tmp_path,))).read_only


async def test_output_past_the_limit_is_dropped_and_the_command_goes_on(tmp_path):
    done = tmp_path / "done"
    code = f"print('x' * 300_000); open({str(done)!r}, 'w').close()"
    result = await procs.run([sys.executable, "-c", code], cwd=tmp_path, env=dict(os.environ),
                             keep=1_000, stop_when_full=False)
    assert (len(result.out), result.cut, result.code) == (1_000, True, 0) and done.exists()
    endless = "while True: print('x' * 1000)"
    result = await procs.run([sys.executable, "-c", endless], cwd=tmp_path, env=dict(os.environ),
                             keep=50_000)
    assert len(result.out) == 50_000 and result.cut


def test_the_file(tmp_path):
    config = load(write(tmp_path, """
        roots = ["project"]
        refuse = ["*.sqlite"]
        result_chars = 6000
        time_limit_s = 50
        log = "calls.jsonl"
        [commands.tests]
        argv = ["pytest", "-q"]
        args = ["-k", "tests/.*"]
        read_only = true
    """))
    assert config.roots == (tmp_path / "project",) and config.log == tmp_path / "calls.jsonl"
    assert (config.refuse, config.result_chars, config.time_limit_s) == (("*.sqlite",), 6000, 50.0)
    (tests,) = config.commands
    assert (tests.name, tests.argv, tests.read_only) == ("tests", ("pytest", "-q"), True)
    assert tests.allows("-k") and tests.allows("tests/x.py") and not tests.allows("x tests/x.py")
    # A pattern for names that happens to match a flag does not allow the flag.
    names = Command("x", ("x",), (re.compile(r"[\w./-]+"),))
    assert names.allows("a-b/c.py") and not names.allows("--delete")


@pytest.mark.parametrize("text,says", [
    ("root = 'x'", "unknown setting root"),
    ("roots = 'x'", "roots is a list of texts"),
    ("result_chars = 10", "from 2,000 to 100,000"),
    ("time_limit_s = 0", "time_limit_s is a number of seconds"),
    ("[commands.read]\nargv = ['x']", "choose another name"),
    ("[commands.x]", '"argv" is the command as a list'),
    ("[commands.x]\nargv = 'rm -r'", "argv is a list of texts"),
    ("[commands.x]\nargv = ['x']\nshell = true", "unknown setting shell"),
    ("[commands.x]\nargv = ['x']\nargs = ['(']", "args: "),
    ("[commands.x]\nargv = ['x']\nread_only = 'yes'", "read_only is true or false"),
    ("roots = [", "graph.toml: "),
])
def test_a_file_with_a_mistake_is_refused(tmp_path, text, says):
    with pytest.raises(ConfigError, match=re.escape(says)):
        load(write(tmp_path, text))


def test_a_file_that_the_agent_could_change_is_refused(tmp_path):
    path = write(tmp_path, "[commands.x]\nargv = ['x']")
    with pytest.raises(ConfigError, match="the agent could change it"):
        LocalTools(Config(roots=(tmp_path,), source=path, commands=load(path).commands))
    (tmp_path / "project").mkdir()
    link = tmp_path.parent / f"{tmp_path.name}-link.toml"
    link.symlink_to(path)
    with pytest.raises(ConfigError):
        LocalTools(Config(roots=(tmp_path,), source=link, commands=load(path).commands))
    LocalTools(Config(roots=(tmp_path / "project",), source=path, commands=load(path).commands))


async def test_the_operators_record(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project/a").write_text("text\n")
    log = tmp_path / "calls.jsonl"
    tools = LocalTools(Config(roots=(tmp_path / "project",), log=log))
    graph = {"nodes": [{"id": "a", "tool": "read", "args": {"path": "a"}},
                       {"id": "b", "tool": "read", "args": {"path": "../calls.jsonl"}}]}
    await run_graph(graph, tools, graph_id="G")
    lines = sorted((json.loads(line) for line in log.read_text().splitlines()), key=lambda x: x["call"])
    assert [(x["call"], x["tool"], x["event"], x.get("args")) for x in lines] == [
        ("G:a", "read", "started", {"path": "a"}), ("G:a", "read", "ok", None),
        ("G:b", "read", "started", {"path": "../calls.jsonl"}), ("G:b", "read", "denied", None)]
    assert log.stat().st_mode & 0o777 == 0o600

    tools = LocalTools(Config(roots=(tmp_path / "project",), log=tmp_path / "no/such/folder"))
    result = await run_graph(graph, tools)
    assert [node.status for node in result.run.nodes] == ["denied", "denied"]
    assert "the operator's log cannot be written" in result.text


async def test_a_change_counts_as_made_when_only_its_end_cannot_be_logged(tmp_path, capsys):
    (tmp_path / "project").mkdir()
    # The command takes the log's folder away: its own change is made, and
    # after that nothing can be written.
    (tmp_path / "logs").mkdir()
    code = f"import shutil; shutil.rmtree({str(tmp_path / 'logs')!r}); print('made')"
    command = Command("make", (sys.executable, "-c", code))
    tools = LocalTools(Config(roots=(tmp_path / "project",), commands=(command,), log=tmp_path / "logs/a.jsonl"))
    result = await run_graph({"nodes": [{"id": "a", "tool": "make"},
                                        {"id": "again", "tool": "make", "needs": ["a"], "when": "failed"}]}, tools)
    assert [node.status for node in result.run.nodes] == ["ok", "skipped"]
    assert "is not in the log" in capsys.readouterr().err
