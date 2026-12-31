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

from graph_exec import Limits, ToolCall, filters, run_graph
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
        Command("show", (sys.executable, "-c", show), (r"[\w/.;$() -]+",), ("-k", r"--n=\d+")),
        Command("plain", (sys.executable, "-c", show), read_only=True))))

    async def call(tool, *args):
        return await tools.call(ToolCall(tool, {"args": list(args)} if args else {}, "g", "n", None, ""))

    result = await call("plain")
    assert (result.status, result.text, result.reason) == ("ok", "[] None\n", "")
    result = await call("show", "-k", "$(id); x", "--n=12", "./...")  # no shell reads it
    assert (result.status, result.reason) == ("failed", "exit 4")
    assert result.text == "['-k', '$(id); x', '--n=12', './...'] None\n"
    for tool, arg in (("plain", "x"), ("plain", "-k"), ("plain", ""), ("show", "a\nb"), ("show", "a\n"),
                      ("show", "--config=x"), ("show", "-kx"), ("show", "--n=1x"), ("show", ""),
                      # A pattern for names fits these, too.
                      ("show", "--delete"), ("show", "tests/../../x"), ("show", ".."), ("show", "x/.."),
                      ("show", "a" * 201)):
        result = await call(tool, "-k", arg) if tool == "show" else await call(tool, arg)
        assert result.status == "denied" and not result.text, arg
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
    # What looks through it as it comes says when it has seen enough. Nothing is kept then.
    seen = []

    def sink(piece: bytes) -> bool:
        seen.append(len(piece))
        return sum(seen) < 500_000
    result = await asyncio.wait_for(procs.run([sys.executable, "-c", endless], cwd=tmp_path, env=dict(os.environ),
                                              keep=0, sink=sink), 60)
    assert (result.out, result.cut) == ("", True) and sum(seen) - seen[-1] < 500_000 <= sum(seen)


def test_the_file(tmp_path):
    config = load(write(tmp_path, """
        roots = ["project"]
        refuse = ["*.sqlite"]
        result_chars = 6000
        time_limit_s = 50
        log = "calls.jsonl"
        git_needs_landlock = true
        [commands.tests]
        argv = ["pytest", "-q"]
        args = ["tests/.*"]
        flags = ["-k"]
        read_only = true
    """))
    assert config.roots == (tmp_path / "project",) and config.log == tmp_path / "calls.jsonl"
    assert (config.refuse, config.result_chars, config.time_limit_s) == (("*.sqlite",), 6000, 50.0)
    assert config.git_needs_landlock and not load(write(tmp_path, "")).git_needs_landlock
    (tests,) = config.commands
    assert (tests.name, tests.argv, tests.read_only) == ("tests", ("pytest", "-q"), True)
    assert (tests.args, tests.flags) == (("tests/.*",), ("-k",))


async def test_a_pattern_that_takes_too_long_refuses(monkeypatch):
    """Found in review: it held up the whole server."""
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.5)
    slow = Command("x", ("x",), (r"tests/(\w+/?)+\.py",))
    assert await slow.refuses(["tests/a/b.py"]) is None
    beats, asked = 0, asyncio.create_task(slow.refuses(["tests/" + "a" * 60]))
    while not asked.done():
        await asyncio.sleep(0.01)
        beats += 1
    assert "could not be checked" in (await asked or "") and beats > 10


@pytest.mark.parametrize("text,says", [
    ("root = 'x'", "unknown setting root"),
    ("roots = 'x'", "roots is a list of texts"),
    ("result_chars = 10", "from 2,000 to 100,000"),
    ("time_limit_s = 0", "time_limit_s is a number of seconds"),
    ("git_needs_landlock = 1", "git_needs_landlock is true or false"),
    ("[commands.read]\nargv = ['x']", "choose another name"),
    ("[commands.x]", '"argv" is the command as a list'),
    ("[commands.x]\nargv = 'rm -r'", "argv is a list of texts"),
    ("[commands.x]\nargv = ['x']\nshell = true", "unknown setting shell"),
    ("[commands.x]\nargv = ['x']\nargs = ['(']", "commands.x: '(': "),
    ("[commands.x]\nargv = ['x']\nflags = ['a)(b']", "commands.x: 'a)(b': "),
    ("[commands.x]\nargv = ['x']\nargs = ['-k']", 'put \'-k\' into "flags"'),
    ("[commands.x]\nargv = ['x']\nread_only = 'yes'", "read_only is true or false"),
    ("roots = [", "graph.toml: "),
])
def test_a_file_with_a_mistake_is_refused(tmp_path, text, says):
    with pytest.raises(ConfigError, match=re.escape(says)):
        load(write(tmp_path, text))


@pytest.fixture
def places(tmp_path):
    """Ways to the file "real", each with something in a root on the way."""
    root, away = tmp_path / "project", tmp_path / "away"
    (root / "sub").mkdir(parents=True)
    away.mkdir()
    (away / "real").write_text("")
    (root / "in").write_text("")
    (root / "link").symlink_to(away / "real")
    (root / "folder").symlink_to(away)
    (away / "back").symlink_to("../project/in")
    (away / "chain").symlink_to(root / "link")
    (away / "fine").symlink_to("real")
    (tmp_path / "alias").symlink_to(root)
    return root


@pytest.mark.parametrize("name", [
    "project/in", "project/new", "project/link", "project/folder/real", "away/back", "away/chain", "alias/link",
    "project/sub/../../away/real",
])
def test_a_file_that_the_agent_could_change_is_refused(places, name):
    file = places.parent / name
    with pytest.raises(ConfigError, match="the agent could change it"):
        LocalTools(Config(roots=(places,), source=file))  # with or without commands
    with pytest.raises(ConfigError, match="the agent could change it"):
        LocalTools(Config(roots=(places,), log=file))


@pytest.mark.parametrize("name", ["away/real", "away/fine", "away/new", "project/../away/real"])
def test_a_file_that_it_could_not_change(places, name, monkeypatch):
    LocalTools(Config(roots=(places,), source=places.parent / name, log=places.parent / name))
    monkeypatch.chdir(places)
    LocalTools(Config(roots=(places,), source=Path("..") / name))
    with pytest.raises(ConfigError):
        LocalTools(Config(roots=(places,), source=Path("in")))


def script(path: Path, says: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"#!/bin/sh\necho {says}\n")
    path.chmod(0o755)


async def test_a_program_is_the_one_that_was_there_at_the_start(tmp_path, monkeypatch):
    """Else a harmless `wc` could become a program of the agent's."""
    root = tmp_path / "project"
    (root / ".venv/bin").mkdir(parents=True)
    script(tmp_path / "bin/count", "the real one")
    monkeypatch.chdir(root)
    monkeypatch.setenv("PATH", f"{root}/.venv/bin:.venv/bin:{tmp_path}/bin:{os.environ['PATH']}")

    async def run(name):
        tools = LocalTools(Config(roots=(root,), commands=(Command("count", (name, "x")),)))
        script(root / ".venv/bin/count", "from the project")
        return (await tools.call(ToolCall("count", {}, "g", "n", None, ""))).text.strip()

    assert await run("count") == "the real one"
    with pytest.raises(ConfigError, match="'count' is .*/project/.venv/bin/count, in a folder this server reads"):
        await run("count")
    monkeypatch.setenv("PATH", ".venv/bin")
    with pytest.raises(ConfigError, match="'count' is .*/project/.venv/bin/count, in a folder this server reads"):
        await run("count")
    with pytest.raises(ConfigError, match="commands.count: there is no program 'cuont' on the PATH"):
        await run("cuont")
    # Whoever writes the path out means that one.
    assert await run(".venv/bin/count") == await run(f"{root}/.venv/bin/count") == "from the project"


async def test_changes_of_two_graphs_do_not_overlap(tmp_path, monkeypatch):
    at_work, seen = [], []

    async def run(argv, **_):
        at_work.append(argv[1])
        seen.append(sorted(at_work))
        await asyncio.sleep(0.02)
        at_work.remove(argv[1])
        return procs.Done(0, "", "", False)

    monkeypatch.setattr(procs, "run", run)
    commands = (Command("change", ("true", "change")), Command("look", ("true", "look"), read_only=True))
    tools = LocalTools(Config(roots=(tmp_path,), commands=commands))
    results = await asyncio.gather(*(run_graph({"nodes": [
        {"id": f"{name}{i}", "tool": name} for i in range(3)]}, tools) for name in ("change", "look") * 3))
    assert all(result.ok for result in results) and ["change", "look"] in [sorted(set(one)) for one in seen]
    assert max(one.count("change") for one in seen) == 1 and max(one.count("look") for one in seen) > 1


@pytest.mark.parametrize("read_only", [True, False])
async def test_a_command_that_only_waited_did_not_run(tmp_path, monkeypatch, read_only):
    async def run(argv, **_):
        await asyncio.sleep(50)

    monkeypatch.setattr(procs, "run", run)
    (tmp_path / "project").mkdir()
    log = tmp_path / "calls.jsonl"
    tools = LocalTools(Config(roots=(tmp_path / "project",), log=log, commands=(
        Command("change", ("true",), read_only=read_only),)), limits=Limits(max_parallel=1))
    first = asyncio.create_task(run_graph({"nodes": [{"id": "a", "tool": "change"}]}, tools, graph_id="first"))
    while not log.exists():
        await asyncio.sleep(0.01)
    result = await run_graph({"nodes": [{"id": "b", "tool": "change", "timeout_s": 0.05}]}, tools, graph_id="second")
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert "it was stopped while it waited for its turn, and never ran" in result.text
    assert "may have" not in result.text and "second" not in log.read_text() and "first" in log.read_text()


@pytest.mark.parametrize("arg, says", [("a\0b", "cannot have a NUL"), ("a\ud800b", "half a character")])
async def test_an_argument_that_no_program_can_get(tmp_path, arg, says):
    tools = LocalTools(Config(roots=(tmp_path,), commands=(Command("look", ("true",), args=("(?s:.*)",)),)))
    for tool, args in (("look", {"args": [arg]}), *([("read", {"path": arg})] if says[0] == "h" else [])):
        result = await tools.call(ToolCall(tool, args, "g", "n", None, ""))
        assert result.status == "failed" and says in result.reason


async def test_one_call_is_one_line_in_the_record(tmp_path):
    (tmp_path / "project").mkdir()
    log = tmp_path / "calls.jsonl"
    tools = LocalTools(Config(roots=(tmp_path / "project",), log=log))
    strange = "a\u2028b\u0085c\u009b\ud800\r\n{"
    await tools.call(ToolCall("read", {"path": strange}, "g", "n", None, ""))
    lines = log.read_text(encoding="ascii").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["args"] == {"path": strange}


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
