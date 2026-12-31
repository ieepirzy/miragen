"""The MCP server as a harness meets it: a program that is started, spoken to
and stopped."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import socket
import sys
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from test_graph_local_commands import FAMILY, alive, pids

from graph_exec import GraphError, mcp_server
from graph_exec.local import git
from graph_exec.local.config import Command, Config, ConfigError
from graph_exec.local.tools import TOKEN_ENV
from graph_exec.mcp_server import RECORD, build, main

TOKEN = "a-token-that-is-made-up-for-tests"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "project"
    root.mkdir()
    (root / "a.txt").write_text("alpha\n")
    (root / "long.txt").write_text("line\n" * 5_000)
    (root / ".env").write_text("KEY=secret\n")
    (tmp_path / "family.py").write_text(FAMILY)
    argv = json.dumps([sys.executable, str(tmp_path / "family.py"), str(tmp_path)])
    (tmp_path / "graph.toml").write_text(f"[commands.family]\nargv = {argv}\n")
    return root


def command(project: Path, *more: str) -> StdioServerParameters:
    env = {**os.environ, "XDG_CACHE_HOME": str(project.parent / "cache"), "PYTHONUNBUFFERED": "1"}
    return StdioServerParameters(command=sys.executable, env=env, cwd=project,
                                 args=["-P", "-m", "graph_exec.mcp_server", "--root", str(project), *more])


@contextlib.asynccontextmanager
async def connected(project: Path, *more: str):
    async with stdio_client(command(project, *more)) as (read, write), \
            ClientSession(read, write) as session:
        await session.initialize()
        yield session


def text(result: types.CallToolResult) -> str:
    (block,) = result.content
    assert isinstance(block, types.TextContent)
    return block.text


READ = {"id": "a", "tool": "read", "args": {"path": "a.txt"}}


async def test_a_graph_over_stdio(project):
    async with connected(project) as session:
        (tool,) = (await session.list_tools()).tools
        assert tool.name == "run_graph" and tool.annotations and tool.annotations.readOnlyHint
        assert tool.annotations.destructiveHint is False
        assert (await session.list_tools()).tools == [tool]

        result = await session.call_tool("run_graph", {"nodes": [
            READ, {"id": "b", "tool": "read", "args": {"path": ".env"}}]})
        assert not result.isError and result.structuredContent is None
        assert text(result) == "denied: b (.env: this server does not read '.env')\nok: a\n\n== a\nalpha\n"
        assert result.meta and [n["status"] for n in result.meta[RECORD]["nodes"]] == ["ok", "denied"]

        result = await session.call_tool("run_graph", {"nodes": [{"id": "a", "tool": "reed"}]})
        assert result.isError and "Nothing was run" in text(result)
        assert (await session.call_tool("run_graph", {})).isError
        assert (await session.call_tool("other", {"nodes": [READ]})).isError


async def test_what_was_cut_can_be_read_with_the_next_graph(project):
    async with connected(project) as session:
        result = text(await session.call_tool("run_graph", {"nodes": [
            {"id": "a", "tool": "read", "args": {"path": "long.txt"}}]}))
        assert len(result) <= 8_000
        kept = result.partition("all of it: ")[2].partition(" ...]")[0]
        again = await session.call_tool("run_graph", {"nodes": [
            {"id": "a", "tool": "read", "args": {"path": kept, "offset": 4_999}}]})
        assert text(again).endswith("== a\nline\nline\n")


async def test_a_command_makes_the_tool_one_that_may_change_things(project):
    async with connected(project, "--config", str(project.parent / "graph.toml")) as session:
        (tool,) = (await session.list_tools()).tools
        assert tool.annotations and tool.annotations.readOnlyHint is False
        assert tool.annotations.destructiveHint is True and "family {}: runs" in (tool.description or "")


FAMILY_GRAPH = {"nodes": [{"id": "a", "tool": "family"}]}


async def test_a_cancelled_request_ends_what_it_started(project):
    async with connected(project, "--config", str(project.parent / "graph.toml")) as session:
        asked = asyncio.create_task(session.call_tool("run_graph", FAMILY_GRAPH))
        started = await pids(project.parent, 3)
        number = session._request_id - 1
        await session.send_notification(types.ClientNotification(types.CancelledNotification(
            params=types.CancelledNotificationParams(requestId=number))))
        await gone(started)
        with contextlib.suppress(Exception):
            await asked  # the SDK answers a cancelled request with an error
        # The server is still there.
        assert not (await session.call_tool("run_graph", {"nodes": [READ]})).isError


async def gone(started: list[int]) -> None:
    ends = time.monotonic() + 10
    while any(alive(pid) for pid in started):
        assert time.monotonic() < ends, "something the server started is still running"
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("how", ["SIGTERM", "SIGINT", "end of input"])
async def test_a_server_that_is_stopped_leaves_nothing_running(project, how):
    parameters = command(project, "--config", str(project.parent / "graph.toml"))
    server = await asyncio.create_subprocess_exec(
        parameters.command, *parameters.args, env=parameters.env, cwd=project,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    assert server.stdin
    for message in (
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": types.LATEST_PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {"name": "run_graph", "arguments": FAMILY_GRAPH}},
    ):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
    started = await pids(project.parent, 3)
    if how == "end of input":
        server.stdin.close()
    else:
        server.send_signal(getattr(signal, how))
    async with asyncio.timeout(15):
        assert await server.wait() == 0
    assert not any(alive(pid) for pid in started)


@contextlib.asynccontextmanager
async def serving(project: Path, *more: str):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    parameters = command(project, "--http", f"127.0.0.1:{port}", *more)
    server = await asyncio.create_subprocess_exec(
        parameters.command, *parameters.args, env={**(parameters.env or {}), TOKEN_ENV: TOKEN},
        cwd=project, stderr=asyncio.subprocess.DEVNULL)
    try:
        for _ in range(500):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            await asyncio.sleep(0.02)
        yield port, server
    finally:
        if server.returncode is None:
            server.terminate()
        async with asyncio.timeout(15):
            await server.wait()


async def test_http_takes_only_the_token(project):
    async with serving(project) as (port, _):
        url = f"http://127.0.0.1:{port}/mcp"
        hello = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": types.LATEST_PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}}
        accept = {"Accept": "application/json, text/event-stream"}
        right = {**accept, "Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(trust_env=False) as client:
            for wrong in ({}, {"Authorization": "Bearer x"}, {"Authorization": f"Bearer {TOKEN}x"},
                          {"Authorization": TOKEN}):
                assert (await client.post(url, json=hello, headers={**accept, **wrong})).status_code == 401
            two = [*right.items(), ("Authorization", "Bearer x")]
            for headers in (two, two[::-1], [*right.items(), ("Authorization", f"Bearer {TOKEN}")]):
                assert (await client.post(url, json=hello, headers=headers)).status_code == 401
            assert (await client.post(url, json=hello, headers=right)).status_code == 200
            # A web page that points its own name at this address.
            assert (await client.post(url, json=hello, headers={**right, "Host": "evil.example"})
                    ).status_code == 421
            assert (await client.post(url, json=hello, headers={**right, "Origin": "http://evil.example"})
                    ).status_code == 403


async def test_a_graph_over_http_and_a_stop_in_the_middle(project):
    config = str(project.parent / "graph.toml")
    async with serving(project, "--config", config) as (port, server):
        async with httpx.AsyncClient(trust_env=False, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
            with contextlib.suppress(Exception):  # the connection breaks when the server stops
                async with streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=client) \
                        as (read, write, _), ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool("run_graph", {"nodes": [READ]})
                    assert text(result) == "ok: a\n\n== a\nalpha\n"
                    asked = asyncio.create_task(session.call_tool("run_graph", FAMILY_GRAPH))
                    started = await pids(project.parent, 3)
                    server.terminate()
                    async with asyncio.timeout(15):
                        await server.wait()
                    asked.cancel()
        assert server.returncode is not None
        await gone(started)


def test_http_needs_a_token(project, monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit, match="needs a token of 24 characters"):
        main(["--root", str(project), "--http", "127.0.0.1:1"])
    monkeypatch.setattr(uvicorn, "run", lambda *args, **more: pytest.fail("it was started"))
    monkeypatch.setenv(TOKEN_ENV, "x" * 23)
    with pytest.raises(SystemExit, match="needs a token of 24 characters"):
        main(["--root", str(project), "--http", "127.0.0.1:1"])
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    with pytest.raises(SystemExit, match="HOST:PORT"):
        main(["--root", str(project), "--http", "8080"])
    with pytest.raises(SystemExit, match="every root must be a folder"):
        main(["--root", str(project / "none")])


def test_a_home_folder_is_no_default(project, monkeypatch):
    (project / "home").mkdir()
    (project.parent / "link").symlink_to(project / "home")
    for home, here in (("project", "project"), ("project/home", "project"), ("link", "project/home"),
                       ("link", "project")):
        monkeypatch.setenv("HOME", str(project.parent / home))
        monkeypatch.chdir(project.parent / here)
        with pytest.raises(ConfigError, match="say which folders"):
            build(Config())
    assert build(Config(roots=(project,))).tools.read_only
    monkeypatch.setenv("HOME", str(project / "home"))
    (project.parent / "away").mkdir()
    monkeypatch.chdir(project.parent / "away")
    assert build(Config()).tools.read_only


async def test_only_so_many_graphs_run_at_once(project, monkeypatch):
    running, most, waiting = 0, 0, asyncio.Event()

    async def slow(*_, **__):
        nonlocal running, most
        running += 1
        most = max(most, running)
        try:
            await waiting.wait()
        finally:
            running -= 1
        raise GraphError(["done"])

    monkeypatch.setattr(mcp_server, "run_graph", slow)
    service = build(Config(roots=(project,)))
    graphs = [asyncio.create_task(service.run({})) for _ in range(9)]
    await asyncio.sleep(0.05)
    assert running == mcp_server.MAX_GRAPHS
    waiting.set()
    assert all(result.isError for result in await asyncio.gather(*graphs)) and most == mcp_server.MAX_GRAPHS
    waiting.clear()
    graphs = [asyncio.create_task(service.run({})) for _ in range(9)]
    await asyncio.sleep(0.05)
    async with asyncio.timeout(5):
        await service.close()  # also those that wait
        await asyncio.gather(*graphs, return_exceptions=True)
    assert running == 0


async def test_the_operators_time_limit(project):
    sleep = Command("sleep", (sys.executable, "-c", "import time; time.sleep(60)"))
    service = build(Config(roots=(project,), commands=(sleep,), time_limit_s=1))
    result = await service.run({"nodes": [{"id": "a", "tool": "sleep"}, READ | {"id": "b", "needs": ["a"]}]})
    assert text(result).startswith("may have been done: a\ntimeout: a (the graph is over its limit of 1 s; ")


def test_the_definition_stays_the_same(project):
    config = Config(roots=(project,), commands=(Command("tests", (sys.executable, "-V")),))
    first, second = build(config), build(config)
    assert first.tool == second.tool
    schema = first.tool.inputSchema["properties"]["nodes"]["items"]["properties"]["tool"]
    assert schema["enum"] == sorted(first.tools.names)


def test_kept_outputs_of_other_projects_are_apart(project):
    other = project.parent / "other"
    other.mkdir()
    folders = {build(Config(roots=roots)).tools.paths.also_read
               for roots in ((project,), (other,), (project, other))}
    assert len(folders) == 3


async def test_what_was_kept_before_a_name_was_refused_is_not_read_after_that(project):
    graph = {"nodes": [{"id": "a", "tool": "read", "args": {"path": "long.txt"}}]}
    kept = text(await build(Config(roots=(project,))).run(graph)).partition("all of it: ")[2].partition(" ...]")[0]
    again = {"nodes": [{"id": "a", "tool": "read", "args": {"path": kept}}]}
    assert text(await build(Config(roots=(project,))).run(again)).startswith("ok: a")
    later = build(Config(roots=(project,), refuse=("long.txt",)))
    assert text(await later.run(again)).startswith("denied: a")


def test_what_is_kept_has_an_end(project, monkeypatch):
    monkeypatch.setattr(mcp_server, "KEPT_BYTES", 25_000)
    service = build(Config(roots=(project,)))
    paths = [Path(service.spill(str(i) * 10_000) or "") for i in range(5)]
    for path in paths[:-1]:
        os.utime(path, (1, 1)) if path.exists() else None
    assert sum(path.stat().st_size for path in service.spill.root.iterdir()) <= 25_000 and paths[-1].exists()
    assert service.spill("x" * 25_001) is None and paths[-1].exists()  # not at the price of all others
    old = service.spill.root / "old.txt"
    old.write_text("")
    os.utime(old, (1, 1))
    # Any server cleans up after all of them, and only after them.
    away = project.parent / "documents"
    others = [away / "thesis.txt", service.spill.root.parent / "notes/x.txt"]
    for other in others:
        other.parent.mkdir()
        other.write_text("mine")
        os.utime(other, (1, 1))
    (service.spill.root.parent / ("0" * 16)).symlink_to(away)
    (project.parent / "other").mkdir()
    build(Config(roots=(project.parent / "other",)))
    assert not old.exists() and paths[-1].exists() and all(other.exists() for other in others)


@pytest.mark.parametrize("cache", ["project/cache", "in", "cache"])
def test_the_folder_for_kept_outputs_is_out_of_reach(project, monkeypatch, cache):
    """What lies there is deleted one day, and can be read."""
    (project.parent / "in").symlink_to(project)
    folder = Path(build(Config(roots=(project,))).spill.root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(project.parent / cache))
    if cache == "cache":
        folder.parent.mkdir(parents=True)
        folder.symlink_to(project.parent)
    with pytest.raises(ConfigError, match="is a link" if cache == "cache" else "set XDG_CACHE_HOME"):
        build(Config(roots=(project,)))


def test_it_says_why_there_is_no_search(project, monkeypatch, capsys):
    async def serve(service):
        assert "search" not in service.tools.names

    monkeypatch.setattr(mcp_server, "serve_stdio", serve)
    monkeypatch.setenv("PATH", str(project))
    main(["--root", str(project)])
    assert "without search: rg (ripgrep) is not installed" in capsys.readouterr().err
    (project / "rg").write_text("#!/bin/sh\n")
    (project / "rg").chmod(0o755)
    main(["--root", str(project)])
    assert f"without search: {project}/rg is in a folder this server reads" in capsys.readouterr().err


def test_it_says_what_git_goes_without(project, monkeypatch, capsys):
    async def serve(service):
        return None

    monkeypatch.setattr(mcp_server, "serve_stdio", serve)
    monkeypatch.setattr(git, "starts", lambda program: "")
    main(["--root", str(project)])
    assert "git" not in capsys.readouterr().err
    monkeypatch.setattr(git, "starts", lambda program: "only Linux has it")
    main(["--root", str(project)])
    said = capsys.readouterr().err
    assert "git runs without Landlock" in said and "README" in said and said.strip().endswith("only Linux has it")
    (file := project.parent / "graph.toml").write_text(f"roots = [{str(project)!r}]\ngit_needs_landlock = true\n")
    main(["--config", str(file)])
    said = capsys.readouterr().err
    assert "without git: git_needs_landlock is set" in said and "git runs without" not in said
    monkeypatch.setenv("PATH", str(project))
    main(["--root", str(project)])
    said = capsys.readouterr().err
    assert "without git: git is not installed" in said and "Landlock" not in said


def test_a_server_does_not_run_from_a_folder_it_reads(project):
    with pytest.raises(SystemExit, match="install it outside"):
        main(["--root", str(Path(mcp_server.__file__).parents[1])])


@pytest.mark.parametrize("what", ["python", "script", "a link to the script"])
def test_nor_with_a_python_or_a_script_in_one(project, tmp_path, monkeypatch, what):
    (there := tmp_path / "outside").write_text("")
    (ours := project / "bin").symlink_to(there) if "link" in what else (ours := project / "bin").write_text("")
    monkeypatch.setattr(sys, "argv" if "script" in what else "executable", [str(ours)] if "script" in what else str(ours))
    with pytest.raises(SystemExit, match=re.escape(f"runs from {ours}, in a folder it reads")):
        main(["--root", str(project)])


@pytest.mark.parametrize("entry", ["", ".", "{project}", "{project}/not/there", "{link}"])
def test_nor_with_modules_from_one(project, tmp_path, monkeypatch, entry):
    (link := tmp_path / "link").symlink_to(project)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "path", [*sys.path, entry.format(project=project, link=link)])
    with pytest.raises(SystemExit, match="Python looks for modules in .* start graph-exec-mcp, not python -m"):
        main(["--root", str(project)])


async def test_it_starts_beside_a_folder_it_reads(project, tmp_path):
    """And `python -m` in the project does not: it looks there first."""
    for more, says in ((["-P"], ""), ([], "Python looks for modules in")):
        started = command(project)
        done = await asyncio.create_subprocess_exec(
            sys.executable, *more, *[arg for arg in started.args if arg != "-P"], cwd=project, env=started.env,
            stdin=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        said = (await done.communicate())[1].decode()
        assert (done.returncode, says in said) == (1 if says else 0, True), said
