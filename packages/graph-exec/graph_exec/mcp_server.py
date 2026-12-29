"""graph-exec as an MCP server, for harnesses that cannot run a graph
themselves. One tool, `run_graph`; what it can do is in graph_exec.local.

    graph-exec-mcp --root /path/to/project

The harness sees one call, whatever is in the graph: its own permission rules,
hooks and log do not see the calls inside.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import re
import signal
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from graph_exec import DirSpill, GraphError, GraphResult, Limits, __version__, help_text, input_schema
from graph_exec.local.config import Config, ConfigError, load
from graph_exec.local.paths import REFUSED, Paths
from graph_exec.local.tools import TOKEN_ENV, LocalTools
from graph_exec.runner import run_graph

TOOL = "run_graph"
RECORD = "graph-exec/run"  # in the result's _meta: times, digests, outcomes
MAX_GRAPHS = 4  # that run at the same time; the others wait
KEPT_BYTES = 256_000_000  # what the kept outputs of one set of roots may take


class Service:
    """The graphs of one server."""

    def __init__(self, tools: LocalTools, limits: Limits, spill: DirSpill) -> None:
        self.tools, self.limits, self.spill = tools, limits, spill
        self._running: set[asyncio.Task[GraphResult]] = set()
        self._turns = asyncio.Semaphore(MAX_GRAPHS)
        self._closing = False
        # Made once: a definition that changes makes the host pay for its
        # whole prompt again.
        self.tool = types.Tool(
            name=TOOL, description=f"{help_text(limits)}\nTools:\n{tools.about()}",
            inputSchema=input_schema(tools.names),
            annotations=types.ToolAnnotations(
                title="Run a graph of tool calls", readOnlyHint=tools.read_only,
                destructiveHint=not tools.read_only, openWorldHint=False))

    async def run(self, spec: Mapping[str, Any]) -> types.CallToolResult:
        if self._closing:
            return _answer("the server is stopping; nothing was run", wrong=True)
        # In a task of its own: the SDK cancels its handler over and over, and
        # the calls that run have to be stopped once, in order.
        task = asyncio.create_task(self._graph(spec))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        try:
            result = await asyncio.shield(task)
        except GraphError as exc:
            return _answer(str(exc), wrong=True)
        except asyncio.CancelledError:
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.wait({task})
            raise
        return _answer(result.text, record=result.to_dict())

    async def _graph(self, spec: Mapping[str, Any]) -> GraphResult:
        async with self._turns:
            return await run_graph(spec, self.tools, self.limits, spill=self.spill)

    async def close(self) -> None:
        """Stop every graph, and return when all they started has ended."""
        self._closing = True
        while self._running:
            for task in self._running:
                task.cancel()
            await asyncio.wait(set(self._running))

    def server(self) -> Server[Any, Any]:
        server: Server[Any, Any] = Server("graph-exec", version=__version__)

        @server.list_tools()
        async def list_tools() -> list[types.Tool]:
            return [self.tool]

        # The engine checks the input itself, and its errors say what to write.
        @server.call_tool(validate_input=False)
        async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
            if name != TOOL:
                return _answer(f"there is no tool '{name}'; there is {TOOL}", wrong=True)
            return await self.run(arguments)

        return server


def _answer(text: str, *, wrong: bool = False, record: dict[str, Any] | None = None) -> types.CallToolResult:
    """`wrong` only for a graph that did not run. A graph with a failed node
    did what it was asked to, and says what failed. The record is not
    structuredContent, which some hosts give the model beside the text."""
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=wrong,
                                _meta={RECORD: record} if record else None)


async def serve_stdio(service: Service) -> None:
    server, stopping = service.server(), asyncio.Event()
    for one in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(one, stopping.set)
    async with stdio_server() as (incoming, outgoing):
        serving = asyncio.create_task(
            server.run(incoming, outgoing, server.create_initialization_options()))
        told = asyncio.create_task(stopping.wait())
        await asyncio.wait({serving, told}, return_when=asyncio.FIRST_COMPLETED)
        await service.close()
        if stopping.is_set():
            # The SDK's reader sits in a blocking read of stdin and would keep
            # the process until the next line comes.
            sys.stdout.flush()
            os._exit(0)
        told.cancel()
        await serving


class Guard:
    """Only requests with the token get through."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app, self._expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            given = [value for name, value in scope["headers"] if name == b"authorization"]
            if len(given) != 1 or not hmac.compare_digest(given[0], self._expected):
                await PlainTextResponse("unauthorized", 401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class _Endpoint:
    def __init__(self, manager: StreamableHTTPSessionManager) -> None:
        self._manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._manager.handle_request(scope, receive, send)


def http_app(service: Service, token: str, hosts: Sequence[str]) -> ASGIApp:
    manager = StreamableHTTPSessionManager(
        service.server(), security_settings=TransportSecuritySettings(allowed_hosts=list(hosts)))

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        async with manager.run():  # when it ends, it cancels its requests and waits for them
            yield

    return Guard(Starlette(routes=[Route("/mcp", _Endpoint(manager))], lifespan=lifespan),
                 token)


def serve_http(service: Service, address: str) -> None:
    host, _, port = address.rpartition(":")
    token = os.environ.get(TOKEN_ENV, "")
    if not host or not port.isdigit():
        raise ConfigError("--http takes HOST:PORT, e.g. 127.0.0.1:8765")
    if len(token) < 24:
        raise ConfigError(f"--http needs a token of 24 characters or more in {TOKEN_ENV}: whoever "
                          "reaches the port can read what this server reads")
    names = {host, "127.0.0.1", "localhost"} if host in ("127.0.0.1", "localhost") else {host}
    app = http_app(service, token, [f"{name}:{port}" for name in sorted(names)])
    uvicorn.run(app, host=host.strip("[]"), port=int(port), timeout_graceful_shutdown=2)


def build(config: Config) -> Service:
    if not config.roots:
        here = Path.cwd().resolve()
        if Path.home().resolve().is_relative_to(here):
            raise ConfigError(f"started in {here}: say which folders may be read with --root")
        config = Config(**{**vars(config), "roots": (here,)})
    limits = Limits(result_chars=config.result_chars, graph_timeout_s=config.time_limit_s,
                    max_node_timeout_s=max(config.time_limit_s, Limits.max_node_timeout_s))
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "graph-exec"
    # A folder for each set of roots: one project's outputs are not another's.
    # And for each set of refused names: what was read before a name was
    # refused cannot be read again after that.
    roots = sorted(os.path.realpath(root) for root in config.roots)
    names = json.dumps([roots, sorted({*REFUSED, *config.refuse})])
    folder = cache / hashlib.sha256(names.encode()).hexdigest()[:16]
    try:
        tools = LocalTools(config, limits=limits, spill=folder)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    # Files are deleted here: only in folders that a server like this one made.
    if folder.is_symlink():
        raise ConfigError(f"{folder} is a link; this server keeps outputs there and deletes old ones")
    for old in cache.iterdir() if cache.is_dir() else ():
        if re.fullmatch("[0-9a-f]{16}", old.name) and not old.is_symlink():
            DirSpill(old, most_bytes=KEPT_BYTES).prune()
    return Service(tools, limits, DirSpill(folder, most_bytes=KEPT_BYTES))


def _in_reach(paths: Paths) -> str:
    """Why the agent could decide what the next start of this server does."""
    for ours in (__file__, sys.executable, sys.argv[0]):
        if os.path.lexists(ours) and paths.holds(Path(ours)):
            return (f"this server runs from {ours}, in a folder it reads, so the agent could "
                    "change it: install it outside")
    for folder in sys.path:
        if paths.holds(Path(folder).absolute() / "x"):
            return (f"Python looks for modules in {Path(folder).absolute()}, a folder this server reads, so the agent "
                    "could put its own there: take it out of PYTHONPATH, and start graph-exec-mcp, not python -m")
    return ""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graph-exec-mcp", description=(
        "An MCP server with one tool that runs a graph of calls. It only reads, unless the "
        "configuration allows commands."))
    parser.add_argument("--root", action="append", type=Path, default=[], metavar="DIR",
                        help="a folder it may read; can be repeated (default: the current one)")
    parser.add_argument("--config", type=Path, metavar="FILE", help="a TOML file, see the README")
    parser.add_argument("--http", metavar="HOST:PORT",
                        help=f"serve streamable HTTP at /mcp instead of stdio; needs {TOKEN_ENV}")
    asked = parser.parse_args(argv)
    try:
        config = load(asked.config) if asked.config else Config()
        if asked.root:
            config = Config(**{**vars(config), "roots": tuple(asked.root)})
        service = build(config)
        if why := _in_reach(service.tools.paths):
            raise ConfigError(why)
        tools = service.tools
        for what, why in (("without search", tools.no_search), ("without git", tools.no_git),
                          ("git runs without Landlock, so more can lead it out of the folders (see the README)",
                           tools.no_wall)):
            if why:
                print(f"graph-exec-mcp: {what}: {why}", file=sys.stderr)
        if asked.http:
            serve_http(service, asked.http)
        else:
            asyncio.run(serve_stdio(service))
    except ConfigError as exc:
        sys.exit(f"graph-exec-mcp: {exc}")


if __name__ == "__main__":
    main()
