"""The dispatcher of the MCP server.

The harness that calls the server sees one call, so nothing of its own rules
applies to what is inside. This is the only gate there is: it allows what is
written here and in the operator's file, and nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from graph_exec.limits import DEFAULT, Limits
from graph_exec.local import files, git, procs
from graph_exec.local.config import Command, Config, ConfigError
from graph_exec.local.paths import Paths, Refused, Wrong
from graph_exec.protocol import ToolCall, ToolResult, ToolTraits

TOKEN_ENV = "GRAPH_EXEC_TOKEN"
_COMMAND = {"type": "object", "properties": {"args": {"type": "array", "items": {"type": "string"}}}}
_NO_ARGS = {"type": "object", "properties": {}}
_ABOUT = {
    "read": "read {path, offset?, limit?}: a text file; offset and limit in lines",
    "list": "list {path?, glob?, depth?}: files and folders/",
    "search": "search {pattern, path?, glob?, files?, ignore_case?, context?}: ripgrep, "
              "path:line:text; files: true gives only paths. Without binary files and what "
              ".gitignore names",
    "git": f"git {{args, cwd?}}: read-only {', '.join(git.COMMANDS)}; e.g. "
           '{"args":["log","--oneline","-5"]}',
}


class LocalTools:
    def __init__(self, config: Config, *, limits: Limits = DEFAULT, spill: Path | None = None) -> None:
        self.paths = Paths(config.roots, refuse=config.refuse, also_read=spill)
        self.limits = limits
        self.commands: Mapping[str, Command] = {one.name: one for one in config.commands}
        for file, move in ((config.source, "move it"), (config.log, "move it"),
                           (spill, "set XDG_CACHE_HOME to a folder")):
            if file and self.paths.holds(file):
                raise ConfigError(f"{file} is in a folder this server reads, or leads through one, "
                                  f"so the agent could change it: {move} outside")
        self._rg, self.no_search = self._find("rg", "rg (ripgrep)")
        self._git, self.no_git = self._find("git", "git")
        if self._git and self.paths.holds(Path(tempfile.gettempdir()) / "x"):
            # Its private folder would not be private.
            self._git, self.no_git = "", "the temporary folder is in a folder this server reads"
        self.no_wall = ""  # why git runs without Landlock
        if self._git:
            try:
                self.no_wall = git.starts(self._git)
                if self.no_wall and config.git_needs_landlock:
                    raise Wrong(f"git_needs_landlock is set, and there is none: {self.no_wall}")
            except Wrong as exc:
                self._git, self.no_git, self.no_wall = "", str(exc), ""
        # Looked up once: later the agent could have put another one in its place.
        self._starts = {one.name: self._program(one) for one in config.commands}
        self._log = config.log
        # For all graphs together; each one has a limit of its own, too.
        self._programs = asyncio.Semaphore(limits.max_parallel)
        self._changing = asyncio.Lock()  # what may change something runs alone
        self._env = {key: value for key, value in os.environ.items() if key != TOKEN_ENV}
        self._traits = {"read": ToolTraits(read_only=True, parameters=files.READ),
                        "list": ToolTraits(read_only=True, parameters=files.LIST)}
        if self._rg:
            self._traits["search"] = ToolTraits(read_only=True, parameters=files.SEARCH)
        if self._git:
            self._traits["git"] = ToolTraits(read_only=True, parameters=git.SCHEMA)
        for one in self.commands.values():
            self._traits[one.name] = ToolTraits(
                read_only=one.read_only, parameters=_COMMAND if one.args or one.flags else _NO_ARGS)

    def _find(self, name: str, what: str) -> tuple[str, str]:
        """Where a program is that a tool of ours needs, or why it goes without."""
        if (found := shutil.which(name)) is None:
            return "", f"{what} is not installed"
        if self.paths.holds(at := Path(found).absolute()):  # a project's own .venv/bin can be on the PATH
            return "", f"{at} is in a folder this server reads, so the agent could change it"
        return str(at), ""

    def _program(self, command: Command) -> str:
        """Where a command's program is."""
        name = command.argv[0]
        if "/" in name:
            return str(self.paths.home / name)  # that one was meant, wherever it is
        if (found := shutil.which(name)) is None:
            raise ConfigError(f"commands.{command.name}: there is no program '{name}' on the PATH")
        if self.paths.holds(at := Path(found).absolute()):
            raise ConfigError(f"commands.{command.name}: '{name}' is {at}, in a folder this server reads, so "
                              "the agent could change it. If you mean that one, write its path out")
        return str(at)

    @property
    def names(self) -> list[str]:
        return list(self._traits)

    @property
    def read_only(self) -> bool:
        return all(traits.read_only for traits in self._traits.values())

    def about(self) -> str:
        """The tools, for the description the model gets."""
        lines = [_ABOUT[name] for name in self._traits if name in _ABOUT]
        lines += [f"{one.name} {'{args?}' if one.args or one.flags else '{}'}: runs `{' '.join(one.argv)}`"
                  for one in self.commands.values()]
        return "\n".join(f"- {line}" for line in lines)

    # the Dispatcher
    def traits(self, tool: str) -> ToolTraits | None:
        return self._traits.get(tool)

    async def call(self, call: ToolCall) -> ToolResult:
        began = False
        try:
            async with self._turn(call.tool):
                began = True
                return await self._recorded(call)
        except asyncio.CancelledError:
            if began:
                raise
            return ToolResult("cancelled", reason="it was stopped while it waited for its turn, and never ran")

    @contextlib.asynccontextmanager
    async def _turn(self, tool: str) -> AsyncIterator[None]:
        """Until there is room for one more program, if this is to be one."""
        command = self.commands.get(tool)
        async with contextlib.AsyncExitStack() as held:
            if command is not None and not command.read_only:
                await held.enter_async_context(self._changing)
            if command is not None or tool in ("search", "git"):
                await held.enter_async_context(self._programs)
            yield

    async def _recorded(self, call: ToolCall) -> ToolResult:
        try:
            self._write(call, "started")
        except OSError as exc:
            # An operator who asked for a record is to have one of everything.
            return ToolResult("denied", reason="nothing is run while the operator's log cannot be "
                                               f"written ({exc.strerror or type(exc).__name__})")
        began, outcome = time.monotonic(), "unknown"
        try:
            try:
                result = await self._run(call.tool, call.args)
            except Refused as exc:
                result = ToolResult("denied", reason=str(exc))
            except Wrong as exc:
                result = ToolResult("failed", reason=str(exc))
            except UnicodeEncodeError:
                result = ToolResult("failed", reason="there is half a character in its arguments")
            except FileNotFoundError:
                result = ToolResult("failed", reason=f"there is no {call.args.get('path', 'such file')}")
            except OSError as exc:
                result = ToolResult("failed", reason=exc.strerror or type(exc).__name__)
            outcome = result.status
            return result
        finally:
            try:
                self._write(call, outcome, ms=round((time.monotonic() - began) * 1000))
            except OSError as exc:
                # Too late to refuse it, and what was done stays done: a call
                # that counts as failed might be made again.
                print(f"graph-exec-mcp: the end of {call.call_id} is not in the log: {exc}",
                      file=sys.stderr)

    async def _run(self, tool: str, args: Mapping[str, Any]) -> ToolResult:
        keep = self.limits.output_chars
        if tool == "read":
            return await files.read(self.paths, args, keep)
        if tool == "list":
            return await files.list_(self.paths, args)
        if tool == "search" and self._rg:
            return await files.search(self.paths, self._rg, self._env, args, keep)
        if tool == "git" and self._git:
            return await git.git(self.paths, self._git, _strings(args.get("args")),
                                 str(args.get("cwd") or "."), keep, wall=not self.no_wall)
        if (command := self.commands.get(tool)) is not None:
            return await self._command(command, _strings(args.get("args")), keep)
        raise Refused(f"there is no tool '{tool}' here")

    async def _command(self, command: Command, more: list[str], keep: int) -> ToolResult:
        if why := await command.refuses(more):
            raise Refused(why)
        done = await procs.run([self._starts[command.name], *command.argv[1:], *more], cwd=self.paths.home,
                               env=self._env, keep=keep, merge=True, stop_when_full=False)
        return ToolResult("ok" if done.code == 0 else "failed", done.out, cut=done.cut,
                          reason="" if done.code == 0 else f"exit {done.code}")

    def _write(self, call: ToolCall, event: str, **more: int) -> None:
        """A line when a call starts, and one with its outcome."""
        if self._log is None:
            return
        line = json.dumps({
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"), "call": call.call_id,
            "tool": call.tool, "event": event, **more,
            **({"args": call.args} if event == "started" else {}),
        })
        fd = os.open(self._log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "a", encoding="ascii") as out:
            out.write(line + "\n")


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(one, str) for one in value):
        raise Wrong('"args" is a list of texts, e.g. ["-k", "name"]')
    if any("\0" in one for one in value):
        raise Wrong("an argument cannot have a NUL character in it")
    return value
