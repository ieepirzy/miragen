"""The dispatcher of the MCP server.

The harness that calls the server sees one call, so nothing of its own rules
applies to what is inside. This is the only gate there is: it allows what is
written here and in the operator's file, and nothing else.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections.abc import Mapping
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
              "path:line:text; files: true gives only paths",
    "git": f"git {{args, cwd?}}: read-only {', '.join(git.COMMANDS)}; e.g. "
           '{"args":["log","--oneline","-5"]}',
}


class LocalTools:
    def __init__(self, config: Config, *, limits: Limits = DEFAULT, spill: Path | None = None) -> None:
        self.paths = Paths(config.roots, refuse=config.refuse, also_read=spill)
        self.limits = limits
        self.commands: Mapping[str, Command] = {one.name: one for one in config.commands}
        source = config.source and Path(os.path.realpath(config.source))
        if self.commands and source and any(source.is_relative_to(root) for root in self.paths.roots):
            raise ConfigError(f"{source} allows commands and lies in a folder the agent works in, so "
                              "the agent could change it: move it out of there")
        self._rg, self._git = shutil.which("rg"), shutil.which("git")
        self._log = config.log
        self._env = {key: value for key, value in os.environ.items() if key != TOKEN_ENV}
        self._traits = {"read": ToolTraits(read_only=True, parameters=files.READ),
                        "list": ToolTraits(read_only=True, parameters=files.LIST)}
        if self._rg:
            self._traits["search"] = ToolTraits(read_only=True, parameters=files.SEARCH)
        if self._git:
            self._traits["git"] = ToolTraits(read_only=True, parameters=git.SCHEMA)
        for one in self.commands.values():
            self._traits[one.name] = ToolTraits(
                read_only=one.read_only, parameters=_COMMAND if one.args else _NO_ARGS)

    @property
    def names(self) -> list[str]:
        return list(self._traits)

    @property
    def read_only(self) -> bool:
        return all(traits.read_only for traits in self._traits.values())

    def about(self) -> str:
        """The tools, for the description the model gets."""
        lines = [_ABOUT[name] for name in self._traits if name in _ABOUT]
        lines += [f"{one.name} {'{args?}' if one.args else '{}'}: runs `{' '.join(one.argv)}`"
                  for one in self.commands.values()]
        return "\n".join(f"- {line}" for line in lines)

    # the Dispatcher
    def traits(self, tool: str) -> ToolTraits | None:
        return self._traits.get(tool)

    async def call(self, call: ToolCall) -> ToolResult:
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
                                 str(args.get("cwd") or ""), keep)
        if (command := self.commands.get(tool)) is not None:
            return await self._command(command, _strings(args.get("args")), keep)
        raise Refused(f"there is no tool '{tool}' here")

    async def _command(self, command: Command, more: list[str], keep: int) -> ToolResult:
        for arg in more:
            if not command.allows(arg):
                raise Refused(f"{command.name} does not take {arg!r}; its arguments must match: "
                              + (" or ".join(one.pattern for one in command.args) or "none"))
        done = await procs.run([*command.argv, *more], cwd=self.paths.home, env=self._env, keep=keep,
                               merge=True, stop_when_full=False)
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
        }, ensure_ascii=False)
        fd = os.open(self._log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", errors="replace") as out:
            out.write(line + "\n")


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(one, str) and "\0" not in one
                                              for one in value):
        raise Wrong('"args" is a list of texts, e.g. ["-k", "name"]')
    return value
