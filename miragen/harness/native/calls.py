"""Serving a tool call: the way through the tool gateway, and what a plugin's
tool can do while it runs."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types

from miragen.harness.gateway import ToolGateway
from miragen.harness.native.api import Call, Scope
from miragen.harness.native.hooks import Notes, plugin_dir, state_name
from miragen.harness.native.log import Stopped
from miragen.harness.native.parts import PluginTool, exposed
from miragen.harness.threads import TOOL_THREADS

if TYPE_CHECKING:
    from miragen.harness.native.loop import Turn

FILE_MAX_BYTES = 8_000_000  # of one saved text

# The call being served, for the gateway's "it starts" and for a plugin's tool:
# the gateway runs a call in a task of its own, which inherits this.
_serving: contextvars.ContextVar[ServedCall] = contextvars.ContextVar("miragen_native_call")


async def through_gateway(serving: ServedCall) -> tuple[str, str]:
    """Approval, credentials, run record and the tool: (outcome, text)."""
    turn = serving.turn
    turn.served.on_start = _starts
    token = _serving.set(serving)
    try:
        answer = await turn.gateway.call_tool(serving.name, serving.args, instance=turn.instance)
    except Stopped:
        raise
    except Exception as exc:
        # A tool's own error comes back as a result. This is the gate's.
        return "denied", f"Not run: the approval check failed ({type(exc).__name__})."
    finally:
        _serving.reset(token)
    text = "\n".join(
        block.text if isinstance(block, types.TextContent) else f"[{block.type} not shown]"
        for block in answer.content)
    if not text and answer.structuredContent is not None:
        text = json.dumps(answer.structuredContent, ensure_ascii=False)
    if answer.isError and turn.served.stopped:  # the text says so
        return "unknown" if serving.started else "cancelled", text
    if not serving.started:
        return "denied", text
    return "failed" if answer.isError else "ok", text


def _starts(approver_note: str | None) -> None:
    """The call this task serves has passed the gate and is about to run."""
    serving = _serving.get()
    serving.turn.log.append("started", id=serving.id, tool=serving.name, args=serving.args)
    serving.started = True
    if approver_note:
        serving.notes.append(("approver", approver_note))


class ServedCall(Call):
    def __init__(self, turn: Turn, call_id: str, name: str, args: dict[str, Any]):
        self.id, self.name, self.args = call_id, name, args
        self.instance, self.run_id = turn.instance, turn.served.run_id
        self.turn = turn
        self.started = False
        self.notes: Notes = []  # for the model, after the result
        self.tool: PluginTool | None = None  # set while a plugin's tool runs

    @property
    def dir(self) -> Path:  # type: ignore[override]
        return plugin_dir(self.turn.log, self._plugin.name)

    @property
    def _plugin(self):
        assert self.tool is not None
        return self.tool.plugin

    async def update(self, scope: Scope, fn: Callable[[Any], Any], *, state: str = "") -> Any:
        if inspect.iscoroutinefunction(fn):
            raise TypeError("update takes a plain function: nothing can be waited for inside it")
        states, name = self.turn.states, state_name(self._plugin, state)
        async with states.locks[name, scope]:
            fresh = fn(states.get(name, scope))
            states.put(self._plugin, name, scope, fresh, "state", call=self.id)
            return states.get(name, scope)


def serve(tool: PluginTool) -> Callable[..., Any]:
    """A plugin's tool as the gateway serves it."""

    async def served(**kwargs: Any) -> Any:
        call = _serving.get()
        call.tool = tool
        if tool.call_param is not None:
            kwargs[tool.call_param] = call
        if inspect.iscoroutinefunction(tool.fn):
            value = await tool.fn(**kwargs)
        else:
            # The pool the gateway watches: a stopped run waits for the thread.
            context = contextvars.copy_context()
            value = await asyncio.get_running_loop().run_in_executor(
                TOOL_THREADS, lambda: context.run(tool.fn, **kwargs))
        if not isinstance(value, dict):
            return value
        text = json.dumps(value, ensure_ascii=False)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)],
                                    structuredContent=value)

    return exposed(tool.fn, tool.name, tool.call_param, served)


async def list_tools(gateway: ToolGateway, before: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tools the model gets, by name, as ToolSpec takes them. Those of a
    server that does not answer stay as they were `before`."""
    asked = time.monotonic()
    tools = {t.name: {"name": t.name, "description": t.description or "",
                      "parameters": t.inputSchema} for t in await gateway._list_tools()}
    silent = {entry["upstream"] for entry in gateway.listings
              if entry["start"] >= asked and not entry["ok"]}
    for tool in before:
        if any(tool["name"].startswith(f"{server}_") for server in silent):
            tools.setdefault(tool["name"], tool)
    return [tools[name] for name in sorted(tools)]


def write(path: Path, text: str) -> None:
    data = text.encode(errors="replace")[:FILE_MAX_BYTES]
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600),
                   "wb") as file:
        file.write(data)
