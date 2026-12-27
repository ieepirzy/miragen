"""Serving a tool call: the way through the tool gateway, and what a plugin's
tool can do while it runs."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types
from pydantic import ValidationError

from miragen.harness.gateway import ToolGateway
from miragen.harness.native.api import Call, ModelReply, Scope, ToolCall
from miragen.harness.native.hooks import (
    Escaped, Notes, contained, fault, plugin_dir, state_name,
)
from miragen.harness.native.log import DEPTH_MAX, Stopped, dumps
from miragen.harness.native.parts import PluginTool, exposed
from miragen.harness.threads import TOOL_THREADS

if TYPE_CHECKING:
    from miragen.harness.native.loop import Turn

# The call being served, for the gateway's "it starts" and for a plugin's tool:
# the gateway runs a call in a task of its own, which inherits this.
_serving: contextvars.ContextVar[ServedCall] = contextvars.ContextVar("miragen_native_call")


def sound(reply: ModelReply) -> ModelReply:
    """The reply, with each call's arguments a JSON object or None. NaN is no JSON,
    and what is nested too deep could be neither copied for a hook nor read back."""
    def check(call: ToolCall) -> ToolCall:
        try:
            dumps(call.args, DEPTH_MAX)
        except (TypeError, ValueError):
            return replace(call, args=None)
        return call
    fixed = tuple(map(check, reply.calls))
    # The provider's own form of the reply holds the same arguments.
    return reply if fixed == reply.calls else replace(reply, calls=fixed, raw=None, raw_kind="")


def as_read(gateway: ToolGateway, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments as the tool will read them, for the hooks, the gate and the
    log to judge: a model may write a list as a string, and the tool gets the list.
    Raises ValueError when they do not fit. Those for a server's tool stay as they
    are: how it reads them is not known here."""
    try:
        kind, target, _ = gateway._resolve(name)
    except KeyError:
        return args  # its server does not answer now; the gateway will say so
    if kind != "local":
        return args
    reader = target.fn_tool.fn_metadata

    def read(given: dict[str, Any]) -> Any:
        return reader.arg_model.model_validate(reader.pre_parse_json(given))
    try:
        got = read(args)
        plain = json.loads(dumps(got.model_dump(mode="json", by_alias=True, exclude_unset=True)))
        if read(plain) == got:
            return plain
    except ValidationError as exc:  # without the values: a hook may have put in a secret
        raise ValueError("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(
            include_url=False, include_context=False, include_input=False))) from None
    except Exception as exc:
        raise ValueError(fault(exc)) from None
    raise ValueError("they do not mean the same when they are read again")


async def through_gateway(serving: ServedCall) -> tuple[str, str]:
    """Approval, credentials, run record and the tool: (outcome, text)."""
    turn = serving.turn
    turn.served.on_start = _starts
    token = _serving.set(serving)
    try:
        answer = await turn.gateway.call_tool(serving.name, serving.args, instance=turn.instance)
        text = _text(answer)
    except Stopped:
        raise
    except (Exception, asyncio.CancelledError) as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task is not None and task.cancelling():
            raise
        # A tool's own error comes back as a result. This is the gate's, or it
        # happened after the tool, and then nobody may say that it did not run.
        if serving.started:
            return "unknown", (f"The call ran, but its result was lost ({type(exc).__name__}). "
                               "Look at what it did before you repeat it.")
        return "denied", f"Not run: the approval check failed ({type(exc).__name__})."
    finally:
        serving.over = True
        _serving.reset(token)
    if answer.isError and turn.served.stopped:  # the text says so
        return "unknown" if serving.started else "cancelled", text
    if not serving.started:
        return "denied", text
    return "failed" if answer.isError else "ok", text


def _text(answer: types.CallToolResult) -> str:
    text = "\n".join(
        block.text if isinstance(block, types.TextContent) else f"[{block.type} not shown]"
        for block in answer.content)
    if text or answer.structuredContent is None:
        return text
    try:
        return dumps(answer.structuredContent)
    except (TypeError, ValueError):
        return "[a result that is not JSON, or nested too deep to be shown]"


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
        self.over = False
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
            if self.over:
                raise RuntimeError("this call has ended, so it can change no state any more")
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
        try:
            with contained():
                if inspect.iscoroutinefunction(tool.fn):
                    value = await tool.fn(**kwargs)
                else:
                    # The pool the gateway watches: a stopped run waits for the thread.
                    context = contextvars.copy_context()
                    value = await asyncio.get_running_loop().run_in_executor(
                        TOOL_THREADS, lambda: context.run(tool.fn, **kwargs))
            text = dumps(value) if isinstance(value, dict) else None
        except Exception as exc:
            # A result like any other, for the hooks to clean. Raised, the gateway
            # would write it into the process's own log.
            error = exc.__cause__ if isinstance(exc, Escaped) else exc
            return types.CallToolResult(isError=True, content=[
                types.TextContent(type="text", text=f"{type(error).__name__}: {error}")])
        if text is None:
            return value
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
