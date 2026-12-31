"""Serving a tool call: the way through the tool gateway, and what a plugin's
tool can do while it runs."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import copy
import functools
import inspect
import json
import logging
import operator
from collections.abc import Callable, Iterator
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types
from pydantic import BaseModel, ValidationError

from miragen.harness.gateway import GatewayConfigError, ToolGateway
from miragen.harness.native.api import Call, ModelReply, Scope, ToolCall
from miragen.harness.native.clock import STOP_S, not_stopped
from miragen.harness.native.hooks import Notes, plugin_dir, state_name
from miragen.harness.native.log import DEPTH_MAX, Stopped, dumps
from miragen.harness.native.parts import PluginTool, exposed
from miragen.harness.native.running import Escaped, Junk, call_plugin, fault
from miragen.harness.native.view import defused

if TYPE_CHECKING:
    from miragen.harness.native.loop import Turn

logger = logging.getLogger("miragen.native")

LISTING_S = 30.0  # for all servers together; each has a shorter limit in the gateway
STILL_THERE = "it did not stop when it was told to, and may still be running"
CHANGED = "its arguments changed after they had been checked"

# The call being served, for the gateway's "it starts" and for a plugin's tool:
# the gateway runs a call in a task of its own, which inherits this.
_serving: contextvars.ContextVar[ServedCall] = contextvars.ContextVar("miragen_native_call")


class Changed(Exception):
    """A call would run with something else than what was judged. The text is ours."""


def sound(reply: ModelReply, model: str) -> ModelReply:
    """The reply, with each call's arguments a JSON object or None. NaN is no JSON,
    and what is nested too deep could be neither copied for a hook nor read back.
    And its usage with a model, which the budgets weigh it by."""
    def check(call: ToolCall) -> ToolCall:
        try:
            dumps(call.args, DEPTH_MAX)
        except (TypeError, ValueError):
            return replace(call, args=None)
        return call
    if reply.usage is not None and not reply.usage.model:
        reply = replace(reply, usage=reply.usage.model_copy(update={"model": model}))
    fixed = tuple(map(check, reply.calls))
    # The provider's own form of the reply holds the same arguments.
    return reply if fixed == reply.calls else replace(reply, calls=fixed, raw=None, raw_kind="")


def as_read(gateway: ToolGateway, name: str,
            args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], BaseModel | None]:
    """The arguments as the tool gets them, for the hooks, the gate and the log to
    judge: a model may write a list as a string, and the tool gets the list. What
    they leave out, with the tool's defaults. And both as the object that is judged
    here and handed to the tool. Raises ValueError when they do not fit. Those for a
    server's tool stay as they are: how it reads them is not known here."""
    try:
        kind, target, _ = gateway._resolve(name)
    except KeyError:
        return args, {}, None  # its server does not answer now; the gateway will say so
    if kind != "local":
        return args, {}, None
    reader = target.fn_tool.fn_metadata

    def read(given: dict[str, Any]) -> Any:
        return reader.arg_model.model_validate(reader.pre_parse_json(given))
    try:
        got = _apart(read(copy.deepcopy(args)), {})  # the tool may change what is in it
        plain, left_out = shown = _shown(got)
        if not _same(read(plain), got):
            why = "they do not mean the same when they are read again"
        elif _changed(_shown(got), shown):  # a field that reads the clock, say
            why = "they come out different each time somebody looks at them"
        else:
            return plain, left_out, got
    except ValidationError as exc:  # without the values: a hook may have put in a secret
        raise ValueError("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(
            include_url=False, include_context=False, include_input=False))) from None
    except BaseException as exc:  # nothing is awaited here, so it is a validator's: sys.exit, say
        raise ValueError(fault(exc)) from None
    raise ValueError(why)


def _shown(model: BaseModel) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the hooks, a person and the log see of it: what was given, and the rest."""
    plain = json.loads(dumps(model.model_dump(mode="json", by_alias=True, exclude_unset=True)))
    return plain, _left_out(_whole(model), plain) or {}


def _changed(now: Any, before: Any) -> bool:
    """As JSON: `==` takes 1 for the same as True."""
    return json.dumps(now, sort_keys=True) != json.dumps(before, sort_keys=True)


def _apart(value: Any, done: dict[int, tuple[Any, Any]]) -> Any:
    """A copy of the data in it, so of lists, dicts, sets, models and dataclasses: a
    default, or what a validator gave, can be a list that others have too, and change
    while a person thinks. All else stays the same object: a mark such as `UNSET =
    object()`, a device looked up by its name. `_starts` finds what this misses.

    `done` has what was copied already, by id: a thing can lead back to itself."""
    if id(value) in done:
        return done[id(value)][1]
    if isinstance(value, (tuple, frozenset)):  # cannot be filled later
        items = [_apart(item, done) for item in value]
        same = all(map(operator.is_, items, value)) and not getattr(value, "__dict__", None)
        if same or type(value) not in (tuple, frozenset) and not hasattr(value, "_make"):
            return value
        fresh = getattr(value, "_make", type(value))(items)  # that of a NamedTuple
    elif is_dataclass(value) or isinstance(
            value, (BaseModel, dict, list, collections.deque, set)):
        fresh = copy.copy(value)
    else:
        return value
    if fresh is value:  # there is only one of it: a class, or a member of an Enum
        return value
    done[id(value)] = value, fresh  # with `value`, or something new could get its id
    if isinstance(value, dict):
        pairs = {_apart(key, done): _apart(item, done) for key, item in value.items()}
        fresh.clear()  # a Counter would add to what it has
        fresh.update(pairs)
    elif isinstance(value, (list, collections.deque, set)):
        items = [_apart(item, done) for item in value]
        fresh.clear()
        (fresh.update if isinstance(value, set) else fresh.extend)(items)
    # Its attributes, but not by name: a property can have the name of a field.
    for name, item in getattr(value, "__dict__", {}).items():
        vars(fresh)[name] = _apart(item, done)
    for slot in _slots(type(value)):
        try:
            item = slot.__get__(value)
        except AttributeError:  # it has no value
            continue
        slot.__set__(fresh, _apart(item, done))
    return fresh


@functools.lru_cache(256)
def _slots(kind: type) -> list[Any]:
    """What an object of this class keeps outside its `__dict__`, as a model does with
    its private attributes."""
    return [slot for cls in kind.__mro__ for slot in vars(cls).values()
            if inspect.ismemberdescriptor(slot)]


def check_defaults(gateway: ToolGateway) -> None:
    """Refuse a tool with a default that nobody can be shown: each call that leaves
    it out would fail, or get what the showing has left of an iterator."""
    for name, local in gateway._local.items():
        try:
            made = local.fn_tool.fn_metadata.arg_model.model_construct()
        except Exception:
            continue  # it is made from the other arguments, say
        try:
            if any(isinstance(value, Iterator) for _, value in made):
                raise Junk("an iterator can be read only once")
            if _changed(_whole(made), _whole(made)):
                raise Junk("it comes out different each time somebody looks at it")
        except Exception as exc:
            raise GatewayConfigError(f"tool '{name}' has a default that cannot be shown to the "
                                     f"person who approves a call: {fault(exc)}") from None


def _same(one: Any, other: Any) -> bool:
    """Equal in all that was given. A default can be another value each time."""
    if isinstance(one, BaseModel):
        given = one.model_fields_set
        return type(one) is type(other) and given == other.model_fields_set and all(
            _same(getattr(one, name), getattr(other, name)) for name in given)
    if isinstance(one, dict):
        return isinstance(other, dict) and one.keys() == other.keys() and all(
            _same(value, other[key]) for key, value in one.items())
    if isinstance(one, (list, tuple)):
        return type(one) is type(other) and len(one) == len(other) and all(map(_same, one, other))
    return one == other


def _whole(model: BaseModel) -> dict[str, Any]:
    """With the defaults, as JSON: what is none there is only named."""
    def dump(**how: Any) -> Any:
        return model.model_dump(mode="json", by_alias=True, warnings=False,
                                fallback=lambda v: f"({type(v).__name__})", **how)
    # The second has all fields of an object, also those that the type declared for
    # it does not have. But an infinite number is null in it.
    return json.loads(json.dumps(_both(dump(), dump(serialize_as_any=True))), parse_constant=str)


def _both(one: Any, more: Any) -> Any:
    """`one`, with the keys that only `more` has."""
    if isinstance(one, dict) and isinstance(more, dict):
        return more | {key: _both(value, more.get(key)) for key, value in one.items()}
    if isinstance(one, list) and isinstance(more, list):
        return list(map(_both, one, more))
    return one


def _left_out(whole: Any, given: Any) -> Any:
    """What `whole` has and `given` has not, in the same shape."""
    if isinstance(given, dict) and isinstance(whole, dict):
        out = {}
        for key, value in whole.items():
            if key not in given:
                out[key] = value
            elif inner := _left_out(value, given[key]):
                out[key] = inner
        return out
    if isinstance(given, list) and isinstance(whole, list):
        inner = list(map(_left_out, whole, given))
        return inner if any(inner) else None
    return None


async def through_gateway(serving: ServedCall) -> tuple[str, str]:
    """Approval, credentials, run record and the tool: (outcome, text)."""
    turn = serving._turn
    turn.served.on_start = _starts
    token = _serving.set(serving)
    try:
        answer = await turn.gateway.call_tool(serving.name, serving.args, instance=turn.instance,
                                              defaults=serving.defaults, read=serving.model)
        text = _text(answer)
    except Stopped:
        raise
    except Changed as exc:
        serving.reason = CHANGED
        return "denied", f"Not run: {exc}."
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
    """The call this task serves has passed the gate and is about to run. Nothing is
    awaited between this and the start of the tool."""
    not_stopped()  # an approval handler may have caught the stop, and approved
    serving = _serving.get()
    if serving.model is not None:  # else a server's tool, which gets just what was shown
        _still_as_shown(serving.model, serving.args, serving.defaults)
    serving._turn.log.append("started", id=serving.id, tool=serving.name, args=serving.args,
                             defaults=serving.defaults or None)
    serving.started = True
    if approver_note:
        serving.notes.append(("approver", approver_note))


def _still_as_shown(model: BaseModel, args: dict[str, Any], defaults: dict[str, Any]) -> None:
    """Raises Changed when the tool would not get what the hooks, and a person if one
    was asked, have agreed to: something that `_apart` takes for no data can be shared
    all the same, and change in the meantime."""
    try:
        now = _shown(model)
    except BaseException as exc:  # nothing is awaited here, so it is a plugin's
        raise Changed(f"{CHANGED}, and cannot be shown any more ({fault(exc)})") from None
    if _changed(now, (args, defaults)):
        names = {name for new, old in zip(now, (args, defaults)) for name in new | old
                 if _changed(new.get(name), old.get(name))}
        raise Changed(f"{CHANGED}: {', '.join(sorted(names))}")


class ServedCall(Call):
    def __init__(self, turn: Turn, call_id: str, name: str, args: dict[str, Any]):
        self.id, self.name = call_id, name
        self.instance, self.run_id = turn.instance, turn.served.run_id
        self._turn = turn
        self.started = False
        self.over = False
        self.reason: str | None = None  # for the run record: why it did not run or end
        self.notes: Notes = []  # for the model, after the result
        self.tool: PluginTool | None = None  # set while a plugin's tool runs
        self.read(args)

    def read(self, args: dict[str, Any]) -> dict[str, Any]:
        """Take these arguments, and return them as an event has them. Raises
        ValueError when they do not fit the tool."""
        self.args, self.defaults, self.model = as_read(self._turn.gateway, self.name, args)
        return {"args": self.args, "defaults": self.defaults}

    @property
    def dir(self) -> Path:  # type: ignore[override]
        return plugin_dir(self._turn.log, self._plugin.name)

    @property
    def _plugin(self):
        assert self.tool is not None
        return self.tool.plugin

    def left(self) -> None:
        """It was told to stop, and did not in time."""
        self.reason = STILL_THERE
        with contextlib.suppress(Stopped):  # then the turn ends for that
            self._turn.log.append("left", id=self.id, tool=self.name)

    async def update(self, scope: Scope, fn: Callable[[Any], Any], *, state: str = "") -> Any:
        if inspect.iscoroutinefunction(fn):
            raise TypeError("update takes a plain function: nothing can be waited for inside it")
        states, name = self._turn.states, state_name(self._plugin, state)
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
        call.tool, call.args = tool, copy.deepcopy(call.args)  # its own, to do with as it likes
        if tool.call_param is not None:
            kwargs[tool.call_param] = call
        try:
            value = await call_plugin(functools.partial(tool.fn, **kwargs), timeout_s=None,
                                      stopping_s=STOP_S, left=call.left)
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


async def list_tools(gateway: ToolGateway,
                     instance: str) -> tuple[list[dict[str, Any]], list[str]]:
    """The tools the model gets, by name, as ToolSpec takes them, and the servers that
    do not answer, or refuse the turn. The tools of one that does not answer are those
    that it showed the same credential before.

    An agent that should have tools and has none now gets no turn: the model
    would answer without them, and that would pass for a success."""
    tools: dict[str, dict[str, Any]] = {}
    failed = frozenset(gateway._upstreams)  # as long as nobody has answered
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(LISTING_S):
            tools, failed = await _listed(gateway, instance)
            if not tools and gateway.needs_tools and await gateway.list_again(instance):
                tools, failed = await _listed(gateway, instance)
    if not tools and gateway.needs_tools:
        without = ", ".join(gateway.upstreams_without_tools(instance))
        raise Stopped("no_tools", "the agent has none of its tools, so no turn was started"
                                  + (f" (none from: {without})" if without else ""))
    silent = sorted(failed)
    for name in silent:
        tools = _specs(gateway.kept_tools(name, instance)) | tools
    return [tools[name] for name in sorted(tools)], silent


async def _listed(gateway: ToolGateway,
                  instance: str) -> tuple[dict[str, dict[str, Any]], frozenset[str]]:
    listed, failed = await gateway.tools_for(instance)
    return _specs(listed), failed


def _specs(listed: list[types.Tool]) -> dict[str, dict[str, Any]]:
    tools = {}
    for t in listed:
        try:  # a default can be infinite, which JSON has no number for
            spec = json.loads(json.dumps({"name": t.name, "description": t.description or "",
                                          "parameters": t.inputSchema}), parse_constant=str)
            dumps(spec, DEPTH_MAX)
            spec = defused(spec)
        except (TypeError, ValueError, RecursionError):
            logger.warning("the tool '%s' is left out: its schema is not JSON, or nested too deep",
                           t.name)
        else:
            tools[t.name] = spec
    return tools
