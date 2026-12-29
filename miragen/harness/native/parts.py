"""Which plugins an agent runs with, and what they registered.

Loading checks everything there is to check, and any problem refuses the
profile: see miragen/plugins.py for the rules every level shares.
"""

from __future__ import annotations

import asyncio
import fnmatch
import inspect
import logging
import re
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.fastmcp.tools import Tool as FnTool

from miragen.approval import parse_approval_rule
from miragen.harness.base import parse_harness_model
from miragen.harness.engineer import is_engineer
from miragen.harness.native.api import (
    Call, Event, Facts, InputReceived, Registrar, StepFinished, ToolFinished, ToolStarting,
    TurnFinished, TurnFinishing, View,
)
from miragen.models import AgentProfile, NativeSpec
from miragen.plugins import Found, Plugin, PluginError, bounded, find, settings_of

logger = logging.getLogger("miragen.native")

NAME = "native"
GROUP = "miragen.native"
_BUILTIN = "miragen.harness.native.builtin"
# name -> where it is. They are on unless the profile switches them off.
BUILTINS = {
    "pydantic-ai": f"{_BUILTIN}.pydantic_ai_model:plugin",
    "basics": f"{_BUILTIN}.prompts:basics",
    "memory-packet": f"{_BUILTIN}.memory_packet:plugin",
}
RUN_CODE = "run_code"
EVENTS: dict[str, type[Event]] = {e.name: e for e in (
    InputReceived, ToolStarting, ToolFinished, StepFinished, TurnFinishing, TurnFinished)}
KINDS = ("change", "decide", "observe")
# What a hook may take: agents wait for the first, and expect to at the end.
HOOK_TIMEOUT_MAX_S = 30.0
LONG_HOOK_TIMEOUT_MAX_S = 600.0  # turn.finishing: running tests, say
# Names notes carry when no plugin but the harness, or a person, says something.
RESERVED = frozenset({"harness", "approver", "undo", "user", "system"})


@dataclass(frozen=True)
class PluginTool:
    plugin: Plugin
    name: str
    fn: Callable[..., Any]
    call_param: str | None  # the parameter that takes the Call


@dataclass(frozen=True)
class Hook:
    plugin: Plugin
    label: str  # "lab-bench", or "lab-bench#2" for a plugin's second one
    event: str
    fn: Callable[[Any, Any], Any]
    kind: str
    match: str
    scope: str
    order: int
    timeout_s: float
    closed: bool  # what its failure means, if it changes or decides
    state: str = ""  # which of the plugin's states it has

    def minds(self, event: Event) -> bool:
        tool = getattr(event, "tool", None)
        return self.event == event.name and (
            tool is None or fnmatch.fnmatchcase(tool, self.match))


@dataclass
class Parts:
    """Everything the enabled plugins registered."""

    facts: Facts
    effort: str | None = None  # the profile's
    plugins: list[Found] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)  # name -> as the profile's file has them
    from_env: dict[str, list[str]] = field(default_factory=dict)  # name -> which of them hold a ${...}
    model: Callable[..., Any] | None = None
    tools: dict[str, PluginTool] = field(default_factory=dict)
    prompts: list[tuple[int, str, str]] = field(default_factory=list)  # order, plugin, text
    views: list[tuple[int, str, Callable[[View], Any]]] = field(default_factory=list)
    hooks: list[Hook] = field(default_factory=list)
    closers: list[tuple[str, Callable[[], Any]]] = field(default_factory=list)

    def described(self) -> dict[str, Any]:
        """The enabled plugins, for the log. A setting is shown as it is written in
        the profile: a `${KEY}` in it stays a name. What it stood for is recorded
        nowhere, so the settings it was in are named."""
        return {p.plugin.name: {"package": p.package, "version": p.version,
                                "settings": self.settings[p.plugin.name],
                                "from_env": self.from_env[p.plugin.name]}
                for p in self.plugins}

    def close(self) -> None:
        """For parts that no agent will use: what the plugins registered with
        `on_close` runs here, each for at most as long as loading may take."""
        for name, fn in self.closers:
            try:
                bounded(lambda: _finished(fn), f"plugin '{name}': closing it")
            except PluginError as exc:
                logger.warning("%s", exc)

    def system(self, instructions: str) -> str:
        """The system text: prompts of a negative order, the profile's
        instructions, the other prompts. Equal orders go by plugin name."""
        texts = sorted([*self.prompts, (0, "", instructions)], key=lambda p: p[:2])
        return "\n\n".join(text.strip() for _, _, text in texts if text.strip())


def native_spec(profile: AgentProfile) -> NativeSpec:
    assert profile.spec is not None
    return profile.spec.native or NativeSpec()


def enabled(profile: AgentProfile) -> dict[str, dict[str, Any]]:
    """The plugins this profile runs with and their settings, by name."""
    chosen = native_spec(profile).plugins
    out = {name: dict(given or {}) for name in BUILTINS
           if (given := chosen.get(name)) is not False}
    for name, given in chosen.items():
        if name in RESERVED:
            raise PluginError(f"'{name}' is not a name a plugin can have")
        if name in BUILTINS:
            continue
        if given is False:
            raise PluginError(f"plugin '{name}' is switched off, but only a built-in one is "
                              "ever on without being named")
        out[name] = dict(given)
    return dict(sorted(out.items()))


def facts_of(profile: AgentProfile, home: Path) -> Facts:
    assert profile.spec is not None
    native, tuning = native_spec(profile), profile.spec.model_settings
    return Facts(agent=profile.name, model=parse_harness_model(profile.spec.model)[1],
                 shell=is_engineer(profile), home=home, window_tokens=native.context_window_tokens,
                 max_output_tokens=tuning.max_tokens if tuning else None,
                 temperature=tuning.temperature if tuning else None)


def load(profile: AgentProfile, home: Path, *, builtins_only: bool = False) -> Parts:
    """Load and register the profile's plugins. `builtins_only`: check the
    profile where its image is not at hand (the daemon); a plugin of a package
    is then left for the agent to check."""
    assert profile.spec is not None
    native = native_spec(profile)
    parts = Parts(facts_of(profile, home), native.effort)
    try:
        _fill(parts, profile, native, builtins_only)
    except BaseException:
        parts.close()
        raise
    parts.views.sort(key=lambda v: v[:2])
    return parts


def _fill(parts: Parts, profile: AgentProfile, native: NativeSpec, builtins_only: bool) -> None:
    left_out = False
    for name, given in enabled(profile).items():
        if builtins_only and name not in BUILTINS:
            left_out = True
            continue
        found = find(GROUP, name, BUILTINS)

        def register() -> _Registrar:
            registrar = _Registrar(parts, found.plugin, given)  # reads the settings
            found.plugin.register(registrar)
            return registrar
        bounded(register, f"plugin '{name}': registering it").closed = True
        parts.plugins.append(found)
        parts.settings[name] = _as_written(native, name, given)
        parts.from_env[name] = native._from_env.get(name, [])
    if not left_out:
        _check_complete(parts)


def _finished(fn: Callable[[], Any]) -> None:
    """`fn`, plain or async, to its end, in a thread without an event loop."""
    async def wait(value: Any) -> None:
        await value
    if inspect.isawaitable(value := fn()):
        asyncio.run(wait(value))


def _as_written(native: NativeSpec, name: str, given: Mapping[str, Any]) -> dict[str, Any]:
    if native._written is None:  # not from a file, so nobody can say what may be shown
        return {setting: "(not shown)" for setting in sorted(given)}
    written = native._written.get(name)
    return dict(written) if isinstance(written, dict) else {}


def ungated(profile: AgentProfile, parts: Parts) -> list[str]:
    """The plugins' tools that no approval rule of the profile names, for the
    operator to see. None when the profile has no rules at all."""
    if not profile.approval_required:
        return []
    globs = [parse_approval_rule(rule)[0] for rule in profile.approval_required]
    return sorted(name for name in parts.tools
                  if not any(fnmatch.fnmatch(name, glob) for glob in globs))


def _check_complete(parts: Parts) -> None:
    if parts.model is None:
        raise PluginError("no enabled plugin provides a `model`")
    if not parts.facts.model:
        raise PluginError("spec.model names no model: write native:<provider>:<model>")
    has = {RUN_CODE} if parts.facts.shell else set()
    for found in parts.plugins:
        for need in sorted(found.plugin.needs - has):
            raise PluginError(f"plugin '{found.plugin.name}' needs " + (
                "to run code, which only `spec.harness.posture: engineer` allows"
                if need == RUN_CODE else f"'{need}', which this miragen does not know"))


class _Registrar(Registrar):
    def __init__(self, parts: Parts, plugin: Plugin, given: Mapping[str, Any]):
        # `order` is the harness's: it moves whatever of the plugin has an order.
        self._order = given.get("order")
        if self._order is not None and type(self._order) is not int:
            raise PluginError(f"plugin '{plugin.name}': order must be a whole number")
        if plugin.settings is not None and "order" in plugin.settings.model_fields:
            raise PluginError(f"plugin '{plugin.name}': a setting cannot be called `order`, "
                              "which every plugin has")
        self.settings = settings_of(plugin, {k: v for k, v in given.items() if k != "order"})
        self.facts = parts.facts
        self.closed = False
        self._parts = parts
        self._plugin = plugin

    def _error(self, message: str) -> PluginError:
        return PluginError(f"plugin '{self._plugin.name}': {message}")

    def _add(self, what: str, fn: Any) -> None:
        if self.closed:
            raise self._error("it can only register while it loads")
        if not callable(fn):
            raise self._error(f"its {what} is not callable")

    def model(self, fn: Callable[..., Any]) -> None:
        self._add("model", fn)
        if self._parts.model is not None:
            raise self._error("another enabled plugin already provides the `model`; switch one "
                              "off (`pydantic-ai: false` for the built-in one)")
        self._parts.model = fn

    def tool(self, fn: Callable[..., Any], *, name: str | None = None) -> None:
        self._add("tool", fn)
        name = name or fn.__name__
        if name in self._parts.tools:
            raise self._error(f"there already is a tool '{name}' "
                              f"(plugin '{self._parts.tools[name].plugin.name}')")
        takes_call = [p for p, hint in typing.get_type_hints(fn).items() if hint is Call]
        if takes_call and not inspect.iscoroutinefunction(fn):
            raise self._error(f"tool '{name}' takes a Call, so it must be an async function")
        call_param = takes_call[0] if takes_call else None
        FnTool.from_function(exposed(fn, name, call_param, fn), name=name)  # raises if it cannot be
        self._parts.tools[name] = PluginTool(self._plugin, name, fn, call_param)

    def prompt(self, text: str, *, order: int = 0) -> None:
        if self.closed or not isinstance(text, str):
            raise self._error("a prompt is a text, given while it loads")
        self._parts.prompts.append((self._ordered(order), self._plugin.name, text))

    def view(self, fn: Callable[[View], Any], *, order: int = 0) -> None:
        self._add("view", fn)
        self._parts.views.append((self._ordered(order), self._plugin.name, fn))

    def hook(self, event: str, fn: Callable[[Any, Any], Any], *, kind: str | None = None,
             match: str = "*", scope: str = "turn", state: str = "", order: int = 0,
             timeout_s: float = 5.0, on_failure: str = "closed") -> None:
        self._add("hook", fn)
        if event not in EVENTS:
            raise self._error(f"there is no event '{event}'; there are {', '.join(EVENTS)}")
        about = EVENTS[event]
        if kind is None and event in ("tool.starting", "turn.finishing"):
            raise self._error(f"a hook on {event} has to say its kind: `decide` can refuse, "
                              "`change` can alter the arguments, `observe` can do neither")
        kind = kind or "observe"
        if kind not in KINDS:
            raise self._error(f"a hook's kind is one of {', '.join(KINDS)}")
        if kind != "observe" and allowed(about, kind) <= {"note"}:
            raise self._error(f"there is nothing to {kind} on {event}")
        if scope not in ("turn", "session"):
            raise self._error(f"a state's scope is turn or session, not '{scope}'")
        if match != "*" and "tool" not in about.__dataclass_fields__:
            raise self._error(f"`match` is a tool name; {event} is about no tool")
        if not re.fullmatch(r"[a-z0-9_-]*", state):
            raise self._error("the name of a state is short and lower-case")
        if on_failure not in ("closed", "open"):
            raise self._error("on_failure is closed or open")
        most = LONG_HOOK_TIMEOUT_MAX_S if event == "turn.finishing" else HOOK_TIMEOUT_MAX_S
        if not 0 < timeout_s <= most:
            raise self._error(f"the timeout_s of a hook on {event} is at most {most:g}")
        mine = sum(h.plugin.name == self._plugin.name for h in self._parts.hooks)
        self._parts.hooks.append(Hook(
            plugin=self._plugin, event=event, fn=fn, kind=kind, match=match, scope=scope,
            label=f"{self._plugin.name}#{mine + 1}" if mine else self._plugin.name,
            order=self._ordered(order), timeout_s=timeout_s, closed=on_failure == "closed",
            state=state))

    def on_close(self, fn: Callable[[], Any]) -> None:
        self._add("on_close", fn)
        self._parts.closers.append((self._plugin.name, fn))

    def _ordered(self, order: int) -> int:
        return order if self._order is None else self._order


def allowed(event: Event | type[Event], kind: str) -> frozenset[str]:
    more = {"change": event.changes, "decide": event.decisions}.get(kind, frozenset())
    return more | ({"note"} if event.notes else frozenset())


def exposed(fn: Callable[..., Any], name: str, call_param: str | None,
            call: Callable[..., Any]) -> Callable[..., Any]:
    """`call` with the name, text and parameters the model may see of the tool
    `fn`: without the Call, which the harness fills in."""
    params = [p for p in inspect.signature(fn).parameters.values() if p.name != call_param]
    hints = typing.get_type_hints(fn, include_extras=True)

    async def served(**kwargs: Any) -> Any:
        return await call(**kwargs)

    served.__name__ = name
    served.__doc__ = inspect.getdoc(fn)
    params = [p.replace(annotation=hints.get(p.name, p.annotation)) for p in params]
    served.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    served.__annotations__ = {p.name: p.annotation for p in params
                              if p.annotation is not inspect.Parameter.empty}
    return served
