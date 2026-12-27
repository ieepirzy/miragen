"""Asking the hooks about an event.

Hooks for one event run one after the other, in a fixed order, and each sees
what the one before it changed. A hook's answer and its new state are one line
in the log, written before the answer takes effect. That line also says who has
heard how a call or a turn ended. A hook that has not is asked again when the
next turn begins (loop.py), so it hears it at least once.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import fnmatch
import inspect
import json
import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Container, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from miragen.harness.native import api
from miragen.harness.native.api import UNCHANGED, Answer, Event
from miragen.harness.native.log import LAST_WORDS, REASONS, Log, Stopped, dumps
from miragen.plugins import Plugin, blame

logger = logging.getLogger("miragen.native")

EVENTS: dict[str, type[Event]] = {e.name: e for e in (
    api.InputReceived, api.ToolStarting, api.ToolFinished, api.StepFinished, api.TurnFinishing,
    api.TurnFinished)}
KINDS = ("change", "decide", "observe")
STATE_MAX_BYTES = 32 * 1024
_REASON = re.compile(r"[a-z][a-z0-9_]{0,39}")
_FIELDS: dict[str, type] = {"note": str, "args": dict, "text": str, "structured": object,
                            "keep": bool, "discard": bool, "deny": str, "stop": str}


Notes = list[tuple[str, str]]  # who says it, what


class Junk(TypeError):
    """What a plugin's function gave back cannot be used. The text is ours."""


class NoAnswer(TimeoutError):
    """A plugin's function did not return in time."""


def fault(exc: BaseException) -> str:
    """What went wrong in a plugin, without repeating what it raised."""
    if isinstance(exc, (Junk, NoAnswer)):
        return f"{type(exc).__name__}: {exc}"
    return blame(exc.__cause__ if isinstance(exc, Escaped) and exc.__cause__ else exc)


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
class Outcome:
    """What the hooks made of an event."""

    event: Any
    notes: Notes = field(default_factory=list)
    deny: str | None = None
    stop: str | None = None
    by: str = ""  # the hook that denied, stopped or failed
    failed: bool = False  # one that has to agree did not: the event's safe ending applies
    changed_by: list[str] = field(default_factory=list)
    keep: str | None = None  # the text a hook asked to keep
    discard_by: str | None = None


class Escaped(Exception):
    """Raised for what a plugin raised, its cause, that would have ended the process
    or passed for a cancellation nobody asked for."""


@contextlib.contextmanager
def contained() -> Iterator[None]:
    """Around every call of a plugin's function: whatever it raises is a failure of
    the plugin, unless this task really is being cancelled."""
    task = asyncio.current_task()
    assert task is not None
    before = task.cancelling()
    try:
        yield
    except (SystemExit, KeyboardInterrupt, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError) and task.cancelling() > before:
            raise
        raise Escaped from exc


_left: set[asyncio.Task] = set()  # what was given up and has not ended yet


async def call_plugin(fn: Callable[..., Any], *args: Any, timeout_s: float | None) -> Any:
    """Call a plugin's function, async or plain, within a time limit. An async one
    runs in a task of its own, a plain one in a thread of its own. So one that
    hangs, or cancels its own task, holds up neither the turn nor the process."""
    task = asyncio.create_task(_called(fn, args))
    try:
        await asyncio.wait({task}, timeout=timeout_s)
    finally:
        if not task.done():
            task.cancel()
            _left.add(task)
            task.add_done_callback(_forget)
    if not task.done():
        raise NoAnswer(f"no answer within {timeout_s:g} s")
    if task.cancelled():
        raise Escaped from asyncio.CancelledError()
    return task.result()


def _forget(task: asyncio.Task) -> None:
    _left.discard(task)
    if not task.cancelled():
        task.exception()  # looked at, so that asyncio does not report it


async def _called(fn: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    loop, context = asyncio.get_running_loop(), contextvars.copy_context()
    done: asyncio.Future = loop.create_future()

    def settle(value: Any, error: BaseException | None) -> None:
        if done.done():
            return
        if isinstance(error, StopIteration):  # cannot be raised into a future
            error = RuntimeError("StopIteration").with_traceback(error.__traceback__)
        if error is None:
            done.set_result(value)
        else:
            done.set_exception(error)

    def work() -> None:
        value, error = None, None
        try:
            value = context.run(fn, *args)
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(settle, value, error)
        except RuntimeError:
            pass  # the loop is gone; nobody waits for this any more

    with contained():
        if inspect.iscoroutinefunction(fn):
            return await fn(*args)
        threading.Thread(target=work, daemon=True, name="miragen-native-plugin").start()
        value = await done
        return await value if inspect.isawaitable(value) else value


class States:
    """What plugins remember: for the turn here, for the session in the log."""

    def __init__(self, log: Log, secrets: Iterable[str] = ()):
        self.log = log
        # One for each state, held while a hook has it or an update changes it,
        # never while a tool runs or a person is asked.
        self.locks: defaultdict[tuple[str, str], asyncio.Lock] = defaultdict(asyncio.Lock)
        self._turn: dict[str, Any] = {}
        self._secrets = [s for s in secrets if len(s) >= 6]

    def new_turn(self) -> None:
        self._turn.clear()

    def prepare(self, plugin: Plugin, *, observes: bool) -> None:
        """A state of another version cannot be read. A plugin that only observes
        starts anew. Any other stops the turn: the state may hold a limit."""
        for name, (version, _) in list(self.log.states.items()):
            if name.partition("/")[0] != plugin.name or version == plugin.state_version:
                continue
            if not observes:
                raise Stopped("plugin_failed", (
                    f"plugin '{plugin.name}' kept its state in version {version}, and the "
                    f"installed one reads {plugin.state_version}. Install the other one again, or "
                    "rotate the session to start without it"))
            self.log.append("state", plugin=plugin.name, state=name, version=plugin.state_version,
                            value=None, read_version=version)

    def get(self, name: str, scope: str) -> Any:
        """A copy: nothing changes a state but `put`."""
        if scope == "turn":
            return copy.deepcopy(self._turn.get(name))
        return copy.deepcopy(self.log.states.get(name, (0, None))[1])

    def put(self, plugin: Plugin, name: str, scope: str, value: Any, line: str, **said: Any) -> None:
        """Keep a new state, together with what else the line says. Without a
        change and without anything said there is no line."""
        if value is not UNCHANGED:
            text = self._check(value)
            if text == dumps(self.get(name, scope)):
                value = UNCHANGED
            elif scope == "turn":
                self._turn[name] = json.loads(text)  # the same types as in a session
        logged = {} if value is UNCHANGED or scope == "turn" else {
            "state": name, "version": plugin.state_version, "value": value}
        if logged or said.get("answer"):
            self.log.append(line, plugin=plugin.name, **logged, **said)

    def _check(self, value: Any) -> str:
        text = as_json(value, "the state")
        if len(text.encode(errors="replace")) > STATE_MAX_BYTES:
            raise Junk(f"the state is larger than {STATE_MAX_BYTES // 1024} KB")
        if any(dumps(secret)[1:-1] in text for secret in self._secrets):
            raise Junk("the state holds a secret of this run")
        return text


class Hooks:
    """The hooks of one agent, for one turn."""

    def __init__(self, hooks: Iterable[Hook], states: States):
        self._hooks = sorted(hooks, key=lambda h: (KINDS.index(h.kind), h.order, h.plugin.name))
        self._states = states
        self.hung: set[str] = set()  # those that did not answer in time

    async def ask(self, event: Event, *, until: float | None = None,
                  heard: Container[str] = frozenset()) -> Outcome:
        """Ask all who mind, but those that have `heard` it. A refusal or a
        failure ends the row, but not when it is about how something ended:
        everybody hears that. `until`: when (monotonic) all have to be done."""
        out = Outcome(event)
        for hook in self._hooks:
            if hook.minds(event) and hook.label not in heard:
                await self._one(hook, out, until)
                if out.deny is not None or out.stop is not None or (
                        out.failed and event.name not in LAST_WORDS):
                    break
        return out

    async def tell_late(self, event: Event, line: int, hooks: Iterable[str]) -> Notes:
        """What the log line `line` ended, once more for the hooks that failed to
        answer then. If one fails again it is not tried a third time."""
        notes: Notes = []
        for hook in self._hooks:
            if hook.label in hooks and hook.minds(event) and hook.label not in self.hung:
                out = Outcome(event)
                await self._one(hook, out, None, late=line)
                self._states.log.append("heard", of=line, hook=hook.label)
                notes += out.notes
        return notes

    async def _one(self, hook: Hook, out: Outcome, until: float | None,
                   late: int | None = None) -> None:
        """One hook, with its state to itself."""
        name = state_name(hook.plugin, hook.state)
        said = {"hook": hook.label, "event": hook.event, "of": late,
                "call": getattr(out.event, "call_id", None)}
        async with self._states.locks[name, hook.scope]:
            try:
                answer = await self._answer(hook, name, out.event, until)
                fields = {} if answer is None else check_answer(out.event, answer, hook.kind)
                # What a later hook may still remove must not be in the log.
                logged = {k: f"{len(v if k == 'text' else dumps(v)):,} characters"
                          if k in ("text", "structured") else v for k, v in fields.items()}
                self._states.put(hook.plugin, name, hook.scope,
                                 UNCHANGED if answer is None else answer.state, "hook",
                                 **said, answer=logged)
            except Stopped:
                raise  # the log cannot be written
            except Exception as exc:
                answer, error = None, fault(exc)
                logger.warning("hook %s on %s failed: %s", hook.label, hook.event, error)
                self._states.log.append("failed", plugin=hook.plugin.name, part="hook", error=error,
                                        **said)
                if hook.kind != "observe" and hook.closed:
                    self._fail(hook, out)
                if isinstance(exc, NoAnswer):
                    self.hung.add(hook.label)
            finally:
                if hook.kind == "change" and isinstance(out.event, api.ToolFinished):
                    # It has seen it only if it gives it back.
                    out.event = replace(out.event, structured=None)
        if answer is not None:
            self._take(hook, answer, out)

    @staticmethod
    def _fail(hook: Hook, out: Outcome) -> None:
        if not out.failed:
            out.failed, out.by = True, hook.label
        if isinstance(out.event, api.ToolFinished):
            # What it would have removed is not known, so nobody gets the text.
            out.keep = None
            out.event = replace(out.event, text=(
                f"The outcome of this call was: {out.event.outcome}. Its result "
                f"({len(out.event.text):,} characters) is withheld, because hook '{hook.label}' "
                "failed."))

    async def _answer(self, hook: Hook, state: str, event: Event, until: float | None) -> Any:
        if hook.label in self.hung:
            raise NoAnswer("it did not answer earlier in this turn")
        limit = hook.timeout_s if until is None else min(hook.timeout_s, until - time.monotonic())
        if limit <= 0:
            raise NoAnswer("no time was left for it")
        seen = replace(copy.deepcopy(event), dir=plugin_dir(self._states.log, hook.plugin.name))
        return await call_plugin(hook.fn, self._states.get(state, hook.scope), seen, timeout_s=limit)

    def _take(self, hook: Hook, answer: Answer, out: Outcome) -> None:
        if answer.note:
            out.notes.append((hook.plugin.name, answer.note))
        if answer.deny is not None or answer.stop is not None:
            out.deny, out.stop, out.by = answer.deny, answer.stop, hook.label
        if answer.args is not None and answer.args != out.event.args:
            out.event = replace(out.event, args=copy.deepcopy(answer.args))
            out.changed_by.append(hook.label)
        if answer.keep:
            out.keep = out.event.text
        if answer.text is not None and answer.text != out.event.text:
            out.event = replace(out.event, text=answer.text)
            out.changed_by.append(hook.label)
        if answer.structured is not None:
            out.event = replace(out.event, structured=copy.deepcopy(answer.structured))
        if answer.discard:
            out.discard_by, out.keep = hook.label, None


def state_name(plugin: Plugin, state: str) -> str:
    return f"{plugin.name}/{state}" if state else plugin.name


def plugin_dir(log: Log, name: str) -> Path:
    folder = log.folder / "plugins" / name
    folder.mkdir(exist_ok=True, mode=0o700)
    return folder


def check_answer(event: Event | type[Event], answer: Any, kind: str) -> dict[str, Any]:
    """The answer's fields that say something. Raises when the event, or this
    kind of hook, may not say it."""
    if not isinstance(answer, Answer):
        raise Junk(f"it answered with a {type(answer).__name__}, not an Answer")
    may = allowed(event, kind)
    said: dict[str, Any] = {}
    for name, wanted in _FIELDS.items():
        value = getattr(answer, name)
        if value is None or value is False:
            continue
        if not isinstance(value, wanted) or (name in ("deny", "stop") and not value.strip()):
            raise Junk(f"`{name}` must be a {wanted.__name__}, and not empty")
        if name not in may:
            raise Junk(f"a hook that is there to {kind} cannot answer {event.name} with `{name}`")
        said[name] = value
    if "stop" in said and (said["stop"] in REASONS or not _REASON.fullmatch(said["stop"])):
        raise Junk("`stop` is one word like out_of_samples, and not one of the harness's own")
    if ("keep" in said or "discard" in said) and "text" not in said:
        raise Junk("`keep` and `discard` go with a changed `text`")
    if "keep" in said and "discard" in said:
        raise Junk("`keep` and `discard` exclude each other")
    for name in ("args", "structured"):
        as_json(said.get(name), f"`{name}`")
    return said


def as_json(value: Any, what: str) -> str:
    try:
        return dumps(value)
    except (TypeError, ValueError):
        raise Junk(f"{what} is not JSON, or nested too deep") from None


def allowed(event: Event | type[Event], kind: str) -> frozenset[str]:
    more = {"change": event.changes, "decide": event.decisions}.get(kind, frozenset())
    return more | ({"note"} if event.notes else frozenset())
