"""What a plugin of the native harness can rely on. All of it is here; a plugin
imports nothing else of miragen, and neither do miragen's own parts
(``miragen/harness/native/builtin``). docs/design/native-harness.md says why it
is like this.

A plugin is a ``Plugin(name=..., api=1, register=register)`` that a package
declares in the entry-point group ``miragen.native``. When a profile names it,
``register`` is called with a ``Registrar`` and adds what the plugin has. That
happens more than once: when the profile is checked, and for the agent that runs.
What each of these calls gave to ``on_close`` is called when its part is over, so
open nothing at the top of the module.

**A hook** is a function ``(state, event) -> Answer | None``, plain or async. It
keeps nothing itself: the harness hands it a copy of its state, and writes the
new one, together with the answer, into the session's log before the answer
takes effect. ``None`` means that it has nothing to say.

**When a hook fails** (it raises, does not answer in time, or answers what it
may not), an observing one is skipped. One that changes or decides fails closed,
unless it was registered with ``on_failure="open"``: the call does not run, the
result is withheld, the turn does not go on or does not end as a success. A
hook that did not answer in time counts as failed for the rest of the turn, also
when the answer comes after all.

**Never block in an async function** (``time.sleep``, ``subprocess.run``, a slow
library), nor in what you give to ``Call.update``: the whole agent then stands
still, with every other conversation, and no time limit works. A plain function
runs in a thread of its own and may block.

**Exceptions.** Of what a plugin raises, only the type and the line it came from
are written down, never the text, which may hold what the plugin was to remove.
Three kinds are for saying something, and their text is kept: ``PluginError``
while the plugin loads, ``ModelError`` of the model, and whatever a tool raises,
which is the result of the call and goes through the hooks like any other.

**Limits.** A state: 32 KB as JSON. Notes that come together: 20,000 characters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel

from miragen.memory.selection import SelectorError, resolve_api_key
from miragen.models import CallUsage
from miragen.plugins import API, Plugin, PluginError

__all__ = [
    "API", "Answer", "BaseModel", "Call", "CallUsage", "ContextFull", "Entry", "Event",
    "Facts", "InputReceived", "Kind", "Message", "ModelError", "ModelReply",
    "ModelRequest", "Outcome", "Plugin", "PluginError", "Registrar", "RequestRejected", "Scope",
    "StepCall", "StepFinished", "ToolCall", "ToolFinished", "ToolSpec", "ToolStarting",
    "TurnFinished", "TurnFinishing", "UNCHANGED", "Unavailable", "View", "api_key", "cut_middle",
]

# "turn": empty at each new message, in memory only. "session": as long as the
# conversation, in its log; a rotation starts it empty.
Scope = Literal["turn", "session"]
# What a hook does with an event. They run in this order. "change" hooks alter
# arguments or results; "decide" hooks refuse, and see what the first kind left;
# "observe" hooks keep a state and add notes.
Kind = Literal["change", "decide", "observe"]


class _Unchanged:
    def __repr__(self) -> str:
        return "UNCHANGED"

    def __copy__(self) -> _Unchanged:
        return self

    def __deepcopy__(self, memo: Any) -> _Unchanged:
        return self


UNCHANGED: Any = _Unchanged()


# ── events ───────────────────────────────────────────────────────────────────
# The names extend the vocabulary of miragen_hook/normalize.py. "-ing" is
# before and can still change; "-ed" has happened.

@dataclass(frozen=True, kw_only=True)
class Event:
    name: ClassVar[str]
    # What a hook may answer besides `state`: any kind, a "change" hook, a
    # "decide" hook.
    notes: ClassVar[bool] = False
    changes: ClassVar[frozenset[str]] = frozenset()
    decisions: ClassVar[frozenset[str]] = frozenset()

    instance: str
    run_id: str | None  # the run it is about; of an event that comes late, the run then
    step: int  # model requests made in this turn so far
    # The plugin's own folder in the session, for what does not fit in a state. It
    # moves with the session, and a rotation does not empty it.
    dir: Path


@dataclass(frozen=True, kw_only=True)
class InputReceived(Event):
    """A message arrived. A note goes before it."""

    name: ClassVar[str] = "input.received"
    notes: ClassVar[bool] = True

    text: str
    context: str | None  # miragen's memory packet for this run


@dataclass(frozen=True, kw_only=True)
class ToolStarting(Event):
    """A call is about to run: change its `args`, or `deny` it. The approval gate
    comes after the hooks and judges the arguments as they left them. The first
    refusal ends the row, so not every hook sees every call.

    `args` is what the tool gets, not the text the model wrote: a list that came
    as a string is a list here, and an argument the tool does not have is gone. What
    a hook changes is read in the same way before the next hook sees it. A call
    whose arguments do not fit never comes this far, or ends there.

    **Look at `defaults` too.** For `delete(path, recursive=True)` a model can write
    `{"path": "x"}`: then `recursive` is not in `args`, and is in `defaults`. They
    have the shape of `args`, with only what was left out: `{"job": {"force": true}}`
    for a field of a nested model.

    **For a tool of an MCP server only the server knows how it reads its
    arguments**: `args` is then what is sent to it, and `defaults` is empty. Refuse
    there what you do not recognise.

    The place to reserve something limited, in a "session" state. Keep the ids of
    the calls, not a number: see ToolFinished."""

    name: ClassVar[str] = "tool.starting"
    changes: ClassVar[frozenset[str]] = frozenset({"args"})
    decisions: ClassVar[frozenset[str]] = frozenset({"deny"})

    call_id: str
    tool: str
    args: dict[str, Any]
    # What was left out, and what the tool gets for it: also an id or the time, which
    # would be another one if it was made again.
    defaults: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None  # the call that made this one. Reserved: always None now


Outcome = Literal["ok", "failed", "denied", "cancelled", "unknown"]


@dataclass(frozen=True, kw_only=True)
class ToolFinished(Event):
    """A call has ended, whatever way. The place to give something back.

    Sent **at least once** for every call that got as far as `tool.starting`: after
    a crash, or to a hook that failed to answer, it comes again when the next turn
    begins, with `run_id` the run of the call. It also reaches hooks that never
    saw this call start, because another one refused it first. So count by
    `call_id`; a plain +1 and -1 goes wrong. A rotation of the session tells what is
    still to be told first, in at most 15 s, because the new log knows nothing of it.

    A "change" hook may alter the `text`, ask to `keep` the text it was given in
    `file`, or, when it removes something that must not be stored, to `discard`
    the original. It has to give `structured` back, changed or not, or nobody gets
    it: a hook that cleans only the text cannot leave a secret in the other."""

    name: ClassVar[str] = "tool.finished"
    notes: ClassVar[bool] = True
    changes: ClassVar[frozenset[str]] = frozenset({"text", "structured", "keep", "discard"})

    call_id: str
    tool: str
    args: dict[str, Any]
    # "denied" never ran: a hook or the gate refused it, or its arguments no longer
    # fitted after a hook had changed them, or were no longer those that were judged
    # when it was about to start. "cancelled" never ran: it was called off before.
    # "unknown" was called off while it ran, or its result was lost on the way: it
    # may have taken effect.
    outcome: Outcome
    text: str  # in full, as the hooks before this one left it
    # Where `keep` puts the text, for the model to find. Empty when the event comes
    # later, with only a sentence as `text`: nothing is left to keep or change.
    file: str
    parent_id: str | None = None  # see ToolStarting
    # The result as data, for the call that made this one. Reserved: always None now.
    structured: Any = None


@dataclass(frozen=True, kw_only=True)
class StepCall:
    id: str
    tool: str
    args: dict[str, Any]  # as the model wrote them
    ok: bool
    text: str  # as the model sees it


@dataclass(frozen=True, kw_only=True)
class StepFinished(Event):
    """Every call of one reply is done. A deciding hook may `stop` the turn, with a
    one-word reason of its own. The words of the harness are taken: answer, budget,
    error and the like."""

    name: ClassVar[str] = "step.finished"
    notes: ClassVar[bool] = True
    decisions: ClassVar[frozenset[str]] = frozenset({"stop"})

    calls: tuple[StepCall, ...]
    context_tokens: int  # about the size of the next request
    window_tokens: int
    input_tokens: int  # this turn's, all requests together
    cached_tokens: int
    spent_tokens: int  # what counts against the budget
    budget_tokens: int | None
    elapsed_s: float  # without the time spent waiting for a person
    limit_s: float


@dataclass(frozen=True, kw_only=True)
class TurnFinishing(Event):
    """The model wants to end the turn with `text`. `deny` sends it back to
    work, with the reason. Eight times in a row end the turn."""

    name: ClassVar[str] = "turn.finishing"
    decisions: ClassVar[frozenset[str]] = frozenset({"deny"})

    text: str
    sent_back: int  # times in a row, without a tool call between


@dataclass(frozen=True, kw_only=True)
class TurnFinished(Event):
    """The turn has ended: "answer", or the reason it was stopped for. Sent at
    least once for every turn, like ToolFinished. For one that died, the next
    turn sends it with the reason "interrupted", also when all that was missing was
    the last line of the log, and hooks have heard "answer" already."""

    name: ClassVar[str] = "turn.finished"

    reason: str
    text: str  # the answer, or the last thing the model said
    spent_tokens: int


@dataclass(frozen=True, kw_only=True)
class Answer:
    """What a hook gives back. A field that the event, or the hook's kind, does
    not allow makes it a failed hook."""

    state: Any = UNCHANGED  # JSON. Any hook may answer it
    note: str | None = None  # for the model, wrapped with the plugin's name
    args: dict[str, Any] | None = None  # tool.starting, change: all of them, not only the changed
    text: str | None = None  # tool.finished, change
    structured: Any = None  # tool.finished, change: JSON
    keep: bool = False  # with `text`: store the text the hook was given in `file`
    discard: bool = False  # with `text`: store it nowhere
    deny: str | None = None  # decide: no, and why; the model reads it
    stop: str | None = None  # step.finished, decide: one word like out_of_samples


# ── the model ────────────────────────────────────────────────────────────────

@dataclass(frozen=True, kw_only=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass(frozen=True, kw_only=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any] | None  # None: what the model wrote is not a JSON object
    written: str = ""  # ... and this is what it wrote


@dataclass(frozen=True, kw_only=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    text: str
    calls: tuple[ToolCall, ...] = ()  # assistant
    call_id: str = ""  # tool
    tool: str = ""  # tool
    ok: bool = True  # tool
    # assistant: ModelReply.raw, and who can read it. Others use text and calls. A
    # reply that was edited has none: what the provider said is no longer what is sent.
    raw: Any = None
    raw_kind: str = ""


@dataclass(frozen=True, kw_only=True)
class ModelRequest:
    """To be read only: the messages of the next request are the same objects."""

    model: str  # spec.model without "native:"
    system: str
    tools: tuple[ToolSpec, ...]
    messages: tuple[Message, ...]
    effort: str | None = None  # the run's, or the profile's


@dataclass(frozen=True, kw_only=True)
class ModelReply:
    text: str
    calls: tuple[ToolCall, ...] = ()
    # "cut_off": at the output limit. "refused": by the provider or the model.
    finish: Literal["done", "cut_off", "refused"] = "done"
    usage: CallUsage | None = None
    raw: Any = None  # the reply as the provider gave it, as JSON ...
    raw_kind: str = ""  # ... in a form this names


class ModelError(Exception):
    """The request failed, and asking again would not help: a wrong key, say. The
    text of this and of the three below is written down and shown to people: no key
    may be in it."""


def api_key(variable: str | None) -> str:
    """The key in `variable`, whose name is in a setting of the plugin. A setting
    called `..._env` is also what gives the agent that key. Ask for it with the
    first request: a profile is checked where there are no keys."""
    try:
        return resolve_api_key(variable)
    except SelectorError as exc:
        raise ModelError(str(exc)) from None


class Unavailable(ModelError):
    """The provider could not answer now: overloaded, 5xx, connection lost.
    The harness tries again."""


class RequestRejected(ModelError):
    """The provider refused the request itself."""


class ContextFull(RequestRejected):
    """... because it is longer than the model's window."""


# ── the conversation ─────────────────────────────────────────────────────────

@dataclass(frozen=True, kw_only=True)
class Entry:
    id: int
    role: Literal["user", "assistant", "tool", "note"]
    text: str
    calls: tuple[ToolCall, ...] = ()  # assistant
    call_id: str = ""  # tool
    tool: str = ""  # tool
    ok: bool = True  # tool
    source: str = ""  # note: the plugin that said it


@dataclass(frozen=True, kw_only=True)
class View:
    """What the next request would hold."""

    entries: tuple[Entry, ...]
    task: int  # the id of the message being worked on; it must stay
    context_tokens: int  # about
    window_tokens: int
    must_fit: bool = False  # the provider has said that it is too long
    dir: Path  # see Event


# ── tools ────────────────────────────────────────────────────────────────────

class Call(ABC):
    """The call a tool is serving. An async tool gets it by annotating a
    parameter with this class; the model does not see that parameter."""

    id: str
    instance: str
    run_id: str | None
    dir: Path  # see Event

    @abstractmethod
    async def update(self, scope: Scope, fn: Callable[[Any], Any], *, state: str = "") -> Any:
        """Change a state of the plugin (see Registrar.hook) to `fn(state)`, in one
        step with regard to its hooks and other calls. `fn` is a plain function.
        Returns the new state; if `fn` raises, nothing has changed. Refused once the
        call has ended, so a task that the tool left behind cannot use it."""


# ── registering ──────────────────────────────────────────────────────────────

@dataclass(frozen=True, kw_only=True)
class Facts:
    """What a plugin may know about the agent while it registers."""

    agent: str
    model: str  # spec.model without "native:"
    shell: bool  # the profile grants "run_code"
    home: Path  # the folder of the profile
    window_tokens: int
    max_output_tokens: int | None
    temperature: float | None


class Registrar(ABC):
    settings: Any  # the plugin's own settings, as its `settings` model
    facts: Facts

    @abstractmethod
    def model(self, fn: Callable[[ModelRequest], Awaitable[ModelReply]]) -> None:
        """Answer model requests. Exactly one enabled plugin does."""

    @abstractmethod
    def tool(self, fn: Callable[..., Any], *, name: str | None = None) -> None:
        """Give the model a tool. Its name, docstring and parameters are what the
        model sees. It returns text, or a dict, which the model gets as JSON.

        **When the turn is stopped**, or its time is over, an async function is
        cancelled and has 5 s to clean up. A plain one runs in a thread, which cannot
        be cancelled: it has 5 s to finish. After that the turn ends without it, its
        outcome is "unknown", and what it still does is seen by nobody.

        Its arguments are read, written as JSON for hooks and people to judge, and
        read again. A call for which the two do not mean the same is refused, so some
        types never work: `SecretStr`, which hides its value, or a validator that
        does not leave its own result as it is (`"a,b"` into a list)."""

    @abstractmethod
    def prompt(self, text: str, *, order: int = 0) -> None:
        """Add to the system text. A negative order puts it before the profile's
        instructions. It is made once, when the profile loads."""

    @abstractmethod
    def view(self, fn: Callable[[View], list[dict[str, Any]] | None], *, order: int = 0) -> None:
        """Edit what the model is sent, after each step. The new list is made of
        {"id": n} (as it is), {"id": n, "text": ...} (shorter, say) and
        {"role": "note", "text": ...} (new). What is not in it is left out of the
        next requests, and stays in the log. None leaves everything alone. At most
        5 s."""

    @abstractmethod
    def hook(self, event: str, fn: Callable[[Any, Any], Any], *, kind: Kind | None = None,
             match: str = "*", scope: Scope = "turn", state: str = "", order: int = 0,
             timeout_s: float = 5.0, on_failure: Literal["closed", "open"] = "closed") -> None:
        """Answer an event, by its full name.

        `kind`: "observe" if not given. It has to be given for tool.starting and
        turn.finishing, where a guard that only observes would guard nothing.
        `match`: a pattern for the whole name of the tool, with * ? and [abc].
        `state`: which of the plugin's states it has. Hooks and tools that name the
        same one, in the same scope, share it; "" is one like any other. Only one
        of them has it at a time.
        `order`: within its kind; equal ones go by the plugin's name. A profile can
        set it for a whole plugin.
        `timeout_s`: at most 30, and 600 for turn.finishing.
        It counts from when the hook runs."""

    @abstractmethod
    def on_close(self, fn: Callable[[], Any]) -> None:
        """Called once when the agent shuts down, or when the check of the profile that
        `register` was called for is over, for at most 10 s."""


def cut_middle(text: str, limit: int, note: str) -> str:
    """`text` in at most about `limit` characters: its start and its end, with
    `note` and what is missing between them."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 5
    tail = limit - head
    gone = text[head:len(text) - tail]
    return (f"{text[:head]}\n[... {len(gone):,} characters, {gone.count(chr(10)):,} lines "
            f"left out. {note}]\n{text[len(text) - tail:]}")
