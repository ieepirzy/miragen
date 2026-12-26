"""What the engine and its host say to each other.

The host brings a `Dispatcher`: it knows the tools, decides whether a call
may run, runs it and records it. The engine never decides that a call is
allowed; it only decides when to ask.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

ResultStatus = Literal["ok", "failed", "denied", "pending", "cancelled", "unknown"]


@dataclass(frozen=True)
class ToolTraits:
    """What the host's tool registry says about a tool. Never taken from the
    model: a graph cannot claim that a call is harmless."""

    # Only a tool that is sure to change nothing may say True. False, the
    # default, also means "not known": the call then runs alone.
    read_only: bool = False
    # The JSON schema of its arguments, as the model would get it. Lets a wrong
    # name or value be reported before anything runs. None: not checked here.
    parameters: Mapping[str, Any] | None = None
    # Parameters that may not hold a reference to another node's output, for
    # text something will parse as code: a shell command, SQL.
    literal_args: frozenset[str] = frozenset()
    # Why this tool cannot be a node (it talks to the person, starts another
    # graph, ...). None: it can.
    blocked: str | None = None


@dataclass(frozen=True)
class ToolCall:
    """One call, with its final arguments: every reference is resolved. This
    is what the host's hooks, permission rules and audit must look at."""

    tool: str
    args: dict[str, Any]
    graph_id: str  # the id of the call that carried the graph: the parent
    node_id: str
    index: int | None  # position in an `each` node, else None
    args_digest: str
    _wait: Callable[[bool], None] = field(default=lambda _on: None, repr=False, compare=False)

    @property
    def call_id(self) -> str:
        suffix = "" if self.index is None else f"[{self.index}]"
        return f"{self.graph_id}:{self.node_id}{suffix}"

    @contextlib.contextmanager
    def waiting(self) -> Iterator[None]:
        """Put this around a wait for a person's approval: the node's and the
        graph's time limits do not run meanwhile."""
        self._wait(True)
        try:
            yield
        finally:
            self._wait(False)


@dataclass(frozen=True)
class ToolResult:
    """`failed`: it ran and went wrong. `denied`: the host's hooks or gate said
    no, so it never ran. `cancelled`: it never ran because the host is
    stopping. `unknown`: it was cut off while it ran and may have taken
    effect. `pending`: it has not run yet and may still (an approval that is
    delivered later). Only `ok` lets the nodes that need it start."""

    status: ResultStatus
    text: str = ""
    reason: str = ""  # one short line, e.g. "exit 1"; if empty, the first line of `text`
    structured: Any = None  # the value, if the tool gave one; else `text` is parsed on demand
    cut: bool = False  # the host already dropped part of `text`


class Dispatcher(Protocol):
    def traits(self, tool: str) -> ToolTraits | None:
        """None: there is no such tool (here, for this caller)."""
        ...

    async def call(self, call: ToolCall) -> ToolResult:
        """Gate, run and record one call, exactly as a single call would be.

        An exception counts as a failed call. When cancelled, it must not
        return before the work it started has ended."""
        ...


class Spill(Protocol):
    def __call__(self, text: str) -> str | None:
        """Keep `text` and return where the model can read it, or None if it
        could not be kept. The same text must give the same answer."""
        ...
