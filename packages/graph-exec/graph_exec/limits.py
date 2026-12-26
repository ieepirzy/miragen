"""Hard bounds on one graph. The host sets them; the model cannot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_nodes: int = 32
    max_depth: int = 8  # nodes on the longest chain
    max_fan_out: int = 16  # nodes that wait on one node
    max_each: int = 16  # calls one `each` node may make
    max_calls: int = 128  # calls the whole graph could make
    max_parallel: int = 8
    args_chars: int = 20_000  # one node's arguments as written
    resolved_args_chars: int = 100_000  # the same, references filled in
    # One call's output. The rest is dropped, and a node that refers to the
    # output fails instead of working on part of it.
    output_chars: int = 1_000_000
    # The whole result text: about 2,000 tokens at 4 characters a token. At
    # least 2,000 characters, so that every node's status always fits.
    result_chars: int = 8_000
    # None: the host keeps the time, and cancels the graph when it is up. A
    # node cannot ask for a `timeout_s` then. For a host whose clock stands
    # still during approvals in a way it cannot tell us (`ToolCall.waiting`).
    node_timeout_s: float | None = 120.0
    max_node_timeout_s: float = 600.0
    graph_timeout_s: float | None = 600.0
    # How long a cancelled call may take to stop before the graph goes on
    # without it (and starts nothing more).
    cancel_grace_s: float = 10.0

    def __post_init__(self) -> None:
        if self.result_chars < 2_000 or self.max_nodes > 32:
            raise ValueError("result_chars must be 2,000 or more, and max_nodes 32 or fewer")


DEFAULT = Limits()
