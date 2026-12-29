"""Hard bounds on one graph. The host sets them; the model cannot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_nodes: int = 32
    max_each: int = 16  # calls one `each` node may make
    max_calls: int = 128  # calls the whole graph could make
    max_parallel: int = 8
    graph_chars: int = 200_000  # the graph as the model wrote it
    args_chars: int = 20_000  # one node's arguments as written
    resolved_args_chars: int = 100_000  # the same, references filled in
    # One call's output. What is over it is dropped, and a node that refers to
    # the output fails instead of working on part of it.
    output_chars: int = 1_000_000
    # How many outputs of that length a graph may keep, text and structured
    # content together, after their filters. Past that a call keeps the start and
    # the end of its output, and no node gets it. Which ones depends on the order
    # they ended in.
    kept_outputs: int = 8
    # What a graph may read in its outputs, for filters, `each` and references,
    # in units of about 0.1 µs of work: what a line, an item or a character costs
    # is in `reading`, and it is counted each time. All of it is about 5 s, and
    # the children that match patterns come on top. The result text has the same
    # once more.
    reading: int = 50_000_000
    # The whole result text: about 2,000 tokens at 4 characters a token. For a
    # model that cannot open the files with the rest, set it higher. At least
    # 2,000 characters, so that every node's status always fits.
    result_chars: int = 8_000
    node_timeout_s: float = 120.0
    max_node_timeout_s: float = 600.0
    graph_timeout_s: float = 600.0
    # How long a cancelled call may take to stop before the graph goes on
    # without it (and starts nothing more).
    cancel_grace_s: float = 5.0
    # How long before the host's own time is up (`Left.seconds`) the graph
    # stops, so that what it has still reaches the model.
    reserve_s: float = 10.0

    def __post_init__(self) -> None:
        if self.result_chars < 2_000 or self.max_nodes > 32:
            raise ValueError("result_chars must be 2,000 or more, and max_nodes 32 or fewer")


DEFAULT = Limits()
