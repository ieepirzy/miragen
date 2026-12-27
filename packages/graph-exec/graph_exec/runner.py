"""The whole trip: what the model sent in, what the model reads out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from graph_exec import filters
from graph_exec.engine import GraphRun
from graph_exec.limits import DEFAULT, Limits
from graph_exec.protocol import Dispatcher, Left, Spill
from graph_exec.render import GraphResult, render
from graph_exec.spec import Graph, GraphError, parse


async def run_graph(spec: Any, dispatcher: Dispatcher, limits: Limits = DEFAULT, *,
                    graph_id: str | None = None, spill: Spill | None = None,
                    left: Callable[[], Left] | None = None) -> GraphResult:
    """Check, run and render a graph. Raises GraphError, with nothing run,
    when it cannot be run as written; anything that goes wrong after that is
    in the result.

    `left` says what the host can still give (time, calls): the graph stops
    before that is used up, so that what it has is not lost. A host that wants
    to stop a graph and keep what there is uses GraphRun and its `cancel()`."""
    graph = parse(spec, dispatcher.traits, limits)
    await _check_patterns(graph)
    run = GraphRun(graph, dispatcher, limits, graph_id=graph_id, left=left)
    return render(await run.run(), spill)


async def _check_patterns(graph: Graph) -> None:
    used = [(node.id, one["grep"]) for node in graph.nodes for one in node.filters if "grep" in one]
    wrong = await filters.wrong_patterns(pattern for _, pattern in used)
    if wrong:
        raise GraphError([f"node '{name}': \"grep\": {pattern!r} is not a valid regular expression "
                          f"({wrong[pattern]})" for name, pattern in used if pattern in wrong])
