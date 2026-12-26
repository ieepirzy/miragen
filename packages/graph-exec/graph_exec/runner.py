"""The whole trip: what the model sent in, what the model reads out."""

from __future__ import annotations

from typing import Any

from graph_exec.engine import GraphRun
from graph_exec.limits import DEFAULT, Limits
from graph_exec.protocol import Dispatcher, Spill
from graph_exec.render import GraphResult, render
from graph_exec.spec import parse


async def run_graph(spec: Any, dispatcher: Dispatcher, limits: Limits = DEFAULT, *,
                    graph_id: str | None = None, spill: Spill | None = None) -> GraphResult:
    """Check, run and render a graph. Raises GraphError, with nothing run,
    when it cannot be run as written; anything that goes wrong after that is
    in the result. A host that wants to stop a graph and keep what there is
    uses GraphRun and its `cancel()`."""
    run = GraphRun(parse(spec, dispatcher.traits, limits), dispatcher, limits, graph_id=graph_id)
    return render(await run.run(), spill)
