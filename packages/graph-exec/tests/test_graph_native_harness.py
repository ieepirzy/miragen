"""The engine behind the tool API of miragen's native harness, as its design
note describes it (docs/design/native-harness.md, "Calling tools from a tool").

`Outer` copies that API: `tools()`, `dispatch()` and its `Result`. `Bridge` is
all a plugin needs between the two. If something in a `Result` could not be
passed on, it would show here.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

from graph_exec import (
    DirSpill, GraphError, Limits, ToolCall, ToolResult, ToolTraits, input_schema, run_graph,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Result:
    status: Literal["ok", "failed", "not_run"]
    text: str
    structured: Any = None
    cut: bool = False


class Outer:
    """The call that carries the graph."""

    id = "call_7"

    def __init__(self, folder: Path, **tools: Any) -> None:
        self.dir = folder
        self._tools = tools
        self.log: list[tuple[str, str]] = []  # (tool, outcome), in the harness's words

    def tools(self) -> tuple[ToolSpec, ...]:
        text = {"type": "object", "properties": {"q": {"type": "string"}, "n": {
            "anyOf": [{"type": "integer"}, {"type": "null"}]}}, "required": ["q"]}
        return tuple(ToolSpec(name, "", text) for name in [*self._tools, "graph"])

    async def dispatch(self, tool: str, args: dict[str, Any]) -> Result:
        try:
            result = await self._tools[tool](args)
        except asyncio.CancelledError:
            self.log.append((tool, "unknown"))
            raise
        self.log.append((tool, {"not_run": "denied"}.get(result.status, result.status)))
        return result


class Bridge:
    def __init__(self, outer: Outer, read_only: frozenset[str]) -> None:
        self.outer, self.read_only = outer, read_only
        self.specs = {spec.name: spec for spec in outer.tools()}

    def traits(self, tool: str) -> ToolTraits | None:
        if (spec := self.specs.get(tool)) is None:
            return None
        return ToolTraits(read_only=tool in self.read_only, parameters=spec.parameters,
                          blocked="a graph cannot hold a graph" if tool == "graph" else None)

    async def call(self, call: ToolCall) -> ToolResult:
        result = await self.outer.dispatch(call.tool, call.args)
        return ToolResult("denied" if result.status == "not_run" else result.status, result.text,
                          structured=result.structured, cut=result.cut)


# The turn's clock counts, and it stands still while a person decides.
LIMITS = Limits(node_timeout_s=None, graph_timeout_s=None)


async def go(outer: Outer, *nodes: dict[str, Any]):
    bridge = Bridge(outer, frozenset({"find", "read"}))
    return await run_graph({"nodes": list(nodes)}, bridge, LIMITS, graph_id=outer.id,
                           spill=DirSpill(outer.dir / "outputs"))


def answers(result: Result):
    async def tool(args: dict[str, Any]) -> Result:
        return result
    return tool


async def echo(args: dict[str, Any]) -> Result:
    return Result("ok", f"read {args['q']} {args.get('n')}")


async def test_structured_content_reaches_the_next_call_with_its_types(tmp_path):
    found = {"files": ["a.py", "b.py"], "line": 12}
    # The text is for people; the value is not in it.
    outer = Outer(tmp_path, find=answers(Result("ok", "2 files", structured=found)), read=echo)
    result = await go(outer, {"id": "f", "tool": "find", "args": {"q": "x"}},
                      {"id": "r", "tool": "read", "each": "f.files",
                       "args": {"q": "{{item}}", "n": "{{f.line}}"}})
    assert result.ok
    assert "read a.py 12" in result.text and "read b.py 12" in result.text
    assert outer.log == [("find", "ok"), ("read", "ok"), ("read", "ok")]


async def test_a_refused_call_keeps_its_reason_and_never_counts_as_done(tmp_path):
    refusal = Result("not_run", "Not run: refused by 'budget': the sample budget is used up.")
    outer = Outer(tmp_path, send=answers(refusal), read=echo)
    result = await go(outer, {"id": "s", "tool": "send", "args": {"q": "x"}},
                      {"id": "after", "tool": "read", "needs": ["s"], "args": {"q": "x"}},
                      {"id": "plan_b", "tool": "read", "needs": ["s"], "when": "failed",
                       "args": {"q": "x"}},
                      {"id": "other", "tool": "read", "args": {"q": "y"}})
    assert result.text.startswith("denied: s (Not run: refused by 'budget': the sample budget is "
                                  "used up.)\n")
    assert [n.status for n in result.run.nodes] == ["denied", "skipped", "skipped", "ok"]
    assert result.text.count("budget is used up") == 1  # not once more as an output
    assert result.to_dict()["nodes"][0]["calls"][0]["outcome"] == "denied"


async def test_a_text_the_harness_cut_is_not_passed_on(tmp_path):
    outer = Outer(tmp_path, find=answers(Result("ok", "a\n", cut=True)), read=echo)
    result = await go(outer, {"id": "f", "tool": "find", "args": {"q": "x"}},
                      {"id": "r", "tool": "read", "args": {"q": "{{f}}"}})
    assert [n.status for n in result.run.nodes] == ["ok", "failed"]
    assert outer.log == [("find", "ok")]


async def test_the_graph_is_held_against_the_schemas_before_anything_runs(tmp_path):
    outer = Outer(tmp_path, read=echo)
    with pytest.raises(GraphError) as error:
        await go(outer, {"id": "a", "tool": "read", "args": {"q": 3}},
                 {"id": "b", "tool": "read", "args": {"q": "x", "n": "many"}},
                 {"id": "c", "tool": "read", "args": {"query": "x"}},
                 {"id": "d", "tool": "graph", "args": {"q": "x"}},
                 {"id": "e", "tool": "read", "args": {"q": "x"}, "timeout_s": 5})
    text = str(error.value)
    assert "node 'a': read's 'q' is of type string, not 3" in text
    assert "node 'b': read's 'n' is none of the kinds it can be" in text
    assert "node 'c': read has no argument 'query'" in text
    assert "node 'd': 'graph' cannot be a node: a graph cannot hold a graph" in text
    assert "node 'e': there is no \"timeout_s\" here" in text
    assert outer.log == []
    offered = input_schema(outer._tools, LIMITS)["properties"]["nodes"]["items"]["properties"]
    assert "timeout_s" not in offered


async def test_when_the_turn_ends_every_call_has_ended_before_the_graph_does(tmp_path):
    running = asyncio.Event()

    async def slow(args: dict[str, Any]) -> Result:
        running.set()
        await asyncio.sleep(60)
        return Result("ok", "")

    outer = Outer(tmp_path, read=slow, send=slow)
    task = asyncio.create_task(go(outer, {"id": "a", "tool": "read", "args": {"q": "1"}},
                                  {"id": "b", "tool": "read", "args": {"q": "2"}},
                                  {"id": "c", "tool": "send", "args": {"q": "3"}}))
    await running.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert outer.log == [("read", "unknown"), ("read", "unknown")]


async def test_long_outputs_are_kept_in_the_sessions_folder(tmp_path):
    value = json.dumps({"rows": ["é" * 100] * 200}, ensure_ascii=False)
    outer = Outer(tmp_path, read=answers(Result("ok", value)))
    result = await go(outer, {"id": "a", "tool": "read", "args": {"q": "1"}})
    kept = Path(result.spilled["a"])
    assert kept.is_relative_to(tmp_path) and kept.read_text() == value
    assert str(kept) in result.text
