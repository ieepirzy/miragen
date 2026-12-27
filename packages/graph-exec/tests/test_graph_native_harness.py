"""The engine behind the tool API of miragen's native harness, as its design
note describes it (docs/design/native-harness.md, "Calling tools from a tool")
with what its second review decided.

`Outer` copies that API: `tools()`, `dispatch()` and its `Result`,
`time_left()`, `dispatches_left`. `Bridge` is all a plugin needs between the
two. If something in a `Result` could not be
passed on, it would show here.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

from graph_exec import (
    DirSpill, GraphError, Left, ToolCall, ToolResult, ToolTraits, run_graph,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = False
    structured: bool = False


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
        self.dispatches_left = 200
        self.ends = time.monotonic() + 600
        self._tools = tools
        self.log: list[tuple[str, str]] = []  # (tool, outcome), in the harness's words

    def tools(self) -> tuple[ToolSpec, ...]:
        text = {"type": "object", "properties": {"q": {"type": "string"}, "n": {
            "anyOf": [{"type": "integer"}, {"type": "null"}]}}, "required": ["q"]}
        return tuple(ToolSpec(name, "", text, read_only=name in ("find", "read"),
                              structured=name == "find") for name in [*self._tools, "graph"])

    def time_left(self) -> float:
        return self.ends - time.monotonic()

    async def dispatch(self, tool: str, args: dict[str, Any]) -> Result:
        self.dispatches_left -= 1
        try:
            result = await self._tools[tool](args)
        except asyncio.CancelledError:
            self.log.append((tool, "unknown"))
            raise
        self.log.append((tool, {"not_run": "denied"}.get(result.status, result.status)))
        return result


class Bridge:
    def __init__(self, outer: Outer) -> None:
        self.outer = outer
        self.specs = {spec.name: spec for spec in outer.tools()}

    def traits(self, tool: str) -> ToolTraits | None:
        if (spec := self.specs.get(tool)) is None:
            return None
        return ToolTraits(read_only=spec.read_only, parameters=spec.parameters,
                          structured=spec.structured,
                          blocked="a graph cannot hold a graph" if tool == "graph" else None)

    async def call(self, call: ToolCall) -> ToolResult:
        result = await self.outer.dispatch(call.tool, call.args)
        return ToolResult("denied" if result.status == "not_run" else result.status, result.text,
                          structured=result.structured, cut=result.cut)

    def left(self) -> Left:
        return Left(seconds=self.outer.time_left(), calls=self.outer.dispatches_left)


async def go(outer: Outer, *nodes: dict[str, Any]):
    bridge = Bridge(outer)
    return await run_graph({"nodes": list(nodes)}, bridge, graph_id=outer.id,
                           spill=DirSpill(outer.dir / "outputs"), left=bridge.left)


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
                 {"id": "d", "tool": "graph", "args": {"q": "x"}})
    text = str(error.value)
    assert "node 'a': read's 'q' is of type string, not 3" in text
    assert "node 'b': read's 'n' is none of the kinds it can be" in text
    assert "node 'c': read has no argument 'query'" in text
    assert "node 'd': 'graph' cannot be a node: a graph cannot hold a graph" in text
    assert outer.log == []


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


async def test_a_call_that_needs_a_person_is_left_to_the_model(tmp_path):
    asks = Result("not_run", "Not run: it needs approval, call it directly.")
    outer = Outer(tmp_path, find=answers(Result("ok", "1 file", structured=["a.py"])), send=answers(asks),
                  read=echo)
    result = await go(outer, {"id": "f", "tool": "find", "args": {"q": "x"}},
                      {"id": "s", "tool": "send", "args": {"q": "{{f[0]}}"}},
                      {"id": "after", "tool": "read", "needs": ["s"], "args": {"q": "x"}})
    assert result.text == ("denied: s (Not run: it needs approval, call it directly.)\n"
                           "skipped: after (s was denied)\nok: f (1 lines hidden)\n"
                           '\n== s {"q":"a.py"}\nargs: {"q":"a.py"}\n')


async def test_a_value_the_harness_held_back_is_not_guessed(tmp_path):
    outer = Outer(tmp_path, find=answers(Result("ok", '{"files": ["[removed]"]}')), read=echo)
    result = await go(outer, {"id": "f", "tool": "find", "args": {"q": "x"}},
                      {"id": "r", "tool": "read", "each": "f.files", "args": {"q": "{{item}}"}})
    assert [n.status for n in result.run.nodes] == ["ok", "failed"]
    assert outer.log == [("find", "ok")] and "structured content is missing" in result.text


async def test_what_there_is_comes_back_before_the_turn_ends(tmp_path):
    outer = Outer(tmp_path, read=echo, send=echo)
    outer.dispatches_left = 1
    result = await go(outer, {"id": "a", "tool": "read", "args": {"q": "1"}},
                      {"id": "b", "tool": "send", "args": {"q": "2"}})
    assert result.text.startswith("skipped: b (it needs 1 calls, and 0 are left in this turn)\nok: a\n")
    outer = Outer(tmp_path, read=echo)
    outer.ends = time.monotonic() + 5
    result = await go(outer, {"id": "a", "tool": "read", "args": {"q": "1"}})
    assert result.text == "skipped: a (the time for this turn is nearly up)\n" and outer.log == []
