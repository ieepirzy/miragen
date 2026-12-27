"""What a graph saves on one scripted task: get to know a repository.

    pip install -e "./packages/graph-exec[mcp]" tiktoken
    python packages/graph-exec/benchmarks/orient.py [FOLDER]

No model takes part. The calls are written down here, and all ways of making
them ask for the same things. So this counts requests and tokens; it says
nothing about whether a model would write the graph, or write it correctly.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import tiktoken

from graph_exec import GraphResult, Limits, ToolCall, run_graph
from graph_exec.local import files, git
from graph_exec.local.config import Config
from graph_exec.local.tools import LocalTools
from graph_exec.mcp_server import build

ENCODING = tiktoken.get_encoding("o200k_base")  # not the tokenizer of every provider
FIRST: list[tuple[str, str, dict[str, Any]]] = [
    ("top", "list", {}),
    ("readme", "read", {"path": "README.md", "limit": 40}),
    ("project", "read", {"path": "pyproject.toml", "limit": 40}),
    ("log", "git", {"args": ["log", "--oneline", "-10"]}),
    ("state", "git", {"args": ["status", "-sb"]}),
    ("mains", "search", {"pattern": "^def main", "files": True, "glob": "*.py"}),
]
READS = 4  # of the files the search found
LINES = 30


def tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False,
                                                           separators=(",", ":"))
    return len(ENCODING.encode(text, disallowed_special=()))


def single_tools(tools: LocalTools) -> list[dict[str, Any]]:
    """The same four tools, given to the model one by one."""
    schemas = {"read": files.READ, "list": files.LIST, "search": files.SEARCH, "git": git.SCHEMA}
    about = dict(line.removeprefix("- ").split(" ", 1) for line in tools.about().splitlines())
    return [{"name": name, "description": about[name], "input_schema": schema}
            for name, schema in schemas.items()]


class Talk:
    """A conversation. Each request sends all that came before it again."""

    def __init__(self, definitions: Any) -> None:
        self.definitions = tokens(definitions)
        self.requests = self.written = self.results = self.sent = 0

    def turn(self, calls: list[Any], results: list[str]) -> None:
        self._request()
        self.written += sum(map(tokens, calls))
        self.results += sum(map(tokens, results))

    def _request(self) -> None:
        self.requests += 1
        self.sent += self.definitions + self.written + self.results

    def row(self, name: str) -> str:
        self._request()  # the answer, with all of it read
        return (f"| {name} | {self.requests} | {self.definitions:,} | {self.written:,} | "
                f"{self.results:,} | {self.sent:,} |")


async def one(tools: LocalTools, name: str, args: dict[str, Any]) -> str:
    result = await tools.call(ToolCall(name, args, "bench", "n", None, ""))
    assert result.status == "ok", (name, args, result)
    return result.text


async def main(root: Path) -> None:
    service = build(Config(roots=(root,)))
    tools = service.tools
    first = [({"name": name, "input": args}, await one(tools, name, args)) for _, name, args in FIRST]
    found = first[-1][1].splitlines()[:READS]
    then = [({"name": "read", "input": args}, await one(tools, "read", args))
            for args in ({"path": path, "limit": LINES} for path in found)]

    serial, parallel = Talk(single_tools(tools)), Talk(single_tools(tools))
    for call, result in [*first, *then]:
        serial.turn([call], [result])
    for batch in (first, then):
        parallel.turn([call for call, _ in batch], [result for _, result in batch])

    nodes: list[dict[str, Any]] = [{"id": i, "tool": name, "args": args} for i, name, args in FIRST]
    nodes[-1]["filter"] = [{"head": READS}]
    nodes.append({"id": "src", "tool": "read", "each": "mains",
                  "args": {"path": "{{item}}", "limit": LINES}})
    graph = {"nodes": nodes}
    definition = service.tool.model_dump(mode="json", by_alias=True, exclude_none=True)
    offered = {"name": definition["name"], "description": definition["description"],
               "input_schema": definition["inputSchema"]}

    async def as_graph(limits: Limits) -> tuple[Talk, GraphResult]:
        result = await run_graph(graph, tools, limits, spill=service.spill)
        assert result.ok, result.text
        talk = Talk(offered)
        talk.turn([{"name": "run_graph", "input": graph}], [result.text])
        return talk, result

    capped, short = await as_graph(service.limits)
    whole, _ = await as_graph(Limits(result_chars=100_000))
    print(f"The definition of run_graph: {tokens(offered):,} tokens, "
          f"{tokens(definition):,} with its annotations")
    print(f"The four tools one by one: {tokens(single_tools(tools)):,} tokens\n")
    print("| | requests | definitions | written by the model | results | input sent, all requests |")
    print("|---|---|---|---|---|---|")
    print(serial.row("one call at a time"))
    print(parallel.row("side by side, then the reads"))
    print(whole.row("one graph, nothing cut"))
    print(capped.row("one graph, as shipped"))
    print(f"\nAs shipped, {len(short.spilled)} of {len(first) + len(then)} outputs were cut and kept in files.")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()))
