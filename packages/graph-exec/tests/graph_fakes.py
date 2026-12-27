"""A host for the tests: tools with a shared state, run in a random order."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from typing import Any

from graph_exec import ToolCall, ToolResult, ToolTraits

Tool = Callable[[ToolCall], Awaitable[ToolResult]]


class World:
    """`version` is what the changing tools change and the reading ones see,
    so a call that ran at the wrong moment shows in its output."""

    def __init__(self, seed: int = 0) -> None:
        self.version = 0
        self.random = random.Random(seed)
        self.traits_of: dict[str, ToolTraits] = {}
        self.tools: dict[str, Tool] = {}
        self.log: list[tuple[str, str]] = []  # ("start" | "end", call id without the graph)
        self.calls: list[ToolCall] = []
        self.active: dict[str, bool] = {}  # running call -> does it change things
        self.overlaps: list[tuple[str, list[str]]] = []
        self.most_active = 0
        self.add("look", self._look, read_only=True)
        self.add("change", self._change)
        self.add("break", self._break)
        self.add("miss", self._miss, read_only=True)
        self.add("refuse", self._refuse)
        self.add("vanish", self._vanish)

    def add(self, name: str, tool: Tool, **traits: Any) -> None:
        self.tools[name], self.traits_of[name] = tool, ToolTraits(**traits)

    # the Dispatcher
    def traits(self, tool: str) -> ToolTraits | None:
        return self.traits_of.get(tool)

    async def call(self, call: ToolCall) -> ToolResult:
        name = call.call_id.split(":", 1)[1]
        changes = not self.traits_of[call.tool].read_only
        if self.active and (changes or any(self.active.values())):
            self.overlaps.append((name, list(self.active)))
        self.calls.append(call)
        self.active[name] = changes
        self.most_active = max(self.most_active, len(self.active))
        self.log.append(("start", name))
        try:
            for _ in range(self.random.randrange(6)):
                await asyncio.sleep(0)
            return await self.tools[call.tool](call)
        finally:
            del self.active[name]
            self.log.append(("end", name))

    # tools
    async def _look(self, call: ToolCall) -> ToolResult:
        return ToolResult("ok", f"v{self.version} {json.dumps(call.args, sort_keys=True)}")

    async def _change(self, call: ToolCall) -> ToolResult:
        self.version += 1
        return ToolResult("ok", f"now v{self.version}")

    async def _break(self, call: ToolCall) -> ToolResult:
        self.version += 1
        return ToolResult("failed", f"broke at v{self.version}", reason="exit 1")

    async def _miss(self, call: ToolCall) -> ToolResult:
        raise FileNotFoundError("no such file")

    async def _refuse(self, call: ToolCall) -> ToolResult:
        return ToolResult("denied", reason="not allowed")

    async def _vanish(self, call: ToolCall) -> ToolResult:
        self.version += 1
        return ToolResult("unknown", reason="the connection broke")


def fixed(text: str, status: Any = "ok", **more: Any) -> Tool:
    async def tool(call: ToolCall) -> ToolResult:
        return ToolResult(status, text, **more)

    return tool


async def echo(call: ToolCall) -> ToolResult:
    value = call.args.get("value")
    return ToolResult("ok", value if isinstance(value, str) else json.dumps(value))
