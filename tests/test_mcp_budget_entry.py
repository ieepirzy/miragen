"""ci/mcp_stdio.py, the entry Tyyni's MCP response budget gate starts
(.tyyni/mcp-budget.json): the seeded servers list exactly the tools the
production builders do, every declared case names a listed tool and
behaves as it declares (a result, or an error where it says
expect_error), the fixed ids exist, and the stdio entry speaks MCP. A
drifted seed or a renamed tool fails here, in miragen's own CI, before the
gate measures anything."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

from ci import mcp_stdio

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / ".tyyni" / "mcp-budget.json").read_text())


def _server(name: str) -> dict:
    return next(s for s in CONFIG["servers"] if s["name"] == name)


def _payload(result):
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


@pytest.mark.parametrize("name", ["bridge", "memory"])
async def test_every_tool_has_a_case_and_every_case_behaves_as_declared(tmp_path, name):
    _, mcp = await mcp_stdio.build(name, tmp_path)
    listed = {t.name for t in await mcp.list_tools()}
    cases = _server(name)["cases"]
    assert {c["tool"] for c in cases} == listed
    for case in cases:
        if case.get("expect_error"):
            with pytest.raises(ToolError):
                await mcp.call_tool(case["tool"], case["arguments"])
            continue
        result = await mcp.call_tool(case["tool"], case["arguments"])
        if case["id"] == "largest-write":
            # A write case measures a write that happened, not a refusal.
            assert _payload(result).get("status") in ("accepted", "running", "succeeded"), case


async def test_the_seed_is_the_largest_realistic_data_under_fixed_ids(tmp_path):
    h, mcp = await mcp_stdio.build("bridge", tmp_path)
    record = _payload(await mcp.call_tool("memory_read", {"record_id": mcp_stdio.RECORD}))
    assert record["record_id"] == mcp_stdio.RECORD
    assert len(record["revision"]["payload"]["text"]) == 2_000
    recalled = _payload(await mcp.call_tool("memory_recall", {
        "query": mcp_stdio.QUERY, "project": mcp_stdio.PROJECT, "limit": 50}))
    assert len(recalled["items"]) == 50
    sessions = _payload(await mcp.call_tool("bridge_sessions", {"active": False, "limit": 200}))
    assert sessions["count"] == 200
    assert all(len(s["first_prompt"]) == 300 for s in sessions["sessions"] if s["first_prompt"])
    big = _payload(await mcp.call_tool("store_get_artifact", {"artifact_id": mcp_stdio.BIG}))
    assert len(big["content"]) == mcp_stdio.DOCUMENT_CHARS
    tree = _payload(await mcp.call_tool("store_run_tree", {"run_id": mcp_stdio.RUN}))
    assert len(tree["artifacts"]) == mcp_stdio.ARTIFACTS + 2
    lineage = _payload(await mcp.call_tool("store_lineage", {"artifact_id": mcp_stdio.DERIVED}))
    assert len(lineage["children"]) == mcp_stdio.SOURCES
    found = _payload(await mcp.call_tool("store_search", {"q": mcp_stdio.QUERY, "limit": 200}))
    assert len(found["items"]) == 200
    # The local session memory_for_resources inspects: a real git checkout.
    local = _payload(await mcp.call_tool("memory_for_resources", {
        "resources": [{"path": "pkg/module_00.py", "symbol": "handler_00"}],
        "project": mcp_stdio.LOCAL}))
    assert local.get("status") != "unverified", local


async def test_the_stdio_entry_speaks_mcp():
    params = StdioServerParameters(
        command=sys.executable, args=[str(ROOT / "ci" / "mcp_stdio.py"), "memory"], cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = {t.name for t in (await session.list_tools()).tools}
        assert tools == {"memory_read", "memory_remember", "memory_correct", "memory_checkpoint"}
        result = await session.call_tool("memory_read", {"record_id": mcp_stdio.RECORD})
        assert not result.isError
        assert json.loads(result.content[0].text)["record_id"] == mcp_stdio.RECORD
