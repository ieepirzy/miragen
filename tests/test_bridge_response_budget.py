"""The bridge MCP's results fit the clients' tool-result limits
(miragen.memory.response_budget; Tyyni's MCP response budget gate holds
every tool to 40,000 characters and warns from 32,000), and nothing is cut
out of reach: lists page with a cursor or an offset, a long value comes in
windows, and an item shortened inside names the call that reads it whole.
Following the continuations returns everything exactly once, in order.

Sizes are asserted as Tyyni measures them: the text blocks and the
structuredContent in compact JSON, the larger counting."""

from __future__ import annotations

import json

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from miragen.daemon.sessions.bridge_mcp import build_bridge_mcp
from miragen.memory.response_budget import RESPONSE_BUDGET_CHARS, dump, wire_size
from miragen.memory_mcp import build_memory_mcp
from tests.test_sessions_plane import Harness

PROJECT = "github.com/org/repo"
RUN = "run-budget"
WARN = 32_000
LONG = "Muuttokuorman budjettimittaus, varastointi ja pakkaus; \"the bridge\" keeps it.\n"


def _long(i: int, chars: int) -> str:
    return (f"budjettimittaus {i:03d}: " + LONG * (chars // len(LONG) + 1))[:chars]


async def _call(mcp, tool: str, args: dict) -> dict:
    result = await mcp.call_tool(tool, args)
    blocks, structured = (result if isinstance(result, tuple) else (result, None))
    text = sum(len(b.text) for b in blocks)
    wire = len(json.dumps(structured, ensure_ascii=False, separators=(",", ":"))) if structured else 0
    assert max(text, wire) <= WARN, (tool, text, wire)
    return json.loads(blocks[0].text)


def _bridge(tmp_path):
    h = Harness(tmp_path)
    return h, build_bridge_mcp(lambda: h.plane)


def _artifact(i: int, content: str, sources=()) -> dict:
    aid = f"a-{i:04d}"
    return {"id": aid, "kind": "report", "content": content, "properties": {"title": content[:120]},
            "producer": {"agent_id": "assistant", "run_id": RUN}, "sources": list(sources),
            "namespaces": [{"namespace": "mira", "tier": "provenance", "status": "confirmed",
                            "source": "run"}]}


def _seed_store(h, count=250, chars=1_500):
    h.fake_store.runs[RUN] = {"id": RUN, "agent_id": "assistant", "task": "t", "namespace": "mira",
                              "parent_run_id": None, "status": "running", "finished_at": None}
    for i in range(count):
        a = _artifact(i, _long(i, chars))
        h.fake_store.artifacts[a["id"]] = a


def test_wire_size_counts_the_escaped_structured_content():
    text = dump({"t": 'a "quoted"\nline'})
    assert wire_size({"t": 'a "quoted"\nline'}) == len(
        json.dumps({"result": text}, ensure_ascii=False, separators=(",", ":")))
    assert RESPONSE_BUDGET_CHARS < WARN


async def test_bridge_sessions_pages_under_the_budget_and_misses_none(tmp_path):
    h, mcp = _bridge(tmp_path)
    for i in range(200):
        remote = f"https://github.com/org/repo-{i % 50:02d}.git"
        common = dict(session=f"b-{i:03d}", cwd=f"/w/repo-{i % 50:02d}", host="vm", remote=True,
                      project_remote=remote)
        await h.send("SessionStart", source="startup", **common)
        await h.send("UserPromptSubmit", prompt=_long(i, 300), prompt_id=f"p-{i}", **common)
    seen, cursor, pages = [], None, 0
    while True:
        page = await _call(mcp, "bridge_sessions", {"active": False, "limit": 200, "cursor": cursor})
        assert page["count"] == len(page["sessions"]) > 0
        seen += [s["session"] for s in page["sessions"]]
        pages += 1
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert pages > 1
    assert sorted(seen) == sorted(f"claude-code:b-{i:03d}" for i in range(200))
    small = await _call(mcp, "bridge_sessions", {"active": False, "limit": 5})
    assert small["count"] == 5 and small["next_cursor"].startswith("o:5.")
    # A cursor is bound to the call's arguments: another listing refuses it.
    with pytest.raises(ToolError, match="other arguments"):
        await mcp.call_tool("bridge_sessions", {"active": True, "cursor": small["next_cursor"]})


async def test_memory_recall_pages_through_every_match_in_rank_order(tmp_path):
    h, mcp = _bridge(tmp_path)
    lifecycle, _, _ = await h.plane.lifecycle_for_project(h.plane.resolve_identity(PROJECT))
    for i in range(60):
        await lifecycle.remember(instance="seed", run_id=f"seed-{i}", content=_long(i, 2_000))
    full = await lifecycle.client.search_memory({
        "scope_ids": list(lifecycle.spec.scopes.read), "query_text": "budjettimittaus", "limit": 50})
    seen, cursor, pages = [], None, 0
    while True:
        result = await _call(mcp, "memory_recall", {
            "query": "budjettimittaus", "project": PROJECT, "limit": 50, "cursor": cursor})
        assert result["items"]
        seen += [i["record_id"] for i in result["items"]]
        pages += 1
        cursor = result["next_cursor"]
        if cursor is None:
            break
    assert pages > 1
    assert seen == [i["record_id"] for i in full["items"]]
    # A small page offers the next one: there are more matches than it showed.
    few = await _call(mcp, "memory_recall", {"query": "budjettimittaus", "project": PROJECT,
                                             "limit": 3})
    assert len(few["items"]) == 3 and few["next_cursor"].startswith("o:3.")
    with pytest.raises(ToolError, match="other arguments"):
        await mcp.call_tool("memory_recall", {"query": "something else", "project": PROJECT,
                                              "cursor": few["next_cursor"]})
    after = await _call(mcp, "memory_recall", {"query": "budjettimittaus", "project": PROJECT,
                                               "limit": 3, "cursor": few["next_cursor"]})
    assert [i["record_id"] for i in after["items"]] == seen[3:6]


async def test_an_oversized_record_is_cut_inside_and_read_whole_in_windows(tmp_path):
    h, mcp = _bridge(tmp_path)
    lifecycle, _, _ = await h.plane.lifecycle_for_project(h.plane.resolve_identity(PROJECT))
    noted = await lifecycle.remember(instance="seed", run_id="big", content="budjettimittaus big")
    payload = {"text": "budjettimittaus " + _long(7, 90_000), "notes": ["ä" * 20, "ö" * 20]}
    corrected = await lifecycle.correct(instance="seed", run_id=None, record_id=noted["record_id"],
                                        corrected_payload=payload, reason="budget test")
    assert corrected["status"] == "accepted"
    recalled = await _call(mcp, "memory_recall", {"query": "budjettimittaus", "project": PROJECT})
    item = recalled["items"][0]
    assert item["record_id"] == noted["record_id"]
    cut = item["truncated_fields"]
    assert "revision.payload.text" in cut["fields"] or "payload.text" in cut["fields"]
    assert cut["read_whole"].startswith(f"memory_read(record_id={noted['record_id']!r}")
    joined, offset, windows = "", 0, 0
    while offset is not None:
        read = await _call(mcp, "memory_read", {"record_id": noted["record_id"],
                                                "payload_offset": offset})
        window = read["payload_window"]
        assert window["offset"] == offset and read["revision"]["payload"] is None
        joined += window["json"]
        offset = window["next_payload_offset"]
        windows += 1
    assert windows > 1 and json.loads(joined) == payload
    # The run's own memory server reads it the same way.
    run_mcp = build_memory_mcp(lambda: (lifecycle, None))
    first = await _call(run_mcp, "memory_read", {"record_id": noted["record_id"]})
    assert first["payload_window"]["next_payload_offset"]


async def test_store_search_asks_again_for_what_fits_and_passes_the_cursor(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h)
    store = h.plane.store
    calls = []
    real = store.search

    async def search(**kwargs):
        calls.append(kwargs)
        result = await real(**kwargs)
        return {**result, "next_cursor": "store-cursor-2"}

    store.search = search
    first = await _call(mcp, "store_search", {"q": "budjettimittaus", "limit": 10})
    assert [c["limit"] for c in calls] == [10] and calls[0]["cursor"] is None
    # The store's cursor comes back inside the bridge's, bound to the search.
    assert first["next_cursor"].startswith("s.") and first["next_cursor"].endswith(":store-cursor-2")
    calls.clear()
    result = await _call(mcp, "store_search", {"q": "budjettimittaus", "limit": 200,
                                               "cursor": first["next_cursor"]})
    assert [c["limit"] for c in calls] == [200, len(result["items"])]
    assert all(c["cursor"] == "store-cursor-2" for c in calls)
    assert 0 < len(result["items"]) < 200 and result["next_cursor"].endswith(":store-cursor-2")
    with pytest.raises(ToolError, match="other arguments"):
        await mcp.call_tool("store_search", {"q": "other", "cursor": first["next_cursor"]})
    with pytest.raises(ToolError, match="next_cursor this tool returned"):
        await mcp.call_tool("store_search", {"q": "budjettimittaus", "cursor": "store-cursor-1"})


async def test_store_search_cuts_a_single_oversized_summary_inside(tmp_path):
    h, mcp = _bridge(tmp_path)
    store = h.plane.store

    async def search(**kwargs):
        return {"items": [{"id": "a-huge", "kind": "report", "preview": _long(1, 80_000)}],
                "next_cursor": "c2"}

    store.search = search
    result = await _call(mcp, "store_search", {"q": "x", "limit": 5})
    item = result["items"][0]
    assert item["id"] == "a-huge" and result["next_cursor"].endswith(":c2")
    assert item["truncated_fields"]["fields"] == {"preview": 80_000}
    assert item["truncated_fields"]["read_whole"] == "store_get_artifact(artifact_id='a-huge')"


async def test_a_long_artifact_comes_in_windows_that_join_to_its_content(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h, count=0)
    content = _long(1, 45_000) + ' "quoted" \n line\n' * 500 + "äö" * 3_000
    big = _artifact(9999, content)
    h.fake_store.artifacts[big["id"]] = big
    joined, offset, windows = "", 0, 0
    while offset is not None:
        result = await _call(mcp, "store_get_artifact", {"artifact_id": big["id"],
                                                         "content_offset": offset})
        window = result["content_window"]
        assert window["offset"] == offset and window["total_chars"] == len(content)
        joined += result["content"]
        offset = window["next_content_offset"]
        windows += 1
    assert joined == content and windows > 1
    small = _artifact(1, "short")
    h.fake_store.artifacts[small["id"]] = small
    whole = await _call(mcp, "store_get_artifact", {"artifact_id": small["id"]})
    assert whole["content"] == "short" and "content_window" not in whole


async def test_store_run_tree_pages_its_artifacts_and_cuts_a_long_one_inside(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h)
    big = _artifact(9999, _long(2, 60_000))
    h.fake_store.artifacts[big["id"]] = big
    seen, offset = [], 0
    while offset is not None:
        result = await _call(mcp, "store_run_tree", {"run_id": RUN, "artifacts_offset": offset})
        page = result["artifacts_page"]
        assert page["total"] == 251 and page["returned"] == len(result["artifacts"]) > 0
        for artifact in result["artifacts"]:
            seen.append(artifact["id"])
            if artifact["id"] == big["id"]:
                cut = artifact["truncated_fields"]
                assert cut["fields"]["content"] == 60_000
                assert cut["read_whole"] == (
                    f"store_get_artifact(artifact_id={big['id']!r}, content_offset=0)")
        offset = page["next_artifacts_offset"]
    assert seen == [f"a-{i:04d}" for i in range(250)] + [big["id"]]
    h.fake_store.runs["small"] = {**h.fake_store.runs[RUN], "id": "small"}
    small = await _call(mcp, "store_run_tree", {"run_id": "small"})
    assert small["artifacts"] == [] and "artifacts_page" not in small


async def test_a_large_lineage_tree_comes_flattened_in_pages(tmp_path):
    h, mcp = _bridge(tmp_path)
    store = h.plane.store

    def tree(prefix: str, depth: int, width: int) -> dict:
        children = [tree(f"{prefix}.{i}", depth - 1, width) for i in range(width)] if depth else []
        return {"id": prefix, "kind": "report", "children": children}

    whole = tree("root", 3, 14)  # 1 + 14 + 196 + 2,744 nodes

    async def lineage(artifact_id, *, direction="up", max_depth=10):
        return whole

    store.lineage = lineage
    nodes, cursor, pages = [], None, 0
    while True:
        result = await _call(mcp, "store_lineage", {"artifact_id": "root", "max_depth": 50,
                                                    "cursor": cursor})
        assert result["total_nodes"] == 2_955
        nodes += result["nodes"]
        pages += 1
        cursor = result["next_cursor"]
        if pages == 1:
            first_cursor = cursor
        if cursor is None:
            break
    assert pages > 1 and len(nodes) == 2_955
    with pytest.raises(ToolError, match="other arguments"):
        await mcp.call_tool("store_lineage", {"artifact_id": "root", "direction": "down",
                                              "max_depth": 50, "cursor": first_cursor})
    assert nodes[0] == {"id": "root", "kind": "report", "parent": None, "depth": 0}
    assert {n["id"] for n in nodes} == {
        "root", *(f"root.{a}" for a in range(14)),
        *(f"root.{a}.{b}" for a in range(14) for b in range(14)),
        *(f"root.{a}.{b}.{c}" for a in range(14) for b in range(14) for c in range(14))}
    assert all(n["parent"] == n["id"].rsplit(".", 1)[0] for n in nodes[1:])

    async def small_lineage(artifact_id, *, direction="up", max_depth=10):
        return tree("root", 1, 3)

    store.lineage = small_lineage
    plain = await _call(mcp, "store_lineage", {"artifact_id": "root"})
    assert len(plain["children"]) == 3 and "nodes" not in plain


async def test_store_put_artifact_answers_a_long_write_shortened_and_stores_it_whole(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h, count=0)
    content = _long(3, 60_000)
    result = await _call(mcp, "store_put_artifact", {
        "kind": "report", "content": content, "run_id": RUN,
        "properties": {"title": "a long design document"}})
    assert result["status"] == "accepted"
    artifact = result["artifact"]
    assert h.fake_store.artifacts[artifact["id"]]["content"] == content
    cut = artifact["truncated_fields"]
    assert cut["fields"]["content"] == 60_000
    assert cut["read_whole"] == f"store_get_artifact(artifact_id={artifact['id']!r}, content_offset=0)"
    short = await _call(mcp, "store_put_artifact", {"kind": "note", "content": "short",
                                                    "run_id": RUN})
    assert short["artifact"]["content"] == "short" and "truncated_fields" not in short["artifact"]
