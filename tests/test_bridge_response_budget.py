"""The bridge MCP's results fit the clients' tool-result limits
(bridge_mcp.RESPONSE_BUDGET_CHARS; Tyyni's MCP response budget gate holds
every tool to 40,000 characters and warns from 32,000): the listing tools
page with a cursor or an offset, a long artifact comes in content windows,
recall drops its lowest-ranked matches and says so, and lineage gets
shallower. Following the cursors returns everything exactly once."""

from __future__ import annotations

import json

from miragen.daemon.sessions.bridge_mcp import RESPONSE_BUDGET_CHARS, build_bridge_mcp
from tests.test_sessions_plane import Harness, envelope

PROJECT = "github.com/org/repo"
RUN = "run-budget"
WARN = 32_000
LONG = "Muuttokuorman budjettimittaus, varastointi ja pakkaus; the bridge keeps it. "


def _long(i: int, chars: int) -> str:
    return (f"budjettimittaus {i:03d}: " + LONG * (chars // len(LONG) + 1))[:chars]


async def _call(mcp, tool: str, args: dict) -> dict:
    result = await mcp.call_tool(tool, args)
    blocks = result[0] if isinstance(result, tuple) else result
    text = blocks[0].text
    # What Tyyni measures: the larger of the text and the structuredContent
    # ({"result": <the text>}).
    assert len(json.dumps({"result": text}, ensure_ascii=False)) <= WARN, tool
    return json.loads(text)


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
    assert small["count"] == 5 and small["next_cursor"] == "o:5"


async def test_memory_recall_drops_the_lowest_ranked_and_says_so(tmp_path):
    h, mcp = _bridge(tmp_path)
    lifecycle, _, _ = await h.plane.lifecycle_for_project(h.plane.resolve_identity(PROJECT))
    for i in range(60):
        await lifecycle.remember(instance="seed", run_id=f"seed-{i}", content=_long(i, 2_000))
    full = await lifecycle.client.search_memory({
        "scope_ids": list(lifecycle.spec.scopes.read), "query_text": "budjettimittaus", "limit": 50})
    result = await _call(mcp, "memory_recall", {"query": "budjettimittaus", "project": PROJECT,
                                                "limit": 50})
    kept = result["items"]
    assert 0 < len(kept) < 50
    assert [i["record_id"] for i in kept] == [i["record_id"] for i in full["items"][:len(kept)]]
    assert result["truncated"]["returned"] == len(kept)
    assert result["truncated"]["omitted"] == 50 - len(kept)
    few = await _call(mcp, "memory_recall", {"query": "budjettimittaus", "project": PROJECT,
                                             "limit": 3})
    assert len(few["items"]) == 3 and "truncated" not in few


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
    result = await _call(mcp, "store_search", {"q": "budjettimittaus", "limit": 200,
                                               "cursor": "store-cursor-1"})
    assert [c["limit"] for c in calls] == [200, len(result["items"])]
    assert all(c["cursor"] == "store-cursor-1" for c in calls)
    assert 0 < len(result["items"]) < 200 and result["next_cursor"] == "store-cursor-2"
    calls.clear()
    await _call(mcp, "store_search", {"q": "budjettimittaus", "limit": 10})
    assert [c["limit"] for c in calls] == [10] and calls[0]["cursor"] is None


async def test_a_long_artifact_comes_in_windows_that_join_to_its_content(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h, count=0)
    content = _long(1, 45_000) + ' "quoted" \n line\n' * 500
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


async def test_store_run_tree_pages_its_artifacts(tmp_path):
    h, mcp = _bridge(tmp_path)
    _seed_store(h)
    seen, offset = [], 0
    while offset is not None:
        result = await _call(mcp, "store_run_tree", {"run_id": RUN, "artifacts_offset": offset})
        page = result["artifacts_page"]
        assert page["total"] == 250 and page["returned"] == len(result["artifacts"]) > 0
        seen += [a["id"] for a in result["artifacts"]]
        offset = page["next_artifacts_offset"]
    assert seen == [f"a-{i:04d}" for i in range(250)]
    h.fake_store.runs["small"] = {**h.fake_store.runs[RUN], "id": "small"}
    small = await _call(mcp, "store_run_tree", {"run_id": "small"})
    assert small["artifacts"] == [] and "artifacts_page" not in small


async def test_store_lineage_gets_shallower_until_it_fits(tmp_path):
    h, mcp = _bridge(tmp_path)
    store = h.plane.store
    depths = []

    async def lineage(artifact_id, *, direction="up", max_depth=10):
        depths.append(max_depth)
        width = 2_000 if max_depth > 6 else 20
        return {"id": artifact_id, "children": [{"id": f"x-{i:05d}", "children": []}
                                                for i in range(width)]}

    store.lineage = lineage
    result = await _call(mcp, "store_lineage", {"artifact_id": "a", "max_depth": 50})
    assert depths == [50, 25, 12, 6]
    assert result["depth_limited"]["max_depth"] == 6
    depths.clear()
    plain = await _call(mcp, "store_lineage", {"artifact_id": "a", "max_depth": 5})
    assert depths == [5] and "depth_limited" not in plain


def test_the_page_stops_under_the_gate_warn_line():
    assert RESPONSE_BUDGET_CHARS < WARN
