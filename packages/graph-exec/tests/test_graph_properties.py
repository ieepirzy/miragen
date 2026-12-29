"""Random graphs against a run of the same calls one at a time.

Seeded generators instead of a property-testing library: the suite needs no
extra dependency, and a failing seed is the reproduction.
"""

from __future__ import annotations

import asyncio
import random

import pytest
from graph_fakes import World

from graph_exec import (
    DirSpill, GraphRun, Limits, ToolCall, ToolResult, parse, render, run_graph,
)

SEEDS = range(100)
TOOLS = ("look", "look", "look", "look", "change", "change", "break", "miss", "refuse", "vanish")


def random_graph(rng: random.Random) -> dict:
    nodes: list[dict] = []
    for i in range(rng.randint(1, 14)):
        earlier = [n["id"] for n in nodes[-5:]]
        node: dict = {"id": f"n{i}", "tool": rng.choice(TOOLS), "args": {"i": i}}
        if earlier and rng.random() < 0.4:
            node["needs"] = rng.sample(earlier, rng.randint(1, min(2, len(earlier))))
            node["when"] = rng.choice(("ok", "ok", "ok", "failed", "always"))
        if earlier and rng.random() < 0.4:
            node["args"]["ref"] = f"<{{{{{rng.choice(earlier)}}}}}>"
        if rng.random() < 0.2:
            node["each"] = rng.choice(earlier) if earlier and rng.random() < 0.5 else ["x", "y", "z"]
            node["args"]["item"] = "{{item}}"
        if rng.random() < 0.2:
            node["show"] = rng.random() < 0.5
        nodes.append(node)
    if rng.random() < 0.3:  # written in another order than they depend on each other
        rng.shuffle(nodes)
    return {"nodes": nodes}


def make(seed: int):
    spec = random_graph(random.Random(seed))
    return spec, parse(spec, World().traits)


async def run(graph, seed: int, **limits):
    world = World(seed)
    result = await render(await GraphRun(graph, world, Limits(**limits), graph_id="g").run())
    return world, result


def outcome(result):
    return [(n.node.id, n.status, n.reason, [(c.args, c.status, c.text) for c in n.calls])
            for n in result.run.nodes]


def by_hand_order(nodes: list[dict]) -> list[dict]:
    """The first one as written that can go, then the first of the others..."""
    todo, order = list(nodes), []
    while todo:
        done = {n["id"] for n in order}
        ready = next(n for n in todo if set(uses(n)) | set(n.get("needs", [])) <= done)
        todo.remove(ready)
        order.append(ready)
    return order


def uses(node: dict) -> list[str]:
    """Nodes whose output it takes: in its arguments, and as its items."""
    refs = [node["args"]["ref"].strip("<{}>")] if "ref" in node["args"] else []
    return refs + ([node["each"]] if isinstance(node.get("each"), str) else [])


async def one_at_a_time(nodes: list[dict], world: World) -> dict[str, tuple[str, str]]:
    """What a careful person would do by hand, written without the engine and
    its parser: one call at a time. id -> (status, output)."""
    done: dict[str, tuple[str, str]] = {}
    whole: dict[str, bool] = {}  # every call it was to make was made and ended
    for node in by_hand_order(nodes):
        name, each = node["id"], node.get("each")
        needs = [done[n][0] for n in {*node.get("needs", []), *uses(node)}]
        run_it = {"ok": all(s == "ok" for s in needs),
                  "failed": any(s in ("failed", "unknown") for s in needs),
                  "always": True}[node.get("when", "ok")]
        if not run_it:
            done[name], whole[name] = ("skipped", ""), False
            continue
        if not all(whole[s] for s in uses(node)):
            done[name], whole[name] = ("failed", ""), False
            continue
        items = [None] if each is None else each if isinstance(each, list) else [
            line for line in done[each][1].split("\n") if line]
        ref = node["args"].get("ref", "").strip("<{}>")
        if items and ref and done[ref][1] == "":
            done[name], whole[name] = ("skipped", ""), False
            continue
        results = []
        for i, item in enumerate(items):
            args = dict(node["args"])
            if ref:
                args["ref"] = f"<{done[ref][1]}>"
            if each is not None:
                args["item"] = item
            results.append(await _result(world, node["tool"], args, name, i))
            if results[-1][0] != "ok" and node["tool"] not in ("look", "miss"):
                break
        bad = [s for s, _ in results if s != "ok"]
        status = "denied" if "denied" in bad else (bad[0] if bad else "ok")
        done[name] = (status, "\n".join(text for _, text in results if text))
        whole[name] = len(results) == len(items) and not {"denied", "unknown"} & set(bad)
    return done


async def _result(world: World, tool: str, args: dict, node_id: str, index: int) -> tuple[str, str]:
    try:
        result = await world.tools[tool](ToolCall(tool, args, "g", node_id, index, ""))
    except FileNotFoundError:
        return "failed", ""
    return result.status, result.text


@pytest.mark.parametrize("seed", SEEDS)
async def test_a_graph_does_what_the_calls_would_do_one_at_a_time(seed):
    spec, graph = make(seed)
    _, result = await run(graph, seed)
    by_hand = await one_at_a_time(spec["nodes"], World())
    assert {n.node.id: (n.status, n.text) for n in result.run.nodes} == by_hand


@pytest.mark.parametrize("seed", SEEDS)
async def test_the_result_does_not_depend_on_who_finishes_first(seed):
    _, graph = make(seed)
    results = [(await run(graph, order))[1] for order in range(6)]
    results.append((await run(graph, 0, max_parallel=1))[1])
    assert len({r.text for r in results}) == 1
    assert all(outcome(r) == outcome(results[0]) for r in results)


@pytest.mark.parametrize("seed", SEEDS)
async def test_no_call_starts_before_its_needs_and_changes_never_overlap(seed):
    _, graph = make(seed)
    world, result = await run(graph, seed, max_parallel=3)
    needs = {n.id: set(n.needs) for n in graph.nodes}
    started: set[str] = set()
    ended_at: dict[str, int] = {}
    started_at: dict[str, int] = {}
    for at, (what, name) in enumerate(world.log):
        node_id = name.split("[")[0]
        if what == "start":
            started.add(node_id)
            started_at.setdefault(node_id, at)
        else:
            ended_at[node_id] = at
    for node_id in started:
        for need in needs[node_id] & started:
            assert ended_at[need] < started_at[node_id]
    assert world.overlaps == []
    assert world.most_active <= 3
    assert not world.active
    assert all(n.status is not None for n in result.run.nodes)


async def test_independent_reads_do_run_side_by_side():
    world = World(3)
    spec = {"nodes": [{"id": f"n{i}", "tool": "look"} for i in range(8)]}
    await run_graph(spec, world)
    assert world.most_active > 1


@pytest.mark.parametrize("seed", range(60))
async def test_a_cancel_at_any_moment_leaves_nothing_running(seed):
    rng = random.Random(seed)
    _, graph = make(seed)
    world = World(seed)
    run = GraphRun(graph, world)
    task = asyncio.create_task(run.run())
    await asyncio.sleep(rng.randrange(40) / 4_000)
    if rng.random() < 0.5:
        run.cancel()
        await task
    else:
        task.cancel()
        await asyncio.wait({task})
    calls = len(world.calls)
    assert not world.active
    assert all(n.status is not None for n in run.nodes)
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == {asyncio.current_task()}
    assert len(world.calls) == calls
    await render(run)


@pytest.mark.parametrize("seed", SEEDS)
async def test_the_text_never_passes_its_limit(seed, tmp_path):
    rng = random.Random(seed)
    most = rng.choice((2_000, 3_000, 8_000))
    world = World(seed)

    async def noise(call):
        size = rng.choice((0, 1, 50, 500, 5_000, 50_000))
        text = "".join(rng.choices("abc é漢\n", k=size))
        return ToolResult(rng.choice(("ok", "failed")), text, reason="r" * rng.randrange(400))

    world.add("noise", noise, read_only=True)
    nodes: list[dict] = [{"id": f"n{i}_{'x' * 28}"[:32], "tool": "noise"} for i in range(rng.randint(1, 31))]
    nodes.append({"id": "e", "tool": "noise", "each": list(range(rng.randint(1, 16))), "args": {"i": "{{item}}"}})
    spill = DirSpill(tmp_path) if rng.random() < 0.7 else None
    result = await run_graph({"nodes": nodes}, world, Limits(result_chars=most), spill=spill)
    assert len(result.text) <= most
    head = result.text.split("\n\n")[0]
    assert all(n.node.id in head for n in result.run.nodes)
    assert result.text == (await render(result.run, spill)).text
