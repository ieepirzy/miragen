"""Outputs are taken in with a limit, and read in one place: in a thread, one
at a time, on a budget. Three reviews in a row had found one more way for an
output to hold up the whole process, so these are about the rule."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from graph_fakes import World, fixed

from graph_exec import (DirSpill, GraphError, GraphRun, Limits, ToolResult, engine, filters, parse, reading, refs, render,
                        run_graph)
from graph_exec import render as render_function
from graph_exec import spec as spec_module
from graph_exec.engine import NodeRun
from graph_exec.reading import TOO_MUCH, Reader, size, spend

M = 1_000_000
RECORDS = json.dumps([{"id": i, "name": f"file_{i}.py"} for i in range(3_000)])
OURS = {str(Path(module.__file__)) for module in (filters, refs, sys.modules[render_function.__module__])}
THEIRS = {str(Path(module.__file__)) for module in (copy, json)}  # if one of ours calls it


def node(name, tool="look", **more):
    return {"id": name, "tool": tool, **more}


def world_with_a_change(name, said):
    world = World()
    world.add(name, fixed(said))
    return world


def world_of(**outputs):
    world = World()
    for name, tool in outputs.items():
        world.add(name, tool if callable(tool) else fixed(tool), read_only=True)
    return world


# ── where ────────────────────────────────────────────────────────────────
async def test_nothing_goes_through_an_output_on_the_loop(tmp_path):
    """Whatever is added to these modules later is held to it as well."""
    lines, found = "word 12\n" * 9_000, set()
    world = world_of(records=RECORDS, lines=lines, bad=fixed(lines, "failed"), long=lines * 10,
                     why=fixed("", "failed", reason=lines),
                     rows=fixed("see the rows", structured=json.loads(RECORDS)))
    graph = parse({"nodes": [
        node("a", "records"), node("b", "records", filter=[{"json": "[*].name"}, {"grep": "7"}, {"head": 9}]),
        node("c", "lines", filter=[{"grep": "w.rd"}, {"tail": 3}]), node("d", "bad"), node("e", "long"),
        node("f", "rows"), node("g", each="b", args={"q": "{{item}} {{a[0].name}}"}), node("h", "lines", show=False),
        node("i", args={"q": "{{f[*].id}}", "r": "{{c}}"}), node("j", each="a", args={"q": "{{item.id}}"}),
        node("k", args={"q": "{{d}}"}, when="always"), node("l", "why"),
    ]}, world.traits)
    run = GraphRun(graph, world, Limits(output_chars=300_000))

    def watch(frame, event, arg):
        where = frame.f_code
        if event == "call" and where.co_filename in OURS and where is not render_function.__code__:
            found.add(where.co_name)
        if event == "call" and where.co_filename in THEIRS \
                and Path(frame.f_back.f_code.co_filename).parent == Path(filters.__file__).parent:
            found.add(where.co_name)
        if event == "c_call" and isinstance(on := getattr(arg, "__self__", None), (str, bytes, list, dict)) \
                and len(on) > 6_000:
            found.add(f"{arg.__name__}() in {where.co_name}")

    sys.setprofile(watch)  # this thread only
    try:
        result = await render(await run.run(), DirSpill(tmp_path))
    finally:
        sys.setprofile(None)
    assert found == set()
    assert {n.node.id for n in run.nodes if n.status == "ok"} == set("abcefghik"), result.text[:300]


async def test_one_at_a_time_for_each_graph(monkeypatch):
    at_work, most = [], []
    real = filters.apply

    def watched(*args, **more):
        at_work.append(threading.get_ident())
        most.append(len(at_work))
        time.sleep(0.01)
        at_work.pop()
        return real(*args, **more)

    monkeypatch.setattr(filters, "apply", watched)
    spec = {"nodes": [node("a", each=list(range(8)), args={"q": "{{item}}"}, filter=[{"head": 1}])]}
    await run_graph(spec, World())
    assert len(most) == 8 and max(most) == 1
    await asyncio.gather(*(run_graph(spec, World()) for _ in range(4)))
    assert max(most) > 1  # but graphs do not wait for each other


@pytest.mark.parametrize("said, chain", [
    ("\n" * 20_000 + "x", []), ("\n== " * (M // 4), []), ("[" + "1," * (M // 2 - 2) + "1]", [{"json": "[*]"}, {"grep": "1"}]),
    ("a\n" * (M // 2), [{"grep": "a"}, {"tail": 3}]), ('[{"y":[]}' + ',{"y":[1]}' * 90_000 + "]", []),
    ("[ " * (M // 2), [{"head": 1}]), ("\U0001f600\n" * (M // 2), [{"grep": "."}])],
    ids=["blank lines", "like our lines", "numbers", "short lines", "small records", "brackets", "wide"])
async def test_the_loop_goes_on_meanwhile(said, chain):
    """How much this process works between two turns of the loop: in seconds of
    its own, so that a machine with too much to do makes no difference. About
    0.1 s at most, and the limit is wide."""
    stops = [0.0]

    async def tick():
        last = time.process_time()
        while True:
            await asyncio.sleep(0.005)
            stops.append((now := time.process_time()) - last)
            last = now

    nodes = [node("a", "page", each=list(range(8)), args={"q": "{{item}}"}, filter=chain, show=True),
             node("one", "page"), *(node(f"r{i}", args={"q": ref}) for i, ref in enumerate(
                 ["{{one}}", "{{one[*].y[*]}}", ["{{one[*].y[*]}}"] * 50, "x {{one[0].y}}"])),
             *(node(f"e{i}", each=name, args={"q": "{{item}}"}) for i, name in enumerate(["a", "one", "one[*].y"]))]
    ticking = asyncio.create_task(tick())
    result = await run_graph({"nodes": nodes}, world_of(page=said), Limits(reading=M))
    ticking.cancel()
    assert max(stops) < 1, (max(stops), result.text[:300])


# ── how much ─────────────────────────────────────────────────────────────
LINES = "a line\n" * 5_000


@pytest.mark.parametrize("nodes, status, why", [
    ([node("a", "page", filter=[{"grep": "line"}])], "unread", ": narrow the call"),
    ([node("p", "page"), node("a", each="p", args={"q": "{{item}}"})], "failed", ": take less from the outputs before it"),
    ([node("p", "page"), node("a", args={"q": "{{p.x}}"})], "failed", ": take less from the outputs before it"),
    ([node("p", "list"), node("a", args={"q": "{{p[*].x}}"})], "failed", ": take less from the outputs before it"),
], ids=["filter", "each", "json", "path"])
async def test_the_budget_ends_every_kind_of_reading(nodes, status, why):
    world = world_of(page=LINES, list=json.dumps([{"x": 1}] * 3_000))
    more = [node("retry", "change", needs=["a"], when="failed"), node("next", "change", needs=["a"]), node("other")]
    result = await run_graph({"nodes": nodes + more}, world, Limits(reading=1_000, resolved_args_chars=M))
    ran = {run.node.id: run for run in result.run.nodes}
    assert (ran["a"].status, ran["a"].reason) == (status, TOO_MUCH + why) and TOO_MUCH in result.text
    assert [call.status for call in ran["a"].calls] == ["ok"] * (status == "unread")
    # A call that was made is not made again because nobody could read it.
    assert ran["retry"].status == ("skipped" if status == "unread" else "ok")
    assert ran["next"].status == "skipped" and ran["other"].status == "ok" and not result.ok


async def test_a_change_that_was_made_is_never_called_failed():
    """The model could take it for a reason to make the change again."""
    world = world_of(page=LINES)
    world.add("ship", fixed("release 7\nurl: x", structured={"release": 7}))
    result = await run_graph({"nodes": [
        node("p", "page", show=False), node("burn", args={"q": "{{p.x}}"}),
        node("ship", "ship", needs=["burn"], when="always"), node("filtered", "ship", needs=["burn"], when="always", filter=[{"grep": "url"}]),
        node("each", "ship", each=[{"v": 1}, {"v": 2}], args={"v": "{{item.v}}"}, filter=[{"head": 1}], needs=["burn"], when="always"),
        node("undo", "change", needs=["filtered"], when="failed"), node("tell", "change", needs=["filtered"]),
        node("after", "change", needs=["ship"]), node("again", "change", needs=["ship"], when="failed"),
    ]}, world, Limits(reading=1_000))
    lines, rest = result.text.split("\n\n", 1)
    assert lines.splitlines() == [
        "already done: ship, filtered, each, after; filtered, each may have undone some of it: look before you run any again",
        f"failed: burn ({TOO_MUCH}: take less from the outputs before it)",
        f"done, output not read: filtered ({TOO_MUCH})", f"done, output not read: each (2 done; {TOO_MUCH})",
        "skipped: undo (the calls it needs succeeded)", "skipped: tell (filtered is done, and its output was not read)",
        "skipped: again (nothing it needs failed)", "ok: p (5001 lines hidden), ship (output cut), after"]
    assert "narrow" not in result.text and rest.count("release 7\nurl: x") == 4 and not result.ok
    ship = result.run.nodes[2].calls[0]
    assert (ship.text, ship.data, ship.cut, ship.misfit) == ("release 7\nurl: x", None, True, "")
    assert [n["status"] for n in result.to_dict()["nodes"]][2:5] == ["ok", "unread", "unread"]


async def test_who_cannot_use_the_output_of_a_change_says_that_it_was_made():
    """The advice is for the next graph. Sent as it is, with the advice
    followed, it would make the change twice."""
    world = World()
    rows = json.dumps([f"x{i}" for i in range(40)])
    for name, said in (("long", "line\n" * 300_000), ("log", "[INFO] line\n" * 100_000), ("many", rows), ("mixed", f"note\n{rows}")):
        world.add(name, fixed(said))
        world.add(f"read_{name}", fixed(said), read_only=True)
    for before, first in (("", "already done: s. "), ("read_", "")):
        for source, user, advice in (
                (node("s", before + "long"), node("t", args={"q": "{{s}}"}), "the output of s was too long and part of it is missing: narrow that call"),
                (node("s", before + "log", filter=[{"head": 2}]), node("t", args={"q": "{{s}}"}), "the output of s was cut and starts like JSON"),
                (node("s", before + "many"), node("t", each="s", args={"q": "{{item}}"}), "s has 40 items and at most 16 can be run"),
                (node("s", before + "many", filter=[{"grep": "x1"}]), node("t", args={"q": "{{s}}"}), "the output of s is JSON, and its filter counts lines"),
                (node("s", before + "many", filter=[{"grep": "x1"}]), node("t", each="s", args={"q": "{{item}}"}), "the output of s is JSON, and its filter counts lines"),
                (node("s", before + "mixed", filter=[{"grep": "x1"}]), node("t", each="s", args={"q": "{{item}}"}), "the filter of s counts lines, and it left all of a JSON list"),
                (node("s", before + "many"), node("t", args={"q": "{{s[99]}}"}), "s[99]: the output has 40 items")):
            result = await run_graph({"nodes": [source, user]}, world)
            assert result.run.nodes[1].reason.startswith(first + advice) and f"failed: t ({first}{advice}" in result.text
    # Also if there is little room for reasons, for several, and with the budget used up.
    nodes = [node("s", "many"), node("u", "change", each=[1, 2], args={"q": "{{item}}"}), node("r", "read_many"),
             node("t", args={"q": "{{s[99]}} {{u}} {{r}}"}), *(node(f"p{i}", "read_long", needs=["t"], when="always") for i in range(9))]
    result = await run_graph({"nodes": nodes}, world, Limits(result_chars=2_000))
    assert "failed: t (already done: s, u. s[99]: " in result.text
    result = await run_graph({"nodes": [node("s", "many"), node("t", args={"q": "{{s[0]}}"})]}, world, Limits(reading=100))
    assert result.run.nodes[1].reason == f"already done: s. {TOO_MUCH}: take less from the outputs before it"


async def test_a_failure_anywhere_names_the_changes_that_were_made():
    """Sent again as a whole, the graph would make them again."""
    async def first_line(*nodes, limits=Limits()):
        return (await run_graph({"nodes": list(nodes)}, World(), limits)).text.splitlines()[0]

    changes = node("deploy", "change"), node("read", "look"), node("rel", "change", each=[1, 2], args={"q": "{{item}}"})
    assert await first_line(*changes, node("bad", "break")) == "do not run again, already done: deploy, rel"
    assert await first_line(*changes, node("no", "refuse")) == "do not run again, already done: deploy, rel"
    assert (await first_line(*changes)).startswith("ok: ")  # nothing failed
    assert (await first_line(*changes, node("undo", "change", needs=["deploy"], when="failed"))).startswith("skipped: undo")
    assert (await first_line(node("read", "look"), node("bad", "break"))).startswith("failed: bad")  # no change
    # The engine cannot know what these undid, and that has to be done again.
    advice = " may have undone some of it: look before you run any again"
    for when in ("failed", "always"):
        last = node("undo", "change", needs=["bad"], when=when)
        assert await first_line(*changes, node("bad", "break"), last) == f"already done: deploy, rel, undo; undo{advice}"
        last = node("undo", "break", needs=["bad"], when=when)  # it can have undone something and then failed
        assert await first_line(*changes, node("bad", "break"), last) == f"already done: deploy, rel; undo{advice}"
        # Nothing was made before it, whatever the order they are written in.
        assert await first_line(node("bad", "break"), last | {"tool": "change"}) == "do not run again, already done: undo"
        for nodes in ((last | {"tool": "change"}, node("late", "change")), (node("late", "change", needs=["undo"]), last | {"tool": "change"})):
            assert (await first_line(node("bad", "break"), *nodes)).startswith("do not run again, already done: undo, late")
    many = [node(f"u{i}", "change", needs=["bad"], when="always") for i in range(12)]
    assert (await first_line(node("deploy", "change"), node("bad", "break"), *many)).endswith(
        ", u8, and 3 more; u0, u1, u2, and 9 more" + advice)
    for nothing in (node("no", "refuse", needs=["bad"], when="failed"), node("look", needs=["bad"], when="failed"),
                    node("no", "refuse", each=[1, 2, 3], args={"q": "{{item}}"}, needs=["bad"], when="failed"),
                    node("undo", "change", needs=["read"], when="failed")):
        # Denied, only reads, the first denied and the others never made, not needed.
        assert await first_line(*changes, node("bad", "break"), nothing) == "do not run again, already done: deploy, rel"

    many = [node(f"c{i}", "change") for i in range(13)]
    assert await first_line(*many, node("bad", "break"), limits=Limits(result_chars=2_000)) \
        == "do not run again, already done: " + ", ".join(f"c{i}" for i in range(10)) + ", and 3 more"


async def test_only_a_change_that_was_made_is_said_to_be_done():
    result = await run_graph({"nodes": [
        node("bad", "break"), node("a", args={"q": "{{bad.x}}"}, when="always"),
        node("ok", "change"), node("b", args={"q": "{{bad.x}}"}, needs=["ok"], when="always"),
        node("none", "empty"), node("c", args={"q": "{{none}}"})]}, world_with_a_change("empty", ""))
    a, b, c = (result.run.nodes[i] for i in (1, 3, 5))
    assert a.status == b.status == "failed" and c.status == "skipped"
    assert "already done" not in a.reason + b.reason + c.reason


async def test_of_a_change_that_was_partly_made_only_the_calls_that_were_are_named():
    """The others are still to be done."""
    async def some(call):
        if call.args["q"] == "slow":
            await asyncio.sleep(30)
        return ToolResult("ok" if call.args["q"] == "good" else "failed", "x")
    world = World()
    world.add("some", some)

    async def lines(*items, **more):
        nodes = [node("s", "some", each=list(items), args={"q": "{{item}}"}, **more), node("bad", "miss"),
                 node("t", args={"q": "{{s}}"}, when="always")]
        result = await run_graph({"nodes": nodes}, world)
        return result.text.splitlines()[0], result.run.nodes[2].reason

    assert await lines("good", "bad", "good") == ("do not run again, already done: s[0]", "already done: s[0]. "
                                                  "the output of s is not whole: 1 of its items were not run")
    assert (await lines("good", "slow", timeout_s=1))[0] == "do not run again, already done: s[0]; may have been done: s[1]"
    assert (await lines(*["good"] * 8, "bad"))[0] == "do not run again, already done: s[0] to s[7]"
    assert (await lines("bad", "good"))[0].startswith("failed: s ")


async def test_a_change_that_was_cut_off_is_named_where_nothing_is_left_out():
    async def slow(call):
        await asyncio.sleep(30)

    async def vague(call):
        return ToolResult("unknown", "", reason="the connection was lost")

    async def wrong(call):
        return ToolResult("failed", "x " * 400, reason=f"{call.node_id} " + "reason " * 600)
    world = World()
    world.add("slow", slow)
    world.add("vague", vague)
    world.add("slow_read", slow, read_only=True)
    world.add("wrong", wrong, read_only=True)
    cut = [node("migrate", "slow", timeout_s=1), node("read", "slow_read", timeout_s=1)]
    others = [node(f"p{i}", "wrong") for i in range(20)]
    result = await run_graph({"nodes": [node("deploy", "change"), *cut, *others]}, world, Limits(result_chars=2_000))
    assert "may have taken effect" not in result.text  # there is no room for reasons
    assert result.text.startswith("do not run again, already done: deploy; may have been done: migrate\n")
    result = await run_graph({"nodes": [*cut, node("other", "vague"), node("late", "change", needs=["migrate"])]}, world)
    assert result.text.startswith("may have been done: migrate, other\n")
    many = [node(f"v{i}", "vague") for i in range(12)]
    line = (await run_graph({"nodes": many}, world)).text.splitlines()[0]
    assert line == "may have been done: " + ", ".join(f"v{i}" for i in range(10)) + ", and 2 more"


async def test_a_change_that_was_cut_off_and_undone():
    async def slow(call):
        await asyncio.sleep(30)
    world = World()
    world.add("slow", slow)
    result = await run_graph({"nodes": [
        node("migrate", "slow", timeout_s=0.2), node("undo", "change", needs=["migrate"], when="failed")]}, world)
    assert result.text.startswith("already done: undo; may have been done: migrate; undo may have undone some of it: look "
                                  "before you run any again\n")


async def test_only_the_first_line_says_what_to_do_about_a_change():
    """A later node can still undo it, so the rest could contradict that line."""
    result = await run_graph({"nodes": [
        node("s", "change"), node("f", "change", filter=[{"json": "a"}]), node("t", args={"q": "{{s.x}}"}),
        node("undo", "change", needs=["t"], when="failed")]}, World())
    first, rest = result.text.split("\n", 1)
    assert first == "already done: s, f, undo; undo may have undone some of it: look before you run any again"
    assert "failed: t (already done: s. " in rest and "== f\n(already done; the filter did not fit: " in rest
    assert "again" not in rest


async def test_what_a_change_said_is_shown_if_nobody_could_use_it():
    """It cannot be run again to see it. A tool that only reads can."""
    world = World()
    rows = json.dumps([f"x{i}" for i in range(40)])
    world.add("rows", fixed(rows))
    world.add("read_rows", fixed(rows), read_only=True)
    for tool, shown in (("rows", True), ("read_rows", False)):
        for user in (node("t", each="s", args={"q": "{{item}}"}), node("t", args={"q": "{{s[0]}}"}, needs=["bad"])):
            result = await run_graph({"nodes": [node("s", tool), node("bad", "miss"), user]}, world)
            assert not result.run.nodes[2].calls and (f"\n== s\n{rows}" in result.text) is shown, result.text
            assert ("lines hidden" in result.text) is not shown
            result = await run_graph({"nodes": [node("s", tool, show=False), node("bad", "miss"), user]}, world)
            assert "ok: s (1 lines hidden)" in result.text and rows not in result.text  # somebody wanted that
    # Not if it was used, nor if what was to use it is not needed.
    result = await run_graph({"nodes": [node("s", "rows"), node("bad", "miss"), node("t", args={"q": "{{s[0]}}"}),
                                        node("undo", "change", args={"q": "{{s}}"}, when="failed")]}, world)
    assert "ok: s (1 lines hidden)" in result.text and rows not in result.text


@pytest.mark.parametrize("most", [2_000, 8_000])
@pytest.mark.parametrize("size", [30, 500, 100_000])
async def test_what_a_change_said_leaves_the_others_their_room(most, size):
    """What went wrong comes first: its output, and the reasons."""
    async def wrong(call):
        return ToolResult("failed", "THE ERROR\n" + "line of the log\n" * 40, reason="exit 1")

    async def long(call):
        return ToolResult("failed", "", reason=f"{call.args['q']} " + "why " * 46 + "END")
    world = World()
    world.add("said", fixed("row of it\n" * (size // 10)))
    world.add("wrong", wrong)
    world.add("long", long)
    for count in (1, 3, 15):
        names = [f"e{i}" for i in range(count)]
        user = node("t", args={"q": " ".join("{{%s}}" % name for name in names)}, needs=["bad"])
        result = await run_graph({"nodes": [*(node(name, "said") for name in names), node("bad", "wrong"), user]},
                                 world, Limits(result_chars=most))
        assert "\n== bad\nTHE ERROR\n" + "line of the log\n" * 40 in result.text
        assert result.text.index("== bad") < result.text.index("== e0") and len(result.text) <= most
        others = [node(f"x{i}", "long", args={"q": str(i)}) for i in range(min(most // 350, 30 - count))]
        result = await run_graph({"nodes": [*(node(name, "said") for name in names), node("bad", "miss"), user, *others]},
                                 world, Limits(result_chars=most))
        assert result.text.count(" END)") == len(others) and "== e0" in result.text and len(result.text) <= most


@pytest.mark.parametrize("most", [2_000, 3_000, 8_000])
async def test_what_a_change_said_leaves_out_nothing_of_the_others(most):
    async def wrong(call):
        return ToolResult("failed", f"ERROR of {call.node_id}.\n" + "line of the log\n" * int(call.args["q"]), reason="exit 1")
    world = World()
    world.add("said", fixed("row of it\n" * 200))
    world.add("wrong", wrong)

    async def shown(count, length, **hidden):
        bad = [node(f"b{i}", "wrong", args={"q": str(length)}) for i in range(count)]
        result = await run_graph({"nodes": [
            node("e", "said", **hidden), *bad, node("t", args={"q": "{{e}}"}, needs=["b0"])]}, world, Limits(result_chars=most))
        assert len(result.text) <= most
        return [i for i in range(count) if f"ERROR of b{i}." in result.text]
    few = [(count, length) for count in (1, 2, 3, 18) for length in (5, 30, 60, 600)]
    nearly_too_many = [(most // 400 + more, length) for more in (-1, 0, 1, 2) for length in range(8, 27, 2)]
    for count, length in few + nearly_too_many:
        assert await shown(count, length) == await shown(count, length, show=False) != [], (count, length)
    if most == 2_000:  # next to nothing of each would be left, so a few are shown whole
        assert len(await shown(23, 3)) == 3


@pytest.mark.parametrize("most", [2_000, 3_000, 4_000])
async def test_not_only_the_names_of_files_are_left_of_many_short_errors(most):
    async def wrong(call):
        return ToolResult("failed", f"ERROR of {call.node_id}: " + "x" * call.args["q"], reason="exit 1")
    world, kept = World(), []
    world.add("said", fixed("row of it\n" * 200))
    world.add("wrong", wrong)

    def spill(text):
        kept.append(f"/home/somebody/.cache/graph-exec/0123456789abcdef/{len(kept):016x}.txt")
        return kept[-1]
    for count in range(3, 28):
        for length in range(80, 400, 40):
            kept.clear()
            result = await run_graph({"nodes": [
                node("e", "said"), *(node(f"b{i}", "wrong", args={"q": length}) for i in range(count)),
                node("t", args={"q": "{{e}}"}, needs=["b0"])]}, world, Limits(result_chars=most), spill=spill)
            assert "ERROR of b" in result.text and len(result.text) <= most, (count, length)
            assert all(path in result.text for path in result.spilled.values()), (count, length)


@pytest.mark.parametrize("most, short, long", [(4_000, 20, 2_500), (4_000, 24, 2_200), (2_000, 5, 1_500)])
async def test_a_long_error_leaves_out_none_of_the_short_ones(most, short, long):
    """Only the long one is cut, so only that one has to have enough left."""
    async def wrong(call):
        return ToolResult("failed", call.args["q"], reason="exit 1")
    world, kept = World(), []
    world.add("said", fixed("row of it\n" * 200))
    world.add("wrong", wrong)

    def spill(text):
        kept.append(text)
        return f"/kept/{len(kept)}.txt"
    result = await run_graph({"nodes": [
        node("e", "said"), node("long", "wrong", args={"q": "THE LONG ONE " + "word " * (long // 5)}),
        *(node(f"b{i}", "wrong", args={"q": f"ERROR {i}: " + "x" * (30 + i)}) for i in range(short)),
        node("t", args={"q": "{{e}}"}, needs=["b0"])]}, world, Limits(result_chars=most), spill=spill)
    assert all(f"ERROR {i}: " + "x" * (30 + i) in result.text for i in range(short))
    assert "THE LONG ONE" in result.text and "more outputs do not fit" not in result.text
    assert len(result.text) <= most and set(result.spilled) == {"long", "e"}


async def test_the_first_line_leaves_room_for_an_error_however_long_the_names_are():
    async def slow(call):
        await asyncio.sleep(30)

    async def wrong(call):
        return ToolResult("failed", "THE ERROR", reason="exit 1")
    world = World()
    world.add("slow", slow)
    world.add("wrong", wrong)
    for made, cut in ((11, 20), (6, 25), (20, 11)):
        bad = "b" * 32
        nodes = [node(bad, "wrong"), *(node(f"d{i:02}".ljust(32, "x"), "change", show=False) for i in range(made)),
                 *(node(f"s{i:02}".ljust(32, "x"), "slow", timeout_s=0.05, needs=[bad], when="always") for i in range(cut))]
        result = await run_graph({"nodes": nodes}, world, Limits(result_chars=2_000))
        assert "THE ERROR" in result.text and len(result.text) <= 2_000, (made, cut)


async def test_what_a_change_said_keeps_a_little_room():
    """However much there is of the others, one of these outputs is shown, or
    how it begins and ends."""
    async def wrong(call):
        return ToolResult("failed", "x" * int(call.args["q"]), reason=f"{call.args['why']} " + "why " * 47)
    world = World()
    world.add("said", fixed("row of it\n" * 500))
    world.add("wrong", wrong)
    for length, count in (*((length, 1) for length in (*range(800, 2_300, 50), 9_000)), *((0, count) for count in range(1, 20))):
        result = await run_graph({"nodes": [
            node("e", "said"), *(node(f"b{i}", "wrong", args={"q": str(length), "why": str(i)}) for i in range(count)),
            node("t", args={"q": "{{e}}"}, needs=["b0"])]}, world, Limits(result_chars=2_000))
        assert len(result.text) <= 2_000 and result.text.count("row of it\n") > 20, (length, count)


async def test_many_short_outputs_are_all_shown_if_there_is_room():
    world = World()
    world.add("said", fixed("0123456789" * 3))
    result = await run_graph({"nodes": [node(f"n{i}", "said") for i in range(20)]}, world, Limits(result_chars=2_000))
    assert result.text.count("0123456789" * 3) == 20 and "do not fit" not in result.text


async def test_the_words_stay_when_the_names_have_no_room():
    async def wrong(call):
        return ToolResult("failed", "x" * 300, reason=f"{call.args['q']} " * 60)
    world = World()
    world.add("wrong", wrong)
    names = ["deploy-api", "deploy-web", "migrate-database", "notify-users", "tag-release"]
    result = await run_graph({"nodes": [
        *(node(name, "change", show=False) for name in names),
        node("t", args={"q": " ".join("{{%s[9]}}" % name for name in names)}),
        *(node(f"x{i}", "wrong", args={"q": f"bad{i}"}) for i in range(24))]}, world)
    line = next(line for line in result.text.splitlines() if line.startswith("failed: t"))
    assert line.startswith("failed: t (already done: deploy-api, deploy-web, migrate-database, ") and len(line) < 100


async def test_a_change_that_its_filter_does_not_fit_is_done():
    class Odd(dict):
        def __iter__(self):
            raise ValueError("odd")
    world = World()
    world.add("read", fixed("plain"), read_only=True)
    world.add("poor", fixed("plain\nplain", "failed", structured=Odd(a=1)))
    wrong = [{"json": "a"}]
    text = (await run_graph({"nodes": [node("s", "change", filter=wrong), node("r", "read", filter=wrong),
                                       node("p", "poor", filter=wrong)]}, world)).text
    assert "== s\n(already done; the filter did not fit: the output is not JSON" in text
    assert "== p\n(the filter did not fit: ValueError: odd)" in text
    assert "== r\n(the filter did not fit: the output is not JSON" in text and text.count("already done") == 2  # with the first line


@pytest.mark.parametrize("work, least", [
    (lambda: filters.lines("\n" * 9_000), 9_000), (lambda: filters.apply(({"grep": "a"},), "b\n" * 9_000), 18_000),
    (lambda: refs.walk([{"x": 1}] * 9_000, "[*].x"), 72_000), (lambda: refs.dumps("x" * 288_000), 14_400),
    (lambda: [refs.dumps(one) for one in [{}] * 5_000], 100_000), (lambda: refs.dumps([1 / 3] * 5_000), 28_000), (lambda: filters.nothing("x" * 288_000), 14_400), (lambda: filters.parsed(json.dumps("x" * 288_000)), 14_400),
    (lambda: size([1] * 9_000, M), 36_000), (lambda: filters._grep("a.", ["b"]), 200_000),
    (lambda: filters._grep("a" * 300, ["a" * 1_000] * 100), 65_000), (lambda: refs.dumps([10 ** 4_290] * 20), 50_000),
    (lambda: filters.parsed("[" + "7" * 4_290 + "]"), 2_600)],
    ids=["lines", "grep", "path", "dumps", "small dumps", "dumps numbers", "nothing", "json", "size", "child",
         "long pattern", "dumps long numbers", "long numbers"])
async def test_all_that_goes_through_an_output_is_counted(work, least):
    reader = Reader(M)
    await reader.read(work)
    assert M - reader.left >= least


@pytest.mark.parametrize("work", [
    lambda: [refs.dumps(one) for one in [{}] * 5_000], lambda: refs.dumps([1 / 3] * 5_000), lambda: refs.dumps("\"ä" * 100_000),
    lambda: filters.parsed("[" + "[]," * 30_000 + "[]]"), lambda: filters.parsed(json.dumps([1 / 3] * 5_000)),
    lambda: filters.lines_of("a\n" * 50_000), lambda: filters.nothing("[" + " " * 200_000 + "x"),
    lambda: filters._grep("a" * 150 + "b" + "a" * 149, ["a" * 200_000]), lambda: filters._grep("x", ["a"] * 50_000),
    lambda: refs.walk([{"x": [1]}] * 10_000, "[*].x[*]"), lambda: size([[]] * 30_000, M),
    lambda: filters._grep("a" * 150 + "b" + "a" * 149, ["a" * 2_400] * 50), lambda: refs.dumps([10 ** 4_290] * 20),
    lambda: refs.walk({"k" * 90_000: [1] * 20_000}, "." + "k" * 90_000 + "[*]"),
], ids=["small dumps", "dumps numbers", "dumps text", "json lists", "json numbers", "lines", "nothing", "long pattern", "grep", "path", "size",
        "long pattern, short lines", "long numbers", "long key"])
async def test_all_of_the_budget_is_some_seconds_of_work_whatever_it_is(work):
    """About 5, and several times that on a slow machine or with coverage. This
    is for what gets far away from it; the test above has the prices."""
    def seconds():
        began = time.thread_time()
        work()
        return time.thread_time() - began

    reader = Reader(Limits().reading)
    took = min([await reader.read(seconds) for _ in range(5)])
    used = (Limits().reading - reader.left) / 5
    assert took / used * Limits().reading < 60


async def test_a_result_that_is_too_much_shows_how_the_outputs_begin_and_end(tmp_path):
    world = world_of(page="first\n" + LINES * 20 + "last\n")
    spec = {"nodes": [node("a", "page"), node("b")]}
    result = await run_graph(spec, world, Limits(reading=2_000), spill=DirSpill(tmp_path))
    assert result.ok and result.text.startswith("ok: a (output cut), b\n") and len(result.text) <= 8_000
    assert "\nfirst\n" in result.text and "\nlast\n" in result.text and "not all of it" in result.text
    assert not result.run.nodes[0].calls[0].cut  # what the run has is as it was
    assert "all of it: " in (await run_graph(spec, world, spill=DirSpill(tmp_path))).text


LOG = "".join(f"2026-12-28T10:{i % 60:02}:00Z INFO request {i} took {i % 97} ms\n" for i in range(18_500))
FILES = "".join(f"src/app/{i:05}.py\n" for i in range(55_000))
OBJECTS = json.dumps([{"id": i, "name": f"file_{i}.py", "size": 1234} for i in range(18_000)])


@pytest.mark.parametrize("said, times, chain", [
    (LOG, 3, [{"grep": "INFO"}, {"grep": "2026"}, {"grep": " ms"}, {"tail": 9}]), (LOG, 2, [{"grep": "took 9[0-9]"}, {"head": 9}]),
    (FILES, 1, [{"grep": "src"}, {"grep": ".py"}, {"grep": "1"}, {"head": 9}]),
    (OBJECTS, 1, [{"json": "[*]"}, {"grep": "file_7"}, {"grep": "9"}, {"head": 3}]),
], ids=["48 logs", "32 logs, a pattern", "16 lists of files", "16 lists of objects"])
async def test_the_usual_work_takes_less_than_half_of_the_budget(said, times, chain):
    assert M * 0.9 < len(said) < M  # as long as an output may be
    spec = {"nodes": [node(f"a{i}", "page", each=list(range(16)), args={"q": "{{item}}"}, filter=chain) for i in range(times)]}
    world = world_of(page=said)
    run = await GraphRun(parse(spec, world.traits), world).run()
    assert all(n.status == "ok" and not any(call.misfit for call in n.calls) for n in run.nodes)
    assert run.reader.left > Limits().reading / 2


# ── until when ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("how", ["cancel()", "task.cancel()", "time"])
async def test_reading_ends_when_nobody_waits_for_it(how, caplog):
    world = world_of(page='{"x":[' + '{"y":[]},' * 90_000 + '{"y":[1]}]}')
    graph = parse({"nodes": [node("a", "page"), node("b", args={"q": ["{{a.x[*].y[*]}}"] * 900})]}, world.traits)
    run = GraphRun(graph, world, Limits(graph_timeout_s=0.5 if how == "time" else 60))
    task = asyncio.create_task(run.run())
    while how != "time" and run.reader.left > Limits().reading - 200_000:
        await asyncio.sleep(0.001)
    if how == "cancel()":
        run.cancel()
    elif how == "task.cancel()":
        task.cancel()
    await asyncio.wait({task})
    left = run.reader.left
    await asyncio.sleep(0.05)
    assert run.reader.left == left > 0 and run.nodes[1].status == "skipped"
    del task, run
    gc.collect()  # asyncio logs an error that nobody looked at when it is gone
    assert not caplog.records


async def test_a_child_ends_when_nobody_waits_for_it(monkeypatch):
    children, real = [], filters.subprocess.Popen
    monkeypatch.setattr(filters.subprocess, "Popen", lambda *args, **more: children.append(real(*args, **more)) or children[-1])
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 50.0)
    reader = Reader(M)
    task = asyncio.create_task(reader.read(lambda: filters.apply(({"grep": "(a+)+$"},), "a" * 40 + "!")))
    while not children:
        await asyncio.sleep(0.001)
    began = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert children[0].returncode is not None and time.monotonic() - began < 20


async def test_a_pattern_that_takes_all_its_time_costs_as_much(monkeypatch):
    world = world_of(page="a" * 40 + "!")
    graph = parse({"nodes": [node("a", "page", each=list(range(16)), args={"q": "{{item}}"}, filter=[{"grep": "(a+)+$"}])]},
                  world.traits)
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.2)  # only now: a busy machine needs more to read the pattern
    run, = (await GraphRun(graph, world, Limits()).run()).nodes
    slow = [call for call in run.calls if "use a simpler pattern" in call.misfit]
    assert len(slow) == Limits().reading // filters.GREP_TIMEOUT_COSTS == 7 and run.status == "unread"


# ── taken in ─────────────────────────────────────────────────────────────
def test_the_size_of_a_value_is_counted_up_to_a_limit(monkeypatch):
    steps = []
    monkeypatch.setattr(reading, "spend", lambda units=1, chars=0: steps.append(units))
    endless: list = []
    endless.append(endless)
    for value in ([[1] * 50] * 10_000, {"a": "x" * 5_000}, {"k" * 5_000: 1}, endless, 10 ** 5_000, [[]] * 10_000,
                  ["x" * 2_000] * 900):
        steps.clear()
        assert size(value, 1_000) > 1_000 and len(steps) < 500
    for value in (json.loads(RECORDS), {"a": [1, 2.5, None, True, "é"], "b": {}}, 10 ** 300, "x", 0):
        said = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        assert said / 2 - 2 <= size(value, M) <= said * 2 + 5


async def test_structured_content_has_the_same_limit_as_text():
    world = world_of(rows=fixed("some rows", structured=[1] * 5_000), few=fixed("few rows", structured=[1, 2]))
    result = await run_graph({"nodes": [
        node("a", "rows"), node("b", "rows", filter=[{"json": "[0]"}]), node("c", args={"q": "{{a[0]}}"}),
        node("d", "few"), node("e", args={"q": "{{d[1]}}"}),
    ]}, world, Limits(output_chars=1_000))
    a, b, c, d, e = result.run.nodes
    assert (a.status, a.calls[0].cut, a.calls[0].data, a.text) == ("ok", True, None, "some rows")
    assert b.status == "ok" and "too long" in b.calls[0].misfit
    assert c.status == "failed" and "too long" in c.reason and e.calls[0].args == {"q": 2} and not d.calls[0].cut


@pytest.mark.parametrize("chain", [[], [{"head": 1}]], ids=["no filter", "a filter"])
async def test_a_value_there_was_no_time_for_is_missing(monkeypatch, chain):
    def slow(value, most):
        while True:
            time.sleep(0.01)
            spend(0)

    monkeypatch.setattr(engine, "size", slow)
    spec = {"nodes": [node("a", "rows", filter=chain, timeout_s=0.3), node("b", args={"q": "{{a[0]}}"})]}
    result = await run_graph(spec, world_of(rows=fixed("some rows\nmore", structured=[1])))
    (a, b), call = result.run.nodes, result.run.nodes[0].calls[0]
    assert (a.status, call.text, call.data, call.cut) == ("ok", "some rows\nmore", None, not chain)
    assert call.misfit == ("there was no time for it" if chain else "") and b.status == "failed"
    assert ("filter did not fit" in result.text) == bool(chain)


async def test_all_outputs_together_have_a_limit():
    said = "start\n" + "a line\n" * 1_300 + "end\n"  # 9,110 characters
    limits = Limits(output_chars=10_000, kept_outputs=2, result_chars=2_000)
    spec = {"nodes": [*(node(f"n{i}", "page", needs=[f"n{i - 1}"] if i else []) for i in range(5)),
                      node("after", args={"q": "{{n4}}"})]}
    run = (await run_graph(spec, world_of(page=said), limits)).run
    assert [n.calls[0].cut for n in run.nodes[:5]] == [False, False, True, True, True]
    assert all(n.status == "ok" for n in run.nodes[:5]) and "too long" in run.nodes[5].reason
    assert run.nodes[4].text.startswith("start\n") and run.nodes[4].text.endswith("\nend\n")
    assert len(run.nodes[4].text) < 2_100 and run.nodes[4].calls[0].output_chars == len(said)
    # What a filter dropped does not count, and a value counts beside its text.
    spec["nodes"][:5] = [node(f"n{i}", "page", filter=[{"head": 5}], needs=[f"n{i - 1}"] if i else []) for i in range(5)]
    assert not any(n.calls[0].cut for n in (await run_graph(spec, world_of(page=said), limits)).run.nodes)
    world = world_of(page=said, list=json.dumps(["x" * 60] * 140))  # 8,821 characters, and as much again
    spec = {"nodes": [node("a", "list", filter=[{"json": "[*]"}]), node("b", "page", needs=["a"])]}
    for kept, cut in ((1, [True, True]), (2, [False, True]), (3, [False, False])):
        run = (await run_graph(spec, world, Limits(output_chars=10_000, kept_outputs=kept))).run
        assert [n.calls[0].cut for n in run.nodes] == cut


async def test_a_short_output_is_whole_when_the_others_have_used_up_the_room():
    limits = Limits(output_chars=10_000, kept_outputs=1, result_chars=2_000)
    world = world_of(page="a line\n" * 1_400, id="id-5", value=fixed("a value", structured={"v": "x" * 1_990}))
    run = (await run_graph({"nodes": [
        node("full", "page"), node("cut", "page", needs=["full"]), node("new", "id", needs=["cut"]), node("long", "value", needs=["cut"]),
        node("use", args={"q": "{{new}}"}), node("no", args={"q": "{{long.v}}"})]}, world, limits)).run
    assert [n.calls[0].cut for n in run.nodes[:4]] == [False, True, False, True]
    assert run.nodes[4].calls[0].args == {"q": "id-5"} and "too long" in run.nodes[5].reason


async def test_outputs_are_not_joined_to_find_out_that_they_are_too_long(monkeypatch):
    world = world_of(page="x" * 9_000)
    spec = {"nodes": [node("a", "page", each=[1, 2, 3], args={"q": "{{item}}"}), node("b", args={"q": "{{a}}"})]}
    monkeypatch.setattr(NodeRun, "text", property(lambda run: 1 / 0))
    run = await GraphRun(parse(spec, world.traits), world, Limits(resolved_args_chars=20_000)).run()
    assert "args are over 20000 characters" in run.nodes[1].reason


async def test_a_reason_is_cut_before_it_is_looked_at():
    world = world_of(a=fixed("", "failed", reason="why " * M), b=fixed("\n" * 3 + "why\n" + "\r" * M, "failed"),
                     c=fixed("\n" * M, "failed"))
    result = await run_graph({"nodes": [node("a", "a"), node("b", "b"), node("c", "c")]}, world)
    assert [len(run.reason) for run in result.run.nodes] == [200, 3, 0]


# ── the graph itself ─────────────────────────────────────────────────────
def test_a_graph_that_is_too_large_is_not_even_looked_at():
    looked = []
    for spec in ({"nodes": [node("a", args={"q": "x" * 200_000})]}, {"nodes": [node("a", needs=["b"] * 70_000)]}):
        with pytest.raises(GraphError, match="it is over 200000 characters") as error:
            parse(spec, looked.append)
        assert len(str(error.value)) < 300 and not looked


@pytest.mark.parametrize("long", ["n" * 50_000, "n " * 25_000], ids=["one word", "words"])
def test_an_error_does_not_repeat_long_names(long):
    for one in (node(long), node("a", long), node("a", args={long: 1}), node("a", needs=[long]), {**node("a"), long: 1},
                node("a", filter=[{long: 1}]), node("a", filter=[{"json": long + "!"}]), node("a", args={long + "{{": 1})):
        with pytest.raises(GraphError) as error:
            parse({"nodes": [one]}, World().traits)
        assert len(str(error.value)) < 5_000 and "n" * 81 not in str(error.value)


def test_after_enough_problems_the_graph_is_not_looked_at_any_further(monkeypatch):
    """To find what each of ten thousand wrong names was meant to be took
    seconds."""
    looked, real = [], spec_module.difflib.get_close_matches
    monkeypatch.setattr(spec_module.difflib, "get_close_matches", lambda *args, **more: looked.append(1) or real(*args, **more))
    names, world = {f"wrong{i}": 1 for i in range(1_500)}, World()
    world.add("strict", fixed("x"), parameters={"type": "object", "properties": {"q": {}}})
    for spec in ({"nodes": [node("a", "strict", args=names)]}, {"nodes": [{**node("a"), **names}]}, {"nodes": [node("a")], **names},
                 {"nodes": [node("a", needs=list(names))]}):
        looked.clear()
        with pytest.raises(GraphError, match="and at least 11 more"):
            parse(spec, world.traits)
        assert 0 < len(looked) < 25


async def test_a_graph_with_too_much_in_itself_says_so():
    nodes = [node("a", each=[[[]] * 3_900] * 16, args={"q": ["{{item}}"] * 4})]
    run, = (await run_graph({"nodes": nodes}, World())).run.nodes
    assert (run.status, run.reason, run.calls) == ("failed", "there is too much in its args: make them shorter", [])


def test_a_long_path_is_cut_in_an_error():
    with pytest.raises(refs.RefError) as error:
        refs.walk({"k" * 9_000: {"b": 1}}, "." + "k" * 9_000 + ".b.c")
    assert len(str(error.value)) < 300 and "kkk...kkk" in str(error.value) and ".b is a number" in str(error.value)


async def test_the_items_as_written_do_not_count_as_read():
    items = [{"v": "x" * 900}] * 3
    nodes = [node("p", "page"), node("burn", args={"q": "{{p.x}}"}),
             node("a", each=items, args={"q": "{{item.v}}"}, needs=["burn"], when="always")]
    result = await run_graph({"nodes": nodes}, world_of(page=LINES), Limits(reading=1_000))
    assert [n.status for n in result.run.nodes] == ["ok", "failed", "ok"]


async def test_outside_of_a_reader_nothing_is_counted():
    spend(10 ** 12)
    reader = Reader(5)
    with pytest.raises(reading.TooMuch):
        await reader.read(lambda: spend(6))
    spend(10 ** 12)
