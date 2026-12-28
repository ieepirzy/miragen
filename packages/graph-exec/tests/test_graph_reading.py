"""Outputs are taken in with a limit, and read in one place: in a thread, one
at a time, on a budget. Three reviews in a row had found one more way for an
output to hold up the whole process, so these are about the rule."""

from __future__ import annotations

import asyncio
import gc
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from graph_fakes import World, fixed

from graph_exec import DirSpill, GraphError, GraphRun, Limits, filters, parse, reading, refs, render, run_graph
from graph_exec import render as render_function
from graph_exec.engine import NodeRun
from graph_exec.reading import TOO_MUCH, Reader, size, spend

M = 1_000_000
RECORDS = json.dumps([{"id": i, "name": f"file_{i}.py"} for i in range(3_000)])
OURS = {str(Path(module.__file__)) for module in (filters, refs, sys.modules[render_function.__module__])}


def node(name, tool="look", **more):
    return {"id": name, "tool": tool, **more}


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
    """About 0.2 s at most on a busy machine. The limit is wide, so that only a
    stop of another kind is over it."""
    stops = [0.0]

    async def tick():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.005)
            stops.append((now := time.monotonic()) - last)
            last = now

    nodes = [node("a", "page", each=list(range(8)), args={"q": "{{item}}"}, filter=chain, show=True),
             node("one", "page"), *(node(f"r{i}", args={"q": ref}) for i, ref in enumerate(
                 ["{{one}}", "{{one[*].y[*]}}", ["{{one[*].y[*]}}"] * 50, "x {{one[0].y}}"])),
             *(node(f"e{i}", each=name, args={"q": "{{item}}"}) for i, name in enumerate(["a", "one", "one[*].y"]))]
    ticking = asyncio.create_task(tick())
    result = await run_graph({"nodes": nodes}, world_of(page=said), Limits(reading=M))
    ticking.cancel()
    assert max(stops) < 1, result.text[:500]


# ── how much ─────────────────────────────────────────────────────────────
LINES = "a line\n" * 5_000


@pytest.mark.parametrize("nodes, calls", [
    ([node("a", "page", filter=[{"grep": "line"}])], 1),
    ([node("p", "page"), node("a", each="p", args={"q": "{{item}}"})], 0),
    ([node("p", "page"), node("a", args={"q": "{{p.x}}"})], 0),
    ([node("p", "list"), node("a", args={"q": "{{p[*].x}}"})], 0),
], ids=["filter", "each", "json", "path"])
async def test_the_budget_ends_every_kind_of_reading(nodes, calls):
    world = world_of(page=LINES, list=json.dumps([{"x": 1}] * 3_000))
    more = [node("retry", "change", needs=["a"], when="failed"), node("next", "change", needs=["a"]), node("other")]
    result = await run_graph({"nodes": nodes + more}, world, Limits(reading=1_000, resolved_args_chars=M))
    ran = {run.node.id: run for run in result.run.nodes}
    assert (ran["a"].status, ran["a"].reason) == ("failed", TOO_MUCH) and TOO_MUCH in result.text
    assert [call.status for call in ran["a"].calls] == ["ok"] * calls
    # A call that was made is not made again because nobody could read it.
    assert ran["retry"].status == ("skipped" if calls else "ok")
    assert ran["next"].status == "skipped" and ran["other"].status == "ok" and not result.ok


@pytest.mark.parametrize("work, least", [
    (lambda: filters.lines("\n" * 9_000), 9_000), (lambda: filters.apply(({"grep": "a"},), "b\n" * 9_000), 18_000),
    (lambda: refs.walk([{"x": 1}] * 9_000, "[*].x"), 18_000), (lambda: refs.dumps("x" * 288_000), 9_000),
    (lambda: filters.nothing("x" * 288_000), 9_000), (lambda: filters.parsed(json.dumps("x" * 288_000)), 9_000),
    (lambda: size([1] * 9_000, M), 9_000)], ids=["lines", "grep", "path", "dumps", "nothing", "json", "size"])
async def test_all_that_goes_through_an_output_is_counted(work, least):
    reader = Reader(M)
    await reader.read(work)
    assert M - reader.left >= least


async def test_a_result_that_is_too_much_shows_how_the_outputs_begin_and_end(tmp_path):
    world = world_of(page="first\n" + LINES * 20 + "last\n")
    spec = {"nodes": [node("a", "page"), node("b")]}
    result = await run_graph(spec, world, Limits(reading=2_000), spill=DirSpill(tmp_path))
    assert result.ok and result.text.startswith("ok: a (output cut), b\n") and len(result.text) <= 8_000
    assert "\nfirst\n" in result.text and "\nlast\n" in result.text and "not all of it" in result.text
    assert not result.run.nodes[0].calls[0].cut  # what the run has is as it was
    assert "all of it: " in (await run_graph(spec, world, spill=DirSpill(tmp_path))).text


async def test_the_usual_work_is_far_from_the_budget():
    log = ("x" * 70 + " error 12\n") * (M // 80)
    records = json.dumps([{"id": i, "name": f"file_{i}.py", "size": 1234} for i in range(20_000)])
    for said, chain in ((log, [{"grep": "error"}, {"head": 3}]),
                        (records, [{"json": "[*]"}, {"grep": "file_7"}, {"head": 1}])):
        spec = {"nodes": [node("a", "page", each=list(range(16)), args={"q": "{{item}}"}, filter=chain)]}
        world = world_of(page=said)
        run = await GraphRun(parse(spec, world.traits), world).run()
        assert run.nodes[0].status == "ok" and run.reader.left > Limits().reading * 3 / 4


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
    reader = Reader(1_000)
    task = asyncio.create_task(reader.read(lambda: filters.apply(({"grep": "(a+)+$"},), "a" * 40 + "!")))
    while not children:
        await asyncio.sleep(0.001)
    began = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert children[0].returncode is not None and time.monotonic() - began < 20


async def test_a_pattern_that_takes_all_its_time_costs_as_much(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.2)
    world = world_of(page="a" * 40 + "!")
    spec = {"nodes": [node("a", "page", each=list(range(16)), args={"q": "{{item}}"}, filter=[{"grep": "(a+)+$"}])]}
    run, = (await run_graph(spec, world)).run.nodes
    slow = [call for call in run.calls if "use a simpler pattern" in call.misfit]
    assert len(slow) == Limits().reading // filters.GREP_TIMEOUT_COSTS and run.reason == TOO_MUCH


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


async def test_outside_of_a_reader_nothing_is_counted():
    spend(10 ** 12)
    reader = Reader(5)
    with pytest.raises(reading.TooMuch):
        await reader.read(lambda: spend(6))
    spend(10 ** 12)
