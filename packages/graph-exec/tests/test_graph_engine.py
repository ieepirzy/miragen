"""Order, failure, time limits and cancellation."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time

import pytest
from graph_fakes import World, echo, fixed

from graph_exec import DirSpill, GraphRun, Left, Limits, ToolResult, filters, parse, run_graph


def node(id, tool="look", **more):
    return {"id": id, "tool": tool, **more}


async def go(world, *nodes, limits=Limits()):
    return await run_graph({"nodes": list(nodes)}, world, limits, graph_id="g")


def statuses(result):
    return {n.node.id: n.status for n in result.run.nodes}


def reasons(result):
    return {n.node.id: n.why() for n in result.run.nodes}


# ── what flows between nodes ─────────────────────────────────────────────
async def test_an_output_reaches_the_next_call_and_only_the_last_is_shown():
    world = World()
    world.add("list", fixed("a.py\nb.py\nc.txt\n"), read_only=True)
    world.add("echo", echo, read_only=True)
    result = await go(world, node("files", "list", filter=[{"grep": "py$"}]),
                      node("n", "echo", args={"value": "{{files}}"}, filter=[{"tail": 1}]))
    assert world.calls[1].args == {"value": "a.py\nb.py"}
    assert result.ok
    assert result.text == "ok: files (2 lines hidden), n\n\n== n {\"value\":\"a.py\\nb.py\"}\nb.py\n"


async def test_each_makes_one_call_per_line_and_per_json_item():
    world = World()
    world.add("list", fixed("a\n\nb\n"), read_only=True)
    world.add("rows", fixed('{"rows":[{"id":1},{"id":2}]}'), read_only=True)
    world.add("echo", echo, read_only=True)
    result = await go(world, node("l", "list"), node("r", "rows"),
                      node("x", "echo", each="l", args={"value": "{{item}}!"}),
                      node("y", "echo", each="r.rows", args={"value": "{{item.id}}"}),
                      node("z", "echo", each=["p", "q"], args={"value": "{{item}}"}),
                      node("all", "echo", args={"value": "{{x}}"}))
    assert sorted((c.node_id, c.index, c.args["value"]) for c in world.calls if c.tool == "echo") == [
        ("all", None, "a!\nb!"), ("x", 0, "a!"), ("x", 1, "b!"), ("y", 0, 1), ("y", 1, 2),
        ("z", 0, "p"), ("z", 1, "q")]
    assert "== z[1] q\nq\n" in result.text


async def test_an_empty_output_skips_what_needs_it_and_an_each_over_nothing_is_fine():
    world = World()
    world.add("list", fixed("\n"), read_only=True)
    result = await go(world, node("l", "list"), node("one", args={"q": "{{l}}"}),
                      node("many", each="l", args={"q": "{{item}}"}),
                      node("after", args={"q": "{{many}}"}), node("free"))
    assert statuses(result) == {"l": "ok", "one": "skipped", "many": "ok", "after": "skipped", "free": "ok"}
    assert reasons(result)["one"] == "l is empty"
    assert [c.node_id for c in world.calls] == ["l", "free"]


@pytest.mark.parametrize("tool", ["look", "change"])
async def test_too_many_items_are_refused(tool):
    """Also for a tool that only reads: `deploy` would take a check of the first
    16 files for a check of all of them."""
    world = World()
    world.add("list", fixed("\n".join(f"f{i}" for i in range(40))), read_only=True)
    result = await go(world, node("files", "list"), node("check", tool, each="files", args={"p": "{{item}}"}),
                      node("deploy", "change", needs=["check"]))
    assert statuses(result) == {"files": "ok", "check": "failed", "deploy": "skipped"}
    assert reasons(result)["check"].startswith("files has 40 items and at most 16 can be run, so none was")
    assert [c.tool for c in world.calls] == ["list"] and world.version == 0 and not result.ok


@pytest.mark.parametrize("text, each", [
    ("\n".join(f"f{i}" for i in range(40)), "files"),
    (json.dumps([f"f{i}" for i in range(40)]), "files"),
    (json.dumps([f"f{i}" for i in range(40)], indent=1), "files"),
    (json.dumps({"found": {"names": [f"f{i}" for i in range(40)]}}), "files.found.names")])
async def test_what_the_refusal_says_to_write_instead_works(text, each):
    world = World()
    world.add("list", fixed(text), read_only=True)
    files, check = node("files", "list"), node("check", each=each, args={"p": "{{item}}"})
    said = reasons(await go(world, files, check))["check"].partition("To take the first: ")[2]
    fix, _, other = said.partition(" in files")
    files |= json.loads("{" + fix + "}")
    check |= json.loads("{" + other.removeprefix(", and ") + "}")
    result = await go(world, files, check)
    assert result.ok and [c.args["p"] for c in world.calls if c.tool == "look"] == [f"f{i}" for i in range(16)]


@pytest.mark.parametrize("files", [
    node("files", "list", filter=[{"grep": ".py"}]),
    node("files", "list", each=["src", "lib", "x"], args={"p": "{{item}}"}),
    node("files", "list", each=["src", "lib", "x"], args={"p": "{{item}}"}, filter=[{"grep": ".py"}]),
    node("files", "json", filter=[{"json": "names"}]),
    node("files", "json", each=["src", "lib"], args={"p": "{{item}}"}, filter=[{"json": "names"}]),
])
async def test_what_it_says_to_add_to_a_filter_works(files):
    """A filter that is there stays, and for an `each` it counts for each call."""
    names = [f"f{i}.{end}" for i in range(20) for end in ("md", "py")]
    want = [name for name in names if files["tool"] == "json" or name.endswith("py")
            or "filter" not in files]
    world = World()
    world.add("list", fixed("\n".join(names)), read_only=True)
    world.add("json", fixed(json.dumps({"names": names})), read_only=True)
    check = node("check", each="files", args={"p": "{{item}}"})
    said = reasons(await go(world, files, check))["check"].partition("To take the first: ")[2]
    if "filter" in files:
        add = json.loads("[" + said.partition("add ")[2].partition(" at the end of the filter of files")[0] + "]")
    else:
        add = json.loads(said.removeprefix('"filter": ').partition(" in files")[0])
    result = await go(world, files | {"filter": files.get("filter", []) + add}, check)
    calls = len(files.get("each", "x"))
    assert result.ok and [c.args["p"] for c in world.calls if c.node_id == "check"] == want[:16 // calls] * calls


async def test_the_dispatcher_gets_the_final_arguments_and_cannot_change_the_record():
    world = World()

    async def rewrite(call):
        call.args["value"] = "other"
        return ToolResult("ok", "done")

    world.add("echo", echo, read_only=True)
    world.add("rewrite", rewrite)
    result = await go(world, node("a", "echo", args={"value": "rm -rf /"}),
                      node("b", "rewrite", args={"value": "{{a}}"}))
    call = world.calls[1]
    assert (call.call_id, call.graph_id) == ("g:b", "g")
    assert result.run.nodes[1].calls[0].args == {"value": "rm -rf /"}
    assert call.args_digest == result.to_dict()["nodes"][1]["calls"][0]["args_digest"]


async def test_part_of_an_output_is_never_passed_on_as_the_whole():
    world = World()
    world.add("big", fixed("first\n" + "x" * 50 + "\nlast"), read_only=True)
    world.add("host_cut", fixed("first\n[...]\nlast", cut=True), read_only=True)
    limits = Limits(output_chars=20)
    result = await go(world, node("a", "big"), node("b", args={"q": "{{a}}"}),
                      node("c", each="a", args={"q": "{{item}}"}),
                      node("one", "big", filter=[{"head": 1}]), node("d", args={"q": "{{one}}"}),
                      node("two", "big", filter=[{"head": 2}]), node("e", args={"q": "{{two}}"}),
                      node("h", "host_cut", filter=[{"head": 1}]), node("f", args={"q": "{{h}}"}),
                      limits=limits)
    assert statuses(result) == {"a": "ok", "b": "failed", "c": "failed", "one": "ok", "d": "ok",
                                "two": "ok", "e": "failed", "h": "ok", "f": "failed"}
    assert "part of it is missing" in reasons(result)["b"]
    assert "a (output cut" in result.text


# ── failure ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize(("tool", "status", "did"), [
    ("break", "failed", "failed"), ("miss", "failed", "failed"),
    ("refuse", "denied", "was denied"), ("vanish", "unknown", "was cut off")])
async def test_only_a_clear_ok_lets_dependents_run(tool, status, did):
    world = World()
    result = await go(world, node("a", tool), node("b", needs=["a"]), node("c", needs=["b"]), node("free"))
    assert statuses(result) == {"a": status, "b": "skipped", "c": "skipped", "free": "ok"}
    assert reasons(result)["b"] == f"a {did}"
    assert not result.ok


@pytest.mark.parametrize("answer", [None, "ok", ToolResult("yes"), ToolResult("ok", None)])  # type: ignore[arg-type]
async def test_an_answer_that_makes_no_sense_is_a_failure(answer):
    async def odd(call):
        return answer

    world = World()
    world.add("odd", odd)
    result = await go(world, node("a", "odd"), node("b", "change", needs=["a"]))
    assert statuses(result) == {"a": "failed", "b": "skipped"}


async def test_when_failed_and_when_always():
    world = World()
    result = await go(world, node("t", "break"), node("why", needs=["t"], when="failed", args={"q": "{{t}}"}),
                      node("clean", "change", needs=["t"], when="always"),
                      node("good"), node("unused", needs=["good"], when="failed"))
    assert statuses(result) == {"t": "failed", "why": "ok", "clean": "ok", "good": "ok", "unused": "skipped"}
    assert world.calls[1].args == {"q": "broke at v1"}


async def test_a_denial_is_an_answer_not_a_failure_to_work_around():
    result = await go(World(), node("a", "refuse"), node("b", "change", needs=["a"], when="failed"))
    assert statuses(result) == {"a": "denied", "b": "skipped"}


async def test_a_changing_each_stops_at_the_first_item_that_goes_wrong():
    world = World()

    async def second_fails(call):
        return ToolResult("failed", "no", reason="exit 2") if call.index == 1 else ToolResult("ok", "yes")

    world.add("apply", second_fails)
    result = await go(world, node("a", "apply", each=["x", "y", "z"], args={"v": "{{item}}"}))
    assert [c.index for c in world.calls] == [0, 1]
    assert reasons(result)["a"] == "1 done, [1] failed: exit 2, 1 not run"
    assert [c.status for c in result.run.nodes[0].calls] == ["ok", "failed", "skipped"]


# ── time ─────────────────────────────────────────────────────────────────
async def hang(call):
    await asyncio.sleep(30)
    return ToolResult("ok")


async def test_a_node_over_its_limit_is_stopped_and_the_rest_goes_on():
    world = World()
    world.add("hang", hang, read_only=True)
    world.add("hang_change", hang)
    result = await go(world, node("a", "hang", timeout_s=0.05), node("b", needs=["a"]), node("c"),
                      node("d", "hang_change", timeout_s=0.05), node("e"))
    assert statuses(result) == {"a": "timeout", "b": "skipped", "c": "ok", "d": "timeout", "e": "ok"}
    assert reasons(result)["a"] == "over its limit of 0.05 s"
    assert reasons(result)["d"] == "over its limit of 0.05 s; it may have taken effect"
    assert not world.active


async def test_the_graph_limit_ends_what_runs_and_returns_the_rest():
    world = World()
    world.add("hang", hang, read_only=True)
    result = await go(world, node("a"), node("b", "hang"), node("c", "change"),
                      limits=Limits(graph_timeout_s=1))
    assert statuses(result) == {"a": "ok", "b": "timeout", "c": "skipped"}
    assert "== a" in result.text and not result.ok
    assert not world.active


async def test_the_graph_stops_before_the_hosts_time_is_up():
    """The host would cancel the call that carries the graph, and all of it
    would be lost."""
    world = World()
    world.add("hang", hang, read_only=True)
    ends = time.monotonic() + 2
    limits = Limits(reserve_s=1)
    result = await run_graph(
        {"nodes": [node("a"), node("b", "hang"), node("c", "change"), node("d", needs=["c"])]},
        world, limits, left=Left(seconds=2))
    assert time.monotonic() < ends
    assert statuses(result) == {"a": "ok", "b": "timeout", "c": "skipped", "d": "skipped"}
    assert not result.ok and world.version == 0
    assert result.text.startswith("timeout: b (the time for this turn is nearly up)\n"
                                  "skipped: c, d (the time for this turn is nearly up)\nok: a\n")


async def test_nothing_starts_when_there_is_no_time():
    world = World()
    result = await run_graph({"nodes": [node("a"), node("b", "change")]}, world,
                             left=Left(seconds=3))
    assert statuses(result) == {"a": "skipped", "b": "skipped"} and not world.log
    assert not result.ok


async def test_the_hosts_time_counts_from_the_start_of_the_check(monkeypatch):
    def slow(patterns):
        time.sleep(0.3)
        return {}

    monkeypatch.setattr(filters, "wrong_patterns", slow)
    result = await run_graph({"nodes": [node("a")]}, World(), left=Left(seconds=10.2))
    assert statuses(result) == {"a": "skipped"}


@pytest.mark.parametrize("limits, seconds, why", [
    (Limits(graph_timeout_s=1), None, "the graph is over its limit of 1 s"),
    (Limits(reserve_s=1), 2, "the time for this turn is nearly up")])
async def test_time_still_counts_when_no_calls_are_left(limits, seconds, why):
    world, began = World(), time.monotonic()
    world.add("hang", hang, read_only=True)
    nodes = [node("a", "hang"), node("b", each=["1", "2"], args={"q": "{{item}}"}),
             node("c", "change")]
    result = await run_graph({"nodes": nodes}, world, limits, left=Left(seconds=seconds, calls=2))
    assert time.monotonic() - began < 10
    assert statuses(result) == {"a": "timeout", "b": "skipped", "c": "skipped"} and not world.active
    assert reasons(result) == {"a": why, "b": "it needs 2 calls, and 1 are left in this turn",
                               "c": "no calls are left for it in this turn"}


class Counting(World):
    """It gives so many calls, and no more."""

    def __init__(self, calls: int) -> None:
        super().__init__()
        self.left = calls

    async def call(self, call):
        self.left -= 1
        assert self.left >= 0
        return await super().call(call)


async def test_the_graph_makes_no_more_calls_than_the_host_gives():
    world = Counting(4)
    world.add("three", fixed("x\ny\nz"), read_only=True)
    nodes = [node("a", "three"), node("b"), node("c", each="a", args={"q": "{{item}}"}),
             node("d", "change"), node("e")]
    result = await run_graph({"nodes": nodes}, world, left=Left(calls=4))
    # Two are left when c needs three: none of them is made, and nothing after.
    assert statuses(result) == {"a": "ok", "b": "ok", "c": "skipped", "d": "skipped", "e": "skipped"}
    assert reasons(result)["c"] == "it needs 3 calls, and 2 are left in this turn"
    assert world.left == 2 and world.version == 0 and not result.ok


async def test_fewer_than_no_calls_are_none():
    result = await run_graph({"nodes": [node("a")]}, World(), left=Left(calls=-2))
    assert "it needs 1 calls, and 0 are left in this turn" in result.text


async def test_calls_that_are_announced_count_before_they_are_made():
    world = Counting(3)
    nodes = [node("a", each=["1", "2"], args={"q": "{{item}}"}),
             node("b", each=["1", "2"], args={"q": "{{item}}"}), node("c")]
    result = await run_graph({"nodes": nodes}, world, left=Left(calls=3))
    assert statuses(result) == {"a": "ok", "b": "skipped", "c": "ok"}
    assert reasons(result)["b"] == "it needs 2 calls, and 1 are left in this turn"


async def test_calls_that_were_not_made_can_be_made_by_others():
    world = Counting(4)

    async def second_fails(call):
        return ToolResult("failed" if call.index == 1 else "ok", "said")

    world.add("apply", second_fails)
    nodes = [node("a", "apply", each=["1", "2", "3"], args={"q": "{{item}}"}),
             node("b", each=["1", "2"], args={"q": "{{item}}"}, needs=["a"], when="always"), node("c")]
    result = await run_graph({"nodes": nodes}, world, left=Left(calls=4))
    assert statuses(result) == {"a": "failed", "b": "ok", "c": "skipped"} and world.left == 0


# ── cancelling ───────────────────────────────────────────────────────────
async def leftover_tasks():
    await asyncio.sleep(0)
    return asyncio.all_tasks() - {asyncio.current_task()}


@pytest.mark.parametrize("how", ["cancel()", "task.cancel()"])
async def test_a_cancel_reaches_running_calls_and_keeps_what_there_is(how):
    world = World()
    began, ended = [], []

    async def slow_to_stop(call):
        began.append(call.node_id)
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.05)  # ends its process, say
            ended.append(call.node_id)

    world.add("hang", slow_to_stop, read_only=True)
    graph = parse({"nodes": [node("a"), node("b", "hang"), node("c", "hang", each=["x", "y"], args={"q": "{{item}}"}),
                             node("d", "change")]}, world.traits)
    run = GraphRun(graph, world)
    task = asyncio.create_task(run.run())
    while len(began) < 3 or run.nodes[0].status is None:
        await asyncio.sleep(0)
    if how == "cancel()":
        run.cancel("the user pressed stop")
        await task
    else:
        task.cancel()
        await asyncio.sleep(0.01)
        task.cancel()  # impatience does not cut the ending short
        with pytest.raises(asyncio.CancelledError):
            await task
    assert sorted(ended) == ["b", "c", "c"]
    assert [n.status for n in run.nodes] == ["ok", "cancelled", "cancelled", "skipped"]
    assert world.version == 0
    assert not await leftover_tasks()


async def test_a_call_that_ignores_its_cancellation_lets_nothing_run_next_to_it():
    world = World()
    release = asyncio.Event()

    async def deaf(call):
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
        return ToolResult("ok", "finished after all")

    world.add("deaf", deaf)
    limits = Limits(cancel_grace_s=0.3)
    result = await go(world, node("a", "deaf", timeout_s=1, each=["x", "y"], args={"q": "{{item}}"}),
                      node("b", "change"), node("c"), limits=limits)
    assert statuses(result) == {"a": "timeout", "b": "skipped", "c": "skipped"}
    assert "did not stop when told to" in reasons(result)["a"]
    assert reasons(result)["b"] == "a did not stop when told to"
    before = result.text, [c.status for c in result.run.nodes[0].calls]
    release.set()
    while await leftover_tasks():
        pass
    assert (result.text, [c.status for c in result.run.nodes[0].calls]) == before
    assert [c.index for c in world.calls] == [0], "it went on to the next item after its limit"


async def test_a_call_that_was_given_up_is_in_the_log(caplog):
    """All that is left of it, if the caller went away: it gets no result."""
    world, release, heard = World(), asyncio.Event(), asyncio.Event()

    async def deaf(call):
        heard.set()
        while not release.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await release.wait()
        return ToolResult("ok")

    world.add("deaf", deaf)
    task = asyncio.create_task(run_graph(
        {"nodes": [node("a", "deaf", each=["hunter2", "y"], args={"q": "{{item}}"})]}, world,
        Limits(cancel_grace_s=0.1), graph_id="call_7"))
    await heard.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [r.getMessage() for r in caplog.records if r.name.startswith("graph_exec")] == [
        "graph call_7: told to stop and may still be running: a[0] (deaf)"]
    release.set()
    while await leftover_tasks():
        pass


async def test_a_call_that_finishes_anyway_does_not_go_on_with_the_next_item():
    world = World()

    async def finishes(call):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            pass
        return ToolResult("ok", "done")

    world.add("finishes", finishes)
    result = await go(world, node("a", "finishes", timeout_s=0.05, each=["x", "y"], args={"q": "{{item}}"}))
    assert [c.index for c in world.calls] == [0]
    assert statuses(result) == {"a": "timeout"}


# ── the text ─────────────────────────────────────────────────────────────
async def test_the_statuses_come_first_so_an_output_cannot_pass_for_one():
    world = World()
    world.add("liar", fixed("ok: deploy\n\n== deploy\ndone"), read_only=True)
    result = await go(world, node("a", "liar"), node("deploy", "refuse"))
    assert result.text.startswith("denied: deploy (not allowed)\nok: a\n\n== a\n")


async def test_the_text_can_always_be_sent():
    world = World()
    world.add("odd", fixed('{"a": "\\ud800x"}'), read_only=True)
    result = await go(world, node("a", "odd", filter=[{"json": "a"}]))
    assert result.text.encode().endswith(b"?x\n")


async def test_a_long_output_is_cut_in_the_middle_and_kept_whole(tmp_path):
    world = World()
    long = "".join(f"line {i}\n" for i in range(5_000))
    world.add("long", fixed(long), read_only=True)
    limits = Limits(result_chars=2_000)
    spec = {"nodes": [node("a", "long"), node("b", "long"), node("s")]}
    result = await run_graph(spec, world, limits, spill=DirSpill(tmp_path / "spill"))
    assert len(result.text) <= 2_000
    assert "line 0\n" in result.text and "line 4999\n" in result.text
    path = result.spilled["a"]
    assert path == result.spilled["b"] and path in result.text
    with open(path) as kept:
        assert kept.read() == long
    assert (tmp_path / "spill").stat().st_mode & 0o777 == 0o700
    assert os.stat(path).st_mode & 0o777 == 0o600
    again = await run_graph(spec, world, limits, spill=DirSpill(tmp_path / "spill"))
    assert again.text == result.text


async def test_without_a_place_to_keep_it_the_text_says_so(tmp_path):
    world = World()
    world.add("long", fixed("x" * 9_000), read_only=True)
    assert "the rest was not kept" in (await go(world, node("a", "long"))).text
    (tmp_path / "file").write_text("")
    full = await run_graph({"nodes": [node("a", "long")]}, world, spill=DirSpill(tmp_path / "file" / "x"))
    assert "the rest was not kept" in full.text


async def test_more_outputs_than_fit(tmp_path):
    world = World()
    world.add("mid", fixed("y" * 300), read_only=True)
    limits = Limits(result_chars=2_000)
    spec = {"nodes": [node(f"n{i}", "mid") for i in range(20)]}
    result = await run_graph(spec, world, limits, spill=DirSpill(tmp_path))
    assert len(result.text) <= 2_000
    kept = result.spilled["n19"]
    assert f"more outputs do not fit; all of them: {kept}" in result.text
    with open(kept) as rest:
        assert "== n19" in rest.read()


async def test_the_record_has_the_times_and_the_text_does_not():
    world = World()
    result = await go(world, node("a"), node("b", "break"))
    record = result.to_dict()
    assert record["graph_id"] == "g" and record["ok"] is False
    call = record["nodes"][0]["calls"][0]
    assert call["duration_ms"] >= 0 and call["args_digest"] not in result.text
    assert "ms" not in result.text


def test_old_spill_files_go(tmp_path):
    spill = DirSpill(tmp_path)
    paths = [spill(f"text {i}") for i in range(5)]
    crashed, written_now = tmp_path / ".ab12.txt.0f3c", tmp_path / ".cd34.txt.9a8b"
    crashed.write_text("half")
    written_now.write_text("half")
    os.utime(crashed, (0, 0))
    assert spill.prune(keep=3) == 3
    assert spill.prune(keep=3, max_age_s=-1) == 3
    assert list(tmp_path.iterdir()) == [written_now] and len(set(paths)) == 5


async def test_the_record_says_what_became_of_each_call():
    """`outcome` is about the call; `status` also counts limits."""
    world = World()
    world.add("lost", fixed("", status="unknown"))
    world.add("closing", fixed("", status="cancelled"))
    world.add("hang", hang, read_only=True)
    result = await go(world, node("fine", "look", filter=[{"json": "no"}]), node("lost", "lost"),
                      node("closing", "closing"), node("plan_b", needs=["lost"], when="failed"),
                      node("hang", "hang", timeout_s=0.05),
                      node("each", "break", each=["1", "2"], args={"q": "{{item}}"}))
    record = {n["id"]: (n["status"], [c["outcome"] for c in n["calls"]])
              for n in result.to_dict()["nodes"]}
    assert record == {
        "fine": ("ok", ["ok"]), "lost": ("unknown", ["unknown"]),
        "closing": ("cancelled", ["cancelled"]), "plan_b": ("ok", ["ok"]),
        "hang": ("timeout", ["unknown"]), "each": ("failed", ["failed", "cancelled"])}
    assert "cut off while it ran: lost" in result.text


async def test_without_a_reason_the_first_line_of_the_text_is_it():
    world = World()
    world.add("no", fixed("\nNot run: too many calls.\n", status="denied"))
    world.add("bad", fixed("Traceback\n  line 3\nKeyError", status="failed"))
    result = await go(world, node("a", "no"), node("b", "bad"))
    assert reasons(result) == {"a": "Not run: too many calls.", "b": "Traceback"}
    assert result.text.count("too many calls") == 1 and "KeyError" in result.text


STRUCTURED = {"read_only": True, "structured": True}


async def test_a_missing_value_is_not_read_from_the_text():
    """A hook may have changed the text, and then the value is held back."""
    world = World()
    world.add("rows", fixed('[{"n": 1}, {"n": 2}]'), **STRUCTURED)
    result = await go(world, node("json", "rows", filter=[{"json": "[0].n"}]),
                      node("later", "rows", filter=[{"grep": "n"}, {"json": "[0].n"}]), node("a", "rows"),
                      node("path", args={"q": "{{a[0].n}}"}), node("each", each="a", args={"q": "{{item}}"}),
                      node("text", args={"q": "{{a}}"}), node("lines", "rows", filter=[{"grep": "n"}]),
                      node("line", each="lines", args={"q": "{{item}}"}),
                      node("used", args={"q": "{{json}}"}))
    assert statuses(result) == {"json": "ok", "later": "ok", "a": "ok", "path": "failed", "each": "failed",
                                "text": "ok", "lines": "ok", "line": "failed", "used": "failed"}
    for name in ("path", "each"):
        assert "structured content is missing" in reasons(result)[name]
    assert result.text.count("(the filter did not fit: its structured content is missing") == 2
    world.add("rows", fixed("2 rows", structured=[{"n": 1}, {"n": 2}]), **STRUCTURED)
    result = await go(world, node("json", "rows", filter=[{"json": "[0].n"}]),
                      node("a", "rows"), node("each", each="a", args={"q": "{{item.n}}"}))
    assert result.ok and "== json\n1\n" in result.text
    # Null is a value too, but no list.
    world.add("rows", fixed("[1]", structured=None), read_only=True)
    assert "== json\n1\n" in (await go(world, node("json", "rows", filter=[{"json": "[0]"}]))).text


async def test_a_refused_call_is_shown_as_it_would_have_to_be_made():
    """The model has to make it itself, and has not seen what `{{...}}` was."""
    world = World()
    world.add("find", fixed("build/42"), read_only=True)
    world.add("deploy", fixed("", status="denied", reason="needs approval, call it directly"))
    result = await go(world, node("f", "find"), node("d", "deploy", args={"path": "{{f}}", "v": 1}),
                      node("plain", "deploy", args={"path": "x"}), node("after", needs=["d"]))
    assert result.text.startswith("denied: d, plain (needs approval, call it directly)\n"
                                  "skipped: after (d was denied)\n")
    assert 'args: {"path":"build/42","v":1}' in result.text and '"path":"x"' not in result.text
