"""An output is read as lines or as the items of a list, and in one way from
its first filter to the calls that are made with it. Where it was not, a filter
that dropped nothing gave `each` the whole list, and a node that deletes
deleted everything.
"""

from __future__ import annotations

import json
import random

import pytest
from graph_fakes import World, fixed

from graph_exec import run_graph

NAMES = ["a.tmp", "keep.py", "b.tmp", "main.go"]
SAID = {
    "one line": json.dumps(NAMES),
    "pretty": json.dumps(NAMES, indent=1),
    "in an object": json.dumps({"files": NAMES}),
    "in a pretty object": json.dumps({"files": NAMES}, indent=1),
}
ALL_KINDS = pytest.mark.parametrize("said", SAID.values(), ids=SAID)


async def changed(text, chain, *, each="f", args=None, structured=None):
    """What a node that changes things was called with, and what the model reads."""
    world = World()
    world.add("find", fixed(text, structured=structured), read_only=True)
    result = await run_graph({"nodes": [
        {"id": "f", "tool": "find", **({"filter": chain} if chain else {})},
        {"id": "rm", "tool": "change", **({"each": each} if each else {}), "args": args or {"v": "{{item}}"}},
    ]}, world)
    return [call.args["v"] for call in world.calls if call.tool == "change"], result.text


@pytest.mark.parametrize("structured", [None, {"files": NAMES}])
@pytest.mark.parametrize("chain, want", [
    ([{"json": "files"}, {"grep": "tmp"}], ["a.tmp", "b.tmp"]),
    ([{"json": "files[*]"}, {"grep": r"\.tmp$"}], ["a.tmp", "b.tmp"]),
    ([{"json": "files"}, {"grep": "tmp"}, {"head": 1}], ["a.tmp"]),
    ([{"json": "files"}, {"head": 2}, {"grep": "tmp"}], ["a.tmp"]),
    ([{"json": "files"}, {"grep": "tmp"}, {"grep": "^b"}], ["b.tmp"]),
    ([{"json": "files"}, {"grep": "nothing like it"}], []),
])
async def test_filters_after_json_take_the_items(chain, want, structured):
    """Found in review: all four were deleted."""
    text = json.dumps({"files": NAMES})
    assert (await changed(text, chain, structured=structured))[0] == want


@ALL_KINDS
@pytest.mark.parametrize("chain", [
    [{"grep": "tmp"}], [{"grep": r"\.tmp"}], [{"grep": r"\.tmp$"}], [{"head": 2}], [{"tail": 1}], [{"head": 90}],
    [{"grep": "tmp"}, {"head": 1}], [{"grep": "tmp"}, {"json": "[*]"}], [{"head": 2}, {"json": "files"}],
], ids=str)
async def test_the_lines_of_a_json_text_are_not_passed_on(said, chain):
    for each in ("f", "f.files", "f[*]"):
        calls, text = await changed(said, chain, each=each)
        assert calls == [] and text.startswith("failed: rm ("), each
    for ref in ("{{f}}", "{{f[*]}}", "{{f.files}}", "{{f[0]}}", "in {{f}}"):
        calls, text = await changed(said, chain, each=None, args={"v": ref})
        assert calls == [] and text.startswith("failed: rm ("), ref


async def test_what_the_refusal_says_to_write_first_works():
    _, text = await changed(SAID["one line"], [{"grep": "tmp"}])
    assert "is JSON, and its filter counts lines, not items" in text
    first = json.loads(text.partition("items: put ")[2].partition(", or")[0])
    assert (await changed(SAID["one line"], [first, {"grep": "tmp"}]))[0] == ["a.tmp", "b.tmp"]
    # In one filter with a json after it, the filter itself says so.
    _, text = await changed(SAID["in an object"], [{"grep": "tmp"}, {"json": "files"}])
    first = json.loads(text.partition("not its items: put ")[2].partition(" first")[0])
    assert (await changed(SAID["in an object"], [first, {"grep": "tmp"}]))[0] == ["a.tmp", "b.tmp"]


async def test_a_list_in_the_last_line_is_named_before_it_is_gone_over():
    said = "reading ...\n" + SAID["one line"]
    calls, text = await changed(said, [{"tail": 1}])
    assert calls == [] and "what it left of f is a JSON list" in text
    more = json.loads(text.partition("its items, add ")[2].partition(" at the end")[0])
    assert (await changed(said, [{"tail": 1}, more]))[0] == NAMES
    # A path says it as well.
    assert (await changed(said, [{"tail": 1}], each=None, args={"v": "{{f[0]}}"}))[0] == ["a.tmp"]
    said = "reading ...\n" + SAID["in an object"]
    assert (await changed(said, [{"tail": 1}], each="f.files"))[0] == NAMES


async def test_lines_that_only_begin_like_json_are_lines():
    said = "[INFO] a.tmp\n[INFO] keep.py\n{x} b.tmp"
    assert (await changed(said, [{"grep": "tmp"}]))[0] == ["[INFO] a.tmp", "{x} b.tmp"]
    assert (await changed(said, [{"head": 1}], each=None, args={"v": "{{f}}"}))[0] == ["[INFO] a.tmp"]


async def test_lines_of_json_can_be_looked_at():
    world = World()
    world.add("find", fixed(SAID["pretty"]), read_only=True)
    result = await run_graph({"nodes": [{"id": "f", "tool": "find", "filter": [{"grep": "tmp"}]}]}, world)
    assert result.text == 'ok: f\n\n== f\n "a.tmp",\n "b.tmp",\n'


async def test_whatever_the_filters_are_the_calls_are_the_right_ones_or_none():
    """Random lists in random forms, through random filters: held against the
    same filters on a plain list of names."""
    pick, seen = random.Random(11), {"right": 0, "none": 0}
    for _ in range(400):
        names = [pick.choice(["x", "[1]", "y y", '"', "{}"]) + pick.choice(["", ".tmp", ".py"])
                 for _ in range(pick.randint(1, 6))]
        value = {"files": names} if (inside := pick.random() < 0.5) else names
        plain = pick.random() < 0.3
        said = "\n".join(names) if plain else json.dumps(value, indent=pick.choice([None, 1]))
        chain, want = [], names
        for _ in range(pick.randint(1, 3)):
            kind = pick.choice(["grep", "head", "tail"])
            if kind == "grep":
                chain.append({"grep": pick.choice(["tmp", r"\.py$", "x|y"])})
                want = [name for name in want if any(part in name for part in {
                    "tmp": ["tmp"], r"\.py$": [".py"], "x|y": ["x", "y"]}[chain[-1]["grep"]])]
            else:
                chain.append({kind: (count := pick.randint(1, 4))})
                want = want[:count] if kind == "head" else want[-count:]
        first = not plain and pick.random() < 0.6
        if first:
            chain.insert(0, {"json": "files" if inside else "[*]"})
        calls, text = await changed(said, chain, structured=value if not plain and pick.random() < 0.3 else None)
        if text.startswith("failed: rm"):
            assert calls == [], (said, chain)
            assert not first and (not plain or "JSON" in text), (said, chain, text)
            seen["none"] += 1
        else:
            assert calls == want, (said, chain)
            seen["right"] += 1
    assert min(seen.values()) > 50
