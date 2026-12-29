"""An output is read as lines or as the items of a list, and in one way from
its first filter to the calls that are made with it. Where it was not, a filter
that dropped nothing gave `each` the whole list, and a node that deletes
deleted everything.
"""

from __future__ import annotations

import json
import random
import re

import pytest
from graph_fakes import World, fixed

from graph_exec import Limits, filters, run_graph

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


def advised(text):
    return json.loads(f"[{text.partition('its items, add ')[2].partition(' at the end')[0]}]")


@pytest.mark.parametrize("said", ["Found 4 files:\n" + SAID["one line"], SAID["one line"] + "\n4 files"])
@pytest.mark.parametrize("chain, want", [
    ([{"grep": "tmp"}], ["a.tmp", "b.tmp"]), ([{"grep": "tmp"}, {"grep": "a"}], ["a.tmp"]),
    ([{"grep": r"\.py"}, {"head": 1}], ["keep.py"]),
])
async def test_what_it_says_after_a_grep_does_not_lead_to_all_of_them(said, chain, want):
    """Found in review: whoever added what it said, deleted all four."""
    calls, text = await changed(said, chain)
    assert calls == [] and "it left all of a JSON list of 4 in f, as one line" in text
    assert (await changed(said, [*chain, *advised(text)]))[0] == want


async def test_what_it_says_of_an_object_fits_an_object():
    """A command that writes one JSON object per line, and found one thing."""
    said = '{"n":"a.tmp"}'
    calls, text = await changed(said, [{"grep": "tmp"}])
    assert calls == [] and "items: put the path of what you need, first" in text
    assert (await changed(said, [{"json": "n"}, {"grep": "tmp"}]))[0] == ["a.tmp"]
    _, text = await changed(said, [{"grep": "tmp"}, {"json": "[*]"}])
    assert "not its items: put the path of what you need first" in text
    # Two of them are lines.
    assert (await changed(f"{said}\n{said}", [{"grep": "tmp"}], args={"v": "{{item}}"}))[0] == [said, said]


async def test_the_start_of_a_long_json_text_is_not_ordinary_lines():
    """Found in review: a node was called with `[` and `  "a.tmp",`."""
    said = json.dumps(NAMES * 100, indent=2)
    for text in (said, "\n" + said, json.dumps({"files": NAMES * 100}, indent=2)):
        world = World()
        world.add("find", fixed(text), read_only=True)
        result = await run_graph({"nodes": [
            {"id": "f", "tool": "find", "filter": [{"head": 3}]},
            {"id": "rm", "tool": "change", "each": "f", "args": {"v": "{{item}}"}},
        ]}, world, Limits(output_chars=1_000))
        assert "(the output of f was cut and starts like JSON" in result.text and "narrow that call" in result.text
        assert not any(call.tool == "change" for call in world.calls)


async def test_a_list_in_the_last_line_is_named_before_it_is_gone_over():
    said = "reading ...\n" + SAID["one line"]
    calls, text = await changed(said, [{"tail": 1}])
    assert calls == [] and "it left all of a JSON list of 4 in f" in text
    assert (await changed(said, [{"tail": 1}, *advised(text)]))[0] == NAMES[-1:]
    # A path says it as well.
    assert (await changed(said, [{"tail": 1}], each=None, args={"v": "{{f[0]}}"}))[0] == ["a.tmp"]
    said = "reading ...\n" + SAID["in an object"]
    assert (await changed(said, [{"tail": 1}], each="f.files"))[0] == NAMES


MANY = [f"f{i}.{'tmp' if i % 2 else 'py'}" for i in range(40)]


def forms(names):
    said, inside = json.dumps(names), json.dumps({"files": names})
    return {
        "lines": "\n".join(names), "list": said, "pretty list": json.dumps(names, indent=1), "object": inside,
        "pretty object": json.dumps({"files": names}, indent=1), "header and list": f"Found:\n{said}",
        "list and footer": f"{said}\nthat is all", "header and object": f"Found:\n{inside}",
        "header and pretty list": f"Found:\n{json.dumps(names, indent=1)}",
        "a record a line": "\n".join(json.dumps({"n": name}) for name in names),
        "one record": json.dumps({"n": names[0]}), "list of records": json.dumps([{"n": name} for name in names]),
    }


def follow(chain, text, field):
    """The filter as the refusal in `text` says to write it, or None."""
    if said := re.search(r"add (\{.*\}) at the end of the filter", text):
        return chain + json.loads(f"[{said[1]}]")
    if said := re.search(r'"filter": (\[.*?\]) in f', text):
        return json.loads(said[1])
    if said := re.search(r"items: put (\{.*?\})(?:, or the path of what you need,)? first", text):
        return [json.loads(said[1]), *chain]
    if "put the path of what you need, first" in text:
        return [{"json": field}, *chain]
    return None


@pytest.mark.parametrize("names", [NAMES, MANY], ids=["4", "40"])
@pytest.mark.parametrize("chain", [
    [], [{"grep": "tmp"}], [{"grep": r"\.tmp$"}], [{"grep": "tmp"}, {"head": 1}], [{"head": 2}], [{"tail": 1}],
    [{"head": 2}, {"grep": "tmp"}], [{"tail": 1}, {"grep": "tmp"}], [{"grep": "tmp"}, {"tail": 1}],
    [{"grep": "tmp"}, {"grep": "a|f"}, {"head": 1}]], ids=str)
async def test_whoever_does_what_it_says_never_gets_more_than_was_meant(names, chain):
    """Found in three reviews in a row: the advice, followed to the letter, led
    to other files than the filter was to pick."""
    right = 0
    for form, said in forms(names).items():
        want = names[:1] if form == "one record" else names
        for one in chain:
            (name, value), = one.items()
            want = [n for n in want if re.search(value, n)] if name == "grep" \
                else want[:value] if name == "head" else want[-value:]
        now = chain
        for _ in range(4):
            calls, text = await changed(said, now)
            now = follow(now, text, "n" if "record" in form else "files") if text.startswith("failed: rm") else None
            if now is None or len(now) > filters.MAX_FILTERS:
                break
        # An object is one item, and so is a line, whatever it has in it.
        held = [[name for name in names if name in str(one)] for one in calls]
        got = [found[0] for found in held if len(found) == 1]
        assert set(got) <= set(want), (form, now, text)
        right += got == want[:16]
    assert right >= 6, "it says what to write in most cases"


async def test_advice_that_would_be_too_long_is_not_given():
    said, chain = "Found:\n" + json.dumps(MANY), [{"grep": "tmp"}] * 3
    for each in ("f", "f[*]"):
        calls, text = await changed(said, chain, each=each)
        assert calls == [] and "arrow that call" in text and "json" not in text, text
        calls, text = await changed(said, chain[1:], each=each)
        assert calls == [] and '{"json":"[*]"},{"grep":"tmp"},{"grep":"tmp"}' in text


async def test_what_picked_records_is_not_said_again_for_a_part_of_them():
    said = json.dumps([{"dir": "tmp" if i % 2 else "src", "x": f"x{i}"} for i in range(40)])
    calls, text = await changed(said, [{"json": "[*]"}, {"grep": "tmp"}], each="f[*].x")
    assert calls == [] and 'add {"json":"[*].x"},{"head":16} at the end' in text
    calls, _ = await changed(said, [{"json": "[*]"}, {"grep": "tmp"}, {"json": "[*].x"}, {"head": 16}])
    assert calls == [f"x{i}" for i in range(1, 33, 2)]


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
    for _ in range(100):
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
    assert min(seen.values()) > 15
