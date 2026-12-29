from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import time

import pytest

from graph_exec import Limits, filters, refs

DATA = {"a": {"text": "hello\n", "items": [{"n": 1}, {"n": 2}], "zero": 0, "none": None, "no": "",
              "blank": " \n\t"}}


def lookup(name, path):
    return refs.walk(DATA[name], path)


@pytest.mark.parametrize(("value", "want"), [
    ("{{a.items}}", [{"n": 1}, {"n": 2}]),
    ("{{ a.items[1].n }}", 2),
    ("{{a.items[-1].n}}", 2),
    ("{{a.items[*].n}}", [1, 2]),
    ("n={{a.items[0].n}}, z={{a.zero}}", "n=1, z=0"),
    ({"k": ["{{a.items[0].n}}", 7]}, {"k": [1, 7]}),
    ("\\{{a.items}}", "{{a.items}}"),
    ("\\{{ .Names }} {{a.zero}}", "{{ .Names }} 0"),
    ("no braces \\ here", "no braces \\ here"),
    (5, 5),
])
def test_references_are_filled_in(value, want):
    assert refs.fill(value, lookup) == want


@pytest.mark.parametrize(("value", "says"), [
    ("{{a.nope}}", "has no 'nope' \\(it has: text, items"),
    ("{{a.items[5]}}", "has 2 items: no '\\[5\\]'"),
    ("{{a.items.n}}", "is a list, not an object"),
    ("{{a.text[0]}}", "is text, not a list"),
    ("x {{a.items}}", "only a plain value fits"),
])
def test_a_reference_that_does_not_fit_says_why(value, says):
    with pytest.raises(refs.RefError, match=says):
        refs.fill(value, lookup)


@pytest.mark.parametrize("value", ["{{a.no}}", "x{{a.no}}", "{{a.none}}", "x{{a.none}}", "{{a.blank}}",
                                   "build/{{a.blank}}"])
def test_an_empty_value_is_never_put_into_arguments(value):
    with pytest.raises(refs.EmptyRef):
        refs.fill(value, lookup)


def test_text_brought_in_by_a_reference_is_not_read_again():
    assert refs.fill("[{{a}}]", lambda name, path: "{{b}} \\{{c}}") == "[{{b}} \\{{c}}]"


@pytest.mark.parametrize(("chain", "text", "want"), [
    ([{"head": 2}], "a\nb\nc\n", "a\nb"),
    ([{"tail": 1}], "a\nb\nc\n", "c"),
    ([{"grep": "b|c"}], "a\nb\nc\n", "b\nc"),
    ([{"grep": "^b+$"}], "a\nbbb\nbbc\n", "bbb"),
    ([{"grep": "z"}], "a\n", ""),
    ([{"grep": "a"}, {"tail": 1}], "a1\nb\na2\n", "a2"),
    ([{"json": "x[*].n"}], '{"x":[{"n":1},{"n":2}]}', "[1,2]"),
    ([{"json": "[0].n"}, {"head": 1}], '[{"n":"p\\nq"}]', "p"),
    ([{"head": 1}], "a\x0cb\nc", "a\x0cb"),
    ([{"json": "x[*].n"}, {"head": 2}], '{"x":[{"n":1},{"n":2},{"n":3}]}', "[1,2]"),
    ([{"json": "x"}, {"head": 3}, {"tail": 1}], '{"x":[1,2,3,4]}', "[3]"),
    ([{"json": "x"}, {"grep": "2"}, {"head": 1}], '{"x":[1,2]}', "[2]"),
    ([{"json": "x"}, {"grep": "^1$"}], '{"x":[1,12,"1","1\\n2"]}', '[1,"1"]'),
    ([{"json": "x"}, {"grep": '"n":2'}, {"json": "[*].m"}], '{"x":[{"n":1,"m":3},{"n":2,"m":4}]}', "[4]"),
    ([{"json": "x"}, {"grep": "9"}], '{"x":[1,2]}', ""),
    ([{"json": "x"}, {"grep": "q"}], '{"x":"p\\nq"}', "q"),
    ([{"head": 1}], "[1,\n2]", "[1,"),
])
async def test_filters(chain, text, want):
    assert all(filters.check(one) is None for one in chain)
    assert (filters.apply(tuple(chain), text))[0] == want


async def test_head_counts_the_lines_of_a_tool_that_also_gave_a_list():
    """Its text is what the model saw; it did not ask for the list."""
    assert filters.apply(({"head": 1},), "a.py\nb.py", ["x", "y", "z"]) == (
        "a.py", None, "", "lines")


async def test_a_pattern_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.5)
    began = time.monotonic()
    with pytest.raises(filters.FilterError, match="use a simpler pattern"):
        filters.apply(({"grep": "(a+)+$"},), "a" * 40 + "!")
    assert time.monotonic() - began < 5


async def test_a_pattern_is_neither_compiled_nor_run_in_this_process(monkeypatch):
    def never(*args):
        raise AssertionError("compiled here")

    for pattern in (".", "a|b", "[ab]", "^a", "a$", "a*", "a?", "a+", "a{2}", "(a)", "\\x61", "(?i)A"):
        with monkeypatch.context() as patch:
            patch.setattr(re, "compile", never)
            assert filters.check({"grep": pattern}) is None
            assert filters.wrong_patterns([pattern]) == {}
            assert (filters.apply(({"grep": pattern},), "aa\nb"))[0]
    assert (filters.apply(({"grep": "a b"},), "a\na b\n"))[0] == "a b"


async def test_the_child_gets_nothing_of_this_process(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    monkeypatch.setattr(filters, "_CHILD", """
import json, os, sys
sys.stdin.read()
print(json.dumps([" ".join(os.environ)]))
""")
    with pytest.raises(filters.FilterError) as error:
        filters.apply(({"grep": "a*"},), "a")
    assert "SOME_API_KEY" not in str(error.value) and "PATH" not in str(error.value)


async def test_a_file_in_the_working_folder_is_not_run_by_the_child(monkeypatch, tmp_path):
    (tmp_path / "json.py").write_text("raise SystemExit(1)")
    monkeypatch.chdir(tmp_path)
    assert (filters.apply(({"grep": "a*"},), "a"))[0] == "a"


# About 140 groups in each other: every step back needs a copy of them all.
HUNGRY = "(" * 140 + "a|b" + ")" * 140 + "*c"


async def test_a_pattern_cannot_take_all_the_memory(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 20.0)
    with pytest.raises(filters.FilterError, match="takes too much memory"):
        filters.apply(({"grep": HUNGRY},), "ab" * 100_000)  # 700 MB if nothing stops it


async def test_the_longest_output_fits_into_the_childs_memory(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 20.0)
    lines = Limits().output_chars // 2
    text, *_ = filters.apply(({"grep": "."},), "\U0001f600\n" * lines)
    assert text.count("\n") == lines - 1


def test_the_child_ends_by_itself():
    """Its parent may have been killed, and then nobody stops it."""
    asked = json.dumps({"patterns": ["(a+)+$"], "lines": ["a" * 40 + "!"]})
    done = subprocess.run([sys.executable, "-I", "-S", "-c", filters._CHILD, "0.5", str(filters.GREP_MEMORY)],
                          input=asked, text=True, capture_output=True, timeout=30, check=False)
    assert done.returncode == -signal.SIGALRM


async def test_a_system_without_such_limits_can_still_grep(monkeypatch):
    monkeypatch.setattr(filters, "GREP_MEMORY", "not a number here")
    assert (filters.apply(({"grep": "a*b"},), "ab\nc"))[0] == "ab"


async def test_a_child_that_breaks_is_not_an_empty_answer(monkeypatch):
    monkeypatch.setattr(filters, "_CHILD", "raise SystemExit(3)")
    with pytest.raises(filters.FilterError, match="could not be run"):
        filters.apply(({"grep": "a*"},), "a")
    assert filters.wrong_patterns(["a*"]) == {}


async def test_a_pattern_that_takes_long_to_compile_is_stopped(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.2)
    monkeypatch.setattr(filters, "_CHILD", "import time; time.sleep(30)")
    began = time.monotonic()
    assert "too long to read" in (filters.wrong_patterns(["x", "a*"]))["a*"]
    assert time.monotonic() - began < 5


def test_the_size_is_counted_while_references_are_filled_in():
    looked = []

    def big(name, path):
        looked.append(name)
        return "x" * 60

    with pytest.raises(refs.TooLong):
        refs.fill({"a": "{{a}}" * 50, "b": ["{{a}}"] * 50}, big, 100)
    assert len(looked) == 2
    assert refs.fill("{{a}}", big, 60) == "x" * 60


DIRS = {"dirs": [{"files": ["a.tmp", "keep.py"], "in": [[1], [2, 3]]}, {"files": ["b.tmp"], "in": [[4]]}]}


@pytest.mark.parametrize("path, want", [
    (".dirs[*].files", [["a.tmp", "keep.py"], ["b.tmp"]]), (".dirs[*].files[*]", ["a.tmp", "keep.py", "b.tmp"]),
    (".dirs[*].in[*]", [[1], [2, 3], [4]]), (".dirs[*].in[*][*]", [1, 2, 3, 4]), (".dirs[*].in[0][*]", [1, 4]),
    (".dirs[*].files[0]", ["a.tmp", "b.tmp"]), (".dirs[0].in[*]", [[1], [2, 3]]),
])
def test_a_path_with_several_stars_gives_one_list(path, want):
    assert refs.walk(DIRS, path) == want


def test_how_deep_a_value_is():
    value: list = []
    for _ in range(5_000):
        value = [value]
    assert refs.too_deep(value, 64)
    assert refs.too_deep([[[1]]], 2) and not refs.too_deep([[[1]]], 3)


async def test_json_from_something_else_says_what_it_got():
    with pytest.raises(filters.FilterError, match="not JSON \\(it starts: 'hello'\\)"):
        filters.apply(({"json": "a"},), "hello")


def test_what_a_path_found_nothing_in_is_not_read_again():
    """After a path that ends at `null`, the next one is not for all of it."""
    with pytest.raises(filters.FilterError, match="not JSON .it starts: ''"):
        filters.apply(({"json": "a"}, {"json": "b"}), '{"a": null, "b": 1}')
    assert filters.apply(({"json": "a"}, {"head": 1}), '{"a": null, "b": 1}').text == ""
