from __future__ import annotations

import re
import time

import pytest

from graph_exec import filters, refs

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
])
async def test_filters(chain, text, want):
    assert all(filters.check(one) is None for one in chain)
    assert (await filters.apply(tuple(chain), text))[0] == want


async def test_a_pattern_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.5)
    began = time.monotonic()
    with pytest.raises(filters.FilterError, match="use a simpler pattern"):
        await filters.apply(({"grep": "(a+)+$"},), "a" * 40 + "!")
    assert time.monotonic() - began < 5


async def test_a_pattern_is_neither_compiled_nor_run_in_this_process(monkeypatch):
    def never(*args):
        raise AssertionError("compiled here")

    for pattern in (".", "a|b", "[ab]", "^a", "a$", "a*", "a?", "a+", "a{2}", "(a)", "\\x61", "(?i)A"):
        with monkeypatch.context() as patch:
            patch.setattr(re, "compile", never)
            assert filters.check({"grep": pattern}) is None
            assert await filters.wrong_patterns([pattern]) == {}
            assert (await filters.apply(({"grep": pattern},), "aa\nb"))[0]
    assert (await filters.apply(({"grep": "a b"},), "a\na b\n"))[0] == "a b"


async def test_the_child_gets_nothing_of_this_process(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    monkeypatch.setattr(filters, "_CHILD", """
import json, os, sys
sys.stdin.read()
print(json.dumps([" ".join(os.environ)]))
""")
    with pytest.raises(filters.FilterError) as error:
        await filters.apply(({"grep": "a*"},), "a")
    assert "SOME_API_KEY" not in str(error.value) and "PATH" not in str(error.value)


async def test_a_file_in_the_working_folder_is_not_run_by_the_child(monkeypatch, tmp_path):
    (tmp_path / "json.py").write_text("raise SystemExit(1)")
    monkeypatch.chdir(tmp_path)
    assert (await filters.apply(({"grep": "a*"},), "a"))[0] == "a"


async def test_a_child_that_breaks_is_not_an_empty_answer(monkeypatch):
    monkeypatch.setattr(filters, "_CHILD", "raise SystemExit(3)")
    with pytest.raises(filters.FilterError, match="could not be run"):
        await filters.apply(({"grep": "a*"},), "a")
    assert await filters.wrong_patterns(["a*"]) == {}


async def test_a_pattern_that_takes_long_to_compile_is_stopped(monkeypatch):
    monkeypatch.setattr(filters, "GREP_TIMEOUT_S", 0.2)
    monkeypatch.setattr(filters, "_CHILD", "import time; time.sleep(30)")
    began = time.monotonic()
    assert "too long to read" in (await filters.wrong_patterns(["x", "a*"]))["a*"]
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


def test_how_deep_a_value_is():
    value: list = []
    for _ in range(5_000):
        value = [value]
    assert refs.too_deep(value, 64)
    assert refs.too_deep([[[1]]], 2) and not refs.too_deep([[[1]]], 3)


async def test_json_from_something_else_says_what_it_got():
    with pytest.raises(filters.FilterError, match="not JSON \\(it starts: 'hello'\\)"):
        await filters.apply(({"json": "a"},), "hello")
