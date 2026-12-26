from __future__ import annotations

import time

import pytest

from graph_exec import filters, refs

DATA = {"a": {"text": "hello\n", "items": [{"n": 1}, {"n": 2}], "zero": 0, "none": None, "no": ""}}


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


@pytest.mark.parametrize("value", ["{{a.no}}", "x{{a.no}}", "{{a.none}}", "x{{a.none}}"])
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
    ([{"count": True}], "a\nb\n", "2"),
    ([{"count": True}], "[1,2,3]", "3"),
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


@pytest.mark.parametrize("pattern", ["(a+)+$", "a*a*b", "a{2}", "(x)\\1", "ab?"])
def test_patterns_that_could_take_long_never_run_in_this_process(pattern):
    assert filters._CAN_BE_SLOW.search(pattern)


async def test_json_from_something_else_says_what_it_got():
    with pytest.raises(filters.FilterError, match="not JSON \\(it starts: 'hello'\\)"):
        await filters.apply(({"json": "a"},), "hello")
