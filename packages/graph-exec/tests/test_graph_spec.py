"""What is refused before anything runs, and whether the message helps."""

from __future__ import annotations

import json

import pytest

from graph_exec import GraphError, Limits, ToolTraits, help_text, input_schema, parse
from graph_exec import filters
from graph_exec.spec import NODE_KEYS

TOOLS = {
    "read": ToolTraits(read_only=True, parameters={
        "type": "object", "required": ["path"],
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}),
    "search": ToolTraits(read_only=True),
    "write": ToolTraits(),
    "bash": ToolTraits(literal_args=frozenset({"command"})),
    "ask": ToolTraits(blocked="it talks to the person; call it on its own"),
}


def check(*nodes, limits=Limits(), **graph):
    return parse({"nodes": list(nodes), **graph}, TOOLS.get, limits)


def problems(*nodes, limits=Limits(), **graph) -> str:
    with pytest.raises(GraphError) as raised:
        check(*nodes, limits=limits, **graph)
    return str(raised.value)


def node(id="a", tool="search", **more):
    return {"id": id, "tool": tool, **more}


@pytest.mark.parametrize(("bad", "says"), [
    ({"id": "a", "tool": "search", "arguments": {}}, 'unknown field "arguments" (did you mean \'args\'?)'),
    ({"id": "a b", "tool": "search"}, '"id" is a short name'),
    ({"tool": "search"}, 'nodes[0]: "id" is a short name'),
    ({"id": "item", "tool": "search"}, "use another id"),
    ({"id": "a"}, '"tool" is the name'),
    ({"id": "a", "tool": "serach"}, "there is no tool 'serach' here"),
    ({"id": "a", "tool": "ask"}, "it talks to the person"),
    ({"id": "a", "tool": "search", "args": "x"}, '"args" is an object'),
    ({"id": "a", "tool": "read", "args": {}}, "read needs the argument 'path'; it takes: path, limit?"),
    ({"id": "a", "tool": "read", "args": {"path": "x", "limits": 3}},
     "read has no argument 'limits' (did you mean 'limit'?)"),
    ({"id": "a", "tool": "search", "needs": ["b"]}, "there is no node 'b'"),
    ({"id": "a", "tool": "search", "needs": "a"}, "it needs itself"),
    ({"id": "a", "tool": "search", "args": {"q": "{{b}}"}}, "there is no node 'b' (for literal braces"),
    ({"id": "a", "tool": "search", "args": {"q": "{{b | upper}}"}}, "is not a reference"),
    ({"id": "a", "tool": "search", "args": {"q": ["{{item}}"]}}, 'only means something in a node with "each"'),
    ({"id": "a", "tool": "search", "each": ["x"]}, "must use {{item}}"),
    ({"id": "a", "tool": "search", "each": [], "args": {"q": "{{item}}"}}, "at least one item"),
    ({"id": "a", "tool": "search", "each": "a b", "args": {"q": "{{item}}"}}, '"each" is a list, or a node id'),
    ({"id": "a", "tool": "search", "when": "failed"}, 'looks at the nodes in "needs"'),
    ({"id": "a", "tool": "search", "when": "error"}, '"when" is one of ok, failed, always'),
    ({"id": "a", "tool": "search", "filter": [{"uniq": True}]}, "unknown filter 'uniq'"),
    ({"id": "a", "tool": "search", "filter": [{"head": "20"}]}, '"head" takes a number of lines'),
    ({"id": "a", "tool": "search", "filter": [{"head": True}]}, '"head" takes a number of lines'),
    ({"id": "a", "tool": "search", "filter": [{"head": 5, "grep": "x"}]}, "an object with one key"),
    ({"id": "a", "tool": "search", "filter": [{"grep": "a\0"}]}, "without NUL"),
    ({"id": "a", "tool": "search", "filter": [{"grep": "a\ud800"}]}, "without NUL or half characters"),
    ({"id": "a", "tool": "search", "filter": [{"grep": "a{{b}}"}]}, "for literal braces write \\{\\{"),
    ({"id": "a", "tool": "search", "filter": [{"json": "{{b}}"}]}, '"json" cannot hold a reference'),
    ({"id": "a", "tool": "search", "args": {"q": [{"{{b}}": 1}]}}, "a reference works only in a value"),
    ({"id": "a", "tool": "search", "filter": [{"json": "a[?(@.b)]"}]}, "takes a path like"),
    ({"id": "a", "tool": "search", "filter": "head"}, '"filter" is a list'),
    ({"id": "a", "tool": "search", "show": "no"}, '"show" is true or false'),
    ({"id": "a", "tool": "search", "timeout_s": 0}, '"timeout_s" is a number'),
    ("search", "nodes[0] is not an object"),
])
def test_a_wrong_node_is_named_with_what_to_write(bad, says):
    assert says in problems(bad)


@pytest.mark.parametrize("spec", [None, [], {}, {"nodes": []}, {"nodes": {"a": {}}}, "x"])
def test_something_that_is_not_a_graph_gets_the_shape(spec):
    with pytest.raises(GraphError, match='send {"nodes"'):
        parse(spec, TOOLS.get)


def test_every_problem_is_reported_at_once():
    text = problems(node("a", "nope"), node("b", "read"), node("b", "search", neds=["a"]))
    assert "Nothing was run" in text
    assert "no tool 'nope'" in text
    assert "needs the argument 'path'" in text
    assert "did you mean 'needs'" in text
    assert "two nodes have the id 'b'" in text


def test_arguments_that_are_too_deep_are_a_problem_of_the_graph():
    value: dict = {}
    for _ in range(3_000):
        value = {"a": value}
    assert "over 64 levels deep" in problems(node(args={"v": value}))


def test_a_long_chain_and_many_readers_of_one_node_are_fine():
    chain = [node(f"n{i}", needs=[f"n{i - 1}"] if i else []) for i in range(16)]
    assert len(check(*chain, *[node(f"r{i}", needs=["n0"]) for i in range(16)]).order) == 32


def test_a_long_list_of_problems_is_cut():
    text = problems(*[node(f"n{i}", "nope") for i in range(20)])
    assert text.count("\n") == 11
    assert "and 10 more" in text


def test_a_cycle_is_shown_as_a_path():
    text = problems(node("a", needs=["c"]), node("b", args={"q": "{{a}}"}), node("c", needs=["b"]), node("d"))
    assert "these nodes wait for each other: a -> c -> b -> a" in text


def test_references_and_each_count_as_needs():
    graph = check(node("a"), node("b", each="a.items[*].name", args={"q": "{{item}} {{c.x}}"}), node("c"))
    assert graph.nodes[1].needs == ("c", "a")
    assert graph.nodes[1].each == ("a", ".items[*].name")


def test_the_order_is_as_written_moved_only_as_far_as_needed():
    graph = check(node("late", needs=["base"]), node("other"), node("base"), node("last"))
    assert [graph.nodes[i].id for i in graph.order] == ["other", "base", "late", "last"]


def test_what_others_use_is_hidden_unless_asked_for():
    graph = check(node("a"), node("b", show=True), node("c", args={"x": "{{a}}{{b}}"}),
                  node("d", needs=["c"]), node("e", show=False))
    assert {n.id: n.show for n in graph.nodes} == {"a": False, "b": True, "c": True, "d": True, "e": False}


def test_only_the_registry_says_what_is_harmless():
    graph = check(node("a"), node("b", "write"))
    assert [n.exclusive for n in graph.nodes] == [False, True]
    assert 'unknown field "read_only"' in problems(node("a", "write", read_only=True))


def test_a_reference_cannot_reach_an_argument_that_is_run_as_code():
    text = problems(node("a"), node("b", "bash", args={"command": "cat {{a}}"}))
    assert "bash's 'command' is run as code" in text
    check(node("a"), node("b", "bash", args={"command": "echo \\{{a}}"}))


@pytest.mark.parametrize(("nodes", "limits", "says"), [
    ([node(f"n{i}") for i in range(4)], Limits(max_nodes=3), "4 nodes; the limit is 3"),
    ([node("a", args={"q": "{{item}}"}, each=list("abcd"))], Limits(max_each=3), "4 items; the limit is 3"),
    ([node("a"), node("b", args={"q": "{{item}}"}, each="a")], Limits(max_each=5, max_calls=5),
     "could make 6 calls"),
    ([node("a", args={"q": "x" * 101})], Limits(args_chars=100), "over 100 characters"),
])
def test_limits(nodes, limits, says):
    assert says in problems(*nodes, limits=limits)
    check(*nodes)


def test_a_timeout_is_capped_by_the_host():
    assert check(node(timeout_s=9e9)).nodes[0].timeout_s == Limits().max_node_timeout_s
    assert check(node()).nodes[0].timeout_s == Limits().node_timeout_s


def test_single_values_are_taken_as_lists_of_one():
    graph = check(node("a"), node("b", needs="a", filter={"head": 3}))
    assert graph.nodes[1].needs == ("a",)
    assert graph.nodes[1].filters == ({"head": 3},)


def test_the_schema_names_every_field_and_is_stable():
    schema = input_schema(["b", "a"])
    items = schema["properties"]["nodes"]["items"]["properties"]
    assert tuple(items) == NODE_KEYS
    assert items["tool"]["enum"] == ["a", "b"]
    assert json.dumps(schema) == json.dumps(input_schema(["a", "b"]))
    about = help_text(Limits())
    assert "max 16" in about and "2000 tokens" in about
    # Everything a model can write is explained to it.
    assert all(key in about for key in NODE_KEYS if key not in ("id", "tool"))
    assert all(f'{{"{name}":' in about for name in filters.NAMES) and "\\{{" in about
