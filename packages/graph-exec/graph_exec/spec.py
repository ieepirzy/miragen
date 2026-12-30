"""The graph as the model writes it, checked before anything runs.

Every problem found is reported at once, each with what to write instead: a
graph that has to be sent twice has already lost what it was meant to save.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

from graph_exec import filters, refs, schema
from graph_exec.limits import DEFAULT, Limits
from graph_exec.protocol import ToolTraits
from graph_exec.reading import size

NODE_KEYS = ("id", "tool", "args", "needs", "each", "when", "filter", "show", "timeout_s")
GRAPH_KEYS = ("nodes",)
WHEN = ("ok", "failed", "always")
ITEM = "item"  # the reserved id: `{{item}}` in an `each` node
MAX_PROBLEMS = 10  # in the text; after twice as many the graph is not looked at any further
MAX_NESTED = 64  # lists and objects inside each other

# What a front end puts in its tool description, after its list of tools.
HELP = """\
Run several tool calls in one turn. A node runs when all it refers to or lists in needs is done; \
read-only nodes run in parallel, others alone, in the order written.
- "{{id}}" in args: all of that node's output; "{{id.a[0].b}}": a value in its JSON output; \\{{ is a literal {{.
- each: a list, or an id: one call per item or line, "{{item}}" in args (max %(max_each)d).
- filter: {"grep":"regex"} {"head":n} {"tail":n} {"json":"a[*].b"}, in order, on each call that succeeded. \
grep, head and tail take lines, or after json the items of its list: for a JSON output, json comes first.
- when: ok (default: all needs succeeded), failed (one of them failed or timed out), always.
- show: by default outputs that other nodes use are hidden.
- timeout_s: for the node.
You get every node's status, then the outputs, each under "== id" (a line in an output that starts \
with "== " or "[... " has a space put in front). They share about %(tokens)d tokens: filter to what \
you need."""


class GraphError(ValueError):
    """The graph cannot be run as written. Nothing has run."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = [_shorter(problem) for problem in problems]
        shown = self.problems[:MAX_PROBLEMS]
        if len(problems) > len(shown):
            least = "at least " if len(problems) > 2 * MAX_PROBLEMS else ""
            shown.append(f"... and {least}{len(problems) - len(shown)} more")
        super().__init__("Nothing was run. Fix the graph and send it again:\n"
                         + "\n".join(f"- {p}" for p in shown))


def _shorter(problem: str) -> str:
    """Long names, as the model wrote them, cut short."""
    return re.sub(r"(\S{80})\S{20,}", r"\1…", problem[:10_000])[:2_000]


@dataclass(frozen=True)
class Node:
    id: str
    tool: str
    args: dict[str, Any]
    needs: tuple[str, ...]  # listed and referred to
    each: list[Any] | tuple[str, str] | None  # items, or (id, path)
    when: str
    filters: tuple[dict[str, Any], ...]
    show: bool
    timeout_s: float
    exclusive: bool  # it may change something: nothing runs next to it
    structured: bool = False  # its results carry structured content
    hidden: bool = False  # whoever wrote the graph said `show: false`


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]  # as written
    order: tuple[int, ...]  # the order they would run in one at a time


def help_text(limits: Limits) -> str:
    return HELP % {"max_each": limits.max_each, "tokens": round(limits.result_chars / 4, -2)}


def input_schema(tools: Iterable[str] = ()) -> dict[str, Any]:
    """The JSON schema of the tool's input. Small on purpose: it is sent with
    every request. What it leaves out, `parse` reports in words."""
    tool: dict[str, Any] = {"type": "string"}
    if names := sorted(tools):
        tool["enum"] = names
    node = {
        "id": {"type": "string"},
        "tool": tool,
        "args": {"type": "object"},
        "needs": {"type": "array", "items": {"type": "string"}},
        "each": {"type": ["array", "string"]},
        "when": {"enum": list(WHEN)},
        "filter": {"type": "array", "items": {"type": "object"}},
        "show": {"type": "boolean"},
        "timeout_s": {"type": "number"},
    }
    return {
        "type": "object",
        "properties": {
            "nodes": {"type": "array", "items": {
                "type": "object", "properties": node, "required": ["id", "tool"]}},
        },
        "required": ["nodes"],
    }


def parse(spec: Any, traits: Callable[[str], ToolTraits | None],
          limits: Limits = DEFAULT) -> Graph:
    """The checked graph, or GraphError with every problem. Patterns are only
    looked at from the outside; `run_graph` also has them compiled."""
    if not isinstance(spec, dict) or not isinstance(spec.get("nodes"), list) or not spec["nodes"]:
        raise GraphError(['send {"nodes": [{"id": "a", "tool": "...", "args": {...}}, ...]}'])
    if size(spec, limits.graph_chars) > limits.graph_chars:
        raise GraphError([f"it is over {limits.graph_chars} characters: send two graphs, or less text"])
    if refs.too_deep(spec, MAX_NESTED):
        raise GraphError([f"it has lists and objects over {MAX_NESTED} levels deep: make it flatter"])
    raw = spec["nodes"]
    problems: list[str] = []
    for key in spec:
        if key not in GRAPH_KEYS:
            _add(problems, f'unknown field "{key}"{_meant(key, GRAPH_KEYS)}')
    if len(raw) > limits.max_nodes:
        problems.append(f"{len(raw)} nodes; the limit is {limits.max_nodes}: send two graphs, "
                        'or use "each" for calls that differ in one value')
        raise GraphError(problems)
    ids = [node.get("id") for node in raw if isinstance(node, dict)]
    ids = [i for i in ids if isinstance(i, str)]
    nodes = []
    for at, one in enumerate(raw):
        node = _node(at, one, ids, traits, limits, problems)
        if node is not None:
            nodes.append(node)
    for name in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"two nodes have the id '{name}': give each its own")
    order: tuple[int, ...] = ()
    if not problems:
        order = _order(nodes, limits, problems)
    if problems:
        raise GraphError(problems)
    used = {name for node in nodes for name in referred(node)}
    shown = tuple(node if isinstance(raw[at].get("show"), bool)
                  else replace(node, show=node.id not in used) for at, node in enumerate(nodes))
    return Graph(nodes=shown, order=order)


def _add(problems: list[str], text: str) -> None:
    problems.append(text)
    if len(problems) > 2 * MAX_PROBLEMS:
        raise GraphError(problems)


def referred(node: Node) -> set[str]:
    """The nodes whose outputs it takes something from."""
    names = {name for name, _ in refs.find(node.args)} - {ITEM}
    if isinstance(node.each, tuple):
        names.add(node.each[0])
    return names


def _node(at: int, raw: Any, ids: list[str], traits: Callable[[str], ToolTraits | None],
          limits: Limits, problems: list[str]) -> Node | None:
    if not isinstance(raw, dict):
        problems.append(f"nodes[{at}] is not an object")
        return None
    before = len(problems)
    name = raw.get("id")
    where = f"node '{name}'" if isinstance(name, str) and name else f"nodes[{at}]"

    def bad(text: str) -> None:
        _add(problems, f"{where}: {text}")

    for key in raw:
        if key not in NODE_KEYS:
            bad(f'unknown field "{key}"{_meant(key, NODE_KEYS)}')
    if not isinstance(name, str) or not re.fullmatch(refs.ID, name):
        bad('"id" is a short name: a letter, then letters, digits, _ or - (32 at most)')
        name = f"nodes[{at}]"
    elif name == ITEM:
        bad(f"'{ITEM}' is what an each node calls its current item: use another id")

    args = raw.get("args", {})
    if not isinstance(args, dict):
        bad('"args" is an object with the tool\'s arguments')
        args = {}
    if len(refs.dumps(args)) > limits.args_chars:
        bad(f"its args are over {limits.args_chars} characters")
    for text in refs.malformed(args):
        bad(f"{text!r} is not a reference. Write {{{{id}}}} or {{{{id.path[0]}}}}, "
            "or \\{{ for a literal {{")
    for key in refs.names_with_braces(args):
        bad(f"{key!r} is the name of an argument, and a reference works only in a value")

    tool = raw.get("tool")
    known = traits(tool) if isinstance(tool, str) else None
    if not isinstance(tool, str) or not tool:
        bad('"tool" is the name of the tool to call')
        tool = ""
    elif known is None:
        bad(f"there is no tool '{tool}' here")
    elif known.blocked:
        bad(f"'{tool}' cannot be a node: {known.blocked}")
    else:
        _check_args(args, tool, known, bad)

    each = _each(raw.get("each"), limits, bad)
    referred = refs.find(args)
    if each is None and any(i == ITEM for i, _ in referred):
        bad("{{item}} only means something in a node with \"each\"")
    if each is not None and not any(i == ITEM for i, _ in referred):
        bad('it has "each", so its args must use {{item}} (or every call would be the same)')

    needs = raw.get("needs", [])
    if isinstance(needs, str):
        needs = [needs]
    if not isinstance(needs, list) or not all(isinstance(n, str) for n in needs):
        bad('"needs" is a list of node ids')
        needs = []
    sources = [i for i, _ in referred if i != ITEM]
    if isinstance(each, tuple):
        sources.append(each[0])
    needs = tuple(dict.fromkeys([*needs, *sources]))
    for need in needs:
        if need == name:
            bad("it needs itself")
        elif need not in ids:
            hint = " (for literal braces write \\{{)" if need in sources else ""
            bad(f"there is no node '{need}'{_meant(need, ids)}{hint}")

    when = raw.get("when", "ok")
    if when not in WHEN:
        bad(f'"when" is one of {", ".join(WHEN)}')
    elif when != "ok" and not needs:
        bad(f'"when": "{when}" looks at the nodes in "needs": list them')

    chain = raw.get("filter", [])
    if isinstance(chain, dict):
        chain = [chain]
    if not isinstance(chain, list) or len(chain) > filters.MAX_FILTERS:
        bad(f'"filter" is a list of at most {filters.MAX_FILTERS} filters, e.g. [{{"head": 20}}]')
        chain = []
    for one in chain:
        if problem := filters.check(one):
            bad(problem)
    if not isinstance(raw.get("show", True), bool):
        bad('"show" is true or false')

    timeout = raw.get("timeout_s", limits.node_timeout_s)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout:
        bad('"timeout_s" is a number of seconds')
        timeout = limits.node_timeout_s
    if len(problems) > before:
        return None
    return Node(id=name, tool=tool, args=args, needs=needs, each=each, when=when,
                filters=tuple(chain), show=raw.get("show", True),
                timeout_s=min(float(timeout), limits.max_node_timeout_s),
                exclusive=known is None or not known.read_only,
                structured=known is not None and known.structured, hidden=raw.get("show") is False)


def _check_args(args: dict[str, Any], tool: str, traits: ToolTraits,
                bad: Callable[[str], None]) -> None:
    if traits.parameters is not None:
        params, others = schema.names(traits.parameters)
        takes = ", ".join(f"{p}{'' if required else '?'}" for p, required in params.items())
        for key, value in args.items():
            if key not in params and not others:
                bad(f"{tool} has no argument '{key}'{_meant(key, params)}; "
                    f"it takes: {takes or 'none'}")
            if wrong := schema.problem(value, (traits.parameters.get("properties") or {}).get(key)):
                bad(f"{tool}'s '{key}' {wrong}")
        for key, required in params.items():
            if required and key not in args:
                bad(f"{tool} needs the argument '{key}'; it takes: {takes}")
    for key in sorted(traits.literal_args & args.keys()):
        if refs.find(args[key]):
            bad(f"{tool}'s '{key}' is run as code, so it cannot hold a reference: pass the value "
                "in another argument, or read the first result and send a second graph")


def _each(raw: Any, limits: Limits, bad: Callable[[str], None]) -> list[Any] | tuple[str, str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        source = refs.target(raw)
        if source is None or source[0] == ITEM:
            bad('"each" is a list, or a node id (optionally with a path: "files.items")')
            return None
        return source
    if not isinstance(raw, list) or not raw:
        bad('"each" is a list with at least one item, or a node id')
        return None
    if len(raw) > limits.max_each:
        bad(f'"each" has {len(raw)} items; the limit is {limits.max_each}')
    if refs.find(raw):
        bad('"each" cannot be a list with references in it: give the node id alone')
    return raw


def _order(nodes: list[Node], limits: Limits, problems: list[str]) -> tuple[int, ...]:
    """The order as written, moved only as far as needs demand: again and
    again the first node whose needs are all done."""
    at = {node.id: i for i, node in enumerate(nodes)}
    waiting = {i: {at[n] for n in node.needs} for i, node in enumerate(nodes)}
    order: list[int] = []
    while waiting:
        ready = next((i for i in sorted(waiting) if waiting[i].issubset(order)), None)
        if ready is None:
            problems.append(f"these nodes wait for each other: {_cycle(nodes, waiting)}")
            return ()
        del waiting[ready]
        order.append(ready)
    calls = sum(_most_calls(node, limits) for node in nodes)
    if calls > limits.max_calls:
        problems.append(f"it could make {calls} calls (an each over an output counts as "
                        f"{limits.max_each}); the limit is {limits.max_calls}: send two graphs")
    return tuple(order)


def _most_calls(node: Node, limits: Limits) -> int:
    if node.each is None:
        return 1
    return len(node.each) if isinstance(node.each, list) else limits.max_each


def _cycle(nodes: list[Node], waiting: dict[int, set[int]]) -> str:
    """One cycle, as `a -> b -> a` (a needs b, ...)."""
    path: list[int] = [min(waiting)]
    while True:
        step = min(i for i in waiting[path[-1]] if i in waiting)
        if step in path:
            return " -> ".join(nodes[i].id for i in [*path[path.index(step):], step])
        path.append(step)


def _meant(name: str, known: Iterable[str]) -> str:
    close = difflib.get_close_matches(str(name), list(known), n=1)
    return f" (did you mean '{close[0]}'?)" if close else ""
