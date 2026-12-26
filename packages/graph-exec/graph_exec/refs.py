"""References: `{{id}}` and `{{id.path[0]}}` inside a node's arguments.

`{{id}}` is a node's output text. With a path, the output is read as JSON. A
string that is one reference and nothing else keeps the value's type; inside
a longer string the value must be a plain one. `\\{{` is a literal `{{`.

Paths are names, `[n]` and `[*]`. There are no expressions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any

ID = r"[A-Za-z][A-Za-z0-9_-]{0,31}"
_PATH = r"(?:\.[A-Za-z0-9_$-]+|\[(?:-?\d{1,6}|\*)\])*"
_REF = re.compile(r"(\\)?\{\{\s*(" + ID + r")(" + _PATH + r")\s*\}\}")
# Something that opens like a reference and is not one (or an escaped `\{{`).
_OPEN = re.compile(r"(\\)?\{\{")
_TARGET = re.compile(r"(" + ID + r")(" + _PATH + r")")
_STEP = re.compile(r"\.([A-Za-z0-9_$-]+)|\[(-?\d+|\*)\]")
FULL_PATH = re.compile(r"(?:" + _PATH + r")")

Lookup = Callable[[str, str], Any]


class RefError(ValueError):
    """The reference cannot be filled in from what the node returned."""


class EmptyRef(RefError):
    """What the reference names is empty."""


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def walk(value: Any, path: str) -> Any:
    """The value at `path`. `[*]` maps the rest of the path over a list."""
    steps = [(m.group(1), m.group(2)) for m in _STEP.finditer(path)]
    return _walk(value, steps, "")


def _walk(value: Any, steps: list[tuple[str | None, str | None]], done: str) -> Any:
    for at, (name, index) in enumerate(steps):
        here = done or "the output"
        if name is not None:
            if not isinstance(value, dict):
                raise RefError(f"{here} is {_kind(value)}, not an object: no '.{name}'")
            if name not in value:
                known = ", ".join(list(map(str, value))[:8]) or "nothing"
                raise RefError(f"{here} has no '{name}' (it has: {known})")
            value, done = value[name], f"{done}.{name}"
            continue
        if not isinstance(value, list):
            raise RefError(f"{here} is {_kind(value)}, not a list: no '[{index}]'")
        if index == "*":
            return [_walk(item, steps[at + 1:], f"{done}[{i}]") for i, item in enumerate(value)]
        position = int(index or 0)
        if not -len(value) <= position < len(value):
            raise RefError(f"{here} has {len(value)} items: no '[{index}]'")
        value, done = value[position], f"{done}[{index}]"
    return value


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    return {dict: "an object", list: "a list", str: "text", bool: "true/false"}.get(
        type(value), "a number")


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def whole(text: str) -> bool:
    """Whether `text` is one reference and nothing else."""
    match = _REF.fullmatch(text)
    return match is not None and not match.group(1)


def find(value: Any) -> list[tuple[str, str]]:
    """Every (id, path) that `value` refers to, in order."""
    return [(m.group(2), m.group(3)) for text in _strings(value)
            for m in _REF.finditer(text) if not m.group(1)]


def malformed(value: Any) -> list[str]:
    """Texts that open like a reference and are not one, for the error."""
    out = []
    for text in _strings(value):
        good = {m.start() for m in _REF.finditer(text)}
        for m in _OPEN.finditer(text):
            if m.start() not in good and not m.group(1):
                out.append(text[m.start():m.start() + 40])
    return out


def target(text: str) -> tuple[str, str] | None:
    """An `each` source: `id`, `id.path` or either in braces."""
    inner = text.strip()
    if inner.startswith("{{") and inner.endswith("}}"):
        inner = inner[2:-2].strip()
    match = _TARGET.fullmatch(inner)
    return (match.group(1), match.group(2)) if match else None


def fill(value: Any, lookup: Lookup) -> Any:
    """`value` with every reference replaced, as a new value."""
    if isinstance(value, dict):
        return {key: fill(item, lookup) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, lookup) for item in value]
    if not isinstance(value, str):
        return value
    whole = _REF.fullmatch(value)
    if whole and not whole.group(1):
        found = lookup(whole.group(2), whole.group(3))
        if found is None or found == "" or found == [] or found == {}:
            raise EmptyRef(f"{whole.group(2)}{whole.group(3)}")
        return found

    return _fill_text(value, lookup) if "{{" in value else value


def _fill_text(value: str, lookup: Lookup) -> str:
    """One pass, so text that a reference brought in is never looked at
    again: an output cannot smuggle in a reference of its own."""
    out, at = [], 0
    for match in _OPEN.finditer(value):
        if match.start() < at:
            continue
        out.append(value[at:match.start()])
        ref = _REF.match(value, match.start())
        if match.group(1):  # `\{{`: literal, without the backslash
            out.append("{{")
            at = match.end()
        elif ref:
            out.append(_plain(lookup(ref.group(2), ref.group(3)), ref.group(2) + ref.group(3)))
            at = ref.end()
        else:
            out.append("{{")
            at = match.end()
    out.append(value[at:])
    return "".join(out)


def _plain(found: Any, name: str) -> str:
    if isinstance(found, (dict, list)):
        raise RefError(f"{name} is {_kind(found)}: inside a longer text only a plain value fits; "
                       "use it as the whole argument, or name one field of it")
    if found is None or found == "":
        raise EmptyRef(name)
    return found if isinstance(found, str) else dumps(found)
