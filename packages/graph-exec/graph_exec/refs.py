"""References: `{{id}}` and `{{id.path[0]}}` inside a node's arguments.

`{{id}}` is a node's output text. With a path, the output is read as JSON. A
string that is one reference and nothing else keeps the value's type; inside
a longer string the value must be a plain one. `\\{{` is a literal `{{`.

Paths are names, `[n]` and `[*]`. There are no expressions.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterator
from itertools import islice
from typing import Any

from graph_exec.reading import STEP, spend, spend_json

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
    """What the reference names is empty, or only white space."""


class TooLong(RefError):
    """The references bring in more text than there is room for."""


_encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode


def dumps(value: Any) -> str:
    text = _encode(value)
    spend(20)
    spend_json(text)
    return text


def walk(value: Any, path: str) -> Any:
    """The value at `path`. `[*]` maps the rest of the path over a list, and
    a path with several of them gives one list, not lists in a list."""
    steps = [(m.group(1), m.group(2)) for m in _STEP.finditer(path)]
    try:
        return _walk(value, steps, "")
    except RecursionError:
        raise RefError("the path is too long") from None


def _walk(value: Any, steps: list[tuple[str | None, str | None]], done: str) -> Any:
    for at, (name, index) in enumerate(steps):
        spend()
        here = done or "the output"
        if name is not None:
            if not isinstance(value, dict):
                raise RefError(f"{here} is {_kind(value)}, not an object: no '.{name}'")
            if name not in value:
                known = ", ".join(str(key)[:80] for key in islice(value, 8)) or "nothing"
                raise RefError(f"{here} has no '{name}' (it has: {known})")
            value, done = value[name], _shown(f"{done}.{name}")
            continue
        if not isinstance(value, list):
            raise RefError(f"{here} is {_kind(value)}, not a list: no '[{index}]'")
        if index == "*":
            rest = steps[at + 1:]
            spend(STEP * (len(value) + len(rest)))
            found = [_walk(item, rest, f"{done}[{i}]") for i, item in enumerate(value)]
            return [one for part in found for one in part] if (None, "*") in rest else found
        position = int(index or 0)
        if not -len(value) <= position < len(value):
            raise RefError(f"{here} has {len(value)} items: no '[{index}]'")
        value, done = value[position], _shown(f"{done}[{index}]")
    return value


def _shown(path: str) -> str:
    """For an error. It is written once for every item below it."""
    return path if len(path) <= 200 else f"{path[:100]}...{path[-90:]}"


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    return {dict: "an object", list: "a list", str: "text", bool: "true/false"}.get(
        type(value), "a number")


def too_deep(value: Any, most: int) -> bool:
    """Whether lists and objects in `value` are nested over `most` levels.
    Without recursion, so that everything after it may use it."""
    level = [value]
    for _ in range(most + 1):
        level = [item for one in level if isinstance(one, (dict, list))
                 for item in (one.values() if isinstance(one, dict) else one)]
        if not level:
            return False
    return True


def names_with_braces(value: Any) -> list[str]:
    """Keys that hold `{{`: a reference is not filled in there."""
    if isinstance(value, dict):
        return [str(key) for key in value if "{{" in str(key)] + [
            name for item in value.values() for name in names_with_braces(item)]
    if isinstance(value, list):
        return [name for item in value for name in names_with_braces(item)]
    return []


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


def fill(value: Any, lookup: Lookup, most: int = sys.maxsize) -> Any:
    """`value` with every reference replaced, as a new value. It stops as soon
    as the references have brought in more than `most` characters: a short
    text can name a long output very often."""
    left = most

    def counted(name: str, path: str) -> Any:
        nonlocal left
        found = lookup(name, path)
        left -= len(found if isinstance(found, str) else dumps(found))
        if left < 0:
            raise TooLong(f"over {most} characters")
        return found

    return _fill(value, counted)


def _fill(value: Any, lookup: Lookup) -> Any:
    if isinstance(value, dict):
        return {key: _fill(item, lookup) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, lookup) for item in value]
    if not isinstance(value, str):
        return value
    whole = _REF.fullmatch(value)
    if whole and not whole.group(1):
        found = lookup(whole.group(2), whole.group(3))
        if _empty(found) or found == [] or found == {}:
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


def _empty(found: Any) -> bool:
    return found is None or isinstance(found, str) and not found.strip()


def _plain(found: Any, name: str) -> str:
    if isinstance(found, (dict, list)):
        raise RefError(f"{name} is {_kind(found)}: inside a longer text only a plain value fits; "
                       "use it as the whole argument, or name one field of it")
    if _empty(found):
        raise EmptyRef(name)
    return found if isinstance(found, str) else dumps(found)
