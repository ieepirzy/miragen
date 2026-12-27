"""Hold the arguments of a node against the tool's JSON schema, before anything
runs.

This is not a validator: the host validates every call itself. It reports the
common slips (a wrong name, a missing one, a plainly wrong type or choice), so
that they do not cost a turn, and lets pass whatever it does not understand.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from graph_exec import refs

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "boolean": (bool,), "integer": (int,), "number": (int, float),
    "array": (list,), "object": (dict,), "null": (type(None),),
}
_COMBINED = ("anyOf", "oneOf", "allOf", "$ref", "if", "patternProperties")


def names(schema: Mapping[str, Any]) -> tuple[dict[str, bool], bool]:
    """The parameters (name -> required), and whether there can be others."""
    found = schema.get("properties")
    required = schema.get("required") or []
    known = {name: name in required for name in found} if isinstance(found, Mapping) else {}
    known |= {name: True for name in required if name not in known}
    return known, (not isinstance(found, Mapping) or bool(schema.get("additionalProperties"))
                   or any(key in schema for key in _COMBINED))


def problem(value: Any, schema: Any) -> str | None:
    """What is wrong with one argument, or None. A value that is one reference
    can become anything; text around a reference stays text."""
    if not isinstance(schema, Mapping) or isinstance(value, str) and refs.whole(value):
        return None
    has_ref = isinstance(value, str) and bool(refs.find(value))
    if isinstance(allowed := schema.get("enum"), list) and not has_ref and value not in allowed:
        return f"is one of {_short(allowed)}, not {_short(value)}"
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if isinstance(kinds, list) and kinds and not any(_is(value, kind, has_ref) for kind in kinds):
        return f"is of type {' or '.join(map(str, kinds))}, not {_short(value)}"
    return None


def _is(value: Any, kind: Any, has_ref: bool) -> bool:
    types = _TYPES.get(kind) if isinstance(kind, str) else None
    if types is None:
        return True
    if isinstance(value, bool):
        return kind == "boolean"
    if isinstance(value, types) or (kind == "integer" and isinstance(value, float)
                                    and value.is_integer()):
        return True
    # Many hosts read "40" as 40 and "true" as true: not sure to be refused.
    if not isinstance(value, str) or has_ref or kind not in ("integer", "number", "boolean"):
        return False
    try:
        plain = json.loads(value.strip().lower())
    except ValueError:
        return False
    return isinstance(plain, types) and isinstance(plain, bool) == (kind == "boolean")


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 80 else text[:79] + "…"
