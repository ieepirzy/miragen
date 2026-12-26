"""Keep an MCP tool result within what a Claude client shows the model.

Claude Code keeps a tool result of up to 25,000 tokens (~40,000 characters
of dense JSON) in the model's context and saves a longer one to a file;
claude.ai cuts at ~150,000. Tyyni's MCP response budget gate
(.tyyni/mcp-budget.json) holds every tool to 40,000 characters and warns
from 32,000, so a page here stops at RESPONSE_BUDGET_CHARS.

Sizes are wire sizes, counted as Tyyni counts them: a tool that returns a
JSON string sends it as a text block and again as structuredContent
(``{"result": "<the text, JSON-escaped>"}``, compact separators); the larger
of the two counts. Raw character counts undercount escaped text.

Nothing is cut out of reach. A list is paged (an ``o:<n>`` cursor or an
offset the result names); a value too long for one response comes in
windows (an offset the result names); a field that has to be shortened
inside an item says where the whole value is read.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

RESPONSE_BUDGET_CHARS = 30_000
_OFFSET_CURSOR = re.compile(r"^o:(\d{1,7})\.([0-9a-f]{12})$")
_WRAPPED_CURSOR = re.compile(r"^s\.([0-9a-f]{12}):(.+)$", re.S)
_FOREIGN = ("this cursor belongs to a call with other arguments: repeat that call's "
            "arguments with it, or omit cursor to start from the beginning")


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def wire_size(value: Any) -> int:
    """The larger of the text block and the structuredContent a tool that
    returns ``dump(value)`` sends."""
    text = dump(value)
    structured = json.dumps({"result": text}, ensure_ascii=False, separators=(",", ":"))
    return max(len(text), len(structured))


def fits(value: Any, budget: int = RESPONSE_BUDGET_CHARS) -> bool:
    return wire_size(value) <= budget


def binding(arguments: dict[str, Any]) -> str:
    """What a cursor is bound to: a digest of the arguments that decide the
    result set (never the page size)."""
    canonical = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def offset_cursor(cursor: str | None, arguments: dict[str, Any]) -> int:
    """The position an ``o:<n>.<binding>`` cursor names; 0 for none. A
    cursor from a call with other arguments is refused: it would page
    another result set."""
    if cursor is None or cursor == "":
        return 0
    match = _OFFSET_CURSOR.match(cursor)
    if match is None:
        raise ValueError("cursor must be a next_cursor this tool returned")
    if match.group(2) != binding(arguments):
        raise ValueError(_FOREIGN)
    return int(match.group(1))


def cursor_at(position: int, arguments: dict[str, Any]) -> str:
    return f"o:{position}.{binding(arguments)}"


def wrap_cursor(inner: Any, arguments: dict[str, Any]) -> str | None:
    """A backend's own cursor, bound to this call's arguments."""
    if inner in (None, "", False):
        return None
    return f"s.{binding(arguments)}:{inner}"


def unwrap_cursor(cursor: str | None, arguments: dict[str, Any]) -> str | None:
    """The backend cursor inside a wrap_cursor value; None for none."""
    if cursor is None or cursor == "":
        return None
    match = _WRAPPED_CURSOR.match(cursor)
    if match is None:
        raise ValueError("cursor must be a next_cursor this tool returned")
    if match.group(1) != binding(arguments):
        raise ValueError(_FOREIGN)
    return match.group(2)


def fitting(build: Callable[[list], Any], items: list, budget: int = RESPONSE_BUDGET_CHARS) -> int:
    """How many leading ``items`` fit in ``build(items[:n])`` (binary search:
    the size grows with n)."""
    low, high = 0, len(items)
    while low < high:
        mid = (low + high + 1) // 2
        if wire_size(build(items[:mid])) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def window_size(build: Callable[[int], Any], total: int, budget: int = RESPONSE_BUDGET_CHARS) -> int:
    """The longest window ``build(n)`` that fits, at least 1 when there is
    anything left (binary search)."""
    low, high = 0, total
    while low < high:
        mid = (low + high + 1) // 2
        if wire_size(build(mid)) <= budget:
            low = mid
        else:
            high = mid - 1
    return max(low, 1) if total else 0


def _largest(value: Any, path: tuple = ()) -> tuple | None:
    """The path of the value most worth shortening inside ``value``: down
    into the largest child, as long as one child makes up most of it, to a
    string or to a list or object whose size is spread over many entries.
    None when nothing below ``value`` can be shortened."""
    children = value.items() if isinstance(value, dict) else enumerate(value)
    cuttable = [(len(dump(item)), key, item) for key, item in children
                if isinstance(item, (str, list, dict)) and item]
    if not cuttable:
        return None
    size, key, item = max(cuttable, key=lambda entry: entry[0])
    here = (*path, key)
    if isinstance(item, str):
        return here
    inner = _largest(item, here)
    if inner is not None and 2 * len(dump(_get(item, inner[len(here):]))) > size:
        return inner
    return here


def _get(value: Any, path: tuple) -> Any:
    for part in path:
        value = value[part]
    return value


def _set(value: Any, path: tuple, new: Any) -> None:
    for part in path[:-1]:
        value = value[part]
    value[path[-1]] = new


def cut_inside(item: dict, build: Callable[[dict], Any], read_whole: str,
               budget: int = RESPONSE_BUDGET_CHARS) -> dict:
    """A copy of ``item`` whose largest values are shortened until
    ``build(copy)`` fits. ``truncated_fields`` records each one: a string
    under ``fields`` with its full length, a list or object (which keeps its
    first entries) under ``items`` with its full number of entries, and
    ``read_whole``, the call that returns the whole value."""
    copy = json.loads(dump(item))
    fields: dict[str, int] = {}
    items: dict[str, int] = {}

    def marked() -> dict:
        if not fields and not items:
            return copy
        return {**copy, "truncated_fields": {
            **({"fields": dict(fields)} if fields else {}),
            **({"items": dict(items)} if items else {}),
            "read_whole": read_whole}}

    while wire_size(build(marked())) > budget:
        path = _largest(copy)
        if path is None:
            # Nothing left to shorten (thousands of numbers side by side):
            # name the call rather than send more than a client keeps.
            return {"truncated_fields": {"items": {"": len(item)}, "read_whole": read_whole}}
        value = _get(copy, path)
        name = ".".join(str(p) for p in path)
        length = len(value)
        if isinstance(value, str):
            fields.setdefault(name, length)
            _set(copy, path, value[:length // 2 if length > 32 else 0])
        else:
            items.setdefault(name, length)
            kept = list(value.items() if isinstance(value, dict) else value)[:length // 2]
            _set(copy, path, dict(kept) if isinstance(value, dict) else kept)
    return marked()


def read_record(record: Any, payload_offset: int = 0, budget: int = RESPONSE_BUDGET_CHARS) -> Any:
    """A memory record as memory_read returns it. A payload too long for one
    response comes as windows of its JSON (payload_window.json, with
    next_payload_offset); the revision's payload is then null and the
    windows, joined, are its JSON."""
    revision = record.get("revision") if isinstance(record, dict) else None
    if not isinstance(revision, dict) or "payload" not in revision:
        return record
    offset = max(0, int(payload_offset))
    if offset == 0 and fits(record, budget):
        return record
    text = dump(revision["payload"])

    def window(chars: int) -> dict:
        end = min(len(text), offset + chars)
        return {**record, "revision": {**revision, "payload": None}, "payload_window": {
            "json": text[offset:end], "offset": offset, "chars": end - offset,
            "total_chars": len(text), "next_payload_offset": end if end < len(text) else None}}

    return window(window_size(window, max(0, len(text) - offset), budget))
