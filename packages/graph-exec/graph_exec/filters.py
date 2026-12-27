"""The fixed set of output filters. Each is an object with one key:

    {"grep": "regex"}  keep the lines that match
    {"head": 20}       the first 20 lines
    {"tail": 20}       the last 20 lines
    {"json": "a.b[*].c"}  that value of a JSON output
    {"count": true}    the number of lines (items, for a JSON list)

They run in order. What is left is what the model sees and what `{{id}}`
gives to other nodes.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from typing import Any

from graph_exec import refs

NAMES = ("grep", "head", "tail", "json", "count")
MAX_FILTERS = 6
MAX_PATTERN = 300
MAX_LINES = 100_000
GREP_TIMEOUT_S = 5.0

# A pattern with a repeat, a group or a back-reference can take exponential
# time in Python's `re`, and a match cannot be interrupted from inside the
# process. Such a pattern runs in a child process that can be killed.
_CAN_BE_SLOW = re.compile(r"[*+?{(]|\\[1-9]")

_GREP = """
import json, re, sys
match = re.compile(sys.argv[1]).search
text = sys.stdin.buffer.read().decode("utf-8", "surrogatepass")
print(json.dumps([i for i, line in enumerate(text.split("\\n")) if match(line)]))
"""


class FilterError(ValueError):
    """The filter does not fit the output it was given."""


def check(spec: Any) -> str | None:
    """What is wrong with one filter as written, or None."""
    if not isinstance(spec, dict) or len(spec) != 1:
        return 'a filter is an object with one key, e.g. {"head": 20}'
    (name, value), = spec.items()
    if name not in NAMES:
        return f"unknown filter '{name}' (there are: {', '.join(NAMES)})"
    if name in ("head", "tail"):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_LINES:
            return f'"{name}" takes a number of lines, e.g. {{"{name}": 20}}'
    elif name == "count":
        if value is not True:
            return '"count" takes true: {"count": true}'
    elif not isinstance(value, str) or not value:
        return f'"{name}" takes a text'
    elif name == "json":
        if not refs.FULL_PATH.fullmatch(_dotted(value)):
            return f'"json" takes a path like "items[*].name", not {value!r}'
    elif len(value) > MAX_PATTERN:
        return f'"grep" takes a pattern of at most {MAX_PATTERN} characters'
    else:
        try:
            re.compile(value)
        except (re.error, OverflowError, RecursionError) as exc:
            return f'"grep": {value!r} is not a valid regular expression ({exc})'
    return None


def _dotted(path: str) -> str:
    return path if path.startswith(("[", ".")) else f".{path}"


async def apply(filters: tuple[dict[str, Any], ...], text: str, data: Any = None,
                missing: bool = False) -> tuple[str, Any]:
    """(text, parsed value or None) after every filter. `missing`: there should
    be a value and there is none, so the text must not pass for it."""
    for spec in filters:
        (name, value), = spec.items()
        if missing and name in ("json", "count"):
            raise FilterError(MISSING)
        missing = False  # what follows works on lines that were asked for
        if name == "json":
            data = refs.walk(parsed(text, data), _dotted(value))
            text = data if isinstance(data, str) else refs.dumps(data)
            continue
        if name == "count":
            value = parsed_or_none(text, data)
            data = len(value) if isinstance(value, list) else len(lines(text))
            text = str(data)
            continue
        kept = lines(text)
        if name == "head":
            kept = kept[:value]
        elif name == "tail":
            kept = kept[-value:]
        else:
            kept = await _grep(value, kept)
        text, data = "\n".join(kept), None
    return text, data


def lines(text: str) -> list[str]:
    """Split at newlines only (not at form feeds and the like, as
    str.splitlines does), without an empty last line."""
    kept = text.split("\n")
    if kept[-1] == "":
        kept.pop()
    return kept


MISSING = ("its structured content is missing (a hook may have changed the output), and its text "
           "is not read instead")


def parsed(text: str, data: Any = None) -> Any:
    if data is not None:
        return data
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        raise FilterError(f"the output is not JSON (it starts: {text[:40]!r})") from None


def parsed_or_none(text: str, data: Any = None) -> Any:
    if data is not None:
        return data
    if not text.lstrip().startswith("["):
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


async def _grep(pattern: str, kept: list[str]) -> list[str]:
    if not _CAN_BE_SLOW.search(pattern):
        match = re.compile(pattern).search
        return [line for line in kept if match(line)]
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", "-c", _GREP, pattern,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    try:
        async with asyncio.timeout(GREP_TIMEOUT_S):
            out, _ = await child.communicate("\n".join(kept).encode("utf-8", "surrogatepass"))
    except TimeoutError:
        raise FilterError(f"grep {pattern!r} took over {GREP_TIMEOUT_S:g} s: use a simpler "
                          "pattern") from None
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    if child.returncode != 0:
        raise FilterError(f"grep {pattern!r} could not be run")
    return [kept[i] for i in json.loads(out)]
