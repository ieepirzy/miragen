"""The fixed set of output filters. Each is an object with one key:

    {"grep": "regex"}  keep the lines that match
    {"head": 20}       the first 20 lines
    {"tail": 20}       the last 20 lines
    {"json": "a.b[*].c"}  that value of a JSON output; if it is a list, the
                       filters after it take its items, not lines

They run in order, on each call's output by itself, and only if the call
succeeded. What is left is what the model sees and what `{{id}}` gives to
other nodes. A filter never changes whether a call succeeded: one that does
not fit is reported next to the whole output.

The lines of a JSON text are not its items: a list written on one line is one
line. Filters count them all the same, to look at, but nothing is passed on.

What is here works in the thread of `reading`, also while it waits for a child.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from typing import Any, Literal, NamedTuple

from graph_exec import refs
from graph_exec.reading import STEP, ended_by, spend, spend_json

NAMES = ("grep", "head", "tail", "json")
MAX_FILTERS = 6
MAX_PATTERN = 300
MAX_LINES = 100_000
GREP_TIMEOUT_S = 5.0
# Of what the graph may read. A child is about 20 ms of work before it has a line,
# and one that takes all its time holds a thread that others wait for.
GREP_COSTS = 200_000
GREP_TIMEOUT_COSTS = 6_500_000
GREP_MEMORY = 256 * 1024 * 1024  # bytes; the longest output takes about 100 MB

# What is missing of an output: nothing, its end, or some part of it.
Cut = Literal["", "end", "part"]

# Matching a pattern can take exponential time, and compiling one can take
# long too; neither can be interrupted from inside the process. So a pattern
# with any special character is only ever used in a child that can be killed.
# The child also ends by itself, in case nobody is left to kill it, and may not
# take all the memory there is (as far as the system can hold it to that).
_PLAIN = re.compile(r"[^\\.^$*+?{}\[\]|()]*")

_CHILD = """
import json, re, sys
try:
    import resource, signal
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, float(sys.argv[1]))
    resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]), int(sys.argv[2])))
except (ImportError, AttributeError, ValueError, OSError):
    pass
asked = json.loads(sys.stdin.buffer.read())
answers = []
for pattern in asked["patterns"]:
    try:
        match = re.compile(pattern).search
        answers.append([i for i, line in enumerate(asked["lines"]) if match(line)])
    except MemoryError:
        answers.append("it takes too much memory: use a simpler pattern")
    except Exception as exc:
        answers.append(str(exc) or type(exc).__name__)
print(json.dumps(answers))
"""


class FilterError(ValueError):
    """The filter does not fit the output it was given."""


def check(spec: Any) -> str | None:
    """What is wrong with one filter as written, or None. Whether a pattern is
    a valid one is for `wrong_patterns`."""
    if not isinstance(spec, dict) or len(spec) != 1:
        return 'a filter is an object with one key, e.g. {"head": 20}'
    (name, value), = spec.items()
    if name not in NAMES:
        return f"unknown filter '{name}' (there are: {', '.join(NAMES)})"
    if name in ("head", "tail"):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_LINES:
            return f'"{name}" takes a number of lines, e.g. {{"{name}": 20}}'
    elif not isinstance(value, str) or not value:
        return f'"{name}" takes a text'
    elif "{{" in value:
        return f'"{name}" cannot hold a reference' + (
            r" (for literal braces write \{\{)" if name == "grep" else "")
    elif name == "json":
        if not refs.FULL_PATH.fullmatch(_dotted(value)):
            return f'"json" takes a path like "items[*].name", not {value!r}'
    elif len(value) > MAX_PATTERN:
        return f'"grep" takes a pattern of at most {MAX_PATTERN} characters'
    elif "\0" in value or any("\ud800" <= char <= "\udfff" for char in value):
        return '"grep" takes a pattern without NUL or half characters'
    return None


def wrong_patterns(patterns: Iterable[str]) -> dict[str, str]:
    """The patterns that are not valid regular expressions, and why."""
    asked = [p for p in dict.fromkeys(patterns) if not _PLAIN.fullmatch(p)]
    if not asked:
        return {}
    try:
        answers = _ask_child(asked, [])
    except TimeoutError:
        return {asked[0]: "it, or one after it, takes too long to read"}
    except (FilterError, OSError):
        return {}  # not known here; the filter itself will say what is wrong
    return {pattern: answer for pattern, answer in zip(asked, answers, strict=True)
            if isinstance(answer, str)}


def whole(pattern: str) -> str:
    return rf"\A(?:{pattern})\Z"


def fit(patterns: Sequence[str], texts: Sequence[str]) -> list[str]:
    """The texts that match one of `patterns` from start to end. TimeoutError
    or FilterError if that could not be found out."""
    plain = {pattern for pattern in patterns if _PLAIN.fullmatch(pattern)}
    found = {i for i, text in enumerate(texts) if text in plain}
    if len(found) < len(texts) and (asked := [whole(one) for one in patterns if one not in plain]):
        for answer in _ask_child(asked, list(texts)):
            if isinstance(answer, str):
                raise FilterError(answer)
            found.update(answer)
    return [text for i, text in enumerate(texts) if i in found]


def _dotted(path: str) -> str:
    return path if path.startswith(("[", ".")) else f".{path}"


# What the last filter counted: "lines", or the lines of a JSON "list" or
# "object" (they are not its items), or those of a cut text that has the "start"
# of one, or "" for anything else.
Counted = Literal["", "lines", "list", "object", "start"]


class Output(NamedTuple):
    text: str
    data: Any = None  # the value, if there is one
    cut: Cut = ""
    counted: Counted = ""


def apply(filters: tuple[dict[str, Any], ...], text: str, data: Any = None, *,
          missing: bool = False, cut: Cut = "") -> Output:
    """What is left after every filter. `missing`: there should be a value and
    there is none, so the text must not pass for it."""
    picked = False  # `data` is what a json filter gave
    counted: Counted = ""
    for spec in filters:
        (name, value), = spec.items()
        if name == "json":
            if missing:
                raise FilterError(MISSING)
            if data is None and cut:
                raise FilterError("the output was too long and part of it is missing, so it "
                                  "cannot be read as JSON")
            if counted in ("list", "object"):
                first = "the path of what you need" if counted == "object" and value[0] == "[" else refs.dumps(spec)
                raise FilterError("the output is JSON, and the filters before this one counted its "
                                  f"lines, not its items: put {first} first")
            data = refs.walk(parsed("" if picked else text, data), _dotted(value))
            picked, counted = True, ""
            cut = "" if cut == "end" else cut  # the value was whole beside the cut text
            continue
        if picked and isinstance(data, list):
            if name == "grep":
                data = [data[i] for i in _grep(value, [
                    item if isinstance(item, str) else refs.dumps(item) for item in data])]
            else:
                data = data[:value] if name == "head" else data[-value:]
            continue
        if picked:
            text = _written(data)
        counted = counted or _kind(text, cut) or "lines"
        kept = lines(text)
        if name == "head":
            if cut == "end" and text.count("\n") >= value:
                cut = ""  # these lines are all there
            kept = kept[:value]
        elif name == "tail":
            if cut:
                raise FilterError("the output was too long and part of it is missing, so its "
                                  "last lines cannot be picked")
            kept = kept[-value:]
        else:
            kept = [kept[i] for i in _grep(value, kept)]
        text, data, picked = "\n".join(kept), None, False
    return Output(_written(data) if picked else text, data, cut, counted)


def _kind(text: str, cut: Cut) -> Counted:
    """Whether the whole text is a JSON list or object, or, if a part of it is
    missing, starts like one."""
    kinds: dict[str, Counted] = {"[": "list", "{": "object"}
    kind = kinds.get(text.lstrip()[:1], "")
    if kind and cut:
        return "start"
    if kind:
        try:
            _loads(text)
        except (ValueError, RecursionError):
            return ""
    return kind


def _loads(text: str) -> Any:
    spend_json(text)
    return json.loads(text)


def _written(value: Any) -> str:
    """A value as an output. One that holds nothing is an empty output, so that
    it cannot be used as if it were a name ("null", "[]")."""
    if value is None or value == [] or value == {}:
        return ""
    return value if isinstance(value, str) else refs.dumps(value)


def lines(text: str) -> list[str]:
    """Split at newlines only (not at form feeds and the like, as
    str.splitlines does), without an empty last line."""
    spend(0, len(text))
    kept = text.split("\n")
    if kept[-1] == "":
        kept.pop()
    spend(len(kept))
    return kept


MISSING = ("its structured content is missing (a hook may have changed the output), and its text "
           "is not read instead")


def parsed(text: str, data: Any = None) -> Any:
    if data is not None:
        return data
    try:
        return _loads(text)
    except (ValueError, RecursionError):
        raise FilterError(f"the output is not JSON (it starts: {text[:40]!r})") from None


_NOTHING = re.compile(r"(?:null|\[\s*\]|\{\s*\})?")


def nothing(text: str) -> bool:
    """Whether a whole output says that there is nothing. It must not be used
    as a name."""
    # Not `\s*` at both ends of the pattern: a million blank lines would take
    # an hour.
    spend(0, len(text))
    return _NOTHING.fullmatch(text.strip()) is not None


def items(text: str, data: Any = None) -> tuple[list[Any], bool]:
    """What `each` goes over, and whether that is lines: the items of a list, an
    object as one item, else the lines that are not blank."""
    if data is None and nothing(text):
        return [], False
    if data is None and text.lstrip()[:1] in ("[", "{"):
        try:
            data = _loads(text)
        except (ValueError, RecursionError):
            data = None
    if isinstance(data, list):
        return data, False
    if isinstance(data, dict):
        return [data] if data else [], False
    return lines_of(text), True


def lines_of(text: str) -> list[Any]:
    return [line for line in lines(text) if line.strip()]


def _grep(pattern: str, kept: list[str]) -> list[int]:
    """Which of `kept` match."""
    spend(len(kept), chars := sum(map(len, kept)))
    if _PLAIN.fullmatch(pattern):
        spend(0, chars * (len(pattern) // 25))  # lines can be nearly like a long one, everywhere
        return [i for i, line in enumerate(kept) if pattern in line]
    try:
        answer, = _ask_child([pattern], kept)
    except TimeoutError:
        spend(GREP_TIMEOUT_COSTS)
        raise FilterError(f"grep {pattern!r} took over {GREP_TIMEOUT_S:g} s: use a simpler "
                          "pattern") from None
    if isinstance(answer, str):
        raise FilterError(f"grep {pattern!r}: {answer}")
    return answer


def _ask_child(patterns: list[str], among: list[str]) -> list[str | list[int]]:
    """For each pattern, which lines match, or what is wrong with it."""
    asked = json.dumps({"patterns": patterns, "lines": among}).encode()
    spend(GREP_COSTS + STEP * len(among), len(asked))
    with subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _CHILD, str(GREP_TIMEOUT_S + 1), str(GREP_MEMORY)], env={},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child, \
            ended_by(child.kill):
        try:
            out, _ = child.communicate(asked, timeout=GREP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise TimeoutError from None
        finally:
            child.kill()
    if child.returncode != 0:
        raise FilterError("grep could not be run")
    return json.loads(out)
