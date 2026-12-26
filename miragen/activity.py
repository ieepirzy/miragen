"""Action classes and phases for run activity (docs/design/run-activity.md §4-5).

Pure, table-driven and deterministic: no model, no I/O. `classify` names what
one step did; `phases` groups a classified stream into phases. The console
calls both when it reads a run's events; the event writers can stamp `class`
with the same function later (design note §9, slice 1), so both paths agree.

A bug here must never cost an event: anything unrecognised is `tool`, and an
unknown event type carries no class at all.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# Bumped whenever a rule changes, so a reader can tell which rules made a
# stored `class` (design note §4.1).
RULES_VERSION = 1

CLASSES = (
    "read", "search", "edit", "test", "shell", "coordinate",
    "ask", "message", "prompt", "turn_end", "tool",
)
PHASES = ("explore", "change", "verify", "coordinate", "blocked", "done")

_MCP_PREFIX = re.compile(r"^mcp__[^_].*?__")

_READ_TOOLS = {"read", "read_file", "readfile", "view", "open_file", "cat", "get_file",
               "read_text_file", "read_multiple_files", "webfetch", "web_fetch", "fetch"}
_SEARCH_TOOLS = {"glob", "grep", "search", "find", "web_search", "websearch", "search_files",
                 "list_directory", "list_dir", "ls", "duckduckgo_search", "memory_recall",
                 "store_search"}
_EDIT_TOOLS = {"edit", "write", "multiedit", "apply_patch", "write_file", "edit_file",
               "create_file", "str_replace", "notebookedit", "move_file", "delete_file"}
_SHELL_TOOLS = {"bash", "shell", "exec", "run", "run_command", "terminal", "execute",
                "local_shell", "container_exec"}
_ASK_TOOLS = {"ask_human", "ask_user", "askuserquestion", "request_approval"}
# Coordination: talking to other people and agents, or to the systems that
# hold shared work (MiraDesign, GitHub).
_COORDINATE_SERVERS = {"miradesign", "github"}
_COORDINATE_TOOLS = {"post", "claim", "handoff", "propose", "request_review", "blocker",
                     "update_work_item", "record_decision", "send_message", "schedule_wakeup",
                     "cancel_wakeup"}

_SHELL_READ = {"cat", "head", "tail", "less", "more", "bat", "wc", "stat", "file"}
_SHELL_SEARCH = {"rg", "grep", "egrep", "fgrep", "find", "fd", "ag", "ls", "tree", "locate"}
_SHELL_EDIT = {"tee", "touch", "mv", "cp", "rm", "mkdir", "patch"}
_SHELL_COORDINATE = {"gh"}
# A command that *starts* with one of these runs tests. Two-word entries match
# the first two words.
_TEST_RUNNERS = {
    "pytest", "py.test", "tox", "nox", "jest", "vitest", "mocha", "rspec", "phpunit",
    "ctest", "unittest",
    ("npm", "test"), ("npm", "t"), ("pnpm", "test"), ("yarn", "test"), ("bun", "test"),
    ("go", "test"), ("cargo", "test"), ("cargo", "nextest"), ("make", "test"),
    ("make", "check"), ("dotnet", "test"), ("mvn", "test"), ("gradle", "test"),
    ("npx", "vitest"), ("npx", "jest"),
}
# `uv run X` / `python -m X` are tests only when X is a test runner.
_WRAPPERS = {("uv", "run"), ("python", "-m"), ("python3", "-m"), ("poetry", "run"),
             ("pipenv", "run"), ("hatch", "run")}
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def bare_name(name: str) -> tuple[str | None, str]:
    """Split a gateway name into (server, tool): `mcp__github__merge_pr` →
    ('github', 'merge_pr'). Dotted names (`miradesign.post`) split the same way."""
    match = _MCP_PREFIX.match(name)
    if match:
        server = match.group(0)[len("mcp__"):-2]
        return server.lower(), name[match.end():]
    if "." in name:
        server, _, tool = name.partition(".")
        return server.lower(), tool
    return None, name


def _command_of(args: Any) -> str | None:
    """The shell command in a tool call's args (a JSON string or a dict), or None."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            # Truncated JSON (args are cut at 2 000 characters): pull the
            # command out by hand rather than give up.
            match = re.search(r'"(?:command|cmd|script)"\s*:\s*"((?:[^"\\]|\\.)*)', args)
            return match.group(1).encode().decode("unicode_escape", "ignore") if match else None
    if not isinstance(args, dict):
        return None
    for key in ("command", "cmd", "script", "input"):
        value = args.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return " ".join(value)
    return None


def _words(command: str) -> list[str]:
    """The first simple command's words, without leading env assignments or `cd x &&`."""
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        words = command.split()
    # Take the last segment of a leading `cd dir && …` / `a; b` chain only when
    # it starts with cd: `cd repo && pytest` is a test run.
    while words and words[0] == "cd":
        for i, w in enumerate(words):
            if w in ("&&", ";"):
                words = words[i + 1:]
                break
        else:
            return words
    while words and _ENV_ASSIGN.match(words[0]):
        words = words[1:]
    if words and words[0] in ("sudo", "time", "nice", "env", "timeout"):
        words = words[1:]
        if words and words[0][:1].isdigit():  # timeout 60 pytest
            words = words[1:]
    return words


def classify_command(command: str) -> str:
    """Class of a shell command: test, read, search, edit, coordinate or shell."""
    words = _words(command)
    if not words:
        return "shell"
    first = words[0].rsplit("/", 1)[-1]
    pair = (first, words[1]) if len(words) > 1 else None
    if pair in _WRAPPERS:
        inner = words[2:]
        if inner:
            return "test" if _is_test(inner) else classify_command(shlex.join(inner))
        return "shell"
    if _is_test(words):
        return "test"
    if first == "sed":
        return "edit" if any(w == "-i" or w.startswith("-i") for w in words[1:]) else "read"
    if first == "git":
        sub = words[1] if len(words) > 1 else ""
        if sub in ("diff", "log", "show", "status", "blame"):
            return "read"
        if sub in ("grep", "ls-files"):
            return "search"
        if sub in ("push",):
            return "coordinate"
        return "shell"
    if first in _SHELL_COORDINATE:
        return "coordinate"
    if first in _SHELL_READ:
        return "read"
    if first in _SHELL_SEARCH:
        return "search"
    if first in _SHELL_EDIT:
        return "edit"
    return "shell"


def _is_test(words: list[str]) -> bool:
    first = words[0].rsplit("/", 1)[-1]
    if first in _TEST_RUNNERS:
        return True
    pair = (first, words[1]) if len(words) > 1 else None
    return pair in _TEST_RUNNERS


def classify(name: str, args: Any = None) -> str:
    """The action class of one tool call. Never raises; unknown is `tool`."""
    try:
        server, tool = bare_name(name or "")
        key = tool.lower()
        if server in _COORDINATE_SERVERS:
            return "coordinate"
        if key in _ASK_TOOLS:
            return "ask"
        if key in _COORDINATE_TOOLS:
            return "coordinate"
        if key in _SHELL_TOOLS:
            command = _command_of(args)
            return classify_command(command) if command else "shell"
        if key in _EDIT_TOOLS:
            return "edit"
        if key in _READ_TOOLS:
            return "read"
        if key in _SEARCH_TOOLS:
            return "search"
        return "tool"
    except Exception:  # noqa: BLE001 — a classifier bug must not cost an event
        return "tool"


def classify_event(event: dict) -> str | None:
    """The class of a run event, or None for an event that is not a step."""
    kind = event.get("type")
    if kind in ("turn.completed", "turn.failed"):
        return "turn_end"
    if kind in ("intervention.requested", "approval.requested"):
        return "ask"
    if kind == "prompt":
        return "prompt"
    if kind in ("item.completed", "item.started"):
        item = event.get("item") or {}
        if item.get("type") == "agent_message":
            return "message"
        if item.get("type") == "tool_call":
            stored = event.get("class")
            if stored in CLASSES and event.get("class_v") == RULES_VERSION:
                return stored
            return classify(str(item.get("name") or ""), item.get("args"))
        return "tool"
    return None


_EVIDENCE = {
    "read": "explore", "search": "explore", "edit": "change", "test": "verify",
    "coordinate": "coordinate", "ask": "blocked", "turn_end": "done",
}
_IMMEDIATE = {"blocked", "done"}
_ANSWERS = {"intervention.answered", "intervention.superseded", "approval.decided"}


@dataclass
class Phase:
    phase: str
    first_seq: int
    last_seq: int
    steps: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"phase": self.phase, "first_seq": self.first_seq, "last_seq": self.last_seq,
                "steps": self.steps, "counts": dict(self.counts)}


def phases(events: Iterable[dict]) -> list[Phase]:
    """Group classified events into sticky phases (design note §5).

    Each event needs `seq` and `class` (as classify_event gives). A phase
    holds until two consecutive steps of another phase's evidence arrive;
    the switch then takes both steps, so the first one is not left behind
    in the phase it ended. Blocked and done switch at once, and the first
    evidence sets the first phase at once. Steps without evidence (shell,
    tool, message, prompt) join the current phase, or wait for the first
    one. When a blocked phase is answered, the phase before it resumes.
    """
    out: list[Phase] = []
    current: Phase | None = None
    pending: list[tuple[int, str]] = []  # evidence-free steps with no phase yet
    resume: str | None = None  # the phase to go back to after an answer
    # A possible switch: (phase, seq, class, the current phase's last_seq before it)
    candidate: tuple[str, int, str, int] | None = None

    def start(name: str, seq: int) -> Phase:
        phase = Phase(name, seq, seq)
        out.append(phase)
        return phase

    def add(phase: Phase, seq: int, cls: str) -> None:
        phase.last_seq = seq
        phase.steps += 1
        phase.counts[cls] = phase.counts.get(cls, 0) + 1

    def take_back(phase: Phase, cls: str, last_seq: int) -> None:
        phase.steps -= 1
        phase.counts[cls] -= 1
        if not phase.counts[cls]:
            del phase.counts[cls]
        phase.last_seq = last_seq

    def flush_into(phase: Phase) -> None:
        nonlocal pending
        for p_seq, p_cls in pending:
            add(phase, p_seq, p_cls)
        pending = []

    for event in events:
        seq = int(event.get("seq") or 0)
        if event.get("type") in _ANSWERS:
            if current is not None and current.phase == "blocked":
                current.last_seq = seq
                resume = next((p.phase for p in reversed(out[:-1])
                               if p.phase not in _IMMEDIATE), None)
                current = None
                candidate = None
            continue
        cls = event.get("class")
        if cls is None:
            continue
        evidence = _EVIDENCE.get(cls)
        if current is None:
            if evidence is None and resume is None:
                pending.append((seq, cls))
                continue
            name = evidence if evidence in _IMMEDIATE or resume is None else resume
            current = start(name, pending[0][0] if pending else seq)
            resume = None
            flush_into(current)
            if evidence is not None and evidence != current.phase:
                # Resumed, but this step already argues for another phase.
                candidate = (evidence, seq, cls, current.last_seq)
            add(current, seq, cls)
            continue
        if evidence is None or evidence == current.phase:
            candidate = None
            add(current, seq, cls)
            continue
        if evidence in _IMMEDIATE or current.phase in _IMMEDIATE:
            current = start(evidence, seq)
            candidate = None
            add(current, seq, cls)
            continue
        if candidate and candidate[0] == evidence:
            # Second consecutive step: switch, taking the first step along.
            _, c_seq, c_cls, before = candidate
            take_back(current, c_cls, before)
            if not current.steps:
                out.remove(current)
            current = start(evidence, c_seq)
            add(current, c_seq, c_cls)
            add(current, seq, cls)
            candidate = None
        else:
            candidate = (evidence, seq, cls, current.last_seq)
            add(current, seq, cls)
    if pending:
        # Steps with no phase evidence at all, or after the last one: they
        # still group somewhere.
        current = start(resume or "explore", pending[0][0])
        flush_into(current)
    return out


def annotate(events: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """Copy each event with its `class` filled in, and return the phases too."""
    classified = []
    for event in events:
        copy = dict(event)
        cls = classify_event(event)
        if cls is not None:
            copy["class"] = cls
            copy["class_v"] = RULES_VERSION
        classified.append(copy)
    return classified, [p.as_dict() for p in phases(classified)]
