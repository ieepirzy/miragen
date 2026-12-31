"""A session's log: everything that happened, one JSON line per event.

Append-only and complete. What the model is sent (the view), what plugins
remember and which calls are still open are all read back from it, so a
session survives a restart and is one folder to move. The folder:

    log-0001.jsonl   the log; a rotation starts log-0002 and keeps this one
    log-0001.changed is there once something else was found to have changed it
    lock             locked while something works on the session
    files/           full texts of results that were cut or changed
    plugins/<name>/  what a plugin keeps in files
    work/            where the agent's commands run
    home/            their HOME

Lines are {"n": number, "at": unix seconds, "k": kind, ...}:

    open     format; after a rotation, what the session keeps
    owner    a process works on the session from here on: its start number, and
             the how manieth owner it is (generation)
    closed   reserved (#177): the session has moved away, no turn may follow
    setup    system text, tools, plugins with their versions
    turn     a message arrived: its text, run id, MiraRun's ids when it gave some
    entry    one item of the conversation: role, text, ... It joins the view
             unless "joins" is false
    asked    a call, before any hook or gate has seen it
    started  it is about to run, with the arguments it runs with
    left     it did not end when it was told to; the turn goes on without it
    ended    its outcome; then its hooks, and the result follows as an entry
    hook     a hook's answer, and its new state
    heard    a hook has now heard, late, what the line `of` ended
    state    a tool changed its plugin's state
    view     the ids of the entries the next request holds
    failed   a plugin failed
    end      how the turn ended
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miragen.harness.native.api import Entry, ToolCall

FORMAT = 1
TURN = ""  # where a call id would be, for what concerns the whole turn
DEPTH_MAX = 100  # levels of nesting in the arguments of a call
_LINE_DEPTH_MAX = DEPTH_MAX + 28  # and in a line that holds them
FILE_MAX_BYTES = 8_000_000  # of one saved text
FILES_MAX_BYTES = 256_000_000  # of all the saved texts of a session
LAST_WORDS = ("tool.finished", "turn.finished")  # events a hook hears at least once
# How a turn can end, in the harness's own words. A hook's `stop` needs another one.
REASONS = frozenset({
    "answer", "budget", "cancelled", "closed", "context_full", "cut_off", "error", "hook_failed",
    "in_use", "interrupted", "log_changed", "log_format", "log_full", "log_unwritable",
    "max_steps", "model_error", "no_answer", "no_tools", "no_usage", "not_accepted", "plugin_failed",
    "refused", "taken_over", "turn_timeout", "timeout", "usage_limit"})


class Stopped(Exception):
    """The turn ends without an answer, for a reason in one word."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def dumps(value: Any, depth: int = _LINE_DEPTH_MAX) -> str:
    """As JSON that can be read back. Raises TypeError or ValueError when it is none,
    also for NaN and for what is nested deeper: each reader has a limit there."""
    level = [value]
    for _ in range(depth):
        level = [inner for outer in level for inner in (
            outer.values() if isinstance(outer, dict) else
            outer if isinstance(outer, (list, tuple)) else ())]
        if not level:
            break
    else:
        raise ValueError(f"it is nested deeper than {depth} levels")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def log_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("log-[0-9]*.jsonl"))


def number(path: Path) -> int:
    """How many conversations the session has had, up to this log's."""
    return int(path.stem.rpartition("-")[2])


@dataclass
class Owed:
    """How something ended, for the hooks that failed to answer to it."""

    event: str
    about: dict[str, Any]  # the event's fields
    hooks: set[str]


class Story:
    """What the lines of a log, read so far, add up to."""

    def __init__(self) -> None:
        self.n = 0
        self.generation = 0
        self.start = 0  # the owner's
        self.closed = False
        self.turns = 0
        self.running = False  # a turn has begun and not ended
        self.usage: list[dict[str, Any]] = []  # of the requests of the last turn
        self.last_text = ""  # what the model said last, in that turn
        self.run_id: str | None = None
        self.mirarun: dict[str, str] | None = None  # MiraRun's ids, as last given
        self.entries: dict[int, Entry] = {}
        self.raws: dict[int, tuple[Any, str]] = {}
        self.view: list[int] = []
        # The view before an edit no request has gone through with yet, and
        # what joined since: what to go back to if the provider refuses it.
        self.before_edit: list[int] | None = None
        # Some providers number their calls anew in every reply. A call that would
        # share its id with an earlier one has its own here -> the provider's.
        self.given: dict[str, str] = {}
        self.ids: set[str] = set()
        self.states: dict[str, tuple[int, Any]] = {}  # name -> version, session state
        self.setup: dict[str, Any] | None = None
        self.open: dict[str, dict[str, Any]] = {}  # call id -> its lines so far, as one
        # Which hooks have answered the end of a call (by its id) or of the turn
        # (TURN), and which failed to. Those are owed it, by the line that ended it.
        self.heard: dict[str, set[str]] = {}
        self.unheard: dict[str, set[str]] = {}
        self.owed: dict[int, Owed] = {}
        self.context_tokens = 0  # of the last request and its reply

    def apply(self, r: dict[str, Any]) -> None:
        self.n = r["n"]
        kind = r["k"]
        if kind == "open":
            if r["format"] != FORMAT:
                raise Stopped("log_format", f"this session's log has format {r['format']}; this "
                                            f"miragen reads {FORMAT}")
            self.mirarun = r.get("mirarun")
        elif kind == "owner":
            self.generation, self.start, self.closed = r["generation"], r["start"], False
        elif kind == "closed":
            self.closed = True
        elif kind == "setup":
            self.setup = r
        elif kind == "turn":
            self.turns += 1
            self.running, self.usage, self.last_text = True, [], ""
            self.run_id = r.get("run_id")
            self.mirarun = r.get("mirarun") or self.mirarun
        elif kind == "entry":
            self._entry(r)
        elif kind in ("asked", "started", "left", "ended"):
            self.open[r["id"]] = self.open.get(r["id"], {"run_id": self.run_id}) | r
        elif kind in ("hook", "state", "failed"):
            if "value" in r:
                self.states[r["state"]] = (r["version"], r["value"])
            if r.get("event") in LAST_WORDS and "of" not in r:
                (self.unheard if kind == "failed" else self.heard).setdefault(
                    r.get("call", TURN), set()).add(r["hook"])
        elif kind == "heard":
            self.owed[r["of"]].hooks.discard(r["hook"])
            if not self.owed[r["of"]].hooks:
                del self.owed[r["of"]]
        elif kind == "end":
            self.running = False
            self._settle(TURN, "turn.finished", {
                "run_id": self.run_id, "text": self.last_text, "reason": r["reason"],
                "spent_tokens": r["spent_tokens"]})
        elif kind == "view":
            if r["by"] == "undo":
                self.before_edit = None
            elif self.before_edit is None:
                self.before_edit = self.view
            self.view = list(r["ids"])

    def _settle(self, key: str, event: str, about: dict[str, Any]) -> None:
        """A call, or the turn, has its ending; a hook may still have to hear it."""
        self.heard.pop(key, None)
        if hooks := self.unheard.pop(key, None):
            self.owed[self.n] = Owed(event, about, hooks)

    def _entry(self, r: dict[str, Any]) -> None:
        calls = tuple(ToolCall(id=c["id"], name=c["name"], args=c.get("args"),
                               written=c.get("written", ""))
                      for c in r.get("calls", ()))
        self.entries[self.n] = Entry(
            id=self.n, role=r["role"], text=r["text"], calls=calls, call_id=r.get("call_id", ""),
            tool=r.get("tool", ""), ok=r.get("ok", True), source=r.get("source", ""))
        self.ids.update(c.id for c in calls)
        self.given.update((c["id"], c["given"]) for c in r.get("calls", ()) if "given" in c)
        if r.get("raw") is not None:
            self.raws[self.n] = (r["raw"], r["raw_kind"])
        if usage := r.get("usage"):
            self.usage.append(usage)
            if usage.get("input_tokens"):
                self.context_tokens = usage["input_tokens"] + (usage.get("output_tokens") or 0)
        if r["role"] == "assistant" and "replaces" not in r:
            self.last_text = r["text"] or self.last_text
        if r["role"] == "tool" and "replaces" not in r:
            was = self.open.pop(r["call_id"], {})
            self._settle(r["call_id"], "tool.finished", {
                "run_id": was.get("run_id"), "call_id": r["call_id"], "tool": r["tool"],
                "args": was.get("args"), "outcome": was.get("outcome"),
                "text": "This call ended in an earlier turn.", "file": ""})
        if not r.get("joins", True):  # a `view` line may name it
            return
        self.view.append(self.n)
        if r["role"] == "assistant":
            self.before_edit = None  # the provider took the view as it was
        if self.before_edit is not None:
            self.before_edit = [*self.before_edit, self.n]


def lines(data: bytes, name: str) -> list[dict[str, Any]]:
    """The whole lines of a log. Half a line at the end, from a process that
    died while it wrote, is left out: nothing it says took effect."""
    out = []
    for expected, line in enumerate(data[:data.rfind(b"\n") + 1].splitlines(), 1):
        try:
            record = json.loads(line)
            if record["n"] != expected or not isinstance(record["k"], str):
                raise ValueError("it is out of place")
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise _changed(f"line {expected} of {name} cannot be read ({exc!r})") from None
        out.append(record)
    return out


def read(path: Path) -> Story:
    """A log read back. Takes no lock and changes nothing."""
    story = Story()
    for record in lines(path.read_bytes(), path.name):
        _apply(story, record)
    return story


def _apply(story: Story, record: dict[str, Any]) -> None:
    try:
        story.apply(record)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _changed(f"line {record['n']} does not fit ({exc!r})") from exc


def _changed(what: str) -> Stopped:
    return Stopped("log_changed", f"the session's log was changed by something else: {what}. "
                                  "Rotate the session to start a new conversation; the old log is "
                                  "kept")


class Log(Story):
    """One session, held by this process for as long as this is open."""

    def __init__(self, folder: Path, start: int, *, digest: str | None = None,
                 files_max: int = FILES_MAX_BYTES):
        """`start`: the number of this process (next_start). `digest`: what
        `close` returned the last time, if it had the session before."""
        super().__init__()
        self.folder, self._files_max = folder, files_max
        self._usable = True  # not after `close`, nor with a line that cannot be taken back
        self._known = True  # what is in the file
        # Deleting a session, also by another process, removes the whole folder.
        # A log that is empty or gone in a folder that is there was changed.
        self._new = not folder.exists()
        for part in ("files", "plugins"):
            (folder / part).mkdir(parents=True, exist_ok=True, mode=0o700)
        self._held = contextlib.ExitStack()
        self._held.enter_context(locked(folder))
        try:
            self._read(start, digest)
        except Stopped as exc:
            self._held.close()
            if exc.reason == "log_changed":
                self._mark.touch()
            raise
        except BaseException:
            self._held.close()
            raise

    @property
    def _mark(self) -> Path:
        return self.path.with_suffix(".changed")

    def _read(self, start: int, digest: str | None) -> None:
        files = log_files(self.folder)
        self.path = files[-1] if files else self.folder / "log-0001.jsonl"
        self._fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        self._held.callback(os.close, self._fd)
        data = self.path.read_bytes()
        for record in lines(data, self.path.name):
            _apply(self, record)
        _may_work(self, start)
        if self._mark.exists():
            raise _changed("found in an earlier turn")
        self.size = data.rfind(b"\n") + 1
        self._hash = hashlib.sha256(data[:self.size])
        if digest is not None and not self._new and self._hash.hexdigest() != digest:
            raise _changed("it is not as it was after the last turn")
        if self.size != len(data):
            os.ftruncate(self._fd, self.size)
        self.saved = sum(p.stat().st_size for p in (self.folder / "files").glob(f"{self.stem}-*"))
        if not self.n:
            self.append("open", format=FORMAT)
        if self.start != start:
            self.append("owner", generation=self.generation + 1, start=start)

    def append(self, kind: str, **fields: Any) -> int:
        """Write one line; what it means takes effect with it."""
        if not self._usable:
            raise Stopped("log_unwritable", "the session's log is not open for writing any more")
        here = os.fstat(self._fd)
        try:
            there = os.stat(self.path, follow_symlinks=False)
        except OSError:
            there = None
        if there is None or (there.st_ino, there.st_size) != (here.st_ino, self.size):
            try:
                self._mark.touch()
            except FileNotFoundError:
                raise Stopped("log_changed", "the session was deleted while a turn was running. "
                                             "The next message starts a new one") from None
            raise _changed("while a turn was running")
        line = (dumps({"n": self.n + 1, "at": round(time.time(), 3), "k": kind, **{
            k: v for k, v in fields.items() if v is not None or k == "value"}}) + "\n").encode(
                errors="replace")  # half a surrogate pair has no bytes
        try:
            rest = memoryview(line)
            while rest:
                rest = rest[os.write(self._fd, rest):]
            if kind in ("started", "owner", "closed"):  # must not be forgotten
                os.fdatasync(self._fd)
        except BaseException as exc:
            self._take_back()
            if isinstance(exc, OSError):  # a full disk, say
                raise Stopped("log_unwritable", "the session's log cannot be written: "
                                                f"{exc.strerror}") from exc
            raise
        self.size += len(line)
        self._hash.update(line)
        self.apply(json.loads(line))
        return self.n

    def _take_back(self) -> None:
        """Cut off what was written of a line. If that fails too, nothing more is
        written: the next one to open the log cuts it off, or finds a whole line."""
        try:
            os.ftruncate(self._fd, self.size)
        except OSError:
            self._usable, self._known = False, False

    @property
    def stem(self) -> str:
        return self.path.stem.removeprefix("log-")

    def name_for(self, line: int) -> str:
        """What the saved texts of this line are called. A power loss can take lines
        and leave the files that they named, so not like one that is there."""
        name = f"{self.stem}-{line:05d}"
        while any(os.path.lexists(self.folder / "files" / f"{name}{end}")
                  for end in (".txt", ".original.txt")):
            name += "~"
        return name

    def save(self, name: str, text: str) -> bool:
        """A text beside the log, in files/. False: only its start is there, because
        it, or all of them together, would be too large. The file says so too."""
        data = text.encode(errors="replace")
        room = max(0, min(FILE_MAX_BYTES, self._files_max - self.saved))
        if whole := len(data) <= room:
            kept = data
        else:
            kept = data[:room] + f"\n[cut: {len(data) - room:,} more bytes are not kept]\n".encode()
        try:
            with os.fdopen(os.open(self.folder / "files" / name, os.O_WRONLY | os.O_CREAT
                                   | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as file:
                file.write(kept)
        except OSError as exc:
            raise Stopped("log_unwritable", f"a result cannot be saved: {exc.strerror}") from exc
        self.saved += len(kept)
        return whole

    def close(self) -> str | None:
        """The digest of the log, for the next time. None: what is in it is not known."""
        self._usable = False
        self._held.close()
        return self._hash.hexdigest() if self._known else None

    def entry(self, role: str, text: str, *, calls: tuple[ToolCall, ...] = (), **fields: Any) -> int:
        if calls:
            fields["calls"] = logged = []
            used = set(self.ids)
            for at, c in enumerate(calls):
                known = {"id": c.id.encode(errors="replace").decode()}  # as `append` writes it
                if known["id"] in used and "replaces" not in fields:
                    fresh = f"{known['id']}~{self.n + 1}.{at}"
                    while fresh in used:  # a model can write such an id itself
                        fresh += "~"
                    known = {"id": fresh, "given": c.id}
                used.add(known["id"])
                logged.append({**known, "name": c.name, **(
                    {"args": c.args} if c.args is not None else {"written": c.written})})
        return self.append("entry", role=role, text=text, **fields)

    def edited(self, original: int, text: str, by: str) -> int:
        """Another version of an entry, as an entry of its own. Without the
        provider's own form of it, which still says what was changed."""
        old = self.entries[original]
        fields: dict[str, Any] = {"source": old.source or None}
        if old.role == "tool":
            fields |= {"call_id": old.call_id, "tool": old.tool, "ok": old.ok}
        return self.entry(old.role, text, calls=old.calls, replaces=original, by=by, joins=False,
                          **fields)


@contextlib.contextmanager
def locked(folder: Path) -> Iterator[None]:
    """Nobody else works on the session, on this machine."""
    fd = os.open(folder / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stopped("in_use", "another process is working on this session") from None
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)  # a process that was forked meanwhile has it open too
        os.close(fd)


# ── from outside a turn ──────────────────────────────────────────────────────

def next_start(home: Path) -> int:
    """A number for this process, higher than that of any that started before it
    on this volume. Of two processes, as in a rolling restart, the one that
    started last has the sessions. It is not below the clock, so that it is
    also right after the file was lost."""
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(home / "starts", os.O_RDWR | os.O_CREAT, 0o600), "r+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        last = file.read().strip()
        number = max(int(last) + 1 if last.isdecimal() else 0, int(time.time()))
        file.seek(0)
        file.write(f"{number}\n")
        file.truncate()
        file.flush()
        os.fsync(file.fileno())
    return number


def _may_work(story: Story, start: int) -> None:
    if story.closed:
        raise Stopped("closed", "this session has moved away; it takes no messages here")
    if story.start > start:
        raise Stopped("taken_over", "a process that started later works on this session now "
                                    f"(generation {story.generation})")


def rotate(folder: Path, start: int) -> int:
    """Start a new, empty conversation, with empty plugin states; returns its
    number. The old log stays. Also the way on from a log that was changed."""
    with locked(folder):
        old = log_files(folder)[-1]
        generation, mirarun = 0, None
        try:
            story = read(old)
        except Stopped:  # it cannot be read, which is why it is rotated
            pass
        else:
            _may_work(story, start)
            generation, mirarun = story.generation, story.mirarun
        fresh = folder / f"log-{number(old) + 1:04d}.jsonl"
        now = round(time.time(), 3)
        # Written under another name: half a log would be taken for the new one.
        half = folder / "log.new"
        half.unlink(missing_ok=True)
        with os.fdopen(os.open(half, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            file.write(dumps({"n": 1, "at": now, "k": "open", "format": FORMAT,
                              **({"mirarun": mirarun} if mirarun else {})}) + "\n")
            file.write(dumps({"n": 2, "at": now, "k": "owner", "generation": generation + 1,
                              "start": start}) + "\n")
            file.flush()
            os.fsync(file.fileno())
        half.rename(fresh)
        return number(fresh)
