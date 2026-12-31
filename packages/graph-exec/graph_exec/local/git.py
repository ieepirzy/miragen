"""The parts of git that only read.

A repository's own settings can name programs that git then starts: filters, a
file-system monitor, gpg, hooks. So git never sees them. For each call it gets
a private folder as its GIT_DIR, with settings written here and copies of what
says where the branches are; from the repository itself it reads the objects
and the files. Nothing is written or locked there, whatever git decides to do.

What git still reads can lead it somewhere else: names in an index, a list of
packs, a folder that is swapped for a link while it runs. So where Linux has
Landlock it can open nothing but this repository (see confine.py).

What the model writes goes by lists: git has flags that write a file
(`--output`) or start a program (`--ext-diff`), and those are not on them.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from graph_exec.local import confine, procs
from graph_exec.local.files import in_thread
from graph_exec.local.paths import Paths, Place, Refused, Wrong, below, open_in, open_place, real
from graph_exec.protocol import ToolResult

SCHEMA = {"type": "object", "required": ["args"], "properties": {
    "args": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"}}}

# Whoever made the repository says how much there is of everything. So all of it
# has an end, and what goes through it one by one looks at `stop` each time.
MAX_REFS = 100_000
MAX_POINTERS = 3_000  # folders for branches that point to another; HEAD of a remote takes three
MAX_OBJECT_FILES = 500_000  # `git gc` leaves a handful
MAX_ENTRIES = 1_000_000  # of one folder
MAX_ALTERNATES = 100
MAX_INDEX = 100_000_000  # bytes; 500,000 files take about 70 MB
MAX_LINE = 65_536  # bytes, that are looked at
MAX_FILE = 32_000_000  # bytes, of what can be long: packed-refs, a log, a list of ignored files
MAX_SMALL = 1_000_000  # bytes, of any other file of the repository's
MAX_NAMES = 100_000_000  # bytes, of all names in the index, with 50 more for each
MAX_SUBMODULES = 10_000
MAX_ONE_BY_ONE = 100  # refused files that no pattern of git's fits
MEMORY = 1_000_000_000  # bytes, for one git. What is long is read in pieces, or this process needs as much.

_ANY = r"[^\0\n]{1,500}"
# Not \\1: with it git's search can need any amount of memory, and what it has no
# memory for it takes for a commit that does not match.
_PATTERN = rf"(?!.*\\[1-9]){_ANY}"
# What git can put in place of a %. Not %G, which runs gpg, nor %(...), and no
# column a thousand wide.
_PLACE = "|".join((
    r"[%nHhTtPpdDSsfbBNem]", r"x[0-9A-Fa-f]{2}", r"[ac][nNeElLdDrtiIsh]",
    r"C(?:red|green|blue|reset|\([a-z ,]{1,30}\))", r"w\(\d{0,3}(?:,\d{0,3}){0,2}\)",
    r"(?:<|>|>>|><)\|?\(\d{1,3}(?:,[lmr]?trunc)?\)"))
_FORMAT = (r"oneline|short|medium|full|fuller|reference|raw|"
           rf"(?=.*%)(?:t?format:)?(?:[^%\0]|%[+\- ]?(?:{_PLACE})){{1,500}}")
_DATE = (r"(?:default|relative|local|iso|iso8601|iso-strict|iso8601-strict|rfc|rfc2822|short|raw|human|unix)"
         r"(?:-local)?|format(?:-local)?:(?:[^%\0\n]|%[A-Za-z%]){1,60}")
_CHANGES = {
    "--stat": None, "--numstat": None, "--shortstat": None, "--summary": None, "--name-only": None,
    "--name-status": None, "--no-renames": None, "-M": None, "--find-renames": None, "-w": None,
    "--ignore-all-space": None, "-b": None, "--ignore-space-change": None, "--word-diff": None,
    "-p": None, "-u": None, "--patch": None, "-U": r"\d{1,4}", "--unified": r"\d{1,4}",
    "--diff-filter": r"[ACDMRTUXBacdmrtuxb*]{1,12}",
}
_COMMITS = {
    "--oneline": None, "--format": _FORMAT, "--pretty": _FORMAT, "--date": _DATE,
    "--abbrev-commit": None, "--decorate": None, "--no-decorate": None,
}
_NOT_IN_LOG = ("-p", "-u", "--patch", "-U", "--unified", "--word-diff")


@dataclass(frozen=True)
class Command:
    # flag -> the pattern of its value; None: it takes none
    flags: Mapping[str, str | None]
    revisions: bool = True
    # Before "--" are paths, not revisions.
    bare_paths: bool = False
    # It prints what is in files, so refused files have to be left out.
    contents: bool = False
    # Flags that say which files are looked at.
    selects: frozenset[str] = frozenset()
    index: bool = False
    fixed: tuple[str, ...] = ()


COMMANDS = {
    "log": Command({
        **{flag: value for flag, value in _CHANGES.items() if flag not in _NOT_IN_LOG}, **_COMMITS,
        "-n": r"\d{1,6}", "--max-count": r"\d{1,6}", "--skip": r"\d{1,6}", "--since": _ANY,
        "--after": _ANY, "--until": _ANY, "--before": _ANY, "--author": _PATTERN,
        "--committer": _PATTERN, "--grep": _PATTERN, "-i": None, "--all": None, "--branches": None, "--tags": None,
        "--remotes": None, "--merges": None, "--no-merges": None, "--first-parent": None,
        "--reverse": None, "--graph": None, "--topo-order": None, "--date-order": None,
        "--follow": None,
    }),
    # --sparse: the commit is shown too if all its files are left out.
    "show": Command({**_CHANGES, **_COMMITS, "-s": None, "--no-patch": None}, contents=True,
                    fixed=("--sparse",)),
    # A submodule has settings of its own, and to look for changes in it git
    # would start another git there.
    "diff": Command({**_CHANGES, "--cached": None, "--staged": None, "--merge-base": None},
                    contents=True, selects=frozenset({"--cached", "--staged", "--merge-base"}),
                    index=True, fixed=("--ignore-submodules=dirty",)),
    "blame": Command({"-L": r"\d{1,9}(?:,[+-]?\d{1,9})?", "-w": None, "-s": None, "-e": None,
                      "--date": _DATE}, index=True),
    "status": Command({"-s": None, "--short": None, "-b": None, "--branch": None,
                       "--porcelain": None, "-u": "no|normal|all",
                       "--untracked-files": "no|normal|all"},
                      revisions=False, bare_paths=True, index=True, fixed=("--ignore-submodules=dirty",)),
    "ls-files": Command({"-o": None, "--others": None, "-m": None, "--modified": None, "-d": None,
                         "--deleted": None, "-c": None, "--cached": None,
                         "--exclude-standard": None}, revisions=False, bare_paths=True, index=True),
    # Never with a name: that would make a branch.
    "branch": Command({"--list": None, "-a": None, "--all": None, "-r": None, "--remotes": None,
                       "-v": None, "-vv": None, "--show-current": None,
                       "--sort": r"-?(?:refname|version:refname|v:refname|committerdate|authordate|creatordate)"},
                      revisions=False),
}
_DASHES = 'Put paths after "--"'
_REVISION = re.compile(r"\^?[A-Za-z0-9_@][A-Za-z0-9_./@{}^~+-]{0,1050}")
# git's own words can quote any file it stumbled over. These are ours.
_SAYS = (
    (r"has only (\d+) lines?", "the file has only {} lines"),
    (r"does not exist in|exists on disk, but not in", "there is no such file there"),
    (r"no such path", "there is no such file there, or this repository lacks its contents"),  # git blame does not tell
    (r"no merge base", "these commits have no common ancestor"),
    (r"--follow requires", "--follow takes exactly one path"),
    (r"does not have any commits yet", "there are no commits yet"),
    (r"-L invalid", "-L counts lines from 1"),
    (r"(?m)^fatal: (?:command line|header), ", "a pattern in it is no regular expression that git takes"),
    (r"(?m)^usage: |cannot be used together", "these arguments do not go together, or one is missing"),
    (r"unable to read|[Cc]ould not read|[Cc]annot read blob|bad object|missing (?:blob|tree|commit|object)",
     "objects of this repository are missing (is it a partial clone?) or damaged"),
    (r"[Oo]ut of memory|mmap failed|Cannot allocate memory|memory exhausted",
     "that takes more memory than this server gives it"),
    (r"Landlock: ", "it could not be kept to this repository, so it was not started"),
    (r"Permission denied", "it needs something that cannot be read, or that lies outside this repository"),
)
# In what `ls-files -s -z` says, "mode id stage\tpath\0" for each file: a part of a
# path that cannot be in an index (none, ".", ".." or ".git"), and a submodule. Both
# begin with what is rare, or a long list takes a second. A tab can be in a name, too.
_ODD_PART = re.compile(rb"[\t/](?:(?<=/)|(?<=[0-9a-f]{8} \d\t))(?:\.{0,2}|\.[gG][iI][tT])[/\0]")
_SUBMODULE = re.compile(rb"\x00160000 [0-9a-f]+ \d\t([^\0]*)")


@dataclass
class Asked:
    """The arguments, sorted."""

    flags: list[str] = field(default_factory=list)
    revisions: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    dashes: bool = False  # it says itself where the paths begin


def sort_args(name: str, args: Sequence[str]) -> Asked:
    if (command := COMMANDS.get(name)) is None:
        raise Refused(f"git {name} is not available here; there is: {', '.join(COMMANDS)}")
    asked = Asked()
    rest = list(args)
    while rest:
        arg = rest.pop(0)
        if arg == "--":
            asked.paths += rest
            asked.dashes = True
            break
        if arg.startswith("-") and arg != "-":
            asked.flags += _flag(name, command, arg, rest)
        elif command.bare_paths:
            asked.paths.append(arg)
        elif not command.revisions:
            raise Refused(f"git {name} takes only flags here, not {arg!r}")
        else:
            asked.revisions.append(arg)
    if name == "blame" and not asked.paths and asked.revisions:
        asked.paths = [asked.revisions.pop()]
    if name == "blame" and (len(asked.paths) != 1 or len(asked.revisions) > 1):
        raise Wrong('git blame takes one file: ["blame", "-L", "1,20", "path"]')
    if name == "branch" and asked.paths:
        raise Refused(f"git branch takes only flags here, not {asked.paths[0]!r}")
    for revision in asked.revisions:
        _, colon, inside = revision.partition(":")
        if colon and (name != "show" or not inside):
            raise Refused(f"git {name}: {revision!r} is not a revision")
        if not all(_REVISION.fullmatch(end) for end in _ends(revision)):
            raise Wrong(f"git {name}: {revision!r} is not a revision. {_DASHES}")
    return asked


def _flag(name: str, command: Command, arg: str, rest: list[str]) -> list[str]:
    """The flag as git gets it: a value is always joined to it, and `-sb` is
    `-s -b`."""
    long, equals, value = arg.partition("=")
    if name == "log" and re.fullmatch(r"-\d{1,6}", arg):
        return [arg]
    if arg in command.flags:
        if command.flags[arg] is None:
            return [arg]
        long, value = arg, rest.pop(0) if rest else ""
    elif not equals and not arg.startswith("--") and command.flags.get(arg[:2]) is not None:
        long, value = arg[:2], arg[2:]
    elif re.fullmatch(r"-[A-Za-z]{2,4}", arg) and all(
            command.flags.get(f"-{letter}", "") is None for letter in arg[1:]):
        return [f"-{letter}" for letter in arg[1:]]
    elif not equals or command.flags.get(long) is None:
        raise Refused(f"git {name}: {arg!r} is not among the flags this server takes: "
                      + " ".join(command.flags))
    if not re.fullmatch(command.flags[long] or "", value, re.DOTALL):
        raise Refused(f"git {name}: {value!r} is not a value this server takes for {long}")
    return [f"{long}={value}" if long.startswith("--") else f"{long}{value}"]


def _ends(revision: str) -> list[str]:
    """`a`, or both sides of `a..b` and `a...b`, or the commit in `a:path`."""
    head = revision.partition(":")[0]
    return [end for end in re.split(r"\.{2,3}", head, maxsplit=1) if end] or ["?"]


@functools.cache
def starts(program: str) -> str:
    """Try git once, when the server starts. "" if it starts behind the wall. If
    this system has none, why, and git starts without it. `Wrong` if it does not
    start: nobody would notice that a wall is not there because it failed once."""
    if sys.platform != "linux":
        no_wall = "only Linux has it"
    elif (tried := _try(program, wall=True))[0] == confine.NO_LANDLOCK:
        no_wall = tried[1]
    elif tried[0] == 0:
        return ""
    else:
        raise Wrong(f"git does not start behind Landlock ({tried[1]}). If the git on the PATH is a script, or has its "
                    "libraries in a folder of its own, put another one first. If this is a container, its seccomp "
                    "profile has to allow the landlock_* calls")
    if (tried := _try(program, wall=False))[0] != 0:
        raise Wrong(f"git does not start ({tried[1]})")
    return no_wall


def _try(program: str, *, wall: bool) -> tuple[int, str]:
    """The exit code of `git --version`, and what was said last. If it fails,
    once more: a machine can be slow while everything starts."""
    code, said = -1, ""
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="graph-exec-git-") as private:
            try:
                done = subprocess.run([*_confined(program, (), private, wall=wall), "--version"], cwd=private, env={},
                                      stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                code, said = -1, type(exc).__name__
                continue
        lines = [line for line in done.stderr.splitlines() if line.strip()] or [f"exit {done.returncode}"]
        code, said = done.returncode, lines[-1][:200]
        if code in (0, confine.NO_LANDLOCK):
            break
    return code, said


def _confined(program: str, fds: Sequence[int], private: str, *, wall: bool) -> list[str]:
    return [sys.executable, "-I", "-S", confine.__file__, "wall" if wall else "open", str(MEMORY),
            ",".join(map(str, fds)), private, program]


async def git(paths: Paths, program: str, args: Sequence[str], cwd: str, keep: int, *, wall: bool) -> ToolResult:
    if not args:
        raise Wrong('"args" is what comes after git, e.g. ["log", "--oneline", "-5"]')
    name = args[0]
    asked = sort_args(name, args[1:])
    place = paths.find(cwd or ".")
    private = Path(tempfile.mkdtemp(prefix="graph-exec-git-"))
    folders = _Folders(paths)
    try:
        found = await in_thread(lambda stop: _copy(folders, place, private, COMMANDS[name].index, stop))
        repo = _Repository(program, private, found, keep, wall)
        await repo.settings()
        submodules = await repo.look_at_names() if COMMANDS[name].index else []
        return await _answer(paths, repo, name, asked, place.path, submodules)
    finally:
        folders.close()
        shutil.rmtree(private, ignore_errors=True)


async def _answer(paths: Paths, repo: _Repository, name: str, asked: Asked, here: Path,
                  submodules: Sequence[str]) -> ToolResult:
    command, unread = COMMANDS[name], repo.found.unread
    at = Path(*below(here, repo.top) or ())
    for index, revision in enumerate(asked.revisions):
        # Only a commit: a blob would show a file without its name.
        if all([await repo.has_commit(end.removeprefix("^")) for end in _ends(revision)]):
            continue
        if asked.dashes or ":" in revision or not os.path.lexists(here / revision):
            more = f" ({unread} here cannot be read)" if unread else ""
            raise Wrong(f"git {name}: {revision!r} is not a commit, branch or tag{more}. {_DASHES}")
        asked.revisions, asked.paths = asked.revisions[:index], asked.revisions[index:]
        break
    wanted = [_inside(paths, at, path) for path in asked.paths]
    if name == "blame":
        contents = [] if asked.revisions else [f"--contents={await repo.take(wanted[0])}"]
        return await repo.run([name, *asked.flags, *contents, *asked.revisions, "--", *wanted])
    limit = [f":(top,literal){path}" for path in wanted]
    unseen = [one for one in submodules if _compares_files(name, asked) and (
        not wanted or any(f"{one}/".startswith(f"{path}/".lstrip("/")) or path.startswith(f"{one}/") for path in wanted))]
    if not command.contents:
        return _noted(await repo.run([name, *command.fixed, *asked.flags, *asked.revisions, "--", *limit]), {
            _UNSEEN: unseen, _UNREAD: [str(unread)] if unread and name in ("branch", "log", "status") else [],
            _UNDER_WAY: repo.found.under_way if name == "status" else []})
    if any(":" in revision for revision in asked.revisions):
        if len(asked.revisions) > 1 or wanted:
            raise Wrong("git show takes one commit:path, and nothing else with it")
        commit, _, path = asked.revisions[0].partition(":")
        # As git has it: from the top, unless it starts with a dot.
        path = _inside(paths, at if path.startswith(("./", "../")) else Path(), path)
        return await repo.run([name, f"{commit}:{path}"])
    chosen = [flag for flag in asked.flags if flag in command.selects]
    listing = [name, *command.fixed, *chosen, "--no-renames", "--name-only", "-z",
               *(["--format="] if name == "show" else []), *asked.revisions, "--", *limit]
    allowed = [f":(top,exclude,icase,glob)**/{one}{inside}" for one in paths.refused
               for inside in ("", "/**")]
    left_out = still = await _refused(paths, repo, listing)
    if left_out and (still := await _refused(paths, repo, [*listing, *allowed])) and len(still) <= MAX_ONE_BY_ONE:
        # git knows upper and lower case of A to Z only, and one way to write an "ä".
        allowed += [f":(top,exclude,literal){file}" for file in still]
        still = await _refused(paths, repo, [*listing, *allowed])
    if still:
        raise Refused(f"git {name}: this server does not read {still[0]!r}, and cannot leave it out")
    return _noted(await repo.run([name, *command.fixed, *asked.flags, *asked.revisions, "--", *limit, *allowed]),
                  {_LEFT_OUT: left_out, _UNSEEN: unseen})


def _compares_files(name: str, asked: Asked) -> bool:
    """Whether the files as they are now are in the answer, not only commits."""
    return name == "status" or name == "diff" and len(asked.revisions) < 2 and not (
        {"--cached", "--staged"} & set(asked.flags) or any(".." in one for one in asked.revisions))


_LEFT_OUT = "not shown, this server does not read them"
_UNSEEN = "changed files in a submodule are not shown here; ask again with it as cwd"
_UNREAD = "branches and tags that cannot be read"
_UNDER_WAY = "under way in this repository"


def _noted(result: ToolResult, notes: Mapping[str, Sequence[str]]) -> ToolResult:
    """With a line before it for what git does not say here."""
    said = "".join(f"[{says}: {', '.join(names[:5])}{' ...' if len(names) > 5 else ''}]\n"
                   for says, names in notes.items() if names and (result.status == "ok" or says == _LEFT_OUT))
    return replace(result, text=said + result.text)


async def _refused(paths: Paths, repo: _Repository, listing: Sequence[str]) -> list[str]:
    """The files among those listed that this server does not read."""
    listed = await repo.run(listing)
    if listed.status != "ok" or listed.cut:
        raise Wrong(listed.reason or "that touches too many files to look through: name some paths")
    return sorted({file for name in listed.text.split("\0")
                   if paths.refused_name(Path(file := name.strip("\n")).parts)})


def _inside(paths: Paths, at: Path, text: str) -> str:
    """A path of the repository, as it is written from `at`. It need not
    exist: it may be in an older commit only."""
    if not text or "\0" in text or os.path.isabs(text):
        raise Refused(f"{text!r}: give paths relative to the repository's folder")
    plain = os.path.normpath(at / text)
    if plain == ".." or plain.startswith("../"):
        raise Refused(f"{text} is outside the repository")
    paths.check(text, Path(plain).parts)
    return "" if plain == "." else plain


# The private copy

_ID = r"[0-9a-f]{40}(?:[0-9a-f]{24})?"
_REF = r"refs/(?!.*(?:\.\.|//|/\.|@\{|\.lock(?:/|\s|\Z)))[^\0-\x20\x7f~^:?*\[\\]{1,1000}(?<![/.])"
_POINTS = re.compile(rf"(?:ref: *({_REF})|({_ID}))[ \t\r\n]*")
_PACKED = re.compile(rf"({_ID}) ({_REF})")
_LOGGED = re.compile(rf"({_ID}) ({_ID}) .*> (\d{{1,12}} [+-]\d{{4}})(?:\t|\Z)")
# Beside HEAD, while something is under way.
_HEADS = ("ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD")
# What git's `status` cannot see here, because it is not copied.
_STATES = {"rebase-merge": "a rebase", "rebase-apply": "a rebase or git am", "BISECT_LOG": "a bisect"}

_BOOL = r"(?i:true|false|yes|no|on|off|1|0)"
_SETTINGS = {
    "core.filemode": _BOOL, "core.ignorecase": _BOOL, "core.symlinks": _BOOL,
    "core.precomposeunicode": _BOOL, "core.trustctime": _BOOL, "core.checkstat": "default|minimal",
    "core.autocrlf": rf"{_BOOL}|input", "core.eol": "lf|crlf|native",
    "extensions.objectformat": "sha1|sha256",
}
# Those that change nothing about how the repository is read here.
_EXTENSIONS = {f"extensions.{name}" for name in (
    "objectformat", "refstorage", "worktreeconfig", "partialclone", "noop", "noop-v1", "preciousobjects",
    "relativeworktrees")}
_REMOTE = r"[\w.@+-][\w./@+-]{0,1000}"
# Which branch follows which: for `status -b`, `branch -vv` and `@{u}`.
_FOLLOWS = {"branch.remote": _REMOTE, "branch.merge": _REF,
            "remote.fetch": rf"\+?{_REF}(?:/\*)?:{_REF}(?:/\*)?"}


@dataclass(frozen=True)
class _Folder:
    """A folder that is open. What is read from it later is read from this one,
    whatever has been put in its place since."""

    path: Path  # to say where it is, and to compare
    fd: int

    def file(self, name: str, most: int) -> int | None:
        """An open file in it, or None if there is none."""
        try:
            fd = open_in(self.fd, name.split("/"))
        except FileNotFoundError:
            return None
        except (OSError, Wrong):
            raise Refused(f"the repository's {name} is not a regular file, and links are not followed") from None
        if os.fstat(fd).st_size > most:
            os.close(fd)
            raise Refused(f"the repository's {name} is too large")
        return fd

    def data(self, name: str, most: int = 0) -> bytes | None:
        most = most or MAX_SMALL
        if (fd := self.file(name, most)) is None:
            return None
        with os.fdopen(fd, "rb") as file:
            return file.read(most)

    def text(self, name: str) -> str | None:
        return None if (data := self.data(name)) is None else os.fsdecode(data)

    def lines(self, name: str, stop: threading.Event) -> Iterator[str]:
        """The lines of a long file, or as much of each as git's can have. One
        at a time: a search through all of them holds up the whole server, and
        cannot be stopped."""
        if (fd := self.file(name, MAX_FILE)) is None:
            return
        with os.fdopen(fd, "rb") as file:
            left, begins = MAX_FILE, True
            while left > 0 and (piece := file.readline(MAX_LINE)) and not stop.is_set():
                left -= len(piece)
                if begins:
                    yield os.fsdecode(piece.removesuffix(b"\n"))
                begins = piece.endswith(b"\n")

    def entries(self, at: str = "") -> list[tuple[str, str]]:
        """What is in it: "folder", "file", or "" for links and the rest."""
        fd = open_in(self.fd, at.split("/") if at else (), folder=True)
        try:
            with os.scandir(fd) as entries:
                found = [(one.name, "folder" if one.is_dir(follow_symlinks=False) else
                          "file" if one.is_file(follow_symlinks=False) else "")
                         for one in itertools.islice(entries, MAX_ENTRIES + 1)]
        finally:
            os.close(fd)
        if len(found) > MAX_ENTRIES:
            raise Refused(f"there are too many files in one folder of the repository ({at or 'its .git'})")
        return found


class _Folders:
    """All that one call opens and keeps open."""

    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.fds: list[int] = []

    def open(self, path: Path) -> _Folder:
        """Step by step and without links, from the root it lies in."""
        root = self._root(path) or Path("/")
        fd = open_place(Place(root, below(path, root) or ()), folder=True)
        self.fds.append(fd)
        return _Folder(path, fd)

    def check(self, path: Path, what: str, also: Path | None) -> None:
        """Whether git may read there. `also`: a folder outside the roots that
        may be read as well."""
        if (root := self._root(path)) is not None:
            inside = below(path, root) or ()
            self.paths.check("/".join(inside), [part for part in inside if not part.lower().endswith(".git")])
        elif also is None or below(path, also) is None:
            raise Refused(f"this repository's {what} leads outside the folders this server reads")

    def _root(self, path: Path) -> Path | None:
        return next((root for root in self.paths.roots if below(path, root) is not None), None)

    def close(self) -> None:
        while self.fds:
            os.close(self.fds.pop())


@dataclass(frozen=True)
class _Found:
    top: _Folder  # with the files
    git: _Folder  # its .git
    common: _Folder  # the same, or for a linked worktree the .git of the main one
    linked: bool
    objects: list[_Folder] = field(default_factory=list)
    config: int | None = None
    unread: int = 0  # branches and tags that nobody can be told more of
    under_way: list[str] = field(default_factory=list)


def _copy(folders: _Folders, place: Place, private: Path, index: bool, stop: threading.Event) -> _Found:
    """What git has to find in its GIT_DIR. Only regular files are read, no
    link is followed, and only what looks like a git file's line is taken: the
    text of another file cannot get in."""
    found = _find(folders, place)
    if not (head := _POINTS.fullmatch(found.git.text("HEAD") or "")):
        raise Wrong(f"{folders.paths.show(found.top.path)}: its .git has no HEAD that can be read")
    objects = _objects(folders, found, stop)
    (private / "HEAD").write_text(f"ref: {head[1]}\n" if head[1] else f"{head[2]}\n", "utf-8", "surrogateescape")
    for name in _HEADS:
        # That one has a line for each branch that was fetched, and git takes the first.
        text = next(found.git.lines(name, stop), "") if name == "FETCH_HEAD" else found.git.text(name) or ""
        if ids := re.findall(rf"^{_ID}\b", text, re.MULTILINE):
            (private / name).write_text("\n".join(ids) + "\n")
    if shallow := [line for line in found.common.lines("shallow", stop) if re.fullmatch(_ID, line)]:
        (private / "shallow").write_text("\n".join(shallow) + "\n")
    unread = _copy_refs(found.common, private, stop)
    for folder, name in ((found.git, "HEAD"), (found.common, "refs/stash")):
        # Who, and what was done, is not needed to find the commit.
        lines = ["{} {} x <x> {}\t\n".format(*logged.groups())
                 for line in folder.lines(f"logs/{name}", stop) if (logged := _LOGGED.match(line))]
        if lines:
            (private / "logs" / name).parent.mkdir(parents=True, exist_ok=True)
            (private / "logs" / name).write_text("".join(lines))
    (private / "info").mkdir()
    (private / "info/exclude").write_bytes(found.common.data("info/exclude", MAX_FILE) or b"")
    if index:
        _copy_index(found.git, private, stop)
    if (config := found.common.file("config", MAX_SMALL)) is not None:
        folders.fds.append(config)
    under_way = [_STATES[name] for name, _ in found.git.entries() if name in _STATES]
    return replace(found, objects=objects, config=config, unread=unread, under_way=under_way)


def _find(folders: _Folders, place: Place) -> _Found:
    at, show = place.path, folders.paths.show
    while not os.path.lexists(at / ".git"):
        if at == place.root:
            raise Wrong(f"there is no git repository at {show(place.path)}, nor above it in {place.root}")
        at = at.parent
    top, folder = folders.open(at), at / ".git"
    kind = os.stat(".git", dir_fd=top.fd, follow_symlinks=False).st_mode
    if stat.S_ISLNK(kind):
        raise Refused(f"{show(folder)} is a link, and links in a repository are not followed")
    if not stat.S_ISDIR(kind):
        text = top.text(".git") or ""
        if not text.startswith("gitdir: "):
            raise Wrong(f"{show(folder)} does not say where the repository is")
        folder = _leads(at, text.removeprefix("gitdir: "))
    try:
        git = folders.open(folder)
        common = folders.open(_leads(folder, git.text("commondir") or "."))
    except (OSError, Wrong):
        raise Wrong(f"{show(at / '.git')} does not lead to a repository") from None
    # git keeps the way back in a linked worktree's folder. A `.git` file that
    # merely points at somebody else's repository has none.
    back = git.text("gitdir")
    linked = folder.parent == common.path / "worktrees" and bool(back) and _leads(folder, back or "") == at / ".git"
    for one in (git, common):
        folders.check(one.path, ".git", common.path if linked else None)
    return _Found(top, git, common, linked)


def _leads(start: Path, text: str) -> Path:
    if "\0" in text:
        raise Refused("the repository's .git has a path in it that is none")
    return real(os.path.join(start, text.removesuffix("\n")))


def _copy_index(git: _Folder, private: Path, stop: threading.Event) -> None:
    """With the other part of it, if it is split. git leaves the older ones there
    for two weeks, so only the one that the index names."""
    left, names = MAX_INDEX, ["index"]
    parts = {bytes.fromhex(name.partition(".")[2]): name for name, _ in git.entries()
             if re.fullmatch(rf"sharedindex\.{_ID}", name)}
    for name in names:  # it grows
        if stop.is_set() or (fd := git.file(name, left)) is None:
            continue
        end = b""  # of the piece before
        with os.fdopen(fd, "rb") as source, open(private / name, "wb") as copy:
            while left and (piece := source.read(min(left, 1 << 20))) and not stop.is_set():
                left -= copy.write(piece)
                if name == "index" and parts:
                    names += _named(end + piece, parts) - {*names}
                    end = piece[-_LINK:]
                if len(names) > 2:
                    raise Refused("the repository's index is in too many parts")
            times = os.fstat(source.fileno())
        # git looks into a file that is as new as the index.
        os.utime(private / name, ns=(times.st_atime_ns, times.st_mtime_ns))


_LINK = 39  # one byte less than a "link", its length (of four bytes, the first a 0) and an id


def _named(piece: bytes, parts: Mapping[bytes, str]) -> set[str]:
    """Those `parts` that this piece of an index says it goes with."""
    at, found = -1, set()
    while (at := piece.find(b"link\0", at + 1)) >= 0:
        found |= {parts.get(piece[at + 8:at + 8 + size], "") for size in (20, 32)} - {""}
    return found


def _copy_refs(common: _Folder, private: Path, stop: threading.Event) -> int:
    """All of them in one file, and how many cannot be read. The loose ones are read
    first: git moves refs from there into packed-refs, so none is missed."""
    loose: dict[str, str] = {}
    beside: dict[str, str] = {}  # those that have to stay files
    left, folders, unread = ["refs"], 0, 0
    while left and not stop.is_set():
        at = left.pop()
        try:
            inside = common.entries(at)
        except FileNotFoundError:  # git removes the empty ones
            continue
        except OSError:
            raise Refused(f"the repository's {at} cannot be read as a folder") from None
        for one, kind in inside:
            if stop.is_set():
                break
            name = f"{at}/{one}"
            if kind == "folder":
                left.append(name)
            elif one.startswith(".") or one.endswith(".lock"):
                continue  # no branch for git either
            elif kind != "file" or not re.fullmatch(_REF, name):
                unread += 1
            elif (text := common.text(name)) is None:
                continue  # git has just moved or deleted it
            elif (value := _POINTS.fullmatch(text)) and value[2]:
                loose[name] = value[2]
            else:  # it points to another, or is damaged: git fails with that one, and so it should here
                beside[name] = f"ref: {value[1]}\n" if value else ""
                unread += not value
                folders += name.count("/")
            if len(loose) + len(beside) + len(left) + unread > MAX_REFS:
                raise Refused(f"this repository has more than {MAX_REFS} branches and tags")
            if folders > MAX_POINTERS:
                raise Refused("this repository has too many branches that point to another one, or are damaged")
    packed: dict[str, str] = {}
    for line in common.lines("packed-refs", stop):
        if found := _PACKED.fullmatch(line):
            packed[found[2]] = found[1]
        elif line and line[0] not in "#^":
            unread += 1
        if len(packed) > MAX_REFS:
            raise Refused(f"this repository has more than {MAX_REFS} branches and tags")
    lines = [os.fsencode(f"{value} {name}\n") for name, value in (packed | loose).items()]
    (private / "packed-refs").write_bytes(b"".join(lines))
    (private / "refs").mkdir()
    for name, text in beside.items():
        (private / name).parent.mkdir(parents=True, exist_ok=True)
        (private / name).write_bytes(os.fsencode(text))
    return unread


def _objects(folders: _Folders, found: _Found, stop: threading.Event) -> list[_Folder]:
    """git reads the objects where they are, and more of them where
    `alternates` says. Neither may lead out."""
    looked_at, named, seen = 0, 0, [found.common.path / "objects"]
    opened: list[_Folder] = []
    for path in seen:  # it grows
        try:
            opened.append(folder := folders.open(path))
        except (OSError, Wrong):
            raise Refused("this repository's objects, or a part of them, are in no folder that can be read") from None
        left = [""]
        while left and not stop.is_set():
            at = left.pop()
            try:
                inside = folder.entries(at)
            except OSError:
                raise Refused(f"the repository's objects/{at} cannot be read as a folder") from None
            looked_at += len(inside)
            if odd := [name for name, kind in inside if not kind]:
                raise Refused(f"there is a link among the repository's objects ({odd[0]})")
            left += [f"{at}/{name}".removeprefix("/") for name, kind in inside if kind == "folder"]
            if looked_at > MAX_OBJECT_FILES:
                raise Refused("this repository has too many loose objects (`git gc` packs them)")
        for line in folder.lines("info/alternates", stop):  # they end with "\n" for git too, and with nothing else
            if not line or line.startswith("#"):
                continue
            if line.startswith('"'):
                raise Refused("this repository's objects/info/alternates has a path in quotes")
            if (named := named + 1) > MAX_ALTERNATES:
                raise Refused("this repository's objects are in too many places (objects/info/alternates)")
            if (other := _leads(path, line)) not in seen:
                folders.check(other, "objects/info/alternates", found.common.path if found.linked else None)
                seen.append(other)
    return opened


class _Names:
    """Looks through all that `ls-files -s -z` lists, as it comes: a large index has
    100 MB of it. No name may lead out."""

    def __init__(self) -> None:
        self.refused = ""  # why, if it is
        self.submodules: list[str] = []
        self._size, self._rest = 0, b""

    def __call__(self, piece: bytes) -> bool:
        whole, end, self._rest = (self._rest + piece).rpartition(b"\0")
        self._size += len(piece)
        names = b"\0" + whole + end
        self.submodules += [os.fsdecode(name) for name in _SUBMODULE.findall(names)]
        if _ODD_PART.search(names):
            self.refused = "a name in this repository's index is no path inside it"
        elif len(self._rest) > MAX_LINE:
            self.refused = "a name in this repository's index is too long for a path"
        elif self._size > MAX_NAMES:  # a short index can stand for long names
            self.refused = "the repository's index is too large"
        elif len(self.submodules) > MAX_SUBMODULES:
            self.refused = f"this repository has more than {MAX_SUBMODULES} submodules"
        return not self.refused

    def there(self, top: Path, stop: threading.Event) -> list[str]:
        """The submodules that are checked out."""
        return [one for one in self.submodules if not stop.is_set() and os.path.lexists(top / one / ".git")]


class _Repository:
    def __init__(self, program: str, private: Path, found: _Found, keep: int, wall: bool) -> None:
        self.private, self.top, self.keep = private, found.top.path, keep
        self.found = found
        # What git may read. Of the common folder only the objects: the rest was copied.
        self._fds = [found.top.fd, *(folder.fd for folder in found.objects)]
        self._start = _confined(program, self._fds, str(private), wall=wall)
        self._env = {
            "PATH": os.defpath, "HOME": str(private), "XDG_CONFIG_HOME": str(private), "LC_ALL": "C.UTF-8",
            "GIT_DIR": str(private), "GIT_WORK_TREE": str(self.top),
            "GIT_OBJECT_DIRECTORY": str(found.objects[0].path),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1",
        }

    async def settings(self) -> None:
        """Write the settings git goes by. A few of the repository's own are
        taken over, each one held against the values it can have."""
        # What comes in on stdin may include other files, if one does not say so.
        listed = await self._run(["config", "--file", "-", "--no-includes", "-z", "--list"], 2 * MAX_SMALL,
                                 stdin=self.found.config)
        if listed.code != 0 or listed.cut:
            raise Wrong(_said(listed.err) or "the repository's config cannot be read")
        ours = await in_thread(lambda _: self._ours(listed.out))
        (self.private / "config").write_text(ours, "utf-8")

    def _ours(self, listed: str) -> str:
        theirs: dict[str, list[str]] = {}
        for entry in listed.split("\0"):
            key, has_value, value = entry.partition("\n")
            theirs.setdefault(key, []).append(value if has_value else "true")
        last = {key: values[-1] for key, values in theirs.items()}
        if unknown := sorted(key for key in last if key.startswith("extensions.") and key not in _EXTENSIONS):
            raise Refused(f"this repository needs something that this server does not know: {unknown[0]}")
        if last.get("extensions.refstorage", "files") != "files":
            raise Refused("this repository keeps its branches in a format that this server does not read "
                          f"({last['extensions.refstorage'][:20]!r})")
        if not self.found.linked:
            if last.get("core.bare", "false").lower() in ("true", "yes", "on", "1"):
                raise Wrong("this is a bare repository, without files: work in one of its worktrees")
            if "core.worktree" in last and _leads(self.found.git.path, last["core.worktree"]) != self.top:
                raise Refused("this repository's files are in another folder (core.worktree)")
        ours = ["[core]\n\tbare = false\n\tquotePath = false\n\trepositoryformatversion = "
                + ("1" if "extensions.objectformat" in last else "0"),
                # Files among the objects that say where more is, and what an index says of files that are not in it.
                "\tmultiPackIndex = false\n\tcommitGraph = false\n\tuntrackedCache = false",
                # So that git gets by with MEMORY: in one thread, and a little of a pack at a time.
                "\tpreloadIndex = false\n\tpackedGitWindowSize = 32m\n\tpackedGitLimit = 256m\n[index]\n\tthreads = 1",
                # Not needed for what the lists above let through.
                *(f'[{section}]\n\tprogram = {os.devnull}'
                  for section in ("gpg", 'gpg "openpgp"', 'gpg "x509"', 'gpg "ssh"')),
                "[advice]\n\tstatusHints = false"]
        for key, values in theirs.items():
            section, _, name = key.partition(".")
            if (pattern := _SETTINGS.get(key)) and re.fullmatch(pattern, values[-1]):
                ours.append(f"[{section}]\n\t{name} = {values[-1]}")
            middle, _, name = name.rpartition(".")
            if (pattern := _FOLLOWS.get(f"{section}.{name}")) and re.fullmatch(_REMOTE, middle):
                ours += [f'[{section} "{middle}"]\n\t{name} = {json.dumps(value, ensure_ascii=False)}'
                         for value in values if re.fullmatch(pattern, value)]
        return "\n".join(ours) + "\n"

    async def look_at_names(self) -> list[str]:
        """git takes the names in an index as they are, and opens
        "../../somewhere" if one says so. Returns the submodules that are there."""
        names = _Names()
        listed = await self._run(["ls-files", "-s", "-z"], 0, sink=names)
        if names.refused:
            raise Refused(names.refused)
        if listed.code != 0:
            raise Wrong(_said(listed.err) or "the repository's index cannot be read")
        return await in_thread(lambda stop: names.there(self.top, stop))

    async def has_commit(self, name: str) -> bool:
        found = await self.run(["rev-parse", "--verify", "--quiet", "--end-of-options",
                                f"{name}^{{commit}}"])
        return found.status == "ok"

    async def take(self, path: str) -> Path:
        """A copy of a file in the work tree, reached without a link."""
        def work(stop: threading.Event) -> Path:
            if (data := self.found.top.data(path, MAX_FILE)) is None:
                raise Wrong(f"there is no {path}. If it was deleted, say in which commit it still is")
            to = self.private / "contents"
            to.write_bytes(data)
            return to

        return await in_thread(work)

    async def run(self, args: Sequence[str]) -> ToolResult:
        done = await self._run(args, self.keep)
        if done.code == 0 or done.cut:
            return ToolResult("ok", done.out, cut=done.cut)
        said = _said(done.err)
        return ToolResult("failed", done.out, reason=f"git {args[0]}: {said}" if said else
                          f"git {args[0]} ended with exit {done.code}")

    async def _run(self, args: Sequence[str], keep: int, *, stdin: int | None = None,
                   sink: Callable[[bytes], bool] | None = None) -> procs.Done:
        return await procs.run([*self._start, *args], cwd=self.top, env=self._env, keep=keep, fds=self._fds,
                               stdin=subprocess.DEVNULL if stdin is None else stdin, sink=sink)


def _said(err: str) -> str:
    """What went wrong, in our words."""
    for pattern, text in _SAYS:
        if says := re.search(pattern, err):
            return text.format(*says.groups())
    return ""
