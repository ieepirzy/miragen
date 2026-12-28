"""The parts of git that only read.

A repository's own settings can name programs that git then starts: filters, a
file-system monitor, gpg, hooks. So git never sees them. For each call it gets
a private folder as its GIT_DIR, with settings written here and copies of what
says where the branches are; from the repository itself it reads the objects
and the files. Nothing is written or locked there, whatever git decides to do.

What the model writes goes by lists: git has flags that write a file
(`--output`) or start a program (`--ext-diff`), and those are not on them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from graph_exec.local import procs
from graph_exec.local.files import in_thread
from graph_exec.local.paths import Paths, Place, Refused, Wrong, open_place
from graph_exec.protocol import ToolResult

SCHEMA = {"type": "object", "required": ["args"], "properties": {
    "args": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"}}}

MAX_REFS = 100_000
MAX_OBJECT_FILES = 500_000  # `git gc` leaves a handful
MAX_INDEX = 200_000_000  # bytes, about two million files
MAX_FILE = 32_000_000  # bytes, of any other file that is copied

_ANY = r"[^\0\n]{1,500}"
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
        "--after": _ANY, "--until": _ANY, "--before": _ANY, "--author": _ANY, "--committer": _ANY,
        "--grep": _ANY, "-i": None, "--all": None, "--branches": None, "--tags": None,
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
_REVISION = re.compile(r"\^?[A-Za-z0-9_@][A-Za-z0-9_./@{}^~+-]{0,250}")
# git's own words can quote any file it stumbled over. These are ours.
_SAYS = (
    (r"has only (\d+) lines?", "the file has only {} lines"),
    (r"does not exist in|exists on disk, but not in|no such path", "there is no such file there"),
    (r"no merge base", "these commits have no common ancestor"),
    (r"--follow requires", "--follow takes exactly one path"),
    (r"unable to read|[Cc]ould not read|bad object|missing (?:blob|tree|commit|object)",
     "objects of this repository are missing (is it a partial clone?) or damaged"),
)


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


async def git(paths: Paths, program: str, args: Sequence[str], cwd: str, keep: int) -> ToolResult:
    if not args:
        raise Wrong('"args" is what comes after git, e.g. ["log", "--oneline", "-5"]')
    name = args[0]
    asked = sort_args(name, args[1:])
    place = paths.find(cwd or ".")
    private = Path(tempfile.mkdtemp(prefix="graph-exec-git-"))
    try:
        found = await in_thread(lambda stop: _copy(paths, place, private, COMMANDS[name].index, stop))
        repo = _Repository(program, private, found, keep)
        await repo.settings()
        return await _answer(paths, repo, name, asked, place.path)
    finally:
        shutil.rmtree(private, ignore_errors=True)


async def _answer(paths: Paths, repo: _Repository, name: str, asked: Asked, here: Path) -> ToolResult:
    command = COMMANDS[name]
    at = here.relative_to(repo.top)
    for index, revision in enumerate(asked.revisions):
        # Only a commit: a blob would show a file without its name.
        if all([await repo.has_commit(end.removeprefix("^")) for end in _ends(revision)]):
            continue
        if asked.dashes or ":" in revision or not os.path.lexists(here / revision):
            raise Wrong(f"git {name}: {revision!r} is not a commit, branch or tag. {_DASHES}")
        asked.revisions, asked.paths = asked.revisions[:index], asked.revisions[index:]
        break
    wanted = [_inside(paths, at, path) for path in asked.paths]
    if name == "blame":
        contents = [] if asked.revisions else [f"--contents={await repo.take(wanted[0])}"]
        return await repo.run([name, *asked.flags, *contents, *asked.revisions, "--", *wanted])
    limit = [f":(top,literal){path}" for path in wanted]
    if not command.contents:
        return await repo.run([name, *command.fixed, *asked.flags, *asked.revisions, "--", *limit])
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
    left_out = await _refused(paths, repo, listing)
    if left_out and (still := await _refused(paths, repo, [*listing, *allowed])):
        raise Refused(f"git {name}: this server does not read {still[0]!r}, and cannot leave it out")
    result = await repo.run([name, *command.fixed, *asked.flags, *asked.revisions, "--", *limit, *allowed])
    if left_out:
        shown = ", ".join(left_out[:5]) + (" ..." if len(left_out) > 5 else "")
        return ToolResult(result.status, f"[not shown, this server does not read them: {shown}]\n"
                          + result.text, reason=result.reason, cut=result.cut)
    return result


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
_REF = r"refs/(?!.*(?:\.\.|//|/\.|@\{|\.lock(?:/|\s|\Z)))[^\0-\x20\x7f~^:?*\[\\]{1,250}(?<![/.])"
_POINTS = re.compile(rf"(?:ref: *({_REF})|({_ID}))\s*")
_PACKED = re.compile(rf"^({_ID}) ({_REF})$", re.MULTILINE)
_LOGGED = re.compile(rf"^({_ID}) ({_ID}) .*> (\d{{1,12}} [+-]\d{{4}})(?:\t|$)", re.MULTILINE)
# Beside HEAD, while something is under way.
_HEADS = ("ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD")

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
_REMOTE = r"[\w.@+-][\w./@+-]{0,200}"
# Which branch follows which: for `status -b`, `branch -vv` and `@{u}`.
_FOLLOWS = {"branch.remote": _REMOTE, "branch.merge": _REF,
            "remote.fetch": rf"\+?{_REF}(?:/\*)?:{_REF}(?:/\*)?"}


@dataclass(frozen=True)
class _Found:
    top: Path  # the folder with the files
    folder: Path  # its .git
    common: Path  # the same, or for a linked worktree the .git of the main one
    linked: bool


def _copy(paths: Paths, place: Place, private: Path, index: bool, stop: threading.Event) -> _Found:
    """What git has to find in its GIT_DIR. Only regular files are read, no
    link is followed, and only what looks like a git file's line is taken: the
    text of another file cannot get in."""
    found = _find(paths, place)
    if not (head := _POINTS.fullmatch(_text(found.folder, "HEAD") or "")):
        raise Wrong(f"{paths.show(found.top)}: its .git has no HEAD that can be read")
    allowed = [*paths.roots, *([found.common] if found.linked else [])]
    _check_objects(allowed, found.common / "objects", stop)
    (private / "HEAD").write_text(f"ref: {head[1]}\n" if head[1] else f"{head[2]}\n", "utf-8", "surrogateescape")
    for name in _HEADS:
        if ids := re.findall(rf"^{_ID}\b", _text(found.folder, name) or "", re.MULTILINE):
            (private / name).write_text("\n".join(ids[:1] if name == "FETCH_HEAD" else ids) + "\n")
    if shallow := re.findall(rf"^{_ID}$", _text(found.common, "shallow") or "", re.MULTILINE):
        (private / "shallow").write_text("\n".join(shallow) + "\n")
    _copy_refs(found.common, private, stop)
    for folder, name in ((found.folder, "HEAD"), (found.common, "refs/stash")):
        # Who, and what was done, is not needed to find the commit.
        lines = [f"{old} {new} x <x> {when}\t\n"
                 for old, new, when in _LOGGED.findall(_text(folder, f"logs/{name}") or "")]
        if lines:
            (private / "logs" / name).parent.mkdir(parents=True, exist_ok=True)
            (private / "logs" / name).write_text("".join(lines))
    (private / "info").mkdir()
    for folder, name in ((found.common, "info/exclude"), (found.common, "config")):
        text = _text(folder, name) or ""
        (private / (name if name != "config" else "theirs")).write_text(text, "utf-8", "surrogateescape")
    if index:
        for name, _ in _entries(Place(found.folder, ())):
            if re.fullmatch(rf"index|sharedindex\.{_ID}", name):
                _copy_index(Place(found.folder, (name,)), private / name, stop)
    return found


def _find(paths: Paths, place: Place) -> _Found:
    top = place.path
    while not os.path.lexists(top / ".git"):
        if top == place.root:
            raise Wrong(f"there is no git repository at {paths.show(place.path)}, nor above it in "
                        f"{place.root}")
        top = top.parent
    git = top / ".git"
    if git.is_symlink():
        raise Refused(f"{paths.show(git)} is a link, and links in a repository are not followed")
    if not git.is_dir():
        text = _text(top, ".git") or ""
        if not text.startswith("gitdir: "):
            raise Wrong(f"{paths.show(git)} does not say where the repository is")
        git = _leads(top, text.removeprefix("gitdir: "))
    common = _leads(git, _text(git, "commondir") or ".")
    # git keeps the way back in a linked worktree's folder. A `.git` file that
    # merely points at somebody else's repository has none.
    back = _text(git, "gitdir")
    linked = git.parent == common / "worktrees" and bool(back) and _leads(git, back or "") == top / ".git"
    for one in (git, common):
        root = next((root for root in paths.roots if one.is_relative_to(root)), None)
        if root is None and not linked:
            raise Refused("this repository's .git leads outside the folders this server reads")
        if root is not None:
            inside = one.relative_to(root)
            paths.check(str(inside), [part for part in inside.parts if not part.lower().endswith(".git")])
    return _Found(top, git, common, linked)


def _leads(start: Path, text: str) -> Path:
    if "\0" in text:
        raise Refused("the repository's .git has a path in it that is none")
    return Path(os.path.realpath(start / text.removesuffix("\n")))


def _text(folder: Path, name: str) -> str | None:
    """A file of the repository's, or None if there is none."""
    try:
        fd = open_place(Place(folder, tuple(name.split("/"))))
    except FileNotFoundError:
        return None
    except (OSError, Wrong):
        raise Refused(f"the repository's {name} is not a regular file, and links are not followed") from None
    with os.fdopen(fd, "rb") as file:
        data = file.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise Refused(f"the repository's {name} is too long")
    return os.fsdecode(data)


def _copy_index(place: Place, to: Path, stop: threading.Event) -> None:
    try:
        source = os.fdopen(open_place(place), "rb")
    except (OSError, Wrong):
        raise Refused(f"the repository's {to.name} is not a regular file") from None
    with source, open(to, "wb") as copy:
        size = 0
        while (piece := source.read(1 << 20)) and not stop.is_set():
            size += len(piece)
            if size > MAX_INDEX:
                raise Refused("the repository's index is too large")
            copy.write(piece)
        times = os.fstat(source.fileno())
    # git looks into a file that is as new as the index.
    os.utime(to, ns=(times.st_atime_ns, times.st_mtime_ns))


def _copy_refs(common: Path, private: Path, stop: threading.Event) -> None:
    """All of them in one file. The loose ones are read first: git moves refs
    from there into packed-refs, so none is missed."""
    loose: dict[str, str] = {}
    points: dict[str, str] = {}
    left = ["refs"]
    while left and not stop.is_set():
        at = left.pop()
        try:
            inside = _entries(Place(common, tuple(at.split("/"))))
        except OSError:
            continue
        for one, kind in inside:
            name = f"{at}/{one}"
            if kind == "folder":
                left.append(name)
            elif kind == "file" and re.fullmatch(_REF, name) and (
                    value := _POINTS.fullmatch(_text(common, name) or "")):
                (points if value[1] else loose)[name] = value[1] or value[2]
        if len(loose) + len(points) + len(left) > MAX_REFS:
            raise Refused(f"this repository has more than {MAX_REFS} branches and tags")
    packed = {name: value for value, name in _PACKED.findall(_text(common, "packed-refs") or "")}
    if len(packed) > MAX_REFS:
        raise Refused(f"this repository has more than {MAX_REFS} branches and tags")
    lines = [os.fsencode(f"{value} {name}\n") for name, value in (packed | loose).items()]
    (private / "packed-refs").write_bytes(b"".join(lines))
    (private / "refs").mkdir()
    for name, value in points.items():
        (private / name).parent.mkdir(parents=True, exist_ok=True)
        (private / name).write_bytes(os.fsencode(f"ref: {value}\n"))


def _entries(place: Place) -> list[tuple[str, str]]:
    """What is in a folder: "folder", "file", or "" for links and the rest."""
    fd = open_place(place, folder=True)
    try:
        with os.scandir(fd) as entries:
            return [(one.name, "folder" if one.is_dir(follow_symlinks=False) else
                     "file" if one.is_file(follow_symlinks=False) else "") for one in entries]
    finally:
        os.close(fd)


def _check_objects(allowed: Sequence[Path], folder: Path, stop: threading.Event) -> None:
    """git reads the objects where they are, and more of them where
    `alternates` says. Neither may lead out."""
    left, looked_at, seen = [folder], 0, {folder}
    while left and not stop.is_set():
        at = left.pop()
        try:
            inside = _entries(Place(at, ()))
        except OSError:
            raise Refused(f"the repository's {at.name} cannot be read as a folder") from None
        looked_at += len(inside)
        if odd := [name for name, kind in inside if not kind]:
            raise Refused(f"there is a link among the repository's objects ({odd[0]})")
        left += [at / name for name, kind in inside if kind == "folder"]
        if looked_at > MAX_OBJECT_FILES:
            raise Refused("this repository has too many loose objects (`git gc` packs them)")
        if at.name != "info":
            continue
        for line in (_text(at, "alternates") or "").split("\n"):  # as git does, at nothing else
            other = _leads(at.parent, line + "\n")
            if line.startswith('"') or not any(other.is_relative_to(one) for one in allowed):
                raise Refused("this repository takes objects from another one (objects/info/alternates), "
                              "outside the folders this server reads")
            if line and not line.startswith("#") and other not in seen:
                seen.add(other)
                left.append(other)


class _Repository:
    def __init__(self, program: str, private: Path, found: _Found, keep: int) -> None:
        self.program, self.private, self.top, self.keep = program, private, found.top, keep
        self._found = found
        self._env = {
            "PATH": os.defpath, "HOME": str(private), "XDG_CONFIG_HOME": str(private), "LC_ALL": "C.UTF-8",
            "GIT_DIR": str(private), "GIT_WORK_TREE": str(found.top),
            "GIT_OBJECT_DIRECTORY": str(found.common / "objects"),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1",
        }

    async def settings(self) -> None:
        """Write the settings git goes by. A few of the repository's own are
        taken over, each one held against the values it can have."""
        listed = await procs.run([self.program, "config", "--file", str(self.private / "theirs"), "-z", "--list"],
                                 cwd=self.private, env=self._env, keep=2 * MAX_FILE)
        if listed.code != 0 or listed.cut:
            raise Wrong("the repository's config cannot be read")
        theirs: dict[str, list[str]] = {}
        for entry in listed.out.split("\0"):
            key, has_value, value = entry.partition("\n")
            theirs.setdefault(key, []).append(value if has_value else "true")
        last = {key: values[-1] for key, values in theirs.items()}
        if unknown := sorted(key for key in last if key.startswith("extensions.") and key not in _EXTENSIONS):
            raise Refused(f"this repository needs something that this server does not know: {unknown[0]}")
        if last.get("extensions.refstorage", "files") != "files":
            raise Refused("this repository keeps its branches in a format that this server does not read "
                          f"({last['extensions.refstorage'][:20]!r})")
        if not self._found.linked:
            if last.get("core.bare", "false").lower() in ("true", "yes", "on", "1"):
                raise Wrong("this is a bare repository, without files: work in one of its worktrees")
            if "core.worktree" in last and _leads(self._found.folder, last["core.worktree"]) != self.top:
                raise Refused("this repository's files are in another folder (core.worktree)")
        ours = ["[core]\n\tbare = false\n\tquotePath = false\n\trepositoryformatversion = "
                + ("1" if "extensions.objectformat" in last else "0"),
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
        (self.private / "config").write_text("\n".join(ours) + "\n", "utf-8")

    async def has_commit(self, name: str) -> bool:
        found = await self.run(["rev-parse", "--verify", "--quiet", "--end-of-options",
                                f"{name}^{{commit}}"])
        return found.status == "ok"

    async def take(self, path: str) -> Path:
        """A copy of a file in the work tree, reached without a link."""
        def work(stop: threading.Event) -> Path:
            to = self.private / "contents"
            to.write_bytes(os.fsencode(_text(self.top, path) or ""))
            return to

        if not os.path.lexists(self.top / path):
            raise Wrong(f"there is no {path}. If it was deleted, say in which commit it still is")
        return await in_thread(work)

    async def run(self, args: Sequence[str]) -> ToolResult:
        done = await procs.run([self.program, *args], cwd=self.top, env=self._env, keep=self.keep)
        if done.code == 0 or done.cut:
            return ToolResult("ok", done.out, cut=done.cut)
        for pattern, text in _SAYS:
            if says := re.search(pattern, done.err):
                return ToolResult("failed", done.out, reason=f"git {args[0]}: {text.format(*says.groups())}")
        return ToolResult("failed", done.out, reason=f"git {args[0]} ended with exit {done.code}")
