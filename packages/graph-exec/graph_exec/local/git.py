"""The parts of git that only read.

Every flag is on a list: git has flags that write a file (`--output`) or start
a program (`--ext-diff`), and a repository's own configuration can name
programs too (filters, a file-system monitor, gpg). The first are not on the
lists, the second are switched off for each call.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from graph_exec.local import procs
from graph_exec.local.paths import Paths, Refused, Wrong
from graph_exec.protocol import ToolResult

SCHEMA = {"type": "object", "required": ["args"], "properties": {
    "args": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"}}}

_ANY = r"[^\0\n]{1,500}"
_FORMAT = r"(?!.*%(?:G|\())[^\0]{1,500}"  # %G runs gpg, %(describe) runs git
_CHANGES = {
    "--stat": None, "--numstat": None, "--shortstat": None, "--summary": None, "--name-only": None,
    "--name-status": None, "--no-renames": None, "-M": None, "--find-renames": None, "-w": None,
    "--ignore-all-space": None, "-b": None, "--ignore-space-change": None, "--word-diff": None,
    "-p": None, "-u": None, "--patch": None, "-U": r"\d{1,4}", "--unified": r"\d{1,4}",
    "--diff-filter": r"[A-Za-z]{1,12}",
}
_COMMITS = {
    "--oneline": None, "--format": _FORMAT, "--pretty": _FORMAT, "--date": r"[\w:%. -]{1,60}",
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
    }, fixed=("--no-ext-diff", "--no-textconv", "--submodule=short", "--no-show-signature")),
    "show": Command({**_CHANGES, **_COMMITS, "-s": None, "--no-patch": None}, contents=True, fixed=(
        "--no-ext-diff", "--no-textconv", "--submodule=short", "--no-show-signature")),
    "diff": Command({**_CHANGES, "--cached": None, "--staged": None, "--merge-base": None},
                    contents=True, selects=frozenset({"--cached", "--staged", "--merge-base"}),
                    fixed=("--no-ext-diff", "--no-textconv", "--submodule=short",
                           "--ignore-submodules=dirty")),
    "blame": Command({"-L": r"\d{1,9}(?:,[+-]?\d{1,9})?", "-w": None, "-s": None, "-e": None,
                      "--date": r"[\w:%. -]{1,60}"}, fixed=("--no-textconv",)),
    "status": Command({"-s": None, "--short": None, "-b": None, "--branch": None,
                       "--porcelain": None, "-u": "no|normal|all",
                       "--untracked-files": "no|normal|all"},
                      revisions=False, bare_paths=True, fixed=("--ignore-submodules=dirty",)),
    "ls-files": Command({"-o": None, "--others": None, "-m": None, "--modified": None, "-d": None,
                         "--deleted": None, "-c": None, "--cached": None,
                         "--exclude-standard": None}, revisions=False, bare_paths=True),
    # Never with a name: that would make a branch.
    "branch": Command({"--list": None, "-a": None, "--all": None, "-r": None, "--remotes": None,
                       "-v": None, "-vv": None, "--show-current": None,
                       "--sort": r"-?[a-z:]{1,40}"}, revisions=False),
}
_DASHES = 'Put paths after "--"'
_REVISION = re.compile(r"\^?[A-Za-z0-9_@][A-Za-z0-9_./@{}^~+-]{0,250}")

# Set for every call, over any configuration file.
_CONFIG = {
    "core.fsmonitor": "false", "core.hooksPath": os.devnull, "core.pager": "cat",
    "status.submoduleSummary": "false",
    "safe.bareRepository": "explicit", "color.ui": "false", "core.quotePath": "false",
    # Else `git diff` writes the index when a file has a new time and the same
    # content, whatever GIT_OPTIONAL_LOCKS says, and may be in the way of a commit.
    "diff.autoRefreshIndex": "false",
}
_PROGRAMS = r"^(filter\..*\.(clean|smudge|process|required)|diff\.(.*\.)?(command|textconv|external))$"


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
    if name == "branch" and "--show-current" not in asked.flags:
        asked.flags.append("--list")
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
    repo = _Repository(program, place.path, _environment(place.root), keep)
    await repo.open(paths)
    command = COMMANDS[name]
    at = place.path.relative_to(repo.top)
    for index, revision in enumerate(asked.revisions):
        # Only a commit: a blob would show a file without its name.
        if all([await repo.has_commit(end.removeprefix("^")) for end in _ends(revision)]):
            continue
        if asked.dashes or ":" in revision or not os.path.lexists(place.path / revision):
            raise Wrong(f"git {name}: {revision!r} is not a commit, branch or tag. {_DASHES}")
        asked.revisions, asked.paths = asked.revisions[:index], asked.revisions[index:]
        break
    wanted = [_inside(paths, at, path) for path in asked.paths]
    left_out: list[str] = []
    if command.contents:
        if any(":" in revision for revision in asked.revisions):
            if len(asked.revisions) > 1 or wanted:
                raise Wrong("git show takes one commit:path, and nothing else with it")
            path = asked.revisions[0].partition(":")[2]
            paths.check(path, Path(path).parts)
            return await repo.run([name, *command.fixed, *asked.revisions])
        chosen = [flag for flag in asked.flags if flag in command.selects]
        listed = await repo.run([name, *command.fixed, *chosen, "--no-renames", "--name-only", "-z",
                                 *(["--format="] if name == "show" else []), *asked.revisions, "--",
                                 *(f":(top,literal){path}" for path in wanted)])
        if listed.status != "ok" or listed.cut:
            return ToolResult("failed", listed.text, reason=listed.reason or "too many files")
        left_out = sorted({file for name_ in listed.text.split("\0")
                           if paths.refused_name(Path(file := name_.strip("\n")).parts)})
        if len(left_out) > 200:
            raise Refused(f"it touches {len(left_out)} files that this server does not read")
    result = await repo.run([
        name, *command.fixed, *asked.flags, *asked.revisions, "--",
        *(wanted if name == "blame" else (f":(top,literal){path}" for path in wanted)),
        *(f":(top,exclude,literal){path}" for path in left_out)])
    if name == "blame" and result.status != "ok" and "invalid object name" in result.text:
        # git quotes a line of that file, whichever file it is.
        return ToolResult("failed", reason="blame.ignoreRevsFile does not name a list of commits")
    if left_out:
        shown = ", ".join(left_out[:5]) + (" ..." if len(left_out) > 5 else "")
        return ToolResult(result.status, f"[not shown, this server does not read them: {shown}]\n"
                          + result.text, reason=result.reason, cut=result.cut)
    return result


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


def _environment(root: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "HOME", "XDG_CONFIG_HOME", "TMPDIR")
           if key in os.environ}
    return env | {
        "LC_ALL": "C.UTF-8", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat", "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none",
        # A repository above the root is not this server's business.
        "GIT_CEILING_DIRECTORIES": str(root.parent),
    }


class _Repository:
    def __init__(self, program: str, folder: Path, env: dict[str, str], keep: int) -> None:
        self.program, self.top, self.env, self.keep = program, folder, env, keep
        self._configure(_CONFIG)

    def _configure(self, config: Mapping[str, str]) -> None:
        self.env["GIT_CONFIG_COUNT"] = str(len(config))
        for at, (key, value) in enumerate(config.items()):
            self.env[f"GIT_CONFIG_KEY_{at}"] = key
            self.env[f"GIT_CONFIG_VALUE_{at}"] = value

    async def open(self, paths: Paths) -> None:
        """Find the repository, hold it against the roots, and switch off the
        programs its configuration names."""
        found = await self.run(["rev-parse", "--path-format=absolute", "--show-toplevel",
                                "--git-dir", "--git-common-dir"])
        lines = found.text.splitlines()
        if found.status != "ok" or len(lines) != 3:
            raise Wrong(f"there is no git repository at {paths.show(self.top) or '.'} (or its top "
                          f"folder is not inside {', '.join(map(str, paths.roots))}): "
                          f"{found.reason}")
        top, folder, common = (Path(os.path.realpath(line)) for line in lines)
        if not any(top.is_relative_to(root) for root in paths.roots) \
                or not self.top.is_relative_to(top):
            raise Refused("this repository's files are outside the folders this server reads")
        if not all(any(one.is_relative_to(root) for root in paths.roots)
                   for one in (folder, common)) and not _is_worktree(folder, common, top):
            raise Refused("this repository's .git leads outside the folders this server reads")
        named = await self.run(["config", "-z", "--name-only", "--get-regexp", _PROGRAMS])
        if named.status != "ok" and named.text:
            raise Wrong(f"its configuration cannot be read: {named.reason}")
        off = {key: "false" if key.endswith(".required") else ""
               for key in named.text.split("\0") if key}
        self._configure({**_CONFIG, **off})
        self.top = top

    async def has_commit(self, name: str) -> bool:
        found = await self.run(["rev-parse", "--verify", "--quiet", "--end-of-options",
                                f"{name}^{{commit}}"])
        return found.status == "ok"

    async def run(self, args: Sequence[str]) -> ToolResult:
        done = await procs.run([self.program, *args], cwd=self.top, env=self.env, keep=self.keep)
        if done.code == 0 or done.cut:
            return ToolResult("ok", done.out, cut=done.cut)
        return ToolResult("failed", done.out or done.err,
                          reason=done.err.strip().partition("\n")[0] or f"exit {done.code}")


def _is_worktree(folder: Path, common: Path, top: Path) -> bool:
    """git keeps the way back in a linked worktree's folder. A `.git` file
    that merely points at somebody else's repository has none."""
    try:
        back = (folder / "gitdir").read_text().strip()
    except (OSError, UnicodeDecodeError):
        return False
    return folder.parent == common / "worktrees" and Path(os.path.realpath(back)) == top / ".git"
