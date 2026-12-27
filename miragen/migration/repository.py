"""What of a git repository's own data may travel.

A `.git` directory can start programs (hooks, many settings), hold passwords
(settings, addresses) and depend on data elsewhere. An agent writes it on the source,
and anyone may have made it on the target. So this names what may travel, and both
sides apply the same rules.

git itself runs only on a private copy, which has nothing but what passed: no hook, no
setting that starts a program, no pipe that never answers. A file that somebody
changes meanwhile changes neither what git reads nor what is carried.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from miragen.migration.errors import CannotCarry, quoted
from miragen.migration.secrets import (
    Finding,
    SecretScan,
    is_credential_path,
    may_be_credential,
)
from miragen.migration.streams import Slice

# ── Names ─────────────────────────────────────────────────────────────────────

_HEX = r"(?:[0-9a-f]{40}|[0-9a-f]{64})"
_OBJECT = (r"(?:[0-9a-f]{2}/(?:[0-9a-f]{38}|[0-9a-f]{62})"
           rf"|pack/pack-{_HEX}\.(?:pack|idx|rev|bitmap|mtimes|keep))")
_PLAIN = r"(?!\.)[^/]+(?<!\.lock)"  # as in the name of a branch
# Inside .git, what may travel. The rest stays, and is listed.
_TRAVELS = re.compile("|".join((
    r"(?:[A-Z_]+_)?HEAD", r"MERGE_MSG", r"MERGE_MODE",
    r"index", rf"sharedindex\.{_HEX}", r"packed-refs", r"shallow",
    r"config",  # as clean_config leaves it
    rf"(?:refs|logs)(?:/{_PLAIN})*",
    r"info(?:/(?:exclude|attributes|sparse-checkout))?",
    rf"(?:rebase-merge|rebase-apply|sequencer)(?:/{_PLAIN})?",
    r"objects(?:/(?:pack|info|[0-9a-f]{2}))?",  # what is in info/, git can make again
    rf"(?P<object>objects/{_OBJECT})",
)))
# And what the repository does not work without, though it is somewhere else.
_ELSEWHERE = {
    "modules": "it has submodules",
    "worktrees": "it has linked worktrees",
    "commondir": "it is a linked worktree",
    "gitdir": "it is a linked worktree",
    "config.worktree": "it has settings per worktree",
    "objects/info/alternates": "it borrows objects from another repository",
    "objects/info/http-alternates": "it borrows objects from another repository",
}
_TODO = "rebase-merge/git-rebase-todo"
_RUNS = re.compile(rb"^[ \t]*(?:exec|x)", re.MULTILINE)  # no other command starts like that


def travels(inside: str) -> bool:
    """`inside`: a path relative to .git."""
    if why := _ELSEWHERE.get(inside.lower()):
        raise CannotCarry(f"{why}, which is not supported ({quoted([inside])} in .git)")
    return _TRAVELS.fullmatch(inside) is not None


def is_object(inside: str) -> bool:
    """git's compressed data. A local clone shares it by hard links."""
    match = _TRAVELS.fullmatch(inside)
    return match is not None and match["object"] is not None


def may_name_addresses(inside: str) -> bool:
    """`git pull <address>` writes the address, with its password, into the log."""
    return inside.startswith("logs/") or inside.endswith("HEAD")


def check_packs(inside: Iterable[str], where: str) -> None:
    """`inside`: every path in one .git."""
    packs = {name for name in inside if name.startswith("objects/pack/")}
    for pack in packs:
        if pack.endswith(".pack") and pack.removesuffix(".pack") + ".idx" not in packs:
            raise CannotCarry(f"{where}: a pack without its index cannot be searched ({pack}); "
                              "run git index-pack on it, or delete it")


def check_content(inside: str, raw: bytes, where: str) -> None:
    """For the files whose content can start a program. Raises CannotCarry when it does."""
    if inside == "config" and clean_config(raw, where)[0] != raw:
        raise CannotCarry(f"{where}: it has settings that do not travel")
    if inside == _TODO and _RUNS.search(raw):
        raise CannotCarry(f"{where}: a rebase is in progress that would run commands; "
                          "finish or abort the rebase first")


def has_content_rules(inside: str) -> bool:
    return inside in ("config", _TODO)


# ── Settings ──────────────────────────────────────────────────────────────────

_KEEP = re.compile(
    r"core\.(?:repositoryformatversion|filemode|bare|logallrefupdates|ignorecase|"
    r"precomposeunicode|symlinks|autocrlf|eol|safecrlf)"
    r"|extensions\.objectformat"
    r"|user\.(?:name|email)|init\.defaultbranch"
    r"|branch\..+\.(?:remote|merge|rebase|pushremote)"
    r"|remote\..+\.(?:url|pushurl|fetch|push|tagopt|prune)", re.DOTALL)
# No helper programs (`ext::sh -c ...`), nothing that reads as an option, and no place
# for a password: not before an @, not in a query. `user@host:path` is ssh's own form.
_ADDRESS = re.compile(
    r"(?:https?|git)://[^\s@?]+|ssh://(?:[A-Za-z0-9._-]+@)?[^\s@?]+"
    r"|(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9.-]*:(?!:)(?!//)[^\s@?]*|/[^\s?]*")
_REMOTE_NAME = re.compile(r"\.|[A-Za-z0-9_][A-Za-z0-9_./-]*")
_LOOKS_LIKE_ADDRESS = re.compile(r"://|:.*@|@.*:", re.DOTALL)


def clean_config(raw: bytes, where: str) -> tuple[bytes, list[str]]:
    """The settings that may travel, and the names of the others. Cleaning a clean
    config changes nothing, which is how the target checks one."""
    # From its standard input git does follow an include, unless told not to.
    listed = _git(["config", "--file", "-", "--no-includes", "--null", "--list"], where,
                  time.monotonic() + 30, stdin=raw)
    lines: list[str] = []
    dropped: list[str] = []
    section = None
    for item in listed.decode("utf-8", "surrogateescape").split("\0")[:-1]:
        key, _, value = item.partition("\n")
        head, _, name = key.rpartition(".")
        top, has_sub, sub = head.partition(".")
        if top == "extensions" and not _KEEP.fullmatch(key):
            raise CannotCarry(f"{where}: the repository uses {quoted([key])}, which is not supported")
        if key == "core.bare" and value.lower() not in ("false", "no", "off", "0"):
            raise CannotCarry(f"{where}: it is a bare repository")
        if not (_KEEP.fullmatch(key) and value and not _LOOKS_LIKE_ADDRESS.search(sub)
                and _value_travels(name, value)):
            dropped.append(_shown(top, sub, name))
            continue
        if head != section:
            section = head
            lines.append(f'[{top} "{_escape(sub)}"]' if has_sub else f"[{top}]")
        value = _escape(value).replace("\n", "\\n")
        lines.append(f'\t{name} = "{value}"')
    return "".join(line + "\n" for line in lines).encode("utf-8", "surrogateescape"), dropped


def _value_travels(name: str, value: str) -> bool:
    if name in ("url", "pushurl"):
        return _ADDRESS.fullmatch(value) is not None
    if name in ("remote", "pushremote"):  # `git push -u <address>` stores the address
        return any(form.fullmatch(value) for form in (_REMOTE_NAME, _ADDRESS))
    return True


def _shown(top: str, sub: str, name: str) -> str:
    # An address with a password, as `url.<address>.insteadof`, is how an agent is often
    # given access.
    if "://" in sub or "@" in sub:
        sub = "<address>"
    return quoted([".".join(part for part in (top, sub, name) if part)])[1:-1]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


# ── Running git ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GitLimits:
    seconds: float = 300                 # from the start of a capture until git is done
    objects: int = 1_000_000
    unpacked_bytes: int = 16 << 30       # 1 MiB on the disk can be 1 GiB of zeros
    other_than_file_bytes: int = 16 << 20  # git reads commits and trees into memory
    paths_in_history: int = 5_000_000


@dataclass
class _Trees:
    """What the paths of the history can be worked out from."""

    commits: dict[bytes, bytes] = field(default_factory=dict)  # commit -> its tree
    # tree -> (name, what it names, whether that is a directory), and only of
    # directories and of names that may be a credential's.
    trees: dict[bytes, list[tuple[str, bytes, bool]]] = field(default_factory=dict)

    def add(self, oid: bytes, kind: str, body: bytes) -> None:
        if kind == "commit":
            self.commits[oid] = bytes.fromhex(body[5:body.index(b"\n")].decode())  # `tree <id>`
        if kind == "tree":
            held, at = self.trees.setdefault(oid, []), 0
            while at < len(body):
                space, end = body.index(b" ", at), body.index(b"\0", at)
                name = body[space + 1:end].decode("utf-8", "backslashreplace")
                is_directory = body[at:space] == b"40000"
                at = end + 1 + len(oid)
                if is_directory or may_be_credential(name):
                    held.append((name, body[end + 1:at], is_directory))


class Repository:
    """The private copy `git_dir` of the repository at `work`, called `name` in
    messages. `deadline` is one for all of git's work."""

    def __init__(self, git_dir: Path, work: Path, name: str, deadline: float,
                 limits: GitLimits) -> None:
        self._git_dir, self._work, self._name = git_dir, work, name
        self._deadline, self._limits = deadline, limits

    def ignored(self) -> list[str]:
        """What git ignores. A directory it ignores as a whole is one entry."""
        return [name.rstrip("/") for name in self._names(
            ["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"])]

    def tracked(self) -> list[str]:
        return self._names(["ls-files", "-z"])

    def search(self, scan: SecretScan) -> tuple[list[Finding], dict[str, str]]:
        """Looks into every object, also those that no branch reaches. Second: each
        path in the history that has a credential's name, and one commit that has it
        ("" when no commit does)."""
        findings: list[Finding] = []
        found = _Trees()
        self._check_sizes()
        with self._objects("--batch", "--buffer") as (out, headers):
            for oid, kind, size in headers:
                where = f"{self._name}: git object {oid}"
                if kind == "blob":
                    findings += scan.stream(where, Slice(out, size))
                else:
                    body = out.read(size)
                    findings += scan.content(where, body)
                    try:
                        found.add(bytes.fromhex(oid), kind, body)
                    except ValueError:
                        raise CannotCarry(f"{where} is broken") from None
                out.read(1)
        return findings, self._credential_paths(found)

    def _check_sizes(self) -> None:
        count = total = 0
        with self._objects("--batch-check") as (_, headers):
            for _oid, kind, size in headers:
                count, total = count + 1, total + size
                if count > self._limits.objects or total > self._limits.unpacked_bytes or (
                        kind != "blob" and size > self._limits.other_than_file_bytes):
                    raise CannotCarry(f"{self._name}: its git objects are too many or too large")

    def _credential_paths(self, found: _Trees) -> dict[str, str]:
        paths: dict[str, str] = {}
        seen: set[tuple[bytes, str]] = set()

        def walk(root: bytes, commit: str) -> None:
            ahead = [(root, "")]
            while ahead:
                tree, prefix = ahead.pop()
                if (tree, prefix) in seen:
                    continue
                seen.add((tree, prefix))
                if len(seen) > self._limits.paths_in_history:
                    raise CannotCarry(f"{self._name}: its history has too many paths")
                for name, oid, is_directory in found.trees.get(tree, ()):
                    path = prefix + name
                    if is_credential_path(path):
                        paths.setdefault(path, commit)
                    elif is_directory:
                        ahead.append((oid, path + "/"))

        for commit, tree in sorted(found.commits.items()):
            walk(tree, commit.hex())
        # Trees of no commit: something was staged and then not committed.
        reached = {tree for tree, _ in seen}
        reached |= {oid for held in found.trees.values() for _, oid, _ in held}
        for tree in sorted(found.trees.keys() - reached):
            walk(tree, "")
        return paths

    def _names(self, args: Sequence[str]) -> list[str]:
        out = _git([f"--git-dir={self._git_dir}", *args], self._name, self._deadline, cwd=self._work)
        return [os.fsdecode(name) for name in out.split(b"\0") if name]

    @contextmanager
    def _objects(self, *batch: str) -> Iterator[tuple[BinaryIO, Iterator[tuple[str, str, int]]]]:
        """git's output about every object, and an iterator that reads the next header
        from it. Whoever iterates reads what follows the header in between."""
        # Without the setting git unpacks a file of up to 512 MiB in memory.
        command = ["git", "-c", "core.bigFileThreshold=8m", f"--git-dir={self._git_dir}",
                   "cat-file", "--batch-all-objects", "--unordered", *batch]

        def headers(out: BinaryIO) -> Iterator[tuple[str, str, int]]:
            while header := out.readline():
                fields = header.decode("ascii", "replace").split()
                if len(fields) != 3:
                    raise CannotCarry(f"{self._name}: a git object is missing or broken")
                yield fields[0], fields[1], int(fields[2])

        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env=_environ(), cwd="/") as git:
            timer = threading.Timer(max(0, self._deadline - time.monotonic()), git.kill)
            timer.start()
            try:
                yield git.stdout, headers(git.stdout)
            except BaseException as exc:
                git.kill()  # nobody reads from it any more, and it could wait for ever
                if not isinstance(exc, CannotCarry) or time.monotonic() < self._deadline:
                    raise
            finally:
                timer.cancel()
        if time.monotonic() >= self._deadline:
            raise CannotCarry(f"{self._name}: git took too long")
        if git.returncode:
            raise CannotCarry(f"{self._name}: git cannot read its objects")


def _environ() -> dict[str, str]:
    # Nothing of this process's own: GIT_DIR and the like lead elsewhere, and a user's
    # settings and ignore file are found through HOME. No git here has a use for the
    # network, and a repository may ask for it when an object is missing.
    return {"PATH": os.environ.get("PATH", os.defpath), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": ""}


def _git(args: Sequence[str], where: str, deadline: float, *, cwd: Path | str = "/",
         stdin: bytes = b"") -> bytes:
    try:
        done = subprocess.run(["git", *args], input=stdin, capture_output=True, env=_environ(),
                              cwd=cwd, timeout=max(0.01, deadline - time.monotonic()), check=False)
    except FileNotFoundError:
        raise CannotCarry("git is not installed, and the workspace has a repository") from None
    except subprocess.TimeoutExpired:
        raise CannotCarry(f"{where}: git took too long") from None
    if done.returncode:
        # Without git's own words: they can quote a line of the file.
        raise CannotCarry(f"{where}: git failed (exit {done.returncode})")
    return done.stdout
