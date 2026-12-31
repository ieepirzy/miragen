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
import resource
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Collection, Iterable, Iterator, Sequence, Sized
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import BinaryIO

from miragen.migration.errors import CannotCarry, in_time, quoted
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
    r"objects(?:/(?:pack|info|[0-9a-f]{2}))?",  # what is in info/, git can make again
    rf"(?P<object>objects/{_OBJECT})",
)))
# With one of these the repository does not move at all. The first ones say where data is
# that it needs, and the last ones hold commands and names of programs, which git would
# run when the rebase goes on.
_STOPS = {
    "modules": "it has submodules, which is not supported. Delete this directory if no submodule "
               "is left",
    "worktrees": "it has linked worktrees, which is not supported",
    "commondir": "it is a linked worktree, which is not supported",
    "gitdir": "it is a linked worktree, which is not supported",
    "config.worktree": "it has settings per worktree, which is not supported",
    "objects/info/alternates": "it borrows objects from another repository, which is not supported",
    "objects/info/http-alternates": "it borrows objects from another repository, which is not supported",
    "rebase-merge": "a rebase is in progress; finish or abort it first",
    "rebase-apply": "a rebase or git am is in progress; finish or abort it first",
    "sequencer": "a series of cherry-picks or reverts is in progress; finish or abort it first",
}


# What git fsck ends with when it had that kind of complaint and no other.
_FSCK_OF_A_BRANCH = 2


def travels(inside: str, path: str = "") -> bool:
    """`inside`: a path relative to .git. `path`: the same for a message."""
    if why := _STOPS.get(inside.lower()):
        raise CannotCarry(f"{quoted([path or inside])}: {why}")
    return _TRAVELS.fullmatch(inside) is not None


def is_object(inside: str) -> bool:
    """git's compressed data. A local clone shares it by hard links."""
    match = _TRAVELS.fullmatch(inside)
    return match is not None and match["object"] is not None


def largest(inside: str, limits: GitLimits) -> int | None:
    """git reads everything but its objects in one piece."""
    if is_object(inside):
        return None
    if inside == "config" or inside.startswith("info/"):
        return limits.settings_bytes
    return limits.other_than_file_bytes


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


def check_config(raw: bytes, where: str) -> None:
    if clean_config(raw, where)[0] != raw:
        raise CannotCarry(f"{where}: it has settings that do not travel")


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
    """The settings that may travel, and the names of the others, without what stands in
    the middle of a name. Cleaning a clean config changes nothing, which is how the
    target checks one."""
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
            # The middle can be an address with a password, as in `url.<address>.insteadof`:
            # that is how an agent is often given access.
            dropped.append(".".join(part for part in (top, "<...>" if has_sub else "", name) if part))
            continue
        if head != section:
            section = head
            lines.append(f'[{top} "{_escape(sub)}"]' if has_sub else f"[{top}]")
        value = _escape(value).replace("\n", "\\n")
        lines.append(f'\t{name} = "{value}"')
    return "".join(line + "\n" for line in lines).encode("utf-8", "surrogateescape"), sorted(set(dropped))


def _value_travels(name: str, value: str) -> bool:
    if name in ("url", "pushurl"):
        return _ADDRESS.fullmatch(value) is not None
    if name in ("remote", "pushremote"):  # `git push -u <address>` stores the address
        return any(form.fullmatch(value) for form in (_REMOTE_NAME, _ADDRESS))
    return True


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


# ── Running git ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GitLimits:
    """1 MiB on the disk can be 1 GiB of zeros. Whatever git or the search has in memory
    as a whole has its own limit."""

    objects: int = 1_000_000
    unpacked_bytes: int = 16 << 30
    other_than_file_bytes: int = 16 << 20  # a commit, a directory, an index, a log
    delta_bytes: int = 128 << 20         # a file that is stored as a difference, or its base
    settings_bytes: int = 1 << 20        # config, or a .gitignore
    names_bytes: int = 64 << 20          # an index can have them in a short form
    directory_bytes: int = 128 << 20     # what _Trees keeps
    paths_in_history: int = 2_000_000
    path_bytes: int = 1024
    depth: int = 100
    listed: int = 100_000                # findings, and files with a credential's name


class _Trees:
    """What the paths of the history can be worked out from: of every directory the lines
    for directories and for the names that are looked for, as git has them."""

    def __init__(self, names: set[str], limit: int) -> None:
        self._names, self._left = names, limit
        self.commits: dict[bytes, bytes] = {}  # commit -> its tree
        self._trees: dict[bytes, bytes] = {}

    def add(self, oid: bytes, kind: str, body: bytes) -> None:
        if kind == "commit":
            self.commits[oid] = bytes.fromhex(body[5:body.index(b"\n")].decode())  # `tree <id>`
        if kind == "tree":
            kept = b"".join(line for name, _, is_directory, line in _lines(body, len(oid))
                            if is_directory or may_be_credential(name) or name in self._names)
            self._left -= len(kept)
            if self._left < 0:
                raise CannotCarry("its history has too many directories")
            if kept:
                self._trees[oid] = kept

    def __contains__(self, tree: bytes) -> bool:
        return tree in self._trees

    def below(self, tree: bytes) -> Iterator[tuple[str, bytes, bool]]:
        """Name, id, and whether it is a directory."""
        for name, oid, is_directory, _ in _lines(self._trees.get(tree, b""), len(tree)):
            yield name, oid, is_directory

    def of_no_commit(self, seen: set[bytes]) -> list[bytes]:
        """In no other directory and not in `seen`: something was staged and then not
        committed."""
        inner = {oid for tree in self._trees for _, oid, _ in self.below(tree) if oid in self}
        return sorted(self._trees.keys() - inner - seen)


def _lines(tree: bytes, size_of_id: int) -> Iterator[tuple[str, bytes, bool, bytes]]:
    at = 0
    while at < len(tree):
        space, end = tree.index(b" ", at), tree.index(b"\0", at)
        name = tree[space + 1:end].decode("utf-8", "backslashreplace")
        after = end + 1 + size_of_id
        yield name, tree[end + 1:after], tree[at:space] == b"40000", tree[at:after]
        at = after


@dataclass
class Searched:
    findings: list[Finding] = field(default_factory=list)
    # Each path in the history that has a credential's name, and one commit that has it,
    # "" when no commit does. Of a directory of credentials only the directory itself.
    credentials: dict[str, str] = field(default_factory=dict)
    in_history: set[str] = field(default_factory=set)  # of the paths that were asked for


class Repository:
    """The private copy `git_dir` of the repository at `work`, called `name` in
    messages. `deadline` is one for the whole capture."""

    def __init__(self, git_dir: Path, work: Path, name: str, deadline: float,
                 limits: GitLimits) -> None:
        self._git_dir, self._work, self._name = git_dir, work, name
        self._deadline, self._limits = deadline, limits

    def check(self) -> None:
        """Before anything else: raises CannotCarry unless the repository is whole, and
        git can work with it in a limited space."""
        count = total = 0
        large: set[str] = set()
        for oid, kind, size, base in self._sizes():
            count, total = count + 1, total + size
            if count > self._limits.objects or total > self._limits.unpacked_bytes or (
                    kind != "blob" and size > self._limits.other_than_file_bytes):
                raise CannotCarry(f"{self._name}: its git objects are too many or too large")
            if size > self._limits.delta_bytes:
                large.add(oid)
                self._check_delta(base is None)
        for _, _, _, base in self._sizes() if large else ():
            self._check_delta(base not in large)
        self._check_whole()

    def _check_delta(self, fine: bool) -> None:
        # git reads any other large file piece by piece, but one that it has to put
        # together, and what it is made from, it has in memory.
        if not fine:
            raise CannotCarry(f"{self._name}: a large file in its history is stored as a difference to "
                              "another; git -c core.bigFileThreshold=100m repack -adF stores "
                              "such files as a whole")

    def _sizes(self) -> Iterator[tuple[str, str, int, str | None]]:
        """Id, kind and size, and for an object that is stored as a difference to
        another the id of that one."""
        with self._objects("--batch-check=%(objectname) %(objecttype) %(objectsize) %(deltabase)",
                           fields=4) as (_, headers):
            for oid, kind, size, base in headers:
                yield oid, kind, int(size), base if base.strip("0") else None

    def _check_whole(self) -> None:
        """Whether everything is there that HEAD, a branch, a log, the index or a commit
        names."""
        args = [f"--git-dir={self._git_dir}", "-c", "core.commitGraph=false", "-c", "core.multiPackIndex=false",
                "fsck", "--connectivity-only", "--no-dangling", "--no-progress"]
        explained = False
        with _running(args, self._name, self._deadline, stderr=subprocess.STDOUT) as git:
            for line in git.stdout:
                if line.startswith((b"notice: ", b"warning: ")):
                    continue
                if line.startswith(b"fatal: Out of memory"):
                    raise CannotCarry(f"{self._name}: git needs too much memory for it")
                if not self._is_dangling_link(line):
                    raise self._not_whole()
                explained = True
        # And nothing else than that one, for example that something killed git.
        if git.returncode != (_FSCK_OF_A_BRANCH if explained else 0):
            raise self._not_whole()

    def _not_whole(self) -> CannotCarry:
        return CannotCarry(f"{self._name}: git objects that it needs are missing or broken; "
                           "git fsck names them")

    def _is_dangling_link(self, line: bytes) -> bool:
        """refs/remotes/origin/HEAD, when origin has no such branch any more. git calls
        that an error and works with it."""
        match = re.fullmatch(rb"error: (refs/[^:]+): invalid sha1 pointer 0+\n", line)
        if match is None:
            return False
        try:
            return (self._git_dir / os.fsdecode(match[1])).read_bytes().startswith(b"ref: ")
        except OSError:
            return False

    def tracked(self) -> list[str]:
        return self._names(["ls-files", "-z"])

    def ignored(self) -> list[str]:
        """What git ignores. A directory it ignores as a whole is one entry."""
        self._check_ignore_files_in_index()
        return [name.rstrip("/") for name in self._names(
            ["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"])]

    def _check_ignore_files_in_index(self) -> None:
        """A sparse checkout has some files only in the index, and git reads a .gitignore
        from there then, in one piece."""
        ids = {line.split()[2] for line in self._names(["ls-files", "-z", "-t", "-s"])
               if line.startswith("S ") and line.endswith(".gitignore")}
        for oid, _, size, _ in self._sizes() if ids else ():
            if oid in ids and size > self._limits.settings_bytes:
                raise CannotCarry(f"{self._name}: a .gitignore of {size} bytes")

    def search(self, scan: SecretScan, wanted: Collection[str] = ()) -> Searched:
        """Looks into every object, also those that no branch reaches. `wanted`: paths,
        to see which of them the history has."""
        result = Searched()
        trees = _Trees({path.rpartition("/")[2] for path in wanted}, self._limits.directory_bytes)
        with self._objects("--batch", "--buffer") as (out, headers):
            for oid, kind, size in headers:
                where = f"{self._name}: git object {oid}"
                if kind == "blob":
                    result.findings += scan.stream(where, Slice(out, int(size)))
                else:
                    body = out.read(int(size))
                    result.findings += scan.content(where, body)
                    try:
                        trees.add(bytes.fromhex(oid), kind, body)
                    except ValueError:
                        raise CannotCarry(f"{where} is broken") from None
                    except CannotCarry as exc:
                        raise CannotCarry(f"{self._name}: {exc}") from None
                out.read(1)
                self._check_length(result.findings)
        self._search_paths(trees, set(wanted), result)
        return result

    def _search_paths(self, trees: _Trees, wanted: set[str], result: Searched) -> None:
        looked: set[int] = set()  # hashes, because paths are long
        seen: set[bytes] = set()

        def is_new(tree: bytes, path: str) -> bool:
            looked_before = len(looked)
            looked.add(hash((tree, path)))
            seen.add(tree)
            if len(looked) > self._limits.paths_in_history:
                raise CannotCarry(f"{self._name}: its history has too many paths")
            return len(looked) > looked_before

        def walk(root: bytes, commit: str) -> None:
            ahead = [("", False, trees.below(root))] if is_new(root, "") else []
            while ahead:
                prefix, is_credential, below = ahead[-1]
                in_time(self._deadline, f"{self._name}: its history")
                if (entry := next(below, None)) is None:
                    ahead.pop()
                    continue
                name, oid, is_directory = entry
                path = prefix + name
                if path in wanted:
                    result.in_history.add(path)
                one = is_credential or (may_be_credential(name) and is_credential_path(path))
                if one and not is_credential and path not in result.credentials:
                    result.credentials[path] = commit
                    self._check_length(result.credentials)
                if is_directory and oid in trees and is_new(oid, path):
                    if len(path) > self._limits.path_bytes or len(ahead) >= self._limits.depth:
                        raise CannotCarry(f"{self._name}: its history has a path that is too long")
                    ahead.append((path + "/", one, trees.below(oid)))

        for commit, tree in sorted(trees.commits.items()):
            walk(tree, commit.hex())
        for tree in trees.of_no_commit(seen):
            walk(tree, "")

    def _check_length(self, found: Sized) -> None:
        if len(found) > self._limits.listed:
            raise CannotCarry(f"{self._name}: more than {self._limits.listed} places in its history to list")

    def _names(self, args: Sequence[str]) -> list[str]:
        with _running([f"--git-dir={self._git_dir}", *args], self._name, self._deadline, cwd=self._work) as git:
            out = git.stdout.read(self._limits.names_bytes + 1)
            if len(out) > self._limits.names_bytes:
                raise CannotCarry(f"{self._name}: the names of its files are too many or too long")
        _check_exit(git, self._name)
        return [os.fsdecode(name) for name in out.split(b"\0") if name]

    @contextmanager
    def _objects(self, *batch: str, fields: int = 3) -> Iterator[tuple[BinaryIO, Iterator[list[str]]]]:
        """git's output about every object, and an iterator that reads the next header
        from it. Whoever iterates reads what follows the header in between."""
        def headers(out: BinaryIO) -> Iterator[list[str]]:
            while header := out.readline():
                values = header.decode("ascii", "replace").split()
                if len(values) != fields:
                    raise CannotCarry(f"{self._name}: a git object is missing or broken")
                yield values

        # Without the setting git unpacks a file of up to 512 MiB in memory.
        args = ["-c", "core.bigFileThreshold=8m", f"--git-dir={self._git_dir}", "cat-file",
                "--batch-all-objects", "--unordered", *batch]
        with _running(args, self._name, self._deadline) as git:
            yield git.stdout, headers(git.stdout)
        if git.returncode:
            raise CannotCarry(f"{self._name}: git cannot read its objects")


def _environ() -> dict[str, str]:
    # Nothing of this process's own: GIT_DIR and the like lead elsewhere, and a user's
    # settings and ignore file are found through HOME. No git here has a use for the
    # network, and a repository may ask for it when an object is missing.
    return {"PATH": os.environ.get("PATH", os.defpath), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ALLOW_PROTOCOL": ""}


# For any one git. The limits above should keep it far below this.
_MEMORY = 1 << 30


@contextmanager
def _running(args: Sequence[str], where: str, deadline: float, *, cwd: Path | str = "/",
             stdin: int = subprocess.DEVNULL, stderr: int = subprocess.DEVNULL) \
        -> Iterator[subprocess.Popen[bytes]]:
    """git, which has ended when the block has: at the deadline, or at once if something
    goes wrong in the block, and with it whatever it started."""
    environ = _environ()
    if shutil.which("git", path=environ["PATH"]) is None:
        raise CannotCarry("git is not installed, and the workspace has a repository")
    # Linux ends git as well when this process is killed. It could wait for ever.
    command = [*(_PDEATHSIG if _has_pdeathsig(environ["PATH"]) else ()), "git", *args]
    with subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=stderr, env=environ,
                          cwd=cwd, process_group=0) as git:
        if hasattr(resource, "prlimit"):  # Linux
            with suppress(ProcessLookupError):
                resource.prlimit(git.pid, resource.RLIMIT_DATA, (_MEMORY, _MEMORY))
        timer = threading.Timer(max(0, deadline - time.monotonic()), _kill, [git])
        timer.start()
        try:
            yield git
            git.stdout.close()
            git.wait()
        except BaseException as exc:
            _kill(git)
            # What git wrote ends anywhere at the deadline, and then this only looks broken.
            if not isinstance(exc, CannotCarry) or time.monotonic() < deadline:
                raise
        finally:
            timer.cancel()
    in_time(deadline, f"{where}: git")


_PDEATHSIG = ("setpriv", "--pdeathsig", "KILL")


@cache
def _has_pdeathsig(path: str) -> bool:
    # Another setpriv than that of util-linux may not know the option.
    return shutil.which("setpriv", path=path) is not None and subprocess.run(
        [*_PDEATHSIG, "true"], env={"PATH": path}, stdin=subprocess.DEVNULL,
        capture_output=True, check=False).returncode == 0


def _kill(git: subprocess.Popen[bytes]) -> None:
    if git.poll() is None:  # else its number can be another process's by now
        os.killpg(git.pid, signal.SIGKILL)


def _git(args: Sequence[str], where: str, deadline: float, *, cwd: Path | str = "/",
         stdin: bytes = b"") -> bytes:
    with _running(args, where, deadline, cwd=cwd, stdin=subprocess.PIPE) as git:
        out, _ = git.communicate(stdin)
    _check_exit(git, where)
    return out


def _check_exit(git: subprocess.Popen[bytes], where: str) -> None:
    if git.returncode:
        # Without git's own words: they can quote a line of a file.
        raise CannotCarry(f"{where}: git failed (exit {git.returncode})")
