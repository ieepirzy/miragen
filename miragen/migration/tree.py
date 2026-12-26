"""A directory as a listing plus file contents, and back.

`capture` reads a directory that an agent writes to. `Restore` writes one from a
listing that anyone may have made. Both apply the same rules (`check`), never
follow a link on the way, and keep every path inside the directory.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field

from miragen.migration.errors import CannotCarry
from miragen.migration.repository import (
    clean_config,
    ignored,
    scan_objects,
    tracked,
    why_elsewhere,
)
from miragen.migration.secrets import (
    Finding,
    SecretScan,
    is_credential_path,
    tracked_credential_file,
)
from miragen.migration.streams import Hashing

TREE_FORMAT = "miragen/tree/v1"

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_MAX_LINKS_FOLLOWED = 40

LeftOutReason = Literal["ignored_by_git", "credential_file", "git_hooks", "git_setting"]


@dataclass(frozen=True)
class Limits:
    bytes: int = 1 << 30
    entries: int = 100_000
    path_bytes: int = 1024
    depth: int = 100


DEFAULT_LIMITS = Limits()


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    kind: Literal["dir", "file", "link"]
    mode: int = Field(default=0, ge=0, le=0o777)  # links have none
    size: int = Field(default=0, ge=0)            # files
    sha256: str = Field(default="", pattern=r"^(?:[0-9a-f]{64})?$")  # files
    target: str = ""                              # links


class Tree(BaseModel):
    """Every path below the directory, sorted. Times and owners are not kept."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["miragen/tree/v1"] = TREE_FORMAT
    entries: list[Entry]

    def blobs(self) -> dict[str, int]:
        """sha256 -> size of each content, in the order a bundle has them."""
        return dict(sorted({e.sha256: e.size for e in self.entries if e.kind == "file"}.items()))


class LeftOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    reason: LeftOutReason


@dataclass
class Captured:
    tree: Tree
    left_out: list[LeftOut]
    findings: list[Finding]
    # sha256 -> opens the content again. It may have changed: whoever copies it
    # has to compare the hash.
    open: dict[str, Callable[[], BinaryIO]] = field(default_factory=dict)


# ── The rules, for a directory being read and for a listing somebody sent ─────


def check(entries: Sequence[Entry], limits: Limits = DEFAULT_LIMITS) -> None:
    """Raises CannotCarry unless every path stays inside and nothing in it can
    act by itself when git looks at it."""
    if len(entries) > limits.entries:
        raise CannotCarry(f"more than {limits.entries} files and directories")
    if sum(entry.size for entry in entries) > limits.bytes:
        raise CannotCarry(f"more than {limits.bytes} bytes")
    known: dict[str, Entry] = {}
    for entry in entries:
        _check_path(entry.path, limits)
        parent = entry.path.rpartition("/")[0]
        if parent and (parent not in known or known[parent].kind != "dir"):
            raise CannotCarry(f"{entry.path}: its directory is not listed before it")
        if entry.path in known:
            raise CannotCarry(f"{entry.path}: listed twice")
        known[entry.path] = entry
        if (entry.kind == "file") != bool(entry.sha256) or (entry.kind == "link") != bool(entry.target) \
                or (entry.kind != "file" and entry.size):
            raise CannotCarry(f"{entry.path}: the listing contradicts itself")
        _check_git(entry)
    for path in known:
        if {f"{path}/HEAD", f"{path}/objects", f"{path}/refs"} <= known.keys() \
                and PurePosixPath(path).name != ".git":
            raise CannotCarry(f"{path}: it is a bare repository")
    for entry in entries:
        if entry.kind == "link":
            _check_link(entry, known)


def _check_path(path: str, limits: Limits) -> None:
    parts = path.split("/")
    if not path or "\0" in path or any(part in ("", ".", "..") for part in parts):
        raise CannotCarry(f"{path!r}: not a plain relative path")
    try:
        size = len(path.encode())
    except UnicodeEncodeError:
        raise CannotCarry(f"{path!r}: the name is not UTF-8") from None
    if size > limits.path_bytes or len(parts) > limits.depth:
        raise CannotCarry(f"{path[:200]}: the path is too long")


def _check_git(entry: Entry) -> None:
    parts = entry.path.split("/")
    for index, part in enumerate(parts):
        if part.lower() != ".git":
            continue
        inside = "/".join(parts[index + 1:])
        if part != ".git":
            raise CannotCarry(f"{entry.path}: some systems take this for a .git directory")
        if not inside and entry.kind != "dir":
            raise CannotCarry(f"{entry.path}: a worktree or submodule; its repository is elsewhere")
        if inside and entry.kind == "link":
            raise CannotCarry(f"{entry.path}: a link inside a .git directory")
        if why := why_elsewhere(inside):
            raise CannotCarry(f"{entry.path}: {why}, which is not supported")
        if inside == "hooks" or inside.startswith("hooks/"):
            raise CannotCarry(f"{entry.path}: git hooks do not travel")


def _check_link(link: Entry, known: dict[str, Entry]) -> None:
    """Follows the link through the listing, as the system would."""
    at = link.path.split("/")[:-1]
    ahead = link.target.split("/")[::-1]
    if link.target.startswith("/") or "\0" in link.target:
        raise CannotCarry(f"{link.path}: a link to a place outside the workspace")
    followed = 0
    while ahead:
        part = ahead.pop()
        if part in ("", "."):
            continue
        if part == "..":
            if not at:
                raise CannotCarry(f"{link.path}: a link to a place outside the workspace")
            at.pop()
            continue
        at.append(part)
        passed = known.get("/".join(at))
        if passed is not None and passed.kind == "link":
            followed += 1
            if followed > _MAX_LINKS_FOLLOWED:
                return  # a circle: it leads nowhere, so not outside either
            if passed.target.startswith("/"):
                raise CannotCarry(f"{link.path}: a link to a place outside the workspace")
            at.pop()
            ahead += passed.target.split("/")[::-1]


# ── Reading ───────────────────────────────────────────────────────────────────


def capture(root: Path, *, scan: SecretScan, limits: Limits = DEFAULT_LIMITS) -> Captured:
    """What of `root` may travel. Raises CannotCarry when something that belongs
    to it cannot."""
    return _Reader(root, scan, limits).read()


class _Reader:
    def __init__(self, root: Path, scan: SecretScan, limits: Limits) -> None:
        self.root, self.scan, self.limits = root, scan, limits
        self.entries: list[Entry] = []
        self.left_out: list[LeftOut] = []
        self.findings: list[Finding] = []
        self.open: dict[str, Callable[[], BinaryIO]] = {}
        self.ignored: set[str] = set()
        self.tracked_credentials: set[str] = set()
        self.linked: Counter[tuple[int, int]] = Counter()
        self.names: dict[tuple[int, int], tuple[str, int]] = {}
        self.bytes = 0

    def read(self) -> Captured:
        with _directory(self.root, ()) as fd:
            self._directory(fd, ())
        for inode, (path, links) in self.names.items():
            if self.linked[inode] != links:
                raise CannotCarry(f"{path}: the same file has another name outside the workspace")
        entries = sorted(self.entries, key=lambda entry: entry.path.split("/"))
        check(entries, self.limits)
        return Captured(Tree(entries=entries), self.left_out, self.findings, self.open)

    def _directory(self, fd: int, at: tuple[str, ...]) -> None:
        if len(at) > self.limits.depth:
            raise CannotCarry(f"{'/'.join(at)[:200]}: the path is too long")
        names = sorted(os.listdir(fd))
        if ".git" in names:
            self._repository("/".join(at), fd)
        for name in names:
            path = "/".join((*at, name))
            _check_path(path, self.limits)
            if not self._leave(path):
                self._entry(fd, name, path, (*at, name))

    def _repository(self, repo: str, fd: int) -> None:
        if not stat.S_ISDIR(os.stat(".git", dir_fd=fd, follow_symlinks=False).st_mode):
            raise CannotCarry(f"{repo or '.'}/.git: a worktree or submodule; its repository is elsewhere")
        self.ignored |= ignored(self.root, repo)
        for path in tracked(self.root, repo):
            if is_credential_path(path):
                # Left out, it would look deleted.
                self.tracked_credentials.add(path)
                self.findings.append(tracked_credential_file(path))
        self.findings += scan_objects(self.root, repo, self.scan)

    def _leave(self, path: str) -> bool:
        reason: LeftOutReason | None = None
        inside = _inside_git(path)
        if inside is not None:
            reason = "git_hooks" if inside == "hooks" else None
        elif path in self.ignored:
            reason = "ignored_by_git"
        elif is_credential_path(path) and path not in self.tracked_credentials \
                and not any(kept.startswith(path + "/") for kept in self.tracked_credentials):
            reason = "credential_file"
        if reason:
            self.left_out.append(LeftOut(path=path, reason=reason))
        return reason is not None

    def _entry(self, fd: int, name: str, path: str, parts: tuple[str, ...]) -> None:
        if len(self.entries) >= self.limits.entries:
            raise CannotCarry(f"more than {self.limits.entries} files and directories")
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        mode = stat.S_IMODE(info.st_mode) & 0o777
        if stat.S_ISDIR(info.st_mode):
            self.entries.append(Entry(path=path, kind="dir", mode=mode))
            child = _open(name, _DIR, fd, path)
            try:
                self._directory(child, parts)
            finally:
                os.close(child)
        elif stat.S_ISLNK(info.st_mode):
            target = os.readlink(name, dir_fd=fd)
            _check_path(path, self.limits)
            self.entries.append(Entry(path=path, kind="link", target=target))
        elif stat.S_ISREG(info.st_mode):
            self._file(fd, name, path, parts, mode)
        else:
            raise CannotCarry(f"{path}: a socket, pipe or device")

    def _file(self, fd: int, name: str, path: str, parts: tuple[str, ...], mode: int) -> None:
        inside = _inside_git(path)
        with os.fdopen(_open(name, _READ, fd, path), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CannotCarry(f"{path}: it changed while it was read")
            in_objects = inside is not None and inside.startswith("objects/")
            if info.st_nlink > 1 and not in_objects:  # a local clone shares its objects
                self.linked[info.st_dev, info.st_ino] += 1
                self.names[info.st_dev, info.st_ino] = (path, info.st_nlink)
            if inside == "config":
                config, dropped = clean_config(source.read(), path)
                self.left_out += [LeftOut(path=f"{path}: {key}", reason="git_setting")
                                  for key in dropped]
                self._add(path, mode, config, lambda: io.BytesIO(config))
                return
            reader = Hashing(source, limit=self.limits.bytes - self.bytes, where=path)
            if in_objects:  # compressed: scan_objects has read them
                reader.copy()
            else:
                self.findings += self.scan.stream(path, reader)
        self._add(path, mode, reader, lambda: _reopen(self.root, parts))

    def _add(self, path: str, mode: int, content: Hashing | bytes,
             opener: Callable[[], BinaryIO]) -> None:
        if isinstance(content, bytes):
            sha256, size = hashlib.sha256(content).hexdigest(), len(content)
            self.findings += self.scan.content(path, content)
        else:
            sha256, size = content.hexdigest(), content.size
        self.bytes += size
        self.entries.append(Entry(path=path, kind="file", mode=mode, size=size, sha256=sha256))
        self.open.setdefault(sha256, opener)


def _inside_git(path: str) -> str | None:
    """The part of `path` after its last `.git/`; None when it is not in one."""
    _, found, inside = f"/{path}".rpartition("/.git/")
    return inside if found else None


def _open(name: str, flags: int, fd: int, path: str, mode: int = 0o600) -> int:
    try:
        return os.open(name, flags, mode, dir_fd=fd)
    except OSError as exc:
        # ELOOP, ENOTDIR, ENOENT: it was something else a moment ago.
        raise CannotCarry(f"{path}: cannot be opened ({exc.strerror})") from None


@contextmanager
def _directory(root: Path, parts: Sequence[str]) -> Iterator[int]:
    try:
        fd = os.open(root, _DIR)
    except OSError as exc:
        raise CannotCarry(f"{root.name}: not a plain directory ({exc.strerror})") from None
    try:
        for index, part in enumerate(parts):
            child = _open(part, _DIR, fd, "/".join(parts[:index + 1]))
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _reopen(root: Path, parts: tuple[str, ...]) -> BinaryIO:
    with _directory(root, parts[:-1]) as fd:
        return os.fdopen(_open(parts[-1], _READ, fd, "/".join(parts)), "rb")


# ── Writing ───────────────────────────────────────────────────────────────────


class Restore:
    """Makes a new directory from a listing. Call `blob` once per content, then
    `finish`. The directory is not usable before that, and must not exist yet."""

    def __init__(self, tree: Tree, root: Path, limits: Limits = DEFAULT_LIMITS) -> None:
        check(tree.entries, limits)
        self._root = root
        self._tree = tree
        self._files: dict[str, list[Entry]] = {}
        root.mkdir(mode=0o700)
        for entry in tree.entries:
            *parent, name = entry.path.split("/")
            if entry.kind == "dir":
                with _directory(root, parent) as fd:
                    os.mkdir(name, 0o700, dir_fd=fd)
            elif entry.kind == "file":
                self._files.setdefault(entry.sha256, []).append(entry)

    def blob(self, sha256: str, source: BinaryIO) -> None:
        first, *others = self._files.pop(sha256)
        self._write(first, source)
        if _inside_git(first.path) == "config" or any(_inside_git(o.path) == "config" for o in others):
            self._check_config(first)
        for other in others:
            with _reopen(self._root, tuple(first.path.split("/"))) as copy:
                self._write(other, copy)
        for entry in (first, *others):
            with _reopen(self._root, tuple(entry.path.split("/"))) as file:
                os.fchmod(file.fileno(), entry.mode)

    def finish(self) -> None:
        if self._files:
            raise CannotCarry(f"{len(self._files)} file contents are missing")
        for entry in self._tree.entries:  # links last: nothing above went through one
            if entry.kind == "link":
                *parent, name = entry.path.split("/")
                with _directory(self._root, parent) as fd:
                    os.symlink(entry.target, name, dir_fd=fd)
        for entry in reversed(self._tree.entries):
            if entry.kind == "dir":
                with _directory(self._root, entry.path.split("/")) as fd:
                    os.fchmod(fd, entry.mode)

    def _write(self, entry: Entry, source: BinaryIO) -> None:
        *parent, name = entry.path.split("/")
        reader = Hashing(source, limit=entry.size, where=entry.path)
        with _directory(self._root, parent) as fd, \
                os.fdopen(_open(name, _CREATE, fd, entry.path), "wb") as file:
            reader.copy(file)
        if (reader.hexdigest(), reader.size) != (entry.sha256, entry.size):
            raise CannotCarry(f"{entry.path}: the content is not what the listing says")

    def _check_config(self, entry: Entry) -> None:
        with _reopen(self._root, tuple(entry.path.split("/"))) as file:
            raw = file.read()
        if clean_config(raw, entry.path)[0] != raw:
            raise CannotCarry(f"{entry.path}: it has settings that do not travel")
