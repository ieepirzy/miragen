"""A directory as a listing plus file contents, and back.

`capture` reads a directory that an agent writes to. `Restore` writes one from a
listing that anyone may have made. Both apply the same rules (`check`), never
follow a link on the way, and keep every path inside the directory.
"""

from __future__ import annotations

import io
import os
import re
import stat
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, FailFast, Field

from miragen.migration.at_rest import AtRest
from miragen.migration.errors import CannotCarry, quoted
from miragen.migration.repository import (
    GitLimits,
    Repository,
    check_config,
    check_packs,
    clean_config,
    is_object,
    largest,
    may_name_addresses,
    travels,
)
from miragen.migration.secrets import (
    Finding,
    SecretScan,
    credential_file,
    is_credential_path,
)
from miragen.migration.streams import Hashing

TREE_FORMAT = "miragen/tree/v1"
MAX_ENTRIES = 100_000

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_MAX_LINKS_FOLLOWED = 40
_OUTSIDE = "a link to a place outside the workspace"
# Some file systems leave these out when they compare names.
_IGNORABLE = dict.fromkeys(
    [*range(0x200C, 0x2010), *range(0x202A, 0x202F), *range(0x206A, 0x2070), 0xFEFF])

LeftOutReason = Literal["ignored_by_git", "credential_file", "git_hooks", "git_other", "git_setting"]


@dataclass(frozen=True)
class Limits:
    bytes: int = 1 << 30
    entries: int = MAX_ENTRIES
    path_bytes: int = 1024
    name_bytes: int = 255
    target_bytes: int = 4095
    depth: int = 100
    link_steps: int = 5_000_000  # to follow every link through the listing
    seen: int = 1_000_000        # files and directories, with those that stay behind
    seconds: float = 600         # for a whole capture
    git: GitLimits = field(default_factory=GitLimits)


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
    """Every path below the directory, sorted. Not kept: times, owners, extended
    attributes, the mode of the directory itself, and that two files are one."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["miragen/tree/v1"] = TREE_FORMAT
    entries: Annotated[list[Entry], Field(max_length=MAX_ENTRIES), FailFast()]

    def blobs(self) -> dict[str, int]:
        """sha256 -> size of each content, in the order a bundle has them."""
        return dict(sorted({e.sha256: e.size for e in self.entries if e.kind == "file"}.items()))


class LeftOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    reason: LeftOutReason
    # The file did not stay behind then: git's history has it, or one below it.
    still_in_history: bool = False


@dataclass
class Captured:
    tree: Tree
    left_out: list[LeftOut]
    findings: list[Finding]
    # sha256 -> opens the content again. Outside .git it may have changed: whoever
    # copies it has to compare the hash.
    open: dict[str, Callable[[], BinaryIO]] = field(default_factory=dict)


# ── The rules, for a directory being read and for a listing somebody sent ─────


def check(entries: Sequence[Entry], limits: Limits = DEFAULT_LIMITS, *,
          ignores_case: bool = False) -> None:
    """Raises CannotCarry unless every path stays inside and nothing in it can
    act by itself when git looks at it. `ignores_case`: the entries are for a file
    system that does."""
    if len(entries) > limits.entries:
        raise CannotCarry(f"more than {limits.entries} files and directories")
    if sum(entry.size for entry in entries) > limits.bytes:
        raise CannotCarry(f"more than {limits.bytes} bytes")
    root = _Node(None, None)
    nodes = {"": root}
    git: dict[str, list[str]] = {}
    for entry in entries:
        path = quoted([entry.path])
        _check_path(entry.path, limits)
        above, _, name = entry.path.rpartition("/")
        parent = nodes.get(above)
        if parent is None or (parent.entry and parent.entry.kind != "dir"):
            raise CannotCarry(f"{path}: its directory is not listed before it")
        if name in parent.children:
            raise CannotCarry(f"{path}: listed twice")
        if (entry.kind == "file") != bool(entry.sha256) or (entry.kind == "link") != bool(entry.target) \
                or (entry.kind != "file" and entry.size) or (entry.kind == "link" and entry.mode):
            raise CannotCarry(f"{path}: the listing contradicts itself")
        in_git = _check_git(entry, git, limits)
        folded = _fold(name)
        if folded in parent.folded and (ignores_case or in_git):
            raise CannotCarry(f"{path}: another name there differs only in case or accents")
        nodes[entry.path] = parent.children[name] = parent.folded[folded] = _Node(entry, parent)
    for path, inside in git.items():
        check_packs(inside, quoted([path]))
    for path, node in nodes.items():
        # As git decides it. It would read the settings there.
        if "head" in node.folded and ("commondir" in node.folded or {"objects", "refs"} <= node.folded.keys()) \
                and path.rpartition("/")[2] != ".git":
            raise CannotCarry(f"{quoted([path or '.'])}: it is a git directory by another name")
    steps = limits.link_steps
    for node in nodes.values():
        if node.entry and node.entry.kind == "link":
            steps = _follow(node, node.entry, root, limits, steps)


class _Node:
    __slots__ = ("children", "entry", "folded", "parent")

    def __init__(self, entry: Entry | None, parent: _Node | None) -> None:
        self.entry, self.parent = entry, parent
        self.children: dict[str, _Node] = {}
        self.folded: dict[str, _Node] = {}


def _fold(name: str) -> str:
    """The same for two names that some file system takes for one."""
    return unicodedata.normalize("NFC", name.translate(_IGNORABLE)).casefold()


def _check_path(path: str, limits: Limits) -> None:
    parts = path.split("/")
    if "\0" in path or any(part in ("", ".", "..") for part in parts):
        raise CannotCarry(f"{quoted([path])}: not a plain relative path")
    if _bytes(path) > limits.path_bytes or len(parts) > limits.depth \
            or max(map(_bytes, parts)) > limits.name_bytes:
        raise CannotCarry(f"{quoted([path])}: the path is too long")


def _bytes(text: str) -> int:
    try:
        return len(text.encode())
    except UnicodeEncodeError:
        raise CannotCarry(f"{quoted([text])}: this is not UTF-8") from None


def _check_git(entry: Entry, git: dict[str, list[str]], limits: Limits) -> bool:
    """Whether it is in a .git directory. Adds it to those of `git`, by that
    directory."""
    path = quoted([entry.path])
    parts = entry.path.split("/")
    in_git = False
    for index, part in enumerate(parts):
        if part != ".git":
            if _is_like_git(part):
                raise CannotCarry(f"{path}: some systems take this for a .git directory")
            continue
        in_git = True
        inside = "/".join(parts[index + 1:])
        if not inside:
            if entry.kind != "dir":
                raise CannotCarry(f"{path}: a worktree or submodule; its repository is elsewhere")
            continue
        if entry.kind == "link":
            raise CannotCarry(f"{path}: a link inside a .git directory")
        if not travels(inside, entry.path):
            raise CannotCarry(f"{path}: this part of a .git directory does not travel")
        if (most := largest(inside, limits.git)) is not None and entry.size > most:
            raise CannotCarry(f"{path}: more than {most} bytes")
        git.setdefault("/".join(parts[:index + 1]), []).append(inside)
    return in_git


def _is_like_git(name: str) -> bool:
    # On NTFS: endings that do not count, a stream of a directory, and its short name.
    folded = _fold(name).partition(":")[0].rstrip(" .")
    return folded == ".git" or re.fullmatch(r"git~[0-9]+", folded) is not None


def _follow(link: _Node, entry: Entry, root: _Node, limits: Limits, steps: int) -> int:
    """Follows a link through the listing, as the system would. Returns how many of
    `steps` are left."""
    if "\0" in entry.target or _bytes(entry.target) > limits.target_bytes:
        raise CannotCarry(f"{quoted([entry.path])}: this is not a target of a link")
    at, beyond = link.parent, 0  # the last place that is listed, and how far after it
    ahead = [entry.target]
    followed = 0
    parts: list[str] = []
    while ahead or parts:
        if ahead:
            target = ahead.pop()
            if target.startswith("/"):
                raise CannotCarry(f"{quoted([entry.path])}: {_OUTSIDE}")
            parts += target.split("/")[::-1]
        part = parts.pop()
        steps -= 1
        if steps < 0:
            raise CannotCarry("the links lead through each other too often")
        if part in ("", "."):
            continue
        if part == "..":
            if beyond:
                beyond -= 1
            elif at is root:
                raise CannotCarry(f"{quoted([entry.path])}: {_OUTSIDE}")
            else:
                at = at.parent
            continue
        found = None if beyond else at.children.get(part) or at.folded.get(_fold(part))
        if found is None:
            beyond += 1
        elif found.entry.kind == "link":
            followed += 1
            if followed > _MAX_LINKS_FOLLOWED:
                return steps  # a circle: it leads nowhere, so not outside either
            ahead.append(found.entry.target)
        else:
            at = found
    return steps


# ── Reading ───────────────────────────────────────────────────────────────────


def capture(root: Path, *, scan: SecretScan, private: Path,
            limits: Limits = DEFAULT_LIMITS) -> Captured:
    """What of `root` may travel. Raises CannotCarry when something that belongs
    to it cannot. `private`: an empty directory that the agent cannot write to. The
    git data in the result is there, so it has to stay until the last content is read.

    **It holds the whole history. The caller deletes it in every case**, also after a
    refusal, and deletes what is left of earlier exports when it starts: after a crash
    nobody else can."""
    return _Reader(root, scan, private, limits).read()


class _Reader:
    def __init__(self, root: Path, scan: SecretScan, private: Path, limits: Limits) -> None:
        self.root, self.scan, self.private, self.limits = root, scan, private, limits
        self.deadline = time.monotonic() + limits.seconds
        self.entries: list[Entry] = []
        self.left_out: list[LeftOut] = []
        self.findings: list[Finding] = []
        self.open: dict[str, Callable[[], BinaryIO]] = {}
        self.ignored: set[str] = set()
        self.tracked_credentials: set[str] = set()  # and the directories they are in
        self.credentials: set[str] = set()  # every path that looks like one
        self.in_history: set[str] = set()
        self.secret_name = ""  # of a file whose name has a value of the environment in it
        self.repositories = 0
        self.linked: Counter[tuple[int, int]] = Counter()
        self.names: dict[tuple[int, int], tuple[str, int]] = {}
        self.bytes = 0

    def read(self) -> Captured:
        with _directory(self.root, ()) as fd:
            try:
                before = AtRest(self.root, most=self.limits.seen, deadline=self.deadline, look=self._look)
                try:
                    captured = self._read(fd)
                except CannotCarry:
                    if time.monotonic() < self.deadline:
                        before.check()  # if it changed, then that is the reason
                    raise
                before.check()
            except CannotCarry:
                if self.secret_name:  # which any message about a file may quote
                    raise CannotCarry(
                        f"{quoted([self.secret_name])}: a file has this in its name. The export stopped "
                        "for another reason, which is shown once that is gone: rename the file, or "
                        "change the value if it is a credential") from None
                raise
        return captured

    def _look(self, path: str, info: os.stat_result) -> None:
        """git reads a few files from the workspace itself, as a whole: what to ignore,
        and whether a directory in it is another repository. For a pipe it would wait."""
        limit = self.limits.git.settings_bytes
        if (shown := self.scan.without_live_values(path)) != path:
            self.secret_name = shown
        if is_credential_path(path):
            self.credentials.add(path)
        name = path.rpartition("/")[2].lower()
        if name == ".git" and not stat.S_ISDIR(info.st_mode):
            # A worktree or submodule. If git ignores the place, it is fine and stays behind.
            repository = _led_to(self.root / path, path, limit)
            _check_for_git(repository / "HEAD", path, None)
            _check_for_git(repository / "commondir", path, limit)
        if name in (".gitignore", "head", "commondir"):
            _check_for_git(self.root / path, path, None if name == "head" else limit)

    def _read(self, fd: int) -> Captured:
        self._directory(fd, ())
        for inode, (path, links) in self.names.items():
            if self.linked[inode] != links:
                raise CannotCarry(f"{quoted([path])}: the same file has another name outside the workspace")
        entries = sorted(self.entries, key=lambda entry: entry.path.split("/"))
        check(entries, self.limits)
        tree = Tree(entries=entries)
        for item in self.left_out:
            item.still_in_history = item.path in self.in_history
        listed = [tree.model_dump_json(), *(item.model_dump_json() for item in self.left_out)]
        self.findings += self.scan.content("the names in the workspace", "\n".join(listed).encode())
        # The index has a name twice: in its file, and in the names that git reads there.
        return Captured(tree, self.left_out, list(dict.fromkeys(self.findings)), self.open)

    def _directory(self, fd: int, at: tuple[str, ...]) -> None:
        names = sorted(os.listdir(fd))
        if ".git" in names:
            self._repository(fd, at)
            names.remove(".git")
        for name in names:
            path = "/".join((*at, name))
            if not self._stays(path):
                self._entry(fd, name, (*at, name))

    def _stays(self, path: str) -> bool:
        if path in self.ignored:
            return self._leave(path, "ignored_by_git")
        if path in self.credentials and path not in self.tracked_credentials:
            return self._leave(path, "credential_file")
        return False

    def _leave(self, path: str, reason: LeftOutReason) -> bool:
        if len(self.left_out) >= self.limits.entries:
            raise CannotCarry(f"more than {self.limits.entries} files stay behind")
        _bytes(path)
        self.left_out.append(LeftOut(path=path, reason=reason))
        return True

    def _entry(self, fd: int, name: str, parts: tuple[str, ...]) -> None:
        path = "/".join(parts)
        _check_path(path, self.limits)
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            self._add(Entry(path=path, kind="dir", mode=_mode(info)))
            with _below(fd, name, path) as child:
                self._directory(child, parts)
        elif stat.S_ISLNK(info.st_mode):
            self._add(Entry(path=path, kind="link", target=os.readlink(name, dir_fd=fd)))
        elif stat.S_ISREG(info.st_mode):
            self._file(fd, name, parts)
        else:
            raise CannotCarry(f"{quoted([path])}: a socket, pipe or device")

    def _add(self, entry: Entry) -> None:
        if len(self.entries) >= self.limits.entries:
            raise CannotCarry(f"more than {self.limits.entries} files and directories")
        self.entries.append(entry)

    def _file(self, fd: int, name: str, parts: tuple[str, ...]) -> None:
        path = "/".join(parts)
        with self._opened(fd, name, path, shared=False) as (source, mode):
            reader = Hashing(source, limit=self.limits.bytes - self.bytes, where=quoted([path]),
                             deadline=self.deadline)
            self.findings += self.scan.stream(path, reader)
        self._content(path, mode, reader, lambda: _reopen(self.root, parts))

    @contextmanager
    def _opened(self, fd: int, name: str, path: str, *, shared: bool) -> Iterator[tuple[BinaryIO, int]]:
        """`shared`: another name for it elsewhere is fine."""
        with os.fdopen(_open(name, _READ, fd, path), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CannotCarry(f"{quoted([path])}: it changed while it was read")
            if info.st_nlink > 1 and not shared:
                self.linked[info.st_dev, info.st_ino] += 1
                self.names[info.st_dev, info.st_ino] = (path, info.st_nlink)
            yield source, _mode(info)

    def _content(self, path: str, mode: int, reader: Hashing, opener: Callable[[], BinaryIO]) -> None:
        self.bytes += reader.size
        self._add(Entry(path=path, kind="file", mode=mode, size=reader.size, sha256=reader.hexdigest()))
        self.open.setdefault(reader.hexdigest(), opener)

    # .git: first a private copy of what may travel, then git reads that.

    def _repository(self, fd: int, at: tuple[str, ...]) -> None:
        info = os.stat(".git", dir_fd=fd, follow_symlinks=False)
        where = "/".join((*at, ".git"))
        if not stat.S_ISDIR(info.st_mode):
            raise CannotCarry(f"{quoted([where])}: a worktree or submodule; its repository is elsewhere")
        copy = self.private / str(self.repositories)
        self.repositories += 1
        copy.mkdir(mode=0o700)
        self._add(Entry(path=where, kind="dir", mode=_mode(info)))
        with _below(fd, ".git", where) as child:
            self._git_directory(child, where, (), copy)
        if (copy / "objects/pack").is_dir():
            check_packs([f"objects/pack/{name}" for name in os.listdir(copy / "objects/pack")], quoted([where]))
        git = Repository(copy, self.root.joinpath(*at), quoted([where]), self.deadline, self.limits.git)
        git.check()
        prefix = "".join(part + "/" for part in at)
        tracked = git.tracked()
        # The file of the index can have a name in pieces.
        self.findings += self.scan.content(f"{where}/index", os.fsencode("\n".join(tracked)))
        for name in tracked:
            if is_credential_path(prefix + name):
                # Left out, it would look deleted.
                self.findings.append(self._credential_file(prefix + name))
                parts = (prefix + name).split("/")
                self.tracked_credentials |= {"/".join(parts[:end]) for end in range(1, len(parts) + 1)}
        ignored = git.ignored()
        self.ignored |= {prefix + name for name in ignored}
        here = {path.removeprefix(prefix) for path in self.credentials if path.startswith(prefix)}
        found = git.search(self.scan, here.union(ignored))
        self.findings += found.findings
        self.in_history |= {prefix + name for name in found.in_history}
        for name, commit in sorted(found.credentials.items()):
            place = f"in commit {commit[:12]}" if commit else "in no commit, but among git's objects"
            self.findings.append(self._credential_file(f"{prefix}{name}, {place}"))

    def _credential_file(self, where: str) -> Finding:
        return credential_file(self.scan.without_live_values(where))

    def _git_directory(self, fd: int, where: str, at: tuple[str, ...], copy: Path) -> None:
        for name in sorted(os.listdir(fd)):
            parts = (*at, name)
            path, below = "/".join((where, *parts)), "/".join(parts)
            if not travels(below, path):
                self._leave(path, "git_hooks" if below == "hooks" else "git_other")
                continue
            _check_path(path, self.limits)
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                self._add(Entry(path=path, kind="dir", mode=_mode(info)))
                (copy / below).mkdir(mode=0o700)
                with _below(fd, name, path) as child:
                    self._git_directory(child, where, parts, copy)
            elif stat.S_ISREG(info.st_mode):
                self._git_file(fd, name, path, below, copy / below)
            else:
                raise CannotCarry(f"{quoted([path])}: in a .git directory, and neither a file nor a directory")

    def _git_file(self, fd: int, name: str, path: str, below: str, copy: Path) -> None:
        scan = self.scan.with_addresses() if may_name_addresses(below) else self.scan
        with self._opened(fd, name, path, shared=is_object(below)) as (source, mode), \
                copy.open("xb") as out:
            if below == "config":
                raw = source.read(self.limits.git.settings_bytes + 1)
                if len(raw) > self.limits.git.settings_bytes:
                    raise CannotCarry(f"{quoted([path])}: more than {self.limits.git.settings_bytes} "
                                      "bytes of settings")
                config, dropped = clean_config(raw, quoted([path]))
                self.findings += self.scan.content(path, "\n".join(dropped).encode())
                for key in dropped:
                    self._leave(f"{path}: {quoted([key])[1:-1]}", "git_setting")
                source = io.BytesIO(config)
            limit = self.limits.bytes - self.bytes
            if (most := largest(below, self.limits.git)) is not None:
                limit = min(limit, most)
            reader = Hashing(source, limit=limit, where=quoted([path]), out=out, deadline=self.deadline)
            self.findings += scan.stream(path, reader)
        if below == "config":
            check_config(copy.read_bytes(), quoted([path]))
        self._content(path, mode, reader, lambda: copy.open("rb"))


def _check_for_git(file: Path, path: str, most: int | None) -> None:
    """`file` is what git opens for `path`."""
    try:
        info = os.stat(file)
    except OSError:
        return  # a link that leads nowhere
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise CannotCarry(f"{quoted([path])}: a socket, pipe or device, or it leads to one")
    if most is not None and info.st_size > most:
        raise CannotCarry(f"{quoted([path])}: more than {most} bytes")


def _led_to(git: Path, path: str, most: int) -> Path:
    """The directory where git looks for the repository of a `.git` that is a file or a
    link."""
    _check_for_git(git, path, most)
    try:
        with open(git, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as file:
            text = file.read(most)
    except OSError:  # a link to a directory, or to nothing
        return git
    target = text.removeprefix(b"gitdir: ").partition(b"\0")[0].rstrip(b"\r\n")
    return git.parent / os.fsdecode(target)


def _mode(info: os.stat_result) -> int:
    return stat.S_IMODE(info.st_mode) & 0o777


def _open(name: str, flags: int, fd: int, path: str, mode: int = 0o600) -> int:
    try:
        return os.open(name, flags, mode, dir_fd=fd)
    except OSError as exc:
        # ELOOP, ENOTDIR, ENOENT: it was something else a moment ago.
        raise CannotCarry(f"{quoted([path])}: cannot be opened ({exc.strerror})") from None


@contextmanager
def _below(fd: int, name: str, path: str) -> Iterator[int]:
    child = _open(name, _DIR, fd, path)
    try:
        yield child
    finally:
        os.close(child)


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
        if _ignores_case(root):
            check(tree.entries, limits, ignores_case=True)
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
        for entry in (first, *others):
            inside = f"/{entry.path}".rpartition("/.git/")[2]  # begins with a / when it is outside
            if inside == "config":
                with self._opened(first) as file:
                    check_config(file.read(), quoted([entry.path]))
        for other in others:
            with self._opened(first) as copy:
                self._write(other, copy)
        for entry in (first, *others):
            with self._opened(entry) as file:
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

    def _opened(self, entry: Entry) -> BinaryIO:
        return _reopen(self._root, tuple(entry.path.split("/")))

    def _write(self, entry: Entry, source: BinaryIO) -> None:
        *parent, name = entry.path.split("/")
        reader = Hashing(source, limit=entry.size, where=quoted([entry.path]))
        with _directory(self._root, parent) as fd, \
                os.fdopen(_open(name, _CREATE, fd, entry.path), "wb") as file:
            reader.copy(file)
        if (reader.hexdigest(), reader.size) != (entry.sha256, entry.size):
            raise CannotCarry(f"{quoted([entry.path])}: the content is not what the listing says")


def _ignores_case(directory: Path) -> bool:
    probe = directory / "Case"
    probe.mkdir()
    try:
        return (directory / "case").exists()
    finally:
        probe.rmdir()
