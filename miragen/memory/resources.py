"""Disposable, bounded Python source inspection. Never writes memory or a baseline.

Exact qualified names are identities. Source bytes (including decorators and
comments within a symbol) are content evidence. No call-graph or rename inference.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import hashlib
import json
import os
import selectors
import socket
import stat
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_RESOURCES = 20
MAX_FILE_BYTES = 512_000
MAX_CHECKOUT_BYTES = 8_000_000
MAX_TRACKED_BYTES = 64_000_000
VERIFIER = "miragen-python-source/1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resource_key(resource: dict) -> str:
    return digest(json.dumps(resource, sort_keys=True, separators=(",", ":")).encode())


# Git runs with nothing it could be configured into executing. The commands
# below never filter, diff, check out or write the index, and the environment
# and `-c` overrides close what a checkout's own config could still point at:
# hooks, fsmonitor, a pager, and the lazy fetch a partial clone makes for a
# missing tree, whose transport (ext::, ssh, credential helpers) would run
# commands. A repository's `protocol.<name>.allow` beats `protocol.allow`, so
# each built-in transport is refused by name as well. Working-tree content is
# never handed to git (a `.gitattributes` clean/process filter would run on
# it): blob ids are computed here, from bytes read through `_parent`.
_TRANSPORTS = ("ext", "fd", "file", "git", "ssh", "http", "https", "ftp", "ftps")
_GIT_OVERRIDES = (
    "core.fsmonitor=false",
    "core.untrackedCache=false",
    "core.hooksPath=/dev/null",
    "core.pager=cat",
    "core.askPass=",
    "core.sshCommand=false",
    "credential.helper=",
    "gc.auto=0",
    "maintenance.auto=false",
    "fetch.recurseSubmodules=false",
    "protocol.allow=never",
    *(f"protocol.{name}.allow=never" for name in _TRANSPORTS),
)


def _git_env(home: str) -> dict[str, str]:
    """A minimal environment: no inherited GIT_* (GIT_DIR, GIT_CONFIG_*,
    GIT_EXTERNAL_DIFF, ...), no system or global config, an empty HOME."""
    return {
        "PATH": os.environ.get("PATH") or os.defpath,
        "HOME": home,
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_PAGER": "cat",
    }


def _git(root: Path, *args: str) -> bytes:
    command = ["git", "--no-pager"]
    for override in _GIT_OVERRIDES:
        command += ["-c", override]
    command += ["-C", str(root), *args]
    # Cap output while receiving it, not after allocating it all.
    with tempfile.TemporaryDirectory(prefix="miragen-git-home-") as home:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_git_env(home),
        )
        result = bytearray()
        deadline = time.monotonic() + 5
        try:
            with selectors.DefaultSelector() as reader:
                reader.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not reader.select(remaining):
                        raise subprocess.TimeoutExpired(command, 5)
                    chunk = os.read(process.stdout.fileno(), 65_536)
                    if not chunk:
                        break
                    result.extend(chunk)
                    if len(result) > MAX_CHECKOUT_BYTES:
                        raise ValueError("checkout inspection byte limit exceeded")
            status = process.wait(timeout=max(0.01, deadline - time.monotonic()))
            if status:
                raise subprocess.CalledProcessError(status, command)
            return bytes(result)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()


def repository_root(checkout: str | Path) -> Path:
    """The toplevel of the repository containing `checkout` (a session may
    start in a subdirectory). Locator paths are relative to it."""
    root = _git(Path(checkout), "rev-parse", "--show-toplevel").decode(
        "utf-8", "surrogateescape"
    ).strip()
    if not root:
        raise ValueError("no repository toplevel (bare repository?)")
    return Path(root).resolve()


@contextlib.contextmanager
def _parent(root: Path, path: str, *, locator: bool = True):
    """(directory fd, final name) for a canonical relative path, reached
    through anchored directory descriptors. O_NOFOLLOW on each step rejects
    a symlinked directory, also one swapped in after validation. A caller's
    locator may not contain a backslash; a name git listed may."""
    relative = Path(path)
    if (
        relative.is_absolute()
        or any(p in ("", ".", "..") for p in path.split("/"))
        or (locator and "\\" in path)
    ):
        raise ValueError("expected a canonical relative path")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative.parts[:-1]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            os.close(directory)
            directory = child
        yield directory, relative.name
    finally:
        os.close(directory)


def _open_regular(directory: int, name: str):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    source = os.fdopen(fd, "rb")
    info = os.fstat(source.fileno())
    if not stat.S_ISREG(info.st_mode):
        source.close()
        raise ValueError("source must be a regular file")
    return source, info


def _read(root: Path, path: str) -> bytes:
    with _parent(root, path) as (directory, name):
        source, _ = _open_regular(directory, name)
        with source:
            data = source.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("source file byte limit exceeded")
    return data


def _blob_id(algorithm: str, data: bytes) -> str:
    return hashlib.new(algorithm, b"blob %d\0" % len(data) + data).hexdigest()


_ABSENT = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)


def _working_entry(root: Path, path: str, algorithm: str, budget: list[int]) -> str | None:
    """The working-tree state of one tracked path as git would record it
    ("<mode> <blob id>"), computed here; None when it is gone or is no longer
    a file or symlink (a type change counts as a deletion, as in `git diff`)."""
    try:
        with _parent(root, path, locator=False) as (directory, name):
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                target = os.readlink(os.fsencode(name), dir_fd=directory)
                return "120000 " + _blob_id(algorithm, target)
            if not stat.S_ISREG(info.st_mode):
                return None
            source, opened = _open_regular(directory, name)
            with source:
                budget[0] -= opened.st_size
                if budget[0] < 0:
                    raise ValueError("checkout inspection byte limit exceeded")
                hasher = hashlib.new(algorithm, b"blob %d\0" % opened.st_size)
                remaining = opened.st_size
                while remaining:
                    chunk = source.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    hasher.update(chunk)
                    remaining -= len(chunk)
                if remaining or source.read(1):
                    raise ValueError("source changed during inspection")
            mode = "100755" if opened.st_mode & stat.S_IXUSR else "100644"
            return f"{mode} {hasher.hexdigest()}"
    except OSError as exc:
        if exc.errno in _ABSENT:
            return None
        raise


def _untracked(root: Path, path: str) -> tuple[bytes | None, str | None, int]:
    """(content, None, size) for an untracked regular file within the
    per-file limit, else (None, why it was skipped, size)."""
    if path.endswith("/"):
        return None, "nested repository", 0
    with _parent(root, path, locator=False) as (directory, name):
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            return None, "symlink", 0
        if not stat.S_ISREG(info.st_mode):
            return None, "not a regular file", 0
        if info.st_size > MAX_FILE_BYTES:
            return None, "over 512 kB", info.st_size
        source, _ = _open_regular(directory, name)
        with source:
            data = source.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        return None, "over 512 kB", len(data)
    return data, None, len(data)


def snapshot(root: Path, notes: list[str] | None = None) -> dict:
    """The checkout's identity and a digest of how its working tree differs
    from HEAD (tracked changes and untracked, non-ignored files).

    `notes` collects what the digest does not cover (untracked files skipped
    as symlinks, over 512 kB or past the dirty byte budget; submodules)."""
    from miragen.daemon.sessions.projects import normalize_remote

    if repository_root(root) != root:
        raise ValueError("checkout must be its repository root")
    try:
        repository = normalize_remote(
            _git(root, "remote", "get-url", "origin").decode().strip()
        )
    except subprocess.CalledProcessError:
        repository = f"path:{root}"
    revision = _git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").decode().strip()
    gitdir = _git(root, "rev-parse", "--absolute-git-dir").decode().strip()
    algorithm = {40: "sha1", 64: "sha256"}.get(len(revision))
    if algorithm is None:
        raise ValueError("unknown object format")
    hasher = hashlib.sha256()
    budget = [MAX_TRACKED_BYTES]
    submodules = 0
    # HEAD's tree is read from the object store; nothing in it is executed.
    for line in _git(root, "ls-tree", "-r", "-z", "--full-tree", revision).split(b"\0"):
        if not line:
            continue
        meta, _, name = line.partition(b"\t")
        mode, kind, oid = meta.decode().split(" ")
        if kind == "commit":
            submodules += 1
            continue
        current = _working_entry(root, os.fsdecode(name), algorithm, budget)
        if current != f"{mode} {oid}":
            hasher.update(b"M\0" + name + b"\0" + (current or "-").encode() + b"\0")
    if submodules:
        if notes is not None:
            notes.append(f"{submodules} submodule(s) not inspected")
    skipped: list[str] = []
    total = 0
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
    for name in sorted(n for n in untracked if n):
        data, why, size = _untracked(root, os.fsdecode(name))
        if data is not None and total + len(data) > MAX_CHECKOUT_BYTES:
            data, why = None, "over the 8 MB untracked budget"
        if data is None:
            skipped.append(f"{os.fsdecode(name)} ({why})")
            hasher.update(b"S\0" + name + b"\0" + f"{why}:{size}".encode() + b"\0")
            continue
        total += len(data)
        hasher.update(b"U\0" + name + b"\0" + bytes.fromhex(digest(data)))
    if skipped and notes is not None:
        shown = ", ".join(skipped[:5]) + (f" and {len(skipped) - 5} more" if len(skipped) > 5 else "")
        notes.append(f"untracked files skipped, content not in dirty_digest: {shown}")
    return {
        "repository": repository,
        "checkout_id": digest(f"{socket.gethostname()}\0{root}\0{gitdir}".encode()),
        "branch": branch,
        "source_revision": revision,
        "dirty_digest": hasher.hexdigest(),
    }


def _symbols(data: bytes) -> dict[str, list[bytes]]:
    tree = ast.parse(data)
    lines = data.splitlines(keepends=True)
    result: dict[str, list[bytes]] = {}

    class Visitor(ast.NodeVisitor):
        stack: list[str] = []

        def declaration(self, node):
            self.stack.append(node.name)
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            source = b"".join(lines[start - 1 : node.end_lineno])
            result.setdefault(".".join(self.stack), []).append(source)
            self.generic_visit(node)
            self.stack.pop()

        visit_FunctionDef = declaration
        visit_AsyncFunctionDef = declaration
        visit_ClassDef = declaration

    Visitor().visit(tree)
    return result


def inspect_resources(checkout: str | Path, locators: list[dict]) -> list[dict]:
    """One consistent bounded inspection; failure is unknown, never verified.

    locators are explicit path/symbol pairs, optionally carrying repository and
    kind from a stored grounding. Repeated declarations remain ambiguous.
    """
    if not 1 <= len(locators) <= MAX_RESOURCES:
        raise ValueError("inspect between 1 and 20 resources")
    root = Path(checkout).resolve()
    before, failure, notes = None, None, []
    try:
        root = repository_root(root)
        before = snapshot(root, notes)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        failure = type(exc).__name__ + ": source snapshot unavailable"
    coverage = "".join(f" Snapshot coverage: {note}." for note in notes)
    observations, files = [], {}
    for locator in locators:
        resource = {
            "kind": locator.get("kind")
            or ("python_symbol" if locator.get("symbol") else "python_file"),
            "repository": locator.get("repository")
            or (before or {}).get("repository", f"path:{root}"),
            "path": locator.get("path"),
            "symbol": locator.get("symbol"),
        }
        row = {
            "resource": resource,
            "snapshot": before,
            "outcome": "unverified",
            "content_digest": None,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "verifier": VERIFIER,
            "limitations": "Exact source bytes only; no runtime or semantic assertion verification."
            + coverage,
        }
        if resource["path"] is None:
            row["snapshot"] = None
            row["limitations"] += " Locator is missing a required 'path'."
            observations.append(row)
            continue
        if failure or resource["repository"] != (before or {}).get("repository"):
            row["snapshot"] = None
            row["limitations"] += " " + (failure or "Repository identity mismatch.")
            observations.append(row)
            continue
        try:
            data = _read(root, resource["path"])
            files[resource["path"]] = data
            if not resource["path"].endswith(".py"):
                raise ValueError("Python adapter requires a .py source")
            symbols = _symbols(data)
            matches = (
                symbols.get(resource["symbol"], []) if resource["symbol"] else [data]
            )
            row["outcome"] = (
                "present"
                if len(matches) == 1
                else "ambiguous"
                if matches
                else "missing"
            )
            if len(matches) == 1:
                row["content_digest"] = digest(matches[0])
        except FileNotFoundError:
            row["outcome"] = "missing"
        except (OSError, ValueError, SyntaxError, RecursionError):
            row["limitations"] += " Source cannot be safely parsed or inspected."
        observations.append(row)
    if before:
        try:
            stable = before == snapshot(root) and all(
                _read(root, p) == data for p, data in files.items()
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            stable = False
        if not stable:
            for row in observations:
                row.update(outcome="unverified", content_digest=None)
                row["limitations"] += " Checkout changed during inspection."
    return observations
