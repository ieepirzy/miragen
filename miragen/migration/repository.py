"""What of a git repository's own data may travel.

A `.git` directory can start programs (hooks, many config keys), hold passwords
(config, URLs) and point at data elsewhere (worktrees, submodules, borrowed
objects). It is agent-written on the source, and hostile until proven otherwise on
the target, so both sides apply the rules here.

git itself is only ever run on it with the settings that start programs switched
off, and never on the network.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path

from miragen.migration.errors import CannotCarry
from miragen.migration.secrets import Finding, SecretScan
from miragen.migration.streams import Slice

_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1", "HOME": "/nonexistent", "LC_ALL": "C",
}
_OPTIONS = (
    "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
    "-c", f"core.excludesFile={os.devnull}", "-c", "protocol.allow=never", "-c", "safe.directory=*",
)
_TIMEOUT_S = 300

# Inside .git: what makes a repository depend on something outside it.
_ELSEWHERE = {
    "modules": "it has submodules",
    "worktrees": "it has linked worktrees",
    "commondir": "it is a linked worktree",
    "gitdir": "it is a linked worktree",
    "config.worktree": "it has settings per worktree",
    "objects/info/alternates": "it borrows objects from another repository",
    "objects/info/http-alternates": "it borrows objects from another repository",
}
_KEEP = re.compile(
    r"core\.(?:repositoryformatversion|filemode|bare|logallrefupdates|ignorecase|"
    r"precomposeunicode|symlinks|autocrlf|eol|safecrlf)"
    r"|extensions\.(?:objectformat|refstorage)"
    r"|user\.(?:name|email)|init\.defaultbranch"
    r"|branch\..+\.(?:remote|merge|rebase|pushremote)"
    r"|remote\..+\.(?:url|pushurl|fetch|push|tagopt|prune)", re.DOTALL)
# No helper transports (`ext::sh -c …`), nothing that reads as an option, no
# password. `user@host:path` is ssh's own form and has none.
_URL = re.compile(
    r"(?:https?|git)://[^\s@]+|ssh://(?:[A-Za-z0-9._-]+@)?[^\s@]+"
    r"|(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9.-]*:(?!:)(?!//)[^\s]*|/[^\s]*")


def why_elsewhere(inside: str) -> str | None:
    """`inside`: a path relative to .git."""
    return _ELSEWHERE.get(inside)


def clean_config(raw: bytes, where: str) -> tuple[bytes, list[str]]:
    """The settings that may travel, and the keys of those left out. Cleaning a
    clean config changes nothing, which is how the target checks one."""
    listed = _git(["config", "--file", "-", "--no-includes", "--null", "--list"], where, stdin=raw)
    lines: list[str] = []
    dropped: list[str] = []
    section = None
    for item in listed.decode("utf-8", "surrogateescape").split("\0")[:-1]:
        key, has_value, value = item.partition("\n")
        kept = _KEEP.fullmatch(key) is not None and bool(has_value)
        if not kept and key.startswith("extensions."):
            raise CannotCarry(f"{where}: the repository uses '{key}', which is not supported")
        if kept and key == "core.bare" and value != "false":
            raise CannotCarry(f"{where}: it is a bare repository")
        if kept and key.endswith(("url", "pushurl")):
            kept = _URL.fullmatch(value) is not None
        if not kept:
            dropped.append(key)
            continue
        head, _, name = key.rpartition(".")
        if head != section:
            section = head
            top, dot, sub = head.partition(".")
            lines.append(f'[{top} "{_escape(sub)}"]' if dot else f"[{top}]")
        lines.append(f'\t{name} = "{_escape(value)}"')
    return "".join(line + "\n" for line in lines).encode("utf-8", "surrogateescape"), dropped


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")


def ignored(root: Path, repo: str) -> set[str]:
    """What git ignores in `repo`, relative to `root`. A directory it ignores as a
    whole is one entry."""
    out = _git(["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"],
               repo, at=root / repo)
    return {_join(repo, name.rstrip("/")) for name in _names(out)}


def tracked(root: Path, repo: str) -> list[str]:
    return [_join(repo, name) for name in _names(_git(["ls-files", "-z"], repo, at=root / repo))]


def scan_objects(root: Path, repo: str, scan: SecretScan) -> list[Finding]:
    """Looks into git's compressed objects, also those no branch reaches."""
    findings: list[Finding] = []
    with subprocess.Popen(
            _command(["cat-file", "--batch-all-objects", "--batch", "--unordered", "--buffer"],
                     root / repo),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=_environ()) as git:
        while header := git.stdout.readline():
            fields = header.split()
            if len(fields) != 3:
                git.kill()
                raise CannotCarry(f"{_name(repo)}: a git object is missing or broken")
            oid, _kind, size = fields
            body = Slice(git.stdout, int(size))
            findings += scan.stream(f"{_name(repo)}: git object {oid.decode()}", body)
            git.stdout.read(1)
    if git.returncode:
        raise CannotCarry(f"{_name(repo)}: git cannot read its objects")
    return findings


def _names(out: bytes) -> Iterator[str]:
    return (os.fsdecode(name) for name in out.split(b"\0") if name)


def _join(repo: str, name: str) -> str:
    return f"{repo}/{name}" if repo else name


def _name(repo: str) -> str:
    return repo or "the repository"


def _environ() -> dict[str, str]:
    return {**_ENV, "PATH": os.environ.get("PATH", os.defpath)}


def _command(args: Sequence[str], at: Path | None) -> list[str]:
    # Named outright, so that core.worktree cannot lead elsewhere.
    place = [f"--git-dir={at / '.git'}", f"--work-tree={at}"] if at else []
    return ["git", *_OPTIONS, *place, *args]


def _git(args: Sequence[str], where: str, *, at: Path | None = None, stdin: bytes = b"") -> bytes:
    try:
        done = subprocess.run(_command(args, at), input=stdin, capture_output=True, env=_environ(),
                              cwd=at or "/", timeout=_TIMEOUT_S, check=False)
    except FileNotFoundError:
        raise CannotCarry("git is not installed, and the workspace has a repository") from None
    except subprocess.TimeoutExpired:
        raise CannotCarry(f"{_name(where)}: git {args[0]} took too long") from None
    if done.returncode:
        # Without git's own words: they can quote a line of the file.
        raise CannotCarry(f"{_name(where)}: git {args[0]} failed (exit {done.returncode})")
    return done.stdout
