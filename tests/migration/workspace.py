"""What the tests of tree.py, repository.py and bundle.py share."""

import itertools
import os
import subprocess
from pathlib import Path

from miragen.migration import tree
from miragen.migration.secrets import LiveValues, SecretScan
from miragen.migration.tree import Captured, Restore
from tests.migration.fakes import LIVE

SCAN = SecretScan(LiveValues({"X_TOKEN": (LIVE,)}))
_numbers = itertools.count()


def git(at: Path, *args: str, ok: bool = True) -> str:
    env = {"PATH": os.environ["PATH"], "HOME": str(at), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@example.com",
           "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@example.com",
           "GIT_SEQUENCE_EDITOR": "true", "no_proxy": "127.0.0.1"}
    done = subprocess.run(["git", *args], cwd=at, env=env, check=ok, capture_output=True, text=True)
    return done.stdout


def repository(at: Path) -> Path:
    at.mkdir(exist_ok=True)
    git(at, "init", "-q", "-b", "main")
    (at / ".gitignore").write_text("*.log\nbuild/\n")
    (at / "tracked.txt").write_text("one\n")
    git(at, "add", ".")
    git(at, "commit", "-q", "-m", "first")
    return at


def commit(at: Path, name: str, content: str) -> None:
    (at / name).parent.mkdir(parents=True, exist_ok=True)
    (at / name).write_text(content)
    git(at, "add", "-f", name)
    git(at, "commit", "-q", "-m", f"add {name}")


def private(root: Path) -> Path:
    place = root.parent / f"private-{next(_numbers)}"
    place.mkdir()
    return place


def capture(root: Path, **options) -> Captured:
    return tree.capture(root, **{"scan": SCAN, "private": private(root), **options})


def restore(captured: Captured, target: Path) -> Path:
    made = Restore(captured.tree, target)
    for sha256 in captured.tree.blobs():
        with captured.open[sha256]() as source:
            made.blob(sha256, source)
    made.finish()
    return target


def paths(captured: Captured) -> set[str]:
    return {entry.path for entry in captured.tree.entries}


def left_out(captured: Captured) -> dict[str, str]:
    return {item.path: item.reason for item in captured.left_out}


def found(captured: Captured) -> list[tuple[str, str]]:
    return [(finding.name, finding.where) for finding in captured.findings]
