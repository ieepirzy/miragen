"""What the tests of tree.py, repository.py and bundle.py share."""

import hashlib
import itertools
import os
import subprocess
import zlib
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


def loose_object(repo: Path, kind: str, content: bytes) -> Path:
    whole = f"{kind} {len(content)}\0".encode() + content
    name = hashlib.sha1(whole).hexdigest()
    path = repo / ".git/objects" / name[:2] / name[2:]
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(zlib.compress(whole))
    return path


def add_pack(repo: Path, *objects: tuple[str, bytes | list[tuple[int, int] | bytes]]) -> int:
    """A pack of (kind, content). Instead of its content an object can have pieces, which
    are bytes, or (start, length) in the object before it: then it is stored as the
    difference to that one. Returns the size of the pack."""
    kinds = {"commit": 1, "tree": 2, "blob": 3}
    pack = b"PACK" + (2).to_bytes(4, "big") + len(objects).to_bytes(4, "big")
    starts, size = [], 0
    for kind, content in objects:
        starts.append(len(pack))
        if isinstance(content, bytes):
            size, number, base = len(content), kinds[kind], b""
        else:
            before, size = size, sum(len(piece) if isinstance(piece, bytes) else piece[1] for piece in content)
            number, base = 6, _offset(starts[-1] - starts[-2])
            content = _varint(before) + _varint(size) + b"".join(map(_step, content))
        head = len(content)
        first, rest = (number << 4) | (head & 15), head >> 4
        pack += (bytes([first | 128]) + _varint(rest) if rest else bytes([first])) + base + zlib.compress(content)
    pack += hashlib.sha1(pack).digest()
    path = repo / f".git/objects/pack/pack-{pack[-20:].hex()}.pack"
    path.write_bytes(pack)
    git(repo, "index-pack", str(path))
    return len(pack)


def _varint(number: int) -> bytes:
    out = b""
    while number > 127:
        out, number = out + bytes([number & 127 | 128]), number >> 7
    return out + bytes([number])


def _offset(number: int) -> bytes:
    out = bytes([number & 127])
    while number := number >> 7:
        number -= 1
        out = bytes([number & 127 | 128]) + out
    return out


def _step(piece: tuple[int, int] | bytes) -> bytes:
    if isinstance(piece, bytes):
        return b"".join(bytes([len(piece[at:at + 127])]) + piece[at:at + 127] for at in range(0, len(piece), 127))
    start, length = piece
    return b"\xff" + start.to_bytes(4, "little") + length.to_bytes(3, "little")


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
