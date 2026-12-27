"""Keep what the size limit cut, in files named after their content."""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import time
from collections.abc import Iterator
from pathlib import Path


class DirSpill:
    """One file per distinct text, so the same output is always at the same
    path and the result text stays byte-identical. Files are readable by the
    owner only: a tool's output can hold anything.

    `most_bytes`: what all files may take together. With it, old ones are
    deleted whenever one is written, and not only when the host calls `prune`."""

    def __init__(self, root: str | os.PathLike[str], *, most_bytes: int | None = None) -> None:
        self.root = Path(root)
        self.most_bytes = most_bytes

    def __call__(self, text: str) -> str | None:
        data = text.encode("utf-8", "replace")
        if self.most_bytes is not None and len(data) > self.most_bytes:
            return None
        path = self.root / f"{hashlib.sha256(data).hexdigest()[:16]}.txt"
        scratch = self.root / f".{path.name}.{secrets.token_hex(4)}"
        try:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
                os.replace(scratch, path)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    scratch.unlink()
        except OSError:
            return None
        if self.most_bytes is not None:
            self.prune()
        return str(path)

    def prune(self, *, keep: int = 500, max_age_s: float = 7 * 86_400) -> int:
        """Delete files past the newest `keep` or `most_bytes`, or older than
        `max_age_s`, and what a crash left half written; return how many. For
        the host to call when it starts."""
        now, size, old = time.time(), 0, []
        for at, (mtime, path, length) in enumerate(sorted(self._files("*.txt"), reverse=True)):
            size += length
            if at >= keep or mtime < now - max_age_s or size > (self.most_bytes or size):
                old.append(path)
        # Another process may be writing one right now, but not for an hour.
        old += [path for mtime, path, _ in self._files(".*.txt.*") if mtime < now - 3_600]
        gone = 0
        for path in old:
            with contextlib.suppress(OSError):
                path.unlink()
                gone += 1
        return gone

    def _files(self, pattern: str) -> Iterator[tuple[float, Path, int]]:
        for path in self.root.glob(pattern):
            with contextlib.suppress(OSError):
                if path.is_file() and not path.is_symlink():
                    found = path.stat()
                    yield found.st_mtime, path, found.st_size
