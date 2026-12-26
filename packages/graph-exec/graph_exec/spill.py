"""Keep what the size limit cut, in files named after their content."""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import time
from pathlib import Path


class DirSpill:
    """One file per distinct text, so the same output is always at the same
    path and the result text stays byte-identical. Files are readable by the
    owner only: a tool's output can hold anything."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    def __call__(self, text: str) -> str | None:
        data = text.encode("utf-8", "replace")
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
        return str(path)

    def prune(self, *, keep: int = 500, max_age_s: float = 7 * 86_400) -> int:
        """Delete files past the newest `keep` or older than `max_age_s`;
        return how many. For the host to call when it starts."""
        try:
            found = sorted(((p.stat().st_mtime, p) for p in self.root.glob("*.txt")
                            if p.is_file() and not p.is_symlink()), reverse=True)
        except OSError:
            return 0
        oldest, gone = time.time() - max_age_s, 0
        for at, (mtime, path) in enumerate(found):
            if at >= keep or mtime < oldest:
                with contextlib.suppress(OSError):
                    path.unlink()
                    gone += 1
        return gone
