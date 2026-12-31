"""The volume of an agent's instances, for miragend.

The agent can write to all of it, and swap a file or a directory for a link between two
looks. So every look goes through `safe_fs`, which opens one directory after the other and
follows no link. This one only reads.
"""

from __future__ import annotations

import errno
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from miragen.daemon import safe_fs
from miragen.daemon.safe_fs import UnsafeAgentPath
from miragen.migration import disk
from miragen.migration.volume import RECORD_MAX, NotPlain, Volume


class AgentVolume(Volume):
    """`agent`: its directory, which it cannot replace."""

    def __init__(self, agent: Path) -> None:
        super().__init__(agent / "histories")
        self.base = agent

    def _kind(self, path: Path) -> int:
        with _as_os_error(path):
            return safe_fs.kind(self.base, path.relative_to(self.base))

    def _entries(self, directory: Path) -> list[str]:
        with _as_os_error(directory):
            return disk.whole(safe_fs.entries(self.base, directory.relative_to(self.base)))

    def _content(self, path: Path) -> bytes:
        with _as_os_error(path):
            data = safe_fs.read_bytes(self.base, path.relative_to(self.base), limit=RECORD_MAX + 1)
        if len(data) > RECORD_MAX:
            raise NotPlain(f"it is larger than {RECORD_MAX} bytes")
        return data

    def _no_volume(self) -> bool:
        return False  # it was there a moment ago, and what is not there says so itself


@contextmanager
def _as_os_error(path: Path) -> Iterator[None]:
    """`safe_fs` has one error for all that is wrong, and here it matters if it is the
    rights, or a full table of files, which passes."""
    try:
        yield
    except UnsafeAgentPath as exc:
        why = exc.__cause__
        if isinstance(why, OSError) and why.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise OSError(why.errno, why.strerror, str(path)) from exc
        raise OSError(errno.ENOTDIR, f"{exc}. A link or something else is in its place", str(path)) from exc
