"""One state of a directory, or none.

Files are read one after the other. What a commit or a program writes in between would
give a copy that never existed: a repository without an object that it names, say. So
the names and times of everything are noted before the first file is read, and compared
after the last one. An agent whose instance is exported is at rest, so that is no
hardship.
"""

from __future__ import annotations

import os
import stat
import time
from array import array
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path

from miragen.migration.errors import CannotCarry, in_time, quoted

# Two writes in one tick of the kernel's clock leave the same time.
_SEVERAL_TICKS = 0.025


class AtRest:
    """`look` gets the path and lstat of everything below `root` once, also of what
    stays behind."""

    def __init__(self, root: Path, *, most: int, deadline: float,
                 look: Callable[[str, os.stat_result], None]) -> None:
        self._root, self._most, self._deadline = os.fspath(root), most, deadline
        self._top = _mark("", os.lstat(root))
        self._before = {at: marks for at, _, _, marks in self._walk(look)}
        time.sleep(_SEVERAL_TICKS)

    def check(self) -> None:
        """Raises CannotCarry if anything is not as it was."""
        changed = None
        for at, names, below, marks in self._walk(lambda path, info: None):
            before = self._before.get(at, array("q"))
            if marks == before:
                continue
            known = set(before)
            for name, mark in zip(names, marks, strict=True):
                if mark not in known and name not in below:
                    raise _changed(_join(at, name))
            changed = at  # something is gone, or the change is further down
        # Its time says so when something was made there and is gone again.
        if changed is not None or _mark("", os.lstat(self._root)) != self._top:
            raise _changed(changed or "")

    def _walk(self, look: Callable[[str, os.stat_result], None]) \
            -> Iterator[tuple[str, list[str], set[str], array]]:
        """Each directory, the names in it, those of directories, and for each name a
        number, which is another one when anything about it changes."""
        waiting, left = [""], self._most
        while waiting:
            at = waiting.pop()
            in_time(self._deadline, "looking at every file")
            names, below, marks = self._names(at, left), set(), array("q")
            left -= len(names)
            for name in names:
                path = _join(at, name)
                try:
                    info = os.lstat(os.path.join(self._root, path))
                except OSError:
                    raise _changed(path) from None
                look(path, info)
                marks.append(_mark(name, info))
                if stat.S_ISDIR(info.st_mode):
                    below.add(name)
                    waiting.append(path)
            yield at, names, below, marks

    def _names(self, at: str, left: int) -> list[str]:
        try:
            with os.scandir(os.path.join(self._root, at)) as found:
                names = sorted(entry.name for entry in islice(found, left + 1))
        except PermissionError:
            return []  # fine if it stays behind, and otherwise reading it says so
        except FileNotFoundError:
            raise _changed(at) from None
        except OSError as exc:
            raise CannotCarry(f"{quoted([at or '.'])}: cannot be read ({exc.strerror})") from None
        if len(names) > left:
            raise CannotCarry(f"more than {self._most} files and directories, with those that stay behind")
        return names


def _mark(name: str, info: os.stat_result) -> int:
    return hash((name, info.st_mode, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def _join(at: str, name: str) -> str:
    return f"{at}/{name}" if at else name


def _changed(path: str) -> CannotCarry:
    return CannotCarry(f"{quoted([path or '.'])} changed while the workspace was read; "
                       "nothing may write there meanwhile")
