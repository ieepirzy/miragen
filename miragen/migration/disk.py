"""Changes to files that survive a power cut, in the order in which they were made.

Every change that a move makes goes through `write`, `move`, `remove` and `make`, so a
test can stop the process before and after each one.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

_NEW = ".new"  # what a write leaves that was cut short: `.history.json.new`


def write(path: Path, data: bytes, mode: int | None = 0o600) -> None:
    """All of `data` or what was there before, and safely on the disk on return. Always a
    new file: someone can still have an old one open that had other rights. `mode` None: as
    any file that the agent makes, by its umask."""
    make(path.parent)
    new = path.with_name(f".{path.name}{_NEW}")
    with suppress(FileNotFoundError):
        os.unlink(new)  # one that was cut short has the rights of that time
    fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666 if mode is None else 0o600)
    with os.fdopen(fd, "wb") as file:
        if mode is not None:
            os.fchmod(fd, mode)
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(new, path)
    sync(path.parent)


def move(source: Path, target: Path) -> None:
    """Never over something. The caller holds the lock, so nobody comes in between."""
    make(target.parent)
    if os.path.lexists(target):
        raise FileExistsError(f"{target} is there already")
    sync(source)
    os.rename(source, target)
    sync(target.parent)
    sync(source.parent)


def remove(path: Path) -> None:
    """A file, or a directory with nothing in it, if it is there."""
    try:
        if path.is_dir() and not path.is_symlink():
            for name in os.listdir(path):
                if _is_left_over(name):
                    os.unlink(path / name)
            path.rmdir()
        else:
            path.unlink()
    except FileNotFoundError:
        return
    sync(path.parent)


def entries(directory: Path) -> list[str]:
    """The names in it, without what a write left that was cut short."""
    return whole(os.listdir(directory))


def whole(names: Iterable[str]) -> list[str]:
    return sorted(name for name in names if not _is_left_over(name))


def _is_left_over(name: str) -> bool:
    return name.startswith(".") and name.endswith(_NEW)


def make(directory: Path) -> None:
    """The directory and what is missing above it. Everybody may look into it: after a
    restore as another user miragen must still see that there is no record of an instance.
    The names tell no more than those of the conversations do."""
    if directory.is_dir():
        return
    make(directory.parent)
    directory.mkdir(mode=0o755, exist_ok=True)
    sync(directory.parent)


def sync(path: Path) -> None:
    """A file, or which names a directory has."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
