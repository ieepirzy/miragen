"""Reading content piece by piece, with a hash, a limit, or an end of its own."""

from __future__ import annotations

import hashlib
import math
from typing import BinaryIO, Protocol

from miragen.migration.errors import CannotCarry, in_time

CHUNK = 1 << 20


class Readable(Protocol):
    def read(self, size: int, /) -> bytes: ...


class Hashing:
    """Remembers the hash and size of what was read from `source`, and copies it to
    `out` on the way."""

    def __init__(self, source: Readable, *, limit: int, where: str,
                 out: BinaryIO | None = None, deadline: float = math.inf) -> None:
        self._source, self._limit, self._where, self._out = source, limit, where, out
        self._deadline = deadline
        self._sha256 = hashlib.sha256()
        self.size = 0

    def read(self, size: int) -> bytes:
        in_time(self._deadline, f"reading {self._where}")
        data = self._source.read(size)
        self.size += len(data)
        if self.size > self._limit:
            raise CannotCarry(f"{self._where}: too large")
        self._sha256.update(data)
        if self._out is not None:
            self._out.write(data)
        return data

    def copy(self, out: BinaryIO) -> None:
        while data := self.read(CHUNK):
            out.write(data)

    def hexdigest(self) -> str:
        return self._sha256.hexdigest()


class Slice:
    """The next `size` bytes of `source`, as a stream that ends there."""

    def __init__(self, source: Readable, size: int) -> None:
        self._source, self._left = source, size

    def read(self, size: int) -> bytes:
        data = self._source.read(min(size, self._left))
        self._left -= len(data)
        return data
