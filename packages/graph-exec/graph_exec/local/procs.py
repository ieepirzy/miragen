"""Run one program and leave nothing of it behind."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

MARK = "GRAPH_EXEC_CALL"  # in the environment of all that a call starts
_GRACE_S = 2.0


@dataclass(frozen=True)
class Done:
    code: int
    out: str
    err: str
    cut: bool  # there was more output than was kept


async def run(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], keep: int,
              merge: bool = False, stop_when_full: bool = True, stdin: int = asyncio.subprocess.DEVNULL,
              fds: Sequence[int] = (), sink: Callable[[bytes], bool] | None = None) -> Done:
    """Run `argv` without a shell, and without input unless `stdin` is an open
    file. However this ends, by itself or cancelled, the program and what it
    started have ended too. `fds`: open files that it gets as well.

    `keep`: how many bytes of output. After that the program is stopped, or
    with `stop_when_full=False` the rest is dropped. `merge`: stderr goes into
    `out`. `sink`: gets the output instead, as it comes, and says whether it
    wants more."""
    mark = uuid.uuid4().hex
    full = asyncio.Event()
    async with _Pipe(keep, full, sink) as out, _Pipe(20_000) as err:
        # Pipes of our own: asyncio's `wait()` would wait for its pipes too,
        # and a program left in the background holds them open.
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env={**env, MARK: mark}, stdin=stdin, pass_fds=fds,
            stdout=out.end, stderr=out.end if merge else err.end, start_new_session=True)
        out.close_end()
        err.close_end()
        ended = asyncio.create_task(process.wait())
        waits = [ended]
        if stop_when_full:
            waits.append(asyncio.create_task(full.wait()))
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Nothing is awaited before this, so a second cancellation cannot
            # come first.
            _kill(process.pid, mark)
            for wait in waits[1:]:
                wait.cancel()
            # What held the pipes open is dead; if not, do not wait for it.
            await asyncio.wait([ended, out.closed, err.closed], timeout=_GRACE_S)
        return Done(code=-1 if process.returncode is None else process.returncode,
                    out=out.kept.decode("utf-8", "replace"), err=err.kept.decode("utf-8", "replace"),
                    cut=full.is_set())


class _Pipe(asyncio.Protocol):
    """A pipe a program writes into. Keeps the first `most` bytes."""

    def __init__(self, most: int, full: asyncio.Event | None = None,
                 sink: Callable[[bytes], bool] | None = None) -> None:
        self.kept = bytearray()
        self.closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.end = -1  # the program's side
        self._most, self._full, self._sink = most, full, sink
        self._transport: asyncio.BaseTransport | None = None

    async def __aenter__(self) -> _Pipe:
        ours, self.end = os.pipe()
        side = os.fdopen(ours, "rb", 0)
        try:
            self._transport, _ = await asyncio.get_running_loop().connect_read_pipe(lambda: self, side)
        except BaseException:
            side.close()
            self.close_end()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        self.close_end()
        if self._transport is not None:
            self._transport.close()

    def close_end(self) -> None:
        if self.end >= 0:
            os.close(self.end)
            self.end = -1

    def data_received(self, data: bytes) -> None:
        if self._full is not None and self._sink is not None:
            if not self._full.is_set() and not self._sink(data):
                self._full.set()
            return
        if len(self.kept) + len(data) > self._most and self._full is not None:
            self._full.set()
        self.kept += data[:self._most - len(self.kept)]

    def connection_lost(self, exc: Exception | None) -> None:
        if not self.closed.done():
            self.closed.set_result(None)


def _kill(pid: int, mark: str) -> None:
    """The process group, then whatever left it: found by the mark in its
    environment (Linux), until there is none."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)
    needle = f"{MARK}={mark}".encode()
    for _ in range(20):
        found = _marked(needle)
        if not found:
            return
        for other in found:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(other, signal.SIGKILL)


def _marked(needle: bytes) -> list[int]:
    found = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for name in names:
        if name.isdigit():
            try:
                with open(f"/proc/{name}/environ", "rb") as environ:
                    if needle in environ.read().split(b"\0"):
                        found.append(int(name))
            except OSError:
                continue  # gone, or not ours
    return found
