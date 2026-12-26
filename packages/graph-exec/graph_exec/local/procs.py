"""Run one program and leave nothing of it behind."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import uuid
from collections.abc import Mapping, Sequence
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
              merge: bool = False, stop_when_full: bool = True) -> Done:
    """Run `argv` without a shell and without input. However this ends, by
    itself or cancelled, the program and what it started have ended too.

    `keep`: how many bytes of output. After that the program is stopped, or
    with `stop_when_full=False` the rest is dropped. `merge`: stderr goes into
    `out`."""
    mark = uuid.uuid4().hex
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env={**env, MARK: mark}, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if merge else asyncio.subprocess.PIPE,
        start_new_session=True)
    full = asyncio.Event()
    out, err = bytearray(), bytearray()
    readers = [asyncio.create_task(_read(process.stdout, out, keep, full))]
    if process.stderr is not None:
        readers.append(asyncio.create_task(_read(process.stderr, err, 20_000, None)))
    waits = [asyncio.create_task(process.wait())]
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
        # What holds the pipes open is dead; if not, do not wait for it.
        await asyncio.wait([waits[0], *readers], timeout=_GRACE_S)
        for reader in readers:
            reader.cancel()
    return Done(code=process.returncode if process.returncode is not None else -1,
                out=out.decode("utf-8", "replace"), err=err.decode("utf-8", "replace"),
                cut=full.is_set())


async def _read(stream: asyncio.StreamReader | None, into: bytearray, keep: int,
                full: asyncio.Event | None) -> None:
    while stream is not None and (chunk := await stream.read(65_536)):
        if len(into) + len(chunk) > keep and full is not None:
            full.set()
        into += chunk[:keep - len(into)]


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
