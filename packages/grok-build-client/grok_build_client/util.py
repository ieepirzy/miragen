"""Shared helpers."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

# How often to look whether a silent process has exited, and how long its last
# lines may then take to arrive.
_EXIT_POLL_S = 0.5
_LAST_LINES_S = 1.0


async def read_lines(stdout: asyncio.StreamReader,
                     proc: asyncio.subprocess.Process | None) -> AsyncIterator[bytes]:
    """The lines a process writes, until its output ends or it has exited.

    Its output alone doesn't tell: a command it started can hold it open for
    as long as it runs. Everything the process wrote is in the pipe when it
    exits, so what has arrived by _LAST_LINES_S later is all of it, however
    long the caller takes to read it. (Not proc.wait(): before the exit that
    waits for the pipes as well.)"""
    loop = asyncio.get_running_loop()
    end: float | None = None
    while True:
        if end is None and proc is not None and proc.returncode is not None:
            end = loop.time() + _LAST_LINES_S
        try:  # a line that is there already comes even when the time is up
            async with asyncio.timeout_at(loop.time() + _EXIT_POLL_S if end is None else end):
                line = await stdout.readline()
        except TimeoutError:
            if end is not None:
                return
            continue
        if not line:
            return
        yield line


def resolve_grok_bin(explicit: str | None = None) -> str | None:
    """Return path to the `grok` binary, or None if not found."""
    if explicit:
        return explicit if Path(explicit).exists() else None
    env_bin = os.environ.get("GROK_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    return shutil.which("grok")
