"""Ending an agent CLI, and all it started, so that nothing is left working.

Killing the CLI alone is not enough: the commands it started (a shell, a test
run, one with its own session) are orphaned and carry on. And an ending that is
itself cancelled half-way leaves everything running, so the callers here never
return before the work they wait for has ended."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

logger = logging.getLogger("miragen.harness.procs")

# (pid, kernel start time): the start time tells a reused pid apart.
Proc = tuple[int, str]

# How long a CLI may take to close by itself (it saves its session), and then
# how long its client may take to notice that the process is gone.
CLOSE_GRACE_S = 5.0
_POLL_S = 0.1


async def ended(task: asyncio.Future) -> None:
    """Return once `task` has ended, however often the caller is cancelled
    meanwhile; the cancellation is raised then, not before."""
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
    if cancelled is not None:
        raise cancelled


async def uncancelled(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a clean-up to its end even if the caller is cancelled during it."""
    task = asyncio.create_task(coro)
    try:
        await ended(task)
    except asyncio.CancelledError:
        if not task.cancelled() and task.exception() is not None:
            logger.warning("a clean-up failed while its caller was cancelled: %r", task.exception())
        raise
    return task.result()


def _stat(pid: int) -> tuple[int, str, str] | None:
    """(parent pid, start time, state), or None when it is gone (or there is
    no /proc)."""
    try:
        # The command name may hold spaces and parentheses: read after it.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return int(fields[1]), fields[19], fields[0]


def _pids() -> list[int]:
    try:
        return [int(entry) for entry in os.listdir("/proc") if entry.isdigit()]
    except OSError:
        return []


def running(proc: Proc) -> bool:
    stat = _stat(proc[0])
    return stat is not None and stat[1] == proc[1] and stat[2] not in "ZX"


def process_tree(*pids: int | None) -> set[Proc]:
    """The processes and their descendants."""
    children: dict[int, list[int]] = {}
    starts: dict[int, str] = {}
    for pid in _pids():
        if (stat := _stat(pid)) is not None:
            children.setdefault(stat[0], []).append(pid)
            starts[pid] = stat[1]
    found: set[Proc] = set()
    todo = [pid for pid in pids if pid is not None]
    while todo:
        pid = todo.pop()
        if pid in starts and (pid, starts[pid]) not in found:
            found.add((pid, starts[pid]))
            todo += children.get(pid, [])
    return found


def marked(marker: str | None) -> set[Proc]:
    """Processes started with `marker` as the value of an environment
    variable. A command that detached itself (its parent has exited) is no
    longer in its CLI's tree, but it still has the environment it was given."""
    if not marker:
        return set()
    needle = f"={marker}\0".encode()
    found = set()
    for pid in _pids():
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes() + b"\0"
        except OSError:
            continue
        if needle in environ and pid != os.getpid() and (stat := _stat(pid)) is not None:
            found.add((pid, stat[1]))
    return found


async def kill_all(procs: set[Proc], marker: str | None = None) -> None:
    """SIGKILL `procs`, what they started and what carries `marker`; return
    once none of them runs. Not bounded: the caller is about to say that
    nothing runs any more, so it must be true."""
    since, warned = time.monotonic(), False
    while True:
        left = {p for p in procs | marked(marker) if running(p)}
        if not left:
            return
        procs = left | process_tree(*(pid for pid, _ in left))
        for pid, _ in procs:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        if not warned and time.monotonic() - since > CLOSE_GRACE_S:
            warned = True
            logger.warning("processes %s do not end on SIGKILL; still waiting",
                           sorted(pid for pid, _ in left))
        await asyncio.sleep(0.02)


async def end_process(pid: int | None, close: Coroutine[Any, Any, Any],
                      marker: str | None = None) -> None:
    """End a CLI with its client's own `close`, then kill all that is left of
    it. The CLI gets CLOSE_GRACE_S to close by itself. What it started is
    killed as soon as the CLI is gone: a descendant that holds the CLI's
    pipes would keep the client waiting."""
    tree = process_tree(pid)
    root = next((p for p in tree if p[0] == pid), None)
    closing = asyncio.create_task(close)
    deadline = time.monotonic() + CLOSE_GRACE_S
    while not closing.done() and time.monotonic() < deadline:
        await asyncio.wait({closing}, timeout=_POLL_S)
        if root is not None and not running(root):
            break
        tree |= process_tree(pid)
    await kill_all(tree, marker)
    if not closing.done():
        await asyncio.wait({closing}, timeout=CLOSE_GRACE_S)
    if not closing.done():
        logger.warning("the client of process %s did not finish closing; giving up on it", pid)
        closing.cancel()
        await asyncio.wait({closing}, timeout=1)
    if closing.done() and not closing.cancelled() and closing.exception() is not None:
        logger.info("closing process %s: %r", pid, closing.exception())
