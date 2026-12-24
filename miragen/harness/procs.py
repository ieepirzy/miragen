"""The process tree under a harness's child, for stopping all of it.

An agent CLI that is killed, rather than winding down on its own, leaves the
commands it started (a shell, a test run) orphaned and still working."""

from __future__ import annotations

import contextlib
import os
import signal
from pathlib import Path

# (pid, kernel start time): the start time tells a reused pid apart.
Proc = tuple[int, str]


def _stat(pid: int) -> tuple[int, str] | None:
    """(parent pid, start time), or None when it is gone (or there is no /proc)."""
    try:
        # The command name may hold spaces and parentheses: read after it.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return int(fields[1]), fields[19]


def process_tree(pid: int | None) -> set[Proc]:
    """`pid` and its descendants. A command that detached itself completely
    (its parent already exited) is not reachable this way."""
    if pid is None or not Path("/proc").is_dir():
        return set()
    children: dict[int, list[int]] = {}
    starts: dict[int, str] = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit() and (stat := _stat(int(entry))) is not None:
            children.setdefault(stat[0], []).append(int(entry))
            starts[int(entry)] = stat[1]
    found: set[Proc] = set()
    todo = [pid]
    while todo:
        current = todo.pop()
        if current in starts:
            found.add((current, starts[current]))
            todo += children.get(current, [])
    return found


def kill_survivors(tree: set[Proc]) -> list[int]:
    """SIGKILL whatever of `tree` still runs; the pids it was sent to."""
    killed = []
    for pid, started in tree:
        stat = _stat(pid)
        if stat is not None and stat[1] == started:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
    return killed
