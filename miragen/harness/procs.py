"""Ending an agent CLI, and all it started, so that nothing is left working.

Killing the CLI alone is not enough: the commands it started (a shell, a test
run, one with its own session) are orphaned and carry on. And an ending that is
itself cancelled half-way leaves everything running, so the callers here never
return before the work they wait for has ended."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import shutil
import signal
import sys
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from pathlib import Path
from typing import Any

logger = logging.getLogger("miragen.harness.procs")

# (pid, kernel start time): the start time tells a reused pid apart.
Proc = tuple[int, str]

# How long a CLI may take to close by itself (it saves its session), and then
# how long its client may take to notice that the process is gone.
CLOSE_GRACE_S = 5.0
# How long to wait for a process that SIGKILL does not end.
GIVE_UP_S = 15.0
_POLL_S = 0.1
# How often to look whether a silent CLI has exited, and how long its last
# lines may then take to arrive.
_EXIT_POLL_S = 0.5
LAST_LINES_S = 1.0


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


async def exited(process: Any) -> None:
    """Return once a child process (asyncio's or anyio's) has exited. Its own
    wait() waits for its pipes too, which a command it started can hold open
    for as long as it runs."""
    while process.returncode is None:
        await asyncio.sleep(_EXIT_POLL_S)


async def read_lines(process: asyncio.subprocess.Process) -> AsyncIterator[bytes]:
    """The lines a CLI writes, until its output ends or it has exited.

    Its output alone doesn't tell (exited()). Everything the CLI wrote is in
    the pipe when it exits, so what has arrived by LAST_LINES_S later is all of
    it, however long the caller takes to read it. The same as in
    grok_build_client.util, which is a package of its own."""
    assert process.stdout is not None
    loop = asyncio.get_running_loop()
    end: float | None = None
    while True:
        if end is None and process.returncode is not None:
            end = loop.time() + LAST_LINES_S
        try:  # a line that is there already comes even when the time is up
            async with asyncio.timeout_at(loop.time() + _EXIT_POLL_S if end is None else end):
                line = await process.stdout.readline()
        except TimeoutError:
            if end is not None:
                return
            continue
        if not line:
            return
        yield line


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


# PR_SET_CHILD_SUBREAPER, which exec keeps: what a CLI's commands leave behind
# is then handed to the CLI itself and not to init, so it stays in the CLI's
# tree however it detached itself, for as long as the CLI lives. The CLI keeps
# its pid, and no other child of this process is affected.
ADOPT_ORPHANS = """
try:
    import ctypes
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
except Exception:
    pass  # not Linux: what detaches itself is looked for by its environment only
"""


# The rest of such a launcher: `start` turns it into the CLI, which must not
# notice it. Python has set these signals to be ignored, which exec would keep,
# and may have added LC_CTYPE to the environment.
_START = """
import os, signal, sys

def start(path, argv):
    for name in ("SIGPIPE", "SIGXFSZ"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_DFL)
    try:
        with open("/proc/self/environ", "rb") as given:
            env = dict(e.split(b"=", 1) for e in given.read().split(b"\\0") if b"=" in e)
    except OSError:
        env = os.environ
    try:
        os.execve(path, argv, env)
    except OSError as exc:
        sys.exit(f"{path}: {exc.strerror}")
"""


def adopting(argv: list[str]) -> list[str]:
    """`argv`, started so that it adopts its orphaned descendants. What cannot
    be started is left as it is, to fail as it would have."""
    path = shutil.which(argv[0])
    if path is None:
        return argv
    return [sys.executable, "-IS", "-c",
            f"{ADOPT_ORPHANS}{_START}start(sys.argv[1], sys.argv[2:])", path, *argv]


def adopting_script(path: str) -> str:
    """The same as an executable file, for a client that takes only a path."""
    return (f"#!{sys.executable} -IS\n{ADOPT_ORPHANS}{_START}"
            f"start({path!r}, [{path!r}, *sys.argv[1:]])\n")


def running(proc: Proc) -> bool:
    stat = _stat(proc[0])
    return stat is not None and stat[1] == proc[1] and stat[2] not in "ZX"


def spawned(process: Any) -> Proc | None:
    """Who a child process is, for finding it again later: its pid alone goes
    to another process once the child has been reaped. Taken when it starts
    (`process` is asyncio's or anyio's); None when it is already gone."""
    if process is None or process.returncode is not None:
        return None
    stat = _stat(process.pid)
    return (process.pid, stat[1]) if stat is not None else None


def process_tree(*procs: Proc | None) -> set[Proc]:
    """The processes and their descendants, without the dead ones: a frozen
    CLI does not reap its children."""
    children: dict[int, list[int]] = {}
    starts: dict[int, str] = {}
    for pid in _pids():
        if (stat := _stat(pid)) is not None and stat[2] not in "ZX":
            children.setdefault(stat[0], []).append(pid)
            starts[pid] = stat[1]
    found: set[Proc] = set()
    todo = [p[0] for p in procs if p is not None and starts.get(p[0]) == p[1]]
    while todo:
        pid = todo.pop()
        if pid in starts and (pid, starts[pid]) not in found:
            found.add((pid, starts[pid]))
            todo += children.get(pid, [])
    return found


def marked(marker: str | None) -> set[Proc]:
    """Processes started with `marker` as the value of an environment
    variable: how a command that detached itself is found once its CLI is
    gone. One that was also started without that environment is not."""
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


def _kill(proc: Proc, sig: signal.Signals = signal.SIGKILL) -> None:
    """Signal exactly this process. With pidfds, the pidfd is opened before
    the start time is checked, so the signal cannot reach a later owner of the
    pid. Without them (some Python builds, kernels and sandboxes) the start
    time is checked right before the signal."""
    open_fd = getattr(os, "pidfd_open", None)
    send = getattr(signal, "pidfd_send_signal", None)
    if open_fd is not None and send is not None:
        try:
            fd = open_fd(proc[0])
        except ProcessLookupError:
            return
        except OSError:
            pass
        else:
            try:
                if running(proc):
                    send(fd, sig)
                return
            except (ProcessLookupError, PermissionError):  # gone, or not ours to signal
                return
            except OSError:
                pass
            finally:
                os.close(fd)
    if running(proc):
        with contextlib.suppress(OSError):
            os.kill(proc[0], sig)


def _describe(procs: set[Proc]) -> list[str]:
    """`pid name` of each. Never the arguments: they can hold a secret."""
    names = []
    for pid, _ in sorted(procs):
        try:
            names.append(f"{pid} {Path(f'/proc/{pid}/comm').read_text().strip()}")
        except OSError:
            names.append(str(pid))
    return names


# Told what does not end on SIGKILL (and [] once it has, after all). Returns
# whether to go on waiting for it. Set for everything a run does.
report_alive: contextvars.ContextVar[Callable[[list[str]], bool] | None] = contextvars.ContextVar(
    "miragen_report_alive", default=None)


# Set once the runs being stopped have had their last chance (app.py): from
# then on nothing waits for what cannot be killed, or the agent never exits.
shutting_down = False


async def kill_all(procs: set[Proc], marker: str | None = None,
                   root: Proc | None = None) -> None:
    """Freeze `root` (the CLI) and kill it last: until then it cannot start
    anything new, and whatever is orphaned stays in its tree. SIGKILL `procs`, what they started and what carries `marker`; return
    once none of them runs. What cannot be killed (it runs as another user, or
    is stuck in the kernel) is reported; the wait for it ends after GIVE_UP_S,
    unless the run was told to stop: that one must not read as stopped. It
    does not when shutting_down cuts the wait short either: what is left has
    been reported."""
    since, told, report = time.monotonic(), None, report_alive.get()
    if root is not None:
        procs = procs | {root}
        _kill(root, signal.SIGSTOP)
    while True:
        left = {p for p in procs | marked(marker) if running(p)}
        if not left:
            if report is not None:
                report([])
            return
        procs = left | process_tree(*left)
        waited = time.monotonic() - since
        for proc in procs:
            # Not held back for long: something that cannot be killed must not
            # keep the CLI.
            if proc != root or procs == {root} or waited > 1:
                _kill(proc)
        if waited > CLOSE_GRACE_S or (shutting_down and waited > 1):
            alive = _describe(left)
            if alive != told:
                told = alive
                logger.warning("processes that do not end on SIGKILL: %s", ", ".join(alive))
            hold = report(alive) if report is not None else False
            if shutting_down or (waited > GIVE_UP_S and not hold):
                logger.warning("giving up on them")
                return
        await asyncio.sleep(0.02 if waited < 1 else 0.5)


async def watching(root: Proc | None, coro: Coroutine[Any, Any, Any]) -> set[Proc]:
    """Run `coro`, which asks a CLI to stop, and return every process seen in
    its tree from before until after: one that exits when asked leaves nobody
    to find its commands by. Whether `coro` works out is not of interest."""
    seen = process_tree(root)
    asking = asyncio.create_task(coro)
    try:
        while not asking.done():
            await asyncio.wait({asking}, timeout=_POLL_S)
            seen |= process_tree(root)
    finally:
        if not asking.done():
            asking.cancel()
    if not asking.cancelled() and asking.exception() is not None:
        logger.info("asking process %s to stop: %r", root, asking.exception())
    return seen


async def end_process(root: Proc | None, close: Coroutine[Any, Any, Any],
                      marker: str | None = None, *, seen: set[Proc] = frozenset(),
                      graceful: bool = True) -> None:
    """End a CLI with its client's own `close`, then kill all that is left of
    it. The CLI gets CLOSE_GRACE_S to close by itself. What it started is
    killed as soon as the CLI is gone: a descendant that holds the CLI's
    pipes would keep the client waiting. Not `graceful`: a client whose close
    kills at once, called only after everything else has gone. `root` is who
    the CLI was when it was started (spawned()), `seen` what else is known to
    be its (watching())."""
    tree = process_tree(root) | seen
    if not graceful:
        await kill_all(tree, marker, root)
    closing = asyncio.create_task(close)
    deadline = time.monotonic() + CLOSE_GRACE_S
    while not closing.done() and time.monotonic() < deadline:
        await asyncio.wait({closing}, timeout=_POLL_S)
        if root is not None and not running(root):
            break
        tree |= process_tree(root)
    await kill_all(tree, marker, root)
    if not closing.done():
        await asyncio.wait({closing}, timeout=CLOSE_GRACE_S)
    if not closing.done():
        logger.warning("the client of process %s did not finish closing; giving up on it", root)
        closing.cancel()
        await asyncio.wait({closing}, timeout=1)
    if closing.done() and not closing.cancelled() and closing.exception() is not None:
        logger.info("closing process %s: %r", root, closing.exception())
