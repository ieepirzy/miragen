"""Start a program that gets only so much memory and, with "wall", can read only
the files it is given. That is Landlock, on Linux since 5.13. It is a program of
its own, because neither can be taken back:

    python -I -S confine.py wall|open MEMORY FD,FD WRITABLE PROGRAM ARG...

`FD`: the folders it may read. They are open already, so nothing that was put in
their place since then can take their part. `WRITABLE`: a folder. If there is no
Landlock here it exits with NO_LANDLOCK, and if anything else goes wrong with 1:
the program is started behind the wall or not at all.

What the wall does not do: the loader, which every program needs, can still be
told to start one that may be read. And the first version of Landlock, the one
that is asked for here, does not know the right to cut a file to a length.
"""

from __future__ import annotations

import ctypes
import errno
import glob
import os
import stat
import sys
from collections.abc import Sequence

try:
    import resource
except ImportError:
    resource = None

# What version 1 of Landlock knows: some of the rights, and all of them. The
# numbers of the calls are the same on every processor but Alpha.
_EXECUTE, _WRITE, _READ, _LIST, _ALL = 1, 2, 4, 8, 0x1FFF
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF, _NO_NEW_PRIVILEGES = 444, 445, 446, 38
# What a program needs to start, and to know the time where we are.
_SYSTEM = ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/share/locale", "/usr/share/zoneinfo",
           "/etc/ld.so.cache", "/etc/localtime")
_LOADERS = "/lib*/ld-*.so*"  # the kernel starts it with every program
NO_LANDLOCK = 75  # the exit code; git has none like it


class _Rule(ctypes.Structure):
    _pack_ = 1
    _fields_ = (("allowed", ctypes.c_uint64), ("fd", ctypes.c_int32))


def _wall(readable: Sequence[int], writable: str, program: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)

    def call(number: int, *args: object) -> int:
        if (answer := libc.syscall(number, *args)) < 0:
            raise OSError(ctypes.get_errno(), f"Landlock: {os.strerror(ctypes.get_errno())}")
        return answer

    try:
        rules = call(_CREATE_RULESET, ctypes.byref(ctypes.c_uint64(_ALL)), ctypes.c_size_t(8), 0)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):  # not in this kernel, or switched off
            raise
        print(exc, file=sys.stderr)
        sys.exit(NO_LANDLOCK)

    def allow(fd: int, rights: int) -> None:
        folder = stat.S_ISDIR(os.fstat(fd).st_mode)
        call(_ADD_RULE, rules, 1, ctypes.byref(_Rule(rights if folder else rights & ~_LIST, fd)), 0)
        os.close(fd)

    for fd in readable:
        allow(fd, _READ | _LIST)
    # No other can be started like this one: some systems have all their programs in /usr/lib.
    starts = (program, *glob.glob(_LOADERS))
    for path in (*_SYSTEM, *starts):
        if os.path.exists(path):
            allow(os.open(path, os.O_PATH), _READ | _LIST | (_EXECUTE if path in starts else 0))
    allow(os.open(os.devnull, os.O_PATH), _READ | _WRITE)
    allow(os.open(writable, os.O_PATH), _ALL & ~_EXECUTE)
    libc.prctl(_NO_NEW_PRIVILEGES, 1, 0, 0, 0)  # without it, the next one fails
    call(_RESTRICT_SELF, rules, 0)


def main(how: str, memory: str, readable: str, writable: str, program: str, *args: str) -> None:
    if resource is not None:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (int(memory), int(memory)))
        except (ValueError, OSError):
            pass  # not every system can (macOS)
    if how == "wall":
        _wall([int(fd) for fd in readable.split(",") if fd], writable, program)
    os.execv(program, [program, *args])


if __name__ == "__main__":
    main(*sys.argv[1:])
