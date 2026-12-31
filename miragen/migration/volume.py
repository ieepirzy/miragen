"""Who owns an instance: one record per instance on the runtime's own volume, a lock
for it, and the places a conversation can lie in.

    <histories>/<instance>.json, .runs.jsonl    where miragen looks for it
    <histories>/.migration/
        locks/<instance>.lock     shared for work, exclusive for a step of a move
        records/<instance>.json   none: the instance has never moved
        kept/<instance>/          the copy that stays when it has moved away
        incoming/<instance>/      one that has arrived and may not run yet
        carried/<instance>.json   run records that came with it
        stray/<instance>/         a conversation that an older version began meanwhile

What is assumed of the volume: `flock` works between all processes that use it, and
they run as the same user. Then it does not matter if they are in one container or in
several. That holds on every local Linux file system, and on NFS from version 4 on.
Several machines on another kind of network file system may each have a lock of their
own, and miragen cannot see that. Where `flock` itself fails or locks nothing, no move
can begin, and work goes on as it did before there were moves. A lock file is never
deleted: whoever has it open would hold a lock that nobody else sees.

The lock keeps work and a step of a move apart, not work and work: two processes on one
volume can both run the same instance, as they always could. And work that found no lock
is known to its own process alone. When that was for a moment only, as without a free file
descriptor, another process on the volume can begin a move beside it.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import stat
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from miragen.migration import disk
from miragen.migration.bundle import HISTORY, RUNS, SAVES, Holder
from miragen.migration.errors import Busy, CannotCarry, NotHere, Unclear, quoted
from miragen.migration.grants import (
    Acceptance,
    Grant,
    Hex64,
    Id,
    Signed,
    Strict,
    verified,
)
from miragen.models import INSTANCE_NAME_PATTERN

logger = logging.getLogger(__name__)

_RECORD_MAX = 1024 * 1024
# What ends by itself. For anything else trying again changes nothing.
PASSES = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR, errno.EAGAIN})

# The conversation itself goes out of sight first and comes back last.
FILES = (HISTORY, SAVES, RUNS)

# Work that runs without a lock, by lock file: at least this process does not begin a
# move in the middle of it.
_unlocked: Counter[Path] = Counter()


class Exported(Strict):
    bundle_id: Hex64
    files: dict[str, Hex64]


class Move(Strict):
    """At the source, from the suspend on."""

    migration_id: Id
    suspended_at: AwareDatetime
    until: AwareDatetime  # not released by then: it goes on here
    public_key: Hex64
    private_key: Hex64 | None  # gone with the one grant that it signs
    exported: Exported | None = None  # the last bundle
    accepted: Acceptance | None = None
    grant: Signed | None = None
    released_at: AwareDatetime | None = None


class Arrival(Strict):
    """At the target, until the instance is active or the import dead."""

    accepted: Acceptance
    source_runtime_id: str
    grant_key: Hex64  # public
    receipt_key: Hex64  # private
    files: dict[str, Hex64]
    began_at: AwareDatetime


class Record(Strict):
    format: Literal["miragen/instance-ownership/v1"] = "miragen/instance-ownership/v1"
    instance: str = Field(pattern=INSTANCE_NAME_PATTERN)
    uid: Id
    state: Literal["active", "suspended", "handed_over", "importing", "prepared"]
    epoch: int = Field(ge=1)
    offered: int = Field(ge=1)  # the highest one that this side has seen or offered
    holders: list[Holder]  # who had it before this side
    # Moves that are over, also the ones that brought it here: a late request changes nothing.
    ended: list[Id] = Field(default_factory=list)
    move: Move | None = None
    arrival: Arrival | None = None
    receipt: Signed | None = None  # how it came here, or that it has started elsewhere
    previous: Record | None = None  # what an import replaced

    @model_validator(mode="after")
    def _whole(self) -> Record:
        """Each state has all of its own parts, none of another, and they are about the
        same move. Whoever reads a record relies on that."""
        if self.epoch > self.offered:
            raise ValueError("an epoch that was never offered")
        move, arrival, before = self.move, self.arrival, self.previous
        at_source, at_target = self.state in _AT_SOURCE, self.state in _AT_TARGET
        if (move is not None, arrival is not None) != (at_source, at_target) or (
                before is not None and not at_target):
            raise ValueError("the state does not go with the rest")
        if move is not None:
            there = [move.accepted, move.grant, move.released_at]
            if self.state == "suspended":
                whole = move.private_key is not None and there == [None] * 3
            else:  # the key is gone, so nobody can sign a second grant
                whole = move.private_key is None and None not in (move.exported, *there)
            if not whole or self.epoch == self.offered:
                raise ValueError(f"not what belongs to a move that is {self.state}")
        accepted = (move or arrival) and (move or arrival).accepted
        if accepted is not None and (accepted.instance, accepted.uid, accepted.epoch) != (
                self.instance, self.uid, self.offered):
            raise ValueError("an acceptance of something else")
        if self.state == "handed_over":
            self._check_grant(move)
        if arrival is not None and self.epoch != self.offered:
            raise ValueError("an arrival with two epochs")
        if before is not None and (before.state, before.instance, before.uid) != (
                "handed_over", self.instance, self.uid):
            raise ValueError("it cannot have replaced that")
        return self

    def _check_grant(self, move: Move) -> None:
        accepted = move.accepted
        if (accepted.migration_id, accepted.bundle_id) != (move.migration_id, move.exported.bundle_id):
            raise ValueError("an acceptance of something else")
        try:
            grant = verified(move.grant, move.public_key, Grant)
        except CannotCarry as exc:
            raise ValueError(str(exc)) from None
        if (grant.names(), grant.bundle_id) != (accepted.names(), accepted.bundle_id):
            raise ValueError("a grant for something else")


_AT_SOURCE = ("suspended", "handed_over")
_AT_TARGET = ("importing", "prepared")


class Volume:
    def __init__(self, histories: Path,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.histories = histories
        self.root = histories / ".migration"
        self.now = clock

    # -- places ------------------------------------------------------------------------

    def place(self, instance: str) -> dict[str, Path]:
        """Where miragen looks for each file."""
        return {HISTORY: self.histories / f"{instance}.json",
                SAVES: self.histories / f"{instance}.runs.jsonl",
                RUNS: self.root / "carried" / f"{instance}.json"}

    def kept(self, instance: str) -> dict[str, Path]:
        return _in(self.root / "kept" / instance)

    def incoming(self, instance: str) -> dict[str, Path]:
        return _in(self.root / "incoming" / instance)

    def stray(self, instance: str) -> Path:
        return self.root / "stray" / instance

    def known(self) -> list[str]:
        """Every instance that something here speaks of, by the names of the files. OSError."""
        names: set[str] = set()
        for place in ("records", "stray", "incoming", "kept"):
            directory = self.root / place
            if directory.is_symlink():  # in an agent's hands; it can lead anywhere
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(directory))
            with suppress(FileNotFoundError):
                names.update(name.removesuffix(".json") for name in disk.entries(directory))
        return sorted(names)

    def _record(self, instance: str) -> Path:
        return self.root / "records" / f"{instance}.json"

    # -- the record --------------------------------------------------------------------

    def read(self, instance: str) -> Record | None:
        """None: it has never moved, or the volume is not there at all. When there is a
        record and it cannot be read, nobody knows who may run the instance."""
        path = self._record(instance)
        if not self._is_there(instance, path):
            return None
        try:
            record = Record.model_validate_json(_plain(path))
        except OSError as exc:
            raise self._cannot_see(instance, path, exc) from exc
        except ValidationError as exc:
            # Only places: pydantic's own text quotes the keys that are in it.
            places = sorted({".".join(map(str, error["loc"])) or "(top)" for error in exc.errors()})
            why = f"not valid at {quoted(places)}"
        except _NotPlain as exc:
            why = str(exc)
        else:
            if record.instance == instance:
                return record
            why = "it is about another instance"
        raise Unclear(
            f"instance '{instance}' does not run: {path} says who may run it, and it is damaged "
            f"({why}). If a newer version of miragen wrote it, run that version again. If not, an "
            "operator has to find out where the instance is. Without that file it runs here, so "
            "take it away only if no other runtime has the instance")

    def write(self, record: Record) -> Record:
        disk.write(self._record(record.instance), record.model_dump_json(indent=1).encode())
        return record

    def forget(self, instance: str) -> None:
        disk.remove(self._record(instance))

    def check_known(self, instance: str, record: Record | None) -> None:
        """Nothing here that nobody can account for."""
        stray, incoming, kept = (self.root / name / instance for name in ("stray", "incoming", "kept"))
        # What arrived is newer than what stayed when it left.
        found = [place for place in (incoming, kept, stray) if self._holds(instance, place)]
        history, place = HISTORY.rpartition("/")[2], self.place(instance)[HISTORY]
        if record is None and found:
            raise Unclear(
                f"instance '{instance}' does not run: it has moved before, and the record of who may "
                "run it is gone. An operator has to find out where it is. If another runtime has it, "
                "or may have it, leave everything as it is: it must not run here, and only what is "
                f"in {_either(found)} still stops it. If no runtime has it, " + (
                    "" if found[0] == stray else
                    f"put {place} aside if it is there, move {history} from {found[0]} to there, and ")
                + f"take {'everything' if found[0] == stray else 'the rest'} out of {_either(found)}: "
                "then it runs here")
        if stray in found:
            raise Unclear(
                f"instance '{instance}' does not run and does not move: an older version of miragen "
                f"began another conversation under its name. An operator has to look at it, and then "
                f"take it out of {stray}")
        if record is not None and record.state == "active" and incoming in found:
            raise Unclear(
                f"instance '{instance}' does not run: its record says that it has started here, and "
                f"its conversation from the move is still in {incoming}. An operator has to look if "
                f"{place} is the newer one. If not, put that aside and move {history} from there to "
                f"it. Then take the rest out of {incoming}")

    def _holds(self, instance: str, directory: Path) -> bool:
        """Something lies in it. A crash can leave an empty one."""
        if not self._is_there(instance, directory):
            return False
        try:
            return bool(disk.entries(directory))
        except OSError as exc:
            raise self._cannot_see(instance, directory, exc) from exc

    def _is_there(self, instance: str, path: Path) -> bool:
        """`lstat` works also when this process has no file descriptor left."""
        try:
            os.lstat(path)
        except FileNotFoundError:
            return False
        except OSError as exc:
            if not os.path.lexists(self.root):
                return False  # no volume, or one that nobody can look into
            raise self._cannot_see(instance, path, exc) from exc
        return True

    def _cannot_see(self, instance: str, path: Path, exc: OSError) -> NotHere:
        if exc.errno in PASSES:
            return NotHere(f"instance '{instance}' cannot run right now: miragen cannot see if it may "
                           f"({exc.strerror}). Nothing ran. Try again later")
        return Unclear(
            f"instance '{instance}' does not run: miragen cannot see if it may ({path}: "
            f"{exc.strerror}). An operator has to repair that. Everything in {self.root} has to belong "
            "to the user that miragen runs as, also after a restore. Do not delete anything there")

    # -- the lock ----------------------------------------------------------------------

    def lock_path(self, instance: str) -> Path:
        return self.root / "locks" / f"{instance}.lock"

    def share(self, instance: str) -> Callable[[], None]:
        """For work: any number of these go together. BlockingIOError: a step of a move is
        running. Any other OSError: no lock can be had."""
        self.histories.mkdir(exist_ok=True)  # as the end of the first turn would
        fd = _take(self.lock_path(instance), fcntl.LOCK_SH)
        return lambda: _give_back(fd)

    def without_lock(self, instance: str, why: OSError) -> Callable[[], None]:
        path = self.lock_path(instance)
        if self.histories not in _told:
            _told.add(self.histories)
            logger.info("no lock at %s (%s): work goes on without it, and no instance can move "
                        "from or to this volume", path, why.strerror)
        _unlocked[path] += 1

        def end() -> None:
            _unlocked[path] -= 1

        return end

    @contextmanager
    def exclusive(self, instance: str) -> Iterator[None]:
        """For every step of a move. It waits for nobody."""
        path = self.lock_path(instance)
        if not self.histories.is_dir():
            raise CannotCarry(f"there is no {self.histories}")
        if _unlocked[path]:
            raise Busy(f"instance '{instance}' has a running turn")
        with self._locked(path, fcntl.LOCK_EX | fcntl.LOCK_NB, instance):
            yield

    @contextmanager
    def _locked(self, path: Path, how: int, instance: str = "") -> Iterator[None]:
        try:
            fd = _take(path, how)
        except BlockingIOError:
            raise Busy(f"instance '{instance}' has a running turn, or another step of a move "
                       "is running") from None
        except OSError as exc:
            raise CannotCarry(f"{path} cannot be locked: {exc.strerror}") from exc
        try:
            if _locks_nothing(path):
                raise CannotCarry(f"a lock on {path} has no effect: no instance can move from or "
                                  "to this volume")
            yield
        finally:
            _give_back(fd)


_told: set[Path] = set()


def _in(directory: Path) -> dict[str, Path]:
    return {name: directory / name.rpartition("/")[2] for name in FILES}


def _either(places: list[Path]) -> str:
    return " and ".join(map(str, places))


class _NotPlain(Exception):
    pass


def _plain(path: Path) -> bytes:
    """What is in a file of the size that a record can have. No link, which can lead
    anywhere, and no pipe, which never answers."""
    if stat.S_ISLNK(os.lstat(path).st_mode):
        raise _NotPlain("it is a link")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _NotPlain("it is not a file")
        with open(fd, "rb", closefd=False) as file:
            data = file.read(_RECORD_MAX + 1)
    finally:
        os.close(fd)
    if len(data) > _RECORD_MAX:
        raise _NotPlain(f"it is larger than {_RECORD_MAX} bytes")
    return data


def _take(path: Path, how: int) -> int:
    if not path.parent.is_dir():  # without `disk.make`, which would wait for the disk
        path.parent.parent.mkdir(mode=0o755, exist_ok=True)
        path.parent.mkdir(mode=0o755, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, how | (fcntl.LOCK_NB if how == fcntl.LOCK_SH else 0))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _give_back(fd: int) -> None:
    # Unlocked first: a child that is about to start has a copy of the file open. When
    # one of the two fails, the work that is over must not fail for it.
    with suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    with suppress(OSError):
        os.close(fd)


def _locks_nothing(path: Path) -> bool:
    """Some file systems say yes to every lock."""
    try:
        _give_back(_take(path, fcntl.LOCK_SH))
    except BlockingIOError:
        return False
    return True
