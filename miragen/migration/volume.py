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
"""

from __future__ import annotations

import fcntl
import logging
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from miragen.migration import disk
from miragen.migration.bundle import HISTORY, RUNS, SAVES, Holder
from miragen.migration.errors import Busy, CannotCarry, Unclear
from miragen.migration.grants import Acceptance, Hex64, Id, Signed, Strict
from miragen.models import INSTANCE_NAME_PATTERN

logger = logging.getLogger(__name__)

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
        at_source = self.state in ("suspended", "handed_over")
        if (self.move is not None) != at_source or (self.arrival is not None) != (
                self.state in ("importing", "prepared")):
            raise ValueError("the state does not go with the rest")
        if at_source and (self.move.grant is None) != (self.state == "suspended"):
            raise ValueError("a grant without a release, or the other way round")
        return self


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

    def _record(self, instance: str) -> Path:
        return self.root / "records" / f"{instance}.json"

    # -- the record --------------------------------------------------------------------

    def read(self, instance: str) -> Record | None:
        """None: it has never moved, or the volume is not there at all. When there is a
        record and it cannot be read, nobody knows who may run the instance."""
        path = self._record(instance)
        try:
            if not self._is_there(path):
                return None
            record = Record.model_validate_json(path.read_bytes())
        except OSError as exc:
            why = exc.strerror or type(exc).__name__
        except ValidationError as exc:
            # Only places: pydantic's own text quotes the keys that are in it.
            places = sorted({".".join(map(str, error["loc"])) or "(top)" for error in exc.errors()})
            why = f"not valid at {', '.join(places[:5])}"
        else:
            if record.instance == instance:
                return record
            why = "it is about another instance"
        raise Unclear(
            f"instance '{instance}' does not run: {path} says who may run it, and cannot be read "
            f"({why}). An operator has to look. Without that file the instance runs here again. "
            "So take it away only if no other runtime has the instance")

    def write(self, record: Record) -> Record:
        disk.write(self._record(record.instance), record.model_dump_json(indent=1).encode())
        return record

    def forget(self, instance: str) -> None:
        disk.remove(self._record(instance))

    def check_known(self, instance: str, record: Record | None) -> None:
        """Nothing here that nobody can account for."""
        stray = self.stray(instance)
        if self._holds(instance, stray):
            raise Unclear(
                f"instance '{instance}' does not run and does not move: an older version of miragen "
                f"began another conversation under its name. An operator has to look at it, and then "
                f"take it out of {stray}")
        if record is None:
            for lost in (self.root / "kept" / instance, self.root / "incoming" / instance):
                if self._holds(instance, lost):
                    raise Unclear(
                        f"instance '{instance}' does not run: {lost} has its conversation from a move, "
                        "and the record of who may run it is gone. An operator has to look. If no other "
                        f"runtime has the instance, move {HISTORY.rpartition('/')[2]} from there to "
                        f"{self.place(instance)[HISTORY]}. In both cases take the rest out of there")

    def _holds(self, instance: str, directory: Path) -> bool:
        """Something lies in it. A crash can leave an empty one."""
        try:
            return self._is_there(directory) and bool(disk.entries(directory))
        except OSError as exc:
            raise Unclear(f"instance '{instance}' does not run: miragen cannot see what is in "
                          f"{directory} ({exc.strerror}). An operator has to look") from exc

    def _is_there(self, path: Path) -> bool:
        """`lstat` works also when this process has no file descriptor left."""
        try:
            os.lstat(path)
        except FileNotFoundError:
            return False
        except OSError:
            if not os.path.lexists(self.root):
                return False  # no volume, or one that nobody can look into
            raise
        return True

    # -- the lock ----------------------------------------------------------------------

    def _lock_path(self, instance: str) -> Path:
        return self.root / "locks" / f"{instance}.lock"

    def share(self, instance: str) -> Callable[[], None] | None:
        """For work: any number of these go together. None: no lock can be had here, and
        so no move can have begun. BlockingIOError: a step of a move is running."""
        path = self._lock_path(instance)
        try:
            self.histories.mkdir(exist_ok=True)  # as the end of the first turn would
            fd = _take(path, fcntl.LOCK_SH)
        except BlockingIOError:
            raise
        except OSError as exc:
            if self.histories not in _told:
                _told.add(self.histories)
                logger.info("no lock at %s (%s): work goes on without it, and no instance "
                            "can move from or to this volume", path, exc.strerror)
            return None
        return lambda: _give_back(fd)

    def without_lock(self, instance: str) -> Callable[[], None]:
        path = self._lock_path(instance)
        _unlocked[path] += 1

        def end() -> None:
            _unlocked[path] -= 1

        return end

    @contextmanager
    def exclusive(self, instance: str) -> Iterator[None]:
        """For every step of a move. It waits for nobody."""
        path = self._lock_path(instance)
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


def _take(path: Path, how: int) -> int:
    if not path.parent.is_dir():
        # For everybody to look into, unlike the rest: a process of another user must be
        # able to see that there is no record.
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
    # that fails, the work that is over must not fail for it.
    with suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def _locks_nothing(path: Path) -> bool:
    """Some file systems say yes to every lock."""
    try:
        _give_back(_take(path, fcntl.LOCK_SH))
    except BlockingIOError:
        return False
    return True
