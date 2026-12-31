"""Who owns an instance: one record per instance on the runtime's own volume, a lock
for it, and the places a conversation can lie in.

    <histories>/<instance>.json, .runs.jsonl    where miragen looks for it
    <histories>/.migration/
        locks/<instance>.lock     shared for work, exclusive for a step of a move
        records/<instance>.json   none: the instance has never moved
        kept/<instance>/          the copy that stays when it has moved away
        incoming/<instance>/      one that has arrived and may not run yet
        carried/<instance>.json   run records that came with it
        receipts/<instance>/      how each import here ended
        stray/<instance>/<time>/  a conversation that an older version began meanwhile
        seen/<instance>/<time>/   the same, after an operator has looked
        runtime-id                made for the first move

What is assumed of the volume: `flock` works between all processes that use it, and
they run as the same user. Then it does not matter if they are in one container or in
several. That holds on every local Linux file system, and on NFS from version 4 on.
Several machines on another kind of network file system may each have a lock of their
own, and miragen cannot see that. Where `flock` itself fails or locks nothing, no move
can begin, and work goes on as it did before there were moves. Nothing deletes a lock
file yet. Whoever takes a lock looks if the file is still the one at its path, because a
lock on a file that is gone is one that nobody else sees.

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
import re
import stat
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from miragen.migration import disk
from miragen.migration.bundle import HISTORY, RUNS, SAVES, Holder
from miragen.migration.errors import Busy, CannotCarry, NotHere, Unclear, quoted
from miragen.migration.grants import (
    Acceptance,
    Grant,
    Hex64,
    Id,
    Receipt,
    Signed,
    Strict,
    verified,
)
from miragen.migration.requirements import Few
from miragen.migration.state import Keeps, Messages, Plain, Slot
from miragen.models import INSTANCE_NAME_PATTERN

logger = logging.getLogger(__name__)

RECORD_MAX = 1024 * 1024
# What ends by itself. For anything else trying again changes nothing.
PASSES = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR, errno.EAGAIN, errno.EBUSY})

_LOCK_TRIES = 20
_SPEAK = ("records", "stray", "incoming", "kept")  # of an instance that has moved or moves
_PLACES = (*_SPEAK, "carried", "receipts", "seen")

# Work that runs without a lock, by lock file: at least this process does not begin a
# move in the middle of it.
_unlocked: Counter[Path] = Counter()


class Exported(Strict):
    bundle_id: Hex64
    files: dict[str, Hex64]  # of each part, where the agent looks for it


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
    source_runtime_id: Id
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
    holders: Few[Holder]  # who had it before this side
    # Moves that are over, also the ones that brought it here: a late request changes nothing.
    ended: Few[Id] = Field(default_factory=list)
    move: Move | None = None
    arrival: Arrival | None = None
    receipt: Signed | None = None  # how it came here, or that it has started elsewhere
    previous: Record | None = None  # what an import replaced
    # Of an instance that has come back: the old copy, until it is deleted.
    replaced: dict[str, Hex64] | None = None

    @property
    def holds_key(self) -> bool:
        return self.arrival is not None or (self.move is not None and self.move.private_key is not None)

    @model_validator(mode="after")
    def _whole(self) -> Record:
        """Each state has all of its own parts, none of another, and they are about the
        same move. Whoever reads a record relies on that."""
        if self.epoch > self.offered:
            raise ValueError("an epoch that was never offered")
        if self.replaced is not None and self.state != "active":
            raise ValueError("an old copy that this state does not have")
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
            self._check_receipt(move.accepted)
        elif self.receipt is not None and self.state != "active":
            raise ValueError("a receipt that this state does not have")
        if arrival is not None and self.epoch != self.offered:
            raise ValueError("an arrival with two epochs")
        if before is not None and (before.state, before.instance, before.uid) != (
                "handed_over", self.instance, self.uid):
            raise ValueError("it cannot have replaced that")
        return self

    def _check_receipt(self, accepted: Acceptance) -> None:
        """With one the old copy here is deleted."""
        if self.receipt is None:
            return
        try:
            receipt = verified(self.receipt, accepted.receipt_key, Receipt)
        except CannotCarry as exc:
            raise ValueError(str(exc)) from None
        if (receipt.names(), receipt.outcome) != (accepted.names(), "active"):
            raise ValueError("a receipt for something else")

    def _check_grant(self, move: Move) -> None:
        accepted = move.accepted
        if (accepted.migration_id, accepted.bundle_id) != (move.migration_id, move.exported.bundle_id):
            raise ValueError("an acceptance of something else")
        try:
            grant = verified(move.grant, move.public_key, Grant)
        except CannotCarry as exc:
            raise ValueError(str(exc)) from None
        if grant.names() != accepted.names():
            raise ValueError("a grant for something else")


_AT_SOURCE = ("suspended", "handed_over")
_AT_TARGET = ("importing", "prepared")


class Volume:
    """The messages have `<name>` in a path and not the instance, because whatever cleans
    a text of keys on its way to the hub takes a long path for one. It also cuts the text
    at 900 characters."""

    def __init__(self, histories: Path, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
                 keeps: Keeps | None = None) -> None:
        self.histories = histories
        self.root = histories / ".migration"
        self.now = clock
        self.keeps = keeps or Messages(histories)

    # -- places ------------------------------------------------------------------------

    @property
    def parts(self) -> tuple[str, ...]:
        """In the order in which they go out of sight."""
        return (*self.keeps.parts, RUNS)

    def place(self, instance: str) -> dict[str, Slot]:
        """Where the agent looks for each part."""
        return {**self.keeps.slots(instance), RUNS: Plain(self.root / "carried" / f"{instance}.json")}

    def kept(self, instance: str) -> dict[str, Path]:
        return self._out_of_sight("kept", instance)

    def incoming(self, instance: str) -> dict[str, Path]:
        return self._out_of_sight("incoming", instance)

    def _out_of_sight(self, place: str, instance: str) -> dict[str, Path]:
        return {name: self.root / place / instance / name.rpartition("/")[2] for name in self.parts}

    def stray(self, instance: str) -> Path:
        return self.root / "stray" / instance

    def receipts(self, instance: str) -> Path:
        return self.root / "receipts" / instance

    def runtime_id(self) -> str:
        """Made for the first move, and the same from then on."""
        path = self.root / "runtime-id"
        with self._locked(self.root / "locks" / ".runtime-id", fcntl.LOCK_EX):
            if not os.path.lexists(path):
                disk.write(path, uuid4().hex.encode())
            try:
                found = _plain(path).decode(errors="replace")
            except NotPlain:
                found = ""
        if not re.fullmatch("[0-9a-f]{32}", found):
            raise CannotCarry(f"{path} is damaged. It says which runtime this is, and nothing can move "
                              "before an operator has put the right one back")
        return found

    def known(self) -> list[str]:
        """Every instance that something here speaks of, by the names of the files. OSError."""
        names: set[str] = set()
        if wrong := self._no_directory():
            raise OSError(errno.ENOTDIR, wrong)
        for place in _SPEAK:
            with suppress(FileNotFoundError):
                names.update(name.removesuffix(".json") for name in self._entries(self.root / place))
        return sorted(names)

    def nothing_moved(self) -> bool:
        """Nothing here speaks of a move of any instance, or there is no volume."""
        try:
            return not self.known()
        except OSError:
            return self._no_volume()

    def _no_volume(self) -> bool:
        """Or one that nobody can look into."""
        try:
            self._kind(self.root)
        except OSError:
            return True
        return False

    # How it looks at what is there. miragend, which the agent must not lead anywhere,
    # does it in another way (miragen/daemon/agent_volume.py).

    def _kind(self, path: Path) -> int:
        """`lstat` works also when this process has no file descriptor left."""
        return os.lstat(path).st_mode

    def _entries(self, directory: Path) -> list[str]:
        return disk.entries(directory)

    def _content(self, path: Path) -> bytes:
        return _plain(path)

    def _no_directory(self) -> str | None:
        """What is in the way, if a link or a file is where one of the directories belongs.
        A link can lead anywhere, and one that leads to nowhere looks as if nothing had moved."""
        for directory in (self.root, *(self.root / place for place in (*_PLACES, "locks"))):
            try:
                mode = self._kind(directory)
            except OSError:
                continue  # not there; and what cannot be looked at stops whoever reads it
            if not stat.S_ISDIR(mode):
                return f"{directory} is a {'link' if stat.S_ISLNK(mode) else 'file'} and not a directory"
        return None

    def sync(self, instance: str) -> None:
        """All that a step can have changed. One that was cut short may have changed a
        directory last, and then a power cut can still undo that. OSError."""
        if self._no_volume():
            return
        own = [self.root / place / instance for place in _PLACES]
        for directory in (self.histories.parent, self.histories, self.root,
                          *(self.root / place for place in _PLACES), *own):
            if directory.is_dir():
                disk.sync(directory)
                if directory in own:
                    for path in directory.iterdir():
                        if path.is_dir():
                            disk.sync(path)

    def _record(self, instance: str) -> Path:
        return self.root / "records" / f"{instance}.json"

    # -- the record --------------------------------------------------------------------

    def read(self, instance: str) -> Record | None:
        """None: it has never moved, or the volume is not there at all. When there is a
        record and it cannot be read, nobody knows who may run the instance."""
        path = self._record(instance)
        if wrong := self._no_directory():
            raise Unclear(
                f"instance '{instance}' does not run: miragen cannot tell if it may, because {wrong}. An "
                "operator has to look what it is and how it came there. If an instance here has ever "
                "moved, the directory has to come back. If none has, move it away")
        if not self._is_there(instance, path):
            return None
        try:
            record = Record.model_validate_json(self._content(path))
        except OSError as exc:
            raise self._cannot_see(instance, path, exc) from exc
        except ValidationError as exc:
            # Only places: pydantic's own text quotes the keys that are in it.
            places = sorted({".".join(map(str, error["loc"])) or "(top)" for error in exc.errors()})
            why = f"not valid at {quoted(places)}"
        except NotPlain as exc:
            why = str(exc)
        else:
            if record.instance == instance:
                return record
            why = "it is about another instance"
        raise Unclear(
            f"instance '{instance}' does not run: {path.parent}/<name>.json says who may run it, and it is damaged "
            f"({why}). If a newer version of miragen wrote it, run that version again. If not, an "
            "operator has to find out where the instance is. Without that file it runs here, so "
            "move it away only if no other runtime has the instance")

    def write(self, record: Record) -> Record:
        """Only one with a key in it is for the agent's user alone. miragend can be another
        user, and has to see that an instance has moved."""
        # Left out when there is none, so that a version that does not know it can read the
        # record. The one that an import replaced never has one.
        without = {"previous": {"replaced"}} | ({"replaced": True} if record.replaced is None else {})
        disk.write(self._record(record.instance), record.model_dump_json(indent=1, exclude=without).encode(),
                   0o600 if record.holds_key else 0o644)
        return record

    def forget(self, instance: str) -> None:
        disk.remove(self._record(instance))

    def check_known(self, instance: str, record: Record | None) -> None:
        """Nothing here that nobody can account for."""
        left = {place: names for place in ("incoming", "kept", "stray")
                if (names := self._left(instance, self.root / place / instance))}
        if record is None and left:
            raise Unclear(
                f"instance '{instance}' does not run: it has moved before, and the record of who may run "
                "it is gone. An operator has to find out where it is. If another runtime has it, or may "
                "have it, leave everything as it is: only that still stops it here. If none has "
                f"it, {self._way_back(instance, left)}")
        if "stray" in left:
            raise Unclear(
                f"instance '{instance}' does not run and does not move: an older version of miragen "
                "began another conversation under its name. An operator has to look at it, and then move "
                f"it out of {self.root}/stray/<name>. Delete nothing")
        if record is None or record.state != "active":
            return
        if record.replaced is not None:
            left.pop("kept", None)  # a copy that is about to be deleted
        if left:
            raise Unclear(
                f"instance '{instance}' does not run: its record says that it runs here, and in "
                f"{' and '.join(f'.migration/{place}' for place in left)} there is something of a move that "
                "is not over. That can be half a backup. An operator has to find out where the instance is. "
                "If another runtime has it, or may have it, leave everything as it is. If none has "
                f"it, {self._way_back(instance, left)}")

    def _way_back(self, instance: str, left: dict[str, list[str]]) -> str:
        """To a conversation that may run here and nothing left of a move, for a person. It
        names only what is there now, so it is also right for one who reads it again after
        each step. A conversation can lie in several places, and only a person can tell which
        is the right one."""
        history, saves = (part.rpartition("/")[2] for part in (HISTORY, SAVES))
        place, saved = (self.histories / f"{instance}{end}" for end in (".json", ".runs.jsonl"))
        there = [f".migration/{name}/<name>/{history}" for name in ("incoming", "kept")
                 if history in left.get(name, [])]
        in_place = self._is_there(instance, place)
        look = ("Look which one also has the earlier turns: {}. The newest may not, and dates can "
                "mislead. ")
        said = (f"do this in {self.histories}, where <name> is its name. Delete nothing, put what has "
                "to go outside of it. ")
        if there and (self._is_there(instance, saved) or any(saves in names for names in left.values())):
            said += ("With each conversation goes, before it, what its runs saved: <name>.runs.jsonl, or "
                     f"the {saves} beside it. ")
        if there and in_place:
            said += look.format(", ".join(["<name>.json", *there])) + (
                "If it is not the first, the first has to go and it takes its place. Then ")
        elif len(there) > 1:
            said += look.format(", ".join(there)) + "Move it to <name>.json. Then "
        elif there:
            said += f"Move {there[0]} to <name>.json. Then "
        elif in_place:
            said += "Leave <name>.json as it is. "
        else:
            said += "Its own conversation is not here any more, so it will begin an empty one. "
        rest = ", ".join(f".migration/{name}/<name>" for name in left)
        return said + (f"{'all' if said.endswith('Then ') else 'All'} still in {rest} has to go. "
                       "Then it runs here")

    def _left(self, instance: str, directory: Path) -> list[str]:
        """What lies in it. A crash can leave an empty one."""
        if not self._is_there(instance, directory):
            return []
        try:
            return self._entries(directory)
        except OSError as exc:
            raise self._cannot_see(instance, directory, exc) from exc

    def _is_there(self, instance: str, path: Path) -> bool:
        try:
            self._kind(path)
        except FileNotFoundError:
            return False
        except OSError as exc:
            if self._no_volume():
                return False
            raise self._cannot_see(instance, path, exc) from exc
        return True

    def _cannot_see(self, instance: str, path: Path, exc: OSError) -> NotHere:
        if exc.errno in PASSES:
            return NotHere(f"instance '{instance}' cannot run right now: miragen cannot see if it may "
                           f"({exc.strerror}). Nothing ran. Try again later")
        return Unclear(
            f"instance '{instance}' does not run: miragen cannot see if it may ({path}: "
            f"{exc.strerror}). An operator has to repair that. Everything in {self.root} has to belong "
            "to the user that the agent runs as, also after a restore. Do not delete anything there")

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


class NotPlain(Exception):
    pass


def _plain(path: Path) -> bytes:
    """What is in a file of the size that a record can have. No link, which can lead
    anywhere, and no pipe, which never answers."""
    if stat.S_ISLNK(os.lstat(path).st_mode):
        raise NotPlain("it is a link")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NotPlain("it is not a file")
        with open(fd, "rb", closefd=False) as file:
            data = file.read(RECORD_MAX + 1)
    finally:
        os.close(fd)
    if len(data) > RECORD_MAX:
        raise NotPlain(f"it is larger than {RECORD_MAX} bytes")
    return data


def _take(path: Path, how: int) -> int:
    for directory in (path.parent.parent, path.parent):
        with suppress(FileNotFoundError):
            if not stat.S_ISDIR(os.lstat(directory).st_mode):  # a link can lead anywhere
                raise OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(directory))
    if not path.parent.is_dir():  # without `disk.make`, which would wait for the disk
        path.parent.parent.mkdir(mode=0o755, exist_ok=True)
        path.parent.mkdir(mode=0o755, exist_ok=True)
    for _ in range(_LOCK_TRIES):
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            fcntl.flock(fd, how | (fcntl.LOCK_NB if how == fcntl.LOCK_SH else 0))
            if _is_at(path, fd):
                return fd
        except BaseException:
            os.close(fd)
            raise
        # Deleted after it was opened: whoever comes next would lock another file.
        os.close(fd)
        time.sleep(0.001)
    raise OSError(errno.EBUSY, "it is deleted again and again", str(path))


def _is_at(path: Path, fd: int) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.lstat(path))
    except FileNotFoundError:
        return False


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
