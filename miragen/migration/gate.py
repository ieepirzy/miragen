"""The gate in front of every piece of work for an instance: may it run here?

docs/design/instance-migration.md has the rules ("One owner at a time"). An instance
that has never moved has no record, and for it nothing is different: it runs, also where
the volume or its lock is missing. For any other, "cannot tell" means that it does not run.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from miragen.migration import handover
from miragen.migration.bundle import HISTORY
from miragen.migration.errors import (
    Busy,
    CannotCarry,
    HandedOver,
    NotHere,
    RanOut,
    Unclear,
    Waits,
)
from miragen.migration.state import sha256
from miragen.migration.volume import PASSES, Record, Volume

logger = logging.getLogger(__name__)


def enter(volume: Volume, instance: str) -> Callable[[], None]:
    """Before a turn, a launch, a rotation, a deletion or an approved call. Returns what
    has to be called when the work is over. Raises NotHere, and then nothing ran.

    The lock first and then the record, or a step of a move could come in between."""
    try:
        return _enter(volume, instance)
    except RanOut:
        _end_suspend(volume, instance)
        return _enter(volume, instance)


def _enter(volume: Volume, instance: str) -> Callable[[], None]:
    unlocked = None
    try:
        leave = volume.share(instance)
    except BlockingIOError:
        raise NotHere(f"instance '{instance}' is being moved; nothing ran. Try again later. If this "
                      f"does not end, look which process holds {volume.lock_path(instance)}") from None
    except OSError as exc:
        unlocked, leave = exc, volume.without_lock(instance, exc)
    try:
        record = volume.read(instance)
        judge(volume, instance, record)
        if record is not None and unlocked is not None:
            raise _not_locked(volume, instance, unlocked)
    except NotHere:
        leave()
        raise
    except BaseException as exc:
        leave()
        if not isinstance(exc, Exception):
            raise
        # A fault in here must not start an agent, and must not cost a caller the answer.
        logger.exception("instance '%s': who may run it cannot be told", instance)
        raise Unclear(f"instance '{instance}' does not run: miragen cannot tell if it may "
                      f"({type(exc).__name__}). Its log has the rest") from exc
    return leave


def _end_suspend(volume: Volume, instance: str) -> None:
    """A driver that has died must not block the instance for ever."""
    try:
        handover.settle(volume, instance)
    except Busy as exc:
        raise NotHere(f"{exc}; nothing ran. Try again later") from exc
    except CannotCarry as exc:
        why = f"instance '{instance}' does not run: its move is over, and miragen could not end it. {exc}"
        passes = isinstance(exc.__cause__, OSError) and exc.__cause__.errno in PASSES
        raise (NotHere if passes else Unclear)(why) from exc


def judge(volume: Volume, instance: str, record: Record | None) -> None:
    """NotHere, if the instance may not run here."""
    volume.check_known(instance, record)
    if record is not None and record.state != "active":
        raise _not_here(volume, record)


def check_readable(volume: Volume, instance: str) -> None:
    """Before an answer about its conversation: NotHere, if what lies here is not the whole
    of it. Until it is released everybody may read it here."""
    record = volume.read(instance)
    if record is not None and record.state == "suspended" and (
            volume.place(instance)[volume.parts[0]].sha256() is not None):
        return
    judge(volume, instance, record)


def _not_locked(volume: Volume, instance: str, why: OSError) -> NotHere:
    said = (f"instance '{instance}' does not run: it has moved before, and now its lock cannot be "
            f"taken ({why.strerror}), so nobody can tell if it may run here. ")
    if why.errno in PASSES:
        return NotHere(said + "Try again later")
    return Unclear(said + f"An operator has to look why {volume.root} cannot be written to or locked")


def _not_here(volume: Volume, record: Record) -> NotHere:
    name = record.instance
    if record.state == "handed_over":
        return HandedOver(_moved(volume, record), runtime_id=record.move.accepted.target_runtime_id)
    if record.state == "suspended":
        move = record.move
        why = f"instance '{name}' is being moved (migration {short(move.migration_id)}); nothing ran. "
        if not handover.ran_out(volume, record):
            return NotHere(why + "Try again later", migration_id=move.migration_id)
        return RanOut(why + f"It was not released by {move.until:%Y-%m-%d %H:%M} UTC, so it goes on here "
                      "with the next turn", migration_id=move.migration_id)
    import_id = record.arrival.accepted.import_id
    return Waits(
        f"instance '{name}' has arrived here and may not run yet; nothing ran. Somebody has to "
        "activate it with the grant of the runtime that it comes from, or discard it "
        f"(import {short(import_id)})", import_id=import_id)


def short(name: str) -> str:
    """The start of an id is enough to find it, and does not look like a key to whatever
    cleans texts of keys. The answer has the whole one beside the text."""
    return f"{name[:12]}..."


def _moved(volume: Volume, record: Record) -> str:
    """For a person, who may be here because the target is gone."""
    name, move = record.instance, record.move
    said = (f"instance '{name}' has moved to runtime {short(move.accepted.target_runtime_id)}, on "
            f"{move.released_at:%Y-%m-%d %H:%M} UTC. It does not run here any more: send it there. ")
    if (copy := old_copy(volume, record)) is None:
        return said + "There is no copy of its conversation here"
    path = "<name>.json" if copy.parent == volume.histories else f".migration/kept/<name>/{copy.name}"
    return said + (
        f"If that runtime is lost for good: in {volume.histories} the conversation as it left is still "
        f"there, as {path}{'' if _is_there(copy) else ' (miragen cannot look into it now)'}. "
        "Copied to <new name>.json it goes on under the new name. That is a fork, "
        "another instance with an identity of its own, and what happened after the move is not in "
        f"it. There is no switch that starts '{name}' here again: a runtime that is lost and one "
        "that cannot be reached look the same from here, and then two copies of it could run")


def old_copy(volume: Volume, record: Record) -> Path | None:
    """Of an instance that has moved: where its conversation lies here, as it left."""
    kept, place = volume.kept(record.instance)[HISTORY], volume.histories / f"{record.instance}.json"
    if _is_there(kept) is not False:
        return kept
    # A crash while it was taken back leaves it there, until the next step or start.
    with suppress(OSError):
        if sha256(place) == record.move.exported.files.get(HISTORY, ""):
            return place
    return None


def _is_there(path: Path) -> bool | None:
    """None: nobody can tell."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return None
    return True
