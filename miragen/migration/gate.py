"""The gate in front of every piece of work for an instance: may it run here?

docs/design/instance-migration.md has the rules ("One owner at a time"). An instance
that has never moved has no record, and for it nothing is different: it runs, also where
the volume or its lock is missing. For any other, "cannot tell" means that it does not run.
"""

from __future__ import annotations

from collections.abc import Callable

from miragen.migration.bundle import HISTORY
from miragen.migration.errors import HandedOver, NotHere, Unclear
from miragen.migration.volume import Record, Volume


def enter(volume: Volume, instance: str) -> Callable[[], None]:
    """Before a turn, a launch, a rotation, a deletion or an approved call. Returns what
    has to be called when the work is over. Raises NotHere, and then nothing ran.

    The lock first and then the record, or a step of a move could come in between."""
    try:
        shared = volume.share(instance)
    except BlockingIOError:
        raise NotHere(f"instance '{instance}' is being moved; nothing ran") from None
    leave = shared or volume.without_lock(instance)
    try:
        record = volume.read(instance)
        volume.check_known(instance, record)
        if record is not None:
            if shared is None:
                raise Unclear(
                    f"instance '{instance}' does not run: it has moved before, and now its lock cannot "
                    "be taken, so nobody can tell whether it may run here. An operator has to look why "
                    f"{volume.root} cannot be written to or locked")
            if record.state != "active":
                raise _not_here(volume, record)
    except BaseException:
        leave()
        raise
    return leave


def _not_here(volume: Volume, record: Record) -> NotHere:
    name = record.instance
    if record.state == "handed_over":
        return HandedOver(_moved(volume, record), runtime_id=record.move.accepted.target_runtime_id)
    if record.state == "suspended":
        why = f"instance '{name}' is being moved (migration {record.move.migration_id}); nothing ran. "
        if volume.now() < record.move.until:
            return NotHere(why + "Try again later")
        # No answer that asks to try again, for something that does not end by itself.
        return Unclear(why + f"The move should have been over by {record.move.until:%Y-%m-%d %H:%M} UTC. "
                       "This version of miragen cannot take it back; the one that began it can")
    return NotHere(
        f"instance '{name}' has arrived here and may not run yet; nothing ran. It waits for the "
        f"grant of the runtime that it comes from (import {record.arrival.accepted.import_id})")


def _moved(volume: Volume, record: Record) -> str:
    """For a person, who may be here because the target is gone."""
    name, move = record.instance, record.move
    said = (f"instance '{name}' has moved to runtime {move.accepted.target_runtime_id}, on "
            f"{move.released_at:%Y-%m-%d %H:%M} UTC. It does not run here any more. ")
    kept = volume.kept(name)[HISTORY]
    if not kept.exists():
        return said + "The copy of the conversation that was here is deleted"
    return said + (
        f"If that runtime is lost for good: the conversation as it left is still in {kept}. Copied "
        f"to {volume.histories}/<new name>.json it goes on under the new name. That is a fork, "
        "another instance with an identity of its own, and what happened after the move is not in "
        f"it. There is no switch that starts '{name}' here again: a runtime that is lost and one "
        "that cannot be reached look the same from here, and then two copies of it could run")
