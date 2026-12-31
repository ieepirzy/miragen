"""The steps of a move, at both sides.

docs/design/instance-migration.md has the rules and the reasons ("One owner at a time"),
and tests/migration/handover_model.py tries them in every order. Three things hold for
each step here:

- It holds the instance's lock alone, and reads the record inside it.
- It first puts right what a crash left behind (`_settled`).
- It moves files first and writes the record last. So the record always says where the
  files belong, and a step that was cut short did not happen.

Asking again after a lost answer gives the same answer. Nothing calls these yet but the
start of the agent and the gate, and for an instance that has never moved they do nothing.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from pydantic import ValidationError

from miragen.migration import disk
from miragen.migration.bundle import (
    RUNS,
    Bundle,
    Environment,
    Holder,
    Identity,
    Manifest,
    Part,
    bundle_id,
    encode,
)
from miragen.migration.errors import Busy, CannotCarry, MigrationError, Unclear, quoted
from miragen.migration.grants import (
    Acceptance,
    Grant,
    Receipt,
    Signed,
    new_key,
    sign,
    unverified,
    verified,
)
from miragen.migration.requirements import Requirements, this_runtime
from miragen.migration.state import Slot, sha256
from miragen.migration.volume import Arrival, Exported, Move, Record, Volume
from miragen.models import INSTANCE_NAME_PATTERN

logger = logging.getLogger(__name__)

SUSPEND_LASTS = timedelta(minutes=30)
PREPARED_LASTS = timedelta(hours=24)
_ENDED_KEPT = 100
_HOLDERS_KEPT = 1_000  # what a bundle can list


# ── What every step begins with ───────────────────────────────────────────────


@contextmanager
def _step(volume: Volume, instance: str) -> Iterator[Record | None]:
    with _alone(volume, instance) as record:
        volume.check_known(instance, record)
        if record is not None and ran_out(volume, record):
            record = volume.write(_rolled_back(record))
        yield record


@contextmanager
def _alone(volume: Volume, instance: str) -> Iterator[Record | None]:
    try:
        with volume.exclusive(instance):
            # A step that is repeated answers from the record. What it has signed must not
            # leave before the record is safely on the disk, also if the first try died.
            volume.sync(instance)
            yield _settled(volume, instance)
    except OSError as exc:
        raise CannotCarry(f"instance '{instance}': {exc.strerror or exc} ({exc.filename or volume.root}). "
                          "Repair that and ask again: a step that was cut short can be repeated") from exc


def settle(volume: Volume, instance: str) -> None:
    """Puts right what a crash left behind, and ends a suspend that has run out."""
    with _step(volume, instance):
        pass


def _settled(volume: Volume, instance: str) -> Record | None:
    """What the record says, after making it true. Holding the lock."""
    record = volume.read(instance)
    if record is None:
        return None
    kept, incoming = volume.kept(instance), volume.incoming(instance)
    if record.state == "active":
        _file_receipt(volume, record)
        if record.replaced is not None:
            _delete(kept, record.replaced)
            record = volume.write(_with(record, replaced=None))
    elif record.state == "suspended":
        _put(volume, instance, kept, record.move.exported.files if record.move.exported else {})
    elif record.state == "handed_over":
        if record.receipt is not None:
            _delete(kept, record.move.exported.files)
        _hide(volume, instance, kept, record.move.exported.files)
    elif record.state == "prepared":
        _hide(volume, instance, incoming, record.arrival.files)
    else:
        _hide(volume, instance, incoming, {})
        return _undone(volume, record)
    return record


def ran_out(volume: Volume, record: Record) -> bool:
    """A driver that has died must not block the instance for ever."""
    return record.state == "suspended" and volume.now() >= record.move.until


def _hide(volume: Volume, instance: str, target: Mapping[str, Path], own: Mapping[str, str]) -> None:
    """Out of the agent's sight. What is not the instance's own was put there by a version
    that knows nothing of this, and gets a place where nobody loses it."""
    aside = _aside(volume, instance)
    for name in volume.parts:
        slot = volume.place(instance).get(name)
        digest = slot.sha256() if slot is not None else None
        if digest is None:
            continue
        if digest == own.get(name) and not os.path.lexists(target[name]):
            slot.hide(target[name])
        else:
            _set_aside(slot, aside / target[name].name, instance)


def _put(volume: Volume, instance: str, source: Mapping[str, Path], own: Mapping[str, str]) -> None:
    """Where the agent looks, the conversation itself last."""
    _only(source, own)
    aside = _aside(volume, instance)
    for name in reversed(volume.parts):
        if os.path.lexists(source[name]):
            slot = volume.place(instance)[name]
            if slot.sha256() is not None:
                _set_aside(slot, aside / source[name].name, instance)
            slot.put(source[name])
    _remove_directory(source)


def _aside(volume: Volume, instance: str) -> Path:
    return volume.stray(instance) / f"{volume.now():%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"


def _set_aside(slot: Slot, target: Path, instance: str) -> None:
    logger.warning("instance '%s': an older version left a conversation; it goes to %s", instance, target)
    slot.hide(target)


def _only(places: Mapping[str, Path], own: Mapping[str, str]) -> None:
    """Nothing is moved or deleted that the record does not speak of."""
    for name, path in places.items():
        if (digest := sha256(path)) is not None and digest != own.get(name):
            raise Unclear(f"{path} is not from this move. An operator has to look what it is, and move it "
                          "away. Delete nothing")


def _delete(places: Mapping[str, Path], own: Mapping[str, str]) -> None:
    _only(places, own)
    for path in places.values():
        disk.remove(path)
    _remove_directory(places)


def _remove_directory(places: Mapping[str, Path]) -> None:
    disk.remove(next(iter(places.values())).parent)


def _digests(slots: Mapping[str, Slot]) -> dict[str, str]:
    """Of the parts that are there."""
    return {name: digest for name, slot in slots.items() if (digest := slot.sha256()) is not None}


def _out_of_sight(places: Mapping[str, Path]) -> dict[str, str]:
    return {name: digest for name, path in places.items() if (digest := sha256(path)) is not None}


def _refuse(record: Record | None, instance: str, what: str) -> CannotCarry:
    state = "has never moved" if record is None else f"is {record.state} here (epoch {record.epoch})"
    return CannotCarry(f"{what}: instance '{instance}' {state}")


# ── The source ────────────────────────────────────────────────────────────────


class Contents(NamedTuple):
    """What a bundle has besides the names of the move."""

    parts: list[Part]
    requirements: Requirements
    environment: Environment | None
    left_behind: list[str]
    to_look_at: list[str]


def suspend(volume: Volume, instance: str, migration_id: str, *,
            problems: Callable[[], list[str]], lasts: timedelta = SUSPEND_LASTS) -> Record:
    """No new work from here on. `problems`: what else is in the way, asked when nothing
    can begin any more."""
    with _step(volume, instance) as record:
        if record is None:
            record = Record(instance=instance, uid=uuid4().hex, state="active", epoch=1, offered=1,
                            holders=[])
        if record.state == "suspended" and record.move.migration_id == migration_id:
            return record
        if record.state != "active":
            raise _refuse(record, instance, "cannot suspend")
        if migration_id in record.ended:
            raise CannotCarry(f"migration {migration_id} has ended already")
        if volume.parts[0] not in _digests(volume.place(instance)):
            raise CannotCarry(f"instance '{instance}' has no conversation")
        if found := problems():
            raise CannotCarry("; ".join(found))
        private, public = new_key()
        now = volume.now()
        return volume.write(_with(
            record, state="suspended", offered=record.offered + 1, receipt=None,
            move=Move(migration_id=migration_id, suspended_at=now, until=now + lasts,
                      private_key=private, public_key=public)))


def export(volume: Volume, instance: str, migration_id: str,
           pack: Callable[[Record], Contents]) -> bytes:
    """The manifest of the bundle. From now on only an acceptance of this one counts."""
    with _step(volume, instance) as record:
        move = _suspended(record, instance, migration_id, "cannot export")
        files = _digests(volume.place(instance))
        packed = pack(record)
        # The run records are put together for the bundle. Everything else goes as it is.
        listed = {part.name: part.sha256 for part in packed.parts if part.name != RUNS}
        if listed != {name: digest for name, digest in files.items() if name != RUNS}:
            raise Busy(f"instance '{instance}' changed while it was read. Is something still running? "
                       "Export it again")
        holder = Holder(runtime_id=volume.runtime_id(), epoch=record.epoch)
        manifest = encode(Manifest(
            format="miragen/instance-bundle/v1", purpose="move", tier="instance-state",
            migration_id=migration_id, created_at=move.suspended_at,
            instance=Identity(name=instance, uid=record.uid, epoch=record.offered,
                              holders=[*record.holders, holder][-_HOLDERS_KEPT:]),
            source_runtime_id=holder.runtime_id, source=this_runtime(), grant_key=move.public_key,
            requirements=packed.requirements, environment=packed.environment,
            left_behind=packed.left_behind, to_look_at=packed.to_look_at, parts=packed.parts))
        exported = Exported(bundle_id=bundle_id(manifest), files=files)
        volume.write(_with(record, move=_with(move, exported=exported)))
        return manifest


def release(volume: Volume, instance: str, accepted: Acceptance) -> Signed:
    """The point of no return for this side: the one grant, for that one import."""
    with _step(volume, instance) as record:
        if record is not None and record.state == "handed_over" and record.move.accepted == accepted:
            return record.move.grant
        move = _suspended(record, instance, accepted.migration_id, "cannot release")
        if move.exported is None or accepted.bundle_id != move.exported.bundle_id:
            raise CannotCarry("that is not the last bundle that was exported here; export again")
        if (accepted.instance, accepted.uid, accepted.epoch) != (instance, record.uid, record.offered):
            raise CannotCarry("this acceptance is about something else")
        if accepted.target_runtime_id == volume.runtime_id():
            raise CannotCarry("the target is this runtime, or a copy of its volume")
        if _digests(volume.place(instance)) != move.exported.files:
            raise CannotCarry("the conversation has changed since the export; export again")
        kept = volume.kept(instance)
        _hide(volume, instance, kept, move.exported.files)
        if _out_of_sight(kept) != move.exported.files:  # work that has no lock came in between
            raise Busy("the conversation changed just now; export again")
        grant = sign(Grant(**accepted.names()), move.private_key)
        volume.write(_with(record, state="handed_over", move=_with(
            move, private_key=None, accepted=accepted, grant=grant, released_at=volume.now())))
        return grant


def roll_back(volume: Volume, instance: str, migration_id: str) -> Record:
    with _step(volume, instance) as record:
        if record is not None and record.state == "active" and migration_id in record.ended:
            return record
        _suspended(record, instance, migration_id, "cannot roll back")
        return volume.write(_rolled_back(record))


def take_back(volume: Volume, instance: str, receipt: Signed) -> Record:
    """After the release, with the target's word that its import is dead."""
    with _step(volume, instance) as record:
        if record is not None and record.state == "active" and record.receipt == receipt:
            return record
        _receipt_for(record, instance, receipt, "dead")
        kept, files = volume.kept(instance), record.move.exported.files
        if _out_of_sight(kept) != files:
            raise CannotCarry(f"{next(iter(kept.values())).parent} is not what was there at the release")
        _put(volume, instance, kept, files)
        return volume.write(_with(
            record, state="active", epoch=record.offered + 1, offered=record.offered + 1,
            holders=[*record.holders, Holder(runtime_id=volume.runtime_id(), epoch=record.epoch)][-_HOLDERS_KEPT:],
            move=None, receipt=receipt, ended=_and_ended(record)))


def delete_copy(volume: Volume, instance: str, receipt: Signed) -> Record:
    """The record stays, so that a late caller is still told where the instance is."""
    with _step(volume, instance) as record:
        _receipt_for(record, instance, receipt, "active")
        volume.write(_with(record, receipt=receipt))
        return _settled(volume, instance)


def _suspended(record: Record | None, instance: str, migration_id: str, what: str) -> Move:
    if record is None or record.state != "suspended":
        raise _refuse(record, instance, what)
    if record.move.migration_id != migration_id:
        raise CannotCarry(f"{what}: instance '{instance}' is suspended for migration "
                          f"{record.move.migration_id}")
    return record.move


def _receipt_for(record: Record | None, instance: str, signed: Signed, outcome: str) -> None:
    if record is None or record.state != "handed_over":
        raise _refuse(record, instance, "this receipt changes nothing")
    accepted = record.move.accepted
    receipt = verified(signed, accepted.receipt_key, Receipt)
    if receipt.names() != accepted.names():
        raise CannotCarry("this receipt is about something else")
    if receipt.outcome != outcome:
        raise CannotCarry(f"this receipt says that the import is {receipt.outcome}")


def _rolled_back(record: Record) -> Record:
    # Without the key an acceptance is worth nothing any more.
    return _with(record, state="active", move=None, ended=_and_ended(record))


def _and_ended(record: Record) -> list[str]:
    return [*record.ended, record.move.migration_id][-_ENDED_KEPT:]


# ── The target ────────────────────────────────────────────────────────────────


def import_(volume: Volume, bundle: Bundle, import_id: str, *,
            problems: Callable[[], list[str]] = list) -> Acceptance:
    """Everything is here and compared, and nothing runs yet."""
    manifest = bundle.manifest
    who, instance = manifest.instance, manifest.instance.name
    disk.make(volume.histories)  # as the first turn would
    with _step(volume, instance) as record:
        if ended := _ended(volume, instance, import_id):
            raise CannotCarry(f"import {import_id} is {ended[1]} already")
        if record is not None and record.state == "prepared":
            accepted = record.arrival.accepted
            if (accepted.import_id, accepted.bundle_id) == (import_id, bundle.id):
                return accepted
        if manifest.source_runtime_id == volume.runtime_id():
            raise CannotCarry("this is the runtime that it comes from, or a copy of its volume")
        _name_is_free(volume, record, bundle)
        files = {part.name: part.sha256 for part in manifest.parts}
        if volume.parts[0] not in files:
            raise CannotCarry("there is no conversation in the bundle")
        if more := sorted(files.keys() - set(volume.parts)):
            raise CannotCarry(f"this agent has no place for {quoted(more)}")
        if found := problems():
            raise CannotCarry("; ".join(found))
        private, public = new_key()
        accepted = Acceptance(
            instance=instance, uid=who.uid, epoch=who.epoch, migration_id=manifest.migration_id,
            import_id=import_id, target_runtime_id=volume.runtime_id(), bundle_id=bundle.id,
            receipt_key=public)
        try:
            new = volume.write(Record(
                instance=instance, uid=who.uid, state="importing", epoch=who.epoch,
                offered=who.epoch, holders=who.holders, previous=record,
                arrival=Arrival(accepted=accepted, source_runtime_id=manifest.source_runtime_id,
                                grant_key=manifest.grant_key, receipt_key=private, files=files,
                                began_at=volume.now())))
            incoming = volume.incoming(instance)
            for name, data in bundle.parts.items():
                disk.write(incoming[name], data, None)  # as every conversation
            if _out_of_sight(incoming) != files:
                raise CannotCarry("what was written is not what is on the disk")
            volume.write(_with(new, state="prepared"))
        except Exception:
            try:
                _settled(volume, instance)
            except (MigrationError, OSError) as exc:
                logger.warning("instance '%s': the import that failed is undone by the next step (%s)",
                               instance, exc)
            raise
        return accepted


def _name_is_free(volume: Volume, record: Record | None, bundle: Bundle) -> None:
    """Only an instance that nobody here knows, or this very one coming back."""
    who, instance = bundle.manifest.instance, bundle.manifest.instance.name
    if there := _digests(volume.place(instance)):
        raise CannotCarry(f"there is an instance '{instance}' here already ({quoted(sorted(there))})")
    if record is None:
        return
    if record.state != "handed_over":
        raise _refuse(record, instance, "cannot import")
    if record.uid != who.uid:
        raise CannotCarry(f"another instance with the name '{instance}' has left from here, and "
                          "the name stays taken")
    if record.offered >= who.epoch:
        raise CannotCarry(f"this bundle is older than what is known here: epoch {who.epoch}, and "
                          f"{record.offered} was given out")


def activate(volume: Volume, instance: str, grant: Signed, *,
             problems: Callable[[], list[str]] = list) -> Signed:
    """With the source's grant for this very import. Returns the receipt."""
    with _step(volume, instance) as record:
        wanted = unverified(grant, Grant)
        if ended := _ended(volume, instance, wanted.import_id):
            if ended[1] == "active":
                return ended[0]
            raise CannotCarry(f"import {wanted.import_id} was discarded")
        if record is None or record.state != "prepared":
            raise _refuse(record, instance, "cannot activate")
        arrival, incoming = record.arrival, volume.incoming(instance)
        accepted, granted = arrival.accepted, verified(grant, arrival.grant_key, Grant)
        # All of it: this instance, epoch, move, import, bundle and target.
        if granted.names() != accepted.names():
            raise CannotCarry("this grant is for another import")
        if granted.target_runtime_id != volume.runtime_id():
            raise CannotCarry("this grant is for another runtime; the volume or its records are a copy")
        if _out_of_sight(incoming) != arrival.files:
            raise CannotCarry(f"{next(iter(incoming.values())).parent} is not what was imported; discard it")
        if found := problems():
            raise CannotCarry("; ".join(found))
        _put(volume, instance, incoming, arrival.files)
        receipt, before = _receipt(arrival, "active"), record.previous
        volume.write(_with(
            record, state="active", arrival=None, previous=None, receipt=receipt,
            replaced=before.move.exported.files if before is not None else None,
            ended=[*(_and_ended(before) if before is not None else []), accepted.migration_id][-_ENDED_KEPT:]))
        _settled(volume, instance)
        return receipt


def discard(volume: Volume, instance: str, import_id: str) -> Signed:
    """Returns the receipt with which the source can take the instance back."""
    with _step(volume, instance) as record:
        ended = _ended(volume, instance, import_id)
        if ended is None:
            if record is None or record.state != "prepared":
                raise _refuse(record, instance, "nothing to discard")
            if record.arrival.accepted.import_id != import_id:
                raise CannotCarry(f"it is import {record.arrival.accepted.import_id} that waits here")
            return _discarded(volume, record)
        if ended[1] != "dead":
            raise CannotCarry(f"import {import_id} has started; the instance can only move on")
        return ended[0]


def _discarded(volume: Volume, record: Record) -> Signed:
    # `importing` first: from then on the grant opens nothing, also if it comes right now.
    _undone(volume, volume.write(_with(record, state="importing")))
    return _receipt(record.arrival, "dead")


def _undone(volume: Volume, record: Record) -> Record | None:
    """The source still has all of it, so what is deleted here is only a copy."""
    incoming = volume.incoming(record.instance)
    for path in incoming.values():
        disk.remove(path)
    _remove_directory(incoming)
    path = _receipt_path(volume, record.instance, record.arrival.accepted.import_id)
    disk.write(path, _receipt(record.arrival, "dead").model_dump_json().encode())
    if record.previous is not None:
        return volume.write(record.previous)
    volume.forget(record.instance)
    return None


# ── Receipts ──────────────────────────────────────────────────────────────────


def _receipt(arrival: Arrival, outcome: str) -> Signed:
    return sign(Receipt(**arrival.accepted.names(), outcome=outcome), arrival.receipt_key)


def _receipt_path(volume: Volume, instance: str, import_id: str) -> Path:
    return volume.receipts(instance) / f"{import_id}.json"


def _ended(volume: Volume, instance: str, import_id: str) -> tuple[Signed, str] | None:
    """How an import here ended, if it has. It is used once, also when it failed."""
    path = _receipt_path(volume, instance, import_id)
    try:
        signed = Signed.model_validate_json(path.read_bytes())
        receipt = unverified(signed, Receipt)
    except FileNotFoundError:
        return None
    except (ValidationError, CannotCarry):
        receipt = None
    if receipt is None or (receipt.instance, receipt.import_id) != (instance, import_id):
        raise Unclear(f"{path} is damaged. It says how an import here ended, so nobody can tell if it may "
                      "be used. An operator has to look")
    return signed, receipt.outcome


def signed_here(volume: Volume, record: Record | None) -> Receipt | None:
    """The receipt in the record, if this side made it and not the other one."""
    if record is None or record.receipt is None:
        return None
    receipt = unverified(record.receipt, Receipt)
    return receipt if receipt.target_runtime_id == volume.runtime_id() else None


def _file_receipt(volume: Volume, record: Record) -> None:
    """The record is written once and says it all; from here it can go on changing."""
    if receipt := signed_here(volume, record):
        path = _receipt_path(volume, record.instance, receipt.import_id)
        if not path.exists():
            disk.write(path, record.receipt.model_dump_json().encode())


# ── When a process starts, and what an operator has looked at ─────────────────


def recover(volume: Volume, *, prepared_lasts: timedelta = PREPARED_LASTS) -> None:
    """Puts right what a crash left behind, and discards imports that nobody wanted. It
    leaves alone what is locked, and nothing here may keep the agent from starting."""
    try:
        instances = volume.known()
    except OSError as exc:
        logger.error("miragen cannot see what has moved from or to %s: %s", volume.histories, exc)
        return
    for instance in instances:
        if not re.fullmatch(INSTANCE_NAME_PATTERN, instance):
            continue
        try:
            with _step(volume, instance) as record:
                if (record is not None and record.state == "prepared"
                        and volume.now() >= record.arrival.began_at + prepared_lasts):
                    logger.info("instance '%s': the import that nobody used is discarded", instance)
                    _discarded(volume, record)
        except Busy:
            continue
        except MigrationError as exc:
            logger.error("instance '%s': %s", instance, exc)
        except Exception:
            logger.exception("instance '%s': what a move left behind could not be put right", instance)


def looked_at(volume: Volume, instance: str, names: list[str]) -> list[Path]:
    """An operator has seen these conversations that an older version began, by the names
    that `status` shows. They stay on the disk, and the instance goes on when none is left."""
    with _alone(volume, instance):
        stray, seen = volume.stray(instance), volume.root / "seen" / instance
        there = disk.entries(stray) if stray.is_dir() else []
        if unknown := [name for name in names if name not in there and not _is_seen(seen, name)]:
            raise CannotCarry(f"there is no {quoted(unknown)}; look at the status again")
        for name in names:
            if name in there:
                disk.move(stray / name, seen / name)
        if not set(there) - set(names):
            disk.remove(stray)
        return [seen / name for name in names]


def _is_seen(seen: Path, name: str) -> bool:
    return seen.is_dir() and name in disk.entries(seen)


def _with[M: (Record, Move)](model: M, **changes: object) -> M:
    """`model_copy` would not check what comes out."""
    return type(model)(**{**dict(model), **changes})
