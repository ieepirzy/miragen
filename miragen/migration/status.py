"""What this side knows of an instance's moves: for a person, and for a driver that has
lost an answer. No keys and no content."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from miragen.migration import disk, gate
from miragen.migration.errors import CannotCarry, NotHere
from miragen.migration.grants import Signed
from miragen.migration.handover import signed_here
from miragen.migration.volume import Record, Volume


def in_short(volume: Volume, instance: str) -> dict[str, Any] | None:
    """For a list of instances. None: it has never moved, and nothing is in the way."""
    record, problem = _judged(volume, instance)
    if record is None and problem is None:
        return None
    return {"state": record.state if record is not None else "unclear",
            "epoch": record.epoch if record is not None else None, **(problem.answer if problem else {})}


def status(volume: Volume, instance: str) -> dict[str, Any]:
    """With everything that this side has signed, as often as it is asked."""
    record, problem = _judged(volume, instance)
    receipts = _receipts(volume, instance, record)
    try:
        volume.sync(instance)
    except OSError as exc:
        # A power cut could undo it here, when it is at work on the other side already.
        raise CannotCarry(f"what is known of instance '{instance}' may not be safely on the disk "
                          f"({exc.strerror}, {exc.filename or volume.root}). Repair that and ask again") from exc
    stray = volume.stray(instance)
    known: dict[str, Any] = {
        "instance": instance,
        "state": record.state if record is not None else "unclear" if problem else "active",
        "code": problem.code if problem else None,
        "why": str(problem) if problem else None,
        "receipts": receipts,
        # The names that `looked_at` takes.
        "stray": disk.entries(stray) if stray.is_dir() else [],
        "stray_at": str(stray) if stray.is_dir() else None,
    }
    if record is None:
        return known
    known |= {"uid": record.uid, "epoch": record.epoch}
    if (move := record.move) is not None:
        known |= {"migration_id": move.migration_id}
        if record.state == "suspended":
            known |= {"until": move.until.isoformat(),
                      "bundle_id": move.exported.bundle_id if move.exported else None}
        else:
            copy = gate.old_copy(volume, record)
            known |= {"grant": move.grant.model_dump(), "target_runtime_id": move.accepted.target_runtime_id,
                      "import_id": move.accepted.import_id, "old_copy": str(copy) if copy else None}
    if record.arrival is not None:
        accepted = record.arrival.accepted
        known |= {"migration_id": accepted.migration_id, "import_id": accepted.import_id}
        if record.state == "prepared":
            known["acceptance"] = accepted.model_dump()
    return known


def _judged(volume: Volume, instance: str) -> tuple[Record | None, NotHere | None]:
    record = None
    try:
        record = volume.read(instance)
        gate.judge(volume, instance, record)
    except NotHere as exc:
        return record, exc
    return record, None


def _receipts(volume: Volume, instance: str, record: Record | None) -> dict[str, dict[str, str]]:
    """By import id. One in the record may not be filed yet, after a crash."""
    found, folder = {}, volume.receipts(instance)
    for name in disk.entries(folder) if folder.is_dir() else []:
        try:
            found[name.removesuffix(".json")] = Signed.model_validate_json((folder / name).read_bytes()).model_dump()
        except (OSError, ValidationError):
            continue  # a step that needs it says that it is damaged
    try:
        own = signed_here(volume, record)
    except CannotCarry:
        own = None
    if own is not None:
        found[own.import_id] = record.receipt.model_dump()
    return found
