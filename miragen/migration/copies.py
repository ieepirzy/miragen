"""When miragend copies an agent's whole directory (`export_agent`, `import_agent`): the
copy must not run an instance that the original may not run.

An instance that has moved away stays away for good, and its record has no key in it, so
the record goes along. One in the middle of a move waits for something that a copy never
gets, so there is no copy until that is over. One that runs here needs no record in the
copy: there it is another instance, which has never moved.

The agent can write to all of this. So this looks for links before it reads, and what it
keeps in memory has a limit.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from miragen.migration import gate
from miragen.migration.errors import CannotCarry, HandedOver, NotHere, quoted
from miragen.migration.volume import Volume
from miragen.models import INSTANCE_NAME_PATTERN

_MOST = 16 * 1024 * 1024  # some thousand records
_NAMED = 5


def records_for_a_copy(histories: Path) -> dict[str, bytes]:
    """By instance, of those that have moved away. CannotCarry names others that may not
    run, and what they wait for."""
    if histories.is_symlink():
        raise CannotCarry(f"{histories} is a link. An archive has nothing of what is behind it, and "
                          "nobody could tell what a copy may run")
    volume, found, waiting, size = Volume(histories), {}, [], 0
    try:
        for instance in volume.known():
            if len(waiting) > _NAMED:
                break
            if not re.fullmatch(INSTANCE_NAME_PATTERN, instance):
                waiting.append(f"{quoted([instance])} in {volume.root} is no instance")
                continue
            try:
                record = volume.read(instance)
                gate.judge(volume, instance, record)
            except HandedOver:
                found[instance] = record.model_dump_json(indent=1).encode()
                size += len(found[instance])
            except NotHere as exc:
                waiting.append(_not_allowed(exc.__cause__) or str(exc))
            if size > _MOST:
                raise CannotCarry(f"the records in {volume.root} are larger than {_MOST >> 20} MiB together")
    except OSError as exc:
        raise CannotCarry(_not_allowed(exc) or f"miragen cannot see what is in {volume.root}: "
                          f"{exc.strerror}") from exc
    if waiting:
        raise CannotCarry(". ".join(waiting[:_NAMED]) + (". And more" if len(waiting) > _NAMED else ""))
    return found


def _not_allowed(exc: BaseException | None) -> str | None:
    """miragend and the agent can be two users, and then this is nothing to repair."""
    if not isinstance(exc, PermissionError):
        return None
    return (f"miragend may not look at {exc.filename}. If the agent runs as another user, that is as it "
            "should be, and to change the owner would stop the agent. It can then be exported only by a "
            "miragend that runs as the agent's user or as root")


def check_copied(histories: Path) -> None:
    """What an archive brings, which anybody can have made: the records of instances that
    have moved away, and nothing else of a move."""
    if histories.is_symlink():
        raise CannotCarry(f"{histories.name} is a link")
    volume = Volume(histories)
    if not os.path.lexists(volume.root):
        return
    # An older miragend packed these too. They are empty and say nothing.
    shutil.rmtree(volume.root / "locks", ignore_errors=True)
    if more := sorted(set(_names(volume.root)) - {"records"}):
        raise CannotCarry(f"it has {quoted(more)} of instances that were moving when it was made. "
                          "Export the agent again with this version of miragen")
    for name in _names(volume.root / "records"):
        instance = name.removesuffix(".json")
        if instance == name or not re.fullmatch(INSTANCE_NAME_PATTERN, instance):
            raise CannotCarry(f"{quoted([name])} is not the record of an instance")
        try:
            record = volume.read(instance)
        except NotHere as exc:
            raise CannotCarry(f"the record of instance '{instance}' is damaged") from exc
        if record is not None and record.state == "active":
            # From an older miragend. In the copy it is another instance, as after an export
            # by this one, which leaves the record out.
            volume.forget(instance)
        elif record is None or record.state != "handed_over":
            raise CannotCarry(
                f"instance '{instance}' had not moved away when it was made, and only the record of "
                "one that has can come along. Export the agent again with this version of miragen")


def _names(directory: Path) -> list[str]:
    if directory.is_symlink() or (os.path.lexists(directory) and not directory.is_dir()):
        raise CannotCarry(f"{directory.name} of the moved instances is not a directory")
    return sorted(os.listdir(directory)) if directory.exists() else []
