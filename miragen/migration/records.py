"""The run records that travel with an instance.

The daily budget, the deduplication of launches and `GET /history?run_id=` read
them. They come from another runtime, perhaps with a newer miragen, so what this
version would drop is found by name and refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any, get_args

from pydantic import BaseModel, ValidationError

from miragen.migration.errors import CannotCarry, quoted
from miragen.models import DEFAULT_INSTANCE, RunRecord

_ANY = "*"  # for a model that keeps fields it does not know
_LONGEST = 10_000  # list in a record: every wrong entry of one makes an error object


def belongs_to(record: RunRecord, instance: str) -> bool:
    """A run without a name that used the history talked to `default`."""
    return (record.instance or (DEFAULT_INSTANCE if record.use_history else None)) == instance


def known_fields() -> list[str]:
    """Every field of a run record that this version stores, as `usage.requests`."""
    return sorted(_fields(RunRecord, ""))


def used_fields(records: Iterable[Mapping[str, Any]]) -> list[str]:
    """Those that hold something in `records`. Only names from this version's own
    models: a key that somebody else chose is not named."""
    return sorted({name for record in records for name in _used(RunRecord, record, "")})


def unknown_fields(used: Iterable[str], known: Iterable[str]) -> list[str]:
    """Of `used`, what a version with the fields `known` would drop."""
    known = set(known)
    return sorted(name for name in used
                  if name not in known and f"{name.rpartition('.')[0]}.{_ANY}" not in known)


def check_records(records: Iterable[Mapping[str, Any]], instance: str) -> set[str]:
    """The ids of the runs, when all of them can be stored here unchanged."""
    ids: set[str] = set()
    for given in records:
        if _longest(given) > _LONGEST:
            raise CannotCarry(f"a run record has a list of more than {_LONGEST} entries")
        try:
            record = RunRecord.model_validate(given)
        except ValidationError:
            raise CannotCarry("a run record is not valid") from None
        # The id becomes part of file names.
        if not (record.run_id.isascii() and record.run_id.isalnum() and len(record.run_id) == 32):
            raise CannotCarry("a run id is not one")
        if record.status == "running" or not belongs_to(record, instance) or record.run_id in ids:
            raise CannotCarry(f"run {record.run_id} does not belong in this bundle")
        if any(time.tzinfo is None for time in _times(record.model_dump())):
            # The budget and the pruning compare times, for the whole agent.
            raise CannotCarry(f"run {record.run_id} has a time without a time zone")
        if lost := sorted(set(_lost(given, json.loads(record.model_dump_json()), ""))):
            raise CannotCarry(f"this version would drop {quoted(lost)} of a run record")
        ids.add(record.run_id)
    return ids


def _longest(value: Any) -> int:
    inner = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    return max([len(inner) if isinstance(value, list) else 0, *map(_longest, inner)])


def _models(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for inner in get_args(annotation):
        yield from _models(inner)


def _fields(model: type[BaseModel], prefix: str) -> Iterator[str]:
    if model.model_config.get("extra") == "allow":
        yield prefix + _ANY
    for name, field in model.model_fields.items():
        yield prefix + name
        for inner in _models(field.annotation):
            yield from _fields(inner, f"{prefix}{name}.")


def _used(model: type[BaseModel], value: Mapping[str, Any], prefix: str) -> Iterator[str]:
    for name, field in model.model_fields.items():
        held = value.get(name)
        if held is None:
            continue
        yield prefix + name
        for inner in _models(field.annotation):
            for item in held if isinstance(held, list) else [held]:
                if isinstance(item, Mapping):
                    yield from _used(inner, item, f"{prefix}{name}.")


def _lost(given: Any, kept: Any, where: str) -> Iterator[str]:
    """Where `given` has something and `kept`, the same after a round trip, has not."""
    if isinstance(given, Mapping):
        kept = kept if isinstance(kept, Mapping) else {}
        for name, value in given.items():
            if name in kept:
                yield from _lost(value, kept[name], f"{where}{name}.")
            elif value is not None:
                yield where + name
    elif isinstance(given, list):
        kept = kept if isinstance(kept, list) else []
        if len(kept) < len(given):
            yield where.rstrip(".")
        for old, new in zip(given, kept, strict=False):
            yield from _lost(old, new, where)


def _times(value: Any) -> Iterator[datetime]:
    if isinstance(value, datetime):
        yield value
    elif isinstance(value, dict | list):
        for inner in value.values() if isinstance(value, dict) else value:
            yield from _times(inner)
