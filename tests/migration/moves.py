"""Records of an instance in each state of a move, made by hand."""

from datetime import UTC, datetime, timedelta

from miragen.migration.grants import Acceptance, Grant, new_key, sign
from miragen.migration.volume import Arrival, Exported, Move, Record

UID, MOVE, IMPORT, OTHER_RUNTIME = "a" * 32, "b" * 32, "c" * 32, "d" * 32
STATES = ("active", "suspended", "handed_over", "importing", "prepared")


def record(state: str, instance: str = "alpha", *, uid: str = UID, ends_in: timedelta = timedelta(minutes=30),
           previous: Record | None = None) -> Record:
    now = datetime.now(UTC)
    private, public = new_key()
    names = {"instance": instance, "uid": uid, "epoch": 2, "migration_id": MOVE, "import_id": IMPORT,
             "target_runtime_id": OTHER_RUNTIME, "bundle_id": "1" * 64}
    accepted = Acceptance(**names, receipt_key=public)
    more = {"epoch": 1, "offered": 2}
    if state == "suspended":
        more["move"] = Move(migration_id=MOVE, suspended_at=now, until=now + ends_in, public_key=public,
                            private_key=private)
    elif state == "handed_over":
        more["move"] = Move(migration_id=MOVE, suspended_at=now, until=now + ends_in, public_key=public,
                            private_key=None, exported=Exported(bundle_id="1" * 64, files={}),
                            accepted=accepted, grant=sign(Grant(**names), private), released_at=now)
    elif state != "active":
        more["epoch"] = 2
        more["arrival"] = Arrival(accepted=accepted, source_runtime_id=OTHER_RUNTIME, grant_key=public,
                                  receipt_key=private, files={}, began_at=now)
    return Record(instance=instance, uid=uid, state=state, holders=[], previous=previous, **more)
