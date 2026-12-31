"""The steps of a move, on two volumes: what each does, what it refuses, and what is left
when the process dies before or after any of its writes."""

import errno
import hashlib
import io
import itertools
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from miragen.migration import bundle, disk, gate, handover
from miragen.migration.errors import (
    Busy,
    CannotCarry,
    HandedOver,
    MigrationError,
    NotHere,
    RanOut,
    Unclear,
)
from miragen.migration.grants import Acceptance, Grant, Receipt, Signed, new_key, sign
from miragen.migration.handover import (
    Contents,
    activate,
    delete_copy,
    discard,
    export,
    import_,
    looked_at,
    recover,
    release,
    roll_back,
    take_back,
)
from miragen.migration.requirements import Requirements
from miragen.migration.status import status
from miragen.migration.volume import Record, Volume

NOW = datetime(2026, 1, 1, tzinfo=UTC)
NEEDS = Requirements(harness="h", format="f", model=None, compared={}, noted={}, own_triggers=0, tools={},
                     approval_handler="", bindings=[], filled_in={}, run_fields=[])
MOVE, NEXT_MOVE, FIRST, SECOND, THIRD = (char * 32 for char in "12abc")


def suspend(volume, instance, migration_id, problems=list):
    return handover.suspend(volume, instance, migration_id, problems=problems)


class Side:
    """One runtime with its volume."""

    def __init__(self, at: Path) -> None:
        self.later = timedelta()
        self.volume = Volume(at / "histories", clock=lambda: NOW + self.later)

    def talk(self, text: str) -> None:
        """A turn, if the instance may run here."""
        leave = gate.enter(self.volume, "alpha")
        try:
            self.volume.histories.mkdir(parents=True, exist_ok=True)
            path = self.volume.histories / "alpha.json"
            path.write_text(json.dumps([*(json.loads(path.read_text()) if path.exists() else []), text]))
            with open(self.volume.histories / "alpha.runs.jsonl", "a") as saves:
                saves.write(f"{text}\n")
        finally:
            leave()

    @property
    def runs(self) -> bool:
        """Whether this instance does. Where nothing is known of it, its name can be used for
        a new one."""
        try:
            gate.enter(self.volume, "alpha")()
        except NotHere:
            return False
        return self.conversation is not None

    @property
    def conversation(self) -> list[str] | None:
        """What a turn would find."""
        path = self.volume.histories / "alpha.json"
        return json.loads(path.read_text()) if path.exists() else None

    @property
    def state(self) -> str | None:
        record = self.volume.read("alpha")
        return record and record.state

    def files(self) -> dict[str, bytes]:
        """All that is on the volume, without the locks and what the runtime is called."""
        return {str(path.relative_to(self.volume.histories)): path.read_bytes()
                for path in sorted(self.volume.histories.rglob("*"))
                if path.is_file() and "locks" not in path.parts and path.name != "runtime-id"}

    def export(self, move: str = MOVE) -> bundle.Bundle:
        parts = {}

        def pack(_record) -> Contents:
            for name, file in ((bundle.HISTORY, "alpha.json"), (bundle.SAVES, "alpha.runs.jsonl")):
                parts[name] = (self.volume.histories / file).read_bytes()
            parts[bundle.RUNS] = b'{"records":[],"environments":{}}'
            return Contents([bundle.part(name, data) for name, data in parts.items()], NEEDS, None, [], [])

        manifest = export(self.volume, "alpha", move, pack)
        out = io.BytesIO()
        bundle.write(out, manifest, parts)
        return bundle.Bundle(io.BytesIO(out.getvalue()), bundle.bundle_id(manifest))


@pytest.fixture
def a(tmp_path) -> Side:
    side = Side(tmp_path / "a")
    side.talk("one")
    return side


@pytest.fixture
def b(tmp_path) -> Side:
    (tmp_path / "b").mkdir()
    return Side(tmp_path / "b")


def prepare(source: Side, target: Side, *, move: str = MOVE, import_id: str = FIRST) -> Acceptance:
    suspend(source.volume, "alpha", move)
    return import_(target.volume, source.export(move), import_id)


def move(source: Side, target: Side, *, name: str = MOVE, import_id: str = FIRST) -> Signed:
    accepted = prepare(source, target, move=name, import_id=import_id)
    return activate(target.volume, "alpha", release(source.volume, "alpha", accepted))


# ── A move ────────────────────────────────────────────────────────────────────


def test_an_instance_moves_and_goes_on_there(a, b):
    before = a.files()
    accepted = prepare(a, b)
    assert (a.state, b.state, a.runs, b.runs) == ("suspended", "prepared", False, False)
    assert a.conversation == ["one"] and b.conversation is None
    grant = release(a.volume, "alpha", accepted)
    assert (a.state, b.state, a.runs, b.runs) == ("handed_over", "prepared", False, False)
    assert a.conversation is b.conversation is None
    receipt = activate(b.volume, "alpha", grant)
    assert (a.state, b.state, a.runs, b.runs) == ("handed_over", "active", False, True)
    for name, data in before.items():  # byte for byte
        assert (b.volume.histories / name).read_bytes() == data
    b.talk("two")
    assert b.conversation == ["one", "two"]
    here, there = a.volume.read("alpha"), b.volume.read("alpha")
    assert here.uid == there.uid and (here.epoch, there.epoch) == (1, 2)
    assert [(holder.runtime_id, holder.epoch) for holder in there.holders] == [(a.volume.runtime_id(), 1)]

    with pytest.raises(HandedOver, match="If that runtime is lost for good") as told:
        a.talk("three")
    assert told.value.answer["runtime_id"] == b.volume.runtime_id()
    delete_copy(a.volume, "alpha", receipt)
    assert not any(path.startswith((".migration/kept", "alpha")) for path in a.files())
    with pytest.raises(HandedOver, match="There is no copy of its conversation here"):
        a.talk("three")


def test_and_comes_back(a, b):
    move(a, b)
    b.talk("two")
    move(b, a, name=NEXT_MOVE, import_id=SECOND)
    assert (a.state, b.state, a.runs, b.runs) == ("active", "handed_over", True, False)
    a.talk("three")
    assert a.conversation == ["one", "two", "three"]
    record = a.volume.read("alpha")
    assert record.epoch == 3 and [holder.epoch for holder in record.holders] == [1, 2]
    # The old copy is gone, and nothing is left that another version would not know.
    assert not (a.volume.root / "kept/alpha").exists() and record.replaced is None


def test_nothing_is_asked_of_an_instance_that_never_moved(tmp_path):
    side = Side(tmp_path)
    recover(side.volume)
    assert status(side.volume, "alpha") == {
        "instance": "alpha", "state": "active", "code": None, "why": None, "receipts": {}, "stray": [],
        "stray_at": None}
    assert not side.volume.histories.exists()


@pytest.mark.parametrize("handed_over", [False, True])
def test_a_conversation_copied_out_by_hand_is_another_instance(a, b, handed_over):
    """The one way on when a target is lost for good, as the answer says it."""
    accepted = prepare(a, b)
    if not handed_over:
        roll_back(a.volume, "alpha", MOVE)
        assert a.runs
        return
    release(a.volume, "alpha", accepted)
    shown = status(a.volume, "alpha")
    assert "Copied to <new name>.json it goes on under the new name. That is a fork" in shown["why"]
    shutil.copy(shown["old_copy"], a.volume.histories / "fork.json")
    gate.enter(a.volume, "fork")()
    assert a.volume.read("fork") is None and not a.runs
    assert json.loads((a.volume.histories / "fork.json").read_text()) == ["one"]


# ── Who dies when: each row of the table in the design ────────────────────────


def _suspended(a, b):
    suspend(a.volume, "alpha", MOVE)


def _exported(a, b):
    _suspended(a, b)
    a.export()


def _importing(a, b):
    """The target dies in the middle."""
    prepare(a, b)
    record = b.volume.read("alpha")
    b.volume.write(record.model_copy(update={"state": "importing"}))


def _prepared(a, b):
    prepare(a, b)


def _released(a, b):
    release(a.volume, "alpha", prepare(a, b))


def _moved(a, b):
    move(a, b)


ROWS = {
    # what happened: source, target, who may run it
    "suspended": (_suspended, "suspended", None, ""),
    "exported": (_exported, "suspended", None, ""),
    "importing": (_importing, "suspended", "importing", ""),
    "prepared": (_prepared, "suspended", "prepared", ""),
    "released": (_released, "handed_over", "prepared", ""),
    "moved": (_moved, "handed_over", "active", "b"),
}
BACK = {
    "roll back": lambda a, b: roll_back(a.volume, "alpha", MOVE),
    "the suspend runs out": lambda a, b: (setattr(a, "later", timedelta(minutes=31)), a.talk("late")),
    "discard, then roll back": lambda a, b: (discard(b.volume, "alpha", FIRST), roll_back(a.volume, "alpha", MOVE)),
    "discard, then take back": lambda a, b: take_back(a.volume, "alpha", discard(b.volume, "alpha", FIRST)),
    "nobody uses the import, then take back": lambda a, b: (
        setattr(b, "later", timedelta(hours=25)), recover(b.volume),
        take_back(a.volume, "alpha", Signed(**status(b.volume, "alpha")["receipts"][FIRST]))),
    "activate": lambda a, b: activate(b.volume, "alpha", Signed(**status(a.volume, "alpha")["grant"])),
}
# Every way that gets it going again. Any other one is refused.
WAYS_ON = {
    "suspended": {"roll back": "a", "the suspend runs out": "a"},
    "exported": {"roll back": "a", "the suspend runs out": "a"},
    "importing": {"roll back": "a", "the suspend runs out": "a", "discard, then roll back": "a"},
    "prepared": {"roll back": "a", "the suspend runs out": "a", "discard, then roll back": "a"},
    "released": {"discard, then take back": "a", "nobody uses the import, then take back": "a", "activate": "b"},
    "moved": {"activate": "b"},
}


@pytest.mark.parametrize("both_start_again", [False, True])
@pytest.mark.parametrize("row, way", itertools.product(ROWS, BACK))
def test_who_may_go_on_after_each_step_and_how(a, b, row, way, both_start_again):
    make, at_source, at_target, who = ROWS[row]
    make(a, b)
    assert (a.state, b.state) == (at_source, at_target)
    if both_start_again:
        recover(a.volume)
        recover(b.volume)
        assert (a.state, b.state) == (at_source, None if at_target == "importing" else at_target)
    assert (a.runs, b.runs) == (who == "a", who == "b")
    try:
        BACK[way](a, b)
        worked = True
    except (MigrationError, KeyError):
        worked = False
    expected = WAYS_ON[row].get(way, who)
    assert (a.runs, b.runs) == (expected == "a", expected == "b")
    assert worked == (way in WAYS_ON[row])
    side = a if expected != "b" else b
    if expected:
        assert side.conversation[0] == "one"


# ── What a step refuses ───────────────────────────────────────────────────────


def _changes(names: dict) -> list[dict]:
    other = {"instance": "beta", "uid": "9" * 32, "epoch": 7, "migration_id": "9" * 32, "import_id": "9" * 32,
             "target_runtime_id": "9" * 32, "bundle_id": "9" * 64}
    assert other.keys() == names.keys()
    return [{name: value} for name, value in other.items()]


NAMES = [next(iter(change)) for change in _changes(dict.fromkeys(
    ["instance", "uid", "epoch", "migration_id", "import_id", "target_runtime_id", "bundle_id"]))]


@pytest.mark.parametrize("which", range(len(NAMES)), ids=NAMES)
def test_a_grant_starts_only_the_import_that_it_names(a, b, which):
    """Bundle, target and import, and all the rest, also when the right key signed it."""
    accepted = prepare(a, b)
    private = a.volume.read("alpha").move.private_key
    changed = {**accepted.names(), **_changes(accepted.names())[which]}
    before = b.files()
    with pytest.raises(CannotCarry, match="this grant is for another import"):
        activate(b.volume, "alpha", sign(Grant(**changed), private))
    assert b.files() == before and not b.runs
    activate(b.volume, "alpha", sign(Grant(**accepted.names()), private))
    assert b.runs


def test_a_grant_of_somebody_else_starts_nothing(a, b):
    accepted = prepare(a, b)
    grant, before = sign(Grant(**accepted.names()), new_key()[0]), b.files()
    with pytest.raises(CannotCarry, match="signed by somebody else"):
        activate(b.volume, "alpha", grant)
    good = release(a.volume, "alpha", accepted)
    with pytest.raises(CannotCarry, match="signed by somebody else"):
        activate(b.volume, "alpha", good.model_copy(update={"payload": good.payload.replace('"epoch":2', '"epoch":3')}))
    with pytest.raises(CannotCarry, match="this is not a grant"):
        activate(b.volume, "alpha", discard(b.volume, "alpha", FIRST))
    assert before and not b.runs


def test_a_grant_is_used_once(a, b, tmp_path):
    accepted = prepare(a, b)
    grant = release(a.volume, "alpha", accepted)
    first = activate(b.volume, "alpha", grant)
    b.talk("two")
    assert activate(b.volume, "alpha", grant) == first  # the answer again, and nothing else
    move(b, a, name=NEXT_MOVE, import_id=SECOND)
    assert activate(b.volume, "alpha", grant) == first and not b.runs
    a.talk("three")
    move(a, b, name="3" * 32, import_id=THIRD)
    assert activate(b.volume, "alpha", grant) == first
    assert b.conversation == ["one", "two", "three"]


def test_a_grant_for_a_dead_import_starts_nothing_ever(a, b):
    grant = release(a.volume, "alpha", prepare(a, b))
    dead = discard(b.volume, "alpha", FIRST)
    for _ in range(2):
        with pytest.raises(CannotCarry, match="was discarded"):
            activate(b.volume, "alpha", grant)
        recover(b.volume)
    assert discard(b.volume, "alpha", FIRST) == dead and not b.runs
    take_back(a.volume, "alpha", dead)
    # The same target can be tried again, but not with the same import.
    suspend(a.volume, "alpha", NEXT_MOVE)
    again = a.export(NEXT_MOVE)
    with pytest.raises(CannotCarry, match="is dead already"):
        import_(b.volume, again, FIRST)
    accepted = import_(b.volume, again, SECOND)
    with pytest.raises(CannotCarry, match="was discarded"):
        activate(b.volume, "alpha", grant)
    activate(b.volume, "alpha", release(a.volume, "alpha", accepted))
    assert b.runs and not a.runs


def test_a_volume_whose_records_are_from_another_runtime_starts_nothing(a, b):
    grant = release(a.volume, "alpha", prepare(a, b))
    (b.volume.root / "runtime-id").write_text("9" * 32)
    with pytest.raises(CannotCarry, match="this grant is for another runtime"):
        activate(b.volume, "alpha", grant)
    assert not b.runs


@pytest.mark.parametrize("which", range(len(NAMES)), ids=NAMES)
def test_a_source_releases_only_to_an_import_of_its_last_bundle(a, b, which):
    accepted = prepare(a, b)
    changed = accepted.model_copy(update=_changes(accepted.names())[which])
    before = a.files()
    if NAMES[which] in ("import_id", "target_runtime_id"):
        # These it cannot know. The grant names them, and starts only what it names.
        with pytest.raises(CannotCarry, match="another import"):
            activate(b.volume, "alpha", release(a.volume, "alpha", changed))
        assert not a.runs and not b.runs
        return
    with pytest.raises(CannotCarry):
        release(a.volume, "alpha", changed)
    assert a.files() == before


def test_a_source_does_not_release_to_itself(a, b):
    accepted = prepare(a, b)
    with pytest.raises(CannotCarry, match="the target is this runtime"):
        release(a.volume, "alpha", accepted.model_copy(update={"target_runtime_id": a.volume.runtime_id()}))


def test_one_suspend_gives_one_grant(a, b, tmp_path):
    third = Side(tmp_path / "c")
    accepted = prepare(a, b)
    other = import_(third.volume, a.export(), SECOND)
    assert accepted.bundle_id == other.bundle_id  # the same bundle, exported again
    grant = release(a.volume, "alpha", accepted)
    assert release(a.volume, "alpha", accepted) == grant
    with pytest.raises(CannotCarry, match="is handed_over here"):
        release(a.volume, "alpha", other)
    with pytest.raises(CannotCarry, match="another import"):
        activate(third.volume, "alpha", grant)


@pytest.mark.parametrize("what", ["the conversation", "what each run saved"])
def test_a_source_does_not_release_what_has_changed_since_the_export(a, b, what):
    """By a version that knows nothing of the suspend, or by work that found no lock."""
    accepted = prepare(a, b)
    path = a.volume.histories / ("alpha.json" if what == "the conversation" else "alpha.runs.jsonl")
    path.write_text('["one", "one more"]')
    before = a.files()
    with pytest.raises(CannotCarry, match="has changed since the export; export again"):
        release(a.volume, "alpha", accepted)
    assert a.files() == before
    again = a.export()
    with pytest.raises(CannotCarry, match="not the last bundle"):
        release(a.volume, "alpha", accepted)
    discard(b.volume, "alpha", FIRST)
    activate(b.volume, "alpha", release(a.volume, "alpha", import_(b.volume, again, SECOND)))
    if what == "the conversation":
        assert b.conversation == ["one", "one more"]


def test_an_export_that_is_not_what_lies_here_is_refused(a):
    suspend(a.volume, "alpha", MOVE)

    def pack(_record) -> Contents:  # a turn that has no lock saves in the middle
        parts = [bundle.part(bundle.HISTORY, b'["one", "two"]'), bundle.part(bundle.RUNS, b"{}")]
        return Contents(parts, NEEDS, None, [], [])

    before = a.files()
    with pytest.raises(Busy, match="changed while it was read"):
        export(a.volume, "alpha", MOVE, pack)
    with pytest.raises(Busy, match="changed while it was read"):  # nothing stays behind in silence
        export(a.volume, "alpha", MOVE, lambda record: Contents([
            bundle.part(bundle.HISTORY, b'["one"]'), bundle.part(bundle.RUNS, b"{}")], NEEDS, None, [], []))
    assert a.files() == before


def test_a_conversation_that_changes_in_the_middle_of_the_release_is_not_handed_over(a, b, monkeypatch):
    accepted, real = prepare(a, b), disk.move

    def meanwhile(source, target):
        if source.name == "alpha.json":
            source.write_text('["one", "one more"]')
        real(source, target)

    monkeypatch.setattr(disk, "move", meanwhile)
    with pytest.raises(Busy, match="changed just now"):
        release(a.volume, "alpha", accepted)
    assert a.state == "suspended" and not a.runs


@pytest.mark.parametrize("there", ["conversation", "kept", "incoming", "stray", "prepared", "suspended", "active"])
def test_a_target_takes_only_a_name_that_is_free(a, b, there):
    suspend(a.volume, "alpha", MOVE)
    packed = a.export()
    if there == "conversation":
        b.talk("mine")
    elif there in ("kept", "incoming"):
        disk.write(b.volume.root / there / "alpha/history.json", b"[]")
    elif there == "stray":
        disk.write(b.volume.stray("alpha") / "x/history.json", b"[]")
    else:
        b.talk("mine")
        suspend(b.volume, "alpha", NEXT_MOVE)
        if there == "active":
            roll_back(b.volume, "alpha", NEXT_MOVE)
        elif there == "prepared":
            other = Side(b.volume.histories.parent / "other")
            other.talk("theirs")
            shutil.rmtree(b.volume.histories)
            prepare(other, b, import_id=SECOND)
    before = b.files()
    with pytest.raises((CannotCarry, Unclear)):
        import_(b.volume, packed, FIRST)
    assert b.files() == before


def test_the_name_of_one_that_has_left_stays_its_own(a, b, tmp_path):
    receipt = move(a, b)
    delete_copy(a.volume, "alpha", receipt)
    other = Side(tmp_path / "c")
    other.talk("somebody else")
    with pytest.raises(CannotCarry, match="another instance with the name 'alpha' has left from here"):
        prepare(other, a, import_id=SECOND)


def test_while_an_import_waits_there_is_no_other_one_not_even_a_later_one(a, b):
    accepted = prepare(a, b)
    roll_back(a.volume, "alpha", MOVE)
    a.talk("two")
    suspend(a.volume, "alpha", NEXT_MOVE)
    later = a.export(NEXT_MOVE)
    for import_id in (FIRST, SECOND):  # the same id is not the same import
        with pytest.raises(CannotCarry, match="cannot import: instance 'alpha' is prepared here"):
            import_(b.volume, later, import_id)
    assert b.volume.read("alpha").arrival.accepted == accepted
    discard(b.volume, "alpha", FIRST)
    import_(b.volume, later, SECOND)


def test_a_bundle_from_before_it_came_back_is_refused(a, b, tmp_path):
    suspend(a.volume, "alpha", MOVE)
    old = a.export()
    activate(b.volume, "alpha", release(a.volume, "alpha", import_(b.volume, old, FIRST)))
    move(b, a, name=NEXT_MOVE, import_id=SECOND)
    with pytest.raises(CannotCarry, match="older than what is known here"):
        import_(b.volume, a_bundle_again(old), THIRD)


def a_bundle_again(read: bundle.Bundle) -> bundle.Bundle:
    out = io.BytesIO()
    bundle.write(out, bundle.encode(read.manifest), read.parts)
    return bundle.Bundle(io.BytesIO(out.getvalue()), read.id)


def test_a_bundle_does_not_come_back_to_where_it_is_from(a):
    suspend(a.volume, "alpha", MOVE)
    packed = a.export()
    with pytest.raises(CannotCarry, match="the runtime that it comes from"):
        import_(a.volume, packed, FIRST)


@pytest.mark.parametrize("name", [bundle.STATE, bundle.HISTORY])
def test_a_target_takes_a_bundle_only_if_it_has_a_place_for_all_of_it(a, b, name):
    suspend(a.volume, "alpha", MOVE)
    good = a.export()
    parts = {**good.parts, bundle.STATE: b"{}"} if name == bundle.STATE else {
        bundle.RUNS: good.parts[bundle.RUNS]}
    parts = {name: parts[name] for name in bundle._PARTS if name in parts}
    manifest = bundle.encode(good.manifest.model_copy(update={
        "parts": [bundle.part(name, data) for name, data in parts.items()]}))
    out = io.BytesIO()
    bundle.write(out, manifest, parts)
    other = bundle.Bundle(io.BytesIO(out.getvalue()), bundle.bundle_id(manifest))
    with pytest.raises(CannotCarry, match="no place for" if name == bundle.STATE else "no conversation"):
        import_(b.volume, other, FIRST)
    assert b.files() == {}


@pytest.mark.parametrize("step", ["suspend", "import", "activate"])
def test_what_is_in_the_way_is_asked_before_anything_is_written(a, b, step):
    sides = (a, b)
    if step == "suspend":
        def attempt():
            suspend(a.volume, "alpha", MOVE, problems=lambda: ["a schedule", "a trigger"])
    elif step == "import":
        suspend(a.volume, "alpha", MOVE)
        packed = a.export()

        def attempt():
            import_(b.volume, packed, FIRST, problems=lambda: ["a schedule", "a trigger"])
    else:
        grant = release(a.volume, "alpha", prepare(a, b))

        def attempt():
            activate(b.volume, "alpha", grant, problems=lambda: ["a schedule", "a trigger"])
    before = [side.files() for side in sides]
    with pytest.raises(CannotCarry, match="a schedule; a trigger"):
        attempt()
    assert [side.files() for side in sides] == before


def test_an_instance_without_a_conversation_does_not_move(b):
    b.volume.histories.mkdir(parents=True)
    with pytest.raises(CannotCarry, match="has no conversation"):
        suspend(b.volume, "alpha", MOVE)
    assert b.volume.read("alpha") is None


def test_no_step_comes_between_a_turn_and_its_end(a):
    leave = gate.enter(a.volume, "alpha")
    with pytest.raises(Busy):
        suspend(a.volume, "alpha", MOVE)
    leave()
    suspend(a.volume, "alpha", MOVE)
    leave = a.volume.share("alpha")
    for step in (lambda: roll_back(a.volume, "alpha", MOVE), a.export,
                 lambda: looked_at(a.volume, "alpha", [])):
        with pytest.raises(Busy):
            step()
    recover(a.volume)  # leaves it alone
    leave()
    assert a.state == "suspended"


def test_a_turn_of_this_process_that_found_no_lock_stops_a_step_too(a, monkeypatch):
    """A file handle was missing for a moment."""
    with monkeypatch.context() as patched:
        patched.setattr(Volume, "share", lambda *_: (_ for _ in ()).throw(OSError(errno.EMFILE, "too many")))
        leave = gate.enter(a.volume, "alpha")
    with pytest.raises(Busy, match="has a running turn"):
        suspend(a.volume, "alpha", MOVE)
    leave()
    suspend(a.volume, "alpha", MOVE)


def test_a_disk_that_does_not_keep_what_was_written_takes_no_instance(a, b, monkeypatch):
    suspend(a.volume, "alpha", MOVE)
    packed, write = a.export(), disk.write
    monkeypatch.setattr(disk, "write", lambda path, data, *more: write(
        path, data[:-1] if "incoming" in path.parts else data, *more))
    with pytest.raises(CannotCarry, match="what was written is not what is on the disk"):
        import_(b.volume, packed, FIRST)
    assert b.state is None and b.conversation is None and not b.volume.incoming("alpha")[bundle.HISTORY].exists()


@pytest.mark.parametrize("now", [None, b'["not from here"]'])
def test_nothing_starts_from_something_else_than_what_was_imported(a, b, now):
    grant = release(a.volume, "alpha", prepare(a, b))
    waits = b.volume.incoming("alpha")[bundle.HISTORY]
    waits.unlink()
    if now is not None:
        disk.write(waits, now)
    with pytest.raises(CannotCarry, match="is not what was imported; discard it"):
        activate(b.volume, "alpha", grant)
    assert b.state == "prepared" and not b.runs
    take_back(a.volume, "alpha", discard(b.volume, "alpha", FIRST))
    assert a.runs


def test_only_the_import_that_waits_is_discarded(a, b):
    grant = release(a.volume, "alpha", prepare(a, b))
    with pytest.raises(CannotCarry, match=f"it is import {FIRST} that waits here"):
        discard(b.volume, "alpha", SECOND)
    assert b.state == "prepared"
    activate(b.volume, "alpha", grant)
    with pytest.raises(CannotCarry, match="has started; the instance can only move on"):
        discard(b.volume, "alpha", FIRST)
    assert b.runs


def test_a_receipt_of_an_earlier_move_does_not_delete_the_copy_of_the_next_one(a, b):
    old = move(a, b)
    assert b.volume.read("alpha").receipt == old  # how it came here
    accepted = prepare(b, a, move=NEXT_MOVE, import_id=SECOND)
    assert b.volume.read("alpha").receipt is None
    release(b.volume, "alpha", accepted)
    recover(b.volume)
    left, private = b.volume.read("alpha"), a.volume.read("alpha").arrival.receipt_key
    assert left.receipt is None and b.volume.kept("alpha")[bundle.HISTORY].exists()
    # And a record that says otherwise is not a record.
    dead, active = (sign(Receipt(**accepted.names(), outcome=how), private) for how in ("dead", "active"))
    for receipt, why in ((old, "signed by somebody else"), (dead, "a receipt for something else")):
        with pytest.raises(ValidationError, match=why):
            Record(**{**dict(left), "receipt": receipt})
    Record(**{**dict(left), "receipt": active})
    with pytest.raises(ValidationError, match="a receipt that this state does not have"):
        Record(**{**dict(a.volume.read("alpha")), "receipt": active})
    with pytest.raises(ValidationError, match="an old copy that this state does not have"):
        Record(**{**dict(left), "replaced": {}})


def test_a_late_request_of_a_move_that_is_over_changes_nothing(a, b):
    suspend(a.volume, "alpha", MOVE)
    roll_back(a.volume, "alpha", MOVE)
    record = a.volume.read("alpha")
    assert roll_back(a.volume, "alpha", MOVE) == record
    with pytest.raises(CannotCarry, match="has ended already"):
        suspend(a.volume, "alpha", MOVE)
    suspend(a.volume, "alpha", NEXT_MOVE)
    with pytest.raises(CannotCarry, match=f"is suspended for migration {NEXT_MOVE}"):
        roll_back(a.volume, "alpha", MOVE)
    with pytest.raises(CannotCarry, match=f"is suspended for migration {NEXT_MOVE}"):
        a.export(MOVE)
    assert suspend(a.volume, "alpha", NEXT_MOVE) == a.volume.read("alpha")


@pytest.mark.parametrize("step, outcome", [(take_back, "active"), (delete_copy, "dead")])
def test_a_receipt_does_only_what_it_says(a, b, step, outcome):
    accepted = prepare(a, b)
    release(a.volume, "alpha", accepted)
    private, before = b.volume.read("alpha").arrival.receipt_key, a.files()
    with pytest.raises(CannotCarry, match=f"says that the import is {outcome}"):
        step(a.volume, "alpha", sign(Receipt(**accepted.names(), outcome=outcome), private))
    good = "dead" if outcome == "active" else "active"
    with pytest.raises(CannotCarry, match="signed by somebody else"):
        step(a.volume, "alpha", sign(Receipt(**accepted.names(), outcome=good), new_key()[0]))
    for change in _changes(accepted.names()):
        with pytest.raises(CannotCarry, match="about something else"):
            step(a.volume, "alpha", sign(Receipt(**{**accepted.names(), **change}, outcome=good), private))
    assert a.files() == before
    step(a.volume, "alpha", sign(Receipt(**accepted.names(), outcome=good), private))


def test_what_was_taken_back_gets_an_epoch_that_nobody_had(a, b):
    release(a.volume, "alpha", prepare(a, b))
    receipt = discard(b.volume, "alpha", FIRST)
    record = take_back(a.volume, "alpha", receipt)
    assert record.epoch == record.offered == 3 and record.uid == a.volume.read("alpha").uid
    assert take_back(a.volume, "alpha", receipt) == record
    a.talk("two")
    assert a.conversation == ["one", "two"]


# ── What is not from the move ─────────────────────────────────────────────────


@pytest.mark.parametrize("step", ["take back", "delete the copy", "activate, after a crash"])
def test_a_copy_that_no_record_speaks_of_is_neither_deleted_nor_used(a, b, step):
    """Somebody has put another conversation there, by hand or from a backup."""
    if step == "activate, after a crash":
        move(a, b)
        kept = a.volume.kept("alpha")[bundle.HISTORY]
        old = kept.read_bytes()
        move(b, a, name=NEXT_MOVE, import_id=SECOND)
        record = a.volume.read("alpha")
        sums = {bundle.HISTORY: hashlib.sha256(old).hexdigest()}
        a.volume.write(type(record)(**{**dict(record), "replaced": sums}))
    else:
        accepted = prepare(a, b)
        grant = release(a.volume, "alpha", accepted)
        kept = a.volume.kept("alpha")[bundle.HISTORY]
        if step == "take back":
            receipt = discard(b.volume, "alpha", FIRST)
        else:
            receipt = activate(b.volume, "alpha", grant)
    disk.write(kept, b'["not from here"]')
    with pytest.raises((CannotCarry, Unclear), match="is not what was there at the release|is not from this move"):
        if step == "take back":
            take_back(a.volume, "alpha", receipt)
        elif step == "delete the copy":
            delete_copy(a.volume, "alpha", receipt)
        else:
            handover.settle(a.volume, "alpha")
    assert kept.read_bytes() == b'["not from here"]'


def test_nothing_that_no_record_speaks_of_takes_the_place_of_the_conversation(a):
    suspend(a.volume, "alpha", MOVE)
    kept = a.volume.kept("alpha")[bundle.HISTORY]
    disk.write(kept, b'["not from here"]')
    with pytest.raises(Unclear, match="is not from this move"):
        handover.settle(a.volume, "alpha")
    assert a.conversation == ["one"] and kept.read_bytes() == b'["not from here"]'


def test_a_copy_that_is_gone_cannot_be_taken_back(a, b):
    release(a.volume, "alpha", prepare(a, b))
    a.volume.kept("alpha")[bundle.HISTORY].unlink()
    with pytest.raises(CannotCarry, match="is not what was there at the release"):
        take_back(a.volume, "alpha", discard(b.volume, "alpha", FIRST))
    assert a.state == "handed_over"


@pytest.mark.parametrize("what", ["the old copy", "another one", "another one, and the old copy is deleted"])
def test_a_conversation_in_the_place_of_one_that_has_moved_is_put_out_of_sight(a, b, what):
    """By hand, or by an older version. It does not get lost, and is not taken for the copy."""
    receipt, copy, place = move(a, b), a.volume.kept("alpha")[bundle.HISTORY], a.volume.histories / "alpha.json"
    old = copy.read_bytes()
    if "deleted" in what:
        delete_copy(a.volume, "alpha", receipt)
    place.write_bytes(new := old if what == "the old copy" else b'["began by an older one"]')
    recover(a.volume)
    [name] = status(a.volume, "alpha")["stray"]
    assert a.conversation is None and (a.volume.stray("alpha") / name / "history.json").read_bytes() == new
    assert copy.read_bytes() == old if "deleted" not in what else not copy.exists()


@pytest.mark.parametrize("state", ["suspended", "importing"])
def test_also_when_the_step_was_cut_short_before_the_older_version_came(a, b, state):
    if state == "importing":
        _importing(a, b)
        side, own = b, None
    else:  # in the middle of the release
        prepare(a, b)
        side, own = a, ["one"]
        for name, slot in a.volume.place("alpha").items():
            if slot.sha256() is not None:
                slot.hide(a.volume.kept("alpha")[name])
    (side.volume.histories / "alpha.json").write_text('["began by an older one"]')
    recover(side.volume)
    stray = status(side.volume, "alpha")["stray"]
    assert side.conversation == own and len(stray) == 1
    with pytest.raises(Unclear):
        side.talk("two")
    looked_at(side.volume, "alpha", stray)
    if state == "importing":  # nothing has ever moved here, and the name is free
        side.talk("two")
    else:
        roll_back(side.volume, "alpha", MOVE)
    assert side.runs


def test_a_discard_that_is_cut_short_leaves_nothing_that_a_grant_could_start(a, b, tmp_path, monkeypatch):
    prepare(a, b)
    for crash_at in itertools.count(1):
        shutil.rmtree(tmp_path / "copy", ignore_errors=True)
        shutil.copytree(b.volume.histories.parent, tmp_path / "copy")
        side = Side(tmp_path / "copy")
        with monkeypatch.context() as patched:
            Disk(patched, tmp_path).crash_at = crash_at
            try:
                discard(side.volume, "alpha", FIRST)
                break
            except Crash:
                pass
        whole = all(path.exists() for name, path in side.volume.incoming("alpha").items())
        assert whole or side.state != "prepared", crash_at
    assert crash_at > 10


def test_a_start_leaves_alone_what_is_at_work_and_says_nothing(a, caplog):
    suspend(a.volume, "alpha", MOVE)
    a.later = timedelta(minutes=31)
    with a.volume.exclusive("alpha"):
        recover(a.volume)
    assert a.state == "suspended" and not caplog.records


def test_a_conversation_that_an_older_version_began_waits_for_an_operator(a, b):
    accepted = prepare(a, b)
    grant = release(a.volume, "alpha", accepted)
    (a.volume.histories / "alpha.json").write_text('["began by an older one"]')
    recover(a.volume)
    [name] = status(a.volume, "alpha")["stray"]
    receipt = activate(b.volume, "alpha", grant)
    for step in (lambda: delete_copy(a.volume, "alpha", receipt), lambda: a.talk("two")):
        with pytest.raises(Unclear, match="an older version of miragen began another conversation"):
            step()
    for wrong in (["nothing"], [name, "nothing"], ["../records"]):
        with pytest.raises(CannotCarry, match="look at the status again"):
            looked_at(a.volume, "alpha", wrong)
    assert status(a.volume, "alpha")["stray"] == [name]
    [seen] = looked_at(a.volume, "alpha", [name])
    assert (seen / "history.json").read_text() == '["began by an older one"]'
    assert looked_at(a.volume, "alpha", [name]) == [seen]  # the answer again
    assert status(a.volume, "alpha")["stray"] == [] and a.state == "handed_over"
    delete_copy(a.volume, "alpha", receipt)


def test_each_of_them_is_named(a, b):
    release(a.volume, "alpha", prepare(a, b))
    for text in ("first", "second"):
        (a.volume.histories / "alpha.json").write_text(text)
        recover(a.volume)
    names = status(a.volume, "alpha")["stray"]
    assert len(names) == 2
    looked_at(a.volume, "alpha", names[:1])
    assert status(a.volume, "alpha")["stray"] == names[1:]
    with pytest.raises(Unclear):
        a.talk("two")
    looked_at(a.volume, "alpha", names[1:])
    with pytest.raises(HandedOver):
        a.talk("two")


@pytest.mark.parametrize("damage", [b"", b"{}", b'{"payload":"{}","signature":"' + b"0" * 128 + b'"}', "of another"])
def test_a_damaged_receipt_lets_no_import_id_be_used_again(a, b, damage):
    move(a, b)
    path = b.volume.receipts("alpha") / f"{FIRST}.json"
    if damage == "of another":
        damage = path.read_bytes()
        path = path.with_name(f"{SECOND}.json")
    path.write_bytes(damage)
    with pytest.raises(Unclear, match="is damaged. It says how an import here ended"):
        discard(b.volume, "alpha", path.stem)
    assert b.runs


@pytest.mark.parametrize("damage", ["", "x" * 32, "a link"])
def test_a_runtime_that_has_lost_its_id_moves_nothing(a, b, damage):
    suspend(a.volume, "alpha", MOVE)
    a.export()
    path = a.volume.root / "runtime-id"
    path.unlink()
    path.symlink_to("nowhere") if damage == "a link" else path.write_text(damage)
    with pytest.raises(CannotCarry, match="is damaged. It says which runtime this is"):
        a.export()


# ── Time ──────────────────────────────────────────────────────────────────────


def test_a_suspend_ends_by_itself_and_its_acceptance_is_worth_nothing_then(a, b):
    accepted = prepare(a, b)
    a.later = timedelta(minutes=29)
    assert not a.runs and a.state == "suspended"
    a.later = timedelta(minutes=30)
    with pytest.raises(RanOut):
        gate.judge(a.volume, "alpha", a.volume.read("alpha"))
    with pytest.raises(CannotCarry, match="is active here"):
        release(a.volume, "alpha", accepted)
    a.talk("two")
    assert a.conversation == ["one", "two"]


def test_an_import_that_nobody_uses_is_discarded_and_no_other_one(a, b):
    grant = release(a.volume, "alpha", prepare(a, b))
    b.later = timedelta(hours=23, minutes=59)
    recover(b.volume)
    assert b.state == "prepared"
    b.later = timedelta(hours=24)
    recover(b.volume)
    assert b.state is None and list(b.files()) == [f".migration/receipts/alpha/{FIRST}.json"]
    with pytest.raises(CannotCarry, match="was discarded"):
        activate(b.volume, "alpha", grant)


def test_one_that_was_coming_back_leaves_what_was_there_before(a, b):
    move(a, b)
    before = a.files()
    b.talk("two")
    prepare(b, a, move=NEXT_MOVE, import_id=SECOND)
    discard(a.volume, "alpha", SECOND)
    after = a.files()
    assert after.pop(f".migration/receipts/alpha/{SECOND}.json") and after == before


def test_one_that_cannot_be_put_right_does_not_stop_the_start_or_the_others(a, b, caplog, monkeypatch):
    for name in ("one", "two"):
        a.volume.write(a.volume.read("alpha") or handover.Record(
            instance=name, uid="1" * 32, state="active", epoch=1, offered=1, holders=[]))
    disk.write(a.volume.root / "records/damaged.json", b"{")
    disk.write(a.volume.root / "records/no instance.json", b"{")
    seen, real = [], handover._settled

    def settled(volume, instance):
        seen.append(instance)
        return 1 / 0 if instance == "one" else real(volume, instance)

    monkeypatch.setattr(handover, "_settled", settled)
    recover(a.volume)
    assert seen == ["damaged", "one", "two"] and "could not be put right" in caplog.text


# ── What it shows ─────────────────────────────────────────────────────────────


def test_each_side_shows_again_what_it_has_signed_and_no_key(a, b):
    accepted = prepare(a, b)
    assert status(b.volume, "alpha")["acceptance"] == accepted.model_dump()
    keys = [a.volume.read("alpha").move.private_key, b.volume.read("alpha").arrival.receipt_key]
    shown = [status(a.volume, "alpha"), status(b.volume, "alpha")]
    grant = release(a.volume, "alpha", accepted)
    shown.append(status(a.volume, "alpha"))
    assert shown[-1]["grant"] == grant.model_dump() and shown[-1]["code"] == "instance_moved"
    receipt = activate(b.volume, "alpha", grant)
    shown.append(status(b.volume, "alpha"))
    assert shown[-1]["receipts"] == {FIRST: receipt.model_dump()} and shown[-1]["why"] is None
    move(b, a, name=NEXT_MOVE, import_id=SECOND)
    shown.append(status(b.volume, "alpha"))
    assert shown[-1]["receipts"] == {FIRST: receipt.model_dump()}
    assert all(key not in json.dumps(shown) for key in keys) and '["one"]' not in json.dumps(shown)


def test_a_record_that_cannot_be_read_is_a_status_too(a, b):
    release(a.volume, "alpha", prepare(a, b))
    (a.volume.root / "records/alpha.json").write_text("{")
    shown = status(a.volume, "alpha")
    assert (shown["state"], shown["code"]) == ("unclear", "instance_unclear") and "damaged" in shown["why"]


# ── A crash at every write ────────────────────────────────────────────────────


def test_after_a_crash_while_it_was_taken_back_the_answer_knows_where_the_copy_is(a, b, monkeypatch):
    accepted = prepare(a, b)
    release(a.volume, "alpha", accepted)
    receipt = discard(b.volume, "alpha", FIRST)
    with monkeypatch.context() as patched:
        patched.setattr(Volume, "write", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            take_back(a.volume, "alpha", receipt)
    assert a.state == "handed_over" and a.conversation == ["one"]
    with pytest.raises(HandedOver, match="the conversation as it left is still there, as <name>.json"):
        a.talk("two")
    assert status(a.volume, "alpha")["old_copy"] == str(a.volume.histories / "alpha.json")
    # Another conversation there is not the copy.
    (a.volume.histories / "alpha.json").write_text("[]")
    with pytest.raises(HandedOver, match="There is no copy of its conversation here"):
        a.talk("two")


class Crash(BaseException):
    """The process is dead."""


class Disk:
    """What has changed and is not on the disk for sure yet: a power cut can undo it."""

    def __init__(self, monkeypatch, outside: Path) -> None:
        self.open: set[str] = set()
        self.records: list[set[str]] = []
        self.calls, self.crash_at, self.full_from = 0, None, None
        real = {name: getattr(os, name) for name in ("open", "replace", "rename", "unlink", "rmdir", "mkdir")}

        def changed(*paths):
            self.open |= {there for path in paths if "locks" not in (there := os.path.dirname(path))
                          and there != str(outside) and not str(path).endswith("/locks")}

        def opened(path, flags, *args, **more):
            if flags & os.O_CREAT and "locks" not in str(path):
                self.before()
                changed(str(path))
                self.open.add(str(path))
            return real["open"](path, flags, *args, **more)

        def synced(fd):
            self.before()
            self.open.discard(os.readlink(f"/proc/self/fd/{fd}"))

        def changes(name):
            def call(*args, **more):
                self.before()
                paths = [str(path) for path in args if isinstance(path, str | os.PathLike)]
                if name == "replace" and "/records/" in paths[0]:
                    self.records.append(self.open - {os.path.dirname(paths[0])})
                real[name](*args, **more)
                if name != "mkdir":
                    self.open.discard(paths[0])
                changed(*paths)
            return call

        monkeypatch.setattr(os, "open", opened)
        monkeypatch.setattr(os, "fsync", synced)
        for name in ("replace", "rename", "unlink", "rmdir", "mkdir"):
            monkeypatch.setattr(os, name, changes(name))

    def before(self) -> None:
        self.calls += 1
        if self.calls == self.crash_at:
            raise Crash
        if self.full_from is not None and self.calls >= self.full_from:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), "a file")


AT_HOME = "3" * 32
STEPS = {  # there, taken back, there again, and home; each with what the ones before have made
    "suspend": ("a", lambda a, b, had: suspend(a.volume, "alpha", MOVE)),
    "export": ("a", lambda a, b, had: a.export()),
    "import": ("b", lambda a, b, had: import_(b.volume, had["export"], FIRST)),
    "release": ("a", lambda a, b, had: release(a.volume, "alpha", had["import"])),
    "discard": ("b", lambda a, b, had: discard(b.volume, "alpha", FIRST)),
    "take back": ("a", lambda a, b, had: take_back(a.volume, "alpha", had["discard"])),
    "suspend again": ("a", lambda a, b, had: suspend(a.volume, "alpha", NEXT_MOVE)),
    "export again": ("a", lambda a, b, had: a.export(NEXT_MOVE)),
    "import again": ("b", lambda a, b, had: import_(b.volume, had["export again"], SECOND)),
    "release again": ("a", lambda a, b, had: release(a.volume, "alpha", had["import again"])),
    "activate": ("b", lambda a, b, had: activate(b.volume, "alpha", had["release again"])),
    "delete the copy": ("a", lambda a, b, had: delete_copy(a.volume, "alpha", had["activate"])),
    "suspend there": ("b", lambda a, b, had: suspend(b.volume, "alpha", AT_HOME)),
    "roll back there": ("b", lambda a, b, had: roll_back(b.volume, "alpha", AT_HOME)),
    "suspend there again": ("b", lambda a, b, had: suspend(b.volume, "alpha", "4" * 32)),
    "export there": ("b", lambda a, b, had: b.export("4" * 32)),
    "import at home": ("a", lambda a, b, had: import_(a.volume, had["export there"], THIRD)),
    "release there": ("b", lambda a, b, had: release(b.volume, "alpha", had["import at home"])),
    "activate at home": ("a", lambda a, b, had: activate(a.volume, "alpha", had["release there"])),
}


def test_all_is_on_the_disk_before_a_record_is_written_and_before_an_answer_leaves(a, b, tmp_path, monkeypatch):
    """What a power cut can undo: the acceptance, the grant and both receipts would be gone
    here and at work on the other side."""
    there, had = Disk(monkeypatch, tmp_path), {}
    for name, (_, step) in STEPS.items():
        had[name] = step(a, b, had)
        assert there.open == set(), name
    assert len(there.records) >= len(STEPS) and not any(there.records)
    assert a.runs and not b.runs


def test_also_when_the_first_try_has_died_at_any_moment(a, b, tmp_path, monkeypatch):
    """The process dies after a change that is not safely on the disk. Then somebody asks
    again, or asks for the status."""
    had, tried = {}, 0
    for name, (which, step) in STEPS.items():
        for asks in ("again", "for the status"):
            for crash_at in itertools.count(1):
                sides, at = {"a": a, "b": b}, tmp_path / "copy"
                shutil.rmtree(at, ignore_errors=True)
                shutil.copytree(sides[which].volume.histories.parent, at)
                sides[which] = Side(at)
                with monkeypatch.context() as patched:
                    there = Disk(patched, tmp_path)
                    there.crash_at = crash_at
                    try:
                        step(sides["a"], sides["b"], had)
                        break
                    except Crash:
                        there.crash_at = None
                    if asks == "again":
                        try:
                            step(sides["a"], sides["b"], had)
                        except CannotCarry as told:  # what was undone has used up its id
                            assert name.startswith("import") and "is dead already" in str(told)
                    elif not sides[which].volume.root.exists():
                        continue  # and so nothing is signed
                    else:
                        status(sides[which].volume, "alpha")
                    left = {path for path in there.open if not path.endswith(".new")}  # which nobody reads
                    assert left == set(), (name, asks, crash_at)
                    tried += 1
        had[name] = step(a, b, had)
    assert tried > 400


def test_what_an_older_version_began_is_safely_aside_when_a_step_answers(a, b, tmp_path, monkeypatch):
    move(a, b)
    (a.volume.histories / "alpha.json").write_text('["began by an older one"]')
    for crash_at in itertools.count(1):
        shutil.rmtree(tmp_path / "copy", ignore_errors=True)
        shutil.copytree(a.volume.histories.parent, tmp_path / "copy")
        side = Side(tmp_path / "copy")
        with monkeypatch.context() as patched:
            there, done = Disk(patched, tmp_path), False
            there.crash_at = crash_at
            for _ in range(2):
                try:
                    handover.settle(side.volume, "alpha")
                except Crash:
                    there.crash_at = None
                except Unclear:
                    done = there.crash_at is not None
            assert there.open == set(), crash_at
        # The crash can also leave an empty directory there.
        assert len(list(side.volume.stray("alpha").glob("*/history.json"))) == 1 and side.conversation is None
        if done:
            break
    assert crash_at > 10


def test_a_disk_that_is_full_from_any_moment_on_costs_nothing_but_the_step(a, b, tmp_path, monkeypatch):
    """The answer says so, never two run it, and when there is room again the step works."""
    had, tried = {}, 0
    for name, (which, step) in STEPS.items():
        for full_from in itertools.count(1):
            sides, at = {"a": a, "b": b}, tmp_path / "copy"
            shutil.rmtree(at, ignore_errors=True)
            shutil.copytree(sides[which].volume.histories.parent, at)
            sides[which] = Side(at)
            with monkeypatch.context() as patched:
                there = Disk(patched, tmp_path)
                there.full_from = full_from
                try:
                    step(sides["a"], sides["b"], had)
                    break
                except CannotCarry as told:
                    assert "No space left on device" in str(told), (name, full_from)
                    assert "ask again" in str(told) or "cannot be locked" in str(told), (name, full_from)
                there.full_from = None
                assert not (sides["a"].runs and sides["b"].runs), (name, full_from)
                try:
                    step(sides["a"], sides["b"], had)
                except CannotCarry as told:  # what was undone has used up its id
                    assert name.startswith("import") and "is dead already" in str(told)
                assert not (sides["a"].runs and sides["b"].runs), (name, full_from)
                tried += 1
        had[name] = step(a, b, had)
    assert tried > 200


def test_nobody_else_can_ever_read_a_file_with_a_key_in_it(a, b, tmp_path, monkeypatch):
    """Looked at before every single change, and with a umask that takes nothing away."""
    keys, looked, make_key = [], 0, handover.new_key

    def new_key():
        made = make_key()
        keys.append(made[0].encode())
        return made

    class Looking(Disk):
        def before(self):
            nonlocal looked
            looked += 1
            for side in (a, b):
                for path in side.volume.root.rglob("*"):
                    if path.is_file() and path.stat().st_mode & 0o077:
                        data = path.read_bytes()
                        assert not any(key in data for key in keys), path

    monkeypatch.setattr(handover, "new_key", new_key)
    there, had, before = Looking(monkeypatch, tmp_path), {}, os.umask(0)
    try:
        for name, (which, step) in STEPS.items():
            had[name] = step(a, b, had)
            there.before()
            record = {"a": a, "b": b}[which].volume.read("alpha")
            path = {"a": a, "b": b}[which].volume.root / "records/alpha.json"
            if record is not None:
                assert record.holds_key == any(key in path.read_bytes() for key in keys)
                assert path.stat().st_mode & 0o777 == (0o600 if record.holds_key else 0o644), name
    finally:
        os.umask(before)
    assert len(keys) == 7 and looked > 200
