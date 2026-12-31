"""The record of an instance, its lock, and what the gate makes of them."""

import errno
import fcntl
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from miragen.daemon.spoke.redact import scrub
from miragen.migration import disk, gate, handover
from miragen.migration import volume as volume_module
from miragen.migration.bundle import Holder
from miragen.migration.errors import (
    Busy,
    CannotCarry,
    HandedOver,
    NotHere,
    Unclear,
    Waits,
)
from miragen.migration.grants import Grant, Receipt, Signed, new_key, sign, verified
from miragen.migration.volume import Arrival, Record, Volume

from .moves import IMPORT, MOVE, OTHER_RUNTIME, STATES, UID, record


@pytest.fixture
def volume(tmp_path) -> Volume:
    (tmp_path / "histories").mkdir()
    return Volume(tmp_path / "histories")


def runs(volume: Volume, instance: str = "alpha") -> bool:
    gate.enter(volume, instance)()
    return True


# ── The disk ──────────────────────────────────────────────────────────────────


@pytest.fixture
def steps(monkeypatch) -> list[str]:
    """What is asked of the disk, in its order."""
    done: list[str] = []

    def noting(what, real, name):
        def call(*args, **more):
            result = real(*args, **more)
            done.append(f"{what} {name(*args)}")
            return result
        return call

    monkeypatch.setattr(os, "fsync", noting("sync", os.fsync, lambda fd: Path(os.readlink(f"/proc/self/fd/{fd}")).name))
    for what in ("replace", "rename", "unlink", "rmdir", "mkdir"):
        monkeypatch.setattr(os, what, noting(what, getattr(os, what), lambda path, *_, **__: Path(path).name))
    return done


def test_every_change_is_on_the_disk_before_the_next_thing_happens(tmp_path, steps):
    disk.write(tmp_path / "a/b/file", b"1")
    assert steps == ["mkdir a", f"sync {tmp_path.name}", "mkdir b", "sync a",
                     "sync .file.new", "replace .file.new", "sync b"]
    steps.clear()
    disk.move(tmp_path / "a/b/file", tmp_path / "c/file")
    assert steps == ["mkdir c", f"sync {tmp_path.name}", "sync file", "rename file", "sync c", "sync b"]
    steps.clear()
    disk.remove(tmp_path / "c/file")
    disk.remove(tmp_path / "c")
    disk.remove(tmp_path / "c")
    assert steps == ["unlink file", "sync c", "rmdir c", f"sync {tmp_path.name}"]


def test_a_write_that_is_cut_short_leaves_what_was_there(tmp_path, monkeypatch):
    path = tmp_path / "d/file"
    disk.write(path, b"old")
    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            disk.write(path, b"new")
    assert path.read_bytes() == b"old" and len(os.listdir(path.parent)) == 2
    assert disk.entries(path.parent) == ["file"]
    disk.remove(path)
    disk.remove(path.parent)  # also with what is left of the write
    assert not path.parent.exists()


def test_nothing_is_overwritten_by_a_move_and_nothing_unknown_is_removed(tmp_path):
    for name in ("one", "two"):
        disk.write(tmp_path / name / "file", name.encode())
    with pytest.raises(FileExistsError):
        disk.move(tmp_path / "one/file", tmp_path / "two/file")
    with pytest.raises(OSError, match="not empty"):
        disk.remove(tmp_path / "one")
    assert (tmp_path / "one/file").read_bytes() == b"one" and (tmp_path / "two/file").read_bytes() == b"two"


def test_only_one_user_reads_the_files_and_everybody_sees_their_names(volume):
    before = os.umask(0)
    try:
        volume.write(record("suspended"))  # it has a private key in it
        disk.write(volume.kept("alpha")["conversation/history.json"], b"[]")
        gate.enter(volume, "beta")()
    finally:
        os.umask(before)
    modes = {str(path.relative_to(volume.root)): oct(path.stat().st_mode & 0o777) for path in volume.root.rglob("*")}
    assert modes == {
        "records": "0o755", "records/alpha.json": "0o600", "kept": "0o755", "kept/alpha": "0o755",
        "kept/alpha/history.json": "0o600", "locks": "0o755", "locks/beta.lock": "0o644"}


@pytest.mark.parametrize("umask", [0, 0o022, 0o077])
@pytest.mark.parametrize("state", STATES)
def test_a_record_is_readable_for_others_exactly_when_no_key_is_in_it(volume, monkeypatch, state, umask):
    """Also over one that a crash left behind with other rights, which somebody has open.
    And at no moment before, since whoever has opened it then can go on reading."""
    made = record(state, previous=record("handed_over") if state in ("importing", "prepared") else None)
    keys = [key for part in (made.move, made.arrival) if part is not None
            for name in ("private_key", "receipt_key") if (key := getattr(part, name, None))]
    left = volume.root / "records/.alpha.json.new"
    disk.make(left.parent)
    left.write_text("")
    left.chmod(0o666)
    change, first = os.fchmod, []
    monkeypatch.setattr(os, "fchmod", lambda fd, mode: (first.append(os.fstat(fd).st_mode & 0o777), change(fd, mode)))
    with open(left) as before:
        old = os.umask(umask)
        try:
            volume.write(made)
        finally:
            os.umask(old)
        assert before.read() == ""
    path = volume.root / "records/alpha.json"
    assert first == [0o600]
    assert len(keys) == (state in ("suspended", "importing", "prepared"))
    assert all(key in path.read_text() for key in keys)
    assert path.stat().st_mode & 0o777 == (0o600 if keys else 0o644) and not left.exists()


def test_a_file_that_somebody_has_put_there_meanwhile_is_not_written_to(volume, monkeypatch):
    left = volume.root / "records/.alpha.json.new"
    disk.make(left.parent)
    left.write_text("")
    monkeypatch.setattr(os, "unlink", lambda *_: None)
    with pytest.raises(FileExistsError):
        volume.write(record("suspended"))
    assert left.read_text() == ""


def test_every_name_of_a_runtime_that_a_record_takes_is_a_short_one():
    """Or a record could be written that is too large to be read."""
    made = record("importing")
    for wrong in ("x" * 32, "a" * 33, ""):
        with pytest.raises(ValidationError):
            Holder(runtime_id=wrong, epoch=1)
        with pytest.raises(ValidationError):
            Arrival(**{**dict(made.arrival), "source_runtime_id": wrong})


def test_nothing_is_written_through_a_link(volume, tmp_path):
    mine = tmp_path / "mine"
    mine.write_text("mine")
    disk.make(volume.root / "records")
    (volume.root / "records/.alpha.json.new").symlink_to(mine)
    volume.write(record("active"))
    (volume.root / "locks").mkdir()
    volume.lock_path("alpha").symlink_to(tmp_path / "nothing")
    with pytest.raises(Unclear, match="its lock cannot be taken"):
        gate.enter(volume, "alpha")
    assert mine.read_text() == "mine" and not (tmp_path / "nothing").exists()


@pytest.mark.parametrize("state", STATES)
def test_miragend_can_read_a_record_unless_there_is_a_key_in_it(volume, state):
    """It can be another user. A write that was cut short has left a file with other rights."""
    has_key = state in ("suspended", "importing", "prepared")
    left = volume.root / "records/.alpha.json.new"
    for before in (0o600, 0o666):
        disk.make(left.parent)
        left.write_text("half")
        left.chmod(before)
        volume.write(there := record(state, previous=record("handed_over") if state == "prepared" else None))
        path = volume.root / "records/alpha.json"
        assert path.stat().st_mode & 0o777 == (0o600 if has_key else 0o644)
        private = there.arrival and there.arrival.receipt_key or there.move and there.move.private_key
        assert (private is not None) == has_key and (private or "") in path.read_text() and not left.exists()


# ── The record ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("state", STATES)
def test_a_record_comes_back_as_it_was_and_only_an_active_one_runs(volume, state):
    volume.write(there := record(state))
    assert volume.read("alpha") == there and volume.read("beta") is None
    assert runs(volume, "beta")
    if state == "active":
        assert runs(volume)
    else:
        with pytest.raises(NotHere):
            gate.enter(volume, "alpha")
    volume.forget("alpha")
    assert volume.read("alpha") is None and runs(volume)


def _top(**changes):
    return lambda _: changes


def _move(**changes):
    return lambda whole: {"move": whole.move.model_copy(update=changes)}


def _grant(**changes):
    """The right key has signed something else."""
    def change(whole):
        private, public = new_key()
        names = {**whole.move.accepted.names(), "bundle_id": "1" * 64, **changes}
        return _move(grant=sign(Grant(**names), private), public_key=public)(whole)
    return change


AWAY, SUSPENDED, ARRIVED = record("handed_over"), record("suspended"), record("prepared")
CONTRADICTIONS = {
    "active": [_top(epoch=3), _top(move=SUSPENDED.move), _top(arrival=ARRIVED.arrival), _top(previous=AWAY),
               _top(ended=[UID] * 1001), _top(holders=[Holder(runtime_id=UID, epoch=1)] * 1001)],
    "suspended": [
        _top(move=None), _top(state="active"), _top(state="handed_over"), _top(offered=1), _top(previous=AWAY),
        _top(arrival=ARRIVED.arrival), _move(private_key=None), _move(accepted=AWAY.move.accepted),
        _move(grant=AWAY.move.grant), _move(released_at=AWAY.move.released_at)],
    "handed_over": [
        _top(move=None), _top(state="suspended"), _top(state="prepared"), _top(instance="beta"), _top(uid="f" * 32),
        _top(offered=3), _top(previous=AWAY), _top(arrival=ARRIVED.arrival), _move(exported=None),
        _move(accepted=None), _move(grant=None), _move(released_at=None), _move(private_key="0" * 64),
        _move(migration_id="f" * 32), _move(public_key="0" * 64),
        _move(exported=AWAY.move.exported.model_copy(update={"bundle_id": "2" * 64})),
        _grant(import_id="f" * 32), _grant(bundle_id="2" * 64)],
    "prepared": [
        _top(arrival=None), _top(state="active"), _top(instance="beta"), _top(uid="f" * 32), _top(epoch=1),
        _top(epoch=3, offered=3), _top(move=SUSPENDED.move), _top(previous=record("active")),
        _top(previous=record("handed_over", "beta")), _top(previous=record("handed_over", uid="f" * 32))],
}


@pytest.mark.parametrize("state, number", [(state, n) for state, all_ in CONTRADICTIONS.items() for n in range(len(all_))])
def test_a_record_that_contradicts_itself_is_damaged(volume, state, number):
    whole = record(state)
    assert Record(**dict(whole)) == whole
    wrong = whole.model_copy(update=CONTRADICTIONS[state][number](whole))
    volume.write(wrong)
    with pytest.raises(Unclear, match="and it is damaged"):
        gate.enter(volume, wrong.instance)


def test_a_record_has_room_for_a_thousand_moves(volume):
    volume.write(record("active").model_copy(update={"ended": [UID] * 1000}))
    assert runs(volume) and len(volume.read("alpha").ended) == 1000


def test_a_record_of_an_instance_that_comes_back_has_the_one_that_it_replaces(volume):
    there = record("prepared", previous=record("handed_over"))
    volume.write(there)
    assert volume.read("alpha") == there


@pytest.mark.parametrize("field, value", [("instance", "../alpha"), ("instance", "Alpha"), ("epoch", 0), ("uid", "a")])
def test_a_record_has_only_names_and_numbers_that_can_be_one(field, value):
    with pytest.raises(ValueError, match=field):
        Record(**{**dict(record("active")), field: value})
    with pytest.raises(ValueError, match="frozen"):
        record("active").state = "suspended"


def _damage(volume: Volume, how: str) -> None:
    path, whole = volume._record("alpha"), record("suspended").model_dump_json()
    path.parent.mkdir(parents=True)
    if how == "a directory":
        return path.mkdir()
    if how == "a pipe":
        return os.mkfifo(path)
    if how == "a link":
        path.with_name("elsewhere").write_text(record("active").model_dump_json())
        return path.symlink_to("elsewhere")
    path.write_text({
        "empty": "", "half": whole[:-9], "a field of a later version": whole.replace("{", '{"held_by": "x", ', 1),
        "another format": whole.replace("ownership/v1", "ownership/v2"),
        "of another instance": whole.replace("alpha", "beta"), "no text": "\x00" * 300,
        "endless": whole + " " * (1 << 20)}[how])


@pytest.mark.parametrize("how", ["empty", "half", "a field of a later version", "another format",
                                 "of another instance", "no text", "a directory", "a pipe", "a link",
                                 "endless"])
def test_a_damaged_record_refuses_and_is_never_taken_for_none(volume, how):
    _damage(volume, how)
    with pytest.raises(Unclear, match=f"{volume.root}/records/<name>.json says who may run it, and it is damaged") as told:
        gate.enter(volume, "alpha")
    assert told.value.answer["error"] == "instance_unclear" and told.value.retry_after_s is None
    assert "move it away only if no other runtime has the instance" in str(told.value)
    assert "If a newer version of miragen wrote it, run that version again" in str(told.value)
    assert runs(volume, "beta")
    path = volume._record("alpha")
    shutil.rmtree(path) if how == "a directory" else path.unlink()
    assert runs(volume)


def test_the_message_about_a_damaged_record_does_not_show_its_key(volume):
    there = record("suspended")
    volume.write(there)
    path = volume._record("alpha")
    path.write_text(path.read_text().replace(there.move.private_key, there.move.private_key + "0"))
    with pytest.raises(Unclear, match="move.private_key") as told:
        volume.read("alpha")
    assert there.move.private_key[:8] not in str(told.value) and told.value.__cause__ is None


def _cannot_look_at(monkeypatch, there: Path, code: int = errno.EIO) -> None:
    real = os.lstat

    def lstat(path, **more):
        if Path(path).is_relative_to(there):
            raise OSError(code, os.strerror(code), str(path))
        return real(path, **more)

    monkeypatch.setattr(os, "lstat", lstat)


def test_the_message_about_a_damaged_record_is_one_short_line(volume):
    path = volume._record("alpha")
    disk.write(path, json.dumps({"delete\nall": 1, "x" * 100_000: 1}).encode())
    with pytest.raises(Unclear, match=r"delete\\nall") as told:
        gate.enter(volume, "alpha")
    assert "\n" not in str(told.value) and len(str(told.value)) < 1000


@pytest.mark.parametrize("code, why", [
    (errno.EIO, "Input/output error"), (errno.EACCES, "Permission denied"), (errno.EMFILE, "Too many open files")])
@pytest.mark.parametrize("what", ["records/alpha.json", "stray/alpha", "kept/alpha", "incoming/alpha"])
def test_what_cannot_be_looked_at_refuses(volume, monkeypatch, what, code, why):
    assert runs(volume)
    _cannot_look_at(monkeypatch, volume.root / what, code)
    with pytest.raises(NotHere, match=why) as told:
        gate.enter(volume, "alpha")
    if code == errno.EMFILE:
        assert told.value.retry_after_s == 30
    else:  # after a restore as another user, for one
        assert told.value.retry_after_s is None and "has to belong to the user that the agent runs as" in str(told.value)
        assert "Do not delete anything there" in str(told.value) and "move it away" not in str(told.value)


@pytest.mark.parametrize("code", [errno.EACCES, errno.EMFILE])
def test_a_record_that_is_there_and_cannot_be_opened_refuses(volume, monkeypatch, code):
    volume.write(record("active"))
    real = os.open

    def opened(path, *args, **more):
        if Path(path).name == "alpha.json":
            raise OSError(code, os.strerror(code), str(path))
        return real(path, *args, **more)

    monkeypatch.setattr(os, "open", opened)
    with pytest.raises(NotHere) as told:
        gate.enter(volume, "alpha")
    assert told.value.retry_after_s == (30 if code == errno.EMFILE else None)
    assert "move it away" not in str(told.value) and runs(volume, "beta")


def test_a_fault_in_the_gate_refuses_and_gives_the_lock_back(volume, monkeypatch, caplog):
    monkeypatch.setattr(Volume, "read", lambda *_: 1 / 0)
    with pytest.raises(Unclear, match="ZeroDivisionError"):
        gate.enter(volume, "alpha")
    assert _may_move(volume) and "who may run it cannot be told" in caplog.text


def test_a_volume_that_nobody_can_look_into_stops_nothing(volume, monkeypatch):
    _cannot_look_at(monkeypatch, volume.histories)
    assert runs(volume)


@pytest.mark.parametrize("kind", ["file", "link", "link to nowhere"])
@pytest.mark.parametrize("what", ["", "records", "stray", "kept", "incoming", "locks", "carried", "receipts", "seen"])
def test_what_is_there_in_place_of_a_directory_is_not_the_same_as_nothing(volume, tmp_path, what, kind):
    path = volume.root / what
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        path.write_text("")
    else:
        path.symlink_to(tmp_path)
        if kind == "link to nowhere":
            path.unlink()
            path.symlink_to("nowhere")
    with pytest.raises(Unclear, match=f"{path} is a {kind.split()[0]} and not a directory") as told:
        gate.enter(volume, "alpha")
    assert "If none has, move it away" in str(told.value) and not volume.nothing_moved()
    assert not (tmp_path / "alpha.lock").exists() and not (tmp_path / "locks").exists()  # where the link leads
    path.rename(tmp_path / "away")
    assert runs(volume) and volume.nothing_moved()


@pytest.mark.parametrize("make", [lambda at: None, lambda at: at.mkdir(), lambda at: at.write_text("")],
                         ids=["no volume", "empty", "not a directory"])
def test_without_a_volume_there_was_no_move(tmp_path, make):
    make(tmp_path / "histories")
    assert runs(Volume(tmp_path / "histories")) and runs(Volume(tmp_path / "no" / "histories"))
    assert not (tmp_path / "no").exists()


# ── What nobody can account for, and the way out that the answer names ────────


HISTORY_, SAVES_, RUNS_ = "history.json", "runs.jsonl", "runs.json"
LEFT = [(), (HISTORY_, SAVES_, RUNS_), (HISTORY_,), (RUNS_,)]


def _leave(volume: Volume, instance: str = "alpha", *, ages=("place", "incoming", "kept"), place=False, **left) -> str | None:
    """What a move can leave without a record. A conversation says how many turns it has,
    and what its runs saved says of which one it is. Returns the right one."""
    volume.histories.mkdir(exist_ok=True)
    there = {}
    for name, files in left.items():
        for file in files:
            path = volume.root / name / instance / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{ages.index(name)} {name}" if name in ages and file != RUNS_ else "[]")
            if name in ages and file == HISTORY_:
                there[ages.index(name)] = path.read_text()
    if place:
        there[ages.index("place")] = f"{ages.index('place')} place"
        for end in (".json", ".runs.jsonl"):
            (volume.histories / f"{instance}{end}").write_text(there[ages.index("place")])
    return there[max(there)] if there else None


def _answer(volume: Volume, instance: str = "alpha") -> str | None:
    try:
        gate.enter(volume, instance)()
    except Unclear as told:
        return str(told)


def _steps(said: str, volume: Volume, outside: Path):
    """What a person does who takes the answer word for word: each step moves one file.
    Which conversation is the right one is the one thing that the answer leaves to them."""
    _, _, todo = said.partition(f"in {volume.histories}, where <name> is its name. Delete nothing, put what has "
                                "to go outside of it. ")
    todo = todo.replace("<name>", "alpha")

    def away(path: Path) -> None:
        path.rename(outside / f"{len(list(outside.iterdir()))}.{path.name}")

    place, saved = volume.histories / "alpha.json", volume.histories / "alpha.runs.jsonl"
    together = ("With each conversation goes, before it, what its runs saved: alpha.runs.jsonl, or the runs.jsonl "
                "beside it. ") in todo

    def comes(history: Path):
        if together and history.with_name(SAVES_).exists():
            yield history.with_name(SAVES_).rename(saved)
        yield history.rename(place)

    if named := re.search(r"Look which one also has the earlier turns: (.+?)\. The newest may not, and dates can "
                          r"mislead\. (If it is not the first, the first has to go and it takes its place"
                          r"|Move it to alpha\.json)\. ", todo):
        all_ = [volume.histories / path for path in named[1].split(", ")]
        right = max(all_, key=lambda path: path.read_text())
        if right != place:
            if named[2].startswith("If"):
                assert all_[0] == place
                if together and saved.exists():
                    yield away(saved)
                yield away(place)
            yield from comes(right)
    elif named := re.search(r"Move (\S+) to alpha\.json\. ", todo):
        yield from comes(volume.histories / named[1])
    for place in re.search(r"ll still in (.+) has to go", todo)[1].split(", "):
        for path in sorted((volume.histories / place).iterdir()):
            yield away(path)


@pytest.mark.parametrize("reads", ["once", "again after each step"])
@pytest.mark.parametrize("ages", itertools.permutations(("place", "incoming", "kept")), ids=" ".join)
def test_without_its_record_it_runs_as_the_answer_says_if_no_runtime_has_it(tmp_path, ages, reads):
    for number, (incoming, kept, stray, place) in enumerate(
            itertools.product(LEFT, LEFT, [(), ("20270101.alpha.json",)], [False, True])):
        if not (incoming or kept or stray):
            continue
        volume, outside = Volume(tmp_path / f"{number}/histories"), tmp_path / f"{number}/outside"
        outside.mkdir(parents=True)
        right = _leave(volume, ages=ages, place=place, incoming=incoming, kept=kept, stray=stray)
        before = len(incoming) + len(kept) + len(stray) + 2 * place
        while said := _answer(volume):
            assert "the record of who may run it is gone" in said
            assert ("it will begin an empty one" in said) == (right is None)
            for _ in _steps(said, volume, outside):
                if reads != "once":
                    break
            else:
                assert _answer(volume) is None  # it named everything
        assert _in_place(volume) in ([right, right], [right, None])
        assert len(list(outside.iterdir())) + 2 - _in_place(volume).count(None) == before  # nothing is lost


def _in_place(volume: Volume) -> list[str | None]:
    """The conversation, and what its runs saved."""
    return [path.read_text() if path.exists() else None
            for path in (volume.histories / "alpha.json", volume.histories / "alpha.runs.jsonl")]


@pytest.mark.parametrize("left", [
    {"kept": (HISTORY_, RUNS_)}, {"kept": (RUNS_,)}, {"incoming": (HISTORY_,)}, {"stray": ("x.json",)},
    {"incoming": (RUNS_,), "kept": (HISTORY_,), "stray": ("x.json",)}], ids=str)
def test_without_its_record_it_stays_refused_if_another_runtime_has_it(volume, left):
    _leave(volume, **left)
    said = _answer(volume)
    assert ("If another runtime has it, or may have it, leave everything as it is: only that still stops "
            "it here") in said
    # Whoever does that has nothing to do, and the next start is refused as well.
    assert _answer(volume) == said


@pytest.mark.parametrize("incoming, kept, place", [
    (*left, place) for left in itertools.product(LEFT, LEFT) if any(left) for place in (False, True)])
def test_a_record_that_says_active_beside_something_of_a_move_refuses(volume, tmp_path, incoming, kept, place):
    """Half a backup: with a record from before the move this one would be a second copy."""
    right = _leave(volume, incoming=incoming, kept=kept, place=place)
    volume.write(record("active"))
    outside = tmp_path / "outside"
    outside.mkdir()
    said = _answer(volume)
    assert "its record says that it runs here, and in " in said
    assert "If another runtime has it, or may have it, leave everything as it is." in said
    assert [name in said.partition(" there is something")[0] for name in ("incoming", "kept")] == [
        bool(incoming), bool(kept)]
    list(_steps(said, volume, outside))
    assert runs(volume)
    assert _in_place(volume) in ([right, right], [right, None])


def test_the_old_copy_of_one_that_has_come_back_is_not_in_question(volume):
    _leave(volume, kept=LEFT[1], place=True)
    volume.write(back := record("active").model_copy(update={"replaced": {}}))
    assert runs(volume) and volume.read("alpha") == back
    _leave(volume, incoming=(RUNS_,))
    said = _answer(volume)
    assert "in .migration/incoming there is" in said and "kept" not in said


def test_a_version_that_does_not_know_of_old_copies_can_read_every_record_without_one(volume):
    for state in STATES:
        volume.write(record(state, previous=record("handed_over") if state == "prepared" else None))
        assert "replaced" not in (volume.root / "records/alpha.json").read_text()


def _one_of_each(volume: Volume, name: str) -> list[str]:
    def said(make) -> str:
        shutil.rmtree(volume.histories, ignore_errors=True)
        make()
        with pytest.raises(NotHere) as told:
            gate.enter(volume, name)
        return str(told.value).replace(str(volume.histories), "/agent/histories")

    def handed_over():
        volume.write(record("handed_over", name))
        disk.write(volume.kept(name)["conversation/history.json"], b"[]")

    return [said(make) for make in (
        *(lambda state=state: volume.write(record(state, name)) for state in ("suspended", "importing", "prepared")),
        handed_over,
        lambda: disk.write(volume._record(name), json.dumps({f"{n} field " * 9: 1 for n in range(9)}).encode()),
        lambda: _leave(volume, name, place=True, incoming=LEFT[1], kept=LEFT[1], stray=("x.json",)),
        lambda: (_leave(volume, name, place=True, incoming=LEFT[1]), volume.write(record("active", name))),
        lambda: (volume.histories.mkdir(), volume.root.symlink_to("nowhere")),
    )]


def test_a_hub_gets_the_whole_answer(volume):
    """See `_detail` in miragen/daemon/spoke/agents.py for what it does to a text."""
    assert max(map(len, _one_of_each(volume, "n" * 63))) <= 900
    for said in _one_of_each(volume, "n" * 31):
        assert scrub(said) == said


@pytest.mark.parametrize("state", ["active", "handed_over"])
def test_a_conversation_that_an_older_version_began_refuses_until_somebody_has_looked(volume, state):
    volume.write(record(state))
    stray = volume.stray("alpha") / "20270101.alpha.json"
    disk.write(stray, b"[]")
    with pytest.raises(Unclear, match=f"then move it out of {volume.root}/stray/<name>. Delete nothing"):
        gate.enter(volume, "alpha")
    stray.unlink()
    if state == "handed_over":
        with pytest.raises(HandedOver):
            gate.enter(volume, "alpha")
    else:
        assert runs(volume)


def test_one_that_has_moved_away_says_where_it_is_and_what_a_copy_would_be(volume):
    volume.write(record("handed_over"))
    kept = volume.kept("alpha")["conversation/history.json"]
    disk.write(kept, b"[]")
    with pytest.raises(HandedOver) as told:
        gate.enter(volume, "alpha")
    said = str(told.value)
    assert told.value.answer["runtime_id"] == OTHER_RUNTIME
    assert said.startswith(f"instance 'alpha' has moved to runtime {OTHER_RUNTIME[:12]}..., on ")
    for part in (f"in {volume.histories} the conversation as it left is still there, as .migration/kept/<name>/history.json",
                 "Copied to <new name>.json it goes on under the new name",
                 "That is a fork, another instance with an identity of its own",
                 "There is no switch that starts 'alpha' here again", "two copies of it could run"):
        assert part in said
    shutil.copy(kept, volume.histories / "beta.json")
    assert runs(volume, "beta")
    disk.remove(kept)
    with pytest.raises(HandedOver, match="There is no copy of its conversation here"):
        gate.enter(volume, "alpha")


def test_one_that_has_moved_away_is_that_also_when_the_kept_copy_cannot_be_looked_at(volume, monkeypatch):
    volume.write(record("handed_over"))
    _cannot_look_at(monkeypatch, volume.kept("alpha")["conversation/history.json"])
    with pytest.raises(HandedOver, match="miragen cannot look into it now"):
        gate.enter(volume, "alpha")


@pytest.mark.parametrize("state", ["importing", "prepared"])
def test_one_that_has_arrived_waits_for_a_person_and_asks_nobody_to_try_again(volume, state):
    volume.write(record(state))
    with pytest.raises(Waits, match=f"or discard it .import {IMPORT[:12]}[.]") as told:
        gate.enter(volume, "alpha")
    assert told.value.answer["import_id"] == IMPORT
    assert told.value.answer["error"] == "instance_waiting" and told.value.retry_after_s is None


def test_a_move_that_nobody_ends_is_over_with_the_next_turn(volume):
    (volume.histories / "alpha.json").write_text("[]")
    volume.write(record("suspended"))
    with pytest.raises(NotHere) as told:
        gate.enter(volume, "alpha")
    assert told.value.retry_after_s == 30 and f"is being moved (migration {MOVE[:12]}...)" in str(told.value)
    assert told.value.answer["migration_id"] == MOVE
    volume.write(record("suspended", ends_in=timedelta(0)))
    with pytest.raises(NotHere, match="so it goes on here with the next turn"):
        gate.judge(volume, "alpha", volume.read("alpha"))
    gate.enter(volume, "alpha")()
    after = volume.read("alpha")
    assert (after.state, after.epoch, after.offered, after.ended) == ("active", 1, 2, [MOVE])


@pytest.mark.parametrize("code, passes", [(errno.EMFILE, True), (errno.ENOSPC, False)])
def test_what_keeps_miragen_from_ending_a_move_is_in_the_answer(volume, monkeypatch, code, passes):
    volume.write(record("suspended", ends_in=timedelta(0)))

    def full(*_args, **_more):
        raise OSError(code, os.strerror(code), "x")

    monkeypatch.setattr(disk, "write", full)
    with pytest.raises(NotHere, match=os.strerror(code)) as told:
        gate.enter(volume, "alpha")
    assert (told.value.retry_after_s is not None) == passes and _may_move(volume)


def test_a_move_that_somebody_else_is_ending_just_now_asks_to_try_again(volume, monkeypatch):
    volume.write(record("suspended", ends_in=timedelta(0)))
    real = handover.settle

    def meanwhile(*args):
        leave = volume.share("alpha")
        try:
            real(*args)
        finally:
            leave()

    monkeypatch.setattr(handover, "settle", meanwhile)
    with pytest.raises(NotHere, match="Try again later") as told:
        gate.enter(volume, "alpha")
    assert told.value.retry_after_s == 30


# ── The lock ──────────────────────────────────────────────────────────────────


def _may_move(volume: Volume, instance: str = "alpha") -> bool:
    try:
        with volume.exclusive(instance):
            return True
    except Busy:
        return False


def test_work_does_not_wait_for_work_and_a_move_waits_for_none(volume):
    first, second = gate.enter(volume, "alpha"), gate.enter(volume, "alpha")
    assert not _may_move(volume) and _may_move(volume, "beta")
    first()
    assert not _may_move(volume)
    second()
    assert _may_move(volume)
    with volume.exclusive("alpha"):
        assert not _may_move(volume) and runs(volume, "beta")
        with pytest.raises(NotHere, match="is being moved; nothing ran") as told:
            gate.enter(volume, "alpha")
        assert told.value.retry_after_s == 30 and str(volume.lock_path("alpha")) in str(told.value)
        still_open = len(os.listdir("/proc/self/fd"))
        with pytest.raises(NotHere):
            gate.enter(volume, "alpha")
        assert len(os.listdir("/proc/self/fd")) == still_open
    assert runs(volume)


def test_the_record_is_read_when_no_move_can_begin_any_more(volume, monkeypatch):
    real, seen = Volume.read, []
    monkeypatch.setattr(Volume, "read", lambda self, name: (seen.append(_may_move(self)), real(self, name))[1])
    leave = gate.enter(volume, "alpha")
    assert seen == [False]
    leave()


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.EOPNOTSUPP, errno.EROFS, errno.EMFILE])
def test_a_volume_without_locks_stops_only_moves_and_what_has_moved_before(volume, monkeypatch, code, caplog):
    caplog.set_level("INFO")
    def flock(*_):
        raise OSError(code, os.strerror(code))

    volume.write(record("active", "beta"))
    monkeypatch.setattr(fcntl, "flock", flock)
    leave = gate.enter(volume, "alpha")
    assert runs(volume)
    assert caplog.text.count("work goes on without it") == 1  # not for every turn
    with pytest.raises(Busy):  # this process knows of its own work without a lock
        volume.exclusive("alpha").__enter__()
    leave()
    with pytest.raises(CannotCarry, match="cannot be locked"):
        volume.exclusive("alpha").__enter__()
    with pytest.raises(NotHere, match="it has moved before, and now its lock cannot be taken") as told:
        gate.enter(volume, "beta")
    assert told.value.retry_after_s == (30 if code == errno.EMFILE else None)
    assert not volume_module._unlocked[volume.lock_path("beta")]


def test_a_lock_that_cannot_be_given_back_costs_the_work_nothing(volume, monkeypatch):
    real, close = fcntl.flock, os.close
    monkeypatch.setattr(fcntl, "flock", lambda fd, how: close(-1) if how == fcntl.LOCK_UN else real(fd, how))
    assert runs(volume) and _may_move(volume)
    monkeypatch.setattr(os, "close", lambda fd: (close(fd), close(-1)))
    assert runs(volume)


def _deleted_before_it_is_locked(monkeypatch, path: Path, *, times: int) -> list[Path]:
    """Somebody has the lock, deletes the file and gives the lock back, all after the next
    one has opened the file."""
    real, done = fcntl.flock, []

    def flock(fd, how):
        if not how & fcntl.LOCK_UN and len(done) < times:
            done.append(path)
            path.unlink()
        return real(fd, how)

    monkeypatch.setattr(fcntl, "flock", flock)
    return done


@pytest.mark.parametrize("first", ["work", "a step"])
@pytest.mark.parametrize("times", [2, 19])
def test_a_lock_is_one_on_the_file_that_everybody_sees(volume, monkeypatch, first, times):
    assert runs(volume)
    deleted = _deleted_before_it_is_locked(monkeypatch, volume.lock_path("alpha"), times=times)
    if first == "work":
        leave = gate.enter(volume, "alpha")
        assert not _may_move(volume)
        leave()
        assert _may_move(volume)
    else:
        with volume.exclusive("alpha"), pytest.raises(NotHere, match="is being moved"):
            gate.enter(volume, "alpha")
        assert runs(volume)
    assert len(deleted) == times


def test_where_no_lock_file_stays_there_is_no_lock(volume, monkeypatch):
    assert runs(volume)
    volume.write(record("active", "beta"))
    before = len(os.listdir("/proc/self/fd"))
    _deleted_before_it_is_locked(monkeypatch, volume.lock_path("alpha"), times=99)
    assert runs(volume) and not volume.nothing_moved()
    with pytest.raises(CannotCarry, match="cannot be locked: it is deleted again"), volume.exclusive("alpha"):
        pass
    monkeypatch.undo()
    assert runs(volume, "beta")
    _deleted_before_it_is_locked(monkeypatch, volume.lock_path("beta"), times=99)
    with pytest.raises(NotHere, match="its lock cannot be taken .it is deleted again and again.+Try again") as told:
        gate.enter(volume, "beta")
    assert told.value.code == "instance_suspended"  # 503: it can pass by itself
    assert len(os.listdir("/proc/self/fd")) == before


def test_a_lock_is_given_back_also_when_a_child_still_has_the_file_open(volume):
    leave = gate.enter(volume, "alpha")
    [fd] = [fd for fd in os.listdir("/proc/self/fd")
            if os.path.realpath(f"/proc/self/fd/{fd}") == str(volume.lock_path("alpha"))]
    copy = os.dup(int(fd))  # as after a fork
    leave()
    assert _may_move(volume)
    os.close(copy)


def test_no_move_begins_where_a_lock_does_nothing_or_there_is_no_volume(volume, monkeypatch, tmp_path):
    with pytest.raises(CannotCarry, match="there is no"):
        Volume(tmp_path / "none").exclusive("alpha").__enter__()
    monkeypatch.setattr(fcntl, "flock", lambda *_: None)
    with pytest.raises(CannotCarry, match="has no effect"):
        volume.exclusive("alpha").__enter__()
    assert runs(volume)


OTHER = """
import sys
from pathlib import Path
from miragen.migration import gate
from miragen.migration.errors import NotHere
from miragen.migration.volume import Volume
volume = Volume(Path(sys.argv[1]))
for wish in sys.stdin:
    try:
        if wish == "work\\n":
            gate.enter(volume, "alpha")
        else:
            step = volume.exclusive("alpha")
            step.__enter__()
        print("has it", flush=True)
    except Exception as exc:
        print(type(exc).__name__, flush=True)
"""
# Another process, and one with other processes, other users and the volume at another path.
APART = {"process": ([], "{}"), "container": (
    ["unshare", "--map-root-user", "--mount", "--pid", "--fork", "--kill-child", "--mount-proc", "sh", "-c",
     'mount --bind "$0" /mnt && exec "$@"', "{}"], "/mnt")}


@contextmanager
def _other(kind: str, volume: Volume):
    before, path = APART[kind]
    if before and subprocess.run([*before[:-4], "true"], check=False, capture_output=True).returncode:
        pytest.skip("no namespaces here")
    command = [*before, sys.executable, "-c", OTHER, path]
    process = subprocess.Popen([part.format(volume.histories) if part == "{}" else part for part in command],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(wish: str) -> str:
        process.stdin.write(wish + "\n")
        process.stdin.flush()
        return process.stdout.readline().strip()

    try:
        yield process, ask
    finally:
        process.kill()
        process.communicate()


@pytest.mark.parametrize("kind", APART)
def test_everybody_on_the_volume_has_the_same_lock_and_it_ends_with_its_process(volume, kind):
    lock = volume.lock_path("alpha")
    with volume.exclusive("alpha"):
        pass
    file = lock.stat().st_ino
    with _other(kind, volume) as (process, ask):
        with volume.exclusive("alpha"):
            assert ask("work") == "NotHere"
        assert ask("work") == "has it"
        assert runs(volume) and not _may_move(volume)  # work beside work, but no move
        process.kill()  # as when the machine takes the memory back
        process.wait()
        until = time.monotonic() + 10
        while not _may_move(volume):  # what it had started goes a moment later
            assert time.monotonic() < until
            time.sleep(0.01)
    with _other(kind, volume) as (_process, ask):
        leave = gate.enter(volume, "alpha")
        assert ask("move") == "Busy"
        leave()
        assert ask("move") == "has it"
        with pytest.raises(NotHere):
            gate.enter(volume, "alpha")
    assert lock.stat().st_ino == file  # never deleted: a new one would be another lock


# ── Grants ────────────────────────────────────────────────────────────────────


def test_only_what_the_right_key_signed_counts():
    there = record("handed_over").move
    grant = verified(there.grant, there.public_key, Grant)
    assert grant.names() == there.accepted.names() and grant.bundle_id == there.accepted.bundle_id
    private, public = new_key()
    changed = there.grant.model_copy(update={"payload": there.grant.payload.replace('"epoch":2', '"epoch":3')})
    receipt = sign(Receipt(**there.accepted.names(), outcome="dead"), private)
    for signed, key, kind, why in ((there.grant, public, Grant, "signed by somebody else"),
                                   (changed, there.public_key, Grant, "signed by somebody else"),
                                   (receipt, public, Grant, "not a grant"), (receipt, "0" * 64, Receipt, "signed by"),
                                   (receipt, "0" * 62, Receipt, "signed by")):
        with pytest.raises(CannotCarry, match=why):
            verified(signed, key, kind)
    assert verified(receipt, public, Receipt).outcome == "dead"


@pytest.mark.parametrize("kind, field, value", [
    (Grant, "type", "miragen/instance-receipt/v1"), (Receipt, "type", "miragen/instance-grant/v1"),
    (Receipt, "outcome", "lost"), (Signed, "payload", "x" * 4097), (Signed, "signature", "0" * 127),
    *((kind, field, value) for kind in (Grant, Receipt) for field, value in (
        ("instance", "../alpha"), ("epoch", 1), ("uid", "x"), ("migration_id", "x"), ("import_id", "x"),
        ("target_runtime_id", "x"), ("more", "x")))])
def test_a_grant_and_a_receipt_say_only_what_they_can_say(kind, field, value):
    names = record("handed_over").move.accepted.names()
    whole = {Grant: {**names, "bundle_id": "1" * 64}, Receipt: {**names, "outcome": "dead"},
             Signed: {"payload": "x", "signature": "0" * 128}}[kind]
    kind(**whole)
    with pytest.raises(ValueError, match=field):
        kind(**{**whole, field: value})
