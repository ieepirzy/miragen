"""The record of an instance, its lock, and what the gate makes of them."""

import errno
import fcntl
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest

from miragen.migration import disk, gate
from miragen.migration import volume as volume_module
from miragen.migration.errors import Busy, CannotCarry, HandedOver, NotHere, Unclear
from miragen.migration.grants import Grant, Receipt, new_key, sign, verified
from miragen.migration.volume import Record, Volume

from .moves import OTHER_RUNTIME, STATES, record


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


def test_a_record_that_contradicts_itself_is_none():
    whole = record("suspended")
    for wrong in ({"state": "active"}, {"state": "handed_over"}, {"state": "prepared"}, {"move": None}):
        with pytest.raises(ValueError):
            Record(**{**dict(whole), **wrong})


def _damage(volume: Volume, how: str) -> None:
    path, whole = volume._record("alpha"), record("suspended").model_dump_json()
    path.parent.mkdir(parents=True)
    if how == "a directory":
        return path.mkdir()
    path.write_text({
        "empty": "", "half": whole[:-9], "a field of a later version": whole.replace("{", '{"held_by": "x", ', 1),
        "another format": whole.replace("ownership/v1", "ownership/v2"),
        "of another instance": whole.replace("alpha", "beta"), "no text": "\x00" * 300}[how])


@pytest.mark.parametrize("how", ["empty", "half", "a field of a later version", "another format",
                                 "of another instance", "no text", "a directory"])
def test_a_damaged_record_refuses_and_is_never_taken_for_none(volume, how):
    _damage(volume, how)
    with pytest.raises(Unclear, match=f"{volume._record('alpha')} says who may run it, and cannot be read") as told:
        gate.enter(volume, "alpha")
    assert told.value.answer["error"] == "instance_unclear" and told.value.retry_after_s is None
    assert "take it away only if no other runtime has the instance" in str(told.value)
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


def _cannot_look_at(monkeypatch, there: Path) -> None:
    real = os.lstat

    def lstat(path, **more):
        if Path(path).is_relative_to(there):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return real(path, **more)

    monkeypatch.setattr(os, "lstat", lstat)


@pytest.mark.parametrize("what", ["records/alpha.json", "stray/alpha", "kept/alpha", "incoming/alpha"])
def test_what_cannot_be_looked_at_refuses(volume, monkeypatch, what):
    assert runs(volume)
    _cannot_look_at(monkeypatch, volume.root / what)
    with pytest.raises(Unclear, match="Input/output error"):
        gate.enter(volume, "alpha")


def test_a_volume_that_nobody_can_look_into_stops_nothing(volume, monkeypatch):
    _cannot_look_at(monkeypatch, volume.histories)
    assert runs(volume)


@pytest.mark.parametrize("what", ["records", "stray", "kept", "incoming"])
def test_a_file_where_a_directory_belongs_is_not_the_same_as_nothing(volume, what):
    assert runs(volume)
    (volume.root / what).write_text("")
    with pytest.raises(Unclear, match="Not a directory"):
        gate.enter(volume, "alpha")


@pytest.mark.parametrize("make", [lambda at: None, lambda at: at.mkdir(), lambda at: at.write_text("")],
                         ids=["no volume", "empty", "not a directory"])
def test_without_a_volume_there_was_no_move(tmp_path, make):
    make(tmp_path / "histories")
    assert runs(Volume(tmp_path / "histories")) and runs(Volume(tmp_path / "no" / "histories"))
    assert not (tmp_path / "no").exists()


# ── What nobody can account for, and the way out that the answer names ────────


def test_a_conversation_without_its_record_refuses_until_it_is_put_where_it_belongs(volume):
    for place in (volume.kept, volume.incoming):
        for name, path in place("alpha").items():
            disk.write(path, name.encode())
        with pytest.raises(Unclear, match="the record of who may run it is gone") as told:
            gate.enter(volume, "alpha")
        history, target = place("alpha")["conversation/history.json"], volume.histories / "alpha.json"
        assert f"{history.parent} has its conversation" in str(told.value)
        assert f"move history.json from there to {target}" in str(told.value)
        history.rename(target)
        with pytest.raises(Unclear):
            gate.enter(volume, "alpha")
        for path in history.parent.iterdir():
            path.unlink()
        assert runs(volume) and target.read_bytes() == b"conversation/history.json"


@pytest.mark.parametrize("state", [None, "active", "handed_over"])
def test_a_conversation_that_an_older_version_began_refuses_until_somebody_has_looked(volume, state):
    if state:
        volume.write(record(state))
    stray = volume.stray("alpha") / "20270101.alpha.json"
    disk.write(stray, b"[]")
    with pytest.raises(Unclear, match=f"then take it out of {stray.parent}"):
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
    for part in (f"moved to runtime {OTHER_RUNTIME}", str(kept), f"{volume.histories}/<new name>.json",
                 "That is a fork, another instance with an identity of its own",
                 "There is no switch that starts 'alpha' here again", "two copies of it could run"):
        assert part in said
    shutil.copy(kept, volume.histories / "beta.json")
    assert runs(volume, "beta")
    disk.remove(kept)
    with pytest.raises(HandedOver, match="The copy of the conversation that was here is deleted"):
        gate.enter(volume, "alpha")


def test_a_move_that_nobody_ends_does_not_ask_for_the_turn_for_ever(volume):
    volume.write(record("suspended"))
    with pytest.raises(NotHere) as told:
        gate.enter(volume, "alpha")
    assert told.value.retry_after_s == 30 and "is being moved" in str(told.value)
    volume.write(record("suspended", ends_in=timedelta(0)))
    with pytest.raises(Unclear, match="the one that began it can"):
        gate.enter(volume, "alpha")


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
        assert told.value.retry_after_s == 30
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


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.EOPNOTSUPP, errno.EROFS])
def test_a_volume_without_locks_stops_only_moves_and_what_has_moved_before(volume, monkeypatch, code):
    def flock(*_):
        raise OSError(code, os.strerror(code))

    volume.write(record("active", "beta"))
    monkeypatch.setattr(fcntl, "flock", flock)
    leave = gate.enter(volume, "alpha")
    with pytest.raises(Busy):  # this process knows of its own work without a lock
        volume.exclusive("alpha").__enter__()
    leave()
    with pytest.raises(CannotCarry, match="cannot be locked"):
        volume.exclusive("alpha").__enter__()
    with pytest.raises(Unclear, match="it has moved before, and now its lock cannot be taken"):
        gate.enter(volume, "beta")
    assert not volume_module._unlocked[volume._lock_path("beta")]


def test_a_lock_that_cannot_be_given_back_costs_the_work_nothing(volume, monkeypatch):
    real = fcntl.flock
    monkeypatch.setattr(fcntl, "flock", lambda fd, how: os.close(-1) if how == fcntl.LOCK_UN else real(fd, how))
    assert runs(volume) and _may_move(volume)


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
    lock = volume._lock_path("alpha")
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
