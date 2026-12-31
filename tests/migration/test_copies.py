"""miragend exports an agent and imports it under another name: the copy must not run an
instance that the original may not run."""

import errno
import json
import os
import shutil
import signal
import stat
import tarfile
import tracemalloc
from pathlib import Path

import pytest

from miragen.daemon.agent_volume import AgentVolume
from miragen.daemon.core import UNCHECKED, ArchiveInvalid, InstanceMoving, LifecycleCore
from miragen.migration import copies, disk, gate
from miragen.migration.errors import CannotCarry, HandedOver, NotHere, Unclear
from miragen.migration.volume import Volume

from ..test_daemon_agents_host import _core, _yaml
from .moves import MOVE, record
from .test_handover import NEXT_MOVE, SECOND, Side, move


@pytest.fixture
def core(tmp_path) -> LifecycleCore:
    core = _core(tmp_path, {})
    core.create_agent("alpha", _yaml())
    _volume(core).histories.mkdir()
    return core


def _volume(core: LifecycleCore, agent: str = "alpha") -> Volume:
    return Volume(core.agents_dir / agent / "histories")


def _records(core: LifecycleCore) -> dict[str, bytes]:
    return copies.records_for_a_copy(AgentVolume(core.agents_dir / "alpha"))


def _talked(volume: Volume, instance: str, what: str = "[]") -> Path:
    path = volume.histories / f"{instance}.json"
    path.write_text(what)
    return path


def _copy(core: LifecycleCore) -> Volume:
    core.import_agent("copy", core.export_agent("alpha")["archive_path"], start=False)
    return _volume(core, "copy")


def test_an_instance_that_has_moved_away_does_not_run_in_a_copy_either(core):
    volume = _volume(core)
    there = volume.write(record("handed_over", "gone"))
    disk.write(volume.kept("gone")["conversation/history.json"], b"secret")
    volume.write(record("active", "back"))
    for instance in ("back", "never"):
        _talked(volume, instance)
        gate.enter(volume, instance)()

    result = core.export_agent("alpha")
    assert [name for name in result["included"] if ".migration" in name] == ["histories/.migration/records/gone.json"]
    assert [s["path"] for s in result["skipped"] if ".migration" in s["path"]] == ["histories/.migration"]
    core.import_agent("copy", result["archive_path"], start=False)
    copy = _volume(core, "copy")
    assert copy.read("gone") == there
    with pytest.raises(HandedOver, match="There is no copy of its conversation here"):
        gate.enter(copy, "gone")
    # The others run there as in any copy, with an identity of their own.
    for instance in ("back", "never"):
        gate.enter(copy, instance)()
        assert copy.read(instance) is None and (copy.histories / f"{instance}.json").exists()


def _lose(volume: Volume, place: str) -> None:
    disk.write(volume.root / place / "due/history.json", b"[]")


WAITS = {
    "suspended": (lambda v: v.write(record("suspended", "due")), f"is being moved .migration {MOVE[:12]}"),
    "importing": (lambda v: v.write(record("importing", "due")), "activate it with the grant .* or discard it"),
    "prepared": (lambda v: v.write(record("prepared", "due")), "activate it with the grant .* or discard it"),
    "damaged": (lambda v: disk.write(v.root / "records/due.json", b"{"), "it is damaged"),
    "lost": (lambda v: _lose(v, "kept"), "the record of who may run it is gone"),
    "arrived and lost": (lambda v: _lose(v, "incoming"), "the record of who may run it is gone"),
    "stray and lost": (lambda v: _lose(v, "stray"), "the record of who may run it is gone"),
    "stray": (lambda v: (v.write(record("handed_over", "due")), _lose(v, "stray")), "began another conversation"),
    "no name": (lambda v: disk.write(v.root / "kept/a b/x", b""), "is no instance"),
}


@pytest.mark.parametrize("state", WAITS)
def test_there_is_no_copy_while_an_instance_waits_for_something(core, state):
    make, why = WAITS[state]
    volume = _volume(core)
    volume.write(record("handed_over", "gone"))
    make(volume)
    with pytest.raises(InstanceMoving, match=why) as told:
        core.export_agent("alpha")
    assert told.value.status == 409 and ("a b" if state == "no name" else "'due'") in str(told.value)
    assert "'gone'" not in str(told.value)  # that one is no obstacle
    assert not list(core.exports_dir.glob("*"))


def test_there_is_no_copy_if_an_instance_leaves_while_it_is_made(core, monkeypatch):
    volume, add = _volume(core), tarfile.TarFile.addfile
    _talked(volume, "alpha")

    def adding(self, info, *args):
        add(self, info, *args)
        volume.write(record("handed_over"))

    monkeypatch.setattr(tarfile.TarFile, "addfile", adding)
    with pytest.raises(InstanceMoving, match="has moved while the archive was made"):
        core.export_agent("alpha")
    assert not list(core.exports_dir.glob("*"))


def test_an_archive_has_no_name_that_can_be_imported_until_it_is_checked(core, monkeypatch):
    """The process is killed when the archive is written and not looked at again."""
    volume, look = _volume(core), core._moved_away
    _talked(volume, "alpha")
    looks = []

    def looking(agent):
        looks.append(agent)
        if len(looks) == 2:
            os.kill(os.getpid(), signal.SIGKILL)
        return look(agent)

    monkeypatch.setattr(core, "_moved_away", looking)
    if not (child := os.fork()):
        try:
            core.export_agent("alpha")
        finally:
            os._exit(0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == -signal.SIGKILL
    [left] = core.exports_dir.iterdir()
    assert tarfile.is_tarfile(left)
    for name in (str(left), left.name):
        with pytest.raises(ArchiveInvalid, match="an export that did not end"):
            core.import_agent("copy", name, start=False)
    monkeypatch.undo()
    core.import_agent("copy", core.export_agent("alpha")["archive_path"], start=False)


@pytest.mark.parametrize("fails", [1, 2])
@pytest.mark.parametrize("how", [AttributeError, OSError, KeyboardInterrupt])
def test_whatever_goes_wrong_leaves_no_archive(core, monkeypatch, fails, how):
    look, looks = core._moved_away, []

    def looking(agent):
        looks.append(agent)
        if len(looks) == fails:
            raise how
        return look(agent)

    monkeypatch.setattr(core, "_moved_away", looking)
    with pytest.raises(how):
        core.export_agent("alpha")
    assert not list(core.exports_dir.iterdir())
    result = core.export_agent("alpha")
    assert [str(path) for path in core.exports_dir.iterdir()] == [result["archive_path"]]


def test_what_goes_along_is_what_was_looked_at(core, monkeypatch):
    """The instance begins to come back between two reads: then the record has a key in it."""
    volume, reads = _volume(core), []
    away = volume.write(record("handed_over"))
    judge = gate.judge

    def judging(volume, instance, record_):
        volume.write(record("importing", previous=away))
        reads.append(instance)
        return judge(volume, instance, record_)

    monkeypatch.setattr(gate, "judge", judging)
    [found] = _records(core).values()
    assert json.loads(found) == json.loads(away.model_dump_json()) and reads == ["alpha"]


@pytest.mark.parametrize("what", ["histories", ".migration", "records", "kept", "locks", "carried"])
@pytest.mark.parametrize("leads", ["to a neighbour", "to nowhere"])
def test_the_daemon_follows_no_link_of_an_agent(core, tmp_path, what, leads):
    neighbour = Volume(tmp_path / "elsewhere")
    neighbour.write(record("handed_over", "gone"))
    disk.write(neighbour.kept("gone")["conversation/history.json"], b"[]")
    volume = _volume(core)
    path = {"histories": volume.histories, ".migration": volume.root}.get(what, volume.root / what)
    shutil.rmtree(volume.histories)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to("nowhere" if leads == "to nowhere" else {
        "histories": neighbour.histories, ".migration": neighbour.root}.get(what, neighbour.root / what))
    with pytest.raises(InstanceMoving, match=f"{path} is a link") as told:
        core.export_agent("alpha")
    assert "gone" not in str(told.value) and not list(core.exports_dir.iterdir())


@pytest.mark.parametrize("what", ["histories", ".migration", "records", "the record"])
@pytest.mark.parametrize("known_there", [True, False])
def test_the_daemon_follows_no_link_that_comes_between_two_looks(core, tmp_path, monkeypatch, what, known_there):
    """At every single call that looks at something, for one that watches it. Where the link
    leads there can be another record of it, or none, as if it had never moved."""
    volume, neighbour = _volume(core), Volume(tmp_path / "elsewhere")
    own = volume.write(record("handed_over", "gone"))
    if known_there:
        neighbour.write(record("handed_over", "gone", uid="7" * 32))
    neighbour.write(record("handed_over", "theirs"))
    path, link = {"histories": (volume.histories, neighbour.histories), ".migration": (volume.root, neighbour.root),
                  "records": (volume.root / "records", neighbour.root / "records"),
                  "the record": (volume._record("gone"), neighbour._record("gone" if known_there else "theirs"))}[what]
    aside, calls, swap_at = tmp_path / "aside", 0, 0
    real = {name: getattr(os, name) for name in ("open", "listdir", "lstat")}

    def before(name):
        def call(*args, **more):
            nonlocal calls
            calls += 1
            if calls == swap_at:
                path.rename(aside)
                path.symlink_to(link)
            return real[name](*args, **more)
        return call

    for name in real:
        monkeypatch.setattr(os, name, before(name))
    refused = 0
    while calls >= swap_at:  # until it is over before the swap
        calls, swap_at = 0, swap_at + 1
        try:
            assert [json.loads(found) for found in _records(core).values()] == [json.loads(own.model_dump_json())]
        except CannotCarry as told:
            assert "theirs" not in str(told)
            refused += 1
        if aside.exists():
            path.unlink()
            aside.rename(path)
    assert refused > 3 and swap_at > 10


@pytest.mark.parametrize("who", ["the agent", "the daemon"])
def test_a_record_that_is_too_large_is_not_read_to_its_end(core, who):
    volume = _volume(core)
    disk.write(volume._record("alpha"), b"{")
    os.truncate(volume._record("alpha"), 64 << 20)
    tracemalloc.start()
    try:
        with pytest.raises((Unclear, CannotCarry), match="it is larger than 1048576 bytes"):
            volume.read("alpha") if who == "the agent" else _records(core)
        assert tracemalloc.get_traced_memory()[1] < 8 << 20
    finally:
        tracemalloc.stop()


def test_what_is_kept_in_memory_has_a_limit(core, monkeypatch):
    volume, reads = _volume(core), []
    size = len(volume.write(record("handed_over", "a0")).model_dump_json(indent=1))
    for number in range(1, 20):
        volume.write(record("handed_over", f"a{number}"))
    read = Volume.read
    monkeypatch.setattr(Volume, "read", lambda self, instance: (reads.append(instance), read(self, instance))[1])
    monkeypatch.setattr(copies, "_MOST", size * 21)
    assert len(_records(core)) == 20
    reads.clear()
    monkeypatch.setattr(copies, "_MOST", size * 3)
    with pytest.raises(InstanceMoving, match="are larger than 0 MiB together"):
        core.export_agent("alpha")
    assert len(reads) <= 4


def test_it_stops_at_a_few_that_are_in_the_way(core, monkeypatch):
    volume, reads = _volume(core), []
    for number in range(20):
        disk.write(volume.root / f"records/a{number}.json", b"{")
    read = Volume.read
    monkeypatch.setattr(Volume, "read", lambda self, instance: (reads.append(instance), read(self, instance))[1])
    with pytest.raises(InstanceMoving, match="And more$") as told:
        core.export_agent("alpha")
    assert str(told.value).count("it is damaged") == 5 and len(reads) == 6


@pytest.mark.parametrize("what", ["the record", "the directory"])
def test_when_the_agent_is_another_user_the_answer_does_not_say_to_change_the_owner(core, monkeypatch, what):
    volume = _volume(core)
    volume.write(record("handed_over", "gone"))
    closed, real = volume._record("gone"), os.open

    def opened(path, *args, **more):
        if Path(path).name == (closed if what == "the record" else closed.parent).name:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real(path, *args, **more)

    monkeypatch.setattr(os, "open", opened)
    with pytest.raises(InstanceMoving, match="finish or roll back the move and export again") as told:
        core.export_agent("alpha")
    assert "Do not change the owner" in str(told.value) and "has to belong to" not in str(told.value)
    assert str(closed.parent) in str(told.value)


def _as_another_user(monkeypatch) -> None:
    """From here on nothing opens that only its owner may read."""
    real = os.open

    def opened(path, flags, *args, **more):
        fd = real(path, flags, *args, **more)
        if not flags & (os.O_WRONLY | os.O_RDWR) and not os.fstat(fd).st_mode & stat.S_IROTH:
            os.close(fd)
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return fd

    monkeypatch.setattr(os, "open", opened)


def test_when_the_agent_is_another_user_a_conversation_that_has_arrived_is_exported_too(
        core, tmp_path, monkeypatch):
    """And one that has moved away and what it left stay out, but for the record."""
    here, elsewhere, umask = Side(core.agents_dir / "alpha"), Side(tmp_path / "elsewhere"), os.umask(0o022)
    try:
        elsewhere.talk("one")
        move(elsewhere, here)
        with monkeypatch.context() as patched:
            _as_another_user(patched)
            result = core.export_agent("alpha")
        assert {"histories/alpha.json", "histories/alpha.runs.jsonl"} <= set(result["included"])
        core.import_agent("copy", result["archive_path"], start=False)
        copy = Side(core.agents_dir / "copy")
        assert copy.runs and copy.conversation == ["one"] and copy.state is None

        move(here, elsewhere, name=NEXT_MOVE, import_id=SECOND)
        Path(result["archive_path"]).unlink()
        with monkeypatch.context() as patched:
            _as_another_user(patched)
            result = core.export_agent("alpha")
        assert [name for name in result["included"] if name.startswith("histories")] == [
            "histories/.migration/records/alpha.json"]
    finally:
        os.umask(umask)


def _archive(core: LifecycleCore, fill) -> str:
    """By hand, or by a version of miragend that packed the whole directory."""
    archive = Path(core.export_agent("alpha")["archive_path"])
    with tarfile.open(archive) as tar:
        tar.extractall(core.exports_dir / "whole", filter="data")
    fill(Volume(core.exports_dir / "whole/alpha/histories"))
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(core.exports_dir / "whole/alpha", "alpha")
    shutil.rmtree(core.exports_dir / "whole")
    return str(archive)


BAD = {
    **{state: (lambda v, state=state: v.write(record(state)), "had not moved away when it was made")
       for state in ("suspended", "importing", "prepared")},
    "damaged": (lambda v: disk.write(v.root / "records/alpha.json", b"{"), "is damaged"),
    "of another": (lambda v: disk.write(
        v.root / "records/beta.json", record("handed_over").model_dump_json().encode()), "is damaged"),
    "a link": (lambda v: (disk.make(v.root / "records"),
                          (v.root / "records/alpha.json").symlink_to("../../a.json")), "is damaged"),
    "kept": (lambda v: (v.write(record("handed_over")), disk.write(v.root / "kept/alpha/history.json", b"[]")), "'kept'"),
    "something else": (lambda v: disk.write(v.root / "records/more", b""), "'more' is not the record"),
    "no name": (lambda v: disk.write(v.root / "records/a b.json", b"{}"), "'a b.json' is not the record"),
    "no directory": (lambda v: disk.write(v.root / "records", b""), "is not a directory"),
    "no directory at all": (lambda v: disk.write(v.root, b""), "is not a directory"),
    "a link for the histories": (lambda v: (v.histories.exists() and v.histories.rmdir(),
                                            v.histories.symlink_to("nowhere")), "histories is a link"),
    "a link for a directory": (lambda v: (disk.make(v.root), (v.root / "records").symlink_to("..")),
                               "is not a directory"),
}


@pytest.mark.parametrize("what", BAD)
def test_an_archive_with_anything_else_of_a_move_is_refused(core, what):
    fill, why = BAD[what]
    archive = _archive(core, fill)
    with pytest.raises(ArchiveInvalid, match=why):
        core.import_agent("copy", archive, start=False)
    assert not (core.agents_dir / "copy").exists()


def test_an_archive_that_an_older_daemon_made_of_an_agent_that_never_moved_is_taken(core):
    archive = _archive(core, lambda v: (v.histories.mkdir(exist_ok=True), gate.enter(v, "alpha")()))
    core.import_agent("copy", archive, start=False)
    copy = _volume(core, "copy")
    assert not (copy.root / "locks").exists()
    gate.enter(copy, "alpha")()


def test_an_instance_that_ran_here_is_a_new_one_in_the_copy_from_an_older_archive_too(core):
    """An export by this version leaves the record out. The agent can be gone by now, so
    nobody could export it again."""
    def fill(volume):
        volume.write(record("active"))
        volume.write(record("handed_over", "gone"))
        _talked(volume, "alpha")

    core.import_agent("copy", _archive(core, fill), start=False)
    copy = _volume(core, "copy")
    assert copy.known() == ["gone"] and copy.read("alpha") is None
    gate.enter(copy, "alpha")()


def test_an_older_archive_of_a_volume_where_moves_are_over_is_taken(core):
    """What it has besides the records is about the original, and a copy is another runtime."""
    def fill(volume):
        volume.write(record("handed_over", "gone"))
        for path in ("runtime-id", "receipts/alpha/1.json", "carried/alpha.json", "seen/alpha/x/history.json"):
            disk.write(volume.root / path, b"{}")
        _talked(volume, "alpha")

    core.import_agent("copy", _archive(core, fill), start=False)
    copy = _volume(core, "copy")
    assert [path.name for path in copy.root.iterdir()] == ["records"] and copy.known() == ["gone"]


def test_an_archive_does_not_have_the_name_in_it_that_it_had_until_it_was_checked(core):
    archive = Path(core.export_agent("alpha")["archive_path"])
    assert UNCHECKED.encode() not in archive.read_bytes()[:200]


def test_the_agent_itself_can_have_a_link_for_its_histories(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "histories").symlink_to(tmp_path / "elsewhere")
    volume = Volume(tmp_path / "histories")
    gate.enter(volume, "alpha")()
    volume.write(record("handed_over"))
    with pytest.raises(NotHere):
        gate.enter(volume, "alpha")
