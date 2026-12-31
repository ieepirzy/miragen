"""miragend exports an agent and imports it under another name: the copy must not run an
instance that the original may not run."""

import shutil
import tarfile
from pathlib import Path

import pytest

from miragen.daemon.core import ArchiveInvalid, InstanceMoving, LifecycleCore
from miragen.migration import disk, gate
from miragen.migration.errors import HandedOver, NotHere
from miragen.migration.volume import Volume

from ..test_daemon_agents_host import _core, _yaml
from .moves import MOVE, record


@pytest.fixture
def core(tmp_path) -> LifecycleCore:
    core = _core(tmp_path, {})
    core.create_agent("alpha", _yaml())
    _volume(core).histories.mkdir()
    return core


def _volume(core: LifecycleCore, agent: str = "alpha") -> Volume:
    return Volume(core.agents_dir / agent / "histories")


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
    "suspended": (lambda v: v.write(record("suspended", "due")), f"is being moved .migration {MOVE}"),
    "importing": (lambda v: v.write(record("importing", "due")), "activate it with the grant .* or discard it"),
    "prepared": (lambda v: v.write(record("prepared", "due")), "activate it with the grant .* or discard it"),
    "damaged": (lambda v: disk.write(v.root / "records/due.json", b"{"), "it is damaged"),
    "lost": (lambda v: _lose(v, "kept"), "the record of who may run it is gone"),
    "arrived and lost": (lambda v: _lose(v, "incoming"), "the record of who may run it is gone"),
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


@pytest.mark.parametrize("what", ["records", "kept"])
def test_the_daemon_follows_no_link_of_an_agent(core, tmp_path, what):
    disk.write(tmp_path / "elsewhere/gone.json", record("handed_over", "gone").model_dump_json().encode())
    disk.make(_volume(core).root)
    (_volume(core).root / what).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(InstanceMoving, match="cannot see what is in"):
        core.export_agent("alpha")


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
       for state in ("active", "suspended", "importing", "prepared")},
    "damaged": (lambda v: disk.write(v.root / "records/alpha.json", b"{"), "is damaged"),
    "of another": (lambda v: disk.write(
        v.root / "records/beta.json", record("handed_over").model_dump_json().encode()), "is damaged"),
    "a link": (lambda v: (disk.make(v.root / "records"),
                          (v.root / "records/alpha.json").symlink_to("../../a.json")), "is damaged"),
    "kept": (lambda v: (v.write(record("handed_over")), disk.write(v.root / "kept/alpha/history.json", b"[]")), "'kept'"),
    "something else": (lambda v: disk.write(v.root / "records/more", b""), "'more' is not the record"),
    "no directory": (lambda v: disk.write(v.root / "records", b""), "is not a directory"),
    "no directory at all": (lambda v: disk.write(v.root, b""), "is not a directory"),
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


def test_a_histories_directory_that_is_a_link_is_exported_as_before(core, tmp_path):
    volume = _volume(core)
    volume.histories.rmdir()
    (tmp_path / "elsewhere").mkdir()
    volume.histories.symlink_to(tmp_path / "elsewhere")
    gate.enter(volume, "alpha")()
    assert "agent.yaml" in core.export_agent("alpha")["included"]
    volume.write(record("handed_over"))
    with pytest.raises(NotHere):
        gate.enter(_copy(core), "alpha")
