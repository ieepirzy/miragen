"""One state of a workspace or none: whatever changes while it is read stops the capture."""

import math
import os
from types import SimpleNamespace

import pytest

from miragen.migration import at_rest, tree
from miragen.migration.errors import CannotCarry
from miragen.migration.tree import Limits
from tests.migration.workspace import (
    capture,
    commit,
    git,
    left_out,
    paths,
    repository,
    restore,
)


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    (root / "a/deep").mkdir(parents=True)
    for name in ("a/deep/file", "a/other", "last"):
        (root / name).write_text("old")
    return root


def meanwhile(monkeypatch, act, *, after: str):
    """`act` runs once, when the file called `after` has been read."""
    todo = [act]
    done = tree._Reader._content

    def content(self, path, *args):
        done(self, path, *args)
        if path == after:
            for one in todo:
                one()
            todo.clear()

    monkeypatch.setattr(tree._Reader, "_content", content)
    return todo


def rewrite(path, text="new"):
    # In place, as long as before, and with the old time on it.
    info = path.stat()
    path.write_text(text)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))


@pytest.mark.parametrize(("act", "named"), [
    (lambda w: rewrite(w / "a/deep/file"), "'a/deep/file'"),   # read before
    (lambda w: rewrite(w / "last"), "'last'"),                 # read after
    (lambda w: (w / "a/deep/late").write_text("x"), "'a/deep/late'"),
    (lambda w: ((w / "brief").mkdir(), (w / "brief").rmdir()), r"'\.'"),
    (lambda w: ((w / "a/brief").symlink_to("x"), (w / "a/brief").unlink()), r"'\.'"),
    (lambda w: (w / "a/deep/file").unlink(), "'a/deep'"),
    (lambda w: (w / "a/deep/file").chmod(0o755), "'a/deep/file'"),
    (lambda w: (w / "a/deep").rename(w / "a/moved"), "'a/moved/file'"),
    (lambda w: (w / "a/new").mkdir(), "'a'"),
    (lambda w: (w / "z").symlink_to("last"), "'z'"),
    (lambda w: ((w / "z").write_text("old"), (w / "z").replace(w / "last")), "'last'"),
])
def test_what_changes_while_it_is_read_stops_it(work, monkeypatch, act, named):
    todo = meanwhile(monkeypatch, lambda: act(work), after="a/other")
    with pytest.raises(CannotCarry, match=f"^{named} changed while the workspace was read"):
        capture(work)
    assert not todo


def test_also_what_stays_behind(tmp_path, monkeypatch):
    # What to ignore can change, and then this is no longer what stays behind.
    repo = repository(tmp_path / "work")
    (repo / "x.log").write_text("x")
    meanwhile(monkeypatch, lambda: rewrite(repo / "x.log", "y"), after="tracked.txt")
    with pytest.raises(CannotCarry, match="'x.log' changed"):
        capture(repo)


@pytest.mark.parametrize("after", [".git/HEAD", ".git/index", ".git/refs/heads/main", "tracked.txt"])
def test_a_commit_while_git_data_is_copied_stops_it(tmp_path, monkeypatch, after):
    # The objects are copied before the branches. It arrived as a branch without its commit.
    repo = repository(tmp_path / "work")
    todo = meanwhile(monkeypatch, lambda: commit(repo, "late.txt", "late"), after=after)
    with pytest.raises(CannotCarry, match="changed while the workspace was read"):
        capture(repo)
    assert not todo
    copy = restore(capture(repo), tmp_path / "copy")
    assert git(copy, "log", "--format=%s") == "add late.txt\nfirst\n"
    git(copy, "fsck", "--strict")


def test_a_change_is_the_reason_that_is_given(tmp_path, monkeypatch):
    repo = repository(tmp_path / "work")
    oid = git(repo, "rev-parse", "HEAD").strip()
    meanwhile(monkeypatch, (repo / ".git/objects" / oid[:2] / oid[2:]).unlink, after=".git/HEAD")
    with pytest.raises(CannotCarry, match="changed while the workspace was read"):
        capture(repo)


def test_git_itself_changes_nothing(tmp_path):
    repo = repository(tmp_path / "work")
    os.utime(repo / "tracked.txt")  # git status would now write the index
    before = {path: path.lstat().st_ctime_ns for path in repo.rglob("*")}
    capture(repo)
    assert {path: path.lstat().st_ctime_ns for path in repo.rglob("*")} == before


def test_reading_starts_after_the_clock_has_moved_on(work, monkeypatch):
    # A write in the same tick as the look is not seen: then it has to be before the reading.
    order = []
    monkeypatch.setattr(at_rest.time, "sleep", lambda seconds: order.append(seconds >= 0.02))
    monkeypatch.setattr(tree._Reader, "_directory", lambda self, fd, at: order.append("read"))
    capture(work)
    assert order == [True, "read"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_a_directory_that_nobody_may_read_can_stay_behind(tmp_path):
    repo = repository(tmp_path / "work")
    (repo / "build").mkdir(mode=0)
    captured = capture(repo)
    assert "build" in left_out(captured) and "build" not in paths(captured)


def test_a_directory_that_nobody_may_read_counts_as_empty(work, monkeypatch):
    scandir = os.scandir

    def scan(path):
        if path.endswith("deep"):
            raise PermissionError
        return scandir(path)

    monkeypatch.setattr(at_rest.os, "scandir", scan)
    looked = []
    state = at_rest.AtRest(work, most=10, deadline=math.inf, look=lambda path, info: looked.append(path))
    assert sorted(looked) == ["a", "a/deep", "a/other", "last"]
    state.check()


@pytest.mark.parametrize("field", ["st_mode", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"])
def test_each_of_these_is_compared(work, monkeypatch, field):
    # Not every file system keeps all of them right.
    state = at_rest.AtRest(work, most=10, deadline=math.inf, look=lambda path, info: None)
    state.check()
    lstat = os.lstat

    def changed(path):
        info = lstat(path)
        values = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
        return SimpleNamespace(**{**values, field: values[field] + path.endswith("last")})

    monkeypatch.setattr(at_rest.os, "lstat", changed)
    with pytest.raises(CannotCarry, match="'last' changed"):
        state.check()


def test_the_way_through_the_workspace_has_limits(work):
    with pytest.raises(CannotCarry, match="more than 4 files and directories, with those that stay behind"):
        capture(work, limits=Limits(seen=4))
    capture(work, limits=Limits(seen=5))
    with pytest.raises(CannotCarry, match="looking at every file took too long"):
        capture(work, limits=Limits(seconds=0))


@pytest.mark.parametrize(("after", "then"), [("a/other", "last"), (".git/HEAD", ".git/config")])
def test_reading_one_large_file_has_the_same_deadline(work, monkeypatch, after, then):
    git(work, "init", "-q")
    git(work, "add", ".")
    clock = [0.0]
    monkeypatch.setattr(tree.time, "monotonic", lambda: clock[0])
    meanwhile(monkeypatch, lambda: clock.append(clock.pop() + 700), after=after)
    with pytest.raises(CannotCarry, match=f"reading '{then}' took too long"):
        capture(work)
