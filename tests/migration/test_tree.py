"""A directory as a listing and back: what travels, what stops it, and a listing
that lies."""

import hashlib
import io
import os
import socket
import time

import pytest

from miragen.migration import tree
from miragen.migration.errors import CannotCarry
from miragen.migration.secrets import LiveValues, SecretScan
from miragen.migration.tree import Entry, Limits, Restore, Tree, check
from tests.migration.fakes import FAKE_KEY, LIVE
from tests.migration.workspace import (
    SCAN,
    capture,
    found,
    left_out,
    paths,
    repository,
    restore,
)


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    return root


# ── What travels ─────────────────────────────────────────────────────────────


def test_a_directory_that_is_no_repository_travels_whole(work, tmp_path):
    (work / "a.log").write_text("x")
    (work / ".gitignore").write_text("*.log\n")
    (work / "empty").mkdir()
    (work / "run.sh").write_text("#!/bin/sh\n")
    (work / "run.sh").chmod(0o750)
    captured = capture(work)
    assert paths(captured) == {".gitignore", "a.log", "empty", "run.sh"}
    copy = restore(captured, tmp_path / "copy")
    assert (copy / "run.sh").stat().st_mode & 0o777 == 0o750
    assert (copy / "empty").is_dir()


def test_setuid_is_dropped(work):
    (work / "tool").write_text("x")
    (work / "tool").chmod(0o4755)
    assert capture(work).tree.entries[0].mode == 0o755


def test_a_credential_file_stays_behind_and_is_listed(work):
    for name in (".env", "sub/auth.json", ".ssh/known_hosts", "notes.txt"):
        (work / name).parent.mkdir(exist_ok=True)
        (work / name).write_text("x")
    captured = capture(work)
    assert paths(captured) == {"sub", "notes.txt"}
    assert left_out(captured) == dict.fromkeys((".env", "sub/auth.json", ".ssh"), "credential_file")


def test_content_names_and_links_are_searched(work):
    (work / "a.txt").write_text(f"x {LIVE}")
    (work / "b.txt").write_text(FAKE_KEY)
    assert found(capture(work)) == [("X_TOKEN", "a.txt"), ("anthropic_key", "b.txt")]
    (work / "a.txt").rename(work / LIVE)
    (work / "b.txt").unlink()
    (work / "link").symlink_to(FAKE_KEY)
    assert ("X_TOKEN", "the names in the workspace") in found(capture(work))
    assert ("anthropic_key", "the names in the workspace") in found(capture(work))
    # Also of what stays behind: the list of that travels.
    (work / LIVE).rename(work / f"{LIVE}.pem")
    assert ("X_TOKEN", "the names in the workspace") in found(capture(work))


def test_many_names_for_one_content(work, tmp_path):
    for number in range(3):
        (work / f"{number}").write_text("same")
    (work / "0").chmod(0o400)
    copy = restore(capture(work), tmp_path / "copy")
    assert [(copy / str(n)).read_text() for n in range(3)] == ["same"] * 3
    assert (copy / "0").stat().st_mode & 0o777 == 0o400


# ── What stops an export ─────────────────────────────────────────────────────


@pytest.mark.parametrize("target", [
    "/etc/passwd", "../secret", "a/../../secret", "up/../secret", "up", "gone/../../secret",
])
def test_a_link_that_leads_outside_stops_it(work, target):
    (work / "a").mkdir()
    (work / "up").symlink_to("..") if target.startswith("up") else None
    if target != "up":
        (work / "bad").symlink_to(target)
    with pytest.raises(CannotCarry, match="outside the workspace"):
        capture(work)


def test_links_inside_are_fine_also_broken_or_in_a_circle(work, tmp_path):
    (work / "d").mkdir()
    (work / "d" / "back").symlink_to("../d")
    (work / "through").symlink_to("d/back/back/../d/x")
    (work / "gone").symlink_to("not/there")
    (work / "self").symlink_to("self")
    copy = restore(capture(work), tmp_path / "copy")
    assert os.readlink(copy / "self") == "self"
    assert os.readlink(copy / "d" / "back") == "../d"


def test_a_second_name_outside_stops_it_and_one_inside_does_not(work, tmp_path):
    (work / "a").write_text("x")
    os.link(work / "a", work / "b")
    assert paths(capture(work)) == {"a", "b"}
    (tmp_path / "outside").write_text("secret")
    os.link(tmp_path / "outside", work / "c")
    with pytest.raises(CannotCarry, match="another name outside"):
        capture(work)


def test_pipes_and_sockets_stop_it(work, monkeypatch):
    os.mkfifo(work / "pipe")
    with pytest.raises(CannotCarry, match="'pipe': a socket, pipe or device"):
        capture(work)
    (work / "pipe").unlink()
    monkeypatch.chdir(work)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind("s")
        with pytest.raises(CannotCarry, match="'s': a socket"):
            capture(work)


def test_limits(work):
    (work / "a").write_bytes(b"x" * 100)
    (work / "b").write_bytes(b"x" * 100)
    with pytest.raises(CannotCarry, match="'b': too large"):
        capture(work, limits=Limits(bytes=150))
    with pytest.raises(CannotCarry, match="more than 1 files"):
        capture(work, limits=Limits(entries=1))
    (work / "c" / "d" / "e").mkdir(parents=True)
    with pytest.raises(CannotCarry, match="path is too long"):
        capture(work, limits=Limits(depth=2))


def test_reading_ends_at_a_limit_and_not_after_everything(work):
    # What comes after the limit would be refused for another reason.
    (work / "a/b/c").mkdir(parents=True)
    os.mkfifo(work / "a/b/c/pipe")
    with pytest.raises(CannotCarry, match="more than 2 files"):
        capture(work, limits=Limits(entries=2))
    with pytest.raises(CannotCarry, match="path is too long"):
        capture(work, limits=Limits(depth=2))


def test_the_list_of_what_stays_behind_has_a_limit(work):
    for number in range(3):
        (work / f"{number}.pem").write_text("x")
    with pytest.raises(CannotCarry, match="more than 2 files stay behind"):
        capture(work, limits=Limits(entries=2))


def test_what_is_not_utf8_stops_it(work):
    os.symlink(b"\xff", os.fsencode(work / "link"))
    with pytest.raises(CannotCarry, match="not UTF-8"):
        capture(work)
    (work / "link").unlink()
    os.close(os.open(os.fsencode(work) + b"/\xff", os.O_CREAT))
    with pytest.raises(CannotCarry, match="not UTF-8"):
        capture(work)


def test_a_message_does_not_show_a_file_name_that_is_a_secret(work):
    os.mkfifo(work / f"{'x' * 45}{LIVE}")  # a message has room for 60 characters
    beside = SecretScan(LiveValues(beside={"X_KEYS: 'a'": (LIVE,)}))
    for scan, name in ((SCAN, "<X_TOKEN>'"), (beside, "<X_KEYS: 'a'>\"")):
        with pytest.raises(CannotCarry, match=f"{name}: a file has this in its name. The export stopped "
                                              "for another reason, which is shown once that is gone: "):
            capture(work, scan=scan)
    (work / f"{'x' * 45}{LIVE}").rename(work / "pipe")
    with pytest.raises(CannotCarry, match="'pipe'"):
        capture(work)


def test_what_changes_kind_while_it_is_read_is_refused(work, tmp_path):
    # What a process that is still running can do between two looks.
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "file").write_text("secret")
    (work / "link").symlink_to(tmp_path / "outside" / "file")
    (work / "folder").symlink_to(tmp_path / "outside")
    os.mkfifo(work / "pipe")
    reader = tree._Reader(work, None, work, Limits())
    with tree._directory(work, ()) as fd:
        with pytest.raises(CannotCarry, match="cannot be opened"):
            reader._file(fd, "link", ("link",))
        with pytest.raises(CannotCarry, match="changed while it was read"):
            reader._file(fd, "pipe", ("pipe",))
    for parts in (("folder", "file"), ("link",)):
        with pytest.raises(CannotCarry, match="cannot be opened"):
            tree._reopen(work, parts)


# ── A listing that lies ──────────────────────────────────────────────────────

X = hashlib.sha256(b"x").hexdigest()


def file(path: str, data: bytes = b"x", **kw) -> Entry:
    return Entry(path=path, kind="file", mode=0o644, size=len(data),
                 sha256=hashlib.sha256(data).hexdigest(), **kw)


def folder(path: str) -> Entry:
    return Entry(path=path, kind="dir", mode=0o755)


def link(path: str, target: str) -> Entry:
    return Entry(path=path, kind="link", target=target)


@pytest.mark.parametrize("entries", [
    [file("../x")], [file("/x")], [file("a/../../x")], [file("")], [file("a//b")], [file("./a")],
    [file("a\0b")], [folder("..")], [folder("a"), folder("a/.."), file("a/../x")],
    [file("x"), file("x")], [file("a\udcff")], [file("a" * 256)],
    [file("a/x")],                                          # its directory is not listed
    [link("a", "b"), folder("b"), file("a/x")],             # through a link
    [file("a"), file("a/x")],
    [link("a", "/etc/passwd")], [link("a", "../x")], [link("a", "a" * 4096)], [link("a", "b\0")],
    [folder("d"), link("d/up", ".."), link("out", "d/up/../x")],
    [folder("d"), link("a", "d/.."), link("b", "a/../x")],
    [folder("d"), folder("d/e"), link("d/e/up", "../.."), link("out", "d/e/UP/../x")],
    [folder(".git"), folder(".git/hooks"), file(".git/hooks/post-checkout")],
    [folder(".git"), folder(".git/Hooks")], [folder(".git"), file(".git/Config")],
    [folder(".git"), folder(".git/Modules")], [folder(".git"), link(".git/refs", "y")], [file(".git")],
    [folder(".git"), folder(".git/objects"), folder(".git/objects/info"),
     file(".git/objects/info/Alternates")],
    [folder(".git"), folder(".git/refs"), file(".git/refs/A"), file(".git/refs/a")],
    [folder(".GIT")], [folder(".g\u200cit")], [folder("git~1")], [folder(".git ")], [folder(".git.")],
    [folder(".git::$INDEX_ALLOCATION")],
    [folder(".git"), folder(".git/rebase-merge")], [folder(".git"), folder(".git/REBASE-APPLY")],
    [folder(".git"), folder(".git/sequencer"), file(".git/sequencer/opts")],
    [folder(".git"), file(".git/config").model_copy(update={"size": (1 << 20) + 1})],
    [folder(".git"), file(".git/index").model_copy(update={"size": (16 << 20) + 1})],
    [folder("b"), file("b/HEAD"), folder("b/objects"), folder("b/refs")],
    [file("HEAD"), folder("objects"), folder("refs")],
    [folder("b"), file("b/HEAD"), file("b/commondir")], [folder("b"), file("b/head"), file("b/CommonDir")],
    [Entry(path="a", kind="file")], [Entry(path="a", kind="link", target="b", sha256=X)],
    [Entry(path="a", kind="dir", size=5)], [Entry(path="a", kind="link", target="b", mode=5)],
], ids=str)
def test_a_hostile_listing_makes_nothing(entries, tmp_path):
    with pytest.raises(CannotCarry):
        Restore(Tree(entries=entries), tmp_path / "t")
    assert not (tmp_path / "t").exists()


@pytest.mark.parametrize("names", [("A", "a"), ("é", "e\u0301"), ("Straße", "STRASSE")])
def test_names_that_the_target_takes_for_one_are_refused_there(names, tmp_path, monkeypatch):
    listing = Tree(entries=[file(name) for name in names])
    Restore(listing, tmp_path / "here")  # this one tells them apart
    monkeypatch.setattr(tree, "_ignores_case", lambda directory: True)
    with pytest.raises(CannotCarry, match="only in case or accents"):
        Restore(listing, tmp_path / "there")


def test_whether_a_file_system_ignores_case(tmp_path, monkeypatch):
    assert not tree._ignores_case(tmp_path)
    assert list(tmp_path.iterdir()) == []
    exists = type(tmp_path).exists
    monkeypatch.setattr(type(tmp_path), "exists", lambda path: exists(path.with_name("Case")))
    assert tree._ignores_case(tmp_path)


def test_modes_beyond_permissions_are_no_listing():
    with pytest.raises(ValueError, match="mode"):
        Entry(path="a", kind="file", mode=0o4755, sha256=X)


def test_a_listing_over_the_limits_is_refused(tmp_path):
    with pytest.raises(CannotCarry, match="bytes"):
        Restore(Tree(entries=[file("a", b"x" * 10)]), tmp_path / "t", Limits(bytes=9))
    with pytest.raises(CannotCarry, match="files and directories"):
        Restore(Tree(entries=[folder("a"), folder("b")]), tmp_path / "t", Limits(entries=1))


def test_links_that_take_long_to_follow_are_refused():
    entries = [link("0", "a/" * 2_000)]
    entries += [link(f"{number:05}", "a/" * 800 + "../" * 800 + f"{number - 1:05}")
                for number in range(1, 20_000)]
    started = time.monotonic()
    with pytest.raises(CannotCarry, match="too often"):
        check(entries)
    check(entries[:30])
    assert time.monotonic() - started < 60


@pytest.mark.parametrize("sent", [b"y", b"xx", b""])
def test_content_that_is_not_what_was_listed_is_refused(tmp_path, sent):
    made = Restore(Tree(entries=[file("a")]), tmp_path / "t")
    with pytest.raises(CannotCarry):
        made.blob(X, io.BytesIO(sent))


CONFIG = b'[core]\n\tfsmonitor = "touch /tmp/x"\n'


@pytest.mark.parametrize("twin", ["", "a", "z"])  # the same content under another name, also first
def test_a_git_config_that_starts_programs_is_refused(twin, tmp_path):
    entries = [folder(".git"), file(".git/config", CONFIG)] + ([file(twin, CONFIG)] if twin == "z" else [])
    made = Restore(Tree(entries=([file(twin, CONFIG)] if twin == "a" else []) + entries), tmp_path / "t")
    with pytest.raises(CannotCarry, match="do not travel"):
        made.blob(hashlib.sha256(CONFIG).hexdigest(), io.BytesIO(CONFIG))


def test_a_file_that_only_looks_like_a_git_config_may_say_anything(tmp_path):
    made = Restore(Tree(entries=[file("config", CONFIG)]), tmp_path / "t")
    made.blob(hashlib.sha256(CONFIG).hexdigest(), io.BytesIO(CONFIG))
    made.finish()


def test_a_restore_without_all_contents_is_refused(tmp_path):
    with pytest.raises(CannotCarry, match="missing"):
        Restore(Tree(entries=[file("a")]), tmp_path / "t").finish()


def test_an_existing_directory_is_never_written_into(tmp_path):
    with pytest.raises(FileExistsError):
        Restore(Tree(entries=[]), tmp_path)


def test_the_copy_captures_as_the_same_listing(tmp_path):
    repo = repository(tmp_path / "work")
    for name in ("empty", "only-secret", "only-ignored"):
        (repo / name).mkdir()
    (repo / "only-secret" / ".env").write_text("x")
    (repo / "only-ignored" / "x.log").write_text("x")
    captured = capture(repo)
    again = capture(restore(captured, tmp_path / "copy"))
    assert again.tree == captured.tree
    assert again.left_out == []
