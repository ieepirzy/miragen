"""Workspace capture and restore: what travels, what never does, and a listing
that lies."""

import hashlib
import io
import json
import os
import re
import socket
import subprocess
from pathlib import Path

import pytest

from miragen.migration.errors import CannotCarry
from miragen.migration.repository import clean_config
from miragen.migration.secrets import SecretScan, is_credential_path, live_values
from miragen.migration.tree import Entry, Limits, Restore, Tree, capture

LIVE = "live-value-only-this-agent-has-42"
SCAN = SecretScan([LIVE])
# Put together here, so that this file holds nothing that looks like a key.
FAKE_KEY = "sk-ant-" + "A1b2C3d4" * 5


def git(at: Path, *args: str) -> str:
    env = {"PATH": os.environ["PATH"], "HOME": str(at), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@example.com",
           "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@example.com"}
    return subprocess.run(["git", *args], cwd=at, env=env, check=True, capture_output=True,
                          text=True).stdout


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    return root


@pytest.fixture
def repo(work):
    git(work, "init", "-q", "-b", "main")
    (work / ".gitignore").write_text("*.log\nbuild/\n")
    (work / "tracked.txt").write_text("one\n")
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "first")
    return work


def restore(captured, target: Path) -> Path:
    made = Restore(captured.tree, target)
    for sha256 in captured.tree.blobs():
        with captured.open[sha256]() as source:
            made.blob(sha256, source)
    made.finish()
    return target


def paths(captured) -> set[str]:
    return {e.path for e in captured.tree.entries if not e.path.startswith(".git/")}


def left_out(captured) -> dict[str, str]:
    return {item.path: item.reason for item in captured.left_out}


# ── What travels ─────────────────────────────────────────────────────────────


def test_uncommitted_staged_and_untracked_work_arrives(repo, tmp_path):
    (repo / "tracked.txt").write_text("one\nchanged\n")
    (repo / "staged.txt").write_text("staged\n")
    git(repo, "add", "staged.txt")
    (repo / "new dir").mkdir()
    (repo / "new dir" / "ünträcked.txt").write_text("new\n")
    (repo / "empty").mkdir()
    (repo / "run.sh").write_text("#!/bin/sh\n")
    (repo / "run.sh").chmod(0o750)
    (repo / "link").symlink_to("new dir/ünträcked.txt")
    before = git(repo, "status", "--porcelain")

    captured = capture(repo, scan=SCAN)
    copy = restore(captured, tmp_path / "copy")

    assert git(copy, "status", "--porcelain") == before
    assert git(copy, "log", "--format=%s") == "first\n"
    assert git(copy, "diff").count("+changed") == 1
    assert (copy / "run.sh").stat().st_mode & 0o777 == 0o750
    assert (copy / "link").read_text() == "new\n"
    assert (copy / "empty").is_dir()
    assert captured.findings == []


def test_the_copy_captures_as_the_same_listing(repo, tmp_path):
    (repo / "x.log").write_text("ignored")
    git(repo, "config", "credential.helper", "store")
    captured = capture(repo, scan=SCAN)
    again = capture(restore(captured, tmp_path / "copy"), scan=SCAN)
    assert again.tree == captured.tree
    assert again.left_out == []


def test_ignored_files_stay_and_are_listed(repo):
    (repo / "out.log").write_text("x")
    (repo / "build").mkdir()
    (repo / "build" / "deep.o").write_text("x")
    (repo / "kept.log").write_text("x")
    git(repo, "add", "-f", "kept.log")  # tracked, so not ignored
    captured = capture(repo, scan=SCAN)
    assert left_out(captured) | {".git/hooks": "git_hooks"} == {
        "out.log": "ignored_by_git", "build": "ignored_by_git", ".git/hooks": "git_hooks"}
    assert "kept.log" in paths(captured)


def test_a_directory_that_is_no_repository_travels_whole(work):
    (work / "a.log").write_text("x")
    (work / ".gitignore").write_text("*.log\n")
    assert paths(capture(work, scan=SCAN)) == {".gitignore", "a.log"}


def test_setuid_is_dropped(work):
    (work / "tool").write_text("x")
    (work / "tool").chmod(0o4755)
    assert capture(work, scan=SCAN).tree.entries[0].mode == 0o755


# ── Credentials ──────────────────────────────────────────────────────────────

PLANTED = [
    ".env", ".env.production", "auth.json", "sub/.credentials.json", ".netrc", ".git-credentials",
    ".npmrc", "id_ed25519", "server.pem", "sub/tls.key", ".ssh/known_hosts", ".aws/config",
    ".codex/auth.json", ".claude/.credentials.json", ".docker/config.json", ".kube/config", "AUTH.JSON",
]


@pytest.mark.parametrize("path", PLANTED)
def test_a_planted_credential_file_does_not_travel(repo, path):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(f"token={LIVE}")
    captured = capture(repo, scan=SCAN)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest not in captured.tree.blobs()
    assert path not in paths(captured)
    assert any(path == left or path.startswith(left + "/") for left, why in left_out(captured).items()
               if why == "credential_file")
    assert captured.findings == []


@pytest.mark.parametrize("path", [".env.example", "keys.py", "tokens.md", "docker/config.json"])
def test_files_with_harmless_names_travel(work, path):
    (work / path).parent.mkdir(exist_ok=True)
    (work / path).write_text("x")
    assert not is_credential_path(path)
    assert path in paths(capture(work, scan=SCAN))


def test_a_tracked_credential_file_is_a_finding_and_not_a_deletion(repo):
    (repo / ".env").write_text("PORT=1")
    git(repo, "add", "-f", ".env")
    captured = capture(repo, scan=SCAN)
    assert [(f.kind, f.where) for f in captured.findings] == [("tracked_credential_file", ".env")]
    assert ".env" in paths(captured)


@pytest.mark.parametrize(("content", "kind"), [
    (f"x {LIVE} y", "live_secret"),
    (f"key: {FAKE_KEY}", "credential_shape"),
    ("-----BEGIN " + "OPENSSH PRIVATE KEY-----", "credential_shape"),
    *((prefix + "A1b2C3d4" * 5, "credential_shape") for prefix in (
        "sk-" + "proj-", "gh" + "p_", "gh" + "o_", "gh" + "u_", "gh" + "s_", "gh" + "r_",
        "github" + "_pat_", "xox" + "b-")),
])
def test_a_secret_in_an_ordinary_file_is_found_and_never_quoted(work, content, kind):
    (work / "notes.txt").write_text(content)
    [finding] = capture(work, scan=SCAN).findings
    assert (finding.kind, finding.where) == (kind, "notes.txt")
    assert content not in finding.model_dump_json()


def test_the_same_key_in_two_places_is_one_decision(work):
    for name in ("a", "b"):
        (work / name).write_text(FAKE_KEY)
    one, two = capture(work, scan=SCAN).findings
    assert one.id == two.id and (one.where, two.where) == ("a", "b")


def test_a_secret_only_in_gits_objects_is_found(repo):
    (repo / "oops.txt").write_text(LIVE)
    git(repo, "add", "oops.txt")
    git(repo, "commit", "-q", "-m", "oops")
    git(repo, "reset", "-q", "--hard", "HEAD~1")  # no branch has it any more
    git(repo, "gc", "-q")
    [finding] = capture(repo, scan=SCAN).findings
    assert finding.kind == "live_secret"
    assert "git object" in finding.where


@pytest.mark.parametrize("before", [(1 << 20) - 10, (1 << 20) - 1, 1 << 20])
def test_a_secret_across_a_read_boundary_is_found_once(before):
    found = SCAN.stream("x", io.BytesIO(b" " * before + FAKE_KEY.encode() + b" " + LIVE.encode()))
    assert sorted(f.kind for f in found) == ["credential_shape", "live_secret"]


def test_a_private_key_without_an_end_is_found_wherever_it_starts():
    start = ("-----BEGIN " + "PRIVATE KEY-----\n").encode()
    for before in (0, (1 << 20) - 40_000, (1 << 20) - 5, 3 << 20):
        found = SCAN.stream("x", io.BytesIO(b" " * before + start + b"MII" * 20_000))
        assert {f.kind for f in found} == {"credential_shape"}


def test_which_values_of_the_environment_count_as_secret():
    environ = {"PROVIDER_API_KEY": LIVE, "DB_PASSWORD": "short", "HOME": "/home/somebody",
               "X_TOKEN": " with-newline-at-the-end\n"}
    assert live_values(environ, ["another-one-given"]) == [
        "another-one-given", LIVE, "with-newline-at-the-end"]


def test_a_key_at_the_start_of_a_line_is_found_in_a_stored_conversation():
    # JSON writes the line break as a letter, right before the key.
    text = f"the key:\n{FAKE_KEY}\n"
    for encoded in (json.dumps({"content": text}), json.dumps({"content": json.dumps([text])})):
        [finding] = SCAN.content("conversation", encoded.encode())
        assert finding.id == SCAN.content("x", FAKE_KEY.encode())[0].id


def test_a_value_that_json_escapes_is_found():
    value = 'quote"and\\slash-é'
    scan = SecretScan([value])
    for text in (r'{"a": "quote\"and\\slash-é"}', r'{"a": "quote\"and\\slash-\u00e9"}'):
        assert scan.content("x", text.encode())


# ── What stops an export ─────────────────────────────────────────────────────


@pytest.mark.parametrize("target", [
    "/etc/passwd", "../secret", "a/../../secret", "up/../secret", "up",
])
def test_a_link_that_leads_outside_stops_it(work, target):
    (work / "a").mkdir()
    (work / "up").symlink_to("..") if target.startswith("up") else None
    if target != "up":
        (work / "bad").symlink_to(target)
    with pytest.raises(CannotCarry, match="outside the workspace"):
        capture(work, scan=SCAN)


def test_links_inside_are_fine_also_broken_or_in_a_circle(work, tmp_path):
    (work / "d").mkdir()
    (work / "d" / "back").symlink_to("../d")
    (work / "gone").symlink_to("not/there")
    (work / "self").symlink_to("self")
    copy = restore(capture(work, scan=SCAN), tmp_path / "copy")
    assert os.readlink(copy / "self") == "self"
    assert os.readlink(copy / "d" / "back") == "../d"


def test_a_second_name_outside_stops_it_and_one_inside_does_not(work, tmp_path):
    (work / "a").write_text("x")
    os.link(work / "a", work / "b")
    assert paths(capture(work, scan=SCAN)) == {"a", "b"}
    (tmp_path / "outside").write_text("secret")
    os.link(tmp_path / "outside", work / "c")
    with pytest.raises(CannotCarry, match="another name outside"):
        capture(work, scan=SCAN)


def test_pipes_and_sockets_stop_it(work, monkeypatch):
    os.mkfifo(work / "pipe")
    with pytest.raises(CannotCarry, match="pipe: a socket, pipe or device"):
        capture(work, scan=SCAN)
    (work / "pipe").unlink()
    monkeypatch.chdir(work)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind("s")
        with pytest.raises(CannotCarry, match="s: a socket"):
            capture(work, scan=SCAN)


def test_limits(work):
    (work / "a").write_bytes(b"x" * 100)
    (work / "b").write_bytes(b"x" * 100)
    with pytest.raises(CannotCarry, match="b: too large"):
        capture(work, scan=SCAN, limits=Limits(bytes=150))
    with pytest.raises(CannotCarry, match="more than 1 files"):
        capture(work, scan=SCAN, limits=Limits(entries=1))
    (work / "c" / "d" / "e").mkdir(parents=True)
    with pytest.raises(CannotCarry, match="path is too long"):
        capture(work, scan=SCAN, limits=Limits(depth=2))


def test_a_name_that_is_not_utf8_stops_it(work):
    os.close(os.open(os.fsencode(work) + b"/\xff", os.O_CREAT))
    with pytest.raises(CannotCarry, match="not UTF-8"):
        capture(work, scan=SCAN)


def test_a_worktree_and_a_repository_with_borrowed_objects_stop_it(repo, tmp_path):
    git(repo, "worktree", "add", "-q", str(tmp_path / "tree"))
    with pytest.raises(CannotCarry, match="repository is elsewhere"):
        capture(tmp_path / "tree", scan=SCAN)
    with pytest.raises(CannotCarry, match="linked worktrees"):
        capture(repo, scan=SCAN)
    git(tmp_path, "clone", "-q", "--shared", str(repo), str(tmp_path / "shared"))
    with pytest.raises(CannotCarry, match="borrows objects"):
        capture(tmp_path / "shared", scan=SCAN)


# ── git settings ─────────────────────────────────────────────────────────────


def test_only_harmless_git_settings_travel(repo, tmp_path):
    marker = tmp_path / "ran"
    password = "hunter2-" + "x" * 8
    git(repo, "config", "core.fsmonitor", f"touch {marker}")
    git(repo, "config", "core.sshCommand", f"touch {marker}")
    git(repo, "config", "filter.x.clean", f"touch {marker}")
    git(repo, "config", "include.path", "/etc/gitconfig")
    git(repo, "config", "alias.st", "!sh")
    git(repo, "config", "http.extraHeader", "Authorization: x")
    git(repo, "remote", "add", "good", "https://git.example.com/a.git")
    git(repo, "remote", "add", "ssh", "git@git.example.com:a.git")
    git(repo, "remote", "add", "bad", f"https://user:{password}@git.example.com/a.git")
    git(repo, "remote", "add", "ext", f"ext::touch {marker}")
    git(repo, "config", 'branch.we"ird\\name.merge', "refs/heads/x")
    captured = capture(repo, scan=SCAN)
    copy = restore(captured, tmp_path / "copy")
    config = (copy / ".git/config").read_text()
    for gone in (password, "touch", "fsmonitor", "include", "alias", "extraHeader", "ext::"):
        assert gone.lower() not in config.lower()
    assert git(copy, "remote", "get-url", "good").strip() == "https://git.example.com/a.git"
    assert git(copy, "remote", "get-url", "ssh").strip() == "git@git.example.com:a.git"
    assert git(copy, "config", 'branch.we"ird\\name.merge').strip() == "refs/heads/x"
    assert not marker.exists()
    dropped = {path.split(": ")[1] for path, why in left_out(captured).items() if why == "git_setting"}
    assert {"core.fsmonitor", "core.sshcommand", "filter.x.clean", "include.path",
            "remote.bad.url", "remote.ext.url", "http.extraheader"} <= dropped


def test_cleaning_twice_changes_nothing():
    raw = b'[core]\n\tbare = false\n[remote "a.b"]\n\turl = https://x.example/y\n\tfetch = a\n\tfetch = b\n'
    once, dropped = clean_config(raw, "x")
    assert dropped == []
    assert clean_config(once, "x") == (once, [])
    assert re.findall(r'fetch = "(.)"', once.decode()) == ["a", "b"]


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
    [file("x"), file("x")],
    [file("a/x")],                                          # its directory is not listed
    [link("a", "b"), folder("b"), file("a/x")],             # through a link
    [file("a"), file("a/x")],
    [link("a", "/etc/passwd")], [link("a", "../x")],
    [folder("d"), link("d/up", ".."), link("out", "d/up/../x")],
    [folder("d"), link("a", "d/.."), link("b", "a/../x")],
    [folder(".git"), folder(".git/hooks"), file(".git/hooks/post-checkout")],
    [folder(".GIT")], [folder(".git"), link(".git/x", "y")], [file(".git")],
    [folder(".git"), folder(".git/objects"), folder(".git/objects/info"),
     file(".git/objects/info/alternates")],
    [folder("b"), file("b/HEAD"), folder("b/objects"), folder("b/refs")],
    [Entry(path="a", kind="file")], [Entry(path="a", kind="link", target="b", sha256=X)],
    [Entry(path="a", kind="dir", size=5)],
], ids=str)
def test_a_hostile_listing_makes_nothing(entries, tmp_path):
    with pytest.raises(CannotCarry):
        Restore(Tree(entries=entries), tmp_path / "t")
    assert not (tmp_path / "t").exists()


def test_modes_beyond_permissions_are_no_listing():
    with pytest.raises(ValueError):
        Entry(path="a", kind="file", mode=0o4755, sha256=X)


def test_a_listing_over_the_limits_is_refused(tmp_path):
    with pytest.raises(CannotCarry, match="bytes"):
        Restore(Tree(entries=[file("a", b"x" * 10)]), tmp_path / "t", Limits(bytes=9))
    with pytest.raises(CannotCarry, match="files and directories"):
        Restore(Tree(entries=[folder("a"), folder("b")]), tmp_path / "t", Limits(entries=1))


@pytest.mark.parametrize("sent", [b"y", b"xx", b""])
def test_content_that_is_not_what_was_listed_is_refused(tmp_path, sent):
    made = Restore(Tree(entries=[file("a")]), tmp_path / "t")
    with pytest.raises(CannotCarry):
        made.blob(X, io.BytesIO(sent))


def test_a_git_config_that_starts_programs_is_refused(tmp_path):
    raw = b'[core]\n\tfsmonitor = "touch /tmp/x"\n'
    made = Restore(Tree(entries=[folder(".git"), file(".git/config", raw)]), tmp_path / "t")
    with pytest.raises(CannotCarry, match="do not travel"):
        made.blob(hashlib.sha256(raw).hexdigest(), io.BytesIO(raw))


def test_a_restore_without_all_contents_is_refused(tmp_path):
    with pytest.raises(CannotCarry, match="missing"):
        Restore(Tree(entries=[file("a")]), tmp_path / "t").finish()


def test_an_existing_directory_is_never_written_into(tmp_path):
    with pytest.raises(FileExistsError):
        Restore(Tree(entries=[]), tmp_path)


def test_many_names_for_one_content(work, tmp_path):
    for number in range(3):
        (work / f"{number}").write_text("same")
    (work / "0").chmod(0o400)
    copy = restore(capture(work, scan=SCAN), tmp_path / "copy")
    assert [(copy / str(n)).read_text() for n in range(3)] == ["same"] * 3
    assert (copy / "0").stat().st_mode & 0o777 == 0o400


def test_directories_left_empty_capture_the_same_again(repo, tmp_path):
    for name in ("empty", "only-secret", "only-ignored"):
        (repo / name).mkdir()
    (repo / "only-secret" / ".env").write_text("x")
    (repo / "only-ignored" / "x.log").write_text("x")
    captured = capture(repo, scan=SCAN)
    copy = restore(captured, tmp_path / "copy")
    assert capture(copy, scan=SCAN).tree == captured.tree
