"""What of a git repository travels, what git is allowed to do meanwhile, and what is
found in its history."""

import functools
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from miragen.migration import repository as r
from miragen.migration.errors import CannotCarry
from miragen.migration.repository import GitLimits, clean_config, travels
from miragen.migration.secrets import LiveValues, SecretScan
from miragen.migration.tree import Limits
from tests.migration.fakes import FAKE_KEY, LIVE, address
from tests.migration.workspace import (
    add_pack,
    capture,
    commit,
    found,
    git,
    left_out,
    loose_object,
    paths,
    private,
    repository,
    restore,
)

PASSWORD = "hunter2-" + "x" * 8


@pytest.fixture
def repo(tmp_path):
    return repository(tmp_path / "work")


# ── What travels ─────────────────────────────────────────────────────────────


def test_uncommitted_staged_and_untracked_work_arrives(repo, tmp_path):
    (repo / "tracked.txt").write_text("one\nchanged\n")
    (repo / "staged.txt").write_text("staged\n")
    git(repo, "add", "staged.txt")
    (repo / "new dir").mkdir()
    (repo / "new dir" / "ünträcked.txt").write_text("new\n")
    (repo / "link").symlink_to("new dir/ünträcked.txt")
    before = git(repo, "status", "--porcelain")

    captured = capture(repo)
    copy = restore(captured, tmp_path / "copy")

    assert git(copy, "status", "--porcelain") == before
    assert git(copy, "log", "--format=%s") == "first\n"
    assert git(copy, "diff").count("+changed") == 1
    assert (copy / "link").read_text() == "new\n"
    assert captured.findings == []


SHOWN = ("status --porcelain=v2 --branch", "log --all --oneline", "stash list", "reflog", "fsck",
         "for-each-ref", "diff", "diff --cached", "ls-files -s -v", "ls-files --others --ignored --exclude-standard")


def conflict(repo):
    git(repo, "checkout", "-q", "-b", "other")
    commit(repo, "tracked.txt", "theirs")
    git(repo, "checkout", "-q", "main")
    commit(repo, "tracked.txt", "ours")


def in_a_merge(repo):
    conflict(repo)
    git(repo, "merge", "other", ok=False)
    assert (repo / ".git/MERGE_HEAD").exists()


def in_a_rebase(repo):
    conflict(repo)
    git(repo, "rebase", "other", ok=False)
    assert (repo / ".git/rebase-merge").exists()


def in_a_cherry_pick(repo):
    conflict(repo)
    git(repo, "cherry-pick", "other", ok=False)
    assert (repo / ".git/CHERRY_PICK_HEAD").exists()


def in_a_series_of_cherry_picks(repo):
    conflict(repo)
    git(repo, "checkout", "-q", "other")
    commit(repo, "second.txt", "second")
    git(repo, "checkout", "-q", "main")
    git(repo, "cherry-pick", "other~1", "other", ok=False)


def in_a_rebase_with_patches(repo):
    conflict(repo)
    git(repo, "rebase", "--apply", "other", ok=False)


def with_no_commit_yet(repo):
    git(repo, "checkout", "-q", "--orphan", "new")


def with_a_branch_that_is_gone_at_origin(repo):
    # What `git fetch --prune` leaves when origin has another default branch now.
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/gone")


def with_a_file_that_will_be_added(repo):
    (repo / "later.txt").write_text("x")
    git(repo, "add", "-N", "later.txt")


def with_a_stash_and_a_note(repo):
    (repo / "tracked.txt").write_text("stashed")
    git(repo, "stash", "-q")
    git(repo, "tag", "-a", "v1", "-m", "t")
    git(repo, "notes", "add", "-m", "note")
    git(repo, "checkout", "-q", "--detach")


def packed(repo):
    commit(repo, "more.txt", "more")
    git(repo, "gc", "-q")
    git(repo, "commit-graph", "write", "--reachable")
    git(repo, "commit-graph", "write", "--reachable", "--split=no-merge")
    assert list((repo / ".git/objects/pack").glob("*.idx"))


def with_a_split_index_and_excludes(repo):
    git(repo, "update-index", "--split-index")
    (repo / ".git/info/exclude").write_text("*.tmp\n")
    (repo / "x.tmp").write_text("x")
    git(repo, "update-index", "--assume-unchanged", "tracked.txt")


@pytest.mark.parametrize("state", [
    in_a_merge, in_a_cherry_pick, with_a_stash_and_a_note, packed, with_a_split_index_and_excludes,
    with_no_commit_yet, with_a_branch_that_is_gone_at_origin, with_a_file_that_will_be_added,
], ids=lambda state: state.__name__)
def test_a_repository_goes_on_where_it_was(state, repo, tmp_path):
    state(repo)
    captured = capture(repo)
    copy = restore(captured, tmp_path / "copy")
    assert capture(copy).tree == captured.tree
    (repo / "x.tmp").unlink(missing_ok=True)  # ignored, so it stays behind
    for command in SHOWN:
        assert git(copy, *command.split(), ok=False) == git(repo, *command.split(), ok=False), command


def test_a_shallow_a_sha256_and_a_nested_repository_travel(repo, tmp_path):
    commit(repo, "a", "a")
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", "shallow")
    copy = restore(capture(tmp_path / "shallow"), tmp_path / "copy")
    assert git(copy, "log", "--format=%s") == "add a\n"
    (tmp_path / "long").mkdir()
    git(tmp_path / "long", "init", "-q", "--object-format=sha256")
    commit(tmp_path / "long", "a", "a")
    repository(tmp_path / "long/nested")
    (tmp_path / "long/nested/x.log").write_text("x")
    captured = capture(tmp_path / "long")
    copy = restore(captured, tmp_path / "copy2")
    assert left_out(captured)["nested/x.log"] == "ignored_by_git"
    assert git(copy, "log", "--format=%s") == "add a\n"
    assert git(copy / "nested", "status", "--porcelain") == ""


# One row of the table each, and next to it what is not one.
@pytest.mark.parametrize(("name", "other"), [
    ("HEAD", "head"), ("FETCH_HEAD", "FETCH_HEAD.lock"), ("CHERRY_PICK_HEAD", "xHEAD"),
    ("MERGE_MSG", "COMMIT_EDITMSG"), ("MERGE_MODE", "description"),
    ("index", "index.lock"), ("sharedindex." + "a" * 40, "sharedindex.a"),
    ("packed-refs", "packed-refs.new"), ("shallow", "shallow.lock"), ("config", "Config"),
    ("refs", "branches"), ("refs/heads/a/b", "refs/heads/.env"), ("refs/tags/v1", "refs/tags/v1.lock"),
    ("logs/HEAD", "logs/.x/y"), ("info", "lfs"), ("info/exclude", "info/.env"),
    ("info/attributes", "info/grafts"), ("info/sparse-checkout", "info/x/exclude"),
    ("objects/ab", "objects/abc"), ("objects/ab/" + "c" * 38, "objects/ab/" + "c" * 40),
    ("objects/ab/" + "c" * 62, "objects/ab/tmp_obj_x"), ("objects/info", "objects/linked"),
    ("objects/pack/pack-" + "a" * 40 + ".pack", "objects/pack/tmp_pack_x"),
    ("objects/pack/pack-" + "a" * 64 + ".idx", "objects/pack/pack-" + "a" * 40 + ".txt"),
    ("objects/pack", "objects/info/packs"),
])
def test_what_may_travel_inside_dot_git(name, other):
    assert travels(name)
    assert not travels(other)


def test_what_git_does_not_name_stays_and_is_listed(repo):
    planted = {".git/.git-credentials", ".git/info/.env", ".git/objects/notes.txt", ".git/objects/.env",
               ".git/objects/pack/tmp_pack_x", ".git/lfs"}
    (repo / ".git/lfs").mkdir()
    for path in planted - {".git/lfs"}:
        (repo / path).write_text(LIVE)
    (repo / "kept.log").write_text("x")
    git(repo, "add", "-f", "kept.log")  # tracked, so not ignored
    (repo / "out.log").write_text("x")
    (repo / "build").mkdir()
    (repo / "build" / "deep.o").write_text("x")
    captured = capture(repo)
    expected = {**dict.fromkeys(planted, "git_other"), ".git/hooks": "git_hooks",
                ".git/description": "git_other", ".git/COMMIT_EDITMSG": "git_other",
                "out.log": "ignored_by_git", "build": "ignored_by_git"}
    # Some versions of git also make an empty `branches`.
    assert {**left_out(captured), ".git/branches": ""} == {**expected, ".git/branches": ""}
    assert "kept.log" in paths(captured) and not planted & paths(captured)
    assert captured.findings == []


def test_a_tracked_credential_file_travels_and_is_named(repo):
    commit(repo, "sub/.env", "PORT=1")
    (repo / "sub/.env.local").write_text("x")
    captured = capture(repo)
    assert ("credential_file", "sub/.env") in found(captured)
    assert "sub/.env" in paths(captured)
    assert left_out(captured)["sub/.env.local"] == "credential_file"


# ── What stops an export ─────────────────────────────────────────────────────


def test_a_repository_with_data_elsewhere_stops_it(repo, tmp_path):
    git(repo, "worktree", "add", "-q", str(tmp_path / "tree"))
    with pytest.raises(CannotCarry, match="repository is elsewhere"):
        capture(tmp_path / "tree")
    with pytest.raises(CannotCarry, match="linked worktrees"):
        capture(repo)
    git(tmp_path, "clone", "-q", "--shared", str(repo), str(tmp_path / "shared"))
    with pytest.raises(CannotCarry, match="borrows objects"):
        capture(tmp_path / "shared")


@pytest.mark.parametrize("name", ["modules", "commondir", "gitdir", "config.worktree",
                                  "objects/info/http-alternates", "Modules"])
def test_a_repository_that_needs_something_unusual_stops_it(name):
    with pytest.raises(CannotCarry, match="not supported"):
        travels(name)


@pytest.mark.parametrize("state", [in_a_rebase, in_a_rebase_with_patches, in_a_series_of_cherry_picks],
                         ids=lambda state: state.__name__)
def test_what_could_start_a_program_when_it_goes_on_has_to_end_first(repo, state):
    # `strategy = a/x` in there runs the program git-merge-a/x.
    state(repo)
    with pytest.raises(CannotCarry, match=r"^'\.git/[a-z-]+': .* is in progress; finish or abort it first$"):
        capture(repo)


@pytest.mark.parametrize("name", ["rebase-merge", "Rebase-Merge", "REBASE-APPLY", "sequencer", "Sequencer"])
def test_it_has_to_end_whatever_the_case_of_the_letters(repo, name):
    (repo / ".git" / name).mkdir()
    with pytest.raises(CannotCarry, match="finish or abort it first"):
        capture(repo)


def test_a_pack_without_its_index_stops_it(repo):
    git(repo, "gc", "-q")
    [index] = (repo / ".git/objects/pack").glob("*.idx")
    index.unlink()
    with pytest.raises(CannotCarry, match="pack without its index"):
        capture(repo)


def test_a_hard_link_is_fine_only_for_gits_own_objects(repo, tmp_path):
    git(tmp_path, "clone", "-q", str(repo), "clone")
    assert any(path.stat().st_nlink > 1 for path in (tmp_path / "clone/.git/objects").glob("??/*"))
    capture(tmp_path / "clone")
    os.link(repo / ".git/HEAD", tmp_path / "outside")
    with pytest.raises(CannotCarry, match="another name outside"):
        capture(repo)


@pytest.mark.parametrize("path", [
    ".git/objects/ab/" + "c" * 38, ".git/objects/pack/pack-" + "a" * 40 + ".idx", ".git/index",
    ".gitignore", "deep/.gitignore", "deep/.git/HEAD", "deep/.git/commondir",
])
def test_a_pipe_does_not_make_git_wait(repo, path):
    if path.startswith("deep/"):
        repository(repo / "deep")
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).unlink(missing_ok=True)
    os.mkfifo(repo / path)
    with pytest.raises(CannotCarry, match="neither a file|a socket, pipe or device"):
        capture(repo, limits=Limits(seconds=20))


def lead(at: Path, outside: Path, how: str) -> None:
    """Makes `at` a .git that leads to `outside`."""
    at.parent.mkdir(parents=True)
    if how == "a link":
        at.symlink_to(outside)
    else:
        target = os.path.relpath(outside, at.parent) if how == "a file with a relative path" else outside
        at.write_text(f"gitdir: {target}\0more\n" if how == "a file with a zero byte" else f"gitdir: {target}\n")


@pytest.mark.parametrize("name", [".git", ".GIT"])
@pytest.mark.parametrize("how", ["a file", "a file with a relative path", "a file with a zero byte", "a link"])
@pytest.mark.parametrize("pipe", ["HEAD", "commondir"])
def test_git_is_not_led_to_a_pipe_outside(repo, tmp_path, name, how, pipe):
    outside = repository(tmp_path / "outside") / ".git"
    (outside / pipe).unlink(missing_ok=True)
    os.mkfifo(outside / pipe)
    lead(repo / "build/sub" / name, outside, how)  # git ignores build
    started = time.monotonic()
    with pytest.raises(CannotCarry, match=f"^'build/sub/{name}': a socket, pipe or device"):
        capture(repo, limits=Limits(seconds=20))
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("how", ["a file", "a link"])
def test_a_worktree_stops_it_only_where_git_does_not_ignore_it(repo, tmp_path, how):
    outside = repository(tmp_path / "outside") / ".git"
    lead(repo / "build/sub/.git", outside, how)
    (repo / "build/lost").mkdir()
    (repo / "build/lost/.git").write_text("gitdir: ../gone/away\n")
    captured = capture(repo)
    assert [item.path for item in captured.left_out if item.reason == "ignored_by_git"] == ["build"]
    assert not any(entry.path.startswith("build") for entry in captured.tree.entries)
    lead(repo / "other/sub/.git", outside, how)
    with pytest.raises(CannotCarry, match=r"^'other/sub/\.git': a worktree or submodule"):
        capture(repo)


def test_a_dot_git_file_that_is_too_large_for_git_stops_it(repo):
    (repo / "build/sub").mkdir(parents=True)
    (repo / "build/sub/.git").write_text("gitdir: x" + " " * 2_000_000)
    with pytest.raises(CannotCarry, match=r"^'build/sub/\.git': more than"):
        capture(repo)


def test_when_a_submodule_is_gone_its_repository_may_be_deleted(repo):
    (repo / ".git/modules/lib").mkdir(parents=True)
    with pytest.raises(CannotCarry, match=r"^'\.git/modules': it has submodules.* Delete this directory if"):
        capture(repo)


def test_a_link_in_dot_git_stops_it(repo, tmp_path):
    (repo / ".git/refs").rename(tmp_path / "refs")
    (repo / ".git/refs").symlink_to(tmp_path / "refs")
    with pytest.raises(CannotCarry, match="neither a file nor a directory"):
        capture(repo)


def test_a_broken_object_stops_it(repo):
    loose = next((repo / ".git/objects").glob("??/*"))
    loose.chmod(0o600)
    loose.write_bytes(loose.read_bytes()[:12])
    with pytest.raises(CannotCarry, match="object is missing or broken|cannot read its objects|are missing or broken"):
        capture(repo)


@pytest.mark.parametrize(("kind", "content"), [
    ("tree", b"no tree"), ("tree", b"40000 x"), ("commit", b"no commit")])
def test_an_object_that_is_not_what_it_says_stops_it(repo, kind, content):
    # Nothing names it, so git does not mind.
    path = loose_object(repo, kind, content)
    with pytest.raises(CannotCarry, match=f"git object {path.parent.name}{path.name} is broken"):
        capture(repo)


def forget(repo, what):
    oid = git(repo, "rev-parse", what).strip()
    (repo / ".git/objects" / oid[:2] / oid[2:]).unlink()


@pytest.mark.parametrize("named_by", ["HEAD", "a branch", "a tag in packed-refs", "a log", "the index",
                                      "a commit", "a directory", "the parent of a commit"])
def test_a_repository_that_is_not_whole_stops_it(repo, named_by):
    if named_by == "HEAD":
        (repo / ".git/HEAD").write_text("1" * 40 + "\n")
    if named_by == "a branch":
        (repo / ".git/refs/heads/other").write_text("1" * 40 + "\n")
    if named_by == "a tag in packed-refs":
        (repo / ".git/packed-refs").write_text("1" * 40 + " refs/tags/v1\n")
    if named_by == "a log":
        with (repo / ".git/logs/HEAD").open("a") as log:
            log.write(f"{'1' * 40} {git(repo, 'rev-parse', 'HEAD').strip()} a <a@example.com> 1 +0000\tx\n")
    if named_by == "the index":
        (repo / "staged").write_text("staged")
        git(repo, "add", "staged")
        forget(repo, ":staged")
    if named_by == "a commit":
        commit(repo, "sub/x", "x")
        git(repo, "rm", "-q", "--cached", "sub/x")
        forget(repo, "HEAD^{tree}")
    if named_by == "a directory":
        commit(repo, "sub/x", "x")
        git(repo, "rm", "-q", "--cached", "sub/x")
        forget(repo, "HEAD:sub/x")
    if named_by == "the parent of a commit":
        commit(repo, "x", "x")
        (repo / ".git/logs/HEAD").unlink()
        (repo / ".git/logs/refs/heads/main").unlink()
        forget(repo, "HEAD~1")
    with pytest.raises(CannotCarry, match=r"^'\.git': git objects that it needs are missing or broken"):
        capture(repo)


@pytest.mark.parametrize("does", [
    'echo "error: refs/heads/main: invalid sha1 pointer 000"', 'echo "error: something new"',
    'echo "error: refs/x: invalid sha1 pointer 000"', "echo", "true"])
def test_only_the_one_known_complaint_of_fsck_is_fine(repo, tmp_path, monkeypatch, does):
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/git"
    fake.write_text(f'#!/bin/sh\nPATH={os.environ["PATH"]}\n'
                    f'case "$*" in *fsck*) {does}; exit 2;; esac\nexec git "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    with pytest.raises(CannotCarry, match="are missing or broken"):
        capture(repo)


@pytest.mark.parametrize("end", ["kill -9 $$", "exit 3", "exit 0"])
def test_after_the_known_complaint_git_has_to_end_as_it_does_for_that_one(repo, tmp_path, monkeypatch, end):
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/gone")
    capture(repo)
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/git"
    fake.write_text(f'#!/bin/sh\nPATH={os.environ["PATH"]}\n'
                    f'case "$*" in *fsck*) git "$@"; {end};; esac\nexec git "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    with pytest.raises(CannotCarry, match="are missing or broken"):
        capture(repo)


def test_an_object_that_git_only_calls_missing_stops_it(repo):
    # git says so in the list, and then ends well.
    loose = loose_object(repo, "blob", b"x")
    loose.write_bytes(b"not compressed")
    with pytest.raises(CannotCarry, match="a git object is missing or broken"):
        capture(repo)


def test_when_git_ends_early_it_stops(repo, tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/git"
    fake.write_text(f'#!/bin/sh\nPATH={os.environ["PATH"]}\n'
                    'case "$*" in *"--batch "*) exit 3;; esac\nexec git "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    with pytest.raises(CannotCarry, match="cannot read its objects"):
        capture(repo)


def slow_git(at: Path, command: str, says: str = "") -> Path:
    """A `git` that goes on for ever at one command. Returns the file with its process id."""
    (at / "bin").mkdir()
    fake, pid = at / "bin/git", at / "pid"
    fake.write_text(f"""#!/bin/sh
PATH={os.environ["PATH"]}
case "$*" in *"{command}"*) echo $$ > "{pid}"; printf '{says}'; exec sleep 60;; esac
exec git "$@"
""")
    fake.chmod(0o755)
    return pid


def is_gone(pid: Path) -> bool:
    try:
        # A process whose parent has not looked after it yet is still in the list.
        return Path(f"/proc/{pid.read_text().strip()}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


@pytest.mark.parametrize(("command", "says"), [
    ("ls-files", ""), ("--batch-check", ""), ("fsck", ""), ("fsck", "missing blob 0123"),
    ("--batch ", "0123 tree"),  # and not that this is no object
])
def test_git_has_one_deadline_and_is_gone_after_it(repo, tmp_path, monkeypatch, command, says):
    pid = slow_git(tmp_path, command, says)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    started = time.monotonic()
    with pytest.raises(CannotCarry, match="git took too long"):
        capture(repo, limits=Limits(seconds=5))
    assert time.monotonic() - started < 40
    assert is_gone(pid)


@pytest.mark.skipif(shutil.which("setpriv") is None, reason="only Linux can")
@pytest.mark.parametrize("command", ["config", "ls-files", "--batch-check"])
def test_git_is_gone_when_this_process_is_killed(repo, tmp_path, command):
    # Waiting for a pipe, it would stay for ever.
    pid = slow_git(tmp_path, command)
    environ = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    exporting = subprocess.Popen([sys.executable, "-c", UNPACK, repo, private(repo)], env=environ)
    try:
        wait_for(lambda: pid.exists() and pid.read_text())
        assert not is_gone(pid)
    finally:
        exporting.kill()
        exporting.wait()
    wait_for(lambda: is_gone(pid))


def test_without_a_setpriv_that_can_git_runs_all_the_same(repo, tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/setpriv").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "bin/setpriv").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    assert "tracked.txt" in paths(capture(repo))


def test_with_git_ends_what_it_started(repo, tmp_path, monkeypatch):
    pid = slow_git(tmp_path, "ls-files")
    fake = tmp_path / "bin/git"
    fake.write_text(fake.read_text().replace("echo $$ >", "sleep 60 & echo $! >"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    started = time.monotonic()
    with pytest.raises(CannotCarry, match="git took too long"):
        capture(repo, limits=Limits(seconds=5))
    wait_for(lambda: is_gone(pid))
    assert time.monotonic() - started < 40  # and not after the 60 seconds


def wait_for(done, seconds=30):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_git_is_gone_when_the_search_ends_in_another_way(repo, tmp_path, monkeypatch):
    class Broken:
        def stream(self, where, source):
            raise MemoryError

    pid = slow_git(tmp_path, "--batch ", "0123 blob 5\\nhello")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    started = time.monotonic()
    with pytest.raises(MemoryError):
        r.Repository(repo / ".git", repo, "x", started + 300, GitLimits()).search(Broken())
    assert time.monotonic() - started < 40
    assert is_gone(pid)


@pytest.mark.parametrize(("limits", "why"), [
    ({"objects": 2}, "objects are too many or too large"),
    ({"unpacked_bytes": 1_000}, "objects are too many or too large"),
    ({"other_than_file_bytes": 1_500}, "objects are too many or too large"),
    ({"paths_in_history": 1}, "too many paths"),
    ({"directory_bytes": 20}, "too many directories"),
    ({"depth": 1}, "path that is too long"), ({"path_bytes": 5}, "path that is too long"),
    ({"listed": 2}, "more than 2 places"),
], ids=str)
def test_limits_for_what_git_unpacks(repo, limits, why):
    commit(repo, "big/deep/x.key", "x" * 2_000)
    for number in range(3):
        commit(repo, f"{number}.pem", str(number))
    git(repo, "commit", "-q", "--allow-empty", "-m", "subject\n\n" + "x" * 2_000)
    capture(repo)
    with pytest.raises(CannotCarry, match=why):
        capture(repo, limits=Limits(git=GitLimits(**limits)))


def test_a_limit_for_what_the_search_finds(repo):
    for number in range(3):
        commit(repo, "x.txt", f"{FAKE_KEY}{number}")
    with pytest.raises(CannotCarry, match="more than 2 places"):
        capture(repo, limits=Limits(git=GitLimits(listed=2)))


@pytest.mark.parametrize("path", ["info/exclude", "info/attributes", "packed-refs", "logs/HEAD", "FETCH_HEAD"])
def test_a_large_file_of_gits_own_stops_it(repo, path):
    limits = GitLimits(other_than_file_bytes=20_000, settings_bytes=10_000)
    (repo / ".git" / path).write_text("# " + "x" * 9_000)
    if path.startswith("info/"):
        capture(repo, limits=Limits(git=limits))
    (repo / ".git" / path).write_text("# " + "x" * (11_000 if path.startswith("info/") else 21_000))
    with pytest.raises(CannotCarry, match=f"^'.git/{path}': too large"):
        capture(repo, limits=Limits(git=limits))


@pytest.mark.parametrize("path", [".gitignore", "sub/.gitignore", "sub/commondir", "sub/.GitIgnore"])
def test_git_does_not_read_a_large_file_of_the_workspace(repo, path):
    (repo / path).parent.mkdir(exist_ok=True)
    with (repo / path).open("wb") as file:
        file.truncate(1536 << 20)  # nothing on the disk
    started = time.monotonic()
    with pytest.raises(CannotCarry, match=f"^'{path}': more than 1048576 bytes"):
        capture(repo)
    assert time.monotonic() - started < 10


def test_nor_one_that_is_only_in_the_index(repo):
    commit(repo, "sub/.gitignore", "x" * 2_000)
    commit(repo, "sub/x", "x")
    git(repo, "update-index", "--skip-worktree", "sub/.gitignore")  # as a sparse checkout does
    (repo / "sub/.gitignore").unlink()
    capture(repo)
    commit(repo, "small/.gitignore", "x" * 2_000)
    (repo / "small/.gitignore").write_text("x")  # git reads this one
    git(repo, "update-index", "--no-skip-worktree", "sub/.gitignore")
    capture(repo, limits=Limits(git=GitLimits(settings_bytes=1_000)))
    git(repo, "update-index", "--skip-worktree", "sub/.gitignore")
    with pytest.raises(CannotCarry, match="a .gitignore of 2000 bytes"):
        capture(repo, limits=Limits(git=GitLimits(settings_bytes=1_000)))


UNPACK = """
import resource, sys
from pathlib import Path
from miragen.migration.errors import CannotCarry
from miragen.migration.secrets import SecretScan
from miragen.migration.tree import capture

before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
try:
    capture(Path(sys.argv[1]), scan=SecretScan(), private=Path(sys.argv[2]))
    print("carried")
except CannotCarry as exc:
    print(exc)
print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10,
      (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) >> 10)
"""


def cost(repo: Path) -> tuple[str, int, int, float]:
    """The answer, the memory that git had and that the search took, in MiB, and seconds."""
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", UNPACK, repo, private(repo)], capture_output=True,
                          text=True, check=True)
    answer, _, memory = done.stdout.strip().rpartition("\n")
    return answer, *map(int, memory.split()), time.monotonic() - started


def test_git_does_not_unpack_a_large_file_in_memory(repo):
    # 200 KiB on the disk, 200 MiB unpacked.
    with (repo / "zeros").open("wb") as file:
        file.truncate(200 << 20)
    git(repo, "add", "zeros")
    git(repo, "commit", "-q", "-m", "zeros")
    git(repo, "gc", "-q")
    (repo / "zeros").unlink()
    answer, git_had, _, _ = cost(repo)
    assert answer == "carried" and git_had < 120


def test_a_large_file_stored_as_a_difference_is_not_put_together(repo):
    # 15 KiB that git unpacks to 1.3 GiB, in memory.
    zeros = b"\0" * (16 << 20)
    assert add_pack(repo, ("blob", zeros), ("blob", [(0, len(zeros) - 1)] * 80)) < 20_000
    answer, git_had, _, seconds = cost(repo)
    assert "stored as a difference" in answer and git_had < 120 and seconds < 20


def test_nor_is_a_small_one_whose_base_is_large(repo):
    add_pack(repo, ("blob", b"\0" * 3_000_000), ("blob", [(0, 10), b"x"]))
    capture(repo)
    with pytest.raises(CannotCarry, match="stored as a difference"):
        capture(repo, limits=Limits(git=GitLimits(delta_bytes=2_000_000)))
    # As the answer says, for the limit of this test. A text of the same history stays small.
    git(repo, "-c", "gc.pruneExpire=never", "-c", "core.bigFileThreshold=1500000", "repack", "-adkF", "-q")
    capture(repo, limits=Limits(git=GitLimits(delta_bytes=2_000_000)))


def test_large_directories_in_the_history_take_little_memory(repo):
    # 1 MiB on the disk. As objects of Python they were 400 MiB.
    lines = b"".join(b"40000 %07d\0" % number + b"\x11" * 20 for number in range((15 << 20) // 34))
    more = [("tree", [*((at, min(0xFFFFFF, len(lines) - at)) for at in range(0, len(lines), 0xFFFFFF)),
                      b"40000 z%06d\0" % number + b"\x11" * 20]) for number in range(3)]
    assert add_pack(repo, ("tree", lines), *more) < 1_200_000
    answer, _, search_took, _ = cost(repo)
    assert answer == "carried" and search_took < 150


def index_of_long_names(repo: Path, count: int) -> int:
    """Names of 4,000 characters, each stored as what is different from the one before."""
    oid = bytes.fromhex(git(repo, "rev-parse", ":tracked.txt").strip())
    entry = b"\0" * 24 + (0o100644).to_bytes(4, "big") + b"\0" * 12 + oid + b"\x0f\xff"
    prefix = "/".join(["d" * 199] * 20) + "/"
    names = [f"{number:06}".encode() + b"\0" for number in range(count)]
    body = b"DIRC" + (4).to_bytes(4, "big") + count.to_bytes(4, "big") + entry + b"\0" + prefix.encode()
    body += names[0] + b"".join(entry + b"\x06" + name for name in names[1:])
    (repo / ".git/index").write_bytes(body + hashlib.sha1(body).digest())
    return len(body)


def test_an_index_with_long_names_in_a_short_form(repo):
    assert index_of_long_names(repo, 20_000) < 1_500_000
    answer, _, search_took, _ = cost(repo)
    assert "the names of its files are too many or too long" in answer and search_took < 100


def test_git_has_little_memory(repo, monkeypatch):
    # For whatever none of the limits above is for.
    index_of_long_names(repo, 60_000)  # 240 MiB
    monkeypatch.setattr(r, "_MEMORY", 100 << 20)
    with pytest.raises(CannotCarry, match="git needs too much memory"):
        capture(repo)
    monkeypatch.setattr(r, "_MEMORY", 400 << 20)
    with pytest.raises(CannotCarry, match="too many or too long"):
        capture(repo)


@pytest.mark.parametrize("levels", [1_000, 3_000])
def test_directories_inside_each_other_end_early(repo, levels):
    # 115 KiB on the disk. With every path written out they were 1.7 GiB.
    tree, trees = hashlib.sha1(b"tree 0\0").digest(), []
    for _ in range(levels):
        body = b"40000 " + b"d" * 250 + b"\0" + tree
        tree = hashlib.sha1(b"tree %d\0" % len(body) + body).digest()
        trees.append(("tree", body))
    loose_object(repo, "tree", b"")
    add_pack(repo, *trees)
    answer, _, search_took, seconds = cost(repo)
    assert "a path that is too long" in answer and search_took < 40 and seconds < 20


def test_the_deadline_is_also_one_for_the_way_through_the_history(repo):
    trees = r._Trees(set(), 1_000)
    trees.add(b"a" * 20, "tree", b"40000 x\0" + b"b" * 20)
    late = r.Repository(repo / ".git", repo, "x", time.monotonic(), GitLimits())
    with pytest.raises(CannotCarry, match="x: its history took too long"):
        late._search_paths(trees, set(), r.Searched())


# ── Settings ─────────────────────────────────────────────────────────────────


def test_only_harmless_settings_travel(repo, tmp_path):
    marker = tmp_path / "ran"
    for name in ("core.fsmonitor", "core.sshCommand", "filter.x.clean"):
        git(repo, "config", name, f"touch {marker}")
    (tmp_path / "included").write_text("[user]\n\temail = included@example.com\n")
    git(repo, "config", "include.path", str(tmp_path / "included"))
    git(repo, "config", "alias.st", "!sh")
    git(repo, "config", "http.extraHeader", "Authorization: x")
    git(repo, "remote", "add", "good", "https://git.example.com/a.git")
    git(repo, "remote", "add", "ssh", "git@git.example.com:a.git")
    git(repo, "config", 'branch.we"ird\\na\tme.merge', "refs/heads/x")
    git(repo, "config", "user.name", 'a "b" \\ c\td\ne')
    captured = capture(repo)
    copy = restore(captured, tmp_path / "copy")
    config = (copy / ".git/config").read_text()
    for gone in ("touch", "fsmonitor", "included", "alias", "extraHeader"):
        assert gone.lower() not in config.lower()
    assert git(copy, "remote", "get-url", "good").strip() == "https://git.example.com/a.git"
    assert git(copy, "remote", "get-url", "ssh").strip() == "git@git.example.com:a.git"
    assert git(copy, "config", 'branch.we"ird\\na\tme.merge').strip() == "refs/heads/x"
    assert git(copy, "config", "user.name") == 'a "b" \\ c\td\ne\n'
    assert not marker.exists()
    dropped = {path.split(": ")[1] for path, why in left_out(captured).items() if why == "git_setting"}
    assert dropped == {"core.fsmonitor", "core.sshcommand", "filter.<...>.clean", "include.path",
                       "alias.st", "http.extraheader"}


@pytest.mark.parametrize(("name", "value"), [
    (f"url.{address(PASSWORD, 'git.example.com/.insteadOf')}", "https://git.example.com/"),
    (f"http.{address(PASSWORD, 'git.example.com/.sslVerify')}", "false"),
    (f"remote.{address(PASSWORD, 'git.example.com/b.git.fetch')}", "+refs/heads/*:refs/x/*"),
    (f"remote.someone:{PASSWORD}@git.example.com/b.git.fetch", "+refs/heads/*:refs/x/*"),
    ("branch.main.remote", address(PASSWORD, "git.example.com/a.git")),
    ("branch.main.pushRemote", address(PASSWORD, "git.example.com/a.git")),
    ("remote.a.url", address(PASSWORD, "git.example.com/a.git")),
    ("remote.a.pushurl", f"https://{PASSWORD}@git.example.com/a.git"),
    ("remote.a.url", address(PASSWORD, "git.example.com/a.git", scheme="ssh")),
    ("remote.a.url", f"someone:{PASSWORD}@git.example.com/a.git"),
    ("remote.a.url", f"https://git.example.com/a.git?private_token={PASSWORD}"),
    ("remote.a.url", f"ssh://git.example.com/a.git?private_token={PASSWORD}"),
    ("remote.a.url", f"git.example.com:a.git?private_token={PASSWORD}"),
    ("remote.a.url", f"/a.git?private_token={PASSWORD}"),
    ("branch.main.remote", f"ext::touch {PASSWORD}"), ("remote.a.url", f"ext::touch {PASSWORD}"),
    ("remote.a.url", f"helper::{PASSWORD}"), ("remote.a.url", f"helper://{PASSWORD}"),
    ("remote.a.url", f"--upload-pack={PASSWORD}"),
])
def test_no_password_travels_in_a_setting_or_in_the_list(repo, name, value):
    git(repo, "config", name, value)
    captured = capture(repo)
    [setting] = [path for path, why in left_out(captured).items() if why == "git_setting"]
    assert setting.lower().startswith(".git/config: " + name.partition(".")[0])
    assert PASSWORD not in captured.tree.model_dump_json() + str(captured.left_out)
    [config] = [e for e in captured.tree.entries if e.path == ".git/config"]
    with captured.open[config.sha256]() as file:
        assert PASSWORD not in file.read().decode()


@pytest.mark.parametrize(("name", "value"), [
    ("branch.main.remote", "origin"), ("branch.main.remote", "."), ("branch.a@b.merge", "refs/heads/x"),
    ("remote.a.url", "ssh://git@git.example.com:22/a.git"), ("remote.a.url", "/srv/a.git"),
])
def test_ordinary_settings_stay(name, value):
    head, _, key = name.rpartition(".")
    top, _, sub = head.partition(".")
    cleaned, dropped = clean_config(f'[{top} "{sub}"]\n\t{key} = {value}\n'.encode(), "x")
    assert dropped == [] and value in cleaned.decode()


def test_cleaning_twice_changes_nothing():
    raw = b'[core]\n\tbare = false\n[remote "a.b"]\n\turl = https://x.example/y\n\tfetch = a\n\tfetch = b\n'
    once, dropped = clean_config(raw, "x")
    assert dropped == []
    assert clean_config(once, "x") == (once, [])
    assert re.findall(r'fetch = "(.)"', once.decode()) == ["a", "b"]


def test_settings_that_are_not_utf8_travel_or_are_listed():
    cleaned, dropped = clean_config(b'[user]\n\tname = \xe4\n[alias "\xff"]\n\tx = y\n', "x")
    assert b"\xe4" in cleaned
    assert dropped == ["alias.<...>.x"]


def test_of_a_dropped_setting_only_the_ends_of_its_name_are_listed(repo):
    for name in (f"credential.{PASSWORD}.helper", "credential.two.helper", f"url.{PASSWORD}x.insteadOf"):
        git(repo, "config", name, "x")
    captured = capture(repo)
    assert [item.path for item in captured.left_out if item.reason == "git_setting"] == [
        ".git/config: credential.<...>.helper", ".git/config: url.<...>.insteadof"]
    assert captured.findings == []


def test_what_is_listed_of_it_is_searched_before_it_is_cut(repo):
    live = "zx9" * 30
    git(repo, "config", f"tool.{live}", "1")
    captured = capture(repo, scan=SecretScan(LiveValues({"L_TOKEN": (live,)})))
    assert found(captured) == [("L_TOKEN", ".git/config")]


@pytest.mark.parametrize(("raw", "why"), [
    ("[core]\n\tbare = true\n", "bare"), ("[core]\n\tbare\n", "bare"),
    ("[extensions]\n\tpartialClone = origin\n", "extensions.partialclone"),
    ("[extensions]\n\trefStorage = reftable\n", "extensions.refstorage"),
    ("[broken\n", "git failed"),
])
def test_a_repository_with_other_rules_stops_it(raw, why):
    with pytest.raises(CannotCarry, match=why):
        clean_config(raw.encode(), "x")


# ── What git may do meanwhile ────────────────────────────────────────────────


def test_git_starts_nothing_and_reads_no_settings_of_ours(repo, tmp_path, monkeypatch):
    marker, home = tmp_path / "ran", tmp_path / "home"
    (home / ".config/git").mkdir(parents=True)
    (home / ".config/git/ignore").write_text("*.txt\n")
    script = tmp_path / "script"
    script.write_text(f"#!/bin/sh\ntouch {marker}\nfalse\n")
    script.chmod(0o755)
    for name in ("core.fsmonitor", "core.pager", "alias.ls-files", "alias.cat-file", "filter.x.clean",
                 "diff.external", "core.alternateRefsCommand"):
        git(repo, "config", name, str(script))
    git(repo, "config", "core.worktree", str(home))
    git(repo, "config", "core.excludesFile", str(home / ".config/git/ignore"))
    git(repo, "config", "core.hooksPath", str(tmp_path / "hooks"))
    (repo / ".gitattributes").write_text("* filter=x\n")
    (repo / "new.txt").write_text("x")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_DIR", str(home))
    monkeypatch.setenv("GIT_INDEX_FILE", str(home / "index"))
    captured = capture(repo)
    assert {"new.txt", "tracked.txt"} <= paths(captured)
    assert not marker.exists()


def test_no_program_of_a_repository_somebody_prepared_runs(repo, tmp_path):
    # Each of these gets past a list of dangerous settings that are switched off.
    marker, script = tmp_path / "ran", tmp_path / "script"
    script.write_text(f"#!/bin/sh\ntouch {marker}\nfalse\n")
    script.chmod(0o755)
    inner = repository(repo / "inner")
    (repo / ".gitattributes").write_text("* filter=x diff=x\n")
    for at in (inner, repo):
        author = "a <a@example.com> 1 +0000"
        tree = git(at, "write-tree").strip()
        signed = f"tree {tree}\nauthor {author}\ncommitter {author}\ngpgsig " \
                 "-----BEGIN PGP SIGNATURE-----\n \n x\n -----END PGP SIGNATURE-----\n\nsigned\n"
        loose = loose_object(at, "commit", signed.encode())
        git(at, "reset", "-q", loose.parent.name + loose.name)
        with (at / ".git/config").open("a") as config:
            config.write(f"[gpg]\n\tprogram = {script}\n[format]\n\tpretty = %G?\n[branch]\n"
                         f"\tsort = signature\n[pretty]\n\tshort = %G?\n[log]\n\tshowSignature = true\n"
                         '[filter "a"]\n' + "\tclean = x\n" * 5_000 +
                         f'[filter "x"]\n\tclean = {script}\n\tsmudge = {script}\n'
                         f'[diff "x"]\n\ttextconv = {script}\n')
    git(inner, "config", "core.worktree", str(repo))
    uses = (("log",), ("show",), ("log", "--pretty=short"), ("branch",), ("status",), ("diff",))
    git(inner, "log")
    assert marker.exists()  # here it does run
    marker.unlink()
    captured = capture(repo)
    copy = restore(captured, tmp_path / "copy")
    assert capture(copy).tree == captured.tree
    assert not marker.exists()
    for at in (copy, copy / "inner"):
        (at / "tracked.txt").write_text("changed\n")
        for use in uses:
            assert git(at, *use)
    assert not marker.exists()


def test_more_settings_than_are_read_stop_it(repo):
    with (repo / ".git/config").open("a") as config:
        config.write("# " + "x" * (1 << 20) + "\n[core]\n\tbare = true\n")
    with pytest.raises(CannotCarry, match="bytes of settings"):
        capture(repo)


def test_settings_of_the_whole_system_do_not_count():
    # The first line says nothing on a machine that has no such settings.
    assert r._git(["config", "--list"], "x", time.monotonic() + 30) == b""
    assert r._environ()["GIT_CONFIG_NOSYSTEM"] == "1"


def test_no_git_here_uses_the_network_or_a_helper(repo):
    with pytest.raises(CannotCarry, match="git failed"):
        r._git(["ls-remote", f"file://{repo}"], "x", time.monotonic() + 30)


def test_git_reads_the_copy_that_is_carried(repo, monkeypatch):
    # Whoever writes later than the last look changes nothing any more.
    captured = capture(repo)
    loose = next((repo / ".git/objects").glob("??/*"))
    loose.chmod(0o600)
    loose.write_text(LIVE)
    for opened in captured.open.values():
        with opened() as file:
            assert LIVE.encode() not in file.read()


# ── The history ──────────────────────────────────────────────────────────────


def test_a_secret_only_in_gits_objects_is_found(repo):
    commit(repo, "oops.txt", LIVE)
    git(repo, "reset", "-q", "--hard", "HEAD~1")  # no branch has it any more
    git(repo, "gc", "-q")
    [(name, where)] = found(capture(repo))
    assert name == "X_TOKEN" and re.fullmatch(r"'\.git': git object [0-9a-f]{40}", where)


def test_a_secret_in_a_commit_message_or_after_an_object_is_found(repo):
    git(repo, "commit", "-q", "--allow-empty", "-m", f"subject\n\n{FAKE_KEY}")  # git's log has the subject
    loose = loose_object(repo, "blob", b"x")
    loose.write_bytes(loose.read_bytes() + LIVE.encode())
    names = {name for name, _ in found(capture(repo))}
    assert names == {"anthropic_key", "X_TOKEN"}


@pytest.mark.parametrize("version", ["2", "4"])
def test_a_secret_in_the_name_of_a_staged_file_that_is_gone_is_found(repo, version):
    # Version 4 leaves out what a name has in common with the one before it.
    for name in ("live-value-42-first", LIVE):
        (repo / name).write_text("x")
        git(repo, "add", name)
        (repo / name).unlink()
    git(repo, "update-index", "--index-version", version)
    assert (LIVE.encode() in (repo / ".git/index").read_bytes()) == (version == "2")
    assert found(capture(repo)).count(("X_TOKEN", ".git/index")) == 1


def test_what_is_ignored_now_and_was_committed_before_is_marked(repo):
    commit(repo, "data/dump.sql", "x")
    commit(repo, "data/kept.txt", "x")
    commit(repo, ".ssh/config", "x")
    commit(repo, ".ssh/notes.log", "x")
    commit(repo, ".ssh/notes.txt", "x")
    commit(repo, "sub/auth.json", "x")
    commit(repo, "old/deep/file", "x")
    git(repo, "rm", "-rq", "--cached", "data/dump.sql", ".ssh/notes.log", ".ssh/notes.txt",
        "sub/auth.json", "old")
    (repo / ".gitignore").write_text("*.sql\nold\n*.log\n")
    commit(repo, ".gitignore", "*.sql\nold\n*.log\n")
    (repo / "new.sql").write_text("x")
    (repo / ".ssh/new").write_text("x")
    (repo / "data/new.log").write_text("x")
    assert {item.path: item.still_in_history for item in capture(repo).left_out if ".git" not in item.path} == {
        "data/dump.sql": True, "old": True, ".ssh/notes.log": True, ".ssh/notes.txt": True,
        "sub/auth.json": True, "new.sql": False, "data/new.log": False, ".ssh/new": False}


def test_the_same_in_a_repository_inside_another(repo):
    inner = repository(repo / "inner")
    commit(inner, "auth.json", "x")
    git(inner, "rm", "-q", "--cached", "auth.json")
    commit(repo, "sub/auth.json", "x")
    git(repo, "rm", "-q", "--cached", "sub/auth.json")
    (inner / "sub").mkdir()
    (inner / "sub/auth.json").write_text("x")  # only the outer one ever had this name
    assert {item.path: item.still_in_history for item in capture(repo).left_out if ".git" not in item.path} == {
        "inner/auth.json": True, "sub/auth.json": True, "inner/sub/auth.json": False}


def test_a_directory_of_credentials_in_the_history_is_named_once(repo):
    commit(repo, ".ssh/id_rsa", "x")
    commit(repo, ".ssh/deep/id_rsa", "x")
    places = [where for name, where in found(capture(repo)) if ", in commit" in where]
    assert len(places) == 1 and places[0].startswith(".ssh, in commit")


def test_a_place_does_not_show_a_secret_that_is_part_of_it(repo):
    commit(repo, f"{LIVE}.pem", "x")
    git(repo, "rm", "-q", "--cached", f"{LIVE}.pem")
    git(repo, "commit", "-q", "-m", "gone")
    commit(repo, f"two{LIVE}.pem", "x")
    findings = found(capture(repo))
    assert ("credential_file", "two<X_TOKEN>.pem") in findings
    assert not any(LIVE in where for _, where in findings)


def test_directories_that_many_commits_share_are_looked_at_once(repo, monkeypatch):
    commit(repo, "a/b/x.pem", "x")
    looks = []
    below = r._Trees.below
    monkeypatch.setattr(r._Trees, "below", lambda self, tree: looks.append(tree) or below(self, tree))
    capture(repo)
    once = len(looks)
    for number in range(5):
        git(repo, "commit", "-q", "--allow-empty", "-m", str(number))
    looks.clear()
    capture(repo)
    assert len(looks) == once


def test_git_that_fails_stops_it(repo, tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/git"
    fake.write_text(f'#!/bin/sh\nPATH={os.environ["PATH"]}\n'
                    'case "$*" in *--others*) echo secret >&2; exit 3;; esac\nexec git "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    with pytest.raises(CannotCarry, match=r"^'\.git': git failed \(exit 3\)$"):
        capture(repo)


def test_a_credential_file_in_the_history_is_named_with_its_commit(repo):
    # The usual repair: it is ignored from now on, and still there.
    commit(repo, "sub/.env", "DB_PASS=correct-horse-battery\n")
    commit(repo, ".docker/config.json", "{}")
    commit(repo, "docker/config.json", "{}")
    commit(repo, "sub/x", "x")
    [first] = [line.split()[0] for line in git(repo, "log", "--format=%H %s").splitlines()
               if line.endswith("add sub/.env")]
    git(repo, "rm", "-q", "--cached", "sub/.env", ".docker/config.json")
    (repo / ".gitignore").write_text("*.env\n.docker\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "repaired")
    (repo / "other.env").write_text("x")
    captured = capture(repo)
    listed = {item.path: item.still_in_history for item in captured.left_out
              if item.reason == "ignored_by_git"}
    assert listed == {"sub/.env": True, ".docker": True, "other.env": False}
    places = [where for name, where in found(captured) if name == "credential_file"]
    assert [where.split(",")[0] for where in places] == [".docker/config.json", "sub/.env"]
    commits = git(repo, "log", "--format=%H").split()
    for where in places:
        assert any(commit.startswith(where.rpartition(" ")[2]) for commit in commits)
    assert first  # it is one of those


def test_a_credential_file_in_no_commit_is_named_too(repo):
    (repo / "sub").mkdir()
    (repo / "sub/.env").write_text("x")
    git(repo, "add", "-f", "sub/.env")
    git(repo, "write-tree")
    git(repo, "reset", "-q")
    [(name, where)] = found(capture(repo))
    assert (name, where) == ("credential_file", "sub/.env, in no commit, but among git's objects")


def test_a_password_in_an_address_that_was_pulled_from_is_found(repo, tmp_path):
    git(repo, "update-server-info")
    git(tmp_path, "clone", "-q", str(repo), "clone")
    commit(repo, "a", "a")
    git(repo, "update-server-info")

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(repo)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        pulled_from = address(PASSWORD, f"127.0.0.1:{server.server_port}/.git", scheme="http")
        git(tmp_path / "clone", "pull", "-q", pulled_from, "main")
    finally:
        server.shutdown()
        server.server_close()
    assert PASSWORD in (tmp_path / "clone/.git/logs/HEAD").read_text()
    places = found(capture(tmp_path / "clone"))
    assert places == [("url_credentials", ".git/logs/HEAD"),
                      ("url_credentials", ".git/logs/refs/heads/main")]


def test_a_history_made_to_be_long_ends(repo):
    # Each directory has the one below it ten times: 10 ** 9 paths.
    tree = hashlib.sha1(b"tree 0\0").digest()
    loose_object(repo, "tree", b"")
    for _ in range(9):
        body = b"".join(b"40000 %d\0" % n + tree for n in range(10))
        tree = hashlib.sha1(b"tree %d\0" % len(body) + body).digest()
        loose_object(repo, "tree", body)
    author = "a <a@example.com> 1 +0000"
    loose_object(repo, "commit", f"tree {tree.hex()}\nauthor {author}\ncommitter {author}\n\nx\n".encode())
    with pytest.raises(CannotCarry, match="too many paths"):
        capture(repo, limits=Limits(git=GitLimits(paths_in_history=50_000)))
