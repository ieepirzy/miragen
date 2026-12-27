"""What of a git repository travels, what git is allowed to do meanwhile, and what is
found in its history."""

import functools
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
import zlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from miragen.migration import repository as r
from miragen.migration.errors import CannotCarry
from miragen.migration.repository import GitLimits, clean_config, travels
from miragen.migration.tree import Limits
from tests.migration.fakes import FAKE_KEY, LIVE, address
from tests.migration.workspace import (
    capture,
    commit,
    found,
    git,
    left_out,
    paths,
    private,
    repository,
    restore,
)

PASSWORD = "hunter2-" + "x" * 8


@pytest.fixture
def repo(tmp_path):
    return repository(tmp_path / "work")


def loose_object(repo: Path, kind: str, content: bytes) -> Path:
    whole = f"{kind} {len(content)}\0".encode() + content
    name = hashlib.sha1(whole).hexdigest()
    path = repo / ".git/objects" / name[:2] / name[2:]
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(zlib.compress(whole))
    return path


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


@pytest.mark.parametrize("state", [in_a_merge, in_a_rebase, in_a_cherry_pick, with_a_stash_and_a_note,
                                   packed, with_a_split_index_and_excludes], ids=lambda s: s.__name__)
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
    ("rebase-merge/done", "rebase-merge/a/b"), ("rebase-apply/0001", "rebase-other"),
    ("sequencer/todo", "sequencer/.x"),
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


def test_a_pack_without_its_index_stops_it(repo):
    git(repo, "gc", "-q")
    [index] = (repo / ".git/objects/pack").glob("*.idx")
    index.unlink()
    with pytest.raises(CannotCarry, match="pack without its index"):
        capture(repo)


def test_a_rebase_that_would_run_commands_stops_it(repo):
    commit(repo, "b", "b")
    git(repo, "rebase", "-q", "-i", "--exec", "false", "HEAD~1", ok=False)
    todo = repo / ".git/rebase-merge/git-rebase-todo"
    for line in ("exec touch /tmp/x", "x touch /tmp/x"):
        todo.write_text(f"pick 1234567 one\n{line}\n")
        with pytest.raises(CannotCarry, match="finish or abort the rebase first"):
            capture(repo)
    todo.write_text("pick 1234567 exec x\n")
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
    started = time.monotonic()
    with pytest.raises(CannotCarry, match="neither a file|a socket, pipe or device"):
        capture(repo)
    assert time.monotonic() - started < 30


def test_a_link_in_dot_git_stops_it(repo, tmp_path):
    (repo / ".git/refs").rename(tmp_path / "refs")
    (repo / ".git/refs").symlink_to(tmp_path / "refs")
    with pytest.raises(CannotCarry, match="neither a file nor a directory"):
        capture(repo)


def test_a_broken_object_stops_it(repo):
    loose = next((repo / ".git/objects").glob("??/*"))
    loose.chmod(0o600)
    loose.write_bytes(loose.read_bytes()[:12])
    with pytest.raises(CannotCarry, match="object is missing or broken|cannot read its objects"):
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
        os.kill(int(pid.read_text()), 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.parametrize(("command", "says"), [
    ("ls-files", ""), ("--batch-check", ""),
    ("--batch ", "0123 tree"),  # and not that this is no object
])
def test_git_has_one_deadline_and_is_gone_after_it(repo, tmp_path, monkeypatch, command, says):
    pid = slow_git(tmp_path, command, says)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    started = time.monotonic()
    with pytest.raises(CannotCarry, match="git took too long"):
        capture(repo, limits=Limits(git=GitLimits(seconds=5)))
    assert time.monotonic() - started < 40
    assert is_gone(pid)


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


@pytest.mark.parametrize("limits", [
    GitLimits(objects=2), GitLimits(unpacked_bytes=1_000), GitLimits(other_than_file_bytes=20),
    GitLimits(paths_in_history=1),
], ids=str)
def test_limits_for_what_git_unpacks(repo, limits):
    commit(repo, "big/file", "x" * 2_000)
    with pytest.raises(CannotCarry, match="too many or too large|too many paths"):
        capture(repo, limits=Limits(git=limits))


UNPACK = """
import resource, sys
from pathlib import Path
from miragen.migration.secrets import SecretScan
from miragen.migration.tree import capture

capture(Path(sys.argv[1]), scan=SecretScan(), private=Path(sys.argv[2]))
print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10)
"""


def test_git_does_not_unpack_a_large_file_in_memory(repo):
    # 200 KiB on the disk, 200 MiB unpacked.
    with (repo / "zeros").open("wb") as file:
        file.truncate(200 << 20)
    git(repo, "add", "zeros")
    git(repo, "commit", "-q", "-m", "zeros")
    git(repo, "gc", "-q")
    (repo / "zeros").unlink()
    done = subprocess.run([sys.executable, "-c", UNPACK, repo, private(repo)], capture_output=True,
                          text=True, check=True)
    assert int(done.stdout) < 120  # MiB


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
    assert dropped == {"core.fsmonitor", "core.sshcommand", "filter.x.clean", "include.path",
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
    assert dropped == ["alias.\\udcff.x"]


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
    # A process that is still running changes an object after git has looked at it.
    loose = next((repo / ".git/objects").glob("??/*"))
    search = r.Repository.search

    def late(*args):
        result = search(*args)
        loose.chmod(0o600)
        loose.write_text(LIVE)
        return result

    monkeypatch.setattr(r.Repository, "search", late)
    captured = capture(repo)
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
