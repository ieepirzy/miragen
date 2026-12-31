"""The git tool reads the repository it was given, starts nothing, and never
shows git the repository's own settings."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from graph_exec import ToolCall, run_graph
from graph_exec.local import confine, procs
from graph_exec.local import git as git_tool
from graph_exec.local.config import Config
from graph_exec.local.git import COMMANDS
from graph_exec.local.tools import LocalTools

_CODE, _SAID = git_tool._try(shutil.which("git") or "git", wall=True)
NO_WALL = _SAID if _CODE else ""
# In CI they fail without it: skipped tests of what may be read are noticed by nobody.
needs_wall = pytest.mark.skipif(bool(NO_WALL) and not os.environ.get("CI"),
                                reason=f"git runs without Landlock here: {NO_WALL}")
SECRET = "hunter2"
ENV = {"PATH": os.environ["PATH"], "HOME": "/nonexistent", "GIT_CONFIG_GLOBAL": os.devnull,
       "GIT_AUTHOR_NAME": "A", "GIT_AUTHOR_EMAIL": "a@example.com", "GIT_COMMITTER_NAME": "A",
       "GIT_COMMITTER_EMAIL": "a@example.com", "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
       "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"}


def sh(folder: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=folder, env=ENV, check=True, capture_output=True,
                          text=True).stdout.strip()


def make(folder: Path) -> Path:
    folder.mkdir(parents=True)
    sh(folder, "init", "-q", "-b", "main")
    (folder / "a.py").write_text("first\n")
    (folder / ".env").write_text("KEY=hunter2\n")
    (folder / "docs").mkdir()
    (folder / "docs/x.md").write_text("x\n")
    sh(folder, "add", "-A")
    sh(folder, "commit", "-qm", "start")
    (folder / "a.py").write_text("first\nsecond\n")
    (folder / ".env").write_text("KEY=hunter3\n")
    sh(folder, "commit", "-qam", "both")
    (folder / ".env").write_text("KEY=hunter4\n")
    sh(folder, "commit", "-qam", "only the secret")
    return folder


@pytest.fixture
def repo(tmp_path):
    return make(tmp_path / "project")


@pytest.fixture
def tools(repo):
    return LocalTools(Config(roots=(repo,)))


async def git(tools, *args, **more):
    return await tools.call(ToolCall("git", {"args": list(args), **more}, "g", "n", None, ""))


async def ok(tools, *args, **more):
    result = await git(tools, *args, **more)
    assert result.status == "ok", (args, result)
    return result.text


async def test_the_usual_questions(tools, repo):
    assert [line[8:] for line in (await ok(tools, "log", "--oneline", "-2")).splitlines()] \
        == ["only the secret", "both"]
    assert len((await ok(tools, "log", "-n", "1", "--format", "%H")).strip()) == 40
    assert "+second" in await ok(tools, "show", "HEAD~1")
    assert "a.py | 1 +" in await ok(tools, "diff", "--stat", "HEAD~2..HEAD")
    assert "second" in await ok(tools, "blame", "-L", "2,2", "a.py")
    assert await ok(tools, "ls-files", "docs") == "docs/x.md\n"
    assert await ok(tools, "branch", "--show-current") == "main\n"
    assert "* main" in await ok(tools, "branch")
    assert await ok(tools, "show", "HEAD~2:a.py") == "first\n"
    (repo / "new.txt").write_text("")
    (repo / "työ.txt").write_text("")
    assert await ok(tools, "status", "-sb") == "## main\n?? new.txt\n?? työ.txt\n"


async def test_paths_with_and_without_dashes(tools, repo):
    for args in (["a.py"], ["HEAD", "a.py"], ["--", "a.py"], ["HEAD", "--", "a.py"]):
        assert len((await ok(tools, "log", "--oneline", *args)).splitlines()) == 2
    assert await ok(tools, "log", "--oneline", "x.md", cwd="docs")
    assert await ok(tools, "log", "--oneline", "--", "../a.py", cwd="docs")
    result = await git(tools, "log", "nowhere")
    assert (result.status, result.reason) == ("failed", "git log: 'nowhere' is not a commit, branch "
                                                        'or tag. Put paths after "--"')


async def test_refused_files_are_left_out_and_named(tools, repo):
    for args in (["show", "HEAD~1"], ["show", "HEAD~2"], ["diff", "HEAD~2", "HEAD"],
                 ["diff", "HEAD~2...HEAD"], ["show", "HEAD"], ["show", "HEAD", "HEAD~1"],
                 ["show", "--stat", "HEAD~1"], ["diff", "--stat", "HEAD~1"]):
        text = await ok(tools, *args)
        assert text.startswith("[not shown, this server does not read them: .env]\n"), args
        assert "hunter" not in text and "KEY" not in text, args
    (repo / ".env").write_text("KEY=hunter5\n")
    for args in (["diff"], ["diff", "HEAD"]):
        assert "hunter" not in await ok(tools, *args)
    sh(repo, "add", "-A")
    assert "hunter" not in await ok(tools, "diff", "--cached")
    sh(repo, "commit", "-qm", "new key")
    sh(repo, "mv", ".env", "config.txt")
    sh(repo, "commit", "-qm", "move")
    text = await ok(tools, "show", "HEAD")
    assert "-KEY=hunter" not in text and text.startswith("[not shown, this server does not read them: .env]\n")


async def test_a_refused_file_that_got_another_name_is_still_left_out(tools, repo):
    """git shows a rename as one change, under the new name."""
    rest = "".join(f"line {i}\n" for i in range(20))
    (repo / ".env").write_text(f"KEY=old-secret\n{rest}")
    sh(repo, "commit", "-qam", "longer")
    sh(repo, "mv", ".env", "config.txt")
    (repo / "config.txt").write_text(f"KEY=none\n{rest}")
    sh(repo, "commit", "-qam", "move")
    assert "old-secret" in sh(repo, "show", "HEAD"), "git does not see a rename here"
    for args in (["show", "HEAD"], ["show", "-M", "HEAD"], ["diff", "HEAD~1"]):
        text = await ok(tools, *args)
        assert "KEY=none" in text and "old-secret" not in text


async def test_a_merge_does_not_show_them_either(tools, repo):
    sh(repo, "checkout", "-qb", "side", "HEAD~1")
    (repo / ".env").write_text("KEY=hunter6\n")
    (repo / "a.py").write_text("first\nside\n")
    sh(repo, "commit", "-qam", "side")
    sh(repo, "checkout", "-q", "main")
    subprocess.run(["git", "merge", "side"], cwd=repo, env=ENV, capture_output=True, check=False)
    (repo / ".env").write_text("KEY=hunter7\n")
    assert "hunter" not in await ok(tools, "diff")  # in the middle of the conflict
    (repo / "a.py").write_text("first\nmerged\n")
    sh(repo, "commit", "-qam", "merge")
    text = await ok(tools, "show", "HEAD")
    assert "merged" in text and "hunter" not in text


async def test_a_blob_is_not_shown_by_its_id(tools, repo):
    blob = sh(repo, "rev-parse", "HEAD:.env")
    other = sh(repo, "rev-parse", "HEAD~1:.env")
    sh(repo, "tag", "harmless", blob)
    for args in (["show", blob], ["show", blob[:9]], ["show", "harmless"], ["diff", blob, other],
                 ["diff", f"{blob}..{other}"], ["show", "HEAD", blob], ["show", "HEAD^{tree}"]):
        result = await git(tools, *args)
        assert result.status == "failed" and "hunter" not in result.text + result.reason, args


@pytest.mark.parametrize("args", [
    ["show", "HEAD:.env"], ["show", "HEAD:./.env"], ["show", "HEAD:docs/../.env"],
    ["blame", ".env"], ["blame", "HEAD", "--", ".env"], ["diff", "HEAD~1", "--", ".env"],
    ["log", "--", "../../outside"], ["blame", "../other/a.py"],
])
async def test_paths_are_held_to_the_same_rule(tools, args):
    result = await git(tools, *args)
    assert result.status in ("denied", "failed") and "hunter" not in result.text


@pytest.mark.parametrize("args", [
    ["push"], ["commit", "-m", "x"], ["checkout", "main"], ["config", "-l"], ["-c", "a=b", "log"],
    ["branch", "new"], ["branch", "--", "new"], ["branch", "-D", "main"], ["branch", "-m", "x"], ["log", "--output=x"],
    ["diff", "--output", "x"], ["show", "--ext-diff"], ["show", "--textconv"], ["diff", "--no-index"],
    ["log", "-p"], ["log", "--format=%GG"], ["log", "--format=%(describe)"], ["log", "--show-signature"],
    ["blame", "--contents", "/etc/hostname", "a.py"], ["ls-files", "--with-tree=HEAD"],
    ["log", "-S", "x"], ["show", "--format=%(trailers)"], ["log", "--stdin"], ["diff", "-O/etc/passwd"],
    ["log", "-n", "1;x"], ["log", "--exec-path=/tmp"], ["status", "--ignored=x"],
    ["blame", "--ignore-revs-file=/etc/passwd", "a.py"], ["diff", "-wp1"],
])
async def test_everything_else_is_refused(tools, repo, args):
    before = sh(repo, "for-each-ref")
    result = await git(tools, *args)
    assert result.status == "denied" and not result.text
    assert sh(repo, "for-each-ref") == before and not (repo / "x").exists()


EVERY = [
    ["log", "-3", "--stat"], ["log", "--format=%H %an"], ["show", "HEAD~1"], ["diff"],
    ["diff", "HEAD~2", "HEAD"], ["diff", "--cached"], ["blame", "a.py"], ["status"], ["status", "-s"],
    ["ls-files", "-m"], ["ls-files", "--others", "--exclude-standard"], ["branch", "-vv"],
    ["show", "HEAD:a.py"], ["diff", "--stat"], ["diff", "--word-diff"], ["diff", "HEAD"],
    ["diff", "--name-only"],
]


def signed(repo: Path, tmp_path: Path, name: str = "gpg.sh") -> Path:
    """A commit with a signature, and the program that git would check it
    with. Returns the mark it leaves."""
    program, mark = tmp_path / name, tmp_path / "verified"
    program.write_text("#!/bin/sh\ncat >/dev/null\n"
                       f"case \"$*\" in *--verify*) touch {mark};; esac\n"
                       "printf -- '-----BEGIN PGP SIGNATURE-----\\n\\nx\\n-----END PGP SIGNATURE-----\\n'\n"
                       "echo '[GNUPG:] SIG_CREATED ' >&2\n")
    program.chmod(0o755)
    sh(repo, "-c", f"gpg.program={program}", "commit", "--allow-empty", "-qSkey", "-m", "signed")
    return mark


async def test_a_signature_does_not_start_a_program(tools, repo, tmp_path):
    mark = signed(repo, tmp_path)
    for key, value in {"gpg.program": str(tmp_path / "gpg.sh"), "log.showSignature": "true",
                       "format.pretty": "%H %s %G?", "pretty.short2": "%H %GS",
                       "branch.sort": "signature"}.items():
        sh(repo, "config", key, value)
    # The commit is shown although no file in it is.
    for args in (["log", "-n", "1"], ["show", "HEAD"], ["show", "-s", "HEAD"], ["branch", "-v"]):
        assert "signed" in await ok(tools, *args)
        assert not mark.exists(), args
    for args in (["log", "-1", "--pretty=short2"], ["log", "-1", "--format=%+G?"], ["log", "-1", "--format=%-GG"],
                 ["log", "-1", "--format=% G?"], ["log", "-1", "--format=%+(describe)"],
                 ["branch", "--sort=signature"], ["branch", "--sort", "signature:grade"]):
        assert (await git(tools, *args)).status == "denied", args
    assert not mark.exists()
    sh(repo, "log", "-n", "1")
    assert mark.exists(), "nothing to be stopped here"


async def test_gpg_would_not_start_even_if_a_format_got_through(repo, tmp_path, monkeypatch):
    mark = signed(repo, tmp_path, "gpg")
    monkeypatch.setattr(os, "defpath", f"{tmp_path}:{os.defpath}")
    monkeypatch.setitem(git_tool.COMMANDS, "log", git_tool.Command({**COMMANDS["log"].flags, "--format": ".*"}))
    assert "signed" in await ok(LocalTools(Config(roots=(repo,))), "log", "-1", "--format=%s %G?")
    assert not mark.exists()


async def test_a_repository_cannot_start_a_program(tools, repo, tmp_path, monkeypatch):
    """Its configuration names one wherever git takes one."""
    mark = tmp_path / "started"
    script = tmp_path / "program"
    script.write_text(f'#!/bin/sh\necho "$0 $*" >> {mark}\ncat "$1" 2>/dev/null\nexit 0\n')
    script.chmod(0o755)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for name in ("post-index-change", "fsmonitor-watchman", "reference-transaction"):
        (hooks / name).write_text(script.read_text())
        (hooks / name).chmod(0o755)
    for key, value in {
        "core.fsmonitor": script, "core.hooksPath": hooks, "core.pager": script, "pager.log": script,
        "pager.diff": script, "diff.external": script, "diff.own.command": script,
        "diff.own.textconv": script, "filter.a=b.clean": script, "filter.a=b.smudge": script,
        "filter.a=b.required": "true", "filter.p.process": script, "gpg.program": script,
        "log.showSignature": "true", "alias.log": f"!{script}", "core.editor": script,
        "status.submoduleSummary": "true", "diff.submodule": "log", "core.askPass": script,
        "core.sshCommand": script, "core.alternateRefsCommand": script,
    }.items():
        # `git config` would take the = as the end of the key.
        env = {**ENV, "GIT_EDITOR": "true"}
        subprocess.run(["git", "config", key, str(value)], cwd=repo, env=env, check=True)
    (repo / ".gitattributes").write_text("*.py diff=own filter=a=b\n*.md filter=p\n")
    (repo / "a.py").write_text("first\nchanged\n")
    (repo / "docs/x.md").write_text("changed\n")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(script))
    monkeypatch.setenv("GIT_PAGER", str(script))

    subprocess.run(["git", "diff"], cwd=repo, env={**ENV, "GIT_CONFIG_NOSYSTEM": "1"},
                   capture_output=True, check=False)
    assert mark.exists(), "this repository should start programs when git is run as usual"
    mark.unlink()

    assert {args[0] for args in EVERY} == set(COMMANDS)
    for args in EVERY:
        result = await git(tools, *args)
        assert result.status == "ok", (args, result)
        assert not mark.exists(), (args, mark.read_text())


QUOTED_BY_GIT = ["objects/info/alternates", "shallow", "info/grafts", "packed-refs", "refs/heads/zz", "HEAD",
                 "config", "config.worktree", "info/attributes", "info/exclude", "index", "commondir",
                 "ORIG_HEAD", "logs/HEAD", "refs/heads/main"]


@pytest.mark.parametrize("how", ["a link", "its text"])
@pytest.mark.parametrize("name", QUOTED_BY_GIT)
async def test_the_text_of_another_file_does_not_come_back(tools, repo, tmp_path, name, how):
    """git quotes a line it does not understand, whichever file it is from."""
    other = tmp_path / "other"
    other.write_text(f"{SECRET}line1\nline2 = {SECRET}/x\n")
    file = repo / ".git" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.unlink(missing_ok=True)
    if how == "a link":
        file.symlink_to(other)
    else:
        shutil.copy(other, file)
    for args in (*EVERY, ["show", "HEAD:nope"], ["log", "nosuch"], ["diff", "--", "nope"], ["blame", "nope.py"],
                 ["show", "zz"]):
        result = await git(tools, *args)
        assert SECRET not in result.text + result.reason, args


@pytest.mark.parametrize("key", [
    "include.path", "core.attributesFile", "core.excludesFile", "mailmap.file", "diff.orderFile",
    "blame.ignoreRevsFile", "commit.template", "core.notesRef"])
async def test_a_configured_file_is_not_read(tools, repo, tmp_path, key):
    (tmp_path / "private").write_text(f"{SECRET}\n")
    sh(repo, "config", key, str(tmp_path / "private"))
    for args in EVERY:
        assert SECRET not in await ok(tools, *args)


async def test_the_users_and_the_callers_settings_do_not_count(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "git").mkdir(parents=True)
    (home / ".gitconfig").write_text("[format]\n\tpretty = FROM-HOME\n")
    (home / "git/config").write_text("[format]\n\tpretty = FROM-XDG\n")
    (home / "git/ignore").write_text("new.txt\n")
    (repo / "new.txt").write_text("")
    for key, value in {"HOME": str(home), "XDG_CONFIG_HOME": str(home), "GIT_CONFIG_COUNT": "1",
                       "GIT_CONFIG_KEY_0": "format.pretty", "GIT_CONFIG_VALUE_0": "FROM-ENV",
                       "GIT_TRACE": str(tmp_path / "trace"), "GIT_DIR": "/nonexistent",
                       "GIT_EXTERNAL_DIFF": "false"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    tools = LocalTools(Config(roots=(repo,)))
    assert "only the secret" in await ok(tools, "log", "-1") and "+second" in await ok(tools, "show", "HEAD~1")
    assert await ok(tools, "status", "-s") == "?? new.txt\n"
    assert not (tmp_path / "trace").exists()


async def test_a_submodules_configuration_is_not_used(repo, tmp_path):
    inner = make(tmp_path / "inner")
    sh(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "sub")
    sh(repo, "commit", "-qm", "sub")
    mark = tmp_path / "started"
    for key in ("core.fsmonitor", "filter.p.clean", "filter.p.process"):
        sh(repo / "sub", "config", key, f"touch {mark}; false")
    (repo / "sub/.gitattributes").write_text("* filter=p\n")
    (repo / "sub/a.py").write_text("changed in sub\n")
    tools = LocalTools(Config(roots=(repo,)))
    for args in EVERY:
        await ok(tools, *args)
        assert not mark.exists(), args


async def test_nothing_is_written(tools, repo):
    # `status` and `diff` would like to write the file's new time to the index.
    # Not touch(): git may look at whole seconds only.
    os.utime(repo / "a.py", (1, 1))
    before = {path: path.stat().st_mtime_ns for path in repo.rglob("*")}
    for args in EVERY:
        await ok(tools, *args)
        assert {path: path.stat().st_mtime_ns for path in repo.rglob("*")} == before, args
    assert await ok(tools, "diff") == ""
    sh(repo, "diff")
    assert (repo / ".git/index").stat().st_mtime_ns != before[repo / ".git/index"], "git had no wish to write"


async def test_a_file_as_new_as_the_index_is_looked_into(tools, repo):
    """The copy of the index has the time of the original: else git takes a
    file that was changed at once, to the same length, for unchanged."""
    file = repo / "a.py"
    file.write_text("first\nSECOND\n")
    now = int(time.time()) - 100
    os.utime(file, (now, now))
    sh(repo, "add", "a.py")
    before = file.stat()
    with open(file, "r+") as same:  # the same inode and length
        same.write("first\nsECOND\n")
    os.utime(file, (now, now))
    os.utime(repo / ".git/index", (now, now))
    assert file.stat().st_ino == before.st_ino
    sh(repo, "config", "core.trustctime", "false")
    assert "+sECOND" in await ok(tools, "diff")


async def test_a_repository_above_the_root_is_not_used(repo):
    tools = LocalTools(Config(roots=(repo / "docs",)))
    result = await git(tools, "log")
    assert result.status == "failed" and "there is no git repository" in result.reason


async def test_a_folder_cannot_point_at_another_repository(repo, tmp_path):
    other = make(tmp_path / "other")
    sh(other, "worktree", "add", "-q", str(tmp_path / "their-tree"), "-b", "theirs")
    tools = LocalTools(Config(roots=(repo,)))

    pointer = repo / "pointer"
    pointer.mkdir()
    fake = repo / "fake"
    fake.mkdir()
    (fake / "HEAD").write_text("ref: refs/heads/main\n")
    for target in (other / ".git", other / ".git/worktrees/their-tree"):
        (pointer / ".git").write_text(f"gitdir: {target}\n")
        result = await git(tools, "show", "main:a.py", cwd="pointer")
        assert result.status in ("denied", "failed") and "first" not in result.text

    (pointer / ".git").unlink()
    (pointer / ".git").symlink_to(other / ".git")
    assert (await git(tools, "show", "main:a.py", cwd="pointer")).status in ("denied", "failed")

    (pointer / ".git").unlink()
    (pointer / ".git").write_text("gitdir: ../fake\n")
    (fake / "commondir").write_text(f"{other / '.git'}\n")
    assert (await git(tools, "show", "main:a.py", cwd="pointer")).status in ("denied", "failed")

    # Not a repository of its own, but it leads to one that is in the root.
    sh(other, "worktree", "add", "-q", "--detach", str(tmp_path / "tree"))
    outside = other / ".git/worktrees/tree"
    (outside / "commondir").write_text(f"{repo / '.git'}\n")
    (outside / "gitdir").unlink()
    (pointer / ".git").write_text(f"gitdir: {outside}\n")
    for says in ("outside the folders", ".git is a link"):
        result = await git(tools, "ls-files", cwd="pointer")
        assert result.status == "denied" and says in result.reason and not result.text, result
        (pointer / ".git").unlink()
        (pointer / ".git").symlink_to(outside)

    # A bare repository among the files is not a repository to work in: these
    # are files of the repository around it.
    (other / "a.py").write_text("other\n")
    sh(other, "commit", "-qam", "other")
    sh(tmp_path, "clone", "-q", "--bare", str(other), str(repo / "bare"))
    assert await ok(tools, "show", "main:a.py", cwd="bare") == "first\nsecond\n"

    # Its files are elsewhere.
    sh(repo, "config", "core.worktree", str(other))
    assert (await git(tools, "diff")).status in ("denied", "failed")


async def test_a_linked_worktree_works(repo, tmp_path):
    tree = tmp_path / "tree"
    sh(repo, "worktree", "add", "-q", str(tree), "-b", "work")
    tools = LocalTools(Config(roots=(tree,)))
    assert await ok(tools, "branch", "--show-current") == "work\n"


async def test_words_that_need_no_repository(tools):
    result = await git(tools)
    assert (result.status, result.reason) == (
        "failed", '"args" is what comes after git, e.g. ["log", "--oneline", "-5"]')
    result = await tools.call(ToolCall("git", {"args": "log -1"}, "g", "n", None, ""))
    assert result.status == "failed" and '"args" is a list' in result.reason


async def test_a_repository_in_a_refused_folder_is_not_used(repo):
    make(repo / ".aws/hidden")
    (repo / "pointer").mkdir()
    (repo / "pointer/.git").write_text("gitdir: ../.aws/hidden/.git\n")
    result = await git(LocalTools(Config(roots=(repo,))), "show", "main:a.py", cwd="pointer")
    assert result.status == "denied" and "'.aws'" in result.reason


async def test_a_submodule(repo, tmp_path):
    inner = make(tmp_path / "inner")
    sh(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "sub")
    tools = LocalTools(Config(roots=(repo,)))
    assert (repo / "sub/.git").is_file()
    assert "only the secret" in await ok(tools, "log", "-1", cwd="sub")
    assert await ok(tools, "status", "-s", cwd="sub") == ""
    # Its config says where its files are. Elsewhere is refused.
    sh(repo / ".git/modules/sub", "config", "core.worktree", str(repo / "docs"))
    result = await git(tools, "status", cwd="sub")
    assert result.status == "denied" and "core.worktree" in result.reason


async def test_changes_in_a_submodule_are_not_looked_for_and_it_says_so(repo, tmp_path):
    inner = make(tmp_path / "inner")
    for name in ("sub", "lib/other"):
        sh(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), name)
    sh(repo, "commit", "-qm", "submodules")
    (repo / "sub/a.py").write_text("changed\n")
    tools = LocalTools(Config(roots=(repo,)))

    def note(names: str) -> str:
        return f"[changed files in a submodule are not shown here; ask again with it as cwd: {names}]\n"
    for args in (["status", "-s"], ["diff"], ["diff", "HEAD"], ["diff", "--stat", "--", "."]):
        assert await ok(tools, *args) == note("lib/other, sub"), args
    assert await ok(tools, "status", "-s", cwd="sub") == " M a.py\n"
    for args, names in ((["diff", "--", "sub"], "sub"), (["status", "-s", "lib"], "lib/other"),
                        (["diff", "--", "sub/a.py", "docs"], "sub"), (["status", "-s", "lib/other/docs/x.md"], "lib/other")):
        assert await ok(tools, *args) == note(names), args
    for args in (["diff", "HEAD~1", "HEAD"], ["diff", "HEAD~1.."], ["diff", "--cached"], ["status", "-s", "docs"],
                 ["log"], ["ls-files"], ["blame", "a.py"], ["show"]):
        assert "ask again" not in await ok(tools, *args), args
    assert (await git(tools, "diff", "--merge-base")).text == ""  # it failed: nothing to say about it
    sh(repo, "submodule", "-q", "deinit", "-f", "lib/other")  # not checked out: nothing to see in it
    assert await ok(tools, "status", "-s") == note("sub")
    tree = sh(repo, "rev-parse", "HEAD^{tree}")
    (repo / f".git/objects/{tree[:2]}/{tree[2:]}").unlink()
    failed = await git(tools, "status")
    assert (failed.status, failed.text) == ("failed", "")  # nothing to say about what is not there


async def test_a_linked_worktree_with_relative_pointers(repo, tmp_path):
    tree = tmp_path / "tree"
    sh(repo, "worktree", "add", "-q", str(tree), "-b", "work")
    sh(tree, "commit", "-q", "--allow-empty", "-m", "here")
    (tree / ".git").write_text("gitdir: ../project/.git/worktrees/tree\n")
    (repo / ".git/worktrees/tree/gitdir").write_text("../../../../tree/.git\n")
    tools = LocalTools(Config(roots=(tree,)))
    assert "here" in await ok(tools, "log", "-1", "--oneline")
    assert "here" not in await ok(tools, "log", "-1", "--oneline", "main")


async def test_objects_from_elsewhere(repo, tmp_path):
    """`other` names a commit of a repository outside. It is not to be had."""
    victim = make(tmp_path / "victim")
    (victim / "p.txt").write_text(f"{SECRET}\n")
    sh(victim, "add", "-A")
    sh(victim, "commit", "-qm", "victim")
    (repo / ".git/refs/heads/other").write_text(sh(victim, "rev-parse", "HEAD") + "\n")
    objects, info = repo / ".git/objects", repo / ".git/objects/info"
    info.mkdir(exist_ok=True)
    tools = LocalTools(Config(roots=(repo,)))

    async def refused():
        # `log` too: so it is not only about the commit that is missing.
        for args in (["log", "-1"], ["show", "other:p.txt"]):
            result = await git(tools, *args)
            assert result.status == "denied" and SECRET not in result.text, args

    odd = repo / "a\x0cb"  # one line for git, two for str.splitlines
    odd.symlink_to(victim / ".git/objects")
    for line in (str(victim / ".git/objects"), "../../../victim/.git/objects", f'"{victim}/.git/objects"',
                 "../../a\x0cb", f"# a comment\n{victim}/.git/objects"):
        (info / "alternates").write_text(line + "\n")
        await refused()
    # Folders with the names that a wrong reading of the line would look for.
    (objects / f'"{victim}/.git/objects"').mkdir(parents=True)
    (info / "alternates").write_text(f'"{victim}/.git/objects"\n')
    await refused()
    for name in ("c", "c\x0cd", ".git/objects/d", ".git/victim/.git/objects"):
        (repo / name).mkdir(parents=True)
    (info / "alternates").write_text("../../c\x0cd/../../victim/.git/objects\n")
    await refused()
    (info / "alternates").unlink()

    sh(victim, "repack", "-qad")
    for file in (victim / ".git/objects/pack").iterdir():
        (objects / "pack" / file.name).symlink_to(file)
    await refused()
    shutil.rmtree(objects / "pack")
    (objects / "pack").symlink_to(victim / ".git/objects/pack")
    await refused()
    shutil.rmtree(objects)
    objects.symlink_to(victim / ".git/objects")
    await refused()


async def test_objects_from_another_repository_in_the_roots(tmp_path):
    first = make(tmp_path / "all/first")
    sh(tmp_path, "clone", "-q", "--shared", str(first), str(tmp_path / "all/second"))
    assert "both" in await ok(LocalTools(Config(roots=(tmp_path / "all",))), "log", cwd="second")
    result = await git(LocalTools(Config(roots=(tmp_path / "all/second",))), "log")
    assert result.status == "denied" and "alternates" in result.reason
    # What the other one leads to counts as well.
    make(tmp_path / "third")
    (first / ".git/objects/info/alternates").write_text(f"{tmp_path}/third/.git/objects\n")
    result = await git(LocalTools(Config(roots=(tmp_path / "all",))), "log", cwd="second")
    assert result.status == "denied" and "alternates" in result.reason


async def test_blame_shows_the_file_as_it_is_but_not_through_a_link(tools, repo, tmp_path):
    (repo / "a.py").write_text("first\nnew here\n")
    lines = (await ok(tools, "blame", "-s", "a.py")).splitlines()
    assert lines[0].endswith("first") and lines[1].startswith("00000000") and lines[1].endswith("new here")
    assert (await ok(tools, "blame", "-s", "HEAD", "--", "a.py")).endswith("second\n")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/x.md").write_text(f"{SECRET}\n")
    shutil.rmtree(repo / "docs")
    result = await git(tools, "blame", "docs/x.md")
    assert result.status == "failed" and "say in which commit" in result.reason
    assert "x" in await ok(tools, "blame", "HEAD", "--", "docs/x.md")
    (repo / "docs").symlink_to(tmp_path / "outside")
    result = await git(tools, "blame", "docs/x.md")
    assert result.status == "denied" and not result.text
    assert SECRET not in await ok(tools, "diff")


async def test_refused_files_in_odd_folders(repo):
    """git writes these names with quotes, or not in UTF-8."""
    names = [b"Donn\xe9es", b"\nline", b"sp ace", b'qu"ote', b"st*r"]
    for number, name in enumerate(names):
        folder = os.fsencode(repo) + b"/" + name
        os.mkdir(folder)
        for file in (b".env", b"SERVER.KEY", b"plain.txt"):
            with open(folder + b"/" + file, "w") as out:
                out.write(f"{'shown' if file == b'plain.txt' else SECRET}{number}\n")
    (repo / ".Aws").mkdir()
    (repo / ".Aws/config").write_text(f"{SECRET}\n")
    tools = LocalTools(Config(roots=(repo,)))
    sh(repo, "add", "-A")
    before = await ok(tools, "diff", "--cached")
    sh(repo, "commit", "-qm", "odd")
    for text in (before, await ok(tools, "show", "HEAD"), await ok(tools, "diff", "HEAD~1")):
        assert SECRET not in text and all(f"+shown{number}" in text for number in range(len(names)))
        assert text.startswith("[not shown")


async def test_names_that_no_pattern_of_gits_fits(repo, monkeypatch):
    """git knows upper and lower case of A to Z only, and one way to write an
    "ü". So it gets those names one by one."""
    names = ["KÜCHE", "ku\u0308che/plan.txt", "[ü]/KÜCHE*"]
    for name in names:
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(f"{SECRET}\n")
    (repo / "plan.txt").write_text("shown\n")
    sh(repo, "add", "-A")
    sh(repo, "commit", "-qm", "k")
    tools = LocalTools(Config(roots=(repo,), refuse=("küche*",)))
    text = await ok(tools, "show", "HEAD")
    assert SECRET not in text and "+shown" in text
    assert text.startswith(f"[not shown, this server does not read them: {', '.join(sorted(names))}]\n")
    monkeypatch.setattr(git_tool, "MAX_ONE_BY_ONE", 2)
    result = await git(tools, "show", "HEAD")
    assert result.status == "denied" and "cannot leave it out" in result.reason and not result.text


async def test_a_name_with_a_star_does_not_leave_out_others(repo):
    for name in ("KÜCHE*", "KÜCHE-plan"):
        (repo / name).write_text(f"this is {name}\n")
    sh(repo, "add", "-A")
    sh(repo, "commit", "-qm", "k")
    text = await ok(LocalTools(Config(roots=(repo,), refuse=("küche?",))), "show", "HEAD")
    assert "this is KÜCHE-plan" in text and "this is KÜCHE*" not in text


async def test_it_looks_again_whether_all_are_left_out(tools, repo, monkeypatch):
    """A file can be changed while it looks which are."""
    found = iter([["KÜCHE"], ["KÜCHE"], ["other"]])

    async def refused(*_):
        return next(found)
    monkeypatch.setattr(git_tool, "_refused", refused)
    result = await git(tools, "diff")
    assert result.status == "denied" and "'other', and cannot leave it out" in result.reason


async def test_a_listing_that_is_too_long_is_not_taken_for_all(repo, monkeypatch):
    for number in range(300):
        (repo / f"{number:04}-some-long-name.txt").write_text("")
    (repo / "z.key").write_text(f"{SECRET}\n")
    sh(repo, "add", "-A")
    sh(repo, "commit", "-qm", "many")
    tools = LocalTools(Config(roots=(repo,)))
    result = await git_tool.git(tools.paths, shutil.which("git") or "", ["show", "--stat", "HEAD"], ".", 100_000, wall=False)
    assert "[not shown, this server does not read them: z.key]" in result.text
    with pytest.raises(git_tool.Wrong, match="too many files"):
        await git_tool.git(tools.paths, shutil.which("git") or "", ["show", "--stat", "HEAD"], ".", 2_000, wall=False)


# What git reads by itself: a list of names, a list of packs, folders that can
# be swapped meanwhile. Behind the wall, and by what we do where there is none.
@pytest.fixture(params=[pytest.param(True, id="wall", marks=needs_wall), pytest.param(False, id="no wall")])
def either(repo, request):
    tools = LocalTools(Config(roots=(repo,)))
    tools.no_wall = "" if request.param else "not in this test"
    return tools


@pytest.fixture
def outside(tmp_path):
    folder = make(tmp_path / "outside")
    (folder / "a.py").write_text(f"{SECRET} changed\n")
    (folder / "plan.txt").write_text(f"{SECRET} plan\n")
    sh(folder, "add", "plan.txt")
    sh(folder, "commit", "-qm", f"{SECRET} commit")
    return folder


def a_plain_git_believes_it(does: bool) -> None:
    if not does:
        pytest.skip("this version of git does not fall for it")


def an_index(name: str, blob: str) -> bytes:
    entry = struct.pack(">10I", 0, 0, 0, 0, 0, 0, 0o100644, 0, 0, 0) + bytes.fromhex(blob) \
        + struct.pack(">H", len(name)) + name.encode()
    body = b"DIRC" + struct.pack(">II", 2, 1) + entry + b"\0" * (8 - len(entry) % 8)
    return body + hashlib.sha1(body).digest()


INDEX = (["diff"], ["diff", "--stat"], ["status", "-s"], ["ls-files"], ["ls-files", "-m"], ["blame", "a.py"])


@pytest.mark.parametrize("name", [
    "../outside/a.py", "{outside}/a.py", "docs/../../outside/a.py", "docs//x.md", "./a.py", ".git/config", "docs/.GIT/x",
    "a/.."])
async def test_an_index_with_a_name_that_leads_out(either, repo, outside, name):
    blob = sh(repo, "hash-object", "-w", "--stdin")
    (repo / ".git/index").write_bytes(an_index("docs/.gitkeep", blob))
    assert (await git(either, "ls-files")).text == "docs/.gitkeep\n"  # such an index can be read
    (repo / ".git/index").write_bytes(an_index(name.format(outside=outside), blob))
    for args in INDEX:
        result = await git(either, *args)
        assert result.status == "denied" and "is no path inside it" in result.reason and not result.text, args


@needs_wall
async def test_the_wall_holds_whatever_the_index_says(tools, repo, outside, monkeypatch):
    async def nothing(self):
        return []
    monkeypatch.setattr(git_tool._Repository, "look_at_names", nothing)
    (repo / ".git/index").write_bytes(an_index("../outside/a.py", sh(repo, "hash-object", "-w", "--stdin")))
    result = await git(tools, "diff")
    assert SECRET not in result.text + result.reason
    assert result.reason == "git diff: it needs something that cannot be read, or that lies outside this repository"
    tools.no_wall = "not in this test"
    assert SECRET in (await git(tools, "diff")).text  # so it is the wall


def a_list_of_packs(pack: str, objects: list[tuple[str, int]]) -> bytes:
    """A multi-pack-index: at which place of `pack` each object is."""
    names = pack.encode() + b"\0" * (4 - len(pack) % 4)
    fan = b"".join(struct.pack(">I", sum(int(one[:2], 16) <= i for one, _ in objects)) for i in range(256))
    parts = {b"PNAM": names, b"OIDF": fan, b"OIDL": b"".join(bytes.fromhex(one) for one, _ in objects),
             b"OOFF": b"".join(struct.pack(">II", 0, at) for _, at in objects)}
    table, at = b"", 12 + 12 * 5
    for part, content in parts.items():
        table += part + struct.pack(">Q", at)
        at += len(content)
    body = b"MIDX\1\1\4\0" + struct.pack(">I", 1) + table + bytes(4) + struct.pack(">Q", at) + b"".join(parts.values())
    return body + hashlib.sha1(body).digest()


async def test_a_list_of_packs_that_names_one_outside(either, repo, outside):
    sh(outside, "repack", "-adq")
    pack = next((outside / ".git/objects/pack").glob("*.idx"))
    places = [line.split()[:2] for line in subprocess.run(
        ["git", "show-index"], input=pack.read_bytes(), env=ENV, cwd=repo, check=True, capture_output=True).stdout.decode().splitlines()]
    plan = sh(outside, "rev-parse", "HEAD:plan.txt")
    at = next(int(place) for place, one in places if one == plan)
    made_up = "ab" * 20
    tree = subprocess.run(["git", "mktree", "--missing"], input=f"100644 blob {made_up}\tx.txt\n", cwd=repo, env=ENV,
                          check=True, capture_output=True, text=True).stdout.strip()
    sh(repo, "update-ref", "refs/heads/odd", sh(repo, "commit-tree", tree, "-m", "odd"))
    (repo / ".git/objects/pack").mkdir(exist_ok=True)
    (repo / ".git/objects/pack/multi-pack-index").write_bytes(
        a_list_of_packs(f"../../../../outside/.git/objects/pack/{pack.name}", [(made_up, at)]))
    plain = subprocess.run(["git", "show", "odd:x.txt"], cwd=repo, env=ENV, check=False, capture_output=True, text=True)
    a_plain_git_believes_it(SECRET in plain.stdout)
    result = await git(either, "show", "odd:x.txt")
    assert result.status == "failed" and "missing" in result.reason and not result.text


async def test_a_list_of_commits_does_not_count(tools, repo):
    """It saves git time, and can say anything of who has which parents."""
    sh(repo, "commit-graph", "write", "--reachable")
    file = repo / ".git/objects/info/commit-graph"
    data = file.read_bytes()
    at = data.rindex(bytes.fromhex(sh(repo, "rev-parse", "HEAD^{tree}"))) + 20
    data = data[:at] + struct.pack(">I", 0x70000000) + data[at + 4:-20]  # "it has no parents"
    file.chmod(0o644)
    file.write_bytes(data + hashlib.sha1(data).digest())
    plain = subprocess.run(["git", "log", "--oneline"], cwd=repo, env=ENV, check=False, capture_output=True, text=True)
    a_plain_git_believes_it(len(plain.stdout.splitlines()) == 1)
    assert len((await ok(tools, "log", "--oneline")).splitlines()) == 3


async def test_what_an_index_says_of_other_files_does_not_count(tools, repo):
    (repo / "zz").mkdir()
    (repo / "zz/new").write_text("")
    for folder in ("zz", "docs", "."):
        os.utime(repo / folder, (1_700_000_000, 1_700_000_000))  # or git does not trust it yet
    sh(repo, "update-index", "--force-untracked-cache")
    assert "zz/" in sh(repo, "status", "-s")
    index = (repo / ".git/index").read_bytes()
    at = index.index(b"UNTR")
    index = index[:at] + index[at:-20].replace(b"zz\0", b"..\0").replace(b"zz/\0", b"../\0")
    index += hashlib.sha1(index).digest()
    (repo / ".git/index").write_bytes(index)
    a_plain_git_believes_it("?? ../" in sh(repo, "status", "-s"))
    (repo / ".git/index").write_bytes(index)
    assert "?? zz/" in await ok(tools, "status", "-s")


async def test_objects_in_a_folder_that_is_refused(tmp_path):
    first = make(tmp_path / "all/first")
    customers = make(tmp_path / "all/customers")
    (first / ".git/objects/info").mkdir(exist_ok=True)
    tools = LocalTools(Config(roots=(tmp_path / "all",), refuse=("customers",)))
    for line in ("../../../customers/.git/objects", str(customers / ".git/objects")):
        (first / ".git/objects/info/alternates").write_text(line + "\n")
        result = await git(tools, "show", sh(customers, "rev-parse", "HEAD")[:5], cwd="first")
        assert result.status == "denied" and "does not read 'customers'" in result.reason and not result.text


def swap(folder: Path, other: Path) -> None:
    folder.rename(folder.with_name("aside"))
    folder.symlink_to(other)


def test_an_open_folder_stays_the_one_it_was(repo, outside):
    folders = git_tool._Folders(LocalTools(Config(roots=(repo.parent,))).paths)
    try:
        folder = folders.open(repo)
        there = sorted(folder.entries()), sorted(folder.entries("docs")), folder.text("a.py")
        swap(repo, outside)
        assert (sorted(folder.entries()), sorted(folder.entries("docs")), folder.text("a.py")) == there
        assert ("plan.txt", "file") not in there[0]
        with pytest.raises(OSError):
            folders.open(repo)  # a link now
    finally:
        folders.close()


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="no /proc")
async def test_it_closes_all_that_it_opened(either, repo):
    await ok(either, "status")
    before = len(os.listdir("/proc/self/fd"))
    for args in (["status"], ["show", "nothing"], ["diff"], ["log", "--exec=x"], ["blame", "a.py"], ["blame", "nothing"]):
        await git(either, *args)
    (repo / ".git/HEAD").write_text("nothing that git knows")
    assert (await git(either, "status")).status == "failed"
    assert len(os.listdir("/proc/self/fd")) == before


@needs_wall
@pytest.mark.parametrize("when", ["_find", "_objects", "_copy_refs", "settings"])
@pytest.mark.parametrize("what", ["project", "project/.git", "project/.git/objects", "project/docs"])
async def test_a_folder_that_is_swapped_while_it_is_read(repo, outside, monkeypatch, when, what):
    """From then on everything comes from the folder that was opened, or nothing does."""
    tools = LocalTools(Config(roots=(repo.parent,), refuse=("outside",)))
    (outside / "docs/x.md").write_text(f"{SECRET}\n")
    of = git_tool if when != "settings" else git_tool._Repository
    real = getattr(of, when)

    def then(*args):
        found = real(*args)
        swap(repo.parent / what, outside / what.partition("/")[2])
        return found
    monkeypatch.setattr(of, when, then)
    for args in (["log", "--stat"], ["show"], ["diff"], ["status", "-s"], ["ls-files"], ["blame", "docs/x.md"], ["branch", "-v"]):
        result = await git(tools, *args, cwd="project")
        assert not {SECRET, "plan"} & set(re.findall(r"\w+", result.text + result.reason)), args
        (repo.parent / what).unlink()
        (repo.parent / what).with_name("aside").rename(repo.parent / what)


@needs_wall
async def test_a_folder_that_is_swapped_all_the_time(repo, outside):
    tools, stop = LocalTools(Config(roots=(repo.parent,), refuse=("outside",))), threading.Event()
    aside = repo.with_name("aside")

    def work():
        while not stop.is_set():
            swap(repo, outside)
            time.sleep(0.003)
            repo.unlink()
            aside.rename(repo)
            time.sleep(0.003)
    swapping = threading.Thread(target=work)
    swapping.start()
    try:
        results = [await git(tools, *args, cwd="project") for _ in range(25) for args in (["log", "-1"], ["ls-files"], ["diff"])]
    finally:
        stop.set()
        swapping.join()
    assert not any(SECRET in result.text or "plan" in result.text for result in results)
    assert any(result.status != "ok" for result in results)


@needs_wall
async def test_what_the_wall_lets_through(tmp_path):
    for name in ("in", "private", "out"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "file").write_text(name)
    (tmp_path / "in/link").symlink_to(tmp_path / "out/file")

    async def said(script: str) -> str:
        fd = os.open(tmp_path / "in", os.O_RDONLY)
        try:
            done = await procs.run([*git_tool._confined("/bin/sh", (fd,), str(tmp_path / "private"), wall=True), "-c", script],
                                   cwd=tmp_path / "in", env={"PATH": "/usr/bin:/bin"}, keep=1_000, fds=(fd,))
        finally:
            os.close(fd)
        return done.out + "".join(["denied"] if "ermission denied" in done.err else [])
    for path, says in (("file", "in"), ("../private/file", "private"), ("../out/file", "denied"), ("link", "denied"),
                       ("/etc/passwd", "denied"), ("/proc/self/environ", "denied")):
        assert await said(f"read -r x < {path}; echo -n $x") == says, path
    for path, says in (("../private/new", "written"), ("new", "denied"), ("../out/new", "denied"), ("file", "denied")):
        assert await said(f"echo x > {path} && echo -n written") == says, path
    for name in ("in", "private"):
        shutil.copy("/usr/bin/env", tmp_path / name / "program")
    # Some systems have programs beside the libraries, some all.
    for other in ("/usr/bin/env", "/usr/lib/git-core/git", "./program", "../private/program"):
        if other.startswith(".") or os.path.exists(other):
            assert await said(f"{other} --version") == "denied", other
    assert await said("ulimit -v") == f"{git_tool.MEMORY // 1024}\n"


@needs_wall
@pytest.mark.parametrize("what, instead, code", [
    (" 444,", " 9444,", confine.NO_LANDLOCK), ("c_size_t(8)", "c_size_t(1)", 1), (" 445,", " 9445,", 1), (" 446,", " 9446,", 1)])
def test_if_the_wall_cannot_be_put_up_nothing_is_started(tmp_path, what, instead, code):
    """With calls that no kernel has, or takes. Only the first says that there is no Landlock."""
    text = Path(confine.__file__).read_text()
    assert text.count(what) == 1
    (tmp_path / "confine.py").write_text(text.replace(what, instead))
    done = subprocess.run([sys.executable, "-I", "-S", tmp_path / "confine.py", "wall", str(git_tool.MEMORY), "",
                           tmp_path, shutil.which("git") or "", "--version"], capture_output=True, text=True, check=False)
    assert (done.returncode, done.stdout) == (code, "") and "Landlock: " in done.stderr


async def test_git_gets_only_so_much_memory(either, repo, monkeypatch):
    monkeypatch.setattr(git_tool, "MEMORY", 120_000_000)
    with open(repo / "long.txt", "wb") as file:
        file.truncate(200_000_000)  # takes no room
    assert "?? long.txt" in await ok(either, "status", "-s")
    sh(repo, "add", "-N", "long.txt")
    result = await git(either, "diff", "--", "long.txt")
    assert (result.status, result.reason) == ("failed", "git diff: that takes more memory than this server gives it")


async def test_all_parts_of_an_index_have_one_limit(tools, repo, monkeypatch, temporary):
    sh(repo, "update-index", "--split-index")
    [part] = (repo / ".git").glob("sharedindex.*")
    size = (repo / ".git/index").stat().st_size + part.stat().st_size
    for number in range(3):  # older ones, that git has not removed yet
        with open(repo / f".git/sharedindex.{number:040x}", "wb") as file:
            file.truncate(size)
    monkeypatch.setattr(git_tool, "MAX_INDEX", size)
    assert await ok(tools, "status", "-s") == "" and "docs/x.md" in await ok(tools, "ls-files")
    monkeypatch.setattr(git_tool, "MAX_INDEX", size - 1)
    result = await git(tools, "status")
    assert result.status == "denied" and "sharedindex" in result.reason and "is too large" in result.reason


@pytest.mark.parametrize("kind", ["sha1", "sha256"])
def test_the_part_that_an_index_names_is_found_wherever_it_stands(repo, tmp_path, kind):
    """The index is read a part at a time, and a name in it can end in "link"."""
    size = {"sha1": 20, "sha256": 32}[kind]
    ids = [bytes([number]) * size for number in (1, 2, 3)]
    for one in ids:
        (repo / f".git/sharedindex.{one.hex()}").write_text("")
    folders, stop = git_tool._Folders(LocalTools(Config(roots=(repo,))).paths), threading.Event()
    try:
        folder = folders.open(repo / ".git")
        for before in (0, *range((1 << 20) - 60, (1 << 20) + 5)):
            index = b"x" * before + b"a/link\0link\0\0\0\x40" + ids[1] + b"y" * 30
            (repo / ".git/index").write_bytes(index)
            (private := tmp_path / f"{kind}{before}").mkdir()
            git_tool._copy_index(folder, private, stop)
            assert sorted(one.name for one in private.iterdir()) == ["index", f"sharedindex.{ids[1].hex()}"], before
            assert (private / "index").read_bytes() == index
            shutil.rmtree(private)
        (repo / ".git/index").write_bytes(index + b"link\0\0\0\x40" + ids[2])
        (private := tmp_path / kind).mkdir()
        with pytest.raises(git_tool.Refused, match="too many parts"):
            git_tool._copy_index(folder, private, stop)
    finally:
        folders.close()


async def test_settings_and_branches_are_not_read_on_the_loop_nor_for_long(tools, repo, monkeypatch):
    threads, real = set(), git_tool._Repository._ours

    def ours(self, listed):
        threads.add(threading.current_thread())
        return real(self, listed)
    monkeypatch.setattr(git_tool._Repository, "_ours", ours)
    await ok(tools, "log", "-1")
    assert threads and threading.current_thread() not in threads
    # A name may have wide spaces in it, and what follows it may be spaces.
    began = time.process_time()
    for end in ("x", " x"):
        (repo / ".git/HEAD").write_text("ref: refs/heads/" + "\u2003" * 330_000 + end)
        assert "no HEAD" in (await git(tools, "log", "-1")).reason
    assert time.process_time() - began < 2


async def test_where_there_is_no_wall(tools, repo, tmp_path, monkeypatch):
    monkeypatch.setattr(git_tool.sys, "platform", "darwin")
    git_tool.starts.cache_clear()
    try:
        without = LocalTools(Config(roots=(repo,)))
        none = LocalTools(Config(roots=(repo,), git_needs_landlock=True))
    finally:
        git_tool.starts.cache_clear()
    assert without.no_wall == "only Linux has it" and "both" in await ok(without, "log")
    assert "git" not in none.names and (await git(none, "log")).status == "denied"
    assert (none.no_git, none.no_wall) == ("git_needs_landlock is set, and there is none: only Linux has it", "")
    # If it was there at the start and is not now, nothing is started.
    (tmp_path / "confine.py").write_text('raise OSError(38, "Landlock: Function not implemented")\n')
    monkeypatch.setattr(git_tool.confine, "__file__", str(tmp_path / "confine.py"))
    result = await git(tools, "log")
    assert (result.status, result.reason) == ("failed", "it could not be kept to this repository, so it was not started")


@pytest.mark.skipif(sys.platform != "linux", reason="there is only Landlock on Linux")
async def test_only_where_there_is_no_landlock_git_runs_without_it(repo, monkeypatch):
    """One failure can be a slow start; two are no reason to do without a wall."""
    real, tries = subprocess.run, []

    def run(argv, **more):
        if "wall" not in argv:
            return real(argv, **more)
        if isinstance(end := tries.pop(0), Exception):
            raise end
        return subprocess.CompletedProcess(argv, end, "", f"it said {end}\n")
    monkeypatch.setattr(git_tool.subprocess, "run", run)
    none, slow = confine.NO_LANDLOCK, subprocess.TimeoutExpired("git", 30)
    without = "git_needs_landlock is set, and there is none: "
    git_tool.starts.cache_clear()
    try:
        for ends, needs, no_wall, no_git in (
                ([slow, slow], False, "", "git does not start behind Landlock (TimeoutExpired). If the git on the PATH is a "
                 "script, or has its libraries in a folder of its own, put another one first. If this is a container, its "
                 "seccomp profile has to allow the landlock_* calls"),
                ([1, 1], True, "", "git does not start behind Landlock (it said 1). "),
                ([1, slow], False, "", "git does not start behind Landlock (TimeoutExpired). "),
                ([slow, 0], False, "", ""), ([1, 0], True, "", ""), ([0], False, "", ""),
                ([none], False, f"it said {none}", ""), ([none], True, "", f"{without}it said {none}"),
                ([1, none], False, f"it said {none}", "")):
            tries[:] = ends
            tools = LocalTools(Config(roots=(repo,), git_needs_landlock=needs))
            assert tries == [] and tools.no_wall == no_wall, ends
            assert tools.no_git.startswith(no_git) and bool(tools.no_git) == bool(no_git) == ("git" not in tools.names), ends
            if ends[-1] in (0, none):  # only what went wrong is not kept
                git_tool.starts.cache_clear()
    finally:
        git_tool.starts.cache_clear()


async def test_what_follows_what(repo, tmp_path):
    copy = tmp_path / "copy"
    sh(tmp_path, "clone", "-q", str(repo), str(copy))
    sh(copy, "commit", "-q", "--allow-empty", "-m", "mine")
    tools = LocalTools(Config(roots=(copy,)))
    assert (await ok(tools, "status", "-sb")).splitlines()[0] == "## main...origin/main [ahead 1]"
    assert "[origin/main: ahead 1] mine" in await ok(tools, "branch", "-vv")
    assert [line[8:] for line in (await ok(tools, "log", "--oneline", "@{u}..")).splitlines()] == ["mine"]
    assert "origin/HEAD -> origin/main" in await ok(tools, "branch", "-r")
    # An address can have a token in it, and is not needed.
    sh(copy, "config", "branch.main.remote", f"https://{SECRET}@example.com/x")
    for args in (["status", "-sb"], ["branch", "-vv"], ["log", "@{u}.."]):
        result = await git(tools, *args)
        assert SECRET not in result.text + result.reason


async def test_earlier_places_and_the_stash(tools, repo):
    (repo / "a.py").write_text("put away\n")
    sh(repo, "stash")
    assert "+put away" in await ok(tools, "diff", "stash@{0}^", "stash@{0}")
    sh(repo, "reset", "-q", "--hard", "HEAD~1")
    assert "only the secret" in await ok(tools, "log", "-1", "ORIG_HEAD")
    assert "only the secret" in await ok(tools, "log", "-1", "HEAD@{1}")
    assert "both" in await ok(tools, "log", "-1", "HEAD")


async def test_a_merge_that_is_not_finished(tools, repo):
    sh(repo, "checkout", "-qb", "side", "HEAD~2")
    (repo / "a.py").write_text("side\n")
    sh(repo, "commit", "-qam", "side")
    subprocess.run(["git", "merge", "main"], cwd=repo, env=ENV, capture_output=True, check=False)
    text = await ok(tools, "status")
    assert "You have unmerged paths" in text and "git add" not in text  # no advice for what it cannot do
    assert "only the secret" in await ok(tools, "log", "-1", "MERGE_HEAD")
    sh(repo, "merge", "--abort")
    subprocess.run(["git", "rebase", "main"], cwd=repo, env=ENV, capture_output=True, check=False)
    assert (await ok(tools, "status", "-s")).splitlines() == ["[under way in this repository: a rebase]", "UU a.py"]
    assert "under way" not in await ok(tools, "log") + await ok(tools, "diff")
    sh(repo, "rebase", "--abort")
    sh(repo, "bisect", "start")
    assert (await ok(tools, "status", "-sb")).splitlines() == ["[under way in this repository: a bisect]", "## side"]


async def test_branches_in_one_file_and_beside_it(tools, repo):
    sh(repo, "branch", "old", "HEAD~1")
    sh(repo, "tag", "-am", "note", "v1", "HEAD~2")
    sh(repo, "pack-refs", "--all")
    sh(repo, "branch", "-f", "old", "HEAD~2")  # newer than what is packed
    sh(repo, "branch", "feature/deep/one", "HEAD")
    sh(repo, "branch", 'say-"hi"', "HEAD")
    assert "start" in await ok(tools, "log", "-1", "old") and "start" in await ok(tools, "log", "-1", "v1")
    names = ["feature/deep/one", "*", "main", "old", 'say-"hi"']
    (repo / ".git/refs/heads/new.lock").write_text("")  # no branch, for git neither
    assert (await ok(tools, "branch")).split() == names
    (repo / ".git/refs/heads/link").symlink_to("main")
    os.mkfifo(repo / ".git/refs/heads/pipe")
    (repo / ".git/refs/heads/odd").write_text("no id\n")
    for name in ("bad..name", "two\nlines"):
        (repo / ".git/refs/heads" / name).write_text(sh(repo, "rev-parse", "main") + "\n")
    note, _, rest = (await ok(tools, "branch")).partition("\n")
    assert note == "[branches and tags that cannot be read: 5]" and rest.split() == names
    assert (await ok(tools, "log", "-1", "--format=%s")).splitlines() == [note, "only the secret"]
    assert await ok(tools, "diff") == ""


async def test_a_long_branch_name(tools, repo):
    long, longer = "/".join(["n" * 240] * 4), "/".join(["m" * 240] * 5)
    sh(repo, "checkout", "-q", "-b", long)
    sh(repo, "branch", longer)
    sh(repo, "branch", "--set-upstream-to", "main")
    sh(repo, "commit", "-q", "--allow-empty", "-m", "on it")
    note = "[branches and tags that cannot be read: 1]\n"
    for _ in range(2):
        assert await ok(tools, "branch") == f"{note}  main\n* {long}\n"
        assert await ok(tools, "log", "--format=%s", f"main..{long}") == f"{note}on it\n"
        assert await ok(tools, "status", "-sb") == f"{note}## {long}...main [ahead 1]\n"
        assert (await git(tools, "log", longer)).status == "failed"
        sh(repo, "pack-refs", "--all")


@pytest.mark.parametrize("damage", ["", "not an id\n", "ref: refs/heads/two words\n"])
async def test_a_damaged_branch_is_not_answered_with_an_older_commit(tools, repo, damage):
    """git leaves an empty file if the machine stops at the wrong moment."""
    sh(repo, "branch", "x")
    sh(repo, "pack-refs", "--all")
    (repo / ".git/refs/heads/x").write_text(damage)
    result = await git(tools, "log", "x")
    assert result.status == "failed" and "'x' is not a commit, branch or tag (1 here cannot be read)" in result.reason
    assert (await ok(tools, "branch")).splitlines()[1:] == ["* main"]
    assert "only the secret" in await ok(tools, "log", "-1", "main")
    # The same for the branch it is on. git fails there too, only `status` says that nothing was committed yet.
    (repo / ".git/refs/heads/main").write_text(damage)
    for args in (["log"], ["log", "HEAD"], ["diff", "HEAD"], ["branch"], ["log", "--all"]):
        assert (await git(tools, *args)).status == "failed", args
    assert (await ok(tools, "status")).startswith("[branches and tags that cannot be read: 2]\n")


async def test_branches_in_a_folder_that_cannot_be_read(tools, repo):
    (repo / ".git/elsewhere").mkdir()
    (repo / ".git/refs/remotes").symlink_to("../elsewhere")
    assert "cannot be read: 1]" in await ok(tools, "branch", "-a")
    shutil.rmtree(repo / ".git/refs")
    (repo / ".git/refs").symlink_to("elsewhere")
    result = await git(tools, "branch")
    assert (result.status, result.reason) == ("denied", "the repository's refs cannot be read as a folder")


async def test_after_a_fetch_of_many_branches(tools, repo):
    """There is a line for each. git takes the first, so nothing else is read."""
    old, new = sh(repo, "rev-parse", "HEAD~1"), sh(repo, "rev-parse", "HEAD")
    line = "{}\tnot-for-merge\tbranch 'feature/{:06}' of https://example.com/somebody/project\n"
    text = line.format(old, 0) + "".join(line.format(new, number) for number in range(1, 15_000))
    assert len(text) > git_tool.MAX_SMALL
    (repo / ".git/FETCH_HEAD").write_text(text)
    assert await ok(tools, "log", "-1", "--format=%s") == "only the secret\n"
    assert await ok(tools, "log", "-1", "--format=%s", "FETCH_HEAD") == "both\n"


@pytest.mark.parametrize("name, most, args, says", [
    ("MAX_REFS", 5, ["log", "-1"], "branches and tags"), ("MAX_INDEX", 10, ["status"], "index is too large"),
    ("MAX_OBJECT_FILES", 5, ["log", "-1"], "git gc"), ("MAX_ALTERNATES", 1, ["log", "-1"], "in too many places"),
    ("MAX_POINTERS", 5, ["log", "-1"], "point to another"), ("MAX_NAMES", 50, ["status"], "index is too large"),
    ("MAX_ENTRIES", 3, ["log", "-1"], "too many files in one folder"), ("MAX_FILE", 60, ["log", "-1"], "logs/HEAD is too large"),
    ("MAX_SMALL", 50, ["log", "-1"], "config is too large"), ("MAX_SMALL", 10, ["log", "-1"], "HEAD is too large")])
async def test_too_much_to_copy(tools, repo, monkeypatch, temporary, name, most, args, says):
    for branch in ("b", "c", "d", "e", "f"):
        sh(repo, "branch", branch)
    for remote in ("one", "two"):
        sh(repo, "symbolic-ref", f"refs/remotes/{remote}/HEAD", "refs/heads/main")
    (repo / ".git/objects/info/alternates").write_text("# a/../../../../..\n\n../objects\n../objects\n")
    assert (await git(tools, *args)).status == "ok"
    monkeypatch.setattr(git_tool, name, most)
    result = await git(tools, *args)
    assert result.status == "denied" and says in result.reason, result
    if name == "MAX_REFS":
        sh(repo, "pack-refs", "--all")
        assert says in (await git(tools, *args)).reason
    assert list(temporary.iterdir()) == []


async def test_a_long_list_of_objects_elsewhere_does_not_hold_up_the_others(repo, tmp_path):
    tools = LocalTools(Config(roots=(repo, make(tmp_path / "other"))))
    (repo / ".git/objects/info/alternates").write_text("".join(f"{i:05d}\n" for i in range(155_000)))
    results = await asyncio.wait_for(asyncio.gather(*(git(tools, "log", "-1") for _ in range(10))), 60)
    assert all("in too many places" in result.reason for result in results)
    assert "only the secret" in await ok(tools, "log", "-1", cwd=str(tmp_path / "other"))


@pytest.mark.parametrize("where", [".git", "commondir", "core.worktree", "alternates"])
@pytest.mark.parametrize("path, says", [("a/" * 2_100, "longer than 4096 characters"), ("l0", "more than 40 links")])
async def test_a_path_without_an_end_is_not_followed(tools, repo, where, path, says):
    links = repo / "links"
    links.mkdir()
    for number in range(41):
        (links / f"l{number}").symlink_to(f"l{number + 1}")
    path = f"{links}/{path}"
    if where == ".git":
        (repo / "docs/.git").write_text(f"gitdir: {path}\n")
    elif where == "core.worktree":
        sh(repo, "config", "core.worktree", path)
    else:
        (repo / ".git" / ("objects/info/alternates" if where == "alternates" else where)).write_text(f"{path}\n")
    result = await git(tools, "log", cwd="docs")
    assert result.status == "failed" and result.reason in (
        f"that path is {says}" if "longer" in says else f"that path leads through {says}", ".git does not lead to a repository")
    assert (result.reason[:4] == ".git") == (where == "commondir")


async def test_links_with_long_targets_do_not_hold_up_the_others(repo, tmp_path):
    """A clone brings such links along. This is how much the process works between two
    turns of the event loop, in seconds of its own: about 0.1 s, and the limit is wide."""
    deep = "x/" * 2_000
    for number in range(39):
        (repo / f"l{number}").symlink_to(f"l{number + 1}/{deep}")
    (repo / "l39").mkdir()
    stops = [0.0]

    async def tick():
        last = time.process_time()
        while True:
            await asyncio.sleep(0.005)
            stops.append((now := time.process_time()) - last)
            last = now
    tools = LocalTools(Config(roots=(repo, make(tmp_path / "other"))))
    ticking = asyncio.create_task(tick())
    try:
        for tool, args in (("read", {"path": "l0"}), ("list", {"path": "l0"}), ("search", {"pattern": "x", "path": "l0"}),
                           ("git", {"args": ["blame", "a.py"], "cwd": "l0"})):
            result = await tools.call(ToolCall(tool, args, "g", "n", None, ""))
            assert result.status != "ok" and ("characters" in result.reason or tool not in tools.names), result
        (repo / ".git/objects/info/alternates").write_text(f"{repo}/l0\n")
        assert "characters" in (await git(tools, "log")).reason
        (repo / "docs/.git").write_text(f"gitdir: {repo}/l0\n")
        assert (await git(tools, "log", cwd="docs")).status == "failed"
    finally:
        ticking.cancel()
    assert max(stops) < 1, stops


class After(threading.Event):
    """Set once it was looked at `looks` times."""

    def __init__(self, looks: int) -> None:
        super().__init__()
        self.left = looks

    def is_set(self) -> bool:
        self.left -= 1
        return self.left < 0


def test_what_can_be_long_looks_at_stop_each_time(repo, tmp_path, monkeypatch):
    """A thread cannot be stopped from outside, and there are few of them.
    Whenever the call is stopped, at most two more things are looked at."""
    looked, most, stop = [], 0, threading.Event()
    for name in ("text", "file", "entries"):
        def spy(self, at="", *more, real=getattr(git_tool._Folder, name)):
            looked.append(at)
            if len(looked) == most:
                stop.set()
            return real(self, at, *more)
        monkeypatch.setattr(git_tool._Folder, name, spy)
    for number in range(50):
        (repo / f".git/refs/heads/b{number}").write_text("a" * 40)
        (repo / f".git/refs/x{number}").mkdir()
        (repo / f".git/objects/x{number}").mkdir()
        (repo / f".git/sharedindex.{number:040x}").write_text("")
    (repo / ".git/packed-refs").write_text("".join(f"{'b' * 40} refs/tags/t{i}\n" for i in range(50)))
    folders = git_tool._Folders(LocalTools(Config(roots=(repo,))).paths)
    try:
        found = git_tool._find(folders, folders.paths.find("."))
        for work in (lambda private, stop: git_tool._copy_refs(found.common, private, stop),
                     lambda private, stop: git_tool._copy_index(found.git, private, stop),
                     lambda private, stop: git_tool._objects(folders, found, stop)):
            for most in range(1, 110, 3):
                looked.clear()
                stop.clear()
                (private := tmp_path / f"p{time.monotonic_ns()}").mkdir()
                work(private, stop)
                assert len(looked) <= most + 2, (most, looked)
        assert [len([*found.common.lines("packed-refs", After(looks))]) for looks in (0, 5, 90)] == [0, 5, 50]
    finally:
        folders.close()


async def test_a_large_index_does_not_need_its_size_in_memory(tools, repo, monkeypatch):
    """Eight calls at once would each have all of its names, more than once."""
    monkeypatch.setattr(git_tool, "MAX_FILE", 1_000_000)  # as much is set aside for any long file
    blob = sh(repo, "rev-parse", "HEAD:a.py")
    entries = "".join(f"100644 {blob} 0\tfolder/{'x' * 100}/{number:05}\n" for number in range(60_000))
    subprocess.run(["git", "update-index", "--index-info"], cwd=repo, env=ENV, input=entries, text=True, check=True)
    tracemalloc.start()
    try:
        assert await ok(tools, "ls-files", "docs") == "docs/x.md\n"
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert most < 5_000_000 < len(entries)


@pytest.mark.parametrize("size", [1, 7, 1_000])
def test_the_names_in_an_index_are_looked_through_as_they_come(tmp_path, monkeypatch, size):
    """However the pieces are cut, and none of it is kept."""
    def look(listed: bytes) -> tuple[git_tool._Names, int]:
        names, more = git_tool._Names(), True
        for at in range(0, len(listed), size):
            assert more or names.refused
            if not (more := names(listed[at:at + size])):
                return names, at
        return names, len(listed)
    plain, module = f"100644 {'a' * 40} 0\tsome/name\0".encode(), f"160000 {'b' * 40} 0\tlib/s\xf6b\0".encode("latin-1")
    names, _ = look(plain * 20 + module + plain + module.replace(b"lib", b"gone"))
    assert names.refused == "" and names.submodules == [os.fsdecode(b"lib/s\xf6b"), os.fsdecode(b"gone/s\xf6b")]
    (tmp_path / names.submodules[0]).mkdir(parents=True)
    (tmp_path / names.submodules[0] / ".git").write_text("")
    assert names.there(tmp_path, threading.Event()) == names.submodules[:1] and names.there(tmp_path, After(0)) == []
    for bad in (b"../name", b"a/../b", b"/a", b"a/.GIT/b", b"a//b", b"a/."):
        names, at = look(plain * 20 + plain.replace(b"some/name", bad) + plain * 200)
        assert "is no path inside it" in names.refused and at < len(plain) * 21 + size, bad
    monkeypatch.setattr(git_tool, "MAX_LINE", 2_000)
    names, at = look(plain + plain.replace(b"name", b"n" * 9_000) + plain)
    assert "too long for a path" in names.refused and at < 4_000
    monkeypatch.setattr(git_tool, "MAX_NAMES", 3_000)
    names, at = look(plain * 200)
    assert names.refused == "the repository's index is too large" and at < 4_000
    monkeypatch.setattr(git_tool, "MAX_SUBMODULES", 2)
    names, at = look(module * 200)
    assert names.refused == "this repository has more than 2 submodules" and at < 1_100


def test_lines_as_long_as_one_likes(repo):
    folders = git_tool._Folders(LocalTools(Config(roots=(repo,))).paths)
    try:
        folder, stop = folders.open(repo), threading.Event()
        long = "x" * (git_tool.MAX_LINE + 5)
        for text, lines in (("", []), ("a", ["a"]), ("a\n\nb\n", ["a", "", "b"]), ("a\r\u2028b\n", ["a\r\u2028b"]),
                            (f"{long}\nb\n{long}", [long[:-5], "b", long[:-5]]), (long[:-6] + "\nb", [long[:-6], "b"])):
            (repo / "long").write_text(text, newline="")
            assert [*folder.lines("long", stop)] == lines
        assert [*folder.lines("nothing", stop)] == []
    finally:
        folders.close()


async def test_other_kinds_of_repository(repo, tmp_path):
    new = tmp_path / "new"
    subprocess.run(["git", "init", "-q", "-b", "main", "--object-format=sha256", str(new)], env=ENV, check=True)
    (new / "a").write_text("1\n")
    tools = LocalTools(Config(roots=(new,)))
    assert await ok(tools, "status", "-s") == "?? a\n"  # no commit yet, and no index
    sh(new, "add", "-A")
    sh(new, "commit", "-qm", "long ids")
    assert len((await ok(tools, "log", "--format=%H")).strip()) == 64
    assert await ok(tools, "status", "-s") == ""

    sh(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(tmp_path / "shallow"))
    assert len((await ok(LocalTools(Config(roots=(tmp_path / "shallow",))), "log", "--oneline")).splitlines()) == 1

    sh(repo, "update-index", "--split-index")
    assert list((repo / ".git").glob("sharedindex.*"))
    tools = LocalTools(Config(roots=(repo,)))
    assert await ok(tools, "status", "-s") == "" and "docs/x.md" in await ok(tools, "ls-files")


@pytest.mark.parametrize("key, value, says", [
    ("extensions.refStorage", "reftable", "format"), ("extensions.somethingNew", "1", "somethingnew"),
    ("core.bare", "true", "bare"), ("core.worktree", "/", "core.worktree"),
])
async def test_repositories_it_does_not_read(tools, repo, key, value, says):
    with open(repo / ".git/config", "a") as config:
        section, _, name = key.partition(".")
        config.write(f"[{section}]\n\t{name} = {value}\n")
    result = await git(tools, "log", "-1")
    assert result.status in ("denied", "failed") and says in result.reason and not result.text


async def test_a_few_settings_are_taken_over(tools, repo):
    (repo / "a.py").chmod(0o755)
    assert await ok(tools, "status", "-s") == " M a.py\n"
    sh(repo, "config", "core.fileMode", "false")
    assert await ok(tools, "status", "-s") == ""
    # Nor does a value get in that is none.
    with open(repo / ".git/config", "a") as config:
        config.write('[core]\n\tfileMode = "false\\n[status]\\n\\tshort = true"\n')
    assert await ok(tools, "status", "-s") == " M a.py\n"
    assert "On branch main" in await ok(tools, "status")
    (repo / ".git/info/exclude").write_text("*.log\n")
    (repo / "x.log").write_text("")
    assert "x.log" not in await ok(tools, "status", "-s")
    (repo / ".git/config").write_text("[core\n")
    assert "config cannot be read" in (await git(tools, "log")).reason


async def test_its_own_words_for_what_went_wrong(tools, repo, tmp_path):
    sh(repo, "checkout", "-q", "--orphan", "alone")
    sh(repo, "commit", "-qm", "alone")
    for args, says in (
            (["show", "HEAD:nope"], "no such file"), (["blame", "-L", "50,60", "a.py"], "only 2 lines"),
            (["blame", "HEAD", "--", "nope"], "no such file"), (["diff", "main...alone"], "no common ancestor"),
            (["log", "--follow"], "exactly one path"), (["blame", "-L", "0,3", "a.py"], "from 1"),
            (["log", "--grep=["], "no regular expression"), (["log", "--author=["], "no regular expression"),
            (["diff", "--merge-base"], "do not go together"), (["log", "--graph", "--reverse"], "do not go together")):
        result = await git(tools, *args)
        assert result.status == "failed" and says in result.reason, (args, result)
    for revision, args in (("main~2", ["blame", "main", "a.py"]), ("HEAD", ["show", "HEAD:a.py"])):
        blob = sh(repo, "rev-parse", f"{revision}:a.py")
        (repo / ".git/objects" / blob[:2] / blob[2:]).unlink()
        result = await git(tools, *args)
        assert result.status == "failed" and "missing" in result.reason, args
    assert "lacks its contents" in (await git(tools, "blame", "HEAD", "a.py")).reason
    (repo / ".git/index").write_text("something else\n")
    result = await git(tools, "status")
    assert (result.status, result.reason) == ("failed", "the repository's index cannot be read")
    sh(tmp_path, "init", "-q", "new")
    result = await git(LocalTools(Config(roots=(tmp_path / "new",))), "log")
    assert (result.status, result.reason) == ("failed", "git log: there are no commits yet")


async def test_words_of_gits_that_are_not_known_are_not_passed_on(tools, monkeypatch):
    """They can quote any file."""
    monkeypatch.setattr(git_tool, "_SAYS", ())
    result = await git(tools, "show", "HEAD:nope")
    assert (result.status, result.text, result.reason) == ("failed", "", "git show ended with exit 128")


@pytest.mark.parametrize("args", [
    ["--format=%h %<(20,trunc)%an %ad"], ["--pretty=format:%C(auto)%h%x09%s%n"], ["--format=fuller"],
    ["--pretty", "oneline"], ["--date=short"], ["--date=format:%Y-%m-%d %H:%M"], ["--date=iso-local"],
    ["--format=%w(72,2,4)%b."], ["--format=100%% %s"], ["--diff-filter=AM", "--name-status"],
])
async def test_formats(tools, args):
    assert await ok(tools, "log", "-2", *args)


@pytest.mark.parametrize("args", [
    ["--format=%<(9999999)%an"], ["--format=%w(99999999)%b"], ["--date=format:%99999999d"], ["--date=format:%_9999d"],
    ["--format=mine"], ["--date=mine"], ["--format=%"], ["--diff-filter=Q"], [r"--grep=\(a*\)*\1b"],
])
async def test_formats_that_are_refused(tools, args):
    assert (await git(tools, "log", "-1", *args)).status == "denied"


async def test_a_path_from_where_one_is(tools):
    assert await ok(tools, "show", "HEAD:./x.md", cwd="docs") == "x\n"
    assert await ok(tools, "show", "HEAD:../a.py", cwd="docs") == "first\nsecond\n"
    assert await ok(tools, "show", "HEAD:docs/x.md", cwd="docs") == "x\n"
    assert (await git(tools, "show", "HEAD:../.env", cwd="docs")).status == "denied"


@pytest.fixture
def temporary(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def at_work_in(folder: Path) -> list[str]:
    """The programs that run in `folder`, whoever started them."""
    found = []
    for one in Path("/proc").iterdir():
        try:
            if one.name.isdigit() and Path(os.readlink(one / "cwd")).is_relative_to(folder):
                found.append((one / "cmdline").read_text())
        except OSError:
            continue
    return found


@pytest.mark.skipif(not Path("/proc/self/cwd").exists(), reason="needs /proc")
async def test_pipes_where_git_looks_for_a_file(tools, repo, temporary):
    """git opens a .gitignore and waits for someone to write into it."""
    os.mkfifo(repo / ".gitignore")
    sh(repo, "config", "remote.origin.url", f"https://{SECRET}@example.com/x")
    task = asyncio.create_task(git(tools, "status"))
    until = time.monotonic() + 10
    while not any("status" in one for one in at_work_in(repo)):
        assert time.monotonic() < until and not task.done(), "git does not wait here"
        await asyncio.sleep(0.02)
    private = next(temporary.iterdir())
    assert os.stat(private).st_mode & 0o777 == 0o700
    # Nor would the address of a remote stay there if the server were killed now.
    copies = [file for file in private.rglob("*") if file.is_file()]
    assert copies and not any(SECRET.encode() in file.read_bytes() for file in copies)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert at_work_in(repo) == [] and list(temporary.iterdir()) == []

    result = await run_graph({"nodes": [
        {"id": "waits", "tool": "git", "args": {"args": ["status"]}, "timeout_s": 1},
        {"id": "goes", "tool": "git", "args": {"args": ["log", "-1", "--oneline"]}}]}, tools)
    assert [node.status for node in result.run.nodes] == ["timeout", "ok"], result.text
    assert at_work_in(repo) == [] and list(temporary.iterdir()) == []


@pytest.mark.parametrize("name", ["HEAD", "index", "packed-refs", "config", "info/exclude", "shallow", "logs/HEAD",
                                  "FETCH_HEAD", "commondir", "objects/info/alternates", "objects/pack/x.idx"])
async def test_pipes_in_the_repository_are_not_opened(tools, repo, name):
    file = repo / ".git" / name
    file.parent.mkdir(exist_ok=True)
    file.unlink(missing_ok=True)
    os.mkfifo(file)
    result = await asyncio.wait_for(git(tools, "status"), 10)
    assert result.status == "denied", result


async def test_a_git_file_that_leads_nowhere(repo):
    pointer = repo / "pointer"
    pointer.mkdir()
    tools = LocalTools(Config(roots=(repo,)))
    for text, says in (("nothing\n", "does not say where"), ("gitdir: a\0b\n", "a path in it that is none"),
                       ("gitdir: nowhere\n", "does not lead to a repository"), ("gitdir: ../docs\n", "no HEAD")):
        (pointer / ".git").write_text(text)
        result = await git(tools, "log", cwd="pointer")
        assert result.status in ("denied", "failed") and says in result.reason, result
    (pointer / ".git").unlink()
    os.mkfifo(pointer / ".git")
    assert (await asyncio.wait_for(git(tools, "log", cwd="pointer"), 10)).status == "denied"


async def test_its_private_folder_is_gone_after_that(tools, repo, temporary):
    await ok(tools, "status")
    assert (await git(tools, "show", "HEAD:nope")).status == "failed"
    (repo / ".git/HEAD").unlink()
    assert (await git(tools, "log")).status == "failed"
    assert list(temporary.iterdir()) == []


async def test_when_there_is_no_git(repo, tmp_path, monkeypatch):
    for folder in (repo / "docs", repo):
        monkeypatch.setattr(tempfile, "tempdir", str(folder))
        assert "git" not in LocalTools(Config(roots=(repo,))).names
    monkeypatch.undo()
    (tmp_path / "git").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "git").chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(tmp_path))
        tools = LocalTools(Config(roots=(repo,)))
        assert "git" not in tools.names and tools.no_wall == ""
        # A script needs a shell, and behind the wall only git can start.
        assert tools.no_git == "git does not start (exit 1)" if NO_WALL else "put another one first" in tools.no_git
    (repo / "bin").mkdir()
    (repo / "bin/git").write_text("#!/bin/sh\n")
    (repo / "bin/git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{repo}/bin:{os.environ['PATH']}")
    tools = LocalTools(Config(roots=(repo,)))
    assert "git" not in tools.names and (await git(tools, "log")).status == "denied"
