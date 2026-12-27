"""The git tool reads the repository it was given, and starts nothing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from graph_exec import ToolCall
from graph_exec.local.config import Config
from graph_exec.local.git import COMMANDS
from graph_exec.local.tools import LocalTools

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
    assert await ok(tools, "status", "-sb") == "## main\n?? new.txt\n"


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
    sh(repo, "mv", ".env", "config.txt")
    sh(repo, "commit", "-qm", "move")
    assert "-KEY=hunter" not in await ok(tools, "show", "HEAD")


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
    ["branch", "new"], ["branch", "-D", "main"], ["branch", "-m", "x"], ["log", "--output=x"],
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


async def test_a_signature_does_not_start_a_program(tools, repo, tmp_path):
    program = tmp_path / "gpg.sh"
    program.write_text("#!/bin/sh\ncat >/dev/null\n"
                       f"case \"$*\" in *--verify*) touch {tmp_path}/verified;; esac\n"
                       "printf -- '-----BEGIN PGP SIGNATURE-----\\n\\nx\\n-----END PGP SIGNATURE-----\\n'\n"
                       "echo '[GNUPG:] SIG_CREATED ' >&2\n")
    program.chmod(0o755)
    sh(repo, "config", "gpg.program", str(program))
    sh(repo, "config", "log.showSignature", "true")
    sh(repo, "commit", "--allow-empty", "-qSkey", "-m", "signed")
    for args in (["log", "-n", "1"], ["show", "HEAD"], ["show", "-s", "HEAD"]):
        assert "signed" in await ok(tools, *args)
    assert not (tmp_path / "verified").exists()
    sh(repo, "log", "-n", "1")
    assert (tmp_path / "verified").exists(), "nothing to be stopped here"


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


async def test_a_configured_file_is_not_quoted(tools, repo, tmp_path):
    (tmp_path / "private").write_text("hunter2\n")
    sh(repo, "config", "blame.ignoreRevsFile", str(tmp_path / "private"))
    result = await git(tools, "blame", "a.py")
    assert result.status == "failed" and "hunter2" not in result.text + result.reason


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

    # A bare repository among the files is not a repository to work in.
    sh(tmp_path, "clone", "-q", "--bare", str(other), str(repo / "bare"))
    assert (await git(tools, "show", "main:a.py", cwd="bare")).status in ("denied", "failed")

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
