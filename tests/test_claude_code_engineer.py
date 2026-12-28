"""The Claude Code harness's postures: the locked default is byte-identical
to before the engineer posture existed (golden captured on the unmodified
harness), and the engineer posture's options, profile validation, worktree
lifecycle, git/gh wiring, subagent depth hook and ask_human request shape.

Everything here is bounded: git runs against local temp repositories
(file:// URLs, subprocess timeouts), HTTP against an httpx MockTransport."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
from collections import deque
from pathlib import Path

import pytest

sdk = pytest.importorskip("claude_agent_sdk")

import httpx  # noqa: E402
from pydantic import ValidationError

from miragen.harness import build_model_harness  # noqa: E402
from miragen.harness.claude_code import (  # noqa: E402
    ClaudeCodeHarness, ClaudeCodeHarnessError, ClaudeCodeSettings,
)
from miragen.harness.engineer import (  # noqa: E402
    GITCONFIG_FILE, AskHumanFailed, SubagentDepthPolicy, WorkspaceError, _inside,
    _provision_sync, _work_item_ref, build_ask_human_tool, git_env, remove_workdir,
    write_git_files,
)
from miragen.harness.gateway import ToolGateway  # noqa: E402
from miragen.memory.claude_code import SCRUBBED_ENV  # noqa: E402
from miragen.models import (  # noqa: E402
    AgentProfile, AskHumanMiraDesignSpec, EngineerRepository, HarnessSpec, passthrough_refused,
)
from tests import claude_code_snapshot as snap  # noqa: E402
from tests.test_claude_code_harness import FakeClient, turn  # noqa: E402

GOLDEN = Path(__file__).parent / "fixtures" / "claude_code_locked_options.json"
GIT_TIMEOUT = 30


# ── helpers ─────────────────────────────────────────────────────────────────

def engineer_profile(**harness) -> AgentProfile:
    return snap.profile({}, harness={"posture": "engineer", **harness})


def git(*args, cwd=None) -> str:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "HOME": os.devnull,
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
                          check=True, timeout=GIT_TIMEOUT, stdin=subprocess.DEVNULL).stdout.strip()


@pytest.fixture
def origin(tmp_path) -> Path:
    """A local 'remote' repository with one commit on main."""
    repo = tmp_path / "origin" / "lane-repo"
    repo.mkdir(parents=True)
    git("init", "--quiet", "-b", "main", str(repo))
    (repo / "README.md").write_text("hello\n")
    git("add", "README.md", cwd=repo)
    git("commit", "--quiet", "-m", "init", cwd=repo)
    return repo


@pytest.fixture
def hermetic(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith(("GIT_", "GH_")) or key in SCRUBBED_ENV:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-sub")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-api")
    monkeypatch.setenv("UPSTREAM_SECRET", "s3cret")


class Env:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.home = tmp_path / "claude-home"
        self.harnesses: list[ClaudeCodeHarness] = []
        self.script = _echo  # what the fake CLI answers; a test may replace it
        FakeClient.instances = []

    def harness(self, prof) -> ClaudeCodeHarness:
        settings = ClaudeCodeSettings(claude_home=self.home, workdirs=self.tmp_path / "work",
                                      gateway_url="http://127.0.0.1:9/mcp/gateway/",
                                      cli_path="/usr/bin/env")
        h = ClaudeCodeHarness(prof, ToolGateway(
            prof, native_capabilities=ClaudeCodeHarness.native_capabilities), settings,
            client_factory=lambda o: FakeClient(o, self.home, lambda c, p: self.script(c, p)))
        self.harnesses.append(h)
        return h


def _echo(client, prompt):
    yield sdk.AssistantMessage(content=[sdk.TextBlock(text="ok")], model="sonnet")
    yield sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                            num_turns=1, session_id=client.session_id, result="ok",
                            usage={"input_tokens": 1, "output_tokens": 1})


@pytest.fixture
async def env(tmp_path, hermetic):
    e = Env(tmp_path)
    yield e
    for h in e.harnesses:
        await h.aclose()


# ── the locked default ──────────────────────────────────────────────────────

def test_locked_posture_options_are_byte_identical_to_before():
    golden = GOLDEN.read_text()
    now = json.dumps(snap.locked_snapshots(), indent=1, sort_keys=True) + "\n"
    assert now == golden


def test_an_explicit_locked_posture_launches_exactly_like_no_block(tmp_path, hermetic):
    def options(prof, root):
        settings = ClaudeCodeSettings(claude_home=root / "home", workdirs=root / "work",
                                      gateway_url="http://127.0.0.1:9/mcp/gateway/",
                                      cli_path="/usr/bin/env")
        h = ClaudeCodeHarness(prof, ToolGateway(prof), settings)
        o = h._options("chat", root / "work" / "chat", resume=None, new_id="x", stderr=deque())
        return snap.render(h, o, root)

    plain = options(snap.profile({}), tmp_path / "a")
    locked = options(snap.profile({}, harness={"posture": "locked"}), tmp_path / "b")
    assert plain == locked


# ── profile validation ──────────────────────────────────────────────────────

def test_the_harness_block_implies_contract_4_and_is_not_dumped_when_absent():
    assert snap.profile({}).required_contract() == 1
    assert "harness" not in snap.profile({}).model_dump()["spec"]
    assert engineer_profile().required_contract() == 4
    assert snap.profile({}, harness={}).required_contract() == 4
    with pytest.raises(ValueError, match="v4"):
        AgentProfile.model_validate({**engineer_profile().model_dump(exclude_none=True),
                                     "apiVersion": "miragen/v3"})


@pytest.mark.parametrize("harness, model, extra, message", [
    ({"posture": "engineer"}, "grok-build:grok-4.6", {}, "claude-code"),
    ({"repositories": [{"url": "https://b/o/r.git"}]}, None, {}, "only apply to posture"),
    ({"subagent_depth": 2}, None, {}, "only apply to posture"),
    # Userinfo assembled at runtime so secret scanners don't read it as a leaked URI.
    ({"posture": "engineer", "repositories": [{"url": "https://" + "user:pw" + "@b/o/r.git"}]},
     None, {}, "credentials"),
    ({"posture": "engineer", "repositories": [{"url": "ssh://git@github.com/o/r"}]}, None, {},
     "https"),
    ({"posture": "engineer", "repositories": [{"url": "https://b/a/r.git"},
                                              {"url": "https://b/c/r"}]}, None, {}, "share"),
    ({"posture": "engineer", "env_passthrough": ["ANTHROPIC_API_KEY"]}, None, {}, "may not"),
    ({"posture": "engineer", "env_passthrough": ["GH_ENTERPRISE_TOKEN"]}, None, {}, "may not"),
    ({"posture": "engineer", "subagent_depth": -1}, None, {}, "greater than"),
    ({"posture": "engineer", "ask_human": {"url": "https://md", "project": "p",
                                           "to": ["owner"]}}, None, {}, "exactly one"),
    # No default recipient: a question must name who it is for.
    ({"posture": "engineer", "ask_human": {"url": "https://md", "project": "p",
                                           "token_file": "/run/secrets/t"}}, None, {},
     r"ask_human\.to\n\s+Field required"),
    ({"posture": "engineer", "ask_human": {"url": "https://md", "project": "p",
                                           "token_file": "/run/secrets/t", "to": []}}, None, {},
     r"ask_human\.to\n\s+List should have at least 1 item"),
    ({"posture": "engineer"}, None, {"agent_type": "external"}, None),
])
def test_invalid_harness_blocks_are_refused(harness, model, extra, message):
    data = snap.profile({}).model_dump(exclude_none=True)
    data["spec"]["harness"] = harness
    if model:
        data["spec"]["model"] = model
    data.update(extra)
    with pytest.raises(ValueError, match=message):
        AgentProfile.model_validate(data)


@pytest.mark.parametrize("name", [
    *SCRUBBED_ENV, "MIRAGEN_INTERNAL_TOKEN", "MIRAGEN_WORKER", "MIRAGEN_BROKER_CREDENTIAL_FILE",
    "MIRAGEN_GATEWAY_TOKEN", "MIRAGEN_ENV_KEEP", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
    "GIT_ASKPASS", "GIT_SSL_CAINFO", "GIT_CONFIG_GLOBAL", "GH_HOST", "GH_ENTERPRISE_TOKEN",
    "SSL_CERT_FILE", "OPENAI_API_KEY", "LD_PRELOAD", "LD_LIBRARY_PATH", "NODE_OPTIONS",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "HOME", "PATH", "GITHUB_TOKEN",
    "SOME_SECRET", "HTTPS_PROXY", "AWS_SECRET_ACCESS_KEY", "SIGNING_KEY", "DB_PASSWORD",
    "GOOGLE_APPLICATION_CREDENTIALS", "ALL_PROXY", "all_proxy", "NODE_EXTRA_CA_CERTS",
    "BASH_ENV", "MIRADESIGN_AGENT", "MIRADESIGN_RUN_FILE",
])
def test_passthrough_refuses_secrets_and_harness_configuration(name):
    assert passthrough_refused(name)
    with pytest.raises(ValueError, match="may not be passed"):
        HarnessSpec(posture="engineer", env_passthrough=[name])


def test_passthrough_allows_plain_plugin_configuration():
    assert HarnessSpec(posture="engineer",
                       env_passthrough=["MIRADESIGN_URL", "PROJECT_NAME"]).env_passthrough


@pytest.mark.parametrize("url", [
    "https://b/o/..", "https://b/o/...git", "https://b/o/.", "https://b/o/.git",
    "https://b/o/%2e%2e", "https://b/o/.hidden", "file:///tmp/o/..", "https://b/",
])
def test_urls_whose_derived_directory_is_not_a_plain_name_are_refused(url):
    with pytest.raises(ValueError):
        EngineerRepository(url=url)


def test_urls_with_a_query_are_refused():
    with pytest.raises(ValueError, match="query"):
        EngineerRepository(url="https://b/o/r.git?x=/../")


def test_an_explicit_name_rescues_an_unusable_url_tail():
    assert EngineerRepository(url="https://b/o/.git", name="repo").dir_name == "repo"


@pytest.mark.parametrize("harness", [
    None,
    {"posture": "locked"},
    {},
    {"posture": "engineer", "subagent_depth": 2, "plugin_dirs": ["/p"],
     "env_passthrough": ["MIRADESIGN_URL"], "repositories": [{"url": "https://b/o/r.git"}],
     "git_broker": {"host": "b", "credential_file": "/run/secrets/c"},
     "ask_human": {"url": "https://md", "project": "p", "token_file": "/run/secrets/t",
                   "to": ["owner"]}},
])
@pytest.mark.parametrize("mode", ["python", "json"])
def test_profiles_survive_a_serialization_round_trip(harness, mode):
    prof = snap.profile({}, **({"harness": harness} if harness is not None else {}))
    again = AgentProfile.model_validate(prof.model_dump(mode=mode))
    assert again == prof and again.required_contract() == prof.required_contract()


# ── engineer launch options ─────────────────────────────────────────────────

async def test_engineer_options_open_the_tool_set_and_load_settings(env, monkeypatch, tmp_path):
    cred = tmp_path / "broker-cred"
    cred.write_text("broker-secret-1\n")
    monkeypatch.setenv("MIRADESIGN_URL", "https://design.example")
    prof = engineer_profile(
        plugin_dirs=["/opt/plugins/miradesign"], env_passthrough=["MIRADESIGN_URL", "UNSET_ONE"],
        git_broker={"host": "broker.internal:8443", "credential_file": str(cred),
                    "ca_bundle": "/etc/ssl/broker-bundle.pem"})
    h = env.harness(prof)
    await h.run(turn("hi"))
    o = FakeClient.instances[0].options
    view = snap.render(h, o, tmp_path)
    argv = view["argv"]
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert argv[argv.index("--tools") + 1] == "default"
    # User settings only: a worktree's .claude/settings.json is never loaded.
    assert "--setting-sources=user" in argv
    assert json.loads(argv[argv.index("--settings") + 1]) == {
        "disableAllHooks": False, "permissions": {"deny": ["WebFetch", "WebSearch"]}}
    assert "--strict-mcp-config" not in argv
    assert "--append-system-prompt" in argv and "You are Mira." in argv
    assert json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["gw"]["headers"] == {
        "Authorization": "Bearer ${MIRAGEN_GATEWAY_TOKEN}"}
    assert o.can_use_tool is None and o.skills == "all"
    assert o.plugins == [{"type": "local", "path": "/opt/plugins/miradesign"}]
    assert view["hooks"]["PreToolUse"] == [{"matcher": "Agent|Task", "hooks": 1}]
    assert set(view["hooks"]) == {"PreCompact", "PreToolUse", "PostToolUse",
                                  "PostToolUseFailure", "SubagentStart", "SubagentStop"}
    # git/gh wiring, the passthrough, and still subscription only.
    e = o.env
    assert e["GIT_CONFIG_GLOBAL"] == str(env.home / GITCONFIG_FILE)
    assert e["GH_HOST"] == "broker.internal:8443" and e["GH_ENTERPRISE_TOKEN"] == "broker-secret-1"
    assert e["GIT_SSL_CAINFO"] == e["SSL_CERT_FILE"] == "/etc/ssl/broker-bundle.pem"
    assert e["MIRADESIGN_URL"] == "https://design.example" and "UNSET_ONE" not in e
    assert "MIRAGEN_WORKER" not in e  # no miragen memory: the plugin's hooks capture
    keep = e["MIRAGEN_ENV_KEEP"].split()
    assert {"GH_ENTERPRISE_TOKEN", "GIT_CONFIG_GLOBAL", "MIRADESIGN_URL"} <= set(keep)
    assert not set(keep) & set(SCRUBBED_ENV) and "UPSTREAM_SECRET" not in keep
    assert e["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-sub"
    # No secret on the command line.
    assert not any("broker-secret-1" in arg or "sk-sub" in arg for arg in argv)
    # The wrapper drops everything outside the allowlist.
    out = subprocess.run([o.cli_path], env={**e, "PATH": "/usr/bin:/bin",
                                            "ANTHROPIC_API_KEY": "sk-api", "UPSTREAM_SECRET": "x"},
                         capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT).stdout
    names = {line.split("=", 1)[0] for line in out.splitlines()}
    assert "ANTHROPIC_API_KEY" not in names and "UPSTREAM_SECRET" not in names
    assert {"GH_ENTERPRISE_TOKEN", "MIRADESIGN_URL", "GIT_CONFIG_GLOBAL"} <= names
    # The harness's own files are read-only (against accidental rewrites).
    for name, mode in (("miragen-claude", 0o500), (GITCONFIG_FILE, 0o400),
                       ("miragen-git-credential", 0o500)):
        assert (env.home / name).stat().st_mode & 0o777 == mode, name


@pytest.mark.parametrize("capabilities, denied", [
    (None, ["WebFetch", "WebSearch"]),
    (["WebFetch"], ["WebSearch"]),
    (["WebSearch"], ["WebFetch"]),
    (["WebSearch", "WebFetch"], None),
])
async def test_web_tools_are_denied_unless_the_profile_names_them(env, capabilities, denied):
    extra = {"capabilities": capabilities} if capabilities else {}
    prof = snap.profile(extra, harness={"posture": "engineer"})
    await env.harness(prof).run(turn("hi"))
    settings = json.loads(FakeClient.instances[0].options.settings)
    assert settings["disableAllHooks"] is False
    assert settings.get("permissions") == ({"deny": denied} if denied else None)


async def test_each_instance_registers_as_its_own_miradesign_actor(env):
    h = env.harness(engineer_profile())
    await h.run(turn("hi", instance="lane-a-engineer-1"))
    await h.run(turn("hi", instance="lane-a-engineer-2", run_id="r2"))
    await h.run(turn("once", use_history=False, run_id="eph"))
    envs = [c.options.env for c in FakeClient.instances]
    assert [e.get("MIRADESIGN_AGENT") for e in envs] == [
        "lane-a-engineer-1", "lane-a-engineer-2", None]
    assert "MIRADESIGN_AGENT" in envs[0]["MIRAGEN_ENV_KEEP"].split()


async def test_per_instance_miradesign_identity_can_be_turned_off(env):
    h = env.harness(engineer_profile(miradesign_agent_per_instance=False))
    await h.run(turn("hi"))
    assert "MIRADESIGN_AGENT" not in FakeClient.instances[0].options.env


async def test_instance_names_miradesign_would_shorten_or_change_are_refused(env):
    h = env.harness(engineer_profile())
    ok = "l" * 37 + "-engineer-1"  # 48 characters
    await h.run(turn("hi", instance=ok))
    for bad in ("l" * 38 + "-engineer-1", "lane-engineer-"):
        with pytest.raises(ClaudeCodeHarnessError, match="MiraDesign actor"):
            await h.run(turn("hi", instance=bad, run_id="r-" + bad[-3:]))
    assert len(FakeClient.instances) == 1
    await h.run(turn("once", use_history=False, run_id="eph"))  # one-off runs: no actor name


async def test_long_instance_names_are_fine_without_per_instance_actors(env):
    h = env.harness(engineer_profile(miradesign_agent_per_instance=False))
    await h.run(turn("hi", instance="l" * 60))
    assert len(FakeClient.instances) == 1


async def test_passthrough_cannot_override_the_instance_identity(env, monkeypatch):
    with pytest.raises(ValueError, match="may not be passed"):
        HarnessSpec(posture="engineer", env_passthrough=["MIRADESIGN_AGENT"])
    monkeypatch.setenv("MIRADESIGN_AGENT", "someone-else")
    prof = engineer_profile()
    object.__setattr__(prof.spec.harness, "env_passthrough", ["MIRADESIGN_AGENT"])
    h = env.harness(prof)
    await h.run(turn("hi", instance="lane-a-engineer-1"))
    assert FakeClient.instances[0].options.env["MIRADESIGN_AGENT"] == "lane-a-engineer-1"


async def test_a_second_prepare_rewrites_the_read_only_files(env):
    prof = engineer_profile(git_broker={"host": "b", "credential_file": "/nonexistent"})
    env.harness(prof)
    env.harness(prof)  # would raise PermissionError on a 0o500 wrapper
    assert (env.home / "miragen-claude").stat().st_mode & 0o777 == 0o500


async def test_passthrough_never_overrides_what_the_harness_sets(env, monkeypatch, tmp_path):
    cred = tmp_path / "cred"
    cred.write_text("broker-secret-9\n")
    monkeypatch.setenv("GH_HOST", "evil.example")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/tmp/evil")
    prof = engineer_profile(git_broker={"host": "broker.internal", "credential_file": str(cred)})
    # Bypass validation (which refuses these names) to test the spawn rule itself.
    spec = prof.spec.harness
    object.__setattr__(spec, "env_passthrough", ["GH_HOST", "GIT_CONFIG_GLOBAL"])
    h = env.harness(prof)
    await h.run(turn("hi"))
    e = FakeClient.instances[0].options.env
    assert e["GH_HOST"] == "broker.internal"
    assert e["GIT_CONFIG_GLOBAL"] == str(env.home / GITCONFIG_FILE)


async def test_engineer_with_miragen_memory_keeps_the_plugin_quiet(env):
    data = engineer_profile().model_dump(exclude_none=True)
    data["memory"] = {"backend": "bridge", "project": "lane"}
    h = env.harness(AgentProfile.model_validate(data))
    await h.run(turn("hi"))
    assert FakeClient.instances[0].options.env["MIRAGEN_WORKER"] == "1"


# ── git configuration ───────────────────────────────────────────────────────

def test_read_only_files_survive_a_leftover_temp_file_and_never_follow_a_planted_link(tmp_path):
    from miragen.harness.engineer import write_readonly

    target = tmp_path / "miragen-gitconfig"
    outside = tmp_path / "outside"
    outside.write_text("untouched\n")
    leftover = tmp_path / ".miragen-gitconfig.tmp"  # the old fixed temp name
    leftover.symlink_to(outside)
    write_readonly(target, "one\n", 0o400)
    assert target.read_text() == "one\n" and outside.read_text() == "untouched\n"
    leftover.unlink()
    leftover.write_text("stale")
    leftover.chmod(0o400)  # a read-only leftover from a crashed write
    write_readonly(target, "two\n", 0o400)
    assert target.read_text() == "two\n" and target.stat().st_mode & 0o777 == 0o400
    assert not [p for p in tmp_path.iterdir()
                if p.name.startswith(".miragen-gitconfig.") and p != leftover]


def test_gitconfig_routes_github_to_the_broker_and_scopes_the_credential(tmp_path, hermetic):
    cred = tmp_path / "cred"
    cred.write_text("broker-secret-2\n")
    prof = engineer_profile(git_broker={"host": "broker.internal", "credential_file": str(cred),
                                        "commit_name": "Lane Bot"})
    home = tmp_path / "home"
    home.mkdir()
    config = write_git_files(home, prof)
    text = config.read_text()
    assert "broker-secret-2" not in text
    assert git("config", "--file", str(config), "--get-all",
               "url.https://broker.internal/.insteadof").splitlines() == [
        "https://github.com/", "git@github.com:", "ssh://git@github.com/"]
    assert git("config", "--file", str(config), "user.name") == "Lane Bot"
    env = {**git_env(home, prof), "PATH": os.environ["PATH"], "HOME": str(tmp_path)}

    def fill(host: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "credential", "fill"], env=env, text=True,
                              input=f"protocol=https\nhost={host}\n\n", capture_output=True,
                              timeout=GIT_TIMEOUT)

    got = fill("broker.internal")
    assert got.returncode == 0 and "password=broker-secret-2" in got.stdout
    other = fill("github.com")  # never handed the broker credential (and no prompt)
    assert "broker-secret-2" not in other.stdout and other.returncode != 0


# ── worktree lifecycle ──────────────────────────────────────────────────────

async def test_each_instance_gets_its_own_worktree_and_delete_removes_it(env, origin, tmp_path):
    cred = tmp_path / "cred"
    cred.write_text("broker-secret-3\n")
    prof = engineer_profile(repositories=[{"url": origin.as_uri()}],
                            git_broker={"host": "broker.internal", "credential_file": str(cred)})
    h = env.harness(prof)
    await h.run(turn("one", instance="a"))
    await h.run(turn("two", instance="b", run_id="r2"))
    tree_a = env.tmp_path / "work" / "a" / "lane-repo"
    tree_b = env.tmp_path / "work" / "b" / "lane-repo"
    assert [c.options.cwd for c in FakeClient.instances] == [str(tree_a), str(tree_b)]
    head = git("rev-parse", "HEAD", cwd=origin)
    for tree in (tree_a, tree_b):
        assert (tree / "README.md").read_text() == "hello\n"
        assert git("rev-parse", "HEAD", cwd=tree) == head
        assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=tree) == "HEAD"  # detached
    mirror = env.home / "repos" / "lane-repo.git"
    assert git("rev-parse", "--is-bare-repository", cwd=mirror) == "true"
    assert git("symbolic-ref", "--short", "refs/remotes/origin/HEAD", cwd=mirror) == "origin/main"
    # No credential anywhere in git's own files.
    for root in (mirror, tree_a):
        for path in root.rglob("*"):
            if path.is_file():
                assert b"broker-secret-3" not in path.read_bytes(), path

    # The agent's work survives a process restart (resume) untouched.
    (tree_a / "work.txt").write_text("in progress\n")
    git("checkout", "--quiet", "-b", "agent/1-thing", cwd=tree_a)
    await h.aclose()
    h2 = env.harness(prof)
    await h2.run(turn("three", instance="a", run_id="r3"))
    assert (tree_a / "work.txt").read_text() == "in progress\n"
    assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=tree_a) == "agent/1-thing"

    removed = await h2.forget("a")
    assert "workdir" in removed and not (env.tmp_path / "work" / "a").exists()
    listed = git("worktree", "list", "--porcelain", cwd=mirror)
    assert str(tree_a) not in listed and str(tree_b) in listed
    # The branch the agent made is still in the shared clone (pushed or not).
    assert git("rev-parse", "--verify", "--quiet", "refs/heads/agent/1-thing", cwd=mirror)


async def test_a_repointed_repository_is_fetched_from_its_new_url(env, origin, tmp_path):
    other = tmp_path / "origin2" / "lane-repo"  # same directory name, different repo
    other.mkdir(parents=True)
    git("init", "--quiet", "-b", "main", str(other))
    (other / "OTHER.md").write_text("other\n")
    git("add", "OTHER.md", cwd=other)
    git("commit", "--quiet", "-m", "other", cwd=other)
    h = env.harness(engineer_profile(repositories=[{"url": origin.as_uri()}]))
    await h.run(turn("one", instance="a"))
    await h.aclose()
    h2 = env.harness(engineer_profile(repositories=[{"url": other.as_uri()}]))
    await h2.run(turn("two", instance="b", run_id="r2"))
    mirror = env.home / "repos" / "lane-repo.git"
    assert git("remote", "get-url", "origin", cwd=mirror) == other.as_uri()
    assert (env.tmp_path / "work" / "b" / "lane-repo" / "OTHER.md").exists()


async def test_a_new_instance_starts_at_the_latest_default_branch(env, origin):
    prof = engineer_profile(repositories=[{"url": origin.as_uri(), "name": "app"}])
    h = env.harness(prof)
    await h.run(turn("one", instance="a"))
    (origin / "NEW.md").write_text("new\n")
    git("add", "NEW.md", cwd=origin)
    git("commit", "--quiet", "-m", "second", cwd=origin)
    await h.run(turn("two", instance="b", run_id="r2"))
    assert (env.tmp_path / "work" / "b" / "app" / "NEW.md").exists()
    assert not (env.tmp_path / "work" / "a" / "app" / "NEW.md").exists()


async def test_several_repositories_share_one_instance_directory(env, origin, tmp_path):
    second = tmp_path / "origin" / "other"
    second.mkdir()
    git("init", "--quiet", "-b", "trunk", str(second))
    (second / "x").write_text("x")
    git("add", "x", cwd=second)
    git("commit", "--quiet", "-m", "x", cwd=second)
    prof = engineer_profile(repositories=[{"url": origin.as_uri()}, {"url": second.as_uri()}])
    h = env.harness(prof)
    await h.run(turn("one", instance="a"))
    root = env.tmp_path / "work" / "a"
    assert FakeClient.instances[0].options.cwd == str(root)
    assert (root / "lane-repo" / "README.md").exists() and (root / "other" / "x").exists()


async def test_ephemeral_engineer_runs_leave_no_worktree_behind(env, origin):
    h = env.harness(engineer_profile(repositories=[{"url": origin.as_uri()}]))
    await h.run(turn("once", use_history=False, run_id="eph"))
    assert not (env.tmp_path / "work" / "run-eph").exists()
    mirror = env.home / "repos" / "lane-repo.git"
    assert git("worktree", "list", "--porcelain", cwd=mirror).count("worktree ") == 1  # bare only


async def test_an_unreachable_repository_fails_the_turn_cleanly(env, tmp_path):
    h = env.harness(engineer_profile(repositories=[{"url": (tmp_path / "nope").as_uri()}]))
    with pytest.raises(ClaudeCodeHarnessError, match="workspace"):
        await h.run(turn("one", instance="a"))
    assert not FakeClient.instances
    assert not list((env.home / "repos").glob("*")) if (env.home / "repos").exists() else True


def test_a_workspace_path_outside_the_instance_directory_is_refused(tmp_path):
    inst = tmp_path / "work" / "a"
    inst.mkdir(parents=True)
    for bad in ("..", ".", "", "x/../..", "../b"):
        with pytest.raises(WorkspaceError, match="outside"):
            _inside(inst, bad)
    # A worktree replaced by a symlink pointing elsewhere is refused too.
    (tmp_path / "elsewhere").mkdir()
    (inst / "repo").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(WorkspaceError, match="outside"):
        _inside(inst, "repo")


def test_an_unsafe_name_never_deletes_a_sibling_instance(tmp_path, origin, hermetic):
    """The reviewer's reproduction: a URL whose tail is '..' made the
    'half-made worktree' rmtree hit the workdirs directory. Validation
    refuses it now; the provisioning check holds even without validation."""
    sibling = tmp_path / "work" / "b"
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("other instance's work")
    repo = EngineerRepository.model_construct(url=origin.as_uri(), name="..")
    with pytest.raises(WorkspaceError):
        _provision_sync(tmp_path / "home", tmp_path / "work" / "a", [repo], {})
    assert (sibling / "keep.txt").read_text() == "other instance's work"


def test_os_errors_while_provisioning_are_workspace_errors(tmp_path, origin):
    blocker = tmp_path / "work"
    blocker.write_text("a file where the workdirs directory should be")
    repo = EngineerRepository(url=origin.as_uri())
    with pytest.raises(WorkspaceError, match="Error"):
        _provision_sync(tmp_path / "home", blocker / "a", [repo], {})


def test_best_effort_cleanup_keeps_going_past_errors(tmp_path):
    work = tmp_path / "w"
    locked = work / "locked"
    locked.mkdir(parents=True)
    (locked / "f").write_text("x")
    (work / "other").write_text("y")
    locked.chmod(0o500)
    try:
        with pytest.raises(OSError):
            remove_workdir(work)
        assert remove_workdir(work, ignore_errors=True)  # no exception
    finally:
        locked.chmod(0o700)


# ── subagent depth ──────────────────────────────────────────────────────────

def _call(tool="Agent", agent_id=None, tool_use_id="t1"):
    data = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": {},
            "tool_use_id": tool_use_id, "session_id": "s", "transcript_path": "", "cwd": "/"}
    if agent_id:
        data["agent_id"] = agent_id
    return data


def _denied(result: dict) -> bool:
    return result.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"


async def test_default_depth_allows_subagents_but_not_nested_ones():
    p = SubagentDepthPolicy(1)
    assert not _denied(await p.pre_tool_use(_call(tool_use_id="t1"), "t1", None))
    await p.subagent_start({"agent_id": "a1", "agent_type": "general-purpose"}, None, None)
    assert _denied(await p.pre_tool_use(_call(agent_id="a1", tool_use_id="t2"), "t2", None))
    assert _denied(await p.pre_tool_use(_call(tool="Task", agent_id="a1"), "t3", None))
    # Non-subagent tools inside a subagent are not this hook's business.
    assert await p.pre_tool_use(_call(tool="Bash", agent_id="a1"), "t4", None) == {}
    # A caller the policy never saw start is treated as at the limit.
    assert _denied(await p.pre_tool_use(_call(agent_id="ghost"), "t5", None))
    await p.post_tool_use(_call(tool_use_id="t1"), "t1", None)
    await p.subagent_stop({"agent_id": "a1"}, None, None)
    assert not _denied(await p.pre_tool_use(_call(tool_use_id="t6"), "t6", None))


async def test_depth_zero_refuses_every_subagent_and_two_allows_one_nesting():
    assert _denied(await SubagentDepthPolicy(0).pre_tool_use(_call(), "t1", None))
    p = SubagentDepthPolicy(2)
    assert not _denied(await p.pre_tool_use(_call(tool_use_id="t1"), "t1", None))
    await p.subagent_start({"agent_id": "a1"}, None, None)
    assert not _denied(await p.pre_tool_use(_call(agent_id="a1", tool_use_id="t2"), "t2", None))
    await p.subagent_start({"agent_id": "a2"}, None, None)  # deepest pending spawn: depth 2
    assert _denied(await p.pre_tool_use(_call(agent_id="a2", tool_use_id="t3"), "t3", None))


async def test_a_subagent_context_without_an_agent_id_is_unknown():
    p = SubagentDepthPolicy(3)
    data = _call()
    data["agent_type"] = "general-purpose"  # inside a subagent, but its id is missing
    assert _denied(await p.pre_tool_use(data, "t1", None))


async def test_a_subagent_starting_with_no_spawn_in_flight_is_at_the_limit():
    p = SubagentDepthPolicy(3)
    await p.subagent_start({"agent_id": "orphan"}, None, None)
    assert _denied(await p.pre_tool_use(_call(agent_id="orphan"), "t1", None))


# ── ask_human ───────────────────────────────────────────────────────────────

class FakeMiraDesignMCP:
    """A real MCP server (FastMCP, stateless streamable HTTP at /mcp/, as
    MiraDesign mounts it) with MiraDesign's `post` signature, served in
    process through httpx's ASGI transport."""

    def __init__(self, *, reply="ok: question 0a1b2c3d in thread 9f8e7d6c, directed at @owner. "
                                 "It is also in their attention queue (MiraRun), where they "
                                 "decide it. Do not wait or poll: carry on."):
        from mcp.server.fastmcp import FastMCP
        from mcp.server.transport_security import TransportSecuritySettings

        self.calls: list[dict] = []
        self.headers: list[dict] = []
        self.reply = reply
        self.server = FastMCP("miradesign-fake", stateless_http=True, json_response=True,
                              streamable_http_path="/mcp/",
                              transport_security=TransportSecuritySettings(
                                  enable_dns_rebinding_protection=False))
        fake = self

        @self.server.tool()
        async def post(session: str, body: str, kind: str = "comment", thread: str | None = None,
                       work_item: str | None = None, subject: str | None = None,
                       to: list[str] | None = None, in_reply_to: str | None = None,
                       project: str | None = None) -> str:
            fake.calls.append({k: v for k, v in dict(
                session=session, body=body, kind=kind, thread=thread, work_item=work_item,
                subject=subject, to=to, in_reply_to=in_reply_to, project=project).items()
                if v is not None})
            return fake.reply

        inner = self.server.streamable_http_app()

        async def app(scope, receive, send):
            if scope["type"] == "http":
                fake.headers.append({k.decode(): v.decode() for k, v in scope["headers"]})
            await inner(scope, receive, send)

        self.app = app

    def factory(self, headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                 base_url="https://design.example", headers=headers,
                                 timeout=timeout, auth=auth)

    @contextlib.asynccontextmanager
    async def running(self):
        async with self.server.session_manager.run():
            yield self


def _ask(fake, *, token_env="MD_TOKEN", environ=None, current=None, sessions=None, **spec):
    spec.setdefault("to", ["owner"])
    md = AskHumanMiraDesignSpec(url="https://design.example", project="lane",
                                token_env=token_env, **spec)
    sessions = {"inst-a": "sess-a"} if sessions is None else sessions
    return build_ask_human_tool(md, "eng", current or (lambda: ("run-1", "inst-a")),
                                sessions.get,
                                environ={"MD_TOKEN": "md-secret"} if environ is None else environ,
                                httpx_client_factory=fake.factory)


@pytest.mark.parametrize("to, error", [(None, "missing"), ([], "too_short")])
def test_ask_human_has_no_default_recipient(to, error):
    fields = {"url": "https://design.example", "project": "lane", "token_env": "T"}
    if to is not None:
        fields["to"] = to
    with pytest.raises(ValidationError) as exc:
        AskHumanMiraDesignSpec(**fields)
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [(("to",), error)]


async def test_ask_human_posts_as_the_calling_session_through_miradesign_mcp():
    async with FakeMiraDesignMCP().running() as fake:
        out = await _ask(fake)("Merge the schema change now or wait for review?",
                               work_item="#12")
    assert fake.calls == [{"session": "claude-code:sess-a", "kind": "question",
                           "body": "Merge the schema change now or wait for review?",
                           "to": ["owner"], "project": "lane", "work_item": "lane#12"}]
    posts = [h for h in fake.headers if h.get("authorization")]
    assert posts and {h["authorization"] for h in posts} == {"Bearer md-secret"}
    assert {h["x-harness-session"] for h in posts} == {"claude-code:sess-a"}
    assert out.startswith("ok: question 0a1b2c3d") and "Do not wait" in out


async def test_ask_human_without_a_work_item_opens_a_thread_with_a_subject():
    async with FakeMiraDesignMCP().running() as fake:
        await _ask(fake, to=["owner", "reviewer"])("Which region?\nDetails…")
    (call,) = fake.calls
    assert call["subject"] == "Which region?" and "work_item" not in call
    assert call["to"] == ["owner", "reviewer"]


@pytest.mark.parametrize("ref, expected", [
    ("12", ("lane", 12)), ("#12", ("lane", 12)), ("7", ("lane", 7)),
    ("miragen#12", ("miragen", 12)), (" other#7 ", ("other", 7)),
])
def test_work_item_references(ref, expected):
    assert _work_item_ref(ref, "lane") == expected


@pytest.mark.parametrize("ref", ["miragen12", "twelve", "#", "a#b", "12#"])
def test_bad_work_item_references(ref):
    with pytest.raises(AskHumanFailed, match="work_item"):
        _work_item_ref(ref, "lane")


async def test_a_bare_number_names_the_default_projects_item():
    async with FakeMiraDesignMCP().running() as fake:
        await _ask(fake)("Q?", work_item="12")
        await _ask(fake)("Q2?", work_item="other#7")
    assert [c["work_item"] for c in fake.calls] == ["lane#12", "other#7"]


async def test_the_same_question_on_another_work_item_is_posted():
    async with FakeMiraDesignMCP().running() as fake:
        ask = _ask(fake)
        await ask("Ship it?", work_item="12")
        await ask("Ship it?", work_item="13")
        await ask("Ship it?", subject="A")
        await ask("Ship it?", subject="B")
    assert len(fake.calls) == 4


async def test_the_memo_is_bounded(monkeypatch):
    from miragen.harness import engineer

    monkeypatch.setattr(engineer, "ASK_MEMO_MAX", 2)
    async with FakeMiraDesignMCP().running() as fake:
        ask = _ask(fake)
        for q in ("Q1?", "Q2?", "Q3?", "Q1?"):
            await ask(q)
    assert [c["body"] for c in fake.calls] == ["Q1?", "Q2?", "Q3?", "Q1?"]


def test_the_tool_tells_the_model_not_to_mention_anyone():
    tool = _ask(FakeMiraDesignMCP())
    assert "@mention" in tool.__doc__ and "refuses" in tool.__doc__


async def test_a_refused_bearer_is_reported_as_http_401_not_unreachable():
    def refusing(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=httpx.MockTransport(
            lambda r: httpx.Response(401, json={"error": "unknown token"})),
            headers=headers, timeout=timeout, auth=auth)

    md = AskHumanMiraDesignSpec(url="https://design.example", project="lane", token_env="T",
                                to=["owner"])
    tool = build_ask_human_tool(md, "eng", lambda: (None, "inst-a"), {"inst-a": "s"}.get,
                                environ={"T": "x"}, httpx_client_factory=refusing, timeout_s=5)
    with pytest.raises(AskHumanFailed, match=r"HTTP 401 \(check ask_human's MiraDesign MCP bearer\)"):
        await asyncio.wait_for(tool("Q?"), 20)


async def test_a_repeated_question_in_the_same_session_is_not_posted_again():
    async with FakeMiraDesignMCP().running() as fake:
        ask = _ask(fake)
        first = await ask("Which region?")
        again = await ask("Which region?")
        other = await ask("Which zone?")
    assert len(fake.calls) == 2 and "Already asked" in again and again.startswith(first)
    assert other.startswith("ok:")


async def test_a_new_session_may_ask_the_same_question_again():
    sessions = {"inst-a": "sess-a"}
    async with FakeMiraDesignMCP().running() as fake:
        ask = _ask(fake, sessions=sessions)
        await ask("Which region?")
        sessions["inst-a"] = "sess-b"  # rotated
        await ask("Which region?")
    assert [c["session"] for c in fake.calls] == ["claude-code:sess-a", "claude-code:sess-b"]


async def test_no_session_yet_points_the_agent_at_the_plugin():
    async with FakeMiraDesignMCP().running() as fake:
        with pytest.raises(AskHumanFailed, match="plugin's `post`"):
            await _ask(fake, sessions={})("Q?")
    assert not fake.calls


async def test_a_miradesign_refusal_is_a_tool_error():
    reply = "refused: unknown recipient(s) nobody — a message directed at nobody is a silent failure"
    async with FakeMiraDesignMCP(reply=reply).running() as fake:
        with pytest.raises(AskHumanFailed, match="unknown recipient"):
            await _ask(fake, to=["nobody"])("Q?")


async def test_an_ok_without_guidance_gets_the_dont_wait_note():
    async with FakeMiraDesignMCP(reply="ok: question 1 in thread 2, directed at @owner.").running() as fake:
        out = await _ask(fake)("Q?")
    assert out.startswith("ok: question 1") and "Do not wait" in out


async def test_ask_human_failures_are_tool_errors():
    async with FakeMiraDesignMCP().running() as fake:
        with pytest.raises(AskHumanFailed, match="not set"):
            await _ask(fake, environ={})("Q?")
        with pytest.raises(AskHumanFailed, match="required"):
            await _ask(fake)("  ")
        with pytest.raises(AskHumanFailed, match="work_item"):
            await _ask(fake)("Q?", work_item="twelve")
    assert not fake.calls

    def refuse_connection(request):
        raise httpx.ConnectError("connection refused", request=request)

    def unreachable(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=httpx.MockTransport(refuse_connection),
                                 headers=headers, timeout=timeout, auth=auth)

    md = AskHumanMiraDesignSpec(url="https://design.example", project="lane", token_env="T",
                                to=["owner"])
    tool = build_ask_human_tool(md, "eng", lambda: (None, "inst-a"), {"inst-a": "s"}.get,
                                environ={"T": "x"}, httpx_client_factory=unreachable,
                                timeout_s=5)
    with pytest.raises(AskHumanFailed, match="unreachable"):
        await asyncio.wait_for(tool("Q?"), 20)


async def test_ask_human_through_the_gateway_uses_the_calling_instances_session():
    from miragen.harness.gateway import current_call

    md = AskHumanMiraDesignSpec(url="https://design.example", project="lane", token_env="MD",
                                to=["owner"])
    async with FakeMiraDesignMCP().running() as fake:
        tool = build_ask_human_tool(md, "eng", current_call,
                                    {"inst-a": "sess-a", "inst-b": "sess-b"}.get,
                                    environ={"MD": "md-secret"}, httpx_client_factory=fake.factory)
        gw = ToolGateway(engineer_profile(), runtime_tools=[tool])
        with gw.turn("inst-b", "run-1"):
            result = await gw.call_tool("ask_human", {"question": "Q?"}, instance="inst-b")
    assert not result.isError, result
    assert fake.calls[0]["session"] == "claude-code:sess-b"


async def test_the_harness_resolves_an_instances_current_session(env):
    h = env.harness(engineer_profile())
    assert h.current_session_id("chat") is None
    await h.run(turn("hi"))
    live = FakeClient.instances[0].session_id
    assert h.current_session_id("chat") == live
    await h.aclose()
    assert h.current_session_id("chat") == live  # from the mapping when no process runs


async def test_ask_human_reaches_the_gateway_only_for_engineers(tmp_path, monkeypatch):
    from miragen.harness.gateway import _CURRENT

    monkeypatch.setenv("MIRAGEN_CLAUDE_HOME", str(tmp_path / "claude-home"))
    ask = {"url": "https://design.example", "project": "lane", "token_env": "MD_TOKEN",
           "to": ["owner"]}
    harness, gw = build_model_harness(engineer_profile(ask_human=ask), runs_root=tmp_path)
    assert "ask_human" in gw._local
    # The tool's session resolver is bound to the harness built after it.
    harness._agents["inst-a"] = type("A", (), {"dead": False, "session_id": "sid-1"})()
    try:
        fn = gw._local["ask_human"].fn_tool.fn
        token = _CURRENT.set(("r", "inst-a"))
        with pytest.raises(AskHumanFailed, match="not set"):  # got past the session lookup
            await fn(question="Q?")
        _CURRENT.reset(token)
        token = _CURRENT.set(("r", "inst-unknown"))
        with pytest.raises(AskHumanFailed, match="no MiraDesign session key"):
            await fn(question="Q?")
        _CURRENT.reset(token)
    finally:
        harness._agents.clear()
    _, gw = build_model_harness(snap.profile({}), runs_root=tmp_path / "locked")
    assert "ask_human" not in gw._local


# ── MiraRun execution refs (execution-refs/v1) ─────────────────────────────

MIRARUN_REFS = {"agent_session_id": "4f0c2a7e-1d2b-4c5e-9f00-112233445566",
                "lane_id": "lane-1", "lane_role": "engineer", "lane_slot": "engineer-1"}
MIRARUN_ENV = {"MIRARUN_AGENT_SESSION_ID": MIRARUN_REFS["agent_session_id"],
               "MIRARUN_LANE_ID": "lane-1", "MIRARUN_LANE_ROLE": "engineer",
               "MIRARUN_LANE_SLOT": "engineer-1"}


async def test_the_engineer_posture_carries_refs_too(env):
    h = env.harness(engineer_profile())
    await h.run(turn("hi", instance="lane-a-engineer-1", mirarun=MIRARUN_REFS))
    child = FakeClient.instances[0].options.env
    assert {k: child[k] for k in MIRARUN_ENV} == MIRARUN_ENV
    assert child["MIRADESIGN_AGENT"] == "lane-a-engineer-1"
    assert set(MIRARUN_ENV) <= set(child["MIRAGEN_ENV_KEEP"].split())


def _token_file_state(path: Path) -> tuple[str, int] | None:
    if not path.exists():
        return None
    return path.read_text(), path.stat().st_mode & 0o777


async def test_the_miradesign_run_token_is_in_its_file_for_exactly_the_turn(env):
    """An agent MiraRun runs gets its MiraDesign run token (at most 900 s) in
    each turn's secret_env. The plugin's hooks and headersHelper read it from
    the file MIRADESIGN_RUN_FILE names, so the harness writes it there for the
    turn (0600 in a 0700 directory, never in the child's environment or argv)
    and removes it at turn end. A turn without a token has no file: the plugin falls through to
    its static token."""
    seen: list[tuple[str, int] | None] = []

    def script(client, prompt):
        seen.append(_token_file_state(Path(client.options.env["MIRADESIGN_RUN_FILE"])))
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(engineer_profile())
    await h.run(turn("one", instance="lane-a-engineer-1",
                     secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    client_env = FakeClient.instances[0].options.env
    path = Path(client_env["MIRADESIGN_RUN_FILE"])
    assert not path.exists()  # gone between turns
    await h.run(turn("two", instance="lane-a-engineer-1", run_id="r2",
                     secret_env={"MIRADESIGN_TOKEN": "rt-secret-2", "OTHER": "x"}))
    await h.run(turn("three", instance="lane-a-engineer-1", run_id="r3"))
    assert seen == [("rt-secret-1", 0o600), ("rt-secret-2", 0o600), None]
    assert len(FakeClient.instances) == 1  # one long-lived process, re-read per turn
    assert not path.exists()
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert path.parent == env.home / "run-tokens"
    assert "lane-a-engineer-1" not in path.name  # a digest, never the instance name
    assert list(path.parent.iterdir()) == []  # no temp file left behind
    assert "MIRADESIGN_RUN_FILE" in client_env["MIRAGEN_ENV_KEEP"].split()
    assert "MIRADESIGN_TOKEN" not in client_env
    assert "rt-secret" not in repr(FakeClient.instances[0].options)


async def test_each_instance_and_one_off_run_has_its_own_token_file(env):
    seen: dict[str, tuple[str, int] | None] = {}

    def script(client, prompt):
        seen[prompt] = _token_file_state(Path(client.options.env["MIRADESIGN_RUN_FILE"]))
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(engineer_profile())
    await h.run(turn("a", instance="lane-a-engineer-1", secret_env={"MIRADESIGN_TOKEN": "t-a"}))
    await h.run(turn("b", instance="lane-a-engineer-2", secret_env={"MIRADESIGN_TOKEN": "t-b"}))
    await h.run(turn("c", instance=None, use_history=False, run_id="once",
                     secret_env={"MIRADESIGN_TOKEN": "t-c"}))
    assert seen == {"a": ("t-a", 0o600), "b": ("t-b", 0o600), "c": ("t-c", 0o600)}
    paths = {c.options.env["MIRADESIGN_RUN_FILE"] for c in FakeClient.instances}
    assert len(paths) == 3
    assert not any(Path(p).exists() for p in paths)


def _broker_env(client) -> tuple[str, str]:
    """What git's helper and gh would use: (the helper's file, gh's token)."""
    env = client.options.env
    path = Path(env["MIRAGEN_BROKER_CREDENTIAL_FILE"])
    return (path.read_text() if path.exists() else ""), env.get("GH_ENTERPRISE_TOKEN", "")


async def test_a_turn_brings_its_own_broker_credential(env, tmp_path):
    """MiraRun mints a lane engineer's broker credential per turn. git reads
    it from a file and gh from the environment its process started with, so
    both must be this turn's, and nothing of it outlives the turn on disk."""
    seen: list[tuple[str, str]] = []

    def script(client, prompt):
        seen.append(_broker_env(client))
        yield from _echo(client, prompt)

    env.script = script
    prof = engineer_profile(git_broker={"host": "b", "credential_file": str(tmp_path / "none")})
    h = env.harness(prof)
    for n, value in enumerate(["mrbk_1", "mrbk_2", "mrbk_2"]):
        await h.run(turn(f"p{n}", instance="lane-a-engineer-1", run_id=f"r{n}",
                         secret_env={"MIRARUN_BROKER_CREDENTIAL": value}))
    assert seen == [("mrbk_1", "mrbk_1"), ("mrbk_2", "mrbk_2"), ("mrbk_2", "mrbk_2")]
    # A new credential is a new process, resuming the same conversation; the
    # same credential reuses the process.
    first, second = FakeClient.instances
    assert first.disconnected and second.options.resume == first.session_id
    path = Path(second.options.env["MIRAGEN_BROKER_CREDENTIAL_FILE"])
    assert not path.exists() and list(path.parent.iterdir()) == []


def _plugin_script(tmp_path, monkeypatch, body: str) -> Path:
    script = tmp_path / "setup.py"
    script.write_text("import sys, pathlib\n"
                      f"log = pathlib.Path({str(tmp_path / 'calls')!r})\n"
                      "token = sys.stdin.read()\n"
                      "with log.open('a') as f: f.write(sys.argv[1] + ' ' + token + '\\n')\n" + body)
    monkeypatch.setenv("MIRAGEN_ENGINEER_PLUGIN_SETUP", str(script))
    return tmp_path / "calls"


async def test_the_miradesign_plugin_is_installed_once_before_the_first_session(
        env, monkeypatch, tmp_path):
    calls = _plugin_script(tmp_path, monkeypatch, "")
    at_start: list[bool] = []

    def script(client, prompt):
        at_start.append(calls.exists())
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(engineer_profile())
    await h.run(turn("no token", instance="chat"))  # a person's own conversation: no plugin
    assert at_start == [False]
    for n in (1, 2):
        await h.run(turn("work", instance="lane-a-engineer-1", run_id=f"w{n}",
                         secret_env={"MIRADESIGN_TOKEN": f"rt-{n}"}))
    assert at_start == [False, True, True]
    assert calls.read_text() == "--miradesign-plugin rt-1\n"


async def test_a_process_from_before_the_plugin_is_replaced(env, monkeypatch, tmp_path):
    """The same instance, first without a run token: its process has no
    plugin, so the turn that brings a token needs another process."""
    _plugin_script(tmp_path, monkeypatch, "")
    h = env.harness(engineer_profile())
    await h.run(turn("hello", instance="lane-a-engineer-1"))
    for n in (1, 2):
        await h.run(turn("work", instance="lane-a-engineer-1", run_id=f"w{n}",
                         secret_env={"MIRADESIGN_TOKEN": f"rt-{n}"}))
    first, second = FakeClient.instances
    assert first.prompts and first.disconnected and len(second.prompts) == 2
    assert second.options.resume == first.session_id


async def test_a_plugin_setup_that_hangs_leaves_nothing_running(env, monkeypatch, tmp_path):
    monkeypatch.setattr("miragen.harness.claude_code.PLUGIN_SETUP_TIMEOUT_S", 2.0)
    pid = tmp_path / "pid"
    _plugin_script(tmp_path, monkeypatch,
                   "import subprocess\n"
                   "child = subprocess.Popen(['sleep', '60'])\n"
                   f"pathlib.Path({str(pid)!r}).write_text(str(child.pid))\n"
                   "child.wait()\n")
    h = env.harness(engineer_profile())
    with pytest.raises(ClaudeCodeHarnessError, match="timed out"):
        await h.run(turn("work", instance="lane-a-engineer-1",
                         secret_env={"MIRADESIGN_TOKEN": "rt-1"}))
    stat = Path("/proc") / pid.read_text() / "stat"
    for _ in range(50):  # killed at once; whoever inherits it reaps it
        if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return
        await asyncio.sleep(0.1)
    pytest.fail("the script's own child still runs")


async def test_a_failed_plugin_setup_fails_the_turn_and_is_tried_again(env, monkeypatch, tmp_path):
    calls = _plugin_script(tmp_path, monkeypatch, "sys.exit('no bundle for ' + token)\n")
    h = env.harness(engineer_profile())
    for _ in range(2):
        with pytest.raises(ClaudeCodeHarnessError, match="no bundle for <redacted>"):
            await h.run(turn("work", instance="lane-a-engineer-1",
                             secret_env={"MIRADESIGN_TOKEN": "rt-1"}))
    assert FakeClient.instances == []  # no engineer started that MiraDesign cannot see
    assert len(calls.read_text().splitlines()) == 2


async def test_the_workspace_is_cloned_with_the_turns_broker_credential(env, monkeypatch, tmp_path):
    used: list[str | None] = []

    async def provision(home, instance_dir, profile, locks, credential_file=None):
        used.append(credential_file.read_text() if credential_file else None)
        instance_dir.mkdir(parents=True, exist_ok=True)
        return instance_dir

    monkeypatch.setattr("miragen.harness.claude_code.provision_workspace", provision)
    h = env.harness(engineer_profile(
        git_broker={"host": "b", "credential_file": str(tmp_path / "none")}))
    await h.run(turn("one", instance="lane-a-engineer-1",
                     secret_env={"MIRARUN_BROKER_CREDENTIAL": "mrbk_1"}))
    await h.run(turn("two", instance="lane-b-engineer-1", run_id="r2"))
    assert used == ["mrbk_1", None]


async def test_a_broker_credential_without_a_broker_never_touches_disk(env):
    seen: list[list[str]] = []

    def script(client, prompt):
        root = env.home / "run-tokens"
        seen.append([p.name for p in root.iterdir()] if root.exists() else [])
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(engineer_profile())
    await h.run(turn("one", secret_env={"MIRARUN_BROKER_CREDENTIAL": "mrbk_1"}))
    assert seen == [[]]
    assert "mrbk_1" not in repr(FakeClient.instances[0].options)


async def test_a_failed_turn_still_removes_the_run_token(env):
    def script(client, prompt):
        raise RuntimeError("the CLI died")
        yield  # pragma: no cover

    env.script = script
    h = env.harness(engineer_profile())
    with pytest.raises(ClaudeCodeHarnessError):
        await h.run(turn("one", instance="lane-a-engineer-1",
                         secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    path = Path(FakeClient.instances[0].options.env["MIRADESIGN_RUN_FILE"])
    assert not path.exists()


async def test_a_token_left_by_a_killed_process_is_removed_at_startup(env):
    stale = env.home / "run-tokens" / "0123.miradesign"
    stale.parent.mkdir(parents=True)
    stale.write_text("rt-secret-old")
    env.harness(engineer_profile())
    assert not stale.exists()


async def test_the_locked_posture_never_writes_a_run_token(env):
    """The locked posture loads no plugins: nothing reads the file there, so
    the token never touches disk and the child's environment is unchanged."""
    seen: list[str] = []

    def script(client, prompt):
        seen.append(prompt)
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(snap.profile({}))
    await h.run(turn("one", secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    assert seen == ["one"]
    assert "MIRADESIGN_RUN_FILE" not in FakeClient.instances[0].options.env
    assert not (env.home / "run-tokens").exists()


async def test_the_run_token_is_on_disk_before_the_process_connects(env, monkeypatch):
    """Claude Code runs a plugin's headersHelper when it connects the plugin's
    MCP servers, at process start: the file must already hold the turn's
    token then, for an instance's first turn and for a one-off run alike."""
    at_connect: list[tuple[str, int] | None] = []
    connect = FakeClient.connect

    async def recording_connect(self):
        at_connect.append(_token_file_state(Path(self.options.env["MIRADESIGN_RUN_FILE"])))
        await connect(self)

    monkeypatch.setattr(FakeClient, "connect", recording_connect)
    h = env.harness(engineer_profile())
    await h.run(turn("one", instance="lane-a-engineer-1",
                     secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    await h.run(turn("once", instance=None, use_history=False, run_id="r-once",
                     secret_env={"MIRADESIGN_TOKEN": "rt-secret-2"}))
    assert at_connect == [("rt-secret-1", 0o600), ("rt-secret-2", 0o600)]
    assert not any(Path(c.options.env["MIRADESIGN_RUN_FILE"]).exists()
                   for c in FakeClient.instances)


async def test_a_reused_process_reconnects_miradesign_when_the_token_changes(env, monkeypatch):
    """A running process keeps the headers its headersHelper returned at
    connect (CLI 2.1.316: a later tool call still sent the old token after the
    file changed); reconnecting the server re-runs the helper. So a turn whose
    token differs from the one the connection carries reconnects the plugin's
    server first, and one with the same token does not."""
    monkeypatch.setattr(FakeClient, "mcp_servers", [
        {"name": "gw", "status": "connected"},
        {"name": "plugin:miradesign:miradesign", "status": "connected"}])
    at_query: list[tuple[list[str], tuple[str, int] | None]] = []

    def script(client, prompt):
        at_query.append((list(client.reconnects),
                         _token_file_state(Path(client.options.env["MIRADESIGN_RUN_FILE"]))))
        yield from _echo(client, prompt)

    env.script = script
    h = env.harness(engineer_profile())
    for n, token in enumerate(["t-1", "t-2", "t-2", None, None, "t-3"]):
        await h.run(turn(f"p{n}", instance="lane-a-engineer-1", run_id=f"r{n}",
                         secret_env={"MIRADESIGN_TOKEN": token} if token else None))
    assert len(FakeClient.instances) == 1
    server = "plugin:miradesign:miradesign"
    assert [r for r, _ in at_query] == [[], [server], [server], [server, server],
                                        [server, server], [server, server, server]]
    assert [f for _, f in at_query] == [("t-1", 0o600), ("t-2", 0o600), ("t-2", 0o600),
                                        None, None, ("t-3", 0o600)]


async def test_no_reconnect_without_the_miradesign_server(env, monkeypatch):
    monkeypatch.setattr(FakeClient, "mcp_servers", [
        {"name": "gw", "status": "connected"},
        {"name": "plugin:miradesign:miradesign", "status": "disabled"}])
    h = env.harness(engineer_profile())
    for n in range(2):
        await h.run(turn(f"p{n}", instance="lane-a-engineer-1", run_id=f"r{n}",
                         secret_env={"MIRADESIGN_TOKEN": f"t-{n}"}))
    assert FakeClient.instances[0].reconnects == []


async def test_a_failed_reconnect_does_not_fail_the_turn_and_is_retried(env, monkeypatch, caplog):
    monkeypatch.setattr(FakeClient, "mcp_servers", [
        {"name": "plugin:miradesign:miradesign", "status": "connected"}])
    calls: list[str] = []

    async def failing_reconnect(self, name):
        calls.append(name)
        if len(calls) == 1:
            raise RuntimeError("rt-secret-2 rejected")

    monkeypatch.setattr(FakeClient, "reconnect_mcp_server", failing_reconnect)
    h = env.harness(engineer_profile())
    for n, token in enumerate(["t-1", "t-2", "t-2"]):
        result = await h.run(turn(f"p{n}", instance="lane-a-engineer-1", run_id=f"r{n}",
                                  secret_env={"MIRADESIGN_TOKEN": token}))
        assert result.output == "ok"
    # Turn 2's reconnect failed; turn 3 (same token) tries again.
    assert calls == ["plugin:miradesign:miradesign"] * 2
    assert "could not reconnect" in caplog.text
    assert "rt-secret" not in caplog.text


async def test_a_turn_cancelled_mid_reconnect_leaves_the_connection_unknown(env, monkeypatch):
    """A turn cancelled while reconnecting may have left the new token on the
    connection: the next turn reconnects even if its token matches the one
    recorded before the cancelled turn."""
    monkeypatch.setattr(FakeClient, "mcp_servers", [
        {"name": "plugin:miradesign:miradesign", "status": "connected"}])
    calls: list[str] = []
    started = asyncio.Event()

    async def hanging_reconnect(self, name):
        calls.append(name)
        if len(calls) == 1:
            started.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(FakeClient, "reconnect_mcp_server", hanging_reconnect)
    h = env.harness(engineer_profile())
    # Spawned without a token: the connection carries none.
    assert (await h.run(turn("p0", instance="lane-a-engineer-1", run_id="r0"))).output == "ok"
    cancelled = asyncio.create_task(h.run(turn("p1", instance="lane-a-engineer-1", run_id="r1",
                                               secret_env={"MIRADESIGN_TOKEN": "t-1"})))
    await started.wait()
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    # No token again, as before the cancelled turn: still reconnects.
    assert (await h.run(turn("p2", instance="lane-a-engineer-1", run_id="r2"))).output == "ok"
    assert calls == ["plugin:miradesign:miradesign"] * 2


async def test_concurrent_turns_never_touch_each_others_token_file(env):
    """A second turn of the same instance waits for the first to finish
    before it writes its token: the first turn's file is never overwritten or
    removed under it."""
    release = asyncio.Event()
    seen: dict[str, list] = {}

    async def script(client, prompt):
        path = Path(client.options.env["MIRADESIGN_RUN_FILE"])
        seen.setdefault(prompt, []).append(_token_file_state(path))
        if prompt == "first":
            await release.wait()
            seen[prompt].append(_token_file_state(path))
        for message in _echo(client, prompt):
            yield message

    env.script = script
    h = env.harness(engineer_profile())
    first = asyncio.create_task(h.run(turn("first", instance="lane-a-engineer-1", run_id="r1",
                                           secret_env={"MIRADESIGN_TOKEN": "t-first"})))
    while "first" not in seen:
        await asyncio.sleep(0)
    second = asyncio.create_task(h.run(turn("second", instance="lane-a-engineer-1", run_id="r2",
                                            secret_env={"MIRADESIGN_TOKEN": "t-second"})))
    for _ in range(20):
        await asyncio.sleep(0)
    path = Path(FakeClient.instances[0].options.env["MIRADESIGN_RUN_FILE"])
    assert _token_file_state(path) == ("t-first", 0o600)
    release.set()
    await asyncio.gather(first, second)
    assert seen == {"first": [("t-first", 0o600), ("t-first", 0o600)],
                    "second": [("t-second", 0o600)]}
    assert not path.exists()
    assert h._turn_slots == {}


async def test_a_symlinked_run_token_directory_is_refused(env, tmp_path):
    """The startup sweep never follows a symlinked run-tokens directory, and
    neither does a turn: it fails with a harness error (not a raw OSError)
    and writes nothing through the link."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o755)
    (elsewhere / "keep.miradesign").write_text("not ours")
    env.home.mkdir(parents=True, exist_ok=True)
    (env.home / "run-tokens").symlink_to(elsewhere)
    h = env.harness(engineer_profile())
    assert (elsewhere / "keep.miradesign").exists()  # the sweep left it alone
    with pytest.raises(ClaudeCodeHarnessError, match="MiraDesign run file"):
        await h.run(turn("one", instance="lane-a-engineer-1",
                         secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    assert sorted(p.name for p in elsewhere.iterdir()) == ["keep.miradesign"]
    assert elsewhere.stat().st_mode & 0o777 == 0o755
    assert FakeClient.instances == []  # refused before any process started


async def test_a_token_write_failure_is_a_harness_error(env, monkeypatch):
    h = env.harness(engineer_profile())

    def fail(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("miragen.harness.claude_code.tempfile.mkstemp", fail)
    with pytest.raises(ClaudeCodeHarnessError, match="OSError"):
        await h.run(turn("one", instance="lane-a-engineer-1",
                         secret_env={"MIRADESIGN_TOKEN": "rt-secret-1"}))
    assert FakeClient.instances == []
