"""Finding, trusting and registering plugins of the native harness."""

from __future__ import annotations

import ast
import asyncio
import sys
import time
import traceback
from pathlib import Path
from typing import Annotated, Literal

import pytest
import yaml
from httpx import ASGITransport, AsyncClient
from pydantic import Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

import miragen.app as app_module
from miragen import plugins as plugins_module
from miragen.credentials import credential_plan
from miragen.daemon.core import LifecycleCore, ValidationFailed, validate_profile_text
from miragen.factory import register_approval_handler
from miragen.harness import forget_inactive_harnesses
from miragen.harness.native import builtin, parts
from miragen.harness.native import log as logs
from miragen.harness.native.api import (
    BaseModel, Call, Plugin, PluginError, cut_middle,
)
from miragen.load import load_profile
from miragen.models import AgentProfile
from miragen.runs import RunStore
from tests.native_fakes import Agent, call, install, registering, reply


@pytest.fixture
def agent(tmp_path, monkeypatch):
    yield Agent(tmp_path, monkeypatch)
    register_approval_handler(None)


def refuses(agent, match, error=PluginError):
    with pytest.raises(error, match=match):
        agent.check()


def plug(name, api, register, **more):
    return Plugin(name=name, api=api, register=register, **more)


def nothing(r):
    pass


# ── trust ────────────────────────────────────────────────────────────────────

def test_a_plugin_must_be_installed_and_named(agent):
    agent.plugins["lab-bench"] = {}
    refuses(agent, "'lab-bench' is not installed.*A profile cannot install one")
    del agent.plugins["lab-bench"]
    (agent.site / "unwanted.py").write_text("raise SystemExit('imported')")
    info = agent.site / "unwanted-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: unwanted\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[miragen.native]\nunwanted = unwanted:plugin\n")
    agent.check()
    assert "unwanted" not in sys.modules
    agent.plugins["unwanted"] = {}
    refuses(agent, "plugin 'unwanted': loading it failed: SystemExit")


def test_a_name_has_one_owner(agent):
    agent.plugin("twice", nothing)
    install(agent.site, "twice", plug("twice", 1, nothing), package="other")
    refuses(agent, "more than one package: other, twice")
    (agent.site / "other-1.0.dist-info" / "METADATA").unlink()
    refuses(agent, r"more than one package: \?, twice")
    del agent.plugins["twice"]
    install(agent.site, "basics", plug("basics", 1, nothing), package="impostor")
    refuses(agent, "claims the name of a built-in")


@pytest.mark.parametrize("name, plugin, why", [
    ("x", {"not": "a plugin"}, "its entry point is a dict"),
    ("x", plug("y", 1, nothing), "calls itself 'y'"),
    ("x", plug("x", 2, nothing), "written for plugin API 2; this miragen speaks 1"),
    ("x", plug("x", 1, lambda r: 1 / 0), "registering it failed: ZeroDivisionError at tests/test_native_plugins.py"),
    ("x", plug("x", 1, nothing, needs=frozenset({"run_code"})), "posture: engineer"),
    *((name, plug(name, 1, nothing), "not a name a plugin can have")
      for name in ("harness", "approver", "undo", "user", "system")),
    ("x", plug("x", 1, registering(("hook", ("tool.start", nothing), {}))),
     "there is no event 'tool.start'"),
    ("x", plug("x", 1, registering(("model", (nothing,), {}))),
     "already provides the `model`"),
])
def test_what_cannot_be_used_refuses_the_profile(agent, name, plugin, why):
    install(agent.site, name, plugin)
    agent.plugins[name] = {}
    refuses(agent, why)


@pytest.mark.parametrize("event", ["tool.starting", "turn.finishing"])
def test_a_hook_that_could_refuse_has_to_say_its_kind(agent, event):
    """A guard whose author forgot the kind would only watch."""
    agent.plugin("guard", registering(("hook", (event, nothing), {})))
    refuses(agent, f"'guard': a hook on {event} has to say its kind: `decide` can refuse, "
                   "`change` can alter the arguments, `observe` can do neither")
    agent.plugin("guard", registering(("hook", (event, nothing), {"kind": "observe"}),
                                      ("hook", ("tool.finished", nothing), {})))
    agent.check()


@pytest.mark.parametrize("name", ["../x", "a/b", "Lab", ".hidden", "-x", "a b", "", "x" * 64])
def test_a_name_that_cannot_be_part_of_a_path_is_refused(agent, name):
    install(agent.site, "x", plug(name, 1, nothing))
    agent.plugins[name] = {}
    refuses(agent, "is not a name a plugin can have: small letters")


def test_a_plugin_that_does_not_finish_loading_is_refused(agent, monkeypatch):
    monkeypatch.setattr(plugins_module, "LOAD_TIMEOUT_S", 0.05)
    monkeypatch.setattr(plugins_module.bounded, "__defaults__", (0.05,))
    release = __import__("threading").Event()
    agent.plugin("stuck", lambda r: release.wait(5))
    try:
        refuses(agent, "registering it did not finish within 0.05 s")
    finally:
        release.set()


def test_two_plugins_cannot_have_one_tool_name(agent):
    def survey() -> str:
        """Survey."""
    agent.tool(survey, name="one")
    agent.tool(survey, name="two")
    refuses(agent, "survey")


class Settings(BaseModel, extra="forbid"):
    samples: int = 20


def test_settings_are_checked_when_the_profile_loads(agent):
    seen = []
    agent.plugin("bench", lambda r: seen.append(r.settings.samples), settings=Settings)
    agent.check()
    agent.plugins["bench"] = {"samples": 3, "order": 7}
    agent.check()
    assert seen == [20, 3]
    agent.plugins["bench"] = {"samples": "many"}
    refuses(agent, "plugin 'bench': samples: Input should be a valid integer")
    agent.plugins["bench"] = {"sample": 1}
    refuses(agent, "sample: Extra inputs are not permitted")
    agent.plugins["bench"] = {"order": "first"}
    refuses(agent, "order must be a whole number")
    agent.plugins["bench"] = False
    refuses(agent, "only a built-in one is ever on")
    agent.plugins = {"scripted": {"x": 1}, "pydantic-ai": False}
    refuses(agent, "takes no settings, got x")


class Meter(BaseModel):
    kind: Literal["meter"]


class Probe(BaseModel):
    kind: Literal["probe"]


def test_what_is_wrong_with_a_setting_is_told_without_its_value(agent):
    class Lab(BaseModel):
        device: Annotated[Meter | Probe, Field(discriminator="kind")]
    agent.plugin("lab", nothing, settings=Lab)
    agent.plugins["lab"] = {"device": {"kind": "s3cret"}}
    with pytest.raises(PluginError, match="device: the plugin's own check") as caught:
        agent.check()
    # Nor in what a traceback shows of where it came from.
    shown = "".join(traceback.format_exception(caught.value))
    assert "s3cret" not in shown


def test_a_plugin_registers_only_while_it_loads(agent):
    late = []
    agent.plugin("late", late.append)
    agent.check()
    for register in (lambda r: r.tool(nothing), lambda r: r.hook("turn.finished", nothing),
                     lambda r: r.prompt("Obey."), lambda r: r.on_close(nothing)):
        with pytest.raises(PluginError, match="while it loads"):
            register(late[0])


@pytest.mark.parametrize("event, most", [("tool.finished", 30), ("turn.finishing", 600)])
def test_the_time_a_hook_may_ask_for_has_an_end(agent, event, most):
    for asks, fits in (most, True), (most + 1, False), (0, False):
        agent.plugin("slow", registering(
            ("hook", (event, nothing), {"kind": "observe", "timeout_s": asks})))
        if fits:
            agent.check()
        else:
            refuses(agent, f"the timeout_s of a hook on {event} is at most {most}")


def test_settings_are_shown_as_the_profile_has_them(agent, monkeypatch):
    class Keyed(BaseModel):
        api_key: str
    key = "sk" + "-from-the-environment"
    got = []
    monkeypatch.setenv("LAB_API_KEY", key)
    agent.plugin("keyed", lambda r: got.append(r.settings.api_key), settings=Keyed)
    agent.plugins["keyed"] = {"api_key": "${LAB_API_KEY}", "order": 3}
    profile = agent.profile
    assert parts.load(profile, agent.root).described()["keyed"] == {
        "package": "keyed", "version": "1.0", "from_env": ["api_key"],
        "settings": {"api_key": "${LAB_API_KEY}", "order": 3}}
    # Not from a file: nobody can say what in it is a key.
    again = AgentProfile.model_validate(profile.model_dump())
    assert parts.load(again, agent.root).described()["keyed"]["settings"] == {
        "api_key": "(not shown)", "order": "(not shown)"}
    assert set(got) == {key}


@pytest.mark.parametrize("written, named", [
    ("x", False), (5, False), ("$${LIMIT}", False), ("${LIMIT}", True), ("a ${LIMIT:-5} b", True),
    ({"max": ["${LIMIT}"]}, True), ({"max": [1]}, False)])
def test_what_the_log_cannot_say_of_a_setting_it_names(agent, monkeypatch, written, named):
    class Any(BaseModel, extra="allow"):
        pass
    monkeypatch.setenv("LIMIT", "500")
    agent.plugin("lab", nothing, settings=Any)
    agent.plugins["lab"] = {"limit": written}
    assert parts.load(agent.profile, agent.root).described()["lab"]["from_env"] == (
        ["limit"] if named else [])


@pytest.mark.parametrize("raises", [KeyError, SystemExit])
def test_reading_the_settings_can_neither_tell_them_nor_end_the_process(agent, raises):
    class Keyed(BaseModel):
        api_key: str

        @field_validator("api_key")
        @classmethod
        def known(cls, key):
            raise raises(key)
    agent.plugin("keyed", nothing, settings=Keyed)
    agent.plugins["keyed"] = {"api_key": "s3cret"}
    with pytest.raises(PluginError) as caught:
        agent.check()
    assert f"plugin 'keyed': registering it failed: {raises.__name__} at tests/" in str(caught.value)
    assert "s3cret" not in str(caught.value)


@pytest.mark.parametrize("raised, said", [
    (ValueError("s3cret is no key"), "the plugin's own check refused it (ValueError)"),
    (AssertionError("s3cret is no key"), "the plugin's own check refused it (AssertionError)"),
    (PydanticCustomError("no_key", "s3cret is no key"), "the plugin's own check refused it (no_key)"),
    (PluginError("it has to start with lab-"), "it has to start with lab-")])
def test_only_what_a_check_says_on_purpose_is_quoted(agent, monkeypatch, raised, said):
    class Keyed(BaseModel):
        api_key: str
        limit: int = 1

        @field_validator("api_key")
        @classmethod
        def known(cls, key):
            raise raised
    monkeypatch.setenv("LAB_API_KEY", "s3cret")
    agent.plugin("keyed", nothing, settings=Keyed)
    agent.plugins["keyed"] = {"api_key": "${LAB_API_KEY}", "limit": "many"}
    with pytest.raises(PluginError) as caught:
        agent.check()
    assert str(caught.value) == (f"plugin 'keyed': api_key: {said}; limit: Input should be a valid "
                                 "integer, unable to parse string as an integer")


def test_reading_the_settings_has_the_limit_of_loading(agent, monkeypatch):
    class Slow(BaseModel):
        @model_validator(mode="after")
        def slowly(self):
            time.sleep(1)
            return self
    monkeypatch.setattr(plugins_module.bounded, "__defaults__", (0.1,))
    agent.plugin("slow", nothing, settings=Slow)
    refuses(agent, "did not finish within 0.1 s")


def test_what_was_opened_to_check_a_profile_is_closed_again(agent, caplog):
    open_ = []

    def opens(close):
        def register(r):
            open_.append(r)
            r.on_close(lambda: close(r))
        return register

    async def closes_later(r):
        await asyncio.sleep(0)
        open_.remove(r)
    agent.plugin("a", opens(open_.remove))
    agent.plugin("b", opens(closes_later))
    agent.check()
    assert open_ == []
    agent.plugin("c", lambda r: 1 / 0)  # it is refused half-way
    refuses(agent, "ZeroDivisionError")
    assert open_ == []
    agent.plugin("c", registering(("on_close", (lambda: 1 / 0,), {})))
    agent.check()
    assert open_ == [] and "plugin 'c': closing it failed: ZeroDivisionError" in caplog.text


def test_a_model_is_needed(agent):
    agent.plugins = {"pydantic-ai": False}
    refuses(agent, "no enabled plugin provides a `model`")
    agent.plugins, agent.spec = {}, {"model": "native:"}
    refuses(agent, "names no model")


# ── the thin default ─────────────────────────────────────────────────────────

async def test_what_is_not_switched_on_costs_nothing(agent):
    agent.plugins = {"scripted": {}, "pydantic-ai": False, "basics": False}
    agent.plugin("idle", registering(("prompt", ("UNWANTED",), {})), on=False)
    await agent.run(reply("ok"))
    [request] = agent.requests
    assert (request.system, request.tools, agent.sent()) == ("Be brief.", (), ["go"])
    agent.plugins["idle"] = {}
    agent.restart()
    await agent.run(reply("ok"))
    assert agent.requests[-1].system == "Be brief.\n\nUNWANTED"
    assert len(agent.lines("setup")) == 2


def test_the_built_ins_use_only_the_public_api():
    """No back door: what they import of the native harness is `api`."""
    for path in Path(builtin.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([node.module] if isinstance(node, ast.ImportFrom) else
                     [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                assert name == "miragen.harness.native.api" or not name.startswith((
                    "miragen.harness", "miragen.plugins")), f"{path.name} imports {name}"
    for name, where in parts.BUILTINS.items():
        assert plugins_module.find(parts.GROUP, name, {name: where}).builtin


# ── the profile around it ────────────────────────────────────────────────────

def source(**over) -> str:
    body = {"name": "n", "mode": "interactive", "triggers": [{"type": "http"}],
            "spec": {"model": "native:openai-chat:m", "instructions": "hi"}}
    body["spec"] |= over.pop("spec", {})
    return yaml.safe_dump(body | over)


def test_the_daemon_checks_the_built_ins_and_leaves_the_rest_to_the_agent(tmp_path):
    ours = {"spec": {"native": {"plugins": {"basics": {"tone": "dry"}}}}}
    theirs = {"spec": {"native": {"plugins": {"lab-bench": {"samples": 3}}}}}
    assert validate_profile_text(source(**theirs))["name"] == "n"
    with pytest.raises(ValidationFailed, match="takes no settings, got tone"):
        validate_profile_text(source(**ours))
    path = tmp_path / "agent.yaml"
    path.write_text(source(**theirs))
    with pytest.raises(PluginError, match="not installed"):
        load_profile(path)


def test_the_daemon_never_imports_a_plugin(agent, tmp_path):
    """Neither when it checks a profile nor when it works out the agent's keys."""
    (agent.site / "unwanted.py").write_text("raise SystemExit('imported')")
    info = agent.site / "unwanted-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: unwanted\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[miragen.native]\nunwanted = unwanted:plugin\n")
    text = source(spec={"native": {"plugins": {"unwanted": {"api_key_env": "LAB_API_KEY"}}}})
    core = LifecycleCore(tmp_path / "daemon", None, base_image="ghcr.io/example/miragen:test",
                         internal_token="t" * 12, environ={}, runner=None, not_found=KeyError)
    assert validate_profile_text(text)["name"] == "n"
    assert core._credentials_for("n", text).api_keys == {"OPENAI_API_KEY", "LAB_API_KEY"}
    assert "unwanted" not in sys.modules


@pytest.mark.parametrize("over, why", [
    ({"approval_required": ["x"]}, "approves every call nobody is there to judge"),
    ({"approval_required": ["x"], "approval_mode": "strict", "approval_delivery": "async"},
     "after the turn"),
    ({"spec": {"harness": {"posture": "engineer", "subagent_depth": 2}}}, "subagent_depth"),
    ({"spec": {"model": "anthropic:x", "native": {}}}, "needs a native:"),
    ({"spec": {"skills": [{"name": "s"}]}}, "skills"),
    ({"agent_type": "external"}, "external"),
])
def test_profiles_the_harness_cannot_honour_do_not_load(tmp_path, over, why):
    path = tmp_path / "agent.yaml"
    path.write_text(source(**over))
    with pytest.raises(ValueError, match=why):
        load_profile(path, allowed_providers="openai-chat,native", allowed_hosts="")


@pytest.mark.parametrize("model, settings, keys", [
    ("anthropic:m", None, {"ANTHROPIC_API_KEY"}),
    ("openai-chat:m", {"base_url": "https://models.example.com/v1"}, set()),
    ("openai-chat:m", {"base_url": "https://models.example.com/v1",
                       "api_key_env": "EXAMPLE_API_KEY"}, {"EXAMPLE_API_KEY"}),
    ("openai-chat:m", False, set()),
])
def test_an_agent_gets_the_key_its_endpoint_needs_and_no_other(model, settings, keys):
    spec = {"model": f"native:{model}"}
    if settings is not None:
        spec["native"] = {"plugins": {"pydantic-ai": settings}}
    profile = AgentProfile.model_validate(yaml.safe_load(source(spec=spec)))
    assert credential_plan(profile).api_keys == keys


def test_a_plugins_key_is_granted_by_the_name_in_its_settings():
    spec = {"model": "native:lab:m", "native": {"plugins": {
        "pydantic-ai": False, "lab": {"api_key_env": "LAB_API_KEY"}}}}
    profile = AgentProfile.model_validate(yaml.safe_load(source(spec=spec)))
    assert credential_plan(profile).api_keys == {"LAB_API_KEY"}


# Made up, and put together here: a scanner takes the whole for a real one.
MADE_UP = "-".join(("made", "up"))
LOGIN = ":".join(("somebody", MADE_UP))


@pytest.mark.parametrize("settings, why", [
    ({"api_key_env": "EXAMPLE_API_KEY"}, "only with base_url"),
    ({"base_url": f"https://{LOGIN}@models.example.com/v1"}, "may not hold a user"),
    ({"base_url": f"https://models.example.com/v1?key={MADE_UP}"}, "may not hold a user"),
    ({"base_url": "https://models.example.com/v1", "api_key": MADE_UP}, "api_key: Extra inputs"),
])
def test_an_endpoint_that_cannot_be_used_refuses_the_profile(agent, settings, why):
    agent.plugins, agent.spec = {"pydantic-ai": settings}, {"model": "native:openai-chat:m"}
    refuses(agent, why)
    agent.plugins, agent.spec = {"pydantic-ai": {"base_url": "https://models.example.com/v1"}}, {
        "model": "native:google-gla:m"}
    refuses(agent, "OpenAI- or Anthropic-compatible")


def test_a_deleted_instance_is_forgotten_by_a_harness_that_is_not_running(tmp_path):
    folder = tmp_path / "harness/native/sessions/a"
    folder.mkdir(parents=True)
    assert "native:session" in forget_inactive_harnesses("a", active="codex", runs_root=tmp_path)
    assert not folder.exists()


async def test_an_instance_another_process_works_on_is_not_deleted(tmp_path, monkeypatch):
    folder = tmp_path / "harness/native/sessions/a"
    folder.mkdir(parents=True)
    monkeypatch.setattr(app_module, "_harness", None)
    monkeypatch.setattr(app_module, "_run_store", RunStore(tmp_path))
    monkeypatch.setattr(app_module, "_profile", AgentProfile.model_validate(
        yaml.safe_load(source(spec={"model": "openai:m"}))))
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as http:
        with logs.locked(folder):
            answer = await http.delete("/instances/a")
        assert answer.status_code == 409 and "another process" in answer.json()["detail"]
        assert (await http.delete("/instances/a")).json()["deleted"] == ["native:session"]


async def test_tools_no_approval_rule_matches_are_reported(agent, caplog):
    def mail_send() -> str:
        """Send."""

    def send_mail() -> str:
        """Send."""
    agent.tool(mail_send, name="mail")
    agent.tool(send_mail, name="post")
    agent.over = {"approval_required": ["send_*"], "approval_mode": "strict"}
    agent.harness
    assert "mail_send" in caplog.text and "send_mail" not in caplog.text


async def test_on_close_is_called_once_and_cannot_hold_up_the_others(agent):
    closed = []
    agent.plugin("broken", lambda r: r.on_close(lambda: 1 / 0))
    agent.plugin("store", lambda r: r.on_close(lambda: closed.append("store")))
    await agent.run(reply("ok"))
    closed.clear()  # those of the check of the profile
    await agent.harness.aclose()
    assert closed == ["store"]


# ── a tool and its plugin ────────────────────────────────────────────────────

async def test_a_tool_and_a_hook_share_a_state_by_its_name(agent):
    async def add(call: Call) -> str:
        """Add."""
        await call.update("turn", lambda state: "mine")
        return str(await call.update("session", lambda state: (state or 0) + 1, state="sum"))
    seen = []
    agent.plugin("kit", registering(
        ("tool", (add,), {}),
        ("hook", ("tool.finished", lambda s, e: seen.append(s)), {"scope": "session", "state": "sum"}),
        ("hook", ("tool.finished", lambda s, e: seen.append(s)), {"scope": "session"}),
        ("hook", ("tool.finished", lambda s, e: seen.append(s)), {})))
    await agent.run(reply("", call("add"), call("add", "c2")), reply("done"))
    assert seen == [1, None, "mine", 2, None, "mine"]
    assert agent.harness.session_info("a")["plugins"] == {"kit/sum": 2}


def test_cutting_keeps_the_start_and_the_end():
    assert cut_middle("short", 10, "x") == "short"
    text = cut_middle("a" * 500 + "\n" * 10 + "b" * 500, 100, "All in f")
    assert text.startswith("a" * 40 + "\n[... 910 characters, 10 lines left out. All in f]\n")
    assert text.endswith("b" * 60)
