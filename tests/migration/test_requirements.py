"""Can this runtime go on with that instance? Names and hashes, never values."""

import copy

import pytest
import yaml

from miragen.load import load_profile, profile_document
from miragen.migration.requirements import (
    COMPARED,
    NOTED,
    TRIGGERS,
    Runtime,
    compare,
    describe,
    this_runtime,
)
from miragen.models import AgentProfile

SECRET = "value-of-the-secret-variable"
ENVIRON = {"OPENAI_API_KEY": SECRET, "LIMIT": "1000", "HOME": "/x"}
PROFILE = {
    "name": "agent", "mode": "hybrid", "tools": ["look"],
    "triggers": [{"type": "http"},
                 {"type": "cron", "schedule": "0 1 * * *", "instance": "mira"},
                 {"type": "interval", "every_s": 3600}],
    "limits": {"tokens_per_day": "${LIMIT}"},
    "spec": {"model": "openai:gpt-x", "instructions_file": "i.md"},
}


def look(ctx, what: str) -> str:
    """Look."""
    return what


def look_harder(ctx, what: str) -> str:
    """Look."""
    return what * 2


@pytest.fixture
def described(tmp_path):
    def run(profile=PROFILE, environ=ENVIRON, tools=None, instructions="Be good.", harness="h"):
        path = tmp_path / "agent.yaml"
        path.write_text(yaml.safe_dump(profile))
        (tmp_path / "i.md").write_text(instructions)
        return describe("mira", harness=harness, history_format="f", environ=environ,
                        profile=load_profile(path, environ=environ), document=profile_document(path),
                        tools={"look": look} if tools is None else tools)

    return run


def problems(needs, here) -> list[str]:
    return compare(needs, here, source=this_runtime(), target=this_runtime()).problems


def changed(**fields) -> dict:
    profile = copy.deepcopy(PROFILE)
    for name, value in fields.items():
        profile[name] = {**profile[name], **value} if isinstance(value, dict) and name in profile else value
    return profile


def test_every_field_of_a_profile_is_judged():
    assert COMPARED | NOTED | {TRIGGERS} == set(AgentProfile.model_fields)
    assert not COMPARED & NOTED


def test_the_same_profile_fits(described):
    answer = compare(described(), described(), source=this_runtime(), target=this_runtime())
    assert answer.problems == []
    assert answer.notes == [("the profile takes these from its runtime, and their values were not "
                            "compared: LIMIT")]
    assert answer.not_checked


@pytest.mark.parametrize(("fields", "problem"), [
    ({"spec": {"model": "openai:gpt-y"}}, "spec.model"),
    ({"spec": {"model_settings": {"temperature": 1}}}, "spec.model_settings"),
    ({"limits": {"tokens_per_day": 5}}, "limits"),
    ({"approval_required": ["look"]}, "approval_required"),
    ({"history_max_messages": 5}, "history_max_messages"),
    ({"triggers": PROFILE["triggers"][::2]}, "triggers of this instance"),
])
def test_a_difference_that_matters_is_a_problem(described, fields, problem):
    assert f"profile: '{problem}' differs" in problems(described(), described(changed(**fields)))


def test_other_instructions_are_a_problem(described):
    assert problems(described(), described(instructions="Be bad.")) == [
        "profile: 'spec.instructions' differs"]


def test_another_model_behind_the_same_variable_is_a_problem(described):
    profile = changed(spec={"model": "${MODEL}"})
    here, there = (described(profile, {**ENVIRON, "MODEL": f"openai:{m}"}) for m in ("a", "b"))
    assert problems(here, there) == ["model: needs openai:a, this runtime has openai:b"]


def test_what_does_not_shape_the_conversation_is_only_noted(described):
    answer = compare(described(), described(changed(name="other", triggers=PROFILE["triggers"][:2])),
                     source=this_runtime(), target=Runtime(**{**this_runtime().model_dump(),
                                                              "machine": "other"}))
    assert answer.problems == []
    assert {"profile: 'name' differs", "profile: 'other triggers' differs"} <= set(answer.notes)
    assert any(note.startswith("machine: ") for note in answer.notes)


def test_tools(described):
    assert problems(described(), described(tools={"look": look_harder})) == [
        "tool 'look' has other source code here"]
    assert problems(described(), described(changed(tools=[]))) == [
        "profile: 'tools' differs", "tool 'look' is missing"]
    unreadable = compare(described(), described(tools={"look": len}),
                         source=this_runtime(), target=this_runtime())
    assert "tool 'look': there is no source to compare" in unreadable.notes


def test_a_missing_credential_is_named(described):
    here = described(environ={**ENVIRON, "OPENAI_API_KEY": ""})
    assert problems(described(), here) == ["variable 'OPENAI_API_KEY' is not set here"]


def test_another_harness_is_a_problem(described):
    assert problems(described(), described(harness="other")) == [
        "harness: needs h, this runtime has other"]


def test_a_description_has_no_values(described):
    needs = described()
    assert needs.bindings == ["LIMIT", "OPENAI_API_KEY"]
    for value in (SECRET, "Be good.", "1000"):
        assert value not in needs.model_dump_json()
