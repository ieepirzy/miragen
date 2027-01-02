"""The effort a profile names for Claude Code: `Thinking: {effort: …}`."""

from __future__ import annotations

import asyncio

import pytest

from miragen.claude_effort import LEVELS, levels_of
from miragen.edf import resolve_edf
from miragen.harness.claude_code import ClaudeCodeHarnessError
from miragen.models import AgentProfile
from miragen.profile_contract import SUPPORTED_PROFILE_CONTRACTS
from miragen.runs import RunStore
from tests.test_claude_code_harness import (  # noqa: F401
    FakeClient, env, profile, result, turn,
)
from tests.test_edf_model_tier import model_tier_edf


def _with(thinking, model: str = "claude-code:sonnet", **more) -> AgentProfile:
    doc = profile().model_dump(by_alias=True)
    doc["spec"]["model"] = model
    entries = thinking if isinstance(thinking, list) else [{"Thinking": thinking}]
    doc["spec"]["capabilities"] = [*(doc["spec"].get("capabilities") or []), *entries]
    return AgentProfile.model_validate({**doc, **more})


async def _passed(env, prof: AgentProfile, **settings):  # noqa: F811
    await env.harness(prof, **settings).run(turn("hi"))
    return FakeClient.instances[-1].options.effort


async def test_the_profiles_level_reaches_claude_code(env):  # noqa: F811
    assert await _passed(env, _with({"effort": "medium"})) == "medium"


async def test_it_wins_over_the_deployments(env):  # noqa: F811
    assert await _passed(env, _with({"effort": "high"}), effort="low") == "high"


async def test_unset_is_as_before(env):  # noqa: F811
    assert await _passed(env, profile()) is None
    assert await _passed(env, profile(), effort="low") == "low"


@pytest.mark.parametrize(
    ("model", "levels"),
    [
        ("sonnet", LEVELS),
        ("opus", LEVELS),
        ("", LEVELS),  # claude-code: alone
        ("claude-sonnet-5-6", LEVELS),
        ("claude-opus-4-7", LEVELS),
        ("claude-sonnet-5", LEVELS),
        ("claude-haiku-5-5", LEVELS),
        ("claude-opus-5-6[1m]", LEVELS),
        ("claude-something-new", LEVELS),
        ("claude-opus-4-6", ("low", "medium", "high", "max")),
        ("claude-sonnet-4-6", ("low", "medium", "high", "max")),
        ("claude-opus-4-5-20251101", ()),
        ("claude-sonnet-4-20250514", ()),
        ("claude-haiku-4-5", ()),
        ("claude-3-7-sonnet-latest", ()),
    ],
)
def test_the_levels_of_a_model(model, levels):
    assert levels_of(model) == levels


@pytest.mark.parametrize(
    ("thinking", "model", "says"),
    [
        ({"effort": "extreme"}, "claude-code:sonnet", "not an effort level"),
        ({"effort": ["high"]}, "claude-code:sonnet", "not an effort level"),
        ({"effort": "xhigh"}, "claude-code:claude-opus-4-6", "not an effort level"),
        ({"effort": "high"}, "claude-code:claude-haiku-4-5", "takes no effort level"),
        ({}, "claude-code:sonnet", "names the effort"),
        (None, "claude-code:sonnet", "names the effort"),
        (["Thinking"], "claude-code:sonnet", "names the effort"),
        ({"effort": "high", "budget": 1}, "claude-code:sonnet", "names the effort"),
        ([{"Thinking": {"effort": "low"}}, {"Thinking": {"effort": "high"}}],
         "claude-code:sonnet", "more than once"),
    ],
)
def test_a_level_it_cannot_run_at_is_refused_with_the_profile(thinking, model, says):
    with pytest.raises(ValueError, match=says):
        _with(thinking, model)


def test_other_models_are_not_asked():
    for thinking in (["Thinking"], {"effort": "extreme"}):
        assert _with(thinking, "anthropic:claude-haiku-4-5").required_contract() == 1


def test_it_implies_contract_10():
    prof = _with({"effort": "medium"})
    assert prof.required_contract() == 10 and 10 in SUPPORTED_PROFILE_CONTRACTS
    assert AgentProfile.model_validate(
        prof.model_dump(mode="json", by_alias=True)).required_contract() == 10
    with pytest.raises(ValueError, match="requiring miragen/v10"):
        _with({"effort": "medium"}, apiVersion="miragen/v9")
    assert profile().required_contract() == 1


def _resolved(model: str, effort: str | None):
    document = model_tier_edf()
    document["spec"]["executor"]["model"] = model
    document["spec"]["executor"].pop("reasoningEffort", None)
    if effort:
        document["spec"]["executor"]["reasoningEffort"] = effort
    return resolve_edf(document).resolved_profile["spec"]["capabilities"]


def test_an_edf_still_resolves_for_a_model_without_levels():
    assert {"Thinking": {"effort": "medium"}} in _resolved("claude-code:sonnet", None)
    assert not any("Thinking" in c for c in _resolved("claude-code:claude-haiku-4-5", None)
                   if isinstance(c, dict))
    with pytest.raises(ValueError, match="takes no effort level"):
        _resolved("claude-code:claude-haiku-4-5", "high")


def _recorded(tmp_path, timings):
    """The run record of a turn with these timings, as read back from disk."""
    store = RunStore(tmp_path / "records")
    record = store.start(agent_name="mira", trigger="http", prompt="hi")
    store.finish(record, status="succeeded", timings=timings)
    return store.get(record.run_id)


@pytest.mark.parametrize(
    ("thinking", "deployment", "level"),
    [({"effort": "medium"}, None, "medium"), ({"effort": "high"}, "low", "high"),
     (None, "low", "low"), (None, None, None)],
)
async def test_the_record_has_the_level_claude_code_was_started_with(
    env, tmp_path, thinking, deployment, level,  # noqa: F811
):
    prof = _with(thinking) if thinking else profile()
    done = await env.harness(prof, effort=deployment).run(turn("hi"))
    record = _recorded(tmp_path, done.timings)
    (recorded,) = record.timing.turns
    assert recorded.effort == level == FakeClient.instances[-1].options.effort
    assert recorded.harness == "claude-code" and recorded.turn_ms is not None
    # Nothing else was measured: unknown, not zero, and no waterfall.
    assert recorded.model_request_ms is recorded.tool_ms is recorded.provider_api_ms is None
    assert record.timings is None


async def test_a_failed_turn_has_it_too(env):  # noqa: F811
    env.script = lambda c, p: [result(c.session_id, is_error=True)]
    with pytest.raises(ClaudeCodeHarnessError) as failed:
        await env.harness(_with({"effort": "medium"})).run(turn("hi"))
    assert failed.value.timings["turn"]["effort"] == "medium"


async def test_a_cut_turn_has_it_too(env):  # noqa: F811
    started = asyncio.Event()

    async def waits():
        started.set()
        await asyncio.Event().wait()
        yield

    env.script = lambda c, p: waits()
    run = asyncio.create_task(env.harness(_with({"effort": "medium"})).run(turn("hi")))
    await started.wait()
    env.script = lambda c, p: [result(c.session_id)]
    run.cancel()
    with pytest.raises(asyncio.CancelledError) as cut:
        await run
    assert cut.value.timings["turn"]["effort"] == "medium"
