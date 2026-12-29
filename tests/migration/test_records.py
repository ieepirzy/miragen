"""Run records from another runtime: none that this version would cut, and none that
would break the agent they arrive at."""

import json
from datetime import UTC, datetime

import pytest

from miragen.migration.errors import CannotCarry
from miragen.migration.records import (
    belongs_to,
    check_records,
    known_fields,
    unknown_fields,
    used_fields,
)
from miragen.models import CALLS_CAP, RunProvenance, RunRecord, RunUsage, ToolCallRecord

USAGE = {"input_tokens": 1, "output_tokens": 1, "requests": 1, "input_convention": "inclusive"}


def record(**fields) -> dict:
    stored = RunRecord(**{
        "run_id": "a" * 32, "agent_name": "t", "trigger": "http", "status": "succeeded",
        "prompt": "p", "started_at": datetime(2026, 1, 1, tzinfo=UTC), "instance": "mira",
        "usage": RunUsage(**USAGE)} | fields)
    return json.loads(stored.model_dump_json())


def refusal(given: dict) -> str:
    with pytest.raises(CannotCarry) as refused:
        check_records([given], "mira")
    # Pydantic's own error quotes the record.
    assert refused.value.__context__ is None or refused.value.__suppress_context__
    return str(refused.value)


def test_a_record_as_it_is_stored_can_travel():
    full = record(tool_calls=[ToolCallRecord(tool_name="t", args="{}", ok=True)], finished_at=datetime.now(UTC),
                  provenance=RunProvenance.model_validate({"somebody": {"else's": [1, None]}}))
    assert check_records([full, record(run_id="b" * 32)], "mira") == {"a" * 32, "b" * 32}


def test_a_field_of_a_newer_version_is_fine_while_it_is_empty():
    empty = record() | {"newer": None}
    empty["usage"]["newer"] = None
    assert check_records([empty], "mira")


def test_what_this_version_would_drop_is_refused_at_every_level():
    given = record(tool_calls=[ToolCallRecord(tool_name="t", args="{}", ok=True)])
    assert "would drop 'newer'" in refusal(given | {"newer": 0})
    assert "would drop 'usage.newer'" in refusal(given | {"usage": given["usage"] | {"newer": 7}})
    calls = [given["tool_calls"][0] | {"newer": "x"}]
    assert "would drop 'tool_calls.newer'" in refusal(given | {"tool_calls": calls})
    # Perhaps another version keeps more of these.
    calls = [{"input_tokens": 1, "output_tokens": 1}] * (CALLS_CAP + 1)
    assert "would drop 'usage.calls'" in refusal(given | {"usage": given["usage"] | {"calls": calls}})


def test_a_list_too_long_for_a_run_is_refused():
    assert "list of more than 10000" in refusal(record() | {"tool_calls": [1] * 10_001})


def test_a_name_somebody_chose_is_shortened_and_made_harmless():
    message = refusal(record() | {"\x1b[2J\n" + "x" * 500: 1, **{f"k{n}": 1 for n in range(20)}})
    assert message.isascii() and message.isprintable()
    assert len(message) < 250
    assert "and 16 more" in message


@pytest.mark.parametrize("field", ["started_at", "finished_at", "cancel_requested_at"])
def test_a_time_without_a_zone_is_refused(field):
    # It cannot be compared with the others, and the budget of the whole agent stops there.
    assert "time zone" in refusal(record() | {field: "2026-01-01T00:00:00"})


@pytest.mark.parametrize("change", [
    {"run_id": "../" + "a" * 29}, {"run_id": "a" * 31}, {"run_id": "é" * 32}, {"instance": "other"},
    {"status": "running"}, {"status": "nonsense-somebody-typed"}, {"prompt": None},
])
def test_a_run_that_does_not_belong_is_refused(change):
    assert "nonsense" not in refusal(record() | change)


def test_a_run_twice_is_refused():
    with pytest.raises(CannotCarry, match="does not belong"):
        check_records([record(), record()], "mira")


@pytest.mark.parametrize(("instance", "use_history", "whose"), [
    ("mira", True, "mira"), ("mira", False, "mira"), (None, True, "default"), (None, False, None),
])
def test_whose_run_it_is(instance, use_history, whose):
    run = RunRecord.model_validate(record(instance=instance, use_history=use_history))
    assert [name for name in ("mira", "default") if belongs_to(run, name)] == ([whose] if whose else [])


def test_a_check_can_tell_early_what_would_be_dropped():
    used = used_fields([record(), record(output="o") | {"a-key-of-somebody": 1}])
    assert {"run_id", "output", "usage", "usage.requests"} <= set(used)
    assert "error" not in used and "a-key-of-somebody" not in used
    assert unknown_fields(used, known_fields()) == []
    older = [name for name in known_fields() if name not in ("output", "usage.requests")]
    assert unknown_fields(used, older) == ["output", "usage.requests"]


def test_a_model_that_keeps_what_it_does_not_know_drops_nothing():
    assert unknown_fields(["provenance.newer"], known_fields()) == []
    assert unknown_fields(["usage.newer"], known_fields()) == ["usage.newer"]
