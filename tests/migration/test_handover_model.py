"""The handover rules of docs/design/instance-migration.md, checked on their model.

Each case takes at most a few seconds. The large bounds are in the model's own ``main``.
"""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from tests.migration.handover_model import Rules, explore

ONE_PROCESS = Rules()
TWO_AT_SOURCE = Rules(procs=(2, 1), imports=1)
TWO_AT_TARGET = Rules(procs=(1, 2), imports=1)
LOST = Rules(records_get_lost=True)

# rule, where it matters, and the question whose answer changes without it
MATTERS = [
    ("every_change_locked", TWO_AT_SOURCE, "S1"),
    ("lock_before_read", TWO_AT_SOURCE, "S1"),
    ("import_holds_lock", TWO_AT_TARGET, "S1"),
    ("aside_at_release", LOST, "S1"),
    ("staged_until_active", LOST, "S1"),
    ("files_first", TWO_AT_TARGET, "S1"),
    ("one_grant", ONE_PROCESS, "S1"),
    ("grant_names_import", ONE_PROCESS, "S1"),
    ("import_id_once", ONE_PROCESS, "S1"),
    ("discard_marks_first", ONE_PROCESS, "S2"),
    ("dead_receipt", ONE_PROCESS, "S2"),
    ("active_receipt", ONE_PROCESS, "S2"),
    ("new_epoch_on_return", ONE_PROCESS, "S4"),
]


def why(way: list[str]) -> str:
    return "\n".join(way)


@pytest.mark.parametrize("rules", [ONE_PROCESS, TWO_AT_SOURCE, TWO_AT_TARGET])
def test_the_rules_hold(rules: Rules):
    result = explore(rules)
    assert result.complete
    assert not result.broken, "\n\n".join(map(why, result.broken.values()))


def test_a_lost_record_wakes_nobody():
    # S2 is not claimed here: a grant that is lost with its record is gone.
    result = explore(LOST)
    assert result.complete
    assert not result.broken.keys() - {"S2"}, "\n\n".join(map(why, result.broken.values()))


def test_the_model_reaches_the_ends_that_matter():
    records = explore(ONE_PROCESS).records
    assert ("B", "active", 2) in records  # moved
    assert ("A", "active", 3) in records  # taken back after a dead import
    assert ("A", "active", 1) in records  # rolled back


@pytest.mark.parametrize(("rule", "rules", "question"), MATTERS, ids=lambda x: str(x)[:24])
def test_each_rule_is_needed(rule: str, rules: Rules, question: str):
    assert question in explore(replace(rules, **{rule: False}), until=question).broken


def test_a_version_without_the_lock_must_not_overlap():
    rules = replace(TWO_AT_SOURCE, lockless=frozenset({(0, 1)}))
    assert "S1" in explore(rules, until="S1").broken


def test_every_rule_is_tried():
    rules = {field.name for field in fields(Rules) if field.default is True}
    assert rules == {rule for rule, _, _ in MATTERS}
