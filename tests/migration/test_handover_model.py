"""The handover rules of docs/design/instance-migration.md, checked on their model.

Each case takes at most a few seconds. The large bounds are in the model's own ``main``.
"""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from tests.migration.handover_model import NAMES, Rules, explore

ONE_PROCESS = Rules()
TWO_AT_SOURCE = Rules(procs=(2, 1), imports=1)
TWO_AT_TARGET = Rules(procs=(1, 2), imports=1)
TWO_MOVES = Rules(moves=2)
OLDER = Rules(older=1)
MESSAGES_LOST = Rules(messages_get_lost=True, imports=1)
LOST = Rules(records_get_lost=True)
LOST_AND_OLDER = Rules(records_get_lost=True, older=1, imports=1)

# rule, where it matters, and the question whose answer changes without it
MATTERS = [
    ("every_change_locked", TWO_AT_SOURCE, "S1"),
    ("lock_before_read", TWO_AT_SOURCE, "S1"),
    ("import_holds_lock", TWO_AT_TARGET, "S1"),
    ("aside_at_release", LOST, "S1"),
    ("staged_until_active", LOST, "S1"),
    ("kept_never_overwritten", OLDER, "S3"),
    ("unknown_refused", LOST_AND_OLDER, "S1"),
    ("acceptance_names_suspend", TWO_MOVES, "S4"),
    ("acceptance_names_bundle", OLDER, "S3"),
    ("record_before_grant", ONE_PROCESS, "S1"),
    ("one_grant", ONE_PROCESS, "S1"),
    ("grant_names_import", ONE_PROCESS, "S1"),
    ("import_id_once", ONE_PROCESS, "S1"),
    ("discard_marks_first", ONE_PROCESS, "S2"),
    ("files_before_record", TWO_AT_TARGET, "S1"),
    ("dead_receipt", ONE_PROCESS, "S2"),
    ("dead_before_record_goes", ONE_PROCESS, "S2"),
    ("receipts_kept", MESSAGES_LOST, "S2"),
    ("shown_again", MESSAGES_LOST, "S2"),
    ("active_receipt", ONE_PROCESS, "S2"),
    ("new_epoch_on_return", ONE_PROCESS, "S4"),
]


def why(way: list[str]) -> str:
    return "\n".join(way)


@pytest.mark.parametrize("rules", [ONE_PROCESS, TWO_AT_SOURCE, TWO_AT_TARGET, TWO_MOVES, OLDER,
                                   MESSAGES_LOST])
def test_the_rules_hold(rules: Rules):
    result = explore(rules)
    assert result.complete
    assert not result.broken, "\n\n".join(map(why, result.broken.values()))


@pytest.mark.parametrize("rules", [LOST, LOST_AND_OLDER])
def test_a_lost_record_wakes_nobody(rules: Rules):
    # S2 and S4 are not claimed here: the grant is lost with its record, and so is the
    # epoch (it takes two moves to see that, which is among the large bounds).
    result = explore(rules)
    assert result.complete
    assert not result.broken.keys() - {"S2", "S4"}, "\n\n".join(map(why, result.broken.values()))


def test_the_model_reaches_the_ends_that_matter():
    records = {(NAMES[h], host.record.state, host.record.epoch) for state in explore(ONE_PROCESS).every
               for h, host in enumerate(state.hosts) if host.record is not None}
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
