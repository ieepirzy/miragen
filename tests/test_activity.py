"""miragen.activity: the action classes and phases of docs/design/run-activity.md."""

import json

import pytest

from miragen.activity import (
    RULES_VERSION,
    annotate,
    bare_name,
    classify,
    classify_event,
    phases,
)


@pytest.mark.parametrize(("name", "args", "expected"), [
    ("mcp__miragen__shell", {"command": "pytest -q tests/"}, "test"),
    ("mcp__miragen__shell", {"command": "cd repo && uv run pytest -x"}, "test"),
    ("mcp__miragen__shell", {"command": "PYTHONPATH=. python -m pytest"}, "test"),
    ("mcp__miragen__shell", {"command": "npm test"}, "test"),
    ("mcp__miragen__shell", {"command": "timeout 60 go test ./..."}, "test"),
    ("mcp__miragen__shell", {"command": "python script.py"}, "shell"),
    ("mcp__miragen__shell", {"command": "rg -n TurnLog miragen/"}, "search"),
    ("mcp__miragen__shell", {"command": "sed -n 1,40p app.py"}, "read"),
    ("mcp__miragen__shell", {"command": "sed -i s/a/b/ app.py"}, "edit"),
    ("mcp__miragen__shell", {"command": "git diff HEAD~1"}, "read"),
    ("mcp__miragen__shell", {"command": "gh pr create --draft"}, "coordinate"),
    ("mcp__miragen__shell", {"command": "docker ps"}, "shell"),
    ("mcp__miragen__shell", {}, "shell"),
    ("Bash", json.dumps({"command": "cat README.md"}), "read"),
    ("mcp__fs__read_file", {"path": "a"}, "read"),
    ("mcp__fs__write_file", {"path": "a"}, "edit"),
    ("mcp__fs__search_files", {}, "search"),
    ("WebSearch", {}, "search"),
    ("WebFetch", {}, "read"),
    ("mcp__miradesign__post", {}, "coordinate"),
    ("miradesign.claim", {}, "coordinate"),
    ("mcp__github__merge_pr", {}, "coordinate"),
    ("mcp__miragen__ask_human", {}, "ask"),
    ("mcp__weather__forecast", {}, "tool"),
    ("", None, "tool"),
])
def test_classify(name, args, expected):
    assert classify(name, args) == expected


def test_truncated_args_still_find_the_command():
    args = '{"command": "pytest tests/test_a.py", "env": "' + "x" * 3000
    assert classify("mcp__miragen__shell", args[:2000]) == "test"


def test_bare_name():
    assert bare_name("mcp__github__merge_pr") == ("github", "merge_pr")
    assert bare_name("miradesign.post") == ("miradesign", "post")
    assert bare_name("Read") == (None, "Read")


def test_classify_never_raises_on_odd_args():
    assert classify("mcp__x__shell", object()) == "shell"
    assert classify("mcp__x__shell", '{"command": "unterminated \'quote') == "shell"


def _tool(seq, name, **args):
    return {"seq": seq, "type": "item.completed",
            "item": {"type": "tool_call", "name": name, "args": json.dumps(args), "status": "completed"}}


def test_classify_event_kinds():
    assert classify_event({"type": "turn.completed"}) == "turn_end"
    assert classify_event({"type": "turn.failed"}) == "turn_end"
    assert classify_event({"type": "intervention.requested"}) == "ask"
    assert classify_event({"type": "item.completed", "item": {"type": "agent_message"}}) == "message"
    assert classify_event({"type": "session.rotated"}) is None


def test_a_stored_class_is_used_only_at_the_current_rules_version():
    event = _tool(1, "mcp__x__weird")
    assert classify_event({**event, "class": "edit", "class_v": RULES_VERSION}) == "edit"
    assert classify_event({**event, "class": "edit", "class_v": RULES_VERSION - 1}) == "tool"
    assert classify_event({**event, "class": "nonsense", "class_v": RULES_VERSION}) == "tool"


def _phase_names(events):
    _classified, grouped = annotate(events)
    return [p["phase"] for p in grouped], grouped


def test_phases_are_sticky():
    events = [
        _tool(1, "mcp__fs__read_file"), _tool(2, "mcp__fs__search_files"),
        _tool(3, "mcp__fs__edit_file"), _tool(4, "mcp__fs__edit_file"),
        _tool(5, "mcp__fs__read_file"),  # one read amid edits stays in change
        _tool(6, "mcp__fs__edit_file"),
        _tool(7, "mcp__miragen__shell", command="pytest"),
        _tool(8, "mcp__miragen__shell", command="pytest -x"),
        {"seq": 9, "type": "turn.completed"},
    ]
    names, grouped = _phase_names(events)
    assert names == ["explore", "change", "verify", "done"]
    # The switch takes the step that started it: both edits are in change,
    # both test runs in verify.
    assert grouped[1]["first_seq"] == 3 and grouped[1]["counts"] == {"edit": 3, "read": 1}
    assert grouped[2]["first_seq"] == 7 and grouped[2]["counts"] == {"test": 2}
    assert grouped[0]["last_seq"] == 2
    assert sum(p["steps"] for p in grouped) == 9


def test_first_evidence_sets_the_phase_and_earlier_steps_join_it():
    events = [{"seq": 1, "type": "item.completed", "item": {"type": "agent_message"}},
              _tool(2, "mcp__miragen__shell", command="docker ps"),
              _tool(3, "mcp__fs__edit_file")]
    names, grouped = _phase_names(events)
    assert names == ["change"]
    assert grouped[0]["first_seq"] == 1 and grouped[0]["steps"] == 3


def test_blocked_switches_at_once_and_ends_on_the_answer():
    events = [_tool(1, "mcp__fs__read_file"), {"seq": 2, "type": "intervention.requested"},
              {"seq": 3, "type": "intervention.answered"}, _tool(4, "mcp__fs__edit_file"),
              _tool(5, "mcp__fs__edit_file")]
    names, grouped = _phase_names(events)
    assert names == ["explore", "blocked", "change"]
    assert grouped[1]["last_seq"] == 3
    assert grouped[2]["first_seq"] == 4 and grouped[2]["steps"] == 2


def test_after_an_answer_the_earlier_phase_resumes():
    events = [_tool(1, "mcp__fs__edit_file"), {"seq": 2, "type": "intervention.requested"},
              {"seq": 3, "type": "intervention.answered"},
              _tool(4, "mcp__weather__forecast"),
              {"seq": 5, "type": "item.completed", "item": {"type": "agent_message"}},
              {"seq": 6, "type": "turn.completed"}]
    names, grouped = _phase_names(events)
    assert names == ["change", "blocked", "change", "done"]
    assert grouped[2]["first_seq"] == 4 and grouped[2]["steps"] == 2
    assert grouped[3]["steps"] == 1


def test_a_lone_step_of_another_kind_stays_put():
    events = [_tool(1, "mcp__fs__edit_file"), _tool(2, "mcp__fs__edit_file"),
              _tool(3, "mcp__fs__read_file"), _tool(4, "mcp__fs__edit_file")]
    names, grouped = _phase_names(events)
    assert names == ["change"] and grouped[0]["steps"] == 4


def test_a_run_with_no_evidence_still_groups():
    names, _ = _phase_names([_tool(1, "mcp__weather__forecast")])
    assert names == ["explore"]
    assert phases([]) == []
