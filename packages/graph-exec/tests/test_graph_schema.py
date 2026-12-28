"""Arguments held against a tool's JSON schema before anything runs."""

from __future__ import annotations

import pytest

from graph_exec.schema import names, problem

ROOT = {
    "type": "object",
    "required": ["path", "mode"],
    "properties": {
        "path": {"type": "string"},
        "limit": {"type": "integer"},
        "deep": {"type": "boolean"},
        "mode": {"enum": ["a", "b"]},
        "line": {"type": ["integer", "null"]},
        "many": {"type": "array", "items": {"type": "string"}},
        # Not understood, so for the host to judge.
        "maybe": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "where": {"$ref": "#/$defs/Where"},
        "odd": {"type": "tuple", "x-own": 1},
    },
    "$defs": {"Where": {"type": "object"}},
}


def wrong(name, value):
    return problem(value, ROOT["properties"][name])


@pytest.mark.parametrize("name,value,says", [
    ("path", 3, "is of type string, not 3"),
    ("path", None, "is of type string, not null"),
    ("limit", "forty", 'is of type integer, not "forty"'),
    ("limit", True, "is of type integer, not true"),
    ("limit", 1.5, "is of type integer, not 1.5"),
    ("limit", "true", 'is of type integer, not "true"'),
    ("limit", "line {{a}}", 'is of type integer, not "line {{a}}"'),
    ("deep", 1, "is of type boolean, not 1"),
    ("mode", "c", 'is one of ["a", "b"], not "c"'),
    ("line", [], "is of type integer or null, not []"),
    ("many", "a", 'is of type array, not "a"'),
])
def test_what_is_sure_to_be_refused_is_reported(name, value, says):
    assert wrong(name, value) == says


@pytest.mark.parametrize("name,value", [
    ("path", "x"), ("path", "{{a}} and {{b}}"), ("limit", 3), ("limit", 3.0),
    ("limit", "{{a.line}}"), ("limit", "40"), ("deep", "True"), ("mode", "b"),
    ("mode", "{{a}}b"), ("line", None), ("many", ["{{a}}", "x"]), ("many", [2]), ("maybe", "x"),
    ("where", 1), ("odd", 1),
])
def test_what_could_be_accepted_passes(name, value):
    assert wrong(name, value) is None


@pytest.mark.parametrize("schema,expected", [
    ({}, ({}, True)),
    ({"type": "object", "properties": {}}, ({}, False)),
    ({"properties": {"a": {}, "b": {}}, "required": ["b", "c"]},
     ({"a": False, "b": True, "c": True}, False)),
    ({"properties": {"a": {}}, "additionalProperties": True}, ({"a": False}, True)),
    ({"properties": {"a": {}}, "additionalProperties": False}, ({"a": False}, False)),
    ({"properties": {"a": {}}, "anyOf": []}, ({"a": False}, True)),
])
def test_which_names_a_tool_takes(schema, expected):
    assert names(schema) == expected
