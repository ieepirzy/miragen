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
        "maybe": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "where": {"$ref": "#/$defs/Where"},
        "many": {"type": "array", "items": {"type": "string"}},
        "odd": {"type": "tuple", "x-own": 1},
        "loop": {"$ref": "#/properties/loop"},
        "gone": {"$ref": "#/$defs/None"},
    },
    "$defs": {"Where": {"type": "object", "properties": {"line": {"type": ["integer", "null"]}}}},
}


def wrong(name, value):
    return problem(value, ROOT["properties"][name], ROOT)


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
    ("maybe", "x", "is none of the kinds it can be"),
    ("where", {"line": []}, "has a wrong 'line', which is of type integer or null, not []"),
    ("many", ["a", 2], "has a wrong item 1, which is of type string, not 2"),
    ("many", "a", 'is of type array, not "a"'),
])
def test_what_is_sure_to_be_refused_is_reported(name, value, says):
    assert wrong(name, value) == says


@pytest.mark.parametrize("name,value", [
    ("path", "x"), ("path", "{{a}} and {{b}}"), ("limit", 3), ("limit", 3.0),
    ("limit", "{{a.line}}"), ("limit", "40"), ("deep", "True"), ("mode", "b"),
    ("mode", "{{a}}b"), ("maybe", None), ("where", {"line": None, "more": 1}), ("where", "{{a[0]}}"),
    ("many", ["{{a}}", "x"]), ("odd", 1), ("loop", 1), ("gone", 1),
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
