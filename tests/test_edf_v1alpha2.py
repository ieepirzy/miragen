"""An agent's environment, mirarun.io/v1alpha2 (MiraRun ADR-066). The vectors
are shared with MiraRun; v1alpha1's own golden hashes are in test_edf.py."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from miragen import edf, edf_v1alpha2
from miragen.daemon.spawn import kubernetes_workloads
from miragen.edf import EDFValidationError
from miragen.edf_v1alpha2 import (
    canonical_environment,
    canonical_json,
    environment_sha256,
    validate_environment,
)

VECTORS_FILE = Path(__file__).parent / "contracts" / "edf-v1alpha2-vectors.json"
# The same constant is in MiraRun's tests/unit/test_edf_v1alpha2.py. Change the
# file in both repositories; a valid document keeps its hash.
VECTORS_SHA256 = "efb7182872a4353f5295aeffa363b39c0960e6622361d9fe08db6ca958765cf3"
VECTORS = json.loads(VECTORS_FILE.read_text(encoding="utf-8"))
SMALLEST = VECTORS["valid"][0]["document"]


def _with(variables) -> dict:
    document = copy.deepcopy(SMALLEST)
    document["spec"]["variables"] = variables
    return document


def _errors(document) -> list[dict[str, str]]:
    with pytest.raises(EDFValidationError) as refused:
        validate_environment(document)
    return refused.value.errors


def test_the_vectors_are_the_ones_mirarun_has() -> None:
    assert hashlib.sha256(VECTORS_FILE.read_bytes()).hexdigest() == VECTORS_SHA256


def _patterns_sha256() -> str:
    """Every pattern both repositories must have alike: credential shapes (kind,
    pattern, flags, group) and the names."""
    patterns = [[kind, p.pattern, int(p.flags), group] for kind, p, group in edf_v1alpha2._SHAPES]
    patterns += [["name", edf_v1alpha2.REFUSED_NAME_PATTERN], ["name", edf_v1alpha2.CREDENTIAL_NAME_PATTERN]]
    return hashlib.sha256(json.dumps(patterns).encode()).hexdigest()


def test_the_patterns_are_the_same_in_both_repositories() -> None:
    """A change on one side alone fails here: make it in both, then write the
    new checksum into both copies of the vectors."""
    assert _patterns_sha256() == VECTORS["patterns_sha256"]


@pytest.mark.parametrize("parts", VECTORS["names"]["not_repeated"], ids=lambda parts: parts[0])
def test_a_credential_typed_as_a_name_is_not_repeated(parts) -> None:
    name = "".join(parts)
    for document in (_with({name: "x"}), {**SMALLEST, name: "x"}):
        assert name not in json.dumps(_errors(document))


@pytest.mark.parametrize("case", VECTORS["valid"], ids=lambda case: case["name"])
def test_a_valid_document_has_its_golden_form_and_hash(case) -> None:
    environment = validate_environment(case["document"])
    assert canonical_json(canonical_environment(environment)) == case["canonical"]
    assert environment_sha256(environment) == case["sha256"]
    # The canonical form is itself a document with the same hash.
    assert environment_sha256(validate_environment(json.loads(case["canonical"]))) == case["sha256"]


@pytest.mark.parametrize("case", VECTORS["invalid"], ids=lambda case: case["name"])
def test_an_invalid_document_is_refused_where_it_is_wrong(case) -> None:
    assert [error["loc"] for error in _errors(case["document"])] == [case["at"]]


@pytest.mark.parametrize("name", VECTORS["names"]["refused"])
def test_a_refused_name(name: str) -> None:
    (error,) = _errors(_with({name: "x"}))
    assert error["loc"].startswith("spec.variables.")


@pytest.mark.parametrize("name", VECTORS["names"]["allowed"])
def test_an_allowed_name(name: str) -> None:
    assert validate_environment(_with({name: "x"})).spec.variables == {name: "x"}


@pytest.mark.parametrize("case", VECTORS["values"]["refused"], ids=lambda case: case["kind"])
def test_a_value_that_looks_like_a_credential_is_refused_and_not_repeated(case) -> None:
    value = "".join(case["parts"])
    errors = _errors(_with({"REGION": value}))
    assert [error["loc"] for error in errors] == ["spec.variables.REGION"]
    assert "credential" in errors[0]["message"]
    # Typed where a name belongs, it is not repeated either.
    for document in (_with({value: "x"}), {**SMALLEST, value: "x"}):
        assert value not in json.dumps(_errors(document), ensure_ascii=False)


@pytest.mark.parametrize("value", VECTORS["values"]["allowed"])
def test_an_ordinary_value(value: str) -> None:
    validate_environment(_with({"REGION": value}))


def test_the_limits() -> None:
    limits = VECTORS["limits"]
    count, size = limits["variables"], limits["value_bytes"]
    validate_environment(_with({f"V{i}": "" for i in range(count)}))
    assert _errors(_with({f"V{i}": "" for i in range(count + 1)}))[0]["loc"] == "spec.variables"
    # Bytes, not characters: "\xe4" is two.
    validate_environment(_with({"A": "\xe4" * (size // 2)}))
    assert _errors(_with({"A": "\xe4" * (size // 2) + "a"}))[0]["loc"] == "spec.variables.A"


@pytest.mark.parametrize("case", VECTORS["written"], ids=lambda case: case["name"])
def test_the_size_is_counted_as_written_for_a_shell(case) -> None:
    variables = {name: text * times for name, text, times in case["variables"]}
    written = "".join(edf_v1alpha2.shell_line(*variable) for variable in variables.items())
    assert len(written.encode()) == case["bytes"]
    assert (case["bytes"] <= VECTORS["limits"]["total_bytes"]) is case["fits"]
    if case["fits"]:
        validate_environment(_with(variables))
    else:
        assert [error["loc"] for error in _errors(_with(variables))] == ["spec.variables"]


def test_every_wrong_variable_is_reported_at_once() -> None:
    errors = _errors(_with({"PATH": "x", "FINE": "x", "PORT": 1}))
    assert {error["loc"] for error in errors} == {"spec.variables.PATH", "spec.variables.PORT"}


def test_a_launch_or_a_resolve_does_not_take_this_version() -> None:
    with pytest.raises(EDFValidationError) as refused:
        edf.validate_edf(SMALLEST)
    assert refused.value.errors[0]["loc"] == "apiVersion"
    with pytest.raises(EDFValidationError):
        edf.resolve_edf(SMALLEST)


def test_the_resolver_version_is_its_own() -> None:
    assert edf.RESOLVER_VERSION == "1"
    assert edf_v1alpha2.RESOLVER_VERSION == "v1alpha2/1"


def test_the_credential_names_are_the_spokes() -> None:
    assert edf_v1alpha2.CREDENTIAL_NAME_PATTERN == kubernetes_workloads._CREDENTIAL_NAME.pattern
