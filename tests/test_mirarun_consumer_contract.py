"""MiraRun's consumer contract, replayed against this MiraGen.

MiraRun is MiraGen's control plane. What it depends on (the capabilities it
requires, the requests its MiraGen client sends, the statuses and response
fields it reads, the EDF documents it expects resolved or refused, and the
allowlist it applies to the change reviewer's resolution) is exported by
MiraRun as docs/contracts/miragen-api/consumer-contract.json and vendored
here as tests/contracts/mirarun-consumer-contract.json. This module replays
it against the real agent app (`miragen.app.app`, running a pydantic-ai
`test` model, so no credential and no network) and against miragend's
contract routes (`miragen.daemon.contract`), which route to that same app.
A change here that breaks MiraRun fails these tests, with a message naming
the endpoint or fixture and what MiraRun needs instead. MiraRun's own
`miragen-provider-contract` CI job stays as the end-to-end backstop.

A deliberate break is a reviewed change to the vendored file, made in step
with MiraRun. Re-vendor from a commit on MiraRun main (a pull request's own
commits are gone after a squash merge); from this checkout, with a mirarun
checkout at ../mirarun:

    git -C ../mirarun fetch origin main
    sha=$(git -C ../mirarun rev-parse origin/main)
    git -C ../mirarun show "$sha:docs/contracts/miragen-api/consumer-contract.json" \\
      | python -c 'import json, sys; c = json.load(sys.stdin); c["vendored_from"] = {"repository": "ieepirzy/mirarun", "path": "docs/contracts/miragen-api/consumer-contract.json", "commit": sys.argv[1]}; print(json.dumps(c, indent=2, sort_keys=True))' "$sha" \\
      > tests/contracts/mirarun-consumer-contract.json

`vendored_from` records where the copy came from; nothing else in the file
is edited by hand. MiraRun's nightly provider contract run fails while this
copy differs from its export (mirarun docs/contracts/miragen-api/README.md).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest
from fastapi.testclient import TestClient

CONTRACT_PATH = Path(__file__).parent / "contracts" / "mirarun-consumer-contract.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text())
# The contract versions this replay understands; a new one needs this
# module updated alongside the vendored file.
KNOWN_CONTRACT_VERSIONS = {1}
ENDPOINTS: dict[str, Any] = CONTRACT["endpoints"]
PLACEHOLDERS: dict[str, str] = CONTRACT["placeholders"]
TOKEN = "mirarun-consumer-contract-token"
AUTH = {CONTRACT["auth"]["header"]: TOKEN}
# The run MiraRun launches: its EDF names the agent and the agent's model.
LAUNCH_EDF: dict[str, Any] = ENDPOINTS["launch"]["request"]["body"]["edf"]
AGENT_NAME: str = LAUNCH_EDF["metadata"]["name"]
AGENT_MODEL: str = LAUNCH_EDF["spec"]["executor"]["model"]
# The statuses after which MiraRun's projector stops polling a run.
TERMINAL: list[str] = CONTRACT["run_statuses"]["terminal"]
# Terminal statuses MiraRun accepts that no MiraGen has ever reported: they
# need not be in MiraGen's own vocabulary.
NEVER_REPORTED_BY_MIRAGEN = {"cancelled"}


class ContractBroken(AssertionError):
    """MiraGen answered in a way MiraRun cannot use."""


# ── Replay helpers ───────────────────────────────────────────────────────────


def _fill(value: Any, values: dict[str, str]) -> Any:
    """The contract's request with its placeholders (`{run_id}`, ...)
    replaced by what this MiraGen assigned."""
    if isinstance(value, dict):
        return {key: _fill(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, values) for item in value]
    if isinstance(value, str):
        for name, placeholder in PLACEHOLDERS.items():
            if name in values:
                value = value.replace(placeholder, values[name])
    return value


def _send(
    client: TestClient,
    endpoint: str,
    *,
    body: dict[str, Any] | None = None,
    query: dict[str, str] | None = None,
    **values: str,
) -> httpx.Response:
    """The request MiraRun sends for `endpoint`, as the contract captured
    it, or with `body`/`query` given in its place."""
    request = _fill(ENDPOINTS[endpoint]["request"], values)
    kwargs: dict[str, Any] = {"headers": AUTH}
    params = query if query is not None else request.get("query")
    if params:
        kwargs["params"] = params
    payload = body if body is not None else request.get("body")
    if payload is not None:
        kwargs["json"] = payload
    return client.request(request["method"], request["path"], **kwargs)


def _validate(schema: dict[str, Any], instance: Any, where: str) -> None:
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(instance),
        key=lambda error: list(error.absolute_path),
    )
    if errors:
        details = "; ".join(
            f"{'/'.join(str(part) for part in error.absolute_path) or '(body)'}: {error.message}"
            for error in errors[:5]
        )
        raise ContractBroken(f"{where}: the response is not what MiraRun parses: {details}")


def _one_trigger(binding: dict[str, Any], where: str) -> None:
    schedule = binding.get("schedule") or {}
    set_triggers = [key for key in ("cron", "every_s", "at") if schedule.get(key) is not None]
    if len(set_triggers) != 1:
        raise ContractBroken(
            f"{where}: MiraRun needs exactly one of cron, every_s and at in a binding's "
            f"schedule, got {set_triggers}"
        )


def _check_invariants(
    endpoint: str, body: Any, where: str, values: dict[str, str]
) -> None:
    for invariant in ENDPOINTS[endpoint].get("invariants", []):
        kind, _, field = invariant.partition(":")
        if kind == "count_matches":
            if body.get("count") != len(body.get(field) or []):
                raise ContractBroken(f"{where}: `count` must equal the length of `{field}`")
        elif kind == "echoes_run_id":
            if body.get("run_id") != values["run_id"]:
                raise ContractBroken(
                    f"{where}: `run_id` must be the run asked for ({values['run_id']}), "
                    f"got {body.get('run_id')!r}"
                )
        elif kind == "echoes_schedule_name":
            binding = body.get("deleted", body)
            if binding.get("name") != values["schedule_name"]:
                raise ContractBroken(f"{where}: the binding returned must be the one asked for")
        elif kind == "one_schedule_trigger":
            _one_trigger(body, where)
        elif kind == "publication_published":
            if body.get("status") != "published":
                raise ContractBroken(f"{where}: a 200 publication must have status published")
        elif kind == "owned_bindings_read":
            owned = re.compile(CONTRACT["owned_binding_name_pattern"])
            schema = ENDPOINTS["put_schedule"]["responses"]["ok"]
            for item in body.get("schedules", []):
                if isinstance(item, dict) and owned.fullmatch(str(item.get("name"))):
                    _validate(schema, item, f"{where} binding {item['name']}")
                    _one_trigger(item, f"{where} binding {item['name']}")
        else:
            raise AssertionError(
                f"the vendored contract names invariant {invariant!r}, which this replay "
                "does not implement: update tests/test_mirarun_consumer_contract.py"
            )


def _expect(
    endpoint: str, response: httpx.Response, meaning: str, **values: str
) -> Any:
    """Assert MiraRun reads `response` as `meaning` and can parse it; the
    parsed body."""
    spec = ENDPOINTS[endpoint]
    request = _fill(spec["request"], values)
    where = f"{request['method']} {request['path']} ({endpoint})"
    statuses: dict[str, str] = spec["statuses"]
    read_as = statuses.get(str(response.status_code), "unavailable")
    if read_as != meaning:
        raise ContractBroken(
            f"{where}: answered HTTP {response.status_code}, which MiraRun reads as "
            f"{read_as!r}; it needs {meaning!r} (it reads {statuses}, anything else as "
            f"an outage). Body: {response.text[:400]}"
        )
    schema = spec.get("responses", {}).get(meaning)
    if schema is None:
        return response.text
    body = response.json()
    _validate(schema, body, where)
    if meaning == "ok":
        _check_invariants(endpoint, body, where, values)
    return body


def _capabilities_hold(advertised: list[str], required: list[str], where: str) -> None:
    alternatives: dict[str, list[str]] = CONTRACT["capabilities"]["alternatives"]
    missing = [
        capability
        for capability in required
        if not set(alternatives.get(capability, [capability])) & set(advertised)
    ]
    if missing:
        raise ContractBroken(
            f"{where} does not advertise {missing}, which MiraRun requires "
            f"(it advertises {sorted(advertised)})"
        )


def _resolve_body(edf: dict[str, Any]) -> dict[str, Any]:
    """MiraRun's resolve request with `edf` in it."""
    body = copy.deepcopy(ENDPOINTS["resolve"]["request"]["body"])
    body["edf"] = edf
    return body


def _launch(client: TestClient) -> tuple[str, dict[str, Any]]:
    """Resolve and launch the run as MiraRun does; its id and launch body."""
    resolved = _expect(
        "resolve", _send(client, "resolve", body=_resolve_body(LAUNCH_EDF)), "ok"
    )
    values = {"resolved_sha256": resolved["sha256"]}
    launched = _expect("launch", _send(client, "launch", **values), "ok", **values)
    if launched["duplicate"] is not False:
        raise ContractBroken("POST /runs: a first launch must answer duplicate: false")
    if launched["snapshot_sha256"] != resolved["sha256"]:
        raise ContractBroken(
            "POST /runs: snapshot_sha256 must be the hash /profiles/resolve returned, "
            "which MiraRun pinned as expected_sha256"
        )
    return launched["run_id"], values


def _settle(client: TestClient, run_id: str) -> dict[str, Any]:
    """The run once it reaches a status MiraRun treats as terminal."""
    deadline = time.monotonic() + 20
    while True:
        record = _expect("get_run", _send(client, "get_run", run_id=run_id), "ok", run_id=run_id)
        if record["status"] in TERMINAL:
            return record
        if time.monotonic() > deadline:
            raise ContractBroken(
                f"GET /runs/{run_id}: the run never reached a status MiraRun treats as "
                f"terminal {TERMINAL}; it is {record['status']!r}, so MiraRun would poll it "
                "forever"
            )
        time.sleep(0.05)


def _cursor_problems(after: int, page: dict[str, Any]) -> list[str]:
    """MiraRun's projector rules for one event page read after `after`
    (mirarun projector/runs.py `_validate_page`), named in the contract."""
    events = CONTRACT["events"]
    sequences = [event["seq"] for event in page["events"]]
    broken = {
        "next_after_never_moves_backwards": page["next_after"] < after,
        "next_after_advances_while_has_more": page["has_more"] and page["next_after"] <= after,
        "sequences_strictly_increase": sequences != sorted(set(sequences)),
        "sequences_are_after_the_cursor": any(sequence <= after for sequence in sequences),
        "next_after_is_the_last_sequence": bool(sequences) and page["next_after"] != sequences[-1],
        "event_schema_is_supported": any(
            event["schema"] not in events["supported_schemas"] for event in page["events"]
        ),
    }
    unknown = set(events["cursor_rules"]) - set(broken)
    if unknown:
        raise AssertionError(
            f"the vendored contract names cursor rules {sorted(unknown)}, which this replay "
            "does not implement: update tests/test_mirarun_consumer_contract.py"
        )
    return [rule for rule in events["cursor_rules"] if broken[rule]]


def _read_events(client: TestClient, run_id: str) -> list[dict[str, Any]]:
    """The run's events, paged one at a time from the start, as MiraRun's
    projector reads them: every page must keep its cursor rules."""
    events: list[dict[str, Any]] = []
    after = 0
    for _ in range(1000):
        query = {**ENDPOINTS["get_events"]["request"]["query"], "after": str(after), "limit": "1"}
        page = _expect(
            "get_events", _send(client, "get_events", query=query, run_id=run_id), "ok",
            run_id=run_id,
        )
        problems = _cursor_problems(after, page)
        if problems:
            raise ContractBroken(
                f"GET /runs/{run_id}/events?after={after}&limit=1: MiraRun's projector refuses "
                f"this page ({', '.join(problems)}): {json.dumps(page)[:400]}"
            )
        events += page["events"]
        if not page["has_more"]:
            return events
        after = page["next_after"]
    raise ContractBroken(f"GET /runs/{run_id}/events: has_more never ended")


# ── The services under test ──────────────────────────────────────────────────


def _profile_yaml() -> str:
    return (
        f"name: {AGENT_NAME}\n"
        "mode: hybrid\n"
        "triggers:\n"
        "  - type: http\n"
        "spec:\n"
        f"  model: {AGENT_MODEL}\n"
        "  instructions: Exercise MiraRun's consumer contract.\n"
    )


@contextmanager
def _agent_app(state: Path) -> Iterator[TestClient]:
    """The real agent app serving one model-tier agent, whose model is
    pydantic-ai's `test` model (the one MiraRun's EDF names)."""
    import yaml

    import miragen.app as app_module
    from miragen.factory import build_agent
    from miragen.models import AgentProfile
    from miragen.runs import RunStore
    from miragen.schedules import ScheduleStore

    profile = AgentProfile.model_validate(yaml.safe_load(_profile_yaml()))
    agent, limits = build_agent(profile)
    saved = {
        name: getattr(app_module, name, None)
        for name in ("_profile", "_agent", "_limits", "_harness", "_run_store", "_schedule_store")
    }
    original_lifespan = app_module.app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(_app):
        app_module._profile = profile
        app_module._agent = agent
        app_module._limits = limits
        app_module._harness = None
        app_module._run_store = RunStore(root=state / "runs", retention=50)
        app_module._schedule_store = ScheduleStore(root=state / "schedules")
        yield

    app_module.app.router.lifespan_context = lifespan
    try:
        with TestClient(app_module.app) as client:
            yield client
    finally:
        app_module.app.router.lifespan_context = original_lifespan
        for name, value in saved.items():
            setattr(app_module, name, value)


def _forward_to(agent: TestClient) -> httpx.MockTransport:
    """miragend's transport to its managed agent: the agent app above."""

    def handle(request: httpx.Request) -> httpx.Response:
        answer = agent.request(
            request.method,
            request.url.path,
            params=request.url.params,
            content=request.content or None,
            headers={
                key: value
                for key, value in request.headers.items()
                if key.lower() in ("x-miragen-token", "content-type")
            },
        )
        return httpx.Response(
            answer.status_code,
            content=answer.content,
            headers={"content-type": answer.headers.get("content-type", "application/json")},
        )

    return httpx.MockTransport(handle)


@pytest.fixture
def agent(tmp_path, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", TOKEN)
    with _agent_app(tmp_path / "agent") as client:
        yield client


@pytest.fixture
def daemon(tmp_path, agent) -> TestClient:
    """miragend serving the run-control contract, managing the agent above."""
    from miragen.daemon.api import create_app
    from tests.test_daemon_api import _make_core

    core = _make_core(tmp_path / "daemon")
    core.create_agent(AGENT_NAME, _profile_yaml())
    app = create_app(
        core,
        token="miragend-lifecycle-token",
        internal_token=TOKEN,
        contract_transport=_forward_to(agent),
    )
    return TestClient(app)


SERVICES = ("agent", "daemon")


@pytest.fixture(params=SERVICES)
def service(request) -> TestClient:
    return request.getfixturevalue(request.param)


# ── The contract ─────────────────────────────────────────────────────────────


def test_the_vendored_copy_names_its_source() -> None:
    assert CONTRACT["contract"] == "mirarun/miragen-consumer"
    assert CONTRACT["contract_version"] in KNOWN_CONTRACT_VERSIONS
    vendored = CONTRACT["vendored_from"]
    assert vendored["repository"] == CONTRACT["source"]["repository"] == "ieepirzy/mirarun"
    assert vendored["path"] == CONTRACT["source"]["path"]
    assert re.fullmatch(r"[0-9a-f]{40}", vendored["commit"]), vendored["commit"]


def test_health_advertises_what_mirarun_requires(service, request) -> None:
    health = _expect("health", _send(service, "health"), "ok")
    which = request.node.callspec.params["service"]
    required = list(CONTRACT["capabilities"]["required"])
    if which == "agent":
        required += CONTRACT["capabilities"]["required_on_agent"]
    _capabilities_hold(health["capabilities"], required, f"the {which}'s /health")


def test_the_control_routes_refuse_a_request_without_the_token(service, request) -> None:
    probes = [ENDPOINTS["resolve"]["request"]]
    if request.node.callspec.params["service"] == "agent":
        probes.append(CONTRACT["auth"]["protected_probe"])
    for probe in probes:
        response = service.request(probe["method"], probe["path"], json=probe.get("body"))
        assert response.status_code in CONTRACT["auth"]["refused_statuses"], (
            f"{probe['method']} {probe['path']} without {CONTRACT['auth']['header']} "
            f"answered {response.status_code}: MiraRun requires it refused"
        )


@pytest.mark.parametrize(
    "fixture", CONTRACT["edf_fixtures"], ids=[f["name"] for f in CONTRACT["edf_fixtures"]]
)
def test_resolve_answers_each_fixture_as_mirarun_expects(service, fixture) -> None:
    expect = fixture["expect"]
    response = _send(service, "resolve", body=_resolve_body(fixture["edf"]))
    try:
        resolution = _expect("resolve", response, expect["meaning"])
    except ContractBroken as broken:
        raise ContractBroken(f"{fixture['source']}: {broken}") from None
    check = expect.get("check")
    if check == "change_review_resolution":
        problems = _change_review_problems(resolution, fixture["edf"])
        if problems:
            raise ContractBroken(
                "MiraRun's change reviewer refuses this resolution of its environment "
                "(mirarun application/change_review_environment.py resolution_problems): "
                + "; ".join(problems)
            )
    elif check is not None:
        raise AssertionError(
            f"the vendored contract names check {check!r}, which this replay does not "
            "implement: update tests/test_mirarun_consumer_contract.py"
        )


def test_a_run_launches_and_is_read_as_mirarun_does(service, request) -> None:
    run_id, values = _launch(service)
    replay = _expect("launch", _send(service, "launch", **values), "ok", **values)
    if replay["duplicate"] is not True or replay["run_id"] != run_id:
        raise ContractBroken(
            "POST /runs: relaunching with the same idempotency_key must answer the same "
            "run with duplicate: true (MiraRun's recovery contract)"
        )
    _settle(service, run_id)
    events = _read_events(service, run_id)
    assert len(events) >= 2, "too few events to exercise the cursor"
    if request.node.callspec.params["service"] == "agent":
        # An agent's own run list; miragend serves no GET /runs.
        listed = _expect("list_runs", _send(service, "list_runs"), "ok")
        assert run_id in [run["run_id"] for run in listed["runs"]]

    for control, meaning in CONTRACT["model_tier_run_controls"].items():
        _expect(control, _send(service, control, run_id=run_id), meaning, run_id=run_id)


def test_a_run_whose_model_fails_ends_in_a_terminal_status(agent) -> None:
    """MiraRun stops polling a run only at one of its terminal statuses, so
    a failed run must reach one too."""
    from pydantic_ai.models.function import FunctionModel

    import miragen.app as app_module

    def fail(_messages, _info):
        raise RuntimeError("the model failed")

    app_module._agent.model = FunctionModel(fail, model_name=AGENT_MODEL)
    resolved = _expect("resolve", _send(agent, "resolve", body=_resolve_body(LAUNCH_EDF)), "ok")
    body = copy.deepcopy(ENDPOINTS["launch"]["request"]["body"])
    body["idempotency_key"] += "-fails"
    body["expected_sha256"] = resolved["sha256"]
    values = {"resolved_sha256": resolved["sha256"]}
    launched = _expect("launch", _send(agent, "launch", body=body, **values), "ok", **values)
    record = _settle(agent, launched["run_id"])
    assert record["status"] != "succeeded", record
    _read_events(agent, launched["run_id"])


def test_every_terminal_status_miragen_reports_keeps_its_name(agent) -> None:
    """A run record from before a rename (an executor-tier run's
    `abandoned`, say) must still read as terminal to MiraRun."""
    import miragen.app as app_module

    schema = app_module.app.openapi()["components"]["schemas"]["RunRecord"]["properties"]["status"]
    vocabulary = set(schema.get("enum") or [])
    assert vocabulary, schema
    missing = set(TERMINAL) - NEVER_REPORTED_BY_MIRAGEN - vocabulary
    if missing:
        raise ContractBroken(
            f"RunRecord.status no longer has {sorted(missing)}, which MiraRun treats as "
            f"terminal (it has {sorted(vocabulary)})"
        )


def test_unknown_runs_are_not_found(service) -> None:
    missing = {"run_id": "0" * 32}
    for endpoint in ("get_run", "get_events"):
        _expect(endpoint, _send(service, endpoint, **missing), "not_found", **missing)


def test_managed_schedules_reconcile_as_mirarun_does(agent) -> None:
    advertised = _expect("health", _send(agent, "health"), "ok")["capabilities"]
    put = ENDPOINTS["put_schedule"]
    body = copy.deepcopy(put["request"]["body"])
    for field, capability in put.get("optional_fields", {}).items():
        if capability not in advertised:
            body.pop(field, None)
    name = put["request"]["path"].rsplit("/", 1)[1]
    values = {"schedule_name": name}

    created = _expect("put_schedule", _send(agent, "put_schedule", body=body), "ok", **values)
    if "instance" in body and created.get("instance") != body["instance"]:
        raise ContractBroken("PUT /schedules/{name}: the binding must keep its instance")
    conflict = _expect(
        "put_schedule", _send(agent, "put_schedule", body=body), "conflict", **values
    )
    current = (conflict.get("detail") or {}).get("current")
    if current is None or current["version"] != created["version"]:
        raise ContractBroken(
            "PUT /schedules/{name}: a create over an existing binding must answer 409 with "
            "the binding as it stands in detail.current"
        )
    update = {**body, "expected_version": created["version"]}
    update.pop("instance", None)
    updated = _expect(
        "put_schedule", _send(agent, "put_schedule", body=update), "ok", **values
    )
    if updated["version"] != created["version"] + 1:
        raise ContractBroken("PUT /schedules/{name}: an update must bump the version by one")
    listed = _expect("list_schedules", _send(agent, "list_schedules"), "ok")
    assert [item["name"] for item in listed["schedules"]] == [name]
    _expect(
        "delete_schedule",
        _send(agent, "delete_schedule", query={"expected_version": str(updated["version"])}),
        "ok",
        **values,
    )
    _expect(
        "delete_schedule",
        _send(agent, "delete_schedule", query={"expected_version": str(updated["version"])}),
        "not_found",
        **values,
    )


# ── The change reviewer's resolution (ADR-052) ───────────────────────────────


def _without_empty(value: Any) -> Any:
    """`value` without null, {} and [] members (MiraRun's _without_empty)."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            cleaned = _without_empty(item)
            if cleaned is None or cleaned == {} or cleaned == []:
                continue
            out[key] = cleaned
        return out
    if isinstance(value, list):
        return [_without_empty(item) for item in value]
    return value


def _capability(entry: Any) -> tuple[str | None, Any]:
    if isinstance(entry, str):
        return entry, None
    if isinstance(entry, dict) and len(entry) == 1:
        return next(iter(entry.items()))
    return None, None


def _change_review_problems(resolution: dict[str, Any], edf: dict[str, Any]) -> list[str]:
    """What MiraRun's `resolution_problems` would refuse in MiraGen's
    resolution of the reviewer's environment, as far as MiraGen decides it."""
    rules = CONTRACT["change_review_resolution"]
    problems: list[str] = []
    canonical = resolution.get("canonical")
    if not isinstance(canonical, dict):
        return ["the resolution has no canonical document"]
    serialized = json.dumps(
        canonical,
        sort_keys=rules["canonical_json"]["sort_keys"],
        separators=tuple(rules["canonical_json"]["separators"]),
        ensure_ascii=rules["canonical_json"]["ensure_ascii"],
        allow_nan=False,
    )
    if hashlib.sha256(serialized.encode("utf-8")).hexdigest() != resolution.get("sha256"):
        problems.append("sha256 is not the SHA-256 of the canonical document's canonical JSON")
    problems += [f"canonical: {p}" for p in _canonical_problems(canonical, edf, rules)]

    profile = resolution.get("resolved_profile")
    if not isinstance(profile, dict) or not isinstance(profile.get("spec"), dict):
        return [*problems, "the resolution has no model-tier profile (resolved_profile.spec)"]
    rule = rules["profile"]
    problems += [f"resolved_profile.{key} is not allowed" for key in sorted(set(profile) - set(rule["allowed_keys"]))]
    problems += [
        f"resolved_profile.{key} must be {default!r}, is {profile[key]!r}"
        for key, default in sorted(rule["defaults"].items())
        if key in profile and profile[key] != default
    ]
    if profile.get("mode") != rule["mode"]:
        problems.append(f"resolved_profile.mode must be {rule['mode']!r}")
    if profile.get("triggers") != rule["triggers"]:
        problems.append(f"resolved_profile.triggers must be {rule['triggers']!r}")

    spec, rule = profile["spec"], rules["spec"]
    problems += [f"resolved_profile.spec.{key} is not allowed" for key in sorted(set(spec) - set(rule["allowed_keys"]))]
    problems += [
        f"resolved_profile.spec.{key} must be {default!r}"
        for key, default in sorted(rule["defaults"].items())
        if key in spec and spec[key] != default
    ]
    model = spec.get("model")
    if not (isinstance(model, str) and re.fullmatch(rule["model_pattern"], model)):
        problems.append(f"resolved_profile.spec.model {model!r} is not a claude-code:<alias> model")
    elif model != canonical["spec"]["executor"].get("model"):
        problems.append("resolved_profile.spec.model must be the canonical document's")
    servers, thinking = [], 0
    for entry in spec.get("capabilities") or []:
        name, config = _capability(entry)
        if name == "MCP":
            servers.append(config)
        elif name == "Thinking" and isinstance(config, dict) and set(config) <= set(rule["thinking_keys"]):
            thinking += 1
        else:
            problems.append(f"resolved capability {name or entry!r} is not allowed")
    if thinking > 1:
        problems.append("the Thinking capability appears more than once")
    if not (
        len(servers) == 1
        and isinstance(servers[0], dict)
        and sorted(servers[0]) == rule["mcp_server_keys"]
        and servers[0].get("url") == rules["review_url"]
        and servers[0].get("bearer_token_env") == rules["credential_variable"]
    ):
        problems.append(
            f"the MCP capabilities must be exactly the broker's {rules['review_url']}, with "
            f"only {rule['mcp_server_keys']}, bearer {rules['credential_variable']}: {servers}"
        )

    bindings = resolution.get("secret_bindings") or []
    if len(bindings) != 1 or not (
        isinstance(bindings[0], dict)
        and str(bindings[0].get("provider_ref") or "").startswith(rules["credential_provider_scheme"])
        and bindings[0].get("environment_variable") == rules["credential_variable"]
    ):
        problems.append(f"secret_bindings must be exactly the run's credential: {bindings}")
    if resolution.get("repository_plan"):
        problems.append("repository_plan must be empty")
    workspace = resolution.get("workspace_plan")
    network = canonical["spec"].get("network")
    if not isinstance(workspace, dict):
        problems.append("the resolution has no workspace_plan")
    else:
        if workspace.get("variables"):
            problems.append("workspace_plan.variables must be empty")
        if _without_empty(workspace.get("lifecycle")):
            problems.append("workspace_plan.lifecycle must run nothing")
        if workspace.get("network") != network:
            problems.append("workspace_plan.network must be the canonical document's")
    on_allowlist = isinstance(network, dict) and network.get("outbound") == "allowlist"
    allowed = rules["allowed_warnings"] if on_allowlist else []
    for warning in resolution.get("warnings") or []:
        if warning not in allowed:
            problems.append(f"warning {warning!r} is not one MiraRun accepts")
    return problems


def _canonical_problems(
    canonical: dict[str, Any], edf: dict[str, Any], rules: dict[str, Any]
) -> list[str]:
    """The canonical document against the reviewer's template, defaults
    aside (MiraRun's _document_problems with canonical=True)."""
    rule = rules["canonical"]
    spec = canonical.get("spec")
    if not isinstance(spec, dict):
        return ["no spec"]
    # MiraRun runs validate_edf on the canonical document without its empty
    # members, the workspace kept; the contract's EDF schema is its rule set.
    document = _without_empty(canonical)
    document.setdefault("spec", {})["workspace"] = spec.get("workspace")
    if rule.get("validate_with") is not None:
        validator = jsonschema.Draft202012Validator(CONTRACT[rule["validate_with"]])
        problems = [
            f"not a valid EDF ({'/'.join(map(str, error.absolute_path)) or '(document)'}: "
            f"{error.message})"
            for error in sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path))
        ]
    else:
        problems = []
    cleaned = _without_empty(spec)
    problems += [f"spec.{key} is not allowed" for key in sorted(set(cleaned) - set(rule["spec_keys"]))]
    executor = cleaned.get("executor") or {}
    inert = rule["executor_inert_defaults"]
    problems += [
        f"spec.executor.{key} is not allowed"
        for key in sorted(set(executor) - set(rule["executor_free_keys"]) - set(inert))
    ]
    problems += [
        f"spec.executor.{key} must be {inert[key]!r}"
        for key in sorted(set(inert) & set(executor))
        if executor[key] != inert[key]
    ]
    if executor.get("kind") != rule["executor_kind"]:
        problems.append(f"spec.executor.kind must be {rule['executor_kind']!r}")
    if executor.get("model") != edf["spec"]["executor"]["model"]:
        problems.append("spec.executor.model must be the document's")
    if (spec.get("workspace") or {}).get("repositories") != []:
        problems.append("spec.workspace.repositories must be []")
    tools = cleaned.get("tools") or {}
    problems += [f"spec.tools.{name} must be false" for name in rule["off_tools"] if tools.get(name) is not False]
    if "preset" in tools:
        problems.append("spec.tools.preset is not allowed")
    secrets = cleaned.get("secrets") or []
    credential = rule["credential_secret"]
    if len(secrets) != credential["count"] or not all(
        str(secret.get("providerRef") or "").startswith(credential["provider_ref_prefix"])
        and secret.get("exposeAs") == credential["expose_as"]
        for secret in secrets
    ):
        problems.append(f"spec.secrets must be exactly the run's credential: {secrets}")
    servers = tools.get("mcpServers") or []
    secret_name = secrets[0].get("name") if len(secrets) == 1 else None
    expected = {
        **rule["review_server"],
        "url": rules["review_url"],
        "auth": {"bearerTokenSecretRef": secret_name},
    }
    if len(servers) != 1 or {k: v for k, v in servers[0].items() if k != "name"} != expected:
        problems.append(f"spec.tools.mcpServers must be exactly the broker's: {servers}")
    if cleaned.get("network") not in rule["network"]["accepted"]:
        problems.append(
            f"spec.network {cleaned.get('network')} is not one MiraRun accepts for the "
            f"broker: {rule['network']['accepted']}"
        )
    if cleaned.get("lifecycle"):
        problems.append("spec.lifecycle must run nothing")
    return problems
