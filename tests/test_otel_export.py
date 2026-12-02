"""OTLP telemetry (miragen/telemetry.py): mira-sdk-compatible span export.

Everything runs against an InMemorySpanExporter — no network, no OTLP
endpoint. What's asserted is the contract the backend depends on: run
identity on EVERY span (the run-context processor), GenAI-semconv usage
attributes, executor event translation with the events' own timestamps,
and the factory wiring pydantic-ai instrumentation to miragen's provider.
"""

import sys
from datetime import timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import miragen.app  # noqa: F401

app_module = sys.modules["miragen.app"]
from miragen.app import app
from miragen.runs import RunStore
from miragen.telemetry import MiragenTelemetry, telemetry_from_env

from tests.test_model_tier_stub import StubAgent, model_profile


@pytest.fixture(autouse=True)
def reset_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None
    app_module._executor = None
    app_module._telemetry = None


def make_telemetry(**kw):
    exporter = InMemorySpanExporter()
    telemetry = MiragenTelemetry(
        endpoint="unused",
        agent_name="test-agent",
        agent_mode="interactive",
        span_exporter=exporter,
        **kw,
    )
    return telemetry, exporter


def spans_by_name(exporter):
    spans = {}
    for span in exporter.get_finished_spans():
        spans.setdefault(span.name, []).append(span)
    return spans


# ── Run identity on every span ───────────────────────────────────────────────


def test_run_span_stamps_identity_on_children():
    telemetry, exporter = make_telemetry()
    tracer = telemetry.provider.get_tracer("fake-pydantic-ai")
    with telemetry.run_span("agent run", run_id="run123", trigger="http", tier="model"):
        # A span pydantic-ai's own instrumentation would open — this module
        # never touches it, the processor must stamp it anyway.
        with tracer.start_as_current_span("chat claude-x"):
            pass
    telemetry.provider.force_flush()

    spans = exporter.get_finished_spans()
    assert {s.name for s in spans} == {"agent run", "chat claude-x"}
    for span in spans:
        assert span.attributes["mira.run.id"] == "run123"
        assert span.attributes["mira.run.trigger"] == "http"
        assert span.attributes["mira.agent.tier"] == "model"


def test_spans_outside_a_run_carry_no_run_identity():
    telemetry, exporter = make_telemetry()
    with telemetry.provider.get_tracer("t").start_as_current_span("orphan"):
        pass
    telemetry.provider.force_flush()
    (span,) = exporter.get_finished_spans()
    assert "mira.run.id" not in span.attributes


def test_resource_attributes_match_mira_sdk_vocabulary():
    telemetry, exporter = make_telemetry(deployment_environment="staging")
    with telemetry.run_span("agent run", run_id="r1"):
        pass
    telemetry.provider.force_flush()
    (span,) = exporter.get_finished_spans()
    resource = span.resource.attributes
    assert resource["service.name"] == "miragen"
    assert resource["mira.agent.id"] == "test-agent"
    assert resource["deployment.environment"] == "staging"


def test_run_span_records_exception_and_error_status():
    telemetry, exporter = make_telemetry()
    with pytest.raises(RuntimeError):
        with telemetry.run_span("agent run", run_id="r1"):
            raise RuntimeError("model exploded")
    telemetry.provider.force_flush()
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR


# ── Executor event translation ───────────────────────────────────────────────


def _stamped(events, start):
    """Give a normalized event list the ts/seq envelope the durable stream has."""
    out = []
    for i, event in enumerate(events):
        out.append({
            **event,
            "seq": i + 1,
            "ts": (start + timedelta(seconds=i)).isoformat(),
        })
    return out












# ── Env wiring ───────────────────────────────────────────────────────────────


def test_telemetry_from_env_off_by_default(monkeypatch):
    monkeypatch.delenv("MIRAGEN_OTLP_ENDPOINT", raising=False)
    assert telemetry_from_env(model_profile()) is None


def test_telemetry_from_env_configures_endpoint(monkeypatch):
    monkeypatch.setenv("MIRAGEN_OTLP_ENDPOINT", "https://langfuse.local/api/public/otel/v1/traces")
    monkeypatch.setenv("MIRAGEN_OTLP_TOKEN", "tok")
    telemetry = telemetry_from_env(model_profile())
    assert telemetry is not None
    telemetry.shutdown(timeout_millis=10)


# ── Factory wiring ───────────────────────────────────────────────────────────


def test_build_agent_wires_instrumentation_capability():
    from pydantic_ai.capabilities import Instrumentation

    from miragen.factory import build_agent

    def flatten(capability):
        children = getattr(capability, "capabilities", None) or []
        return [capability, *(c for child in children for c in flatten(child))]

    telemetry, _ = make_telemetry()
    profile = model_profile()
    profile.spec.model = "test"  # pydantic-ai TestModel — no network
    agent, _limits = build_agent(profile, telemetry=telemetry)
    assert any(isinstance(c, Instrumentation) for c in flatten(agent.root_capability))

    agent_off, _ = build_agent(profile)
    assert not any(isinstance(c, Instrumentation) for c in flatten(agent_off.root_capability))


async def test_model_instrumentation_captures_no_content():
    """pydantic-ai's instrumentation defaults to exporting prompts, responses
    and tool arguments; the factory must switch that off — span data carries
    mechanical facts only, same as the executor-side translation."""
    from miragen.factory import build_agent

    telemetry, exporter = make_telemetry()
    profile = model_profile()
    profile.spec.model = "test"  # pydantic-ai TestModel — no network
    agent, _limits = build_agent(profile, telemetry=telemetry)

    sentinel = "SECRET-PROMPT-b6f2"
    await agent.run(sentinel)
    telemetry.provider.force_flush()

    spans = exporter.get_finished_spans()
    assert spans  # instrumentation did export request spans
    leaked = [
        (s.name, where)
        for s in spans
        for where, values in (
            ("attr", list(s.attributes.values())),
            ("event", [v for e in s.events for v in e.attributes.values()]),
        )
        if any(sentinel in str(v) for v in values)
    ]
    assert not leaked, f"prompt content exported to telemetry: {leaked}"


# ── App integration, both tiers ──────────────────────────────────────────────




async def test_model_run_exports_run_span(tmp_path):
    telemetry, exporter = make_telemetry()
    app_module._profile = model_profile()
    app_module._agent = StubAgent()
    app_module._run_store = RunStore(root=tmp_path / "runs", retention=50)
    app_module._telemetry = telemetry

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/run", json={"prompt": "go"})
    assert resp.status_code == 200

    telemetry.provider.force_flush()
    spans = spans_by_name(exporter)
    (root,) = spans["agent run"]
    assert root.attributes["mira.run.id"] == resp.json()["run_id"]
    assert root.attributes["mira.agent.tier"] == "model"
    assert root.attributes["gen_ai.usage.input_tokens"] == 120
