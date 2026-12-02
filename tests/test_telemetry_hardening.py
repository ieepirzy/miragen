"""The §18.2 telemetry fixes (memory pass PR 5, miragen half): streaming
runs under a run span, paginated executor export (no silent truncation),
honest tool durations, command redaction, export visibility on /health.
"""

import sys

import pytest
from unittest.mock import MagicMock

import miragen.app  # noqa: F401
app_module = sys.modules["miragen.app"]
from miragen.models import AgentProfile
from miragen.telemetry import ExportStats
from tests.test_otel_export import make_telemetry as _telemetry, spans_by_name


def _make_profile(**kw):
    return AgentProfile.model_validate({
        "name": "test-agent", "mode": "interactive", "triggers": [{"type": "http"}],
        "spec": {"model": "anthropic:claude-haiku-4-5", "instructions": "Test."},
        **kw,
    })


@pytest.fixture(autouse=True)
def reset_app_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None
    app_module._telemetry = None
    app_module._executor = None
    app_module._memory = None


class TestStreamRunSpan:
    async def test_stream_runs_under_a_run_span_with_identity(self, tmp_path):
        from httpx import ASGITransport, AsyncClient

        from miragen.app import app
        from miragen.runs import RunStore

        telemetry, exporter = _telemetry()
        app_module._profile = _make_profile()
        app_module._run_store = RunStore(root=tmp_path / "runs")
        app_module._telemetry = telemetry

        class _StreamCtx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def stream_text(self, delta=True):
                yield "hello"

            def all_messages(self):
                return []

            @property
            def usage(self):
                u = MagicMock()
                u.requests, u.input_tokens, u.output_tokens = 1, 10, 5
                return u

        agent = MagicMock()
        agent.run_stream = MagicMock(return_value=_StreamCtx())
        app_module._agent = agent

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            resp = await c.post("/run/stream", json={"prompt": "hi"})
            body = resp.text
        assert "hello" in body
        telemetry.provider.force_flush()

        spans = spans_by_name(exporter)
        assert "agent run" in spans, list(spans)
        (root,) = spans["agent run"]
        run_id = resp.headers["X-Miragen-Run-Id"]
        assert root.attributes["mira.run.id"] == run_id
        assert root.attributes["mira.agent.tier"] == "model"
        assert root.attributes["gen_ai.usage.input_tokens"] == 10

    async def test_stream_failure_still_closes_the_span(self, tmp_path):
        from httpx import ASGITransport, AsyncClient

        from miragen.app import app
        from miragen.runs import RunStore

        telemetry, exporter = _telemetry()
        app_module._profile = _make_profile()
        app_module._run_store = RunStore(root=tmp_path / "runs")
        app_module._telemetry = telemetry

        class _ExplodingCtx:
            async def __aenter__(self):
                raise RuntimeError("stream exploded")

            async def __aexit__(self, *exc):
                return False

        agent = MagicMock()
        agent.run_stream = MagicMock(return_value=_ExplodingCtx())
        app_module._agent = agent

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            with pytest.raises(RuntimeError):
                await c.post("/run/stream", json={"prompt": "hi"})
        telemetry.provider.force_flush()
        assert "agent run" in spans_by_name(exporter)  # closed, not leaked






class TestHealthExportStats:
    async def test_health_reports_export_outcomes(self):
        from httpx import ASGITransport, AsyncClient

        from miragen.app import app

        telemetry = MagicMock()
        telemetry.export_stats = ExportStats(
            attempted_batches=7, failed_batches=2, failed_spans=90
        )
        app_module._profile = _make_profile()
        app_module._telemetry = telemetry

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            body = (await c.get("/health")).json()
        assert body["telemetry"]["export"] == {
            "attempted_batches": 7, "failed_batches": 2, "failed_spans": 90,
        }

    async def test_unconfigured_telemetry_reports_null_export(self):
        from httpx import ASGITransport, AsyncClient

        from miragen.app import app

        app_module._profile = _make_profile()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            body = (await c.get("/health")).json()
        assert body["telemetry"] == {"otlp_configured": False, "export": None}
