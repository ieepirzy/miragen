"""The shared run surface on the model tier, end to end through the app:
tool-call aggregates on the run record, and the /runs/{id}/events log for
successful, failed and failed-streaming runs.

These lived in test_tier_parity.py next to their executor-tier twins; the
executor half went with the tier, these still apply.
"""

import sys

import pytest
from httpx import ASGITransport, AsyncClient

import miragen.app  # noqa: F401

app_module = sys.modules["miragen.app"]
from miragen.app import app  # noqa: E402
from miragen.runs import RunStore  # noqa: E402

from tests.test_model_tier_stub import StubAgent, model_profile  # noqa: E402


@pytest.fixture(autouse=True)
def reset_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None


@pytest.fixture
async def model_client(tmp_path):
    app_module._profile = model_profile()
    app_module._agent = StubAgent()
    app_module._run_store = RunStore(root=tmp_path / "runs", retention=50)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_model_tier_run_populates_tool_call_aggregates(model_client):
    resp = await model_client.post("/run", json={"prompt": "go"})
    assert resp.status_code == 200
    record = app_module._run_store.get(resp.json()["run_id"])
    # StubAgent's message walk yields two tool calls, one failed.
    assert len(record.tool_calls) == 2
    assert record.tool_call_count == 2
    assert record.tool_call_failures == 1


async def test_model_tier_run_writes_events_and_serves_them(model_client):
    resp = await model_client.post("/run", json={"prompt": "go"})
    run_id = resp.json()["run_id"]

    events_resp = await model_client.get(f"/runs/{run_id}/events")
    assert events_resp.status_code == 200
    body = events_resp.json()
    types = [e["type"] for e in body["events"]]
    assert "turn.completed" in types
    assert types.count("item.completed") >= 2  # the two tool calls
    # The envelope contract: monotonic seq + schema on every event.
    seqs = [e["seq"] for e in body["events"]]
    assert seqs == sorted(seqs)
    assert all(e["schema"] for e in body["events"])


async def test_model_tier_events_cursor_read(model_client):
    resp = await model_client.post("/run", json={"prompt": "go"})
    run_id = resp.json()["run_id"]
    page = (await model_client.get(f"/runs/{run_id}/events", params={"after": 0, "limit": 2})).json()
    assert page["count"] == 2
    assert page["has_more"] is True
    rest = (await model_client.get(
        f"/runs/{run_id}/events", params={"after": page["next_after"], "limit": 100}
    )).json()
    assert rest["events"][0]["seq"] == page["next_after"] + 1


async def test_model_tier_failed_run_still_writes_events(model_client):
    app_module._agent = StubAgent(raise_exc=RuntimeError("model exploded"))
    resp = await model_client.post("/run", json={"prompt": "go"})
    assert resp.status_code == 500
    run_id = app_module._run_store.list(limit=1)[0].run_id
    body = (await model_client.get(f"/runs/{run_id}/events")).json()
    assert any(e["type"] == "turn.failed" for e in body["events"])


async def test_model_tier_failed_stream_still_writes_events(model_client):
    class _FailingStreamAgent:
        def run_stream(self, prompt, usage_limits=None, message_history=None, usage=None):
            class _Ctx:
                async def __aenter__(self):
                    raise RuntimeError("stream exploded")

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    app_module._agent = _FailingStreamAgent()
    # The exception escapes mid-stream, so it surfaces while the body is read
    # rather than as a status code.
    with pytest.raises(Exception):
        await model_client.post("/run/stream", json={"prompt": "go"})
    record = app_module._run_store.list(limit=1)[0]
    assert record.status == "failed"
    body = (await model_client.get(f"/runs/{record.run_id}/events")).json()
    assert any(e["type"] == "turn.failed" for e in body["events"])
