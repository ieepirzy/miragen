import asyncio
import contextlib
import dataclasses
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter, ModelResponse, TextPart, UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

app_module = sys.modules["miragen.app"]
from miragen.app import app, _handle_on_complete, _load_file_secrets
from miragen.load import load_profile
from miragen.models import AgentProfile, LoadedHistory, OnComplete, RunUsage
from miragen.runs import RunStore


def _make_profile(**kw):
    return AgentProfile.model_validate({
        "name": "test-agent",
        "mode": "interactive",
        "triggers": [{"type": "http"}],
        "spec": {"model": "anthropic:claude-haiku-4-5", "instructions": "Test."},
        **kw,
    })


@pytest.fixture(autouse=True)
def reset_app_state():
    yield
    app_module._profile = None
    app_module._agent = None
    app_module._run_store = None


@pytest.fixture
def profile():
    return _make_profile()


@pytest.fixture
def profile_with_daily_limit():
    return _make_profile(limits={"tokens_per_day": 100})


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.run = AsyncMock(return_value=MagicMock(output="agent output"))
    return agent


@pytest.fixture
async def client(profile, mock_agent):
    app_module._profile = profile
    app_module._agent = mock_agent
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


def _mock_run_result(output="agent output", requests=1, input_tokens=10, output_tokens=5):
    """A PydanticAI AgentRunResult stand-in with real values where extract_run_details reads them."""
    usage = MagicMock()
    usage.requests = requests
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens

    result = MagicMock()
    result.output = output
    result.usage = usage
    result.all_messages = MagicMock(return_value=[])
    return result


@pytest.fixture
def mock_agent_with_usage():
    agent = MagicMock()
    agent.run = AsyncMock(return_value=_mock_run_result())
    return agent


@pytest.fixture
async def store_client(profile, mock_agent_with_usage, tmp_path):
    from miragen.runs import RunStore

    app_module._profile = profile
    app_module._agent = mock_agent_with_usage
    app_module._run_store = RunStore(root=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


class TestHealth:
    async def test_returns_ok_with_agent_name(self, client, profile):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["agent"] == "test-agent"

    async def test_no_profile_returns_null_agent(self):
        app_module._profile = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/health")
        assert resp.status_code == 200
        assert resp.json()["agent"] is None


class TestRunEndpoint:
    async def test_successful_run(self, client):
        with patch("miragen.app.run_agent", AsyncMock(return_value="hello world")):
            resp = await client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200
        assert resp.json()["output"] == "hello world"

    async def test_agent_not_ready_returns_503(self):
        app_module._agent = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 503

    async def test_agent_error_returns_500(self, client):
        with patch("miragen.app.run_agent", AsyncMock(side_effect=RuntimeError("boom"))):
            resp = await client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 500
        assert "boom" in resp.json()["detail"]

    async def test_header_prompt_prepended(self, mock_agent):
        profile = _make_profile(
            triggers=[{"type": "http", "header_prompt": "Context: be brief."}],
            inject_timestamp=False,
        )
        captured = {}

        async def capture(prompt, use_history=False, record=None, instance=None):
            captured["prompt"] = prompt
            return "ok"

        app_module._profile = profile
        app_module._agent = mock_agent
        with patch("miragen.app.run_agent", capture):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                await c.post("/run", json={"prompt": "Do the thing."})

        assert "Context: be brief." in captured["prompt"]
        assert "Do the thing." in captured["prompt"]

    async def test_no_header_prompt_passes_prompt_unchanged(self, client):
        captured = {}

        async def capture(prompt, use_history=False, record=None, instance=None):
            captured["prompt"] = prompt
            return "ok"

        with patch("miragen.app.run_agent", capture):
            await client.post("/run", json={"prompt": "raw prompt"})

        assert "raw prompt" in captured["prompt"]

    async def test_timestamp_injected_by_default(self, client):
        captured = {}

        async def capture(prompt, use_history=False, record=None, instance=None):
            captured["prompt"] = prompt
            return "ok"

        with patch("miragen.app.run_agent", capture):
            await client.post("/run", json={"prompt": "hello"})

        import re
        assert re.search(r"\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\]", captured["prompt"])

    async def test_timestamp_suppressed_when_disabled(self, mock_agent):
        profile = _make_profile(inject_timestamp=False)
        captured = {}

        async def capture(prompt, use_history=False, record=None, instance=None):
            captured["prompt"] = prompt
            return "ok"

        app_module._profile = profile
        app_module._agent = mock_agent
        with patch("miragen.app.run_agent", capture):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                await c.post("/run", json={"prompt": "raw prompt"})

        assert captured["prompt"] == "raw prompt"


class TestRunStreamEndpoint:
    async def test_not_ready_returns_503(self):
        app_module._agent = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run/stream", json={"prompt": "hi"})
        assert resp.status_code == 503

    async def test_streams_sse_events(self, client, mock_agent):
        async def fake_stream_text(delta):
            for chunk in ["Hello", " world"]:
                yield chunk

        stream_ctx = AsyncMock()
        stream_ctx.__aenter__ = AsyncMock(return_value=MagicMock(stream_text=fake_stream_text))
        stream_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_agent.run_stream = MagicMock(return_value=stream_ctx)

        resp = await client.post("/run/stream", json={"prompt": "hi"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = resp.text
        assert "data: Hello" in body
        assert "data: [DONE]" in body


def _stream_ctx(chunks=("Hello", " world"), messages=()):
    async def fake_stream_text(delta):
        for chunk in chunks:
            yield chunk

    stream = MagicMock()
    stream.stream_text = fake_stream_text
    stream.all_messages = MagicMock(return_value=list(messages))
    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=stream)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


class TestRunStreamRunRecords:
    async def test_stream_sets_run_id_header_and_finishes_record(
        self, profile, mock_agent_with_usage, tmp_path
    ):
        from miragen.runs import RunStore

        mock_agent_with_usage.run_stream = MagicMock(return_value=_stream_ctx())
        app_module._profile = profile
        app_module._agent = mock_agent_with_usage
        store = RunStore(root=tmp_path)
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run/stream", json={"prompt": "hi"})

        run_id = resp.headers.get("X-Miragen-Run-Id")
        assert run_id, "stream response must carry X-Miragen-Run-Id"
        record = store.get(run_id)
        assert record is not None
        assert record.status == "succeeded"
        assert record.output == "Hello world"

    async def test_stream_without_store_has_no_header(self, client, mock_agent):
        mock_agent.run_stream = MagicMock(return_value=_stream_ctx())
        resp = await client.post("/run/stream", json={"prompt": "hi"})
        assert resp.status_code == 200
        assert "X-Miragen-Run-Id" not in resp.headers


def _last_prompt(messages):
    """Without the time the app puts before it."""
    return [part.content for message in messages for part in message.parts
            if isinstance(part, UserPromptPart)][-1].splitlines()[-1]


async def _text_then_a_tool_call(messages, info):
    """A stream PydanticAI ends at the text, answering the call with a
    request of its own ("Tool not executed")."""
    yield _last_prompt(messages)
    yield {1: DeltaToolCall(name="look", json_args="{}", tool_call_id="c1")}


def look() -> str:
    return "seen"


class TestTheProfileOfARun:
    @pytest.fixture
    async def started(self, tmp_path, monkeypatch):
        """Loads a profile and starts a run in one of the five ways."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        app_module._run_store = RunStore(root=tmp_path / "runs")
        app_module._agent = Agent(FunctionModel(
            lambda messages, info: ModelResponse(parts=[TextPart("ok")]),
            stream_function=_text_then_a_tool_call))
        app_module._agent.tool_plain(look)

        def use(model):
            path = tmp_path / "agent.yaml"
            path.write_text(f"name: a\nmode: interactive\ntriggers: [{{type: http}}]\n"
                            f"spec: {{model: '{model}', instructions: hi}}\n")
            app_module._profile = load_profile(path)
            return app_module._profile

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            async def start(way):
                before = {r.run_id for r in app_module._run_store._iter_records()}
                if way == "scheduled":
                    await app_module.run_agent_cron("hi")
                else:
                    body = {"prompt": "hi"} | (
                        {"idempotency_key": str(len(before))} if way == "/runs" else {})
                    assert (await c.post(way, json=body)).is_success
                while True:
                    [run] = [r for r in app_module._run_store._iter_records()
                             if r.run_id not in before]
                    if run.status != "running":
                        return run
                    await asyncio.sleep(0.01)
            yield use, start

    @pytest.mark.parametrize("way", ["/run", "/run/async", "/run/stream", "/runs", "scheduled"])
    async def test_is_recorded_however_it_starts(self, started, way):
        use, start = started
        first = use("test:one")
        before = await start(way)
        second = use("test:two")
        after = await start(way)
        assert [(r.model, r.profile_canonical_sha256) for r in (before, after)] == [
            ("test:one", first.canonical_sha256), ("test:two", second.canonical_sha256)]
        assert first.canonical_sha256 != second.canonical_sha256


class TestHistorySidecar:
    async def test_run_with_history_appends_sidecar_line(
        self, profile, mock_agent_with_usage, tmp_path, monkeypatch
    ):
        import json as _json
        from miragen.runs import RunStore

        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        sidecar = tmp_path / "default.runs.jsonl"

        app_module._profile = profile
        app_module._agent = mock_agent_with_usage
        store = RunStore(root=tmp_path / "runs")
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi", "use_history": True})

        assert resp.status_code == 200
        run_id = resp.json()["run_id"]
        lines = sidecar.read_text().strip().splitlines()
        assert len(lines) == 1
        entry = _json.loads(lines[0])
        assert entry["run_id"] == run_id
        assert entry["message_count"] == 0
        assert "saved_at" in entry

    async def test_stream_with_history_appends_sidecar_line(
        self, profile, mock_agent_with_usage, tmp_path, monkeypatch
    ):
        import json as _json
        from miragen.runs import RunStore

        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        sidecar = tmp_path / "default.runs.jsonl"

        mock_agent_with_usage.run_stream = MagicMock(return_value=_stream_ctx())
        app_module._profile = profile
        app_module._agent = mock_agent_with_usage
        app_module._run_store = RunStore(root=tmp_path / "runs")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run/stream", json={"prompt": "hi", "use_history": True})

        entry = _json.loads(sidecar.read_text().strip().splitlines()[0])
        assert entry["run_id"] == resp.headers["X-Miragen-Run-Id"]

    # Two messages a turn, or three: each cap drops some, and the second still
    # leaves a joined request.
    @pytest.mark.parametrize(("route", "cap"), [("/run", 3), ("/run/stream", 4)])
    async def test_every_stored_message_leads_to_its_run(
        self, profile, tmp_path, monkeypatch, route, cap
    ):
        """Also after old messages were dropped, and after PydanticAI joined
        the end of one turn with the input of the next."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        app_module._profile = profile.model_copy(update={"history_max_messages": cap})
        app_module._run_store = RunStore(root=tmp_path / "runs")
        app_module._agent = Agent(FunctionModel(
            lambda messages, info: ModelResponse(parts=[TextPart(_last_prompt(messages))]),
            stream_function=_text_then_a_tool_call))
        app_module._agent.tool_plain(look)

        run_of = {}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            for prompt in ("one", "two", "three", "four"):
                resp = await c.post(route, json={"prompt": prompt, "use_history": True})
                run_of[prompt] = resp.headers.get("X-Miragen-Run-Id") or resp.json()["run_id"]

        lines = (tmp_path / "default.runs.jsonl").read_text().splitlines()
        links = {e["messages_run_id"]: e["run_id"] for e in map(json.loads, lines)}
        assert list(links.values()) == list(run_of.values())
        messages = ModelMessagesTypeAdapter.validate_json((tmp_path / "default.json").read_bytes())
        answers = {m.parts[0].content: links[m.run_id] for m in messages
                   if isinstance(m, ModelResponse)}
        assert answers == {p: run_of[p] for p in answers} and "four" in answers
        assert not any(part.content.endswith("\none") for m in messages for part in m.parts
                       if isinstance(part, UserPromptPart))
        joined = [i for i, m in enumerate(messages) if m.run_id is None]
        assert bool(joined) == (route == "/run/stream")
        for i in joined:
            assert _last_prompt(messages[:i + 1]) == messages[i + 1].parts[0].content

    async def test_the_line_is_written_before_the_history(self, tmp_path, monkeypatch):
        """A crash in between leaves a line too many, not messages of no known run."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        (tmp_path / "default.json").mkdir()  # the history cannot be written
        with pytest.raises(OSError):
            app_module._save_history_messages("default", [], "r1")
        assert json.loads((tmp_path / "default.runs.jsonl").read_text())["run_id"] == "r1"

    @pytest.mark.parametrize("before", ["", '{"run_id": "a"}\n', '{"run_id": "b", "sav'])
    def test_a_line_cut_short_does_not_swallow_the_next(self, tmp_path, monkeypatch, before):
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        sidecar = tmp_path / "default.runs.jsonl"
        sidecar.write_text(before)
        app_module._append_history_sidecar("default", "r1", [])
        app_module._append_history_sidecar("default", "r2", [])
        lines = sidecar.read_text().splitlines()
        assert lines[:-2] == before.splitlines()
        assert [json.loads(line)["run_id"] for line in lines[-2:]] == ["r1", "r2"]

    @pytest.mark.parametrize("route", ["/run", "/run/stream"])
    async def test_a_run_notes_which_turn_it_continued_from(
        self, profile, tmp_path, monkeypatch, route
    ):
        """Also one that fails, which saves no history."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        app_module._profile = profile.model_copy(update={"history_max_messages": 3})
        store = app_module._run_store = RunStore(root=tmp_path / "runs")

        noted = []  # on disk, while the run is going on

        def answer(messages, info):
            noted.extend(r.loaded_history is not None for r in store._iter_records()
                         if r.status == "running")
            if _last_prompt(messages) == "fails":
                raise RuntimeError("boom")
            return ModelResponse(parts=[TextPart("ok")])

        async def stream(messages, info):
            yield answer(messages, info).parts[0].content

        app_module._agent = Agent(FunctionModel(answer, stream_function=stream))
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            for prompt in ("one", "two", "alone", "fails"):
                with contextlib.suppress(RuntimeError):
                    await c.post(route, json={"prompt": prompt, "use_history": prompt != "alone"})
        assert noted == [True, True, False, True]
        records = {r.prompt.splitlines()[-1]: r for r in store._iter_records()}
        one, two = (json.loads(line)["messages_run_id"] for line in
                    (tmp_path / "default.runs.jsonl").read_text().splitlines())
        assert records["one"].loaded_history == LoadedHistory(messages_run_id=None, message_count=0)
        assert records["two"].loaded_history == LoadedHistory(messages_run_id=one, message_count=2)
        assert records["fails"].status == "failed"
        assert records["fails"].loaded_history == LoadedHistory(
            messages_run_id=two, message_count=3)
        assert records["alone"].loaded_history is None

    async def test_a_note_that_fails_never_costs_the_history(self, profile, tmp_path, monkeypatch):
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        app_module._profile = profile
        store = app_module._run_store = RunStore(root=tmp_path / "runs")
        given = []

        def answer(messages, info):
            given.append(len(messages))
            return ModelResponse(parts=[TextPart("ok")])

        app_module._agent = Agent(FunctionModel(answer))
        monkeypatch.setattr(store, "save", MagicMock(side_effect=ValueError("no")))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            for prompt in ("one", "two"):
                await c.post("/run", json={"prompt": prompt, "use_history": True})
        assert store.save.call_count == 2
        assert given == [1, 3]

    async def test_sidecar_failure_never_fails_the_run(
        self, profile, mock_agent_with_usage, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        # Make the sidecar path unwritable (a directory in its place).
        (tmp_path / "default.runs.jsonl").mkdir()

        app_module._profile = profile
        app_module._agent = mock_agent_with_usage

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi", "use_history": True})

        assert resp.status_code == 200


class TestHistoryEndpoint:
    def _write_history(self, path, messages):
        from pydantic_ai.messages import ModelMessagesTypeAdapter

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(ModelMessagesTypeAdapter.dump_json(messages))

    def _messages(self, pairs):
        """`pairs` user/assistant turns, oldest first: [user0, assistant0, user1, ...]."""
        from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

        msgs = []
        for i in range(pairs):
            msgs.append(ModelRequest(parts=[UserPromptPart(content=f"user {i}")]))
            msgs.append(ModelResponse(parts=[TextPart(content=f"assistant {i}")]))
        return msgs

    async def test_no_history_file_returns_empty(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "missing")

        resp = await client.get("/history")

        assert resp.status_code == 200
        assert resp.json() == {
            "message_count": 0, "messages": [], "run_id": None, "from_start": None}

    async def test_returns_newest_limit_messages(self, client, tmp_path, monkeypatch):
        history_path = tmp_path / "default.json"
        self._write_history(history_path, self._messages(5))  # 10 messages total
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        resp = await client.get("/history", params={"limit": 4})

        assert resp.status_code == 200
        data = resp.json()
        assert data["message_count"] == 4
        assert data["run_id"] is None
        assert [m["content"] for m in data["messages"]] == ["user 3", "assistant 3", "user 4", "assistant 4"]

    async def test_default_limit_is_20(self, client, tmp_path, monkeypatch):
        history_path = tmp_path / "default.json"
        self._write_history(history_path, self._messages(15))  # 30 messages total
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        resp = await client.get("/history")

        assert resp.json()["message_count"] == 20

    async def test_limit_is_clamped_to_200(self, client, tmp_path, monkeypatch):
        history_path = tmp_path / "default.json"
        self._write_history(history_path, self._messages(150))  # 300 messages total
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        resp = await client.get("/history", params={"limit": 10_000})

        assert resp.json()["message_count"] == 200

    async def test_run_id_returns_prefix_slice(self, client, tmp_path, monkeypatch):
        import json as _json

        history_path = tmp_path / "default.json"
        sidecar_path = tmp_path / "default.runs.jsonl"
        self._write_history(history_path, self._messages(3))  # 6 messages total
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        sidecar_path.write_text(
            _json.dumps({"run_id": "run-a", "saved_at": "t1", "message_count": 2}) + "\n"
            + _json.dumps({"run_id": "run-b", "saved_at": "t2", "message_count": 4}) + "\n"
        )

        resp = await client.get("/history", params={"run_id": "run-b"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["message_count"] == 4
        assert data["run_id"] == "run-b"
        assert [m["role"] for m in data["messages"]] == ["user", "assistant", "user", "assistant"]

    async def test_a_run_whose_messages_are_not_there_returns_404(
        self, client, tmp_path, monkeypatch
    ):
        """Its line was written and its messages were not, or they are gone since."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        saved = self._messages(2)
        for message, run in zip(saved, "aabb", strict=True):
            message.run_id = f"messages-{run}"
        app_module._save_history_messages("default", saved[:2], "run-a")
        app_module._save_history_messages("default", saved, "run-b")
        app_module._append_history_sidecar("default", "run-c", saved + [
            dataclasses.replace(message, run_id="messages-c") for message in self._messages(1)])

        status = {}
        for run_id in ("run-a", "run-b", "run-c"):
            resp = await client.get("/history", params={"run_id": run_id})
            status[run_id] = (resp.status_code, resp.json().get("message_count"))
        assert status == {"run-a": (200, 2), "run-b": (200, 4), "run-c": (404, None)}

    async def test_unknown_run_id_returns_404(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        resp = await client.get("/history", params={"run_id": "nope"})

        assert resp.status_code == 404

    async def test_run_id_with_no_history_saved_returns_404(self, client, tmp_path, monkeypatch):
        """A run_id present in the sidecar but from a use_history=False run never appears there."""
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)

        resp = await client.get("/history", params={"run_id": "abc123"})

        assert resp.status_code == 404


class TestHandleOnComplete:
    async def test_no_on_complete_does_nothing(self):
        app_module._profile = _make_profile()
        await _handle_on_complete("output")

    async def test_no_profile_does_nothing(self):
        app_module._profile = None
        await _handle_on_complete("output")

    async def test_calls_log_to_handler(self):
        app_module._profile = _make_profile()
        app_module._profile = _make_profile()
        profile = _make_profile()
        profile.__dict__["on_complete"] = OnComplete(log_to="miradb")
        app_module._profile = profile

        handler = AsyncMock()
        with patch("miragen.app.registered_handlers", return_value={"miradb": handler}):
            await _handle_on_complete("result")

        handler.assert_awaited_once_with("test-agent", "result")

    async def test_calls_notify_handler(self):
        profile = _make_profile()
        profile.__dict__["on_complete"] = OnComplete(notify="telegram")
        app_module._profile = profile

        handler = AsyncMock()
        with patch("miragen.app.registered_handlers", return_value={"telegram": handler}):
            await _handle_on_complete("result")

        handler.assert_awaited_once_with("test-agent", "result")

    async def test_post_to_fires_webhook(self):
        profile = _make_profile()
        profile.__dict__["on_complete"] = OnComplete(post_to="https://example.com/hook")
        app_module._profile = profile

        mock_response = MagicMock()
        mock_http = AsyncMock()
        mock_http.__aenter__ = AsyncMock(return_value=MagicMock(post=AsyncMock(return_value=mock_response)))
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miragen.app.registered_handlers", return_value={}), \
             patch("miragen.app.httpx.AsyncClient", return_value=mock_http):
            await _handle_on_complete("payload")

        mock_http.__aenter__.return_value.post.assert_awaited_once()

    async def test_post_to_raises_on_webhook_http_error(self):
        """A 4xx/5xx from the webhook must surface, not be silently treated as success."""
        import httpx

        profile = _make_profile()
        profile.__dict__["on_complete"] = OnComplete(post_to="https://example.com/hook")
        app_module._profile = profile

        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 error", request=MagicMock(), response=mock_response
        )
        mock_http = AsyncMock()
        mock_http.__aenter__ = AsyncMock(return_value=MagicMock(post=AsyncMock(return_value=mock_response)))
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miragen.app.registered_handlers", return_value={}), \
             patch("miragen.app.httpx.AsyncClient", return_value=mock_http):
            with pytest.raises(httpx.HTTPStatusError):
                await _handle_on_complete("payload")

    async def test_unregistered_handler_skipped(self):
        profile = _make_profile()
        profile.__dict__["on_complete"] = OnComplete(log_to="unknown_handler")
        app_module._profile = profile

        with patch("miragen.app.registered_handlers", return_value={}):
            await _handle_on_complete("output")


class TestRunAgentCron:
    async def test_logs_and_dispatches_on_complete(self):
        profile = _make_profile(mode="autonomous",
                                 triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        app_module._profile = profile

        with patch("miragen.app.run_agent", AsyncMock(return_value="done")), \
             patch("miragen.app._handle_on_complete", AsyncMock()) as mock_oc:
            from miragen.app import run_agent_cron
            await run_agent_cron("Run now.")
            mock_oc.assert_awaited_once_with("done", run_id=None)

    async def test_cron_error_logged_not_raised(self):
        profile = _make_profile(mode="autonomous",
                                 triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        app_module._profile = profile

        with patch("miragen.app.run_agent", AsyncMock(side_effect=RuntimeError("fail"))):
            from miragen.app import run_agent_cron
            await run_agent_cron("Run now.")

    async def test_on_complete_error_logged_not_raised(self):
        profile = _make_profile(mode="autonomous",
                                 triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        app_module._profile = profile

        with patch("miragen.app.run_agent", AsyncMock(return_value="done")), \
             patch("miragen.app._handle_on_complete", AsyncMock(side_effect=RuntimeError("webhook failed"))):
            from miragen.app import run_agent_cron
            await run_agent_cron("Run now.")

    async def test_cron_run_leaves_a_run_record(self, tmp_path):
        from miragen.runs import RunStore

        profile = _make_profile(mode="autonomous",
                                 triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        app_module._profile = profile
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result(output="briefing")))
        app_module._run_store = RunStore(root=tmp_path)

        with patch("miragen.app._handle_on_complete", AsyncMock()):
            from miragen.app import run_agent_cron
            await run_agent_cron("Run now.")

        runs = app_module._run_store.list()
        assert len(runs) == 1
        assert runs[0].trigger == "cron"
        assert runs[0].status == "succeeded"


class TestLifespanRunStore:
    async def test_sweeps_interrupted_records_on_startup(self, tmp_path):
        from datetime import datetime, timezone
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from miragen.models import RunRecord
        from miragen.runs import RunStore

        # Simulate a run left "running" by a killed process.
        stale = RunRecord(
            run_id="1" * 32, agent_name="test-agent", trigger="cron",
            status="running", prompt="stale run",
            started_at=datetime.now(timezone.utc),
        )
        RunStore(root=tmp_path)._write(stale)

        profile = _make_profile(mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        mock_agent = MagicMock()
        test_scheduler = AsyncIOScheduler()

        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", test_scheduler), \
             patch("miragen.app.RunStore", lambda **kw: RunStore(root=tmp_path)):
            async with app_module.lifespan(app):
                record = app_module._run_store.get(stale.run_id)

        assert record.status == "interrupted"
        assert record.finished_at is not None

    async def test_shutdown_lets_a_run_being_stopped_end_properly(self, tmp_path, monkeypatch):
        import asyncio

        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from miragen.harness.threads import TrackedPool
        from miragen.runs import RunStore

        started = asyncio.Event()

        async def run(*_args, **_kwargs):
            try:
                started.set()
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0.3)

        monkeypatch.setattr(app_module, "STOP_WAIT_S", 0.05)
        mock_agent = MagicMock()
        mock_agent.run = run
        with patch("miragen.app.load_profile", return_value=_make_profile()), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", AsyncIOScheduler()), \
             patch("miragen.app.RunStore", lambda **kw: RunStore(root=tmp_path)):
            async with app_module.lifespan(app):
                # What lets a stopped run wait for its tools' threads.
                assert isinstance(asyncio.get_running_loop()._default_executor, TrackedPool)
                record = app_module._start_run(agent_name="a", trigger="http", prompt="go")
                app_module._spawn_background(app_module.run_agent("go", record=record))
                await started.wait()
                assert (await app_module.abandon_run(record.run_id)).status == "running"
        assert RunStore(root=tmp_path).get(record.run_id).status == "abandoned"

    async def test_run_store_instantiated_with_env_retention(self, tmp_path, monkeypatch):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        monkeypatch.setenv("MIRAGEN_RUN_RETENTION", "7")
        monkeypatch.chdir(tmp_path)

        profile = _make_profile(mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        mock_agent = MagicMock()
        test_scheduler = AsyncIOScheduler()

        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", test_scheduler):
            async with app_module.lifespan(app):
                assert app_module._run_store.retention == 7


class TestLifespanSchedulerRegistration:
    async def test_registers_cron_interval_and_startup_jobs(self):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from apscheduler.triggers.cron import CronTrigger as APCronTrigger
        from apscheduler.triggers.date import DateTrigger
        from apscheduler.triggers.interval import IntervalTrigger as APIntervalTrigger

        profile = _make_profile(
            mode="hybrid",
            triggers=[
                {"type": "cron", "schedule": "0 * * * *"},
                {"type": "interval", "every_s": 30},
                {"type": "interval", "every_s": 60},
                {"type": "startup", "delay_s": 5},
                {"type": "http"},
            ],
        )
        mock_agent = MagicMock()
        test_scheduler = AsyncIOScheduler()

        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", test_scheduler):
            async with app_module.lifespan(app):
                jobs = {job.id: job for job in test_scheduler.get_jobs()}

        assert set(jobs) == {
            "test-agent:cron",
            "test-agent:interval:0",
            "test-agent:interval:1",
            "test-agent:startup:0",
        }
        assert isinstance(jobs["test-agent:cron"].trigger, APCronTrigger)
        # UTC by contract, whatever zone the container runs in.
        assert str(jobs["test-agent:cron"].trigger.timezone) == "UTC"
        assert isinstance(jobs["test-agent:interval:0"].trigger, APIntervalTrigger)
        assert jobs["test-agent:interval:0"].trigger.interval.total_seconds() == 30
        assert jobs["test-agent:interval:1"].trigger.interval.total_seconds() == 60
        assert isinstance(jobs["test-agent:startup:0"].trigger, DateTrigger)

    async def test_multiple_startup_triggers_get_distinct_ids(self):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        profile = _make_profile(
            mode="hybrid",
            triggers=[
                {"type": "http"},
                {"type": "startup", "delay_s": 0},
                {"type": "startup", "delay_s": 10},
            ],
        )
        mock_agent = MagicMock()
        test_scheduler = AsyncIOScheduler()

        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", test_scheduler):
            async with app_module.lifespan(app):
                job_ids = {job.id for job in test_scheduler.get_jobs()}

        assert "test-agent:startup:0" in job_ids
        assert "test-agent:startup:1" in job_ids

    async def test_existing_cron_only_profile_unchanged(self):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        profile = _make_profile(
            mode="autonomous",
            triggers=[{"type": "cron", "schedule": "0 9 * * 1-5", "default_prompt": "Briefing."}],
        )
        mock_agent = MagicMock()
        test_scheduler = AsyncIOScheduler()

        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(mock_agent, None)), \
             patch("miragen.app._load_file_secrets"), \
             patch.object(app_module, "_scheduler", test_scheduler):
            async with app_module.lifespan(app):
                job_ids = {job.id for job in test_scheduler.get_jobs()}

        assert job_ids == {"test-agent:cron"}


class TestRunRecordsIntegration:
    async def test_run_creates_succeeded_record_with_run_id(self, store_client):
        resp = await store_client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200
        run_id = resp.json()["run_id"]
        assert run_id is not None

        runs = app_module._run_store.list()
        assert len(runs) == 1
        assert runs[0].run_id == run_id
        assert runs[0].status == "succeeded"
        assert runs[0].trigger == "http"

    async def test_failed_run_records_error_and_still_returns_500(self, profile, tmp_path):
        from miragen.runs import RunStore

        agent = MagicMock()
        agent.run = AsyncMock(side_effect=RuntimeError("boom"))
        app_module._profile = profile
        app_module._agent = agent
        app_module._run_store = RunStore(root=tmp_path)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})

        assert resp.status_code == 500
        runs = app_module._run_store.list()
        assert len(runs) == 1
        assert runs[0].status == "failed"

    async def test_run_async_returns_202_and_reaches_terminal_state(self, store_client):
        resp = await store_client.post("/run/async", json={"prompt": "hi"})
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "running"
        run_id = body["run_id"]

        record = app_module._run_store.get(run_id)
        for _ in range(100):
            if record.status != "running":
                break
            await asyncio.sleep(0)
            record = app_module._run_store.get(run_id)

        assert record.status == "succeeded"
        assert record.output == "agent output"
        assert record.trigger == "http_async"

    async def test_health_includes_last_run(self, store_client):
        await store_client.post("/run", json={"prompt": "hi"})
        resp = await store_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["last_run"]["status"] == "succeeded"

    async def test_health_last_run_null_when_no_runs(self, client):
        resp = await client.get("/health")
        assert resp.json()["last_run"] is None


class TestRunsListEndpoint:
    async def test_respects_limit(self, store_client):
        for i in range(3):
            await store_client.post("/run", json={"prompt": f"run {i}"})
        resp = await store_client.get("/runs", params={"limit": 2})
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["runs"]) == 2

    async def test_filters_by_status(self, store_client):
        await store_client.post("/run", json={"prompt": "ok"})
        resp = await store_client.get("/runs", params={"status": "succeeded"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert data["runs"][0]["status"] == "succeeded"

    async def test_no_run_store_returns_503(self, client):
        resp = await client.get("/runs")
        assert resp.status_code == 503


class TestGetRunEndpoint:
    async def test_get_by_id(self, store_client):
        create_resp = await store_client.post("/run", json={"prompt": "hi"})
        run_id = create_resp.json()["run_id"]

        resp = await store_client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        assert resp.json()["run_id"] == run_id
        assert resp.json()["prompt"]

    async def test_unknown_id_returns_404_with_recent(self, store_client):
        await store_client.post("/run", json={"prompt": "hi"})
        resp = await store_client.get("/runs/deadbeefdeadbeef")
        assert resp.status_code == 404
        assert "recent" in resp.json()["detail"]

    async def test_ambiguous_prefix_returns_404_with_candidates(self, store_client, tmp_path):
        from datetime import datetime, timedelta, timezone
        from miragen.models import RunRecord

        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        r1 = RunRecord(
            run_id="aaaaaaaa1111111111111111111111aa",
            agent_name="test-agent", trigger="http", status="succeeded",
            prompt="1", started_at=base,
        )
        r2 = RunRecord(
            run_id="aaaaaaaa2222222222222222222222bb",
            agent_name="test-agent", trigger="http", status="succeeded",
            prompt="2", started_at=base + timedelta(seconds=1),
        )
        app_module._run_store._write(r1)
        app_module._run_store._write(r2)

        resp = await store_client.get("/runs/aaaaaaaa")
        assert resp.status_code == 404
        assert len(resp.json()["detail"]["candidates"]) == 2


class TestApprovalsEndpoints:
    @pytest.fixture(autouse=True)
    def fresh_broker(self):
        import miragen.broker as broker_module

        original = broker_module._broker
        broker_module._broker = broker_module.ApprovalBroker()
        yield
        broker_module._broker = original

    async def test_list_approvals_empty(self, client):
        resp = await client.get("/approvals")
        assert resp.status_code == 200
        assert resp.json() == {"count": 0, "approvals": [], "version": 0}

    async def test_long_poll_returns_when_a_request_is_queued(self, client):
        import asyncio

        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        since = (await client.get("/approvals")).json()["version"]
        poll = asyncio.create_task(client.get("/approvals", params={"since": since, "wait": 30}))
        await asyncio.sleep(0.05)
        assert not poll.done()                                  # nothing queued: it waits
        get_broker().submit(ApprovalRequest(agent_name="a", tool_name="delete_file", tool_args={},
                                            request_id="r1"), timeout_s=30)
        data = (await asyncio.wait_for(poll, 2)).json()         # woken at once, not after 30 s
        assert data["count"] == 1 and data["version"] > since
        get_broker().resolve("r1", __import__("miragen.models", fromlist=["ApprovalResponse"])
                             .ApprovalResponse(approved=False))
        gone = (await client.get("/approvals", params={"since": data["version"], "wait": 30})).json()
        assert gone["count"] == 0                               # already changed: no wait

    async def test_long_poll_times_out_with_the_same_answer(self, client):
        since = (await client.get("/approvals")).json()["version"]
        data = (await client.get("/approvals", params={"since": since, "wait": 0.1})).json()
        assert data == {"count": 0, "approvals": [], "version": since}

    async def test_pending_approval_appears_in_list(self, client):
        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        request = ApprovalRequest(
            agent_name="test-agent", tool_name="delete_file", tool_args={"path": "/x"}, request_id="r1",
        )
        get_broker().submit(request, timeout_s=30)

        resp = await client.get("/approvals")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert data["approvals"][0]["request"]["tool_name"] == "delete_file"
        assert data["approvals"][0]["request"]["tool_args"] == {"path": "/x"}

    async def test_resolve_approved_unblocks_the_waiting_future(self, client):
        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        request = ApprovalRequest(agent_name="test-agent", tool_name="delete_file", tool_args={}, request_id="r1")
        future = get_broker().submit(request, timeout_s=30)

        resp = await client.post("/approvals/r1", json={"approved": True})
        assert resp.status_code == 200
        assert resp.json() == {"resolved": True}

        response = await future
        assert response.approved is True

    async def test_resolve_denied_with_reason_reaches_the_future(self, client):
        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        request = ApprovalRequest(agent_name="test-agent", tool_name="delete_file", tool_args={}, request_id="r1")
        future = get_broker().submit(request, timeout_s=30)

        resp = await client.post("/approvals/r1", json={"approved": False, "prompt": "reason"})
        assert resp.status_code == 200

        response = await future
        assert response.approved is False
        assert response.prompt == "reason"

    async def test_resolve_unknown_id_returns_404_and_leaves_others_pending(self, client):
        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        request = ApprovalRequest(agent_name="test-agent", tool_name="delete_file", tool_args={}, request_id="r1")
        get_broker().submit(request, timeout_s=30)

        resp = await client.post("/approvals/does-not-exist", json={"approved": True})
        assert resp.status_code == 404
        assert resp.json()["detail"]["pending"] == ["r1"]

        still_pending = await client.get("/approvals")
        assert still_pending.json()["count"] == 1

    async def test_health_includes_pending_approvals_count(self, client):
        from miragen.broker import get_broker
        from miragen.models import ApprovalRequest

        get_broker().submit(
            ApprovalRequest(agent_name="test-agent", tool_name="t", tool_args={}, request_id="r1"),
            timeout_s=30,
        )

        resp = await client.get("/health")
        assert resp.json()["pending_approvals"] == 1

    async def test_end_to_end_gated_tool_call_via_queue_mode_endpoint(self):
        """A gated tool call submits to the broker; GET /approvals surfaces it;
        POST /approvals/{id} against the real HTTP endpoint unblocks the run."""
        from miragen.approval import _run_approval_gate
        import miragen.factory as factory_module

        profile = _make_profile(
            approval_required=["delete_*"], approval_mode="queue", approval_timeout_s=30,
        )
        call = MagicMock()
        call.tool_name = "delete_file"
        call.args_as_dict = MagicMock(return_value={"path": "/data"})
        handler = AsyncMock(return_value="deleted /data")
        factory_module._approval_handler = None

        async def approve_via_endpoint():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                for _ in range(200):
                    pending = (await c.get("/approvals")).json()["approvals"]
                    if pending:
                        request_id = pending[0]["request"]["request_id"]
                        resp = await c.post(f"/approvals/{request_id}", json={"approved": True})
                        assert resp.status_code == 200
                        return
                    await asyncio.sleep(0)
            pytest.fail("no pending approval appeared")

        result, _ = await asyncio.gather(
            _run_approval_gate(profile, call, {}, handler),
            approve_via_endpoint(),
        )

        assert result == "deleted /data"


class TestBudgetGuardrails:
    def _seed_usage(self, tmp_path, *, started_at, input_tokens, output_tokens, agent_name="test-agent"):
        from miragen.models import RunRecord, RunUsage
        from miragen.runs import RunStore

        store = RunStore(root=tmp_path)
        store._write(RunRecord(
            run_id=f"{abs(hash(started_at)) % 10**32:032x}",
            agent_name=agent_name, trigger="http", status="succeeded",
            prompt="p", started_at=started_at,
            usage=RunUsage(requests=1, input_tokens=input_tokens, output_tokens=output_tokens),
        ))
        return store

    def _midnight_utc(self):
        return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    async def test_run_returns_429_when_daily_budget_exceeded(self, profile_with_daily_limit, tmp_path):
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=80, output_tokens=30)
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})

        assert resp.status_code == 429
        assert "110/100" in resp.json()["detail"]
        assert "00:00 UTC" in resp.json()["detail"]
        app_module._agent.run.assert_not_called()

    def _seed_cache_heavy(self, tmp_path):
        from miragen.models import RunRecord, RunUsage
        from miragen.runs import RunStore

        store = RunStore(root=tmp_path)
        store._write(RunRecord(
            run_id="c" * 32, agent_name="test-agent", trigger="http", status="succeeded",
            prompt="p", started_at=self._midnight_utc(),
            usage=RunUsage(requests=1, input_tokens=1000, cached_input_tokens=950,
                           output_tokens=0),
        ))
        return store

    async def test_daily_budget_leaves_cache_reads_out_without_a_rates_source(
        self, profile_with_daily_limit, tmp_path
    ):
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = self._seed_cache_heavy(tmp_path)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200  # 50, as before rates

    async def test_daily_budget_counts_an_unlisted_model_in_full_once_a_source_is_set(
        self, profile_with_daily_limit, tmp_path
    ):
        from miragen import model_rates
        from miragen.model_rates import StaticRatesSource

        model_rates.configure(StaticRatesSource({}))
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = self._seed_cache_heavy(tmp_path)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 429
        assert "1000/100" in resp.json()["detail"]

    async def test_daily_budget_weighs_cache_reads_by_the_profile_models_rates(
        self, profile_with_daily_limit, tmp_path
    ):
        from miragen import model_rates
        from miragen.model_rates import StaticRatesSource, parse_rates_document

        model_rates.configure(StaticRatesSource(parse_rates_document({"models": {
            "anthropic:claude-haiku-4-5": {"input": "1", "cached_input": "0.02", "output": "5"}}})))
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = self._seed_cache_heavy(tmp_path)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200  # 50 uncached + 950 x 0.02 = 69 < 100

    async def test_a_new_model_does_not_weigh_the_earlier_runs_of_the_day_again(self, tmp_path):
        from miragen import model_rates
        from miragen.model_rates import StaticRatesSource, parse_rates_document

        model_rates.configure(StaticRatesSource(parse_rates_document({"models": {
            "anthropic:cheap": {"input": "1", "cached_input": "0.02", "output": "5"},
            "anthropic:dear": {"input": "1", "cached_input": "0.5", "output": "5"}}})))
        app_module._run_store = self._seed_cache_heavy(tmp_path)  # from before it was recorded
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        used = {}
        for model in ("cheap", "dear"):
            app_module._profile = _make_profile(
                limits={"tokens_per_day": 10_000},
                spec={"model": f"anthropic:{model}", "instructions": "Test."})
            run = app_module._start_run(agent_name="a", trigger="http", prompt="p")
            app_module._finish_run(run, status="succeeded", usage=RunUsage(
                requests=1, input_tokens=1000, cached_input_tokens=950, output_tokens=0))
            used[model] = app_module._daily_budget_status()[0]
        cheap, dear = 50 + 19, 50 + 475
        # Only the run that names no model goes along with the profile.
        assert used == {"cheap": cheap + cheap, "dear": dear + cheap + dear}

    async def test_run_succeeds_when_under_budget(self, profile_with_daily_limit, tmp_path):
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=10, output_tokens=5)
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})

        assert resp.status_code == 200

    async def test_run_async_returns_429_when_exceeded(self, profile_with_daily_limit, tmp_path):
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=200, output_tokens=0)
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run/async", json={"prompt": "hi"})

        assert resp.status_code == 429

    async def test_run_async_second_call_rejected_while_first_still_running(self, tmp_path):
        """miragen#58 regression: tokens_used_since only sees usage recorded
        by finish(), so before this fix a second /run/async call issued while
        the first is still in flight would read the same not-yet-exceeded
        total (0 completed usage) and pass the budget check too, unbounded."""
        from miragen.runs import RunStore

        profile = _make_profile(limits={"tokens_per_day": 100})  # no tokens_per_run to reserve against
        app_module._profile = profile
        app_module._run_store = RunStore(root=tmp_path)

        release = asyncio.Event()

        async def slow_run(*args, **kwargs):
            await release.wait()
            return _mock_run_result()

        app_module._agent = MagicMock(run=AsyncMock(side_effect=slow_run))

        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                first = await c.post("/run/async", json={"prompt": "hi"})
                assert first.status_code == 202

                second = await c.post("/run/async", json={"prompt": "hi"})
        finally:
            release.set()
            await asyncio.sleep(0)  # let the background task finish and stop referencing app_module state

        assert second.status_code == 429
        assert "100/100" in second.json()["detail"]

    async def test_yesterdays_usage_does_not_count(self, profile_with_daily_limit, tmp_path):
        yesterday = self._midnight_utc() - timedelta(hours=1)
        store = self._seed_usage(tmp_path, started_at=yesterday, input_tokens=10_000, output_tokens=10_000)
        app_module._profile = profile_with_daily_limit
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "hi"})

        assert resp.status_code == 200

    async def test_profile_without_limits_unaffected(self, store_client):
        resp = await store_client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200

    async def test_scheduled_run_skipped_when_budget_exceeded(self, tmp_path):
        profile = _make_profile(
            mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}],
            limits={"tokens_per_day": 100},
        )
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=200, output_tokens=0)
        app_module._profile = profile
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        with patch("miragen.app._handle_on_complete", AsyncMock()) as mock_oc:
            from miragen.app import run_agent_scheduled
            await run_agent_scheduled("Run now.")

        app_module._agent.run.assert_not_called()
        mock_oc.assert_not_called()
        assert len(store.list()) == 1  # only the seeded record — the skipped run created none

    async def test_scheduled_run_proceeds_when_under_budget(self, tmp_path):
        profile = _make_profile(
            mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}],
            limits={"tokens_per_day": 100},
        )
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=10, output_tokens=5)
        app_module._profile = profile
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        with patch("miragen.app._handle_on_complete", AsyncMock()) as mock_oc:
            from miragen.app import run_agent_scheduled
            await run_agent_scheduled("Run now.")

        app_module._agent.run.assert_called_once()
        mock_oc.assert_awaited_once()

    async def test_scheduled_run_notifies_on_exceeded_notify(self, tmp_path):
        profile = _make_profile(
            mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}],
            limits={"tokens_per_day": 100, "on_exceeded": "notify"},
            on_complete={"notify": "telegram"},
        )
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=200, output_tokens=0)
        app_module._profile = profile
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        notify_handler = AsyncMock()
        with patch("miragen.app.registered_handlers", return_value={"telegram": notify_handler}):
            from miragen.app import run_agent_scheduled
            await run_agent_scheduled("Run now.")

        notify_handler.assert_awaited_once()
        agent_name, message = notify_handler.call_args[0]
        assert agent_name == "test-agent"
        assert "budget" in message.lower()

    async def test_scheduled_run_skip_mode_does_not_notify(self, tmp_path):
        profile = _make_profile(
            mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}],
            limits={"tokens_per_day": 100, "on_exceeded": "skip"},
            on_complete={"notify": "telegram"},
        )
        store = self._seed_usage(tmp_path, started_at=self._midnight_utc(), input_tokens=200, output_tokens=0)
        app_module._profile = profile
        app_module._agent = MagicMock(run=AsyncMock(return_value=_mock_run_result()))
        app_module._run_store = store

        notify_handler = AsyncMock()
        with patch("miragen.app.registered_handlers", return_value={"telegram": notify_handler}):
            from miragen.app import run_agent_scheduled
            await run_agent_scheduled("Run now.")

        notify_handler.assert_not_called()


class TestLoadFileSecrets:
    def test_loads_secret_into_env(self, tmp_path):
        secret = tmp_path / "key"
        secret.write_text("sk-secret-value\n")
        env = {"MY_API_KEY_FILE": str(secret)}
        with patch.dict(os.environ, env, clear=False):
            _load_file_secrets()
            assert os.environ["MY_API_KEY"] == "sk-secret-value"
            assert "MY_API_KEY_FILE" not in os.environ

    def test_removes_file_var_after_load(self, tmp_path):
        secret = tmp_path / "key"
        secret.write_text("value")
        with patch.dict(os.environ, {"SOME_TOKEN_FILE": str(secret)}, clear=False):
            _load_file_secrets()
            assert "SOME_TOKEN_FILE" not in os.environ

    def test_strips_whitespace(self, tmp_path):
        secret = tmp_path / "key"
        secret.write_text("  padded-value  \n")
        with patch.dict(os.environ, {"FOO_FILE": str(secret)}, clear=False):
            _load_file_secrets()
            assert os.environ["FOO"] == "padded-value"

    def test_missing_file_skipped_gracefully(self):
        with patch.dict(os.environ, {"GHOST_KEY_FILE": "/nonexistent/path"}, clear=False):
            _load_file_secrets()
            assert "GHOST_KEY" not in os.environ
            assert "GHOST_KEY_FILE" in os.environ

    def test_multiple_secrets_loaded(self, tmp_path):
        (tmp_path / "a").write_text("val-a")
        (tmp_path / "b").write_text("val-b")
        env = {
            "SERVICE_A_KEY_FILE": str(tmp_path / "a"),
            "SERVICE_B_KEY_FILE": str(tmp_path / "b"),
        }
        with patch.dict(os.environ, env, clear=False):
            _load_file_secrets()
            assert os.environ["SERVICE_A_KEY"] == "val-a"
            assert os.environ["SERVICE_B_KEY"] == "val-b"

    def test_non_file_vars_untouched(self, tmp_path):
        with patch.dict(os.environ, {"NORMAL_VAR": "hello"}, clear=False):
            _load_file_secrets()
            assert os.environ["NORMAL_VAR"] == "hello"

    def test_anthropic_pattern(self, tmp_path):
        secret = tmp_path / "anthropic_key"
        secret.write_text("sk-ant-real-key")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY_FILE": str(secret)}, clear=False):
            _load_file_secrets()
            assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-real-key"
            assert "ANTHROPIC_API_KEY_FILE" not in os.environ

    def test_permission_error_logged_not_raised(self, tmp_path):
        secret = tmp_path / "key"
        secret.write_text("secret-value")
        with patch.dict(os.environ, {"LOCKED_KEY_FILE": str(secret)}, clear=False):
            with patch("pathlib.Path.read_text", side_effect=PermissionError("access denied")):
                _load_file_secrets()
            assert "LOCKED_KEY" not in os.environ
            assert "LOCKED_KEY_FILE" in os.environ

    def test_standard_path_variables_untouched(self, tmp_path):
        """SSL_CERT_FILE is a path by contract: resolving it would delete it
        (httpx stops trusting a proxy CA) and leave the PEM in SSL_CERT."""
        bundle = tmp_path / "ca-bundle.crt"
        bundle.write_text("-----BEGIN CERTIFICATE-----\n")
        with patch.dict(os.environ, {"SSL_CERT_FILE": str(bundle),
                                     "CLOUDSDK_CORE_CUSTOM_CA_CERTS_FILE": str(bundle)}, clear=False):
            os.environ.pop("SSL_CERT", None)
            _load_file_secrets()
            assert os.environ["SSL_CERT_FILE"] == str(bundle)
            assert os.environ["CLOUDSDK_CORE_CUSTOM_CA_CERTS_FILE"] == str(bundle)
            assert "SSL_CERT" not in os.environ
            assert "CLOUDSDK_CORE_CUSTOM_CA_CERTS" not in os.environ

    def test_aws_path_variables_untouched(self, tmp_path):
        token = tmp_path / "token"
        token.write_text("eyJ.jwt")
        with patch.dict(os.environ, {"AWS_WEB_IDENTITY_TOKEN_FILE": str(token)}, clear=False):
            _load_file_secrets()
            assert os.environ["AWS_WEB_IDENTITY_TOKEN_FILE"] == str(token)
            assert "AWS_WEB_IDENTITY_TOKEN" not in os.environ

    def test_non_regular_and_undecodable_files_are_skipped(self, tmp_path):
        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        binary = tmp_path / "bin"
        binary.write_bytes(b"\xff\xfe\x00garbage")
        with patch.dict(os.environ, {"PIPE_KEY_FILE": str(fifo), "DIR_KEY_FILE": str(tmp_path),
                                     "BIN_KEY_FILE": str(binary)}, clear=False):
            _load_file_secrets()  # returns: never blocks on the FIFO, never raises
            for var in ("PIPE_KEY", "DIR_KEY", "BIN_KEY"):
                assert var not in os.environ and f"{var}_FILE" in os.environ

    def test_oversized_file_left_as_path(self, tmp_path):
        """Any env string over 128 KiB makes every subprocess spawn fail with
        E2BIG, so a file that big is never loaded as a secret."""
        from miragen.file_secrets import MAX_SECRET_BYTES
        big = tmp_path / "big"
        big.write_text("x" * (MAX_SECRET_BYTES + 1))
        with patch.dict(os.environ, {"HUGE_KEY_FILE": str(big)}, clear=False):
            _load_file_secrets()
            assert "HUGE_KEY" not in os.environ
            assert os.environ["HUGE_KEY_FILE"] == str(big)


class TestInternalTokenGuard:
    async def test_unset_token_allows_run_without_header(self, client, monkeypatch):
        monkeypatch.delenv("MIRAGEN_INTERNAL_TOKEN", raising=False)
        with patch("miragen.app.run_agent", AsyncMock(return_value="hello")):
            resp = await client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 200

    async def test_set_token_rejects_missing_header(self, client, monkeypatch):
        monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "s3cret")
        resp = await client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 401
        assert resp.json()["detail"] == {"error": "unauthorized"}

    async def test_set_token_rejects_wrong_header(self, client, monkeypatch):
        monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "s3cret")
        resp = await client.post("/run", json={"prompt": "hi"}, headers={"X-Miragen-Token": "wrong"})
        assert resp.status_code == 401

    async def test_set_token_accepts_matching_header(self, client, monkeypatch):
        monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "s3cret")
        with patch("miragen.app.run_agent", AsyncMock(return_value="hello")):
            resp = await client.post("/run", json={"prompt": "hi"}, headers={"X-Miragen-Token": "s3cret"})
        assert resp.status_code == 200

    async def test_guards_runs_and_approvals_endpoints(self, client, monkeypatch):
        monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "s3cret")
        assert (await client.get("/runs")).status_code == 401
        assert (await client.get("/approvals")).status_code == 401
        assert (await client.post("/approvals/r1", json={"approved": True})).status_code == 401
        assert (await client.get("/history")).status_code == 401

    async def test_health_is_never_guarded(self, client, monkeypatch):
        monkeypatch.setenv("MIRAGEN_INTERNAL_TOKEN", "s3cret")
        resp = await client.get("/health")
        assert resp.status_code == 200

    async def test_a_required_token_that_is_empty_refuses_instead_of_opening(
        self, client, monkeypatch
    ):
        # miragend's isolated agents (MIRAGEN_INTERNAL_AUTH=required): an
        # unset token is a misconfiguration, never "no auth".
        monkeypatch.delenv("MIRAGEN_INTERNAL_TOKEN", raising=False)
        monkeypatch.setenv("MIRAGEN_INTERNAL_AUTH", "required")
        with patch("miragen.app.run_agent", AsyncMock(return_value="hello")):
            resp = await client.post("/run", json={"prompt": "hi"})
        assert resp.status_code == 503
        assert (await client.get("/runs")).status_code == 503
        assert (await client.get("/health")).status_code == 200

    async def test_the_mounted_guard_refuses_too(self, monkeypatch):
        monkeypatch.delenv("MIRAGEN_INTERNAL_TOKEN", raising=False)
        monkeypatch.setenv("MIRAGEN_INTERNAL_AUTH", "required")
        sent = []

        async def inner(scope, receive, send):
            raise AssertionError("reached the mounted app")

        async def send(message):
            sent.append(message)

        await app_module._TokenGuardASGI(inner)({"type": "http", "headers": []}, None, send)
        assert sent[0]["status"] == 503


class TestHistoryCap:
    def test_no_cap_returns_all_messages(self):
        app_module._profile = _make_profile()
        assert app_module._cap_history([1, 2, 3]) == [1, 2, 3]

    def test_cap_keeps_newest_n(self):
        app_module._profile = _make_profile(history_max_messages=2)
        assert app_module._cap_history([1, 2, 3, 4]) == [3, 4]

    def test_cap_larger_than_history_is_a_noop(self):
        app_module._profile = _make_profile(history_max_messages=10)
        assert app_module._cap_history([1, 2]) == [1, 2]

    def test_no_profile_returns_all_messages(self):
        app_module._profile = None
        assert app_module._cap_history([1, 2, 3]) == [1, 2, 3]

    async def test_run_passes_capped_history_to_agent(self, mock_agent_with_usage, tmp_path, monkeypatch):
        from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, TextPart

        history_file = tmp_path / "default.json"
        monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path)
        stored = [
            ModelRequest.user_text_prompt("turn 1"),
            ModelResponse(parts=[TextPart(content="reply 1")]),
            ModelRequest.user_text_prompt("turn 2"),
            ModelResponse(parts=[TextPart(content="reply 2")]),
        ]
        history_file.write_bytes(ModelMessagesTypeAdapter.dump_json(stored))

        app_module._profile = _make_profile(history_max_messages=2)
        app_module._agent = mock_agent_with_usage

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post("/run", json={"prompt": "turn 3", "use_history": True})

        assert resp.status_code == 200
        passed_history = mock_agent_with_usage.run.call_args.kwargs["message_history"]
        assert passed_history == stored[-2:]


class TestOnCompleteHandlerValidation:
    """Refuse to boot when on_complete names a handler nobody registered
    (issue #71).

    The bug is invisible by construction: dispatch is
    `if oc.notify and oc.notify in handlers`, so an unregistered name is
    skipped without a log line while the run still succeeds. Nothing an
    operator can see distinguishes it from delivery that worked.
    """

    def _assert(self, profile):
        return app_module._assert_on_complete_handlers_registered(profile)

    def test_no_on_complete_block_is_fine(self):
        self._assert(_make_profile())

    def test_registered_handler_passes(self):
        with patch.object(app_module, "registered_handlers",
                          return_value={"telegram": lambda *a: None}):
            self._assert(_make_profile(on_complete=OnComplete(notify="telegram")))

    def test_unregistered_notify_refuses_to_start(self):
        with patch.object(app_module, "registered_handlers", return_value={}):
            with pytest.raises(ValueError, match="unregistered handler"):
                self._assert(_make_profile(on_complete=OnComplete(notify="telegram")))

    def test_unregistered_log_to_refuses_to_start(self):
        with patch.object(app_module, "registered_handlers", return_value={}):
            with pytest.raises(ValueError, match="log_to"):
                self._assert(_make_profile(on_complete=OnComplete(log_to="miradb")))

    def test_error_names_both_the_missing_and_the_available(self):
        with patch.object(app_module, "registered_handlers",
                          return_value={"slack": lambda *a: None}):
            with pytest.raises(ValueError) as exc:
                self._assert(_make_profile(
                    on_complete=OnComplete(notify="telegram", log_to="miradb")))
        message = str(exc.value)
        assert "telegram" in message and "miradb" in message and "slack" in message

    def test_post_to_alone_needs_no_handler(self):
        # post_to is a plain webhook, not a registry lookup — it cannot go
        # silently missing the way a named handler can.
        with patch.object(app_module, "registered_handlers", return_value={}):
            self._assert(_make_profile(
                on_complete=OnComplete(post_to="https://example.invalid/hook")))


class TestRunsWireCarriesCallUsage:
    async def test_list_and_detail_serve_cache_fields_and_calls(self, store_client):
        from miragen.models import CallUsage, RunUsage

        store = app_module._run_store
        record = store.start(agent_name="test-agent", trigger="http", prompt="p")
        store.finish(record, status="succeeded", output="ok", usage=RunUsage(
            requests=1, input_tokens=10, cached_input_tokens=4, cache_write_tokens=2,
            cache_write_1h_tokens=1, calls=[CallUsage(model="m", input_tokens=10)]))
        listed = (await store_client.get("/runs")).json()["runs"][0]["usage"]
        detail = (await store_client.get(f"/runs/{record.run_id}")).json()["usage"]
        for usage in (listed, detail):
            assert usage["cache_write_tokens"] == 2 and usage["cache_write_1h_tokens"] == 1
            assert usage["calls"][0]["model"] == "m" and usage["calls_truncated"] is False


class TestLifespanModelRates:
    """The rates source configured through the real startup path, secret-file
    loading included (a `*_FILE` name would be consumed by it)."""

    async def _boot(self, tmp_path, check):
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from miragen.runs import RunStore

        profile = _make_profile(mode="autonomous", triggers=[{"type": "cron", "schedule": "0 * * * *"}])
        with patch("miragen.app.load_profile", return_value=profile), \
             patch("miragen.app.build_agent", return_value=(MagicMock(), None)), \
             patch.object(app_module, "_scheduler", AsyncIOScheduler()), \
             patch("miragen.app.RunStore", lambda **kw: RunStore(root=tmp_path / "runs")):
            async with app_module.lifespan(app):
                check()

    async def test_a_rates_path_survives_startup_and_weights_budgets(self, tmp_path, monkeypatch):
        import json
        from miragen import model_rates
        from miragen.models import RunUsage, budget_tokens

        path = tmp_path / "rates.json"
        path.write_text(json.dumps({"models": {"anthropic:claude-haiku-4-5": {
            "input": "1", "cached_input": "0.1", "output": "5"}}}))
        monkeypatch.setenv("MIRAGEN_MODEL_RATES_PATH", str(path))
        monkeypatch.delenv("MIRAGEN_MODEL_RATES_URL", raising=False)

        def check():
            assert isinstance(model_rates.configured_source(), model_rates.FileRatesSource)
            usage = RunUsage(requests=1, input_tokens=1000, cached_input_tokens=900)
            assert budget_tokens(usage, "anthropic:claude-haiku-4-5") == 190

        await self._boot(tmp_path, check)
        assert model_rates.configured_source() is None  # cleared on shutdown

    async def test_no_source_logs_one_line_and_keeps_old_budgets(self, tmp_path, monkeypatch, caplog):
        import logging
        from miragen import model_rates

        monkeypatch.delenv("MIRAGEN_MODEL_RATES_PATH", raising=False)
        monkeypatch.delenv("MIRAGEN_MODEL_RATES_URL", raising=False)
        with caplog.at_level(logging.INFO):
            await self._boot(tmp_path, lambda: None)
        lines = [r.getMessage() for r in caplog.records if "No model rates source" in r.getMessage()]
        assert len(lines) == 1 and "cache reads left out" in lines[0]
        assert model_rates.configured_source() is None

