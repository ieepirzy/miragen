"""Conversation capture end to end inside the agent: a MiraRun-started run on
the Claude Code harness, through the real app, run store, event log and
redaction process. Only the Claude CLI is scripted."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time

import pytest
from httpx import ASGITransport, AsyncClient

pytest.importorskip("claude_agent_sdk")

import miragen.app as app_module
from miragen import conversation_capture as cc
from miragen.runs import RunStore
from tests.test_claude_code_harness import Env, echo, profile

RUN_SECRET = "Zq7/xV+" + "9pLmN2wRt4Ks8Yb"
HOST_SECRET = "h0st" + "SecretValue77Qx"
EMAIL = "maija.meikalainen@example.fi"
MIRARUN = {"run_id": "3f0c9d3e-0000-4000-8000-000000000001"}


def session_lines(prompt: str) -> list[dict]:
    return [
        {"type": "user", "message": {"role": "user", "content": prompt}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "I will change the retry limit."}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t", "content":
             f"UPSTREAM={RUN_SECRET}\nHOST={HOST_SECRET}\nowner {EMAIL}\ntests passed"}]}},
    ]


class World:
    def __init__(self, tmp_path, client):
        self.env, self.client = Env(tmp_path), client
        self.runs = tmp_path / "runs"
        self.lines = session_lines
        self.env.script = self.script
        app_module._harness = self.env.harness()

    def script(self, client, prompt):
        path = self.env.home / "projects" / "-work-dir" / f"{client.session_id}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in self.lines(prompt)))
        side = path.with_suffix("") / "subagents"
        side.mkdir(parents=True, exist_ok=True)
        (side / "agent-1.jsonl").write_text(json.dumps({"agent": f"sees {RUN_SECRET}"}) + "\n")
        yield from echo(client, prompt)

    async def launch(self, *, mirarun=MIRARUN, key="k1", instance=None) -> dict:
        body = {"prompt": "raise the retry limit", "idempotency_key": key}
        if instance is None:
            reply = await self.client.post("/runs", json={**body, "mirarun": mirarun})
            run_id = reply.json()["run_id"]
        else:
            reply = await self.client.post(f"/instances/{instance}/turns", json={
                **body, "mirarun": mirarun,
                "credentials": {"secret_env": {"UPSTREAM": RUN_SECRET}}})
            run_id = reply.json()["turn_id"]
        assert reply.status_code == 202, reply.text
        return await self.until(run_id, lambda r: r["status"] != "running")

    async def until(self, run_id, done, timeout=90.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = (await self.client.get(f"/runs/{run_id}")).json()
            if done(record):
                return record
            await asyncio.sleep(0.02)
        raise AssertionError(record)

    async def settled(self, run_id) -> dict:
        record = await self.until(
            run_id, lambda r: r["conversation"]["status"] != "pending")
        return record["conversation"]

    async def events(self, run_id) -> list[dict]:
        page = (await self.client.get(f"/runs/{run_id}/events", params={"after": 0})).json()
        return page["events"]

    def sessions(self) -> list:
        return list((self.env.home / "projects").rglob("*.jsonl"))


@pytest.fixture
async def world(tmp_path, monkeypatch):
    monkeypatch.setenv("UPSTREAM_API_KEY", HOST_SECRET)
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    monkeypatch.setattr(cc, "QUIET_S", 0.02)
    app_module._profile = profile()
    app_module._run_store = RunStore(root=tmp_path / "runs")
    monkeypatch.setenv(cc.RETENTION_ENV, "30")
    app_module._conversations = app_module._start_conversation_captures()
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
        w = World(tmp_path, c)
        yield w
        await asyncio.gather(*app_module._background_tasks, return_exceptions=True)
        for harness in w.env.harnesses:
            await harness.aclose()
    app_module._profile = app_module._harness = app_module._run_store = None
    app_module._conversations = None
    app_module._busy_instances.clear()
    app_module._active_runs = 0


async def test_a_one_off_runs_conversation_outlives_its_session_file(world):
    record = await world.launch()
    state = await world.settled(record["run_id"])
    assert world.sessions() == []  # the harness still cleans up
    assert state["status"] == "ready" and state["retention_days"] == 30

    got = await world.client.get(f"/runs/{record['run_id']}/conversation")
    assert hashlib.sha256(got.content).hexdigest() == state["sha256"]
    assert len(got.content) == state["bytes"]
    for value in (HOST_SECRET, EMAIL):
        assert value not in got.text
    header, *lines = map(json.loads, got.text.splitlines())
    assert header["schema"] == "miragen/conversation/v1"
    assert header["mirarun"] == MIRARUN and header["run_id"] == record["run_id"]
    assert header["files"] == [{"name": "session.jsonl", "records": 3},
                               {"name": "subagents/agent-1.jsonl", "records": 1}]
    assert lines[1]["record"] == session_lines("")[1]  # untouched where nothing had to go
    assert "tests passed" in got.text and "raise the retry limit" in got.text
    # No raw copy is left, and the captured one is private to this user.
    assert [p.name for p in (world.runs / "conversations").iterdir()] == [
        f"{record['run_id']}.jsonl"]
    assert os.stat(world.runs / "conversations" / f"{record['run_id']}.jsonl").st_mode & 0o77 == 0
    assert os.stat(world.runs / "conversations").st_mode & 0o77 == 0


async def test_a_spoke_turn_is_captured_too_and_its_own_credentials_are_known(world):
    record = await world.launch(instance="r-1")
    state = await world.settled(record["run_id"])
    assert state["status"] == "ready" and len(world.sessions()) == 2  # kept: resumable
    text = (await world.client.get(f"/runs/{record['run_id']}/conversation")).text
    assert RUN_SECRET not in text and "[redacted:known_secret]" in text


async def person_says(world, text: str, key: str, instance: str = "r-1") -> None:
    reply = await world.client.post(f"/instances/{instance}/turns", json={
        "prompt": text, "idempotency_key": key})
    await world.until(reply.json()["turn_id"], lambda r: r["status"] != "running")


async def test_a_session_a_person_used_too_is_never_captured(world):
    whole = []
    lines = world.lines
    world.lines = lambda prompt: whole.extend(lines(prompt)) or whole  # one growing session

    first = await world.launch(instance="r-1")
    assert (await world.settled(first["run_id"]))["status"] == "ready"
    again = await world.launch(instance="r-1", key="k2")
    assert (await world.settled(again["run_id"]))["status"] == "ready"

    await person_says(world, "between you and me", "p1")
    for key in ("k3", "k4"):
        after = await world.launch(instance="r-1", key=key)
        assert (await world.settled(after["run_id"]))["reason"] == "shared_session"
    # Nor one that began with a person.
    await person_says(world, "hello", "p2", instance="chat")
    record = await world.launch(instance="chat", key="k5")
    assert (await world.settled(record["run_id"]))["reason"] == "shared_session"


async def test_a_session_from_before_this_was_noted_counts_as_shared(world):
    await world.launch(instance="r-1")
    path = world.env.home / "miragen-instances.json"
    state = json.loads(path.read_text())
    assert state["r-1"].pop("runs_only") == state["r-1"]["session_id"]
    path.write_text(json.dumps(state))
    after = await world.launch(instance="r-1", key="k2")
    assert (await world.settled(after["run_id"]))["reason"] == "shared_session"


async def test_a_session_an_older_version_served_in_between_counts_as_shared(world, monkeypatch):
    first = await world.launch(instance="r-1")
    assert (await world.settled(first["run_id"]))["status"] == "ready"
    path = world.env.home / "miragen-instances.json"

    async def as_before(instance, **fields):
        # What a version without the note writes: every field it does not know
        # stays as it was.
        state = json.loads(path.read_text())
        fields.pop("runs_only", None)
        state[instance] = {**state[instance], **fields, "updated_at": time.time()}
        path.write_text(json.dumps(state))
        return state[instance]

    with monkeypatch.context() as older:
        older.setattr(app_module._harness, "_update_instance", as_before)
        await person_says(world, "between you and me", "p1")
    state = json.loads(path.read_text())["r-1"]
    assert state["runs_only"] == state["session_id"]  # it still says so
    for key in ("k2", "k3"):
        after = await world.launch(instance="r-1", key=key)
        assert (await world.settled(after["run_id"]))["reason"] == "shared_session"


async def test_an_audience_that_cannot_be_noted_fails_no_turn_and_captures_nothing(
        world, monkeypatch):
    update = app_module._harness._update_instance

    async def full(instance, **fields):
        if "runs_only" in fields:
            raise OSError("disk full")
        return await update(instance, **fields)

    monkeypatch.setattr(app_module._harness, "_update_instance", full)
    record = await world.launch(instance="r-1")
    assert record["status"] == "succeeded"
    assert (await world.settled(record["run_id"]))["reason"] == "shared_session"


async def test_a_person_who_comes_while_it_is_copied_is_not_in_it(world, monkeypatch):
    copy = cc.copy_session
    loop = asyncio.get_running_loop()

    def copy_late(session, raw, max_bytes):
        asyncio.run_coroutine_threadsafe(person_says(world, "psst", "p1"), loop).result(10)
        copy(session, raw, max_bytes)

    monkeypatch.setattr(cc, "copy_session", copy_late)
    record = await world.launch(instance="r-1")
    assert (await world.settled(record["run_id"]))["reason"] == "shared_session"


async def test_the_copy_does_not_wait_for_another_redaction(world):
    async with app_module._conversations._one_at_a_time:
        record = await world.launch(instance="r-1")
        raw = world.runs / "conversations" / f"{record['run_id']}.raw" / "0001.name"
        for _ in range(500):
            if raw.exists():
                break
            await asyncio.sleep(0.01)
        assert raw.exists()
        await person_says(world, "later", "p1")
    assert (await world.settled(record["run_id"]))["status"] == "ready"
    text = (await world.client.get(f"/runs/{record['run_id']}/conversation")).text
    assert "later" not in text


async def test_the_run_and_its_outcome_are_visible_in_its_events(world):
    record = await world.launch()
    state = await world.settled(record["run_id"])
    run = record["run_id"]
    url = f"/runs/{run}/conversation/outcome"
    for other in ({}, {"sha256": "0" * 64}):  # stored, but not these bytes
        reply = await world.client.post(url, json={"stored": True, **other})
        assert reply.status_code == 404
    assert (await world.client.get(f"/runs/{run}/conversation")).status_code == 200
    outcome = {"stored": True, "sha256": state["sha256"]}
    done = await world.client.post(url, json=outcome)
    assert done.status_code == 204
    events = await world.events(run)
    assert [e["type"] for e in events][-2:] == ["conversation.captured", "conversation.stored"]
    assert {e["conversation"]["sha256"] for e in events[-2:]} == {state["sha256"]}
    # Stored elsewhere: nothing stays here, and nothing is settled twice.
    assert (await world.client.get(f"/runs/{run}/conversation")).status_code == 404
    again = await world.client.post(url, json=outcome)
    assert again.status_code == 404


async def test_a_reason_cannot_carry_text(world):
    record = await world.launch()
    await world.settled(record["run_id"])
    reply = await world.client.post(f"/runs/{record['run_id']}/conversation/outcome",
                                    json={"stored": False, "reason": "Said: hello there"})
    assert reply.status_code == 422


@pytest.mark.parametrize("mirarun", [None, {"agent_session_id": "s-1"}, {"lane_id": "l-1"}])
async def test_a_persons_own_session_is_never_captured(world, mirarun):
    record = await world.launch(mirarun=mirarun, instance="chat")
    await asyncio.sleep(0.1)
    assert "conversation" not in (await world.client.get(f"/runs/{record['run_id']}")).json()
    assert not list((world.runs / "conversations").glob("*"))


async def test_nothing_is_captured_until_a_retention_is_set(world, monkeypatch):
    for value in (None, "", " "):
        if value is None:
            monkeypatch.delenv(cc.RETENTION_ENV)
        else:
            monkeypatch.setenv(cc.RETENTION_ENV, value)
        assert app_module._start_conversation_captures() is None
    app_module._conversations = None
    record = await world.launch()
    assert "conversation" not in record and world.sessions() == []


async def test_an_unreadable_setting_captures_nothing_and_says_so(world, monkeypatch):
    monkeypatch.setenv(cc.RETENTION_ENV, "a month")
    app_module._conversations = app_module._start_conversation_captures()
    record = await world.launch()
    assert await world.settled(record["run_id"]) == {
        "status": "failed", "reason": "invalid_setting"}


async def test_a_harness_without_a_session_file_says_so(world):
    app_module._harness.name = "codex"
    record = await world.launch()
    assert (await world.settled(record["run_id"]))["reason"] == "harness_not_supported"


# -- a capture that fails stores nothing, says so, and leaves the run alone ---


async def _failed(world, reason: str) -> None:
    record = await world.launch()
    assert record["status"] == "succeeded" and record["output"].startswith("echo:")
    assert await world.settled(record["run_id"]) == {"status": "failed", "reason": reason}
    assert (await world.events(record["run_id"]))[-1]["type"] == "conversation.failed"
    assert (await world.client.get(f"/runs/{record['run_id']}/conversation")).status_code == 404
    assert list((world.runs / "conversations").glob("*")) == []


async def test_a_line_that_is_not_json_stores_nothing(world):
    original = cc.copy_session

    def copy(session, raw, max_bytes):
        original(session, raw, max_bytes)
        with (raw / "0000.jsonl").open("a") as f:
            f.write(f'{{"half": "{RUN_SECRET}')

    cc.copy_session, restore = copy, original
    try:
        await _failed(world, "unreadable_transcript")
    finally:
        cc.copy_session = restore


async def test_a_redaction_that_misses_something_stores_nothing(world, tmp_path):
    # Straight into the redaction process's own function: the first pass is
    # made blind, the second look is not.
    raw, out = tmp_path / "raw", tmp_path / "out.jsonl"
    session = tmp_path / "s.jsonl"
    session.write_text(json.dumps({"text": f"key {RUN_SECRET}"}) + "\n")
    cc.copy_session(session, raw, 10_000)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cc.Redactor, "value", lambda self, value: value)
        patch.setattr(cc.Redactor, "text", lambda self, text: text)
        with pytest.raises(cc.CaptureFailed, match="redaction_incomplete"):
            cc.build(raw, out, {}, [RUN_SECRET], 10_000)
    assert not out.exists()


async def test_a_redaction_that_hangs_is_killed_and_stores_nothing(world, monkeypatch, tmp_path):
    pid = tmp_path / "pid"
    stuck = tmp_path / "python"
    stuck.write_text(f"#!/bin/sh\necho $$ > {pid}\nexec sleep 60\n")
    stuck.chmod(0o700)
    monkeypatch.setattr(cc.sys, "executable", str(stuck))
    monkeypatch.setattr(cc, "REDACT_TIMEOUT_S", 0.5)
    await _failed(world, "redaction_timed_out")
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


async def test_a_conversation_over_the_limit_is_not_kept(world):
    app_module._conversations.settings = cc.CaptureSettings(30, max_bytes=50)
    await _failed(world, "too_large")


async def test_a_capture_that_breaks_leaves_the_run_alone(world, monkeypatch):
    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(cc, "copy_session", broken)
    await _failed(world, "copy_failed")
    monkeypatch.setattr(app_module._conversations, "begin", broken)
    record = await world.launch(key="k2")
    assert record["status"] == "succeeded"


async def test_the_run_does_not_wait_for_the_redaction(world, monkeypatch):
    gate = asyncio.Event()
    redact = cc.redact

    async def slow(*args, **kwargs):
        await gate.wait()
        return await redact(*args, **kwargs)

    monkeypatch.setattr(cc, "redact", slow)
    record = await world.launch()
    assert record["status"] == "succeeded" and record["conversation"] == {"status": "pending"}
    # Its slot is free: the next run goes through meanwhile.
    assert (await world.launch(key="k2"))["status"] == "succeeded"
    gate.set()
    assert (await world.settled(record["run_id"]))["status"] == "ready"


async def test_a_failed_run_is_captured(world):
    script = world.script

    def failing(client, prompt):
        list(script(client, prompt))
        raise RuntimeError("the CLI went away")
        yield

    world.env.script = failing
    record = await world.launch()
    assert record["status"] == "failed"
    assert (await world.settled(record["run_id"]))["status"] == "ready"


async def test_a_run_that_never_got_a_session_says_so(world):
    def no_client(_options):
        raise RuntimeError("no CLI")

    app_module._harness._client_factory = no_client
    record = await world.launch()
    assert record["status"] == "failed"
    assert (await world.settled(record["run_id"]))["reason"] == "no_transcript"


def test_links_the_agent_planted_are_not_followed(tmp_path):
    secret = tmp_path / "credential"
    secret.write_text('{"k": 1}\n')
    session = tmp_path / "p" / "s.jsonl"
    session.parent.mkdir()
    session.write_text("{}\n")
    side = session.with_suffix("") / "subagents"
    side.mkdir(parents=True)
    (side / "a.jsonl").symlink_to(secret)
    cc.copy_session(session, tmp_path / "raw", 1000)
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["0000.jsonl", "0000.name"]
    session.unlink()
    session.symlink_to(secret)
    with pytest.raises(OSError):
        cc.copy_session(session, tmp_path / "raw2", 1000)


async def test_an_interrupted_or_uncollected_capture_ends_and_shows(world, monkeypatch):
    record = await world.launch()
    await world.settled(record["run_id"])
    path = app_module._conversations.path(record["run_id"])
    os.utime(path, (1, 1))
    stuck = app_module._run_store.get(record["run_id"]).model_copy(
        update={"run_id": "f" * 32, "conversation": {"status": "pending"}})
    app_module._run_store._write(stuck)
    (world.runs / "conversations" / "x.raw").mkdir()
    app_module._start_conversation_captures()  # the next start
    assert list((world.runs / "conversations").iterdir()) == []
    old = (await world.client.get(f"/runs/{record['run_id']}")).json()["conversation"]
    assert (old["status"], old["reason"]) == ("not_stored", "not_collected")
    assert app_module._run_store.get("f" * 32).conversation == {
        "status": "failed", "reason": "interrupted"}


async def test_an_idle_agent_drops_an_uncollected_copy_by_itself(world, monkeypatch):
    waits = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        app_module._conversations, "_drop_later", lambda delay: waits.append(delay))
    record = await world.launch()
    await world.settled(record["run_id"])
    assert waits == [cc.UNCOLLECTED_S]
    monkeypatch.undo()

    path = app_module._conversations.path(record["run_id"])
    os.utime(path, (1, 1))
    monkeypatch.setattr(loop, "call_later", lambda _delay, call: loop.call_soon(call))
    app_module._conversations._drop_later(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not path.exists()
    state = (await world.client.get(f"/runs/{record['run_id']}")).json()["conversation"]
    assert (state["status"], state["reason"]) == ("not_stored", "not_collected")


def test_which_values_of_an_environment_are_secrets():
    plain = {
        "MIRAGEN_INTERNAL_AUTH": "required", "MODEL_TOKEN_DIR": "/run/model", "PATH": "/usr/bin",
        "MIRARUN_INTENT_ID": "0c529817-e016-4c39-bd1a-b44d668f6d67", "MAX_TOKENS": "4096",
        "MIRAGEN_MODEL_GATEWAY_URL": "http://luotsi.example:8000", "TZ": "Europe/Helsinki",
        "IMAGE": "ghcr.io/x/y@sha256:" + "ab12" * 16, "PUBLIC_KEY": "ssh-ed25519 AAAA"}
    assert cc.environment_secrets(plain, directories=()) == set()
    found = cc.environment_secrets({
        **plain, "DB_PASS": "postgres", "PGPWD": "letmein", "FORGEJO_PAT": "abcdefgh",
        "SECRET_KEY": "correcthorse", "UPSTREAM_API_KEY": HOST_SECRET,
        "DATABASE_URL": "postgresql://app:" + "p%26ss" + "@db.example:5432/app?sslmode=require",
        "REPLICAS": "redis://:" + "hunter2" + "@a.example redis://:" + "hunter3" + "@b.example",
        "SENTRY_DSN": "https://" + "0123456789abcdef0123" + "@o1.example/2",
        "OPERATOR_TOKENS": "first-one, second-one", "ODDLY_NAMED": "aB3dE5fG7hJ9kL1mN3pQ",
    }, directories=())
    assert found == {
        "postgres", "letmein", "abcdefgh", "correcthorse", HOST_SECRET, "p%26ss", "p&ss",
        "hunter2", "hunter3", "0123456789abcdef0123", "first-one", "second-one",
        "aB3dE5fG7hJ9kL1mN3pQ"}


async def test_each_outcome_is_a_span(world, monkeypatch):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from miragen.telemetry import MiragenTelemetry

    spans = InMemorySpanExporter()
    telemetry = MiragenTelemetry(endpoint="", agent_name="mira", span_exporter=spans)
    monkeypatch.setattr(app_module, "_telemetry", telemetry)
    app_module._harness.name = "codex"
    record = await world.launch()
    await world.settled(record["run_id"])
    telemetry.shutdown()
    (span,) = [s for s in spans.get_finished_spans() if s.name == "conversation capture"]
    assert span.attributes["miragen.conversation.status"] == "failed"
    assert span.attributes["miragen.conversation.reason"] == "harness_not_supported"
    assert span.attributes["mira.run.id"] == record["run_id"]
