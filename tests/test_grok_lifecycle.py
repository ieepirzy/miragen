"""The Grok harness's session lifecycle: memory save → compaction, rotation
with a handoff note, the ledger, and the policy seam. Real subprocesses
over ACP (tests/fixtures/fake_grok_agent.py models context growth,
/compact and grok's own compaction)."""

from __future__ import annotations

import asyncio
import json

import pytest

from miragen.harness.grok_lifecycle import (
    Decision,
    Handoff,
    SessionStats,
    ThresholdPolicy,
    accepted_memory_writes,
    load_policy,
)
from miragen.models import ToolCallRecord
from tests.test_grok_harness import (  # noqa: F401
    env,
    fake_session,
    grok_bin,
    home,
    turn,
)

SMALL = ThresholdPolicy(compact_at_tokens=2_000, rotate_at_tokens=50_000, rotate_after_compactions=3)


def stats(ctx, compactions=0):
    return SessionStats(context_tokens=ctx, compactions=compactions, turns=1, age_s=1, seq=1)


def test_threshold_policy():
    p = ThresholdPolicy()   # the first guess: 150k / every 3rd / 400k
    assert p.decide(stats(149_999)).action == "none"
    assert p.decide(stats(150_000)) == Decision("compact", "context_threshold")
    assert p.decide(stats(150_000, compactions=1)).action == "compact"
    assert p.decide(stats(150_000, compactions=2)) == Decision("rotate", "compaction_count")
    assert p.decide(stats(400_000)) == Decision("rotate", "context_cap")


def test_policy_is_pluggable_and_env_tunable(monkeypatch):
    p = load_policy({"MIRAGEN_GROK_COMPACT_AT_TOKENS": "120000",
                     "MIRAGEN_GROK_ROTATE_AT_TOKENS": "300000",
                     "MIRAGEN_GROK_ROTATE_AFTER_COMPACTIONS": "4"})
    assert p == ThresholdPolicy(120_000, 300_000, 4)
    import sys
    import types
    mod = types.ModuleType("my_policy")
    mod.Never = type("Never", (), {"decide": lambda self, s: Decision("none")})
    monkeypatch.setitem(sys.modules, "my_policy", mod)
    assert load_policy({"MIRAGEN_GROK_LIFECYCLE_POLICY": "my_policy:Never"}).decide(
        stats(10**6)).action == "none"


def test_only_accepted_memory_writes_count():
    calls = [
        ToolCallRecord(tool_name="memory_memory_remember", args="{}", ok=True, result_status="accepted"),
        ToolCallRecord(tool_name="memory_memory_remember", args="{}", ok=True, result_status="pending"),
        ToolCallRecord(tool_name="memory_memory_checkpoint", args="{}", ok=False),
        ToolCallRecord(tool_name="memory_memory_recall", args="{}", ok=True, result_status="accepted"),
    ]
    assert accepted_memory_writes(calls) == 1


async def settle(h, instance="chat"):
    task = h._maintenance.get(instance)
    if task is not None:
        await task


def state(env, instance="chat") -> dict:
    return json.loads((env.home / "miragen-instances.json").read_text())[instance]


def ledger(h, instance="chat") -> list[dict]:
    return h.ledger.read(instance)


def script(env, maintenance: str = "", handoff: str | None = None) -> None:
    (env.home / "fake-maintenance.txt").write_text(maintenance)
    if handoff is not None:
        (env.home / "fake-handoff.txt").write_text(handoff)


async def test_compaction_saves_memories_first_then_compacts(env):
    h = env.harness(policy=SMALL)
    events = []

    async def hook(instance, event, info):
        events.append((instance, event, info))
    h.on_lifecycle = hook
    script(env, 'CALL memory_remember {"text": "Ilari likes saunas"}')
    res = await h.run(turn("hello\nGROW 3000", run_id="r1"))
    assert res.output.startswith("echo: hello")          # the user's turn isn't delayed
    await settle(h)
    sid = state(env)["session_id"]
    data = json.loads(fake_session(env, sid).read_text())
    # the memory-save turn ran, then /compact — in that order
    assert "<session-maintenance" in data["turns"][-1] and "compacted" in data["turns"][-1]
    assert data["compacted_after_turns"] == [len(data["turns"])]
    assert data["compact_hints"] and "memory" in data["compact_hints"][0]
    st = state(env)
    assert st["compactions"] == 1 and st["memory_writes"] == 1 and st["context_tokens"] < 3000
    comp = [e for e in ledger(h) if e["event"] == "compaction"]
    assert comp[0]["trigger"] == "miragen" and comp[0]["memory_writes"] == 1
    assert comp[0]["tokens_before"] > comp[0]["tokens_after"]
    assert ("chat", "compacting", {"trigger": "miragen"}) in events
    # the conversation continues in the same session
    assert (await h.run(turn("HISTORY", run_id="r2"))).output.startswith("turns=3 ")


async def test_every_third_compaction_rotates_with_a_handoff(env):
    h = env.harness(policy=SMALL)
    events = []

    async def hook(instance, event, info):
        events.append(event)
    h.on_lifecycle = hook
    script(env, 'CALL memory_remember {"text": "x"}', handoff="Sauna booked for 19:00; ask about it.")
    first_sid = None
    for i in range(3):
        await h.run(turn(f"msg {i}\nGROW 3000", run_id=f"r{i}"))
        first_sid = first_sid or state(env)["session_id"]
        if i == 2:
            # Before the rotation has even run, a client can see that the
            # next turn opens a new session (Mira adds her transcript tail).
            assert h.session_info("chat")["fresh"] and h.session_info("chat")["rotation_pending"]
        else:
            assert not h.session_info("chat")["fresh"]
        await settle(h)
    st = state(env)
    assert st["seq"] == 2 and st["session_id"] != first_sid
    assert st["turns"] == 0 and st["compactions"] == 0
    rot = [e for e in ledger(h) if e["event"] == "rotation"][0]
    assert rot["reason"] == "compaction_count" and rot["from_seq"] == 1 and rot["compactions"] == 2
    assert events.count("compacting") == 2 and events[-1] == "closed"
    info = h.session_info("chat")
    assert info["fresh"] and not info["rotation_pending"]
    # the next turn opens the new session with the handoff, once
    await h.run(turn("HISTORY", run_id="r9"))
    new = json.loads(fake_session(env, st["session_id"]).read_text())
    opener = new["turns"][0]
    assert opener.startswith("<handoff source=\"miragen\">")
    assert "Sauna booked for 19:00; ask about it." in opener
    assert "rotated because: compaction_count" in opener
    assert "memories written in it: 3" in opener           # 2 compaction saves + the rotation save
    assert new["rules"] == "You are Mira."                  # fresh session, same identity
    assert not h.session_info("chat")["fresh"]
    await h.run(turn("again", run_id="r10"))
    assert "<handoff" not in json.loads(fake_session(env, st["session_id"]).read_text())["turns"][-1]


async def test_handoff_is_cut_not_retried(env):
    h = env.harness(policy=ThresholdPolicy(2_000, 3_000, 3), handoff_max_chars=20)
    script(env, "", handoff="A" * 50)
    await h.run(turn("big\nGROW 5000"))                      # over the cap: forced rotation
    await settle(h)
    st = state(env)
    assert st["handoff"]["text"] == "A" * 20 and st["handoff"]["truncated"]
    assert st["handoff"]["reason"] == "context_cap"
    old = json.loads(fake_session(env, _retired(env)).read_text())
    assert sum("<session-maintenance" in t for t in old["turns"]) == 1   # asked once
    assert "cut at the size limit" in Handoff(**st["handoff"]).render()


def _retired(env) -> str:
    return state(env)["retired"][0]["session_id"]


async def test_groks_own_compaction_is_counted_and_logged(env):
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 5000\nNATIVECOMPACT"))
    assert state(env)["compactions"] == 1
    comp = [e for e in ledger(h) if e["event"] == "compaction"]
    assert comp and comp[0]["trigger"] == "grok"


async def test_a_turn_waits_for_maintenance(env):
    h = env.harness(policy=SMALL)
    script(env, "")
    await h.run(turn("x\nGROW 3000"))
    assert "chat" in h._maintenance                          # compaction scheduled
    await h.run(turn("HISTORY", run_id="r2"))
    sid = state(env)["session_id"]
    data = json.loads(fake_session(env, sid).read_text())
    # the user's second turn came after the maintenance turn and the compaction
    assert "<session-maintenance" in data["turns"][1] and data["turns"][2] == "HISTORY"
    assert data["compacted_after_turns"] == [2]


async def test_retired_sessions_are_pruned_after_retention(env):
    h = env.harness(policy=ThresholdPolicy(2_000, 3_000, 3), session_retention_days=0)
    await h.run(turn("x\nGROW 5000"))
    await settle(h)
    old_sid = [e for e in ledger(h) if e["event"] == "session_pruned"][0]["session_id"]
    assert not (h.session_dir("chat") / old_sid).exists()
    assert (h.session_dir("chat") / state(env)["session_id"]).exists()
    assert state(env)["retired"] == []


async def test_lifecycle_off_changes_nothing(env):
    h = env.harness(policy=SMALL, lifecycle=False)
    await h.run(turn("x\nGROW 50000"))
    assert h._maintenance == {} and not h.ledger.read("chat")


async def test_http_rotate_and_session_endpoints(env, tmp_path, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    import miragen.app as app_module
    from miragen.runs import RunStore
    from tests.test_grok_harness import profile
    h = env.harness(policy=SMALL)
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    app_module._profile, app_module._agent, app_module._harness = profile(), None, h
    app_module._run_store = RunStore(root=tmp_path / "runs")
    script(env, "", handoff="fresh start requested")
    try:
        async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
            assert (await c.post("/instances/chat/rotate")).status_code == 404
            await c.post("/run", json={"prompt": "hi", "use_history": True, "instance": "chat"})
            s = (await c.get("/instances/chat/session")).json()
            assert s["seq"] == 1 and not s["fresh"]
            r = await c.post("/instances/chat/rotate")
            assert r.status_code == 200 and r.json()["seq"] == 2 and r.json()["fresh"]
            listed = (await c.get("/instances")).json()["instances"]
            assert [i["session"]["seq"] for i in listed if i["name"] == "chat"] == [2]
            out = await c.post("/run", json={"prompt": "HISTORY", "use_history": True,
                                             "instance": "chat"})
            assert "fresh start requested" in out.json()["output"]   # the handoff opened it
            assert "\nturns=1 " in out.json()["output"]
            assert not (await c.get("/instances/chat/session")).json()["fresh"]
    finally:
        app_module._harness = app_module._profile = app_module._run_store = None
        app_module._busy_instances.clear()


async def test_bridge_sessions_follow_rotation():
    import httpx

    from miragen.memory.bridge import BridgeMemory
    from miragen.models import MemorySpec
    posted = []

    def handler(req):
        posted.append(json.loads(req.content))
        return httpx.Response(200, json={})
    seq = {"chat": 1}
    b = BridgeMemory(spec=MemorySpec(backend="bridge", endpoint_env="U", credential_env="T",
                                     project="github.com/x/mira"),
                     agent_name="mira", base_url="http://plane", token=None,
                     transport=httpx.MockTransport(handler), session_seq=lambda i: seq[i])
    await b.prepare(instance="chat", run_id="r1", prompt="hi")
    await b.prepare(instance="chat", run_id="r1b", prompt="more")   # same session: no re-open
    await b.lifecycle("chat", "compacting", {"trigger": "miragen"})
    await b.lifecycle("chat", "closed", {"reason": "compaction_count"})
    seq["chat"] = 2
    await b.prepare(instance="chat", run_id="r2", prompt="hi again")
    names = [(p["session_id"], p["event"]["name"]) for p in posted]
    assert names == [("mira-chat", "context.started"), ("mira-chat", "input.received"),
                     ("mira-chat", "input.received"), ("mira-chat", "context.compacting"), ("mira-chat", "context.closed"),
                     ("mira-chat-s2", "context.started"), ("mira-chat-s2", "input.received")]
    assert b.session_key("chat") == "miragen:mira-chat-s2"


async def test_gateway_records_result_status_never_content(env):
    h = env.harness()
    res = await h.run(turn('CALL memory_remember {"text": "secret"}'))
    rec = res.tool_calls[0]
    assert rec.result_status == "accepted"
    assert "record_id" not in rec.model_dump_json()
    await asyncio.sleep(0)


# ── a session past the model's window ───────────────────────────────────────

async def test_a_session_past_the_models_window_is_replaced_and_the_turn_retried(env):
    # Nothing but the window in play: the policy would never act on its own.
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    old_sid = state(env)["session_id"]
    (env.home / "fake-window.txt").write_text("4000")      # the session no longer fits
    (env.home / "fake-end-usage.json").write_text('{"inputTokens": 1, "apiDurationMs": 900}')
    res = await h.run(turn("hello", run_id="r2"))
    # grok gave an API time for the answering try only: a lower bound.
    measured = res.timings["turn"]
    assert measured["provider_api_ms"] == 900 and measured["partial"] == ["provider_api_ms"]
    assert res.output.rstrip().endswith("echo: hello")
    assert res.session_rotated == "context_overflow"
    st = state(env)
    assert st["seq"] == 2 and st["session_id"] != old_sid and st["turns"] == 1
    assert st["handoff"] is None and not st["rotation_pending"]     # delivered by the retry
    # the old session was never asked for a memory save or a note: it can't take a turn
    assert json.loads(fake_session(env, old_sid).read_text())["turns"] == ["x\nGROW 5000"]
    rot = [e for e in ledger(h) if e["event"] == "rotation"]
    assert len(rot) == 1 and rot[0]["reason"] == "context_overflow"
    assert "outgrown the model's context window" in rot[0]["handoff_error"]
    assert rot[0]["window_tokens"] == 4000 and rot[0]["overflow_tokens"] > 4000
    opener = json.loads(fake_session(env, st["session_id"]).read_text())["turns"][0]
    assert opener.startswith("<handoff source=\"miragen\">")
    assert "rotated because: context_overflow" in opener and opener.rstrip().endswith("hello")
    # honest about why: no note, and the size that no longer fit
    assert "handoff note: none (" in opener and "handoff note: missing" not in opener
    assert f"{rot[0]['overflow_tokens']} tokens against a 4000-token window" in opener
    # the turn's timings cover both tries and the replacement between them;
    # first_update_ms is the try that answered, not the refused one
    spans = res.timings["spans"]
    assert [sp["name"] for sp in spans].count("prompt_sent") == 2
    firsts = [sp for sp in spans if sp["name"] == "first_update"]
    assert [sp["detail"]["type"] for sp in firsts] == ["error", "text"]
    assert res.timings["summary"]["first_update_ms"] == firsts[1]["start_ms"]
    assert res.timings["summary"]["overflow_recovery_ms"] >= 0


async def test_an_overflow_mid_turn_does_not_repeat_what_the_turn_did(env):
    # grok refuses a later model request in the turn (after a big tool
    # result): the speak call and its streamed text already happened, so the
    # turn fails instead of running again, and the session is replaced so the
    # next turn works.
    from miragen.harness.grok import GrokContextOverflowError
    from tests.test_grok_harness import SPOKEN
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x", run_id="r1"))
    old_sid = state(env)["session_id"]
    (env.home / "fake-window.txt").write_text("4000")
    SPOKEN.clear()
    streamed: list[str] = []
    with pytest.raises(GrokContextOverflowError) as err:
        async with h.stream(turn('CALL speak {"text": "once"}\nGROW 5000\nOVERFLOWIF',
                                 run_id="r2")) as s:
            async for chunk in s:
                streamed.append(chunk)
    assert SPOKEN == ["once"]
    assert "".join(streamed).count("spoke:once") == 1
    assert err.value.progressed and err.value.session_rotated == "context_overflow"
    assert [sp["name"] for sp in err.value.timings["spans"]].count("prompt_sent") == 1
    st = state(env)
    assert st["session_id"] != old_sid and st["handoff"]["reason"] == "context_overflow"
    assert h.session_info("chat")["fresh"]                   # a client adds its own context
    assert [e["reason"] for e in ledger(h) if e["event"] == "rotation"] == ["context_overflow"]
    res = await h.run(turn("hello", run_id="r3"))
    assert res.output.rstrip().endswith("echo: hello") and res.session_rotated is None
    assert SPOKEN == ["once"]
    turns = json.loads(fake_session(env, st["session_id"]).read_text())["turns"]
    assert len(turns) == 1 and turns[0].startswith("<handoff")


async def test_overflow_in_the_new_session_is_raised_after_one_retry(env):
    # The prompt fits a window of 100, but not with the new session's
    # handoff in front of it: one replacement and one more try, then the error.
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    (env.home / "fake-window.txt").write_text("100")
    with pytest.raises(GrokContextOverflowError) as err:
        await h.run(turn("hello", run_id="r2"))
    assert "input_too_large" in str(err.value)
    assert [sp["name"] for sp in err.value.timings["spans"]].count("prompt_sent") == 2
    assert err.value.session_rotated == "context_overflow"
    assert len([e for e in ledger(h) if e["event"] == "rotation"]) == 1
    assert state(env)["handoff"]["reason"] == "context_overflow"   # still to be delivered


async def test_overflow_with_lifecycle_off_is_reported_not_handled(env):
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness(lifecycle=False)
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    sid = state(env)["session_id"]
    (env.home / "fake-window.txt").write_text("4000")
    with pytest.raises(GrokContextOverflowError) as err:
        await h.run(turn("hello", run_id="r2"))
    assert getattr(err.value, "session_rotated", None) is None
    assert state(env)["session_id"] == sid and not h.ledger.read("chat")


async def test_turns_queued_in_an_overflowed_session_replace_it_once(env):
    # Both turns fail in the old session before either replaces it: the
    # second replacement must not throw away the first one's new session,
    # and only the first turn in the new session carries the handoff.
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    (env.home / "fake-window.txt").write_text("4000")
    a, b = await asyncio.gather(h.run(turn("one", run_id="r2")), h.run(turn("two", run_id="r3")))
    assert a.output.rstrip().endswith("echo: one") and b.output.rstrip().endswith("echo: two")
    assert len([e for e in ledger(h) if e["event"] == "rotation"]) == 1
    assert state(env)["seq"] == 2 and state(env)["turns"] == 2
    turns = json.loads(fake_session(env, state(env)["session_id"]).read_text())["turns"]
    assert [t.startswith("<handoff") for t in turns] == [True, False]


async def test_queued_turns_send_a_pending_handoff_once(env):
    # Two turns queued on an instance whose next turn carries a handoff: the
    # second one reads it after the first has delivered it.
    h = env.harness(policy=SMALL)
    await h.run(turn("x", run_id="r1"))
    await h.rotate("chat")
    assert state(env)["handoff"]
    await asyncio.gather(h.run(turn("one", run_id="r2")), h.run(turn("two", run_id="r3")))
    turns = json.loads(fake_session(env, state(env)["session_id"]).read_text())["turns"]
    assert len(turns) == 2 and sum(t.startswith("<handoff") for t in turns) == 1
    assert state(env)["handoff"] is None


async def test_a_failed_replacement_is_ledgered_and_the_overflow_reported(env):
    # Opening the new session fails: the turn reports the overflow (not the
    # replacement's error), the ledger says what failed, the memory plane
    # hears of no close, and the instance stays in its session.
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    events = []

    async def hook(instance, event, info):
        events.append(event)
    h.on_lifecycle = hook
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    sid = state(env)["session_id"]

    async def no_session(*_a, **_k):
        raise RuntimeError("session/new refused")
    h._agents["chat"].acp.session_new = no_session
    (env.home / "fake-window.txt").write_text("4000")
    with pytest.raises(GrokContextOverflowError):
        await h.run(turn("hello", run_id="r2"))
    failed = [e for e in ledger(h) if e["event"] == "maintenance_failed"]
    assert len(failed) == 1 and failed[0]["reason"] == "context_overflow"
    assert "session/new refused" in failed[0]["error"]
    assert "closed" not in events
    st = state(env)
    assert st["session_id"] == sid and not st["rotation_pending"] and not st.get("handoff")


async def test_a_client_leaving_mid_recovery_does_not_cut_the_replacement_short(env):
    # The replacement is maintenance in its own task: cancelling the turn
    # (stream() does when the client goes away) cancels only the wait on it.
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 5000", run_id="r1"))
    old_sid = state(env)["session_id"]
    acp = h._agents["chat"].acp
    real = acp.session_new

    async def slow_session(*a, **k):
        await asyncio.sleep(0.3)
        return await real(*a, **k)
    acp.session_new = slow_session
    (env.home / "fake-window.txt").write_text("4000")
    async with h.stream(turn("hello", run_id="r2")):
        for _ in range(500):
            if "chat" in h._maintenance:
                break
            await asyncio.sleep(0.01)
        assert h.session_info("chat")["maintenance_running"]
    await settle(h)
    st = state(env)
    assert st["session_id"] != old_sid and st["session_id"] == h._agents["chat"].session_id
    assert st["seq"] == 2 and st["handoff"]["reason"] == "context_overflow"
    assert [e["reason"] for e in ledger(h) if e["event"] == "rotation"] == ["context_overflow"]


async def test_the_run_record_says_the_session_was_replaced(env, tmp_path, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    import miragen.app as app_module
    from miragen.runs import RunStore
    from tests.test_grok_harness import profile
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / "histories")
    app_module._profile, app_module._agent, app_module._harness = profile(), None, h
    app_module._run_store = store = RunStore(root=tmp_path / "runs")
    try:
        async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as c:
            body = {"use_history": True, "instance": "chat"}
            await c.post("/run", json={"prompt": "x\nGROW 5000", **body})
            (env.home / "fake-window.txt").write_text("4000")
            await c.post("/run", json={"prompt": "hello", **body})
        records = {r.prompt: r for r in (store.get(s.run_id) for s in store.list(limit=5))}
        assert records["hello"].status == "succeeded"
        assert records["hello"].session_rotated == "context_overflow"
        assert records["x\nGROW 5000"].session_rotated is None
    finally:
        app_module._harness = app_module._profile = app_module._run_store = None
        app_module._busy_instances.clear()


# ── telling an overflow from other errors ───────────────────────────────────

GROK_OVERFLOW = [
    "\x1b[2m2026-10-05T03:00:00Z\x1b[0m \x1b[31mERROR\x1b[0m error=Internal error: {",
    '  "message": "API error (status 400 Bad Request): invalid-argument: Failed to start '
    "sampling: [input_too_large] The prompt is too long for this model's context window "
    '(1379801 tokens > 500000 tokens)",',
    '  "http_status": 400',
    "}",
]
INTERNAL = {"type": "error", "message": "Internal error", "code": -32603}


class _Stderr:
    """An agent's stderr as the harness reads it (AcpSession's mark API)."""

    close_reason = None  # it lives

    def __init__(self, lines=()):
        self.lines = list(lines)

    def stderr_mark(self):
        return len(self.lines)

    def stderr_since(self, mark):
        return self.lines[mark:]

    def stderr_tail(self):
        return self.lines[-50:]


def _agent(lines=()):
    from types import SimpleNamespace
    return SimpleNamespace(instance="chat", session_id="s1", acp=_Stderr(lines))


async def _classify(h, agent, update, mark=0):
    from miragen.harness.grok import GrokHarnessError
    started = asyncio.get_running_loop().time()
    with pytest.raises(GrokHarnessError) as err:
        await h._turn_failed(agent, update, mark, progressed=False, ephemeral=False)
    return err.value, asyncio.get_running_loop().time() - started


def test_context_overflow_reads_groks_block_and_nothing_else():
    from miragen.harness.grok import context_overflow
    assert context_overflow(GROK_OVERFLOW) == {"tokens": 1379801, "window": 500000}
    assert context_overflow(["noise", *GROK_OVERFLOW[:2]]) == {"tokens": 1379801, "window": 500000}
    # the marker outside grok's error block: echoed prompt or tool text
    assert context_overflow([
        "INFO tool result: Failed to start sampling: [input_too_large] is what it said",
        '  "message": "Failed to start sampling: [input_too_large]"']) is None
    # another error block
    assert context_overflow(["ERROR error=Internal error: {", '  "message": "upstream timeout"',
                             "}", '  "message": "Failed to start sampling: [input_too_large]"']) is None


async def test_an_overflow_needs_groks_internal_error_and_its_block(env):
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness()
    exc, _ = await _classify(h, _agent(GROK_OVERFLOW), INTERNAL)
    assert isinstance(exc, GrokContextOverflowError)
    assert (exc.tokens, exc.window, exc.session_id) == (1379801, 500000, "s1")
    # a death message quoting an earlier, handled overflow's stderr: not one,
    # and no wait for stderr either
    stale = _agent(GROK_OVERFLOW)
    death = {"type": "error", "code": None,
             "message": "ACP agent closed (exit 137); stderr: " + " | ".join(GROK_OVERFLOW)}
    exc, took = await _classify(h, stale, death, mark=len(GROK_OVERFLOW))
    assert not isinstance(exc, GrokContextOverflowError) and took < 0.1
    # the block from before this turn began is not this turn's
    exc, _ = await _classify(h, _agent(GROK_OVERFLOW), INTERNAL, mark=len(GROK_OVERFLOW))
    assert not isinstance(exc, GrokContextOverflowError)
    # echoed text that mentions the marker
    echo = _agent(["INFO tool result: the user asked what input_too_large means"])
    exc, _ = await _classify(h, echo, INTERNAL)
    assert not isinstance(exc, GrokContextOverflowError)
    assert not [e for e in ledger(h) if e["event"] == "rotation"]


async def test_a_late_overflow_block_is_waited_for(env):
    # stderr is drained apart from the ACP stream: the block can land just
    # after the "Internal error" it explains.
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness()
    agent = _agent()

    async def later():
        await asyncio.sleep(0.08)
        agent.acp.lines += GROK_OVERFLOW
    task = asyncio.create_task(later())
    exc, _ = await _classify(h, agent, INTERNAL)
    await task
    assert isinstance(exc, GrokContextOverflowError)


async def test_an_internal_error_of_unknown_shape_is_ledgered(env, caplog):
    # A reworded overflow report must show, not pass as a plain failure.
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness()
    reworded = _agent(["ERROR [context_length_exceeded] prompt exceeds the context limit"])
    with caplog.at_level("WARNING", logger="miragen.harness.grok"):
        exc, _ = await _classify(h, reworded, INTERNAL)
    assert not isinstance(exc, GrokContextOverflowError)
    entry = [e for e in ledger(h) if e["event"] == "internal_error"]
    assert entry and "context_length_exceeded" in entry[0]["stderr"][0]
    assert "says no known reason" in caplog.text
    # any -32603 is worth a ledger line, whatever its message (and it is no
    # overflow, so there is nothing to wait for)
    other = {"type": "error", "message": "Internal error: sampler restarted", "code": -32603}
    exc, took = await _classify(h, _agent(["WARN sampler restarted"]), other)
    assert not isinstance(exc, GrokContextOverflowError) and took < 0.1
    entry = [e for e in ledger(h) if e["event"] == "internal_error"]
    assert len(entry) == 2 and entry[1]["message"] == "Internal error: sampler restarted"


async def test_an_internal_error_turn_end_to_end_is_not_an_overflow(env):
    # Through the real process: grok answers "Internal error" with the
    # marker echoed on stderr. Nothing is rotated, and the ledger says so.
    from miragen.harness.grok import GrokContextOverflowError, GrokHarnessError
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x", run_id="r1"))
    sid = state(env)["session_id"]
    with pytest.raises(GrokHarnessError) as err:
        await h.run(turn("STDERR INFO echo: Failed to start sampling: [input_too_large]\nFAIL",
                         run_id="r2"))
    assert not isinstance(err.value, GrokContextOverflowError)
    assert state(env)["session_id"] == sid
    assert [e["event"] for e in ledger(h)].count("internal_error") == 1
    assert not [e for e in ledger(h) if e["event"] == "rotation"]


# ── what a rotation leaves behind ───────────────────────────────────────────

# Handoff as miragen shipped it before overflow recovery (and as a rollback
# to such a version builds it): exactly these fields, Handoff(**stored).
MAIN_HANDOFF_FIELDS = ("text", "truncated", "prev_seq", "reason", "started_at", "rotated_at",
                       "turns", "compactions", "context_tokens", "memory_writes",
                       "last_memory_write_at", "handoff_error")


def _main_handoff(raw: dict):
    import dataclasses
    old = dataclasses.make_dataclass(
        "MainHandoff", [(name, object) for name in MAIN_HANDOFF_FIELDS[:-1]]
        + [("handoff_error", object, dataclasses.field(default=None))], frozen=True)
    return old(**raw)          # TypeError on any key it doesn't know


async def test_a_stored_handoff_is_readable_by_a_miragen_from_before_overflow_recovery(env):
    # A rollback while a handoff is pending must not leave the instance
    # failing every turn: the stored handoff keeps the old shape, whatever
    # the rotation's reason; the newer facts sit beside it.
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x", run_id="r1"))
    await h.rotate("chat")                                  # a policy-style rotation
    _main_handoff(state(env)["handoff"])
    assert not state(env).get("handoff_extra")
    await h.run(turn("x\nGROW 5000", run_id="r2"))
    (env.home / "fake-window.txt").write_text("4000")
    with pytest.raises(Exception):
        await h.run(turn('CALL speak {"text": "a"}\nGROW 5000\nOVERFLOWIF', run_id="r3"))
    st = state(env)
    assert st["handoff"]["reason"] == "context_overflow"
    _main_handoff(st["handoff"])
    assert st["handoff_extra"]["window_tokens"] == 4000
    # this version still joins them: the sizes reach the next session
    opener = Handoff.from_json(st["handoff"], st["handoff_extra"]).render()
    assert "tokens against a 4000-token window" in opener
    res = await h.run(turn("hello", run_id="r4"))
    assert res.output.rstrip().endswith("echo: hello")
    turns = json.loads(fake_session(env, state(env)["session_id"]).read_text())["turns"]
    assert "tokens against a 4000-token window" in turns[0]
    assert state(env)["handoff"] is None and state(env)["handoff_extra"] is None


def test_handoff_from_json_drops_keys_it_does_not_know():
    raw = dict(text="n", truncated=False, prev_seq=1, reason="context_cap", started_at=1.0,
               rotated_at=2.0, turns=3, compactions=0, context_tokens=10, memory_writes=0,
               last_memory_write_at=None, handoff_error=None, from_a_later_version=True)
    assert Handoff.from_json(raw).text == "n"
    assert Handoff.from_json(raw, {"window_tokens": 9}).window_tokens == 9
    stored, extra = Handoff.from_json(raw, {"window_tokens": 9}).split_json()
    assert "window_tokens" not in stored and extra == {"window_tokens": 9}


async def test_a_handoff_written_by_a_later_version_still_opens_the_session(env):
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x", run_id="r1"))
    await h.rotate("chat")
    await h._update_instance("chat", handoff={**state(env)["handoff"], "from_a_later_version": 1})
    res = await h.run(turn("hello", run_id="r2"))
    assert res.output.rstrip().endswith("echo: hello")
    turns = json.loads(fake_session(env, state(env)["session_id"]).read_text())["turns"]
    assert turns[0].startswith("<handoff") and h._agents["chat"].reserved == 0


async def test_a_prompt_too_large_for_any_session_keeps_the_session(env):
    # grok refuses the turn's first request because the prompt alone is past
    # the window: a new session would refuse it too, so the session (and its
    # memory) is kept, and the error says why.
    from miragen.harness.grok import GrokContextOverflowError, GrokPromptTooLargeError
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x\nGROW 1000", run_id="r1"))
    sid = state(env)["session_id"]
    (env.home / "fake-window.txt").write_text("4000")
    with pytest.raises(GrokPromptTooLargeError) as err:
        await h.run(turn("y" * 20_000, run_id="r2"))
    assert "past the model's 4000-token context window" in str(err.value)
    assert isinstance(err.value.__cause__, GrokContextOverflowError)
    assert getattr(err.value, "session_rotated", None) is None
    assert state(env)["session_id"] == sid and not state(env).get("handoff")
    assert not [e for e in ledger(h) if e["event"] == "rotation"]
    big = [e for e in ledger(h) if e["event"] == "prompt_too_large"]
    assert len(big) == 1 and big[0]["window"] == 4000 and big[0]["context_before"] > 1000
    res = await h.run(turn("hello", run_id="r3"))         # the session still works
    assert res.output.rstrip().endswith("echo: hello") and state(env)["session_id"] == sid


async def test_a_gateway_call_with_nothing_on_the_stream_still_blocks_the_retry(env):
    # grok ran a tool without a tool_call update or any text: the gateway's
    # log is the only sign the turn acted, and it is enough not to retry.
    from miragen.harness.grok import GrokContextOverflowError
    from tests.test_grok_harness import SPOKEN
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    await h.run(turn("x", run_id="r1"))
    (env.home / "fake-window.txt").write_text("4000")
    SPOKEN.clear()
    with pytest.raises(GrokContextOverflowError) as err:
        await h.run(turn('SILENTCALL speak {"text": "quiet"}\nGROW 5000\nOVERFLOWIF',
                         run_id="r2"))
    assert SPOKEN == ["quiet"] and err.value.progressed
    assert [sp["name"] for sp in err.value.timings["spans"]].count("prompt_sent") == 1
    assert [e["reason"] for e in ledger(h) if e["event"] == "rotation"] == ["context_overflow"]


async def test_an_overflow_in_the_turn_that_carried_a_note_keeps_the_note(env):
    # The first turn of a rotated session carries the earlier session's
    # note and then outgrows the window: the next session gets that note
    # again rather than none.
    from miragen.harness.grok import GrokContextOverflowError
    h = env.harness(policy=ThresholdPolicy(10**6, 10**7, 3))
    script(env, "", handoff="Sauna booked for 19:00; ask about it.")
    await h.run(turn("x", run_id="r1"))
    await h.rotate("chat")
    (env.home / "fake-window.txt").write_text("4000")
    with pytest.raises(GrokContextOverflowError):
        await h.run(turn('CALL speak {"text": "a"}\nGROW 5000\nOVERFLOWIF', run_id="r2"))
    st = state(env)
    assert st["seq"] == 3 and st["handoff"]["reason"] == "context_overflow"
    assert st["handoff"]["text"] == "Sauna booked for 19:00; ask about it."
    await h.run(turn("hello", run_id="r3"))
    opener = json.loads(fake_session(env, state(env)["session_id"]).read_text())["turns"][0]
    assert "Sauna booked for 19:00" in opener and "handoff note: carried over (" in opener
