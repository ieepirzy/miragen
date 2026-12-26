"""The spoke carries a run's captured conversation from the agent to the hub:
after the run has ended for the hub, on its own thread, and with an outcome
the hub always gets to see."""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import Future
from uuid import UUID

import pytest

from miragen.daemon.spoke import loop
from tests.test_spoke_pull_mode import World

DATA = b'{"schema":"miragen/conversation/v1"}\n{"file":0,"record":{}}\n'
SHA = hashlib.sha256(DATA).hexdigest()


class Inline:
    """Runs a copy at once, so a tick's outcome is known at the next."""

    def submit(self, fn, *args):
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


@pytest.fixture
def world():
    w = World()
    w.spoke.copier = Inline()
    w.now = 0.0
    w.spoke.monotonic = lambda: w.now
    w.intent = w.running()
    w.deliver(w.intent, kind="launch")
    w.spoke.tick()
    return w


def ended(w, conversation: dict | None, data: bytes = DATA) -> None:
    w.agent.status = "succeeded"
    w.agent.conversation, w.agent.conversation_bytes = conversation, data
    w.agent.events = [{"seq": 1, "type": "turn.completed"}]
    if conversation and conversation["status"] == "ready":
        captured(w)


def captured(w) -> None:
    w.agent.conversation = {"status": "ready", "sha256": SHA}
    w.agent.events.append({"seq": 2, "type": "conversation.captured",
                           "conversation": {"sha256": SHA}})


def relayed(w) -> list[str]:
    return [e["type"] for _, page in w.hub.pages for e in page["events"]["events"]]


def ticks(w, n: int = 8) -> None:
    for _ in range(n):
        w.spoke.tick()


def test_a_captured_conversation_reaches_the_hub_and_the_outcome_is_relayed(world):
    ended(world, {"status": "ready", "sha256": SHA})
    ticks(world)
    assert world.hub.conversations == {SHA: DATA}
    assert relayed(world) == ["turn.completed", "conversation.captured", "conversation.stored"]
    assert world.spoke.runs == {}


def test_the_run_ends_for_the_hub_before_its_conversation_is_ready(world):
    ended(world, {"status": "pending"})
    ticks(world, 2)
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert world.hub.conversations == {} and world.spoke.runs
    captured(world)
    ticks(world)
    assert world.hub.conversations == {SHA: DATA} and world.spoke.runs == {}


def test_a_run_without_one_is_let_go_as_before(world):
    ended(world, None)
    ticks(world, 2)
    assert world.spoke.runs == {}
    assert not [call for who, call in world.timeline if "conversation" in call]


def test_bytes_that_do_not_match_the_hash_are_never_sent(world):
    ended(world, {"status": "ready", "sha256": SHA}, data=DATA + b"x")
    ticks(world)
    assert world.hub.conversations == {} and ("hub", "conversation") not in world.timeline
    assert world.agent.conversation["reason"] == "hash_mismatch"
    assert relayed(world)[-1] == "conversation.failed" and world.spoke.runs == {}


def test_a_conversation_over_the_limit_is_not_read_to_the_end(world, monkeypatch):
    monkeypatch.setattr(loop, "_CONVERSATION_MAX_BYTES", 10)
    ended(world, {"status": "ready", "sha256": SHA})
    ticks(world)
    assert world.agent.conversation["reason"] == "agent_refused_413"


def test_a_hub_that_keeps_none_is_an_outcome_not_a_retry(world):
    world.hub.fail["conversation"] = 404
    ended(world, {"status": "ready", "sha256": SHA})
    ticks(world)
    assert world.agent.conversation["reason"] == "hub_refused_404"
    assert relayed(world)[-1] == "conversation.failed" and world.spoke.runs == {}


def test_an_unavailable_store_is_retried_without_stalling_the_loop(world):
    world.hub.fail["conversation"] = 503
    ended(world, {"status": "ready", "sha256": SHA})
    ticks(world, 3)  # a tick that raised would fail here
    assert world.hub.conversations == {}
    world.deliver(world.intent, kind="turn")
    world.spoke.tick()
    assert world.agent.forwarded[-1][0] == "turn"
    world.now += loop._CONVERSATION_RETRY_S
    ticks(world)
    assert world.hub.conversations == {SHA: DATA} and world.spoke.runs == {}


def test_a_slow_copy_does_not_hold_up_other_deliveries(world):
    release = threading.Event()
    world.spoke.copier = loop.ThreadPoolExecutor(max_workers=1)
    store = world.spoke.hub.store_conversation
    world.spoke.hub.store_conversation = lambda *a: (release.wait(10), store(*a))
    ended(world, {"status": "ready", "sha256": SHA})
    ticks(world, 2)
    world.deliver(world.intent, kind="turn")
    world.spoke.tick()
    assert world.agent.forwarded[-1][0] == "turn" and world.hub.conversations == {}
    release.set()
    world.spoke.copier.shutdown(wait=True)
    world.spoke.copier = Inline()
    ticks(world)
    assert world.hub.conversations == {SHA: DATA}


def test_one_that_never_gets_ready_is_given_up_and_shows(world):
    ended(world, {"status": "pending"})
    ticks(world, 2)
    world.now += loop._CONVERSATION_GIVE_UP_S + 1
    ticks(world)
    assert world.agent.conversation["reason"] == "timed_out"
    assert relayed(world)[-1] == "conversation.failed" and world.spoke.runs == {}


def test_a_workload_removed_too_early_says_so_first(world):
    ended(world, {"status": "pending"})
    ticks(world, 2)
    world.offer(**{**world.intent, "generation": 2, "desired_state": "deleted"})
    world.spoke.tick()
    assert world.agent.conversation["reason"] == "workload_removed"
    assert relayed(world)[-1] == "conversation.failed"


def test_a_resumed_run_ends_again_with_a_new_final_record(world):
    ended(world, {"status": "pending"})
    ticks(world, 2)
    (run,) = world.spoke.runs.values()
    assert run.ended_at is not None
    delivery = world.deliver(world.intent, kind="resume", run_intent_id=str(run.run_intent_id),
                             payload={"run_id": run.agent_run_id, "prompt": "go"})
    world.agent.status = "running"
    world.spoke.tick()
    assert UUID(delivery["run_intent_id"]) == run.run_intent_id and run.ended_at is None
