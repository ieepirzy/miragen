"""What an agent answers concerns that agent alone: the spoke goes on, serves
the others, and says what happened."""

from __future__ import annotations

import gzip
import json
import logging
import re
from uuid import UUID

import httpx
import pytest

from miragen.daemon.spoke import agents as agents_module
from miragen.daemon.spoke import loop as loop_module
from miragen.daemon.spoke.agents import (
    AgentAnswerTooLarge,
    AgentClient,
    AgentRejected,
)
from miragen.daemon.spoke.hub import HubClient, HubRefused, HubUnavailable
from miragen.daemon.spoke.loop import _UNFORESEEN_TICKS, Deletion, PendingTurnResult
from miragen.daemon.spoke.wire import Unsendable, encode
from miragen.migration import disk, gate
from miragen.migration.errors import HandedOver
from miragen.migration.volume import Volume
from tests.migration import moves
from tests.test_spoke_deadline import HEAD, _server
from tests.test_spoke_pull_mode import World, _fleet

DEEP = "[" * 200_000 + "]" * 200_000


class Agents:
    """The fleet's agents by address, each with its own events. `spoil`
    rewrites what one of them answers, as the bytes on the wire."""

    def __init__(self, world: World, hosts: list[str], spoil) -> None:
        self.bad, self.good = hosts
        self.events = {host: [{"seq": 1, "type": "e", "host": host}] for host in hosts}
        self.now = 0.0

        def handler(request: httpx.Request) -> httpx.Response:
            world.agent.events = self.events[request.url.host]
            answer = world.agent.handler(request)
            if request.url.host == self.bad:
                return httpx.Response(answer.status_code, content=spoil(
                    request.url.path, answer.content.decode()).encode())
            return answer

        world.spoke.agents = AgentClient(transport=httpx.MockTransport(handler))
        world.spoke.monotonic = lambda: self.now


def _run(world: World, agents: Agents, ticks: int = 4) -> None:
    """The real loop, for a few passes."""
    left = iter(range(ticks))
    world.spoke._next_resync = float("inf")

    def sleep(seconds: float) -> None:
        agents.now += seconds

    world.spoke.recover = lambda: None
    world.spoke.run_forever(should_stop=lambda: next(left, None) is None, sleep=sleep)


def _relayed(world: World, host: str) -> list[dict]:
    return [event for _, page in world.hub.pages for event in page["events"]["events"]
            if event.get("host") == host]


def _in_events(value: str):
    """`value`, as JSON, in every event of the page."""
    return lambda path, text: (
        text.replace('"type":"e"', f'"type":"e","x":{value}') if path.endswith("/events") else text)


@pytest.mark.parametrize(("value", "stored"), [
    (r'"a\ud83db"', "a\ufffdb"),
    ("1e400", None),
    ("-1e400", None),
    ("NaN", None),
    (r'{"\udc00": [1e999]}', {"\ufffd": [None]}),
], ids=["surrogate", "huge", "huge-negative", "nan", "nested"])
def test_a_value_json_cannot_carry_is_replaced(caplog, value, stored):
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, _in_events(value))
    _run(world, agents)
    (event,) = _relayed(world, agents.bad)
    assert event["x"] == stored
    assert _relayed(world, agents.good)
    assert any("replaced" in r.getMessage() and "/runs/" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("spoil", [
    lambda path, text: text if not path.endswith("/events") else DEEP,
    lambda path, text: text if not path.endswith("/events") else '{"events": ' + DEEP + "}",
    lambda path, text: text if not path.endswith("/events") else '{"events": 7, "next_after": []}',
    lambda path, text: text if not path.endswith("/events") else '{"events": {"a": 1}}',
    lambda path, text: re.sub(r'"status":"\w+"', '"status":[]', text),
    lambda path, text: re.sub(r'"status":"\w+"', '"status":{"a":1e400}', text),
    lambda path, text: "",
], ids=["deep", "deep-events", "events-number", "events-object", "status-list", "status-object",
        "empty"])
def test_an_answer_of_the_wrong_shape_is_that_agents_problem_alone(spoil):
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, spoil)
    _run(world, agents)
    agents.events[agents.good].append({"seq": 2, "type": "e", "host": agents.good})
    _run(world, agents)
    assert [e["seq"] for e in _relayed(world, agents.good)] == [1, 2]


def test_an_unforeseen_failure_is_said_in_full_and_tried_less_often(caplog):
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    pump, tried = world.spoke._pump, []

    def failing(key, run):
        if run.agent_run_id == bad:
            tried.append(agents.now)
            raise ZeroDivisionError("from the agent's answer")
        return pump(key, run)

    bad = next(run.agent_run_id for run in world.spoke.runs.values())
    world.spoke._pump = failing
    _run(world, agents, ticks=20)
    assert _relayed(world, agents.good)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == len(tried) and 2 <= len(tried) < 10
    assert bad in errors[0].getMessage() and errors[0].exc_info[0] is ZeroDivisionError


def test_a_page_the_hub_fails_on_does_not_hold_up_the_others():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    push = world.spoke.events.push_events
    bad = next(iter(world.spoke.runs.values())).run_intent_id
    tried: list[float] = []

    def failing(run_intent_id, record, page):
        if run_intent_id == bad:
            tried.append(agents.now)
            # What a 500 for this one page becomes.
            raise HubUnavailable("hub answered 500")
        return push(run_intent_id, record, page)

    world.spoke.events = type("Sink", (), {"push_events": staticmethod(failing)})()
    _run(world, agents, ticks=20)
    assert _relayed(world, agents.good)
    # Each try costs the others a tick, so they get rarer.
    assert 3 <= len(tried) <= 7


def test_a_tick_that_always_fails_ends_the_process_at_last(caplog):
    world = World()
    world.spoke.recover = lambda: None

    def broken() -> bool:
        raise ZeroDivisionError

    world.spoke.tick = broken
    slept = []
    with pytest.raises(ZeroDivisionError):
        world.spoke.run_forever(sleep=slept.append)
    assert len(slept) == _UNFORESEEN_TICKS - 1
    assert sum(r.levelno == logging.ERROR for r in caplog.records) == len(slept)


@pytest.mark.parametrize("turn_id", ["\ud83d", "a\nb", "../x", "", 7, None, "x" * 201])
def test_a_run_id_that_is_no_address_is_not_used(turn_id):
    world = World()
    intent = world.running()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, content=json.dumps({"turn_id": turn_id, "status": "running"}))

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(handler))
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    # Whether a run started is unknown: left for the hub to offer again.
    assert world.spoke.runs == {} and world.hub.settles == []


def test_an_agents_refusal_with_any_text_is_settled():
    world = World()
    intent = world.running()
    world.spoke.agents = AgentClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(409, content=rb'{"detail": "no \ud83d"}')))
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    ((_, body),) = world.hub.settles
    assert body["status"] == "rejected" and "no \ufffd" in body["detail"]


# -- how often one item is tried --------------------------------------------

def _finished_turn(world: World) -> PendingTurnResult:
    """A finished turn of the first agent, whose record the hub has not got."""
    run = next(iter(world.spoke.runs.values()))
    pending = PendingTurnResult(UUID(int=7), run.intent_id, "i", "t")
    world.spoke.pending_results = {pending.delivery_id: pending}
    world.spoke.agents.get_turn = lambda *a, **k: {"status": "succeeded"}
    return pending


@pytest.mark.parametrize("status", [413, 422])
def test_a_result_the_hub_refuses_is_sent_less_and_less_often(status):
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    pending = _finished_turn(world)
    tried: list[float] = []

    def refuse(delivery_id, record):
        tried.append(agents.now)
        raise HubRefused(status, "no")

    world.spoke.hub.post_turn_result = refuse
    _run(world, agents, ticks=20)
    assert 3 <= len(tried) <= 7
    assert pending.delivery_id in world.spoke.pending_results
    assert _relayed(world, agents.good)


def test_events_the_hub_refuses_are_sent_less_and_less_often():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    push = world.spoke.events.push_events
    bad = next(iter(world.spoke.runs.values())).run_intent_id
    tried: list[float] = []

    def refuse(run_intent_id, record, page):
        if run_intent_id == bad:
            tried.append(agents.now)
            raise HubRefused(422, "no")
        return push(run_intent_id, record, page)

    world.spoke.events = type("Sink", (), {"push_events": staticmethod(refuse)})()
    _run(world, agents, ticks=20)
    assert 3 <= len(tried) <= 7
    assert _relayed(world, agents.good)


def _failing_now_and_then(world: World, agents: Agents, name: str, bad, fails: list[bool]):
    """Make the spoke's method `name` fail for `bad` while `fails` says so;
    returns when it was called for it."""
    method, calls = getattr(world.spoke, name), []

    def wrapped(value, *args, **kwargs):
        if value is bad:
            calls.append(agents.now)
            if fails and fails.pop(0):
                raise ZeroDivisionError
        return method(value, *args, **kwargs)

    setattr(world.spoke, name, wrapped)
    return calls


def test_a_workload_that_went_well_starts_again_from_the_shortest_wait():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    bad = next(iter(world.spoke.workloads.values()))
    calls = _failing_now_and_then(world, agents, "_report_status", bad,
                                  [True] * 5 + [False] * 3 + [True, False])
    _run(world, agents, ticks=60)
    waits = [later - sooner for sooner, later in zip(calls, calls[1:], strict=False)]
    assert waits[:5] == [5, 10, 20, 40, 80]
    assert waits[8] == 5  # after the failure that followed three good ones


def test_a_deletion_that_fails_is_tried_less_and_less_often():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    deletion = Deletion(intent=type("Intent", (), {"intent_id": UUID(int=9)})())
    world.spoke.deletions[UUID(int=9)] = deletion
    calls = _failing_now_and_then(world, agents, "_carry_on", deletion, [True] * 100)
    _run(world, agents, ticks=20)
    assert 3 <= len(calls) <= 7
    assert _relayed(world, agents.good)


def test_a_turns_record_too_large_to_read_is_asked_for_less_and_less_often():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    _finished_turn(world)
    tried: list[float] = []

    def too_large(*args, **kwargs):
        tried.append(agents.now)
        raise AgentAnswerTooLarge("over the limit")

    world.spoke.agents.get_turn = too_large
    _run(world, agents, ticks=20)
    assert 3 <= len(tried) <= 7
    assert _relayed(world, agents.good)


def test_last_events_survive_one_unforeseen_failure():
    world, _, hosts = _fleet(1)
    (key, run), = world.spoke.runs.items()
    before = len(world.hub.pages)
    world.agent.events = [{"seq": 1, "type": "e"}]
    pump = world.spoke._pump

    def failing(*args):
        world.spoke._pump = pump
        raise ZeroDivisionError

    world.spoke._pump = failing
    assert not world.spoke._drain_run(key, run)
    assert key in world.spoke.runs
    assert world.spoke._drain_run(key, run)
    assert len(world.hub.pages) > before and world.spoke.runs == {}


# -- size -------------------------------------------------------------------

def test_pages_kept_for_a_later_tick_have_a_limit_together(monkeypatch):
    """Agents too slow to be relayed in one tick leave their page with the
    spoke. Those pages must not fill its memory, and each run still ends."""
    monkeypatch.setattr(loop_module, "_KEPT_PAGES_WEIGHT", 40_000)
    monkeypatch.setattr(loop_module, "_MAX_STEPS_PER_TICK", 1)  # one answer per tick
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    for host in hosts:
        agents.events[host] = [{"seq": n, "type": "e", "host": host, "text": "x" * 9_000}
                               for n in range(1, 9)]
    kept = []
    tick = world.spoke.tick

    def watched() -> bool:
        busy = tick()
        kept.append(sum(len(json.dumps(run.page)) for run in world.spoke.runs.values()
                        if run.page is not None))
        return busy

    world.spoke.tick = watched
    _run(world, agents, ticks=80)
    assert 0 < max(kept) <= 40_000
    for host in hosts:
        assert [e["seq"] for e in _relayed(world, host)] == list(range(1, 9))


def test_the_limit_counts_what_the_other_runs_keep(monkeypatch):
    monkeypatch.setattr(loop_module, "_KEPT_PAGES_WEIGHT", 10_000)
    world, _, _ = _fleet(2)
    first, second = world.spoke.runs.values()
    first.page, first.page_weight = {"events": []}, 9_000
    second.page, second.page_weight = {"events": []}, 1_001
    world.spoke._limit_kept_pages(second)
    assert second.page is None and second.page_limit == 100
    second.page, second.page_weight = {"events": []}, 1_000
    world.spoke._limit_kept_pages(second)
    assert first.page is not None and second.page is not None


def test_an_event_too_large_to_send_is_not_kept_whole():
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    run = next(iter(world.spoke.runs.values()))
    agents.events[agents.bad] = [{"seq": 1, "type": "e", "text": "x" * 1_000_000}]
    tracked = world.spoke.workloads[run.intent_id]
    token = world.spoke.driver.internal_token(tracked.namespace, tracked.name,
                                              tracked.workload_class)
    assert world.spoke._relay_step(f"http://{agents.bad}", token, "k", run)
    assert run.page["events"] == [{"seq": 1, "type": "e", "truncated": True}]


def _endless(conn, stop) -> None:
    conn.recv(65536)
    conn.sendall(HEAD + b"\r\n" + b'{"events": ["')
    while not stop.is_set():
        conn.sendall(b"x" * 65536)


def test_an_endless_answer_is_cut_off(monkeypatch):
    monkeypatch.setattr(agents_module, "MAX_ANSWER_BYTES", 1024 * 1024)
    with _server(_endless) as url:
        with pytest.raises(AgentAnswerTooLarge):
            AgentClient(timeout=30).events(url, "t", "r", after=0)


def test_a_compressed_answer_is_not_unpacked():
    packed = gzip.compress(b'{"events": [], "next_after": 0}')

    def answer(conn, stop) -> None:
        request = conn.recv(65536).lower()
        assert request.count(b"accept-encoding") == 1
        assert b"accept-encoding: identity" in request
        conn.sendall(HEAD + b"Content-Encoding: gzip\r\nContent-Length: %d\r\n\r\n"
                     % len(packed) + packed)

    with _server(answer) as url:
        with pytest.raises(agents_module.AgentOutcomeUnknown):
            AgentClient(timeout=5).events(url, "t", "r", after=0)


def test_an_answer_nested_too_deep_has_no_object():
    client = AgentClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=DEEP)))
    with pytest.raises(agents_module.AgentOutcomeUnknown):
        client.events("http://a", "t", "r", after=0)


def test_many_tiny_values_are_not_parsed():
    content = b'{"events": [' + b"[]," * 1_100_000 + b"[]]}"
    client = AgentClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=content)))
    with pytest.raises(AgentAnswerTooLarge):
        client.events("http://a", "t", "r", after=0)


def test_a_full_page_of_ordinary_events_fits():
    # As many as the spoke asks for, 60 KB each.
    text = "Eight words of prose, and then a comma. " * 1_500
    page = {"events": [{"seq": n, "type": "item.completed", "text": text}
                       for n in range(1, 201)], "next_after": 200}
    content = json.dumps(page).encode()

    def answer(conn, stop) -> None:
        conn.recv(65536)
        conn.sendall(HEAD + b"Content-Length: %d\r\n\r\n" % len(content) + content)

    with _server(answer) as url:
        assert AgentClient(timeout=30).events(url, "t", "r", after=0) == page


def test_a_page_too_large_is_read_in_parts_and_one_event_too_large_is_passed_over(monkeypatch):
    monkeypatch.setattr(agents_module, "MAX_ANSWER_VALUES", 1_000)
    world, _, hosts = _fleet(2)
    agents = Agents(world, hosts, lambda path, text: text)
    big = {"type": "e", "host": agents.bad, "text": "," * 600}
    agents.events[agents.bad] = [
        {"seq": 1, **big}, {"seq": 2, **big},
        {"seq": 3, **big, "text": "," * 5_000},
        {"seq": 4, "type": "last", "host": agents.bad},
    ]
    _run(world, agents, ticks=20)
    assert [e["seq"] for e in _relayed(world, agents.bad)] == [1, 2, 4]
    pages = [e for _, page in world.hub.pages for e in page["events"]["events"]]
    (unread,) = [e for e in pages if e["type"] == "event.unread"]
    assert unread["seq"] == 3 and unread["truncated"] is True
    assert _relayed(world, agents.good)


# -- the encoder ------------------------------------------------------------

def test_ordinary_bodies_are_written_as_before():
    body = {"a": "ä \U0001f600", "b": [1, 1.5, None, True]}
    request = httpx.Request("POST", "http://x", json=body)
    assert encode(body) == (request.content, 0)


def test_what_no_cleaning_helps_is_refused_for_that_request_alone():
    deep: list = []
    for _ in range(200_000):
        deep = [deep]
    with pytest.raises(Unsendable):
        encode(deep)
    hub = HubClient("https://hub.invalid", "t", transport=httpx.MockTransport(
        lambda request: pytest.fail("nothing is sent")))
    with pytest.raises(HubRefused) as refused:
        hub.push_events(UUID(int=1), {"x": deep}, {})
    assert refused.value.status_code == 422


def test_the_hub_hears_where_an_instance_went_and_what_to_do(tmp_path):
    """The agent's own words, not cut before they say something."""
    volume = Volume(tmp_path / "histories")
    there = volume.write(moves.record("handed_over"))
    disk.write(volume.kept("alpha")["conversation/history.json"], b"[]")
    with pytest.raises(HandedOver) as refused:
        gate.enter(volume, "alpha")
    answer = httpx.Response(409, json={"detail": refused.value.answer})
    client = AgentClient(transport=httpx.MockTransport(lambda _: answer))
    with pytest.raises(AgentRejected) as told:
        client.start_turn("http://a", "t", instance="alpha", prompt="hi", idempotency_key="k")
    said = str(told.value)
    assert f"has moved to runtime {there.move.accepted.target_runtime_id[:12]}..." in said
    assert "send it there" in said and "That is a fork" in said and len(said) < 1000


def test_what_an_agent_says_is_still_cut_and_cleaned():
    for detail in ({"message": "x " * 5000 + "ab" * 40}, {"message": "ab" * 40}, {"other": "ab" * 40}, "ab" * 40):
        answer = httpx.Response(409, json={"detail": detail})
        client = AgentClient(transport=httpx.MockTransport(lambda _, answer=answer: answer))
        with pytest.raises(AgentRejected) as told:
            client.start_turn("http://a", "t", instance="alpha", prompt="hi", idempotency_key="k")
        assert "ab" * 16 not in str(told.value) and len(str(told.value)) < 920
