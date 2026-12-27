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
from miragen.daemon.spoke.agents import AgentAnswerTooLarge, AgentClient
from miragen.daemon.spoke.hub import HubClient, HubRefused, HubUnavailable
from miragen.daemon.spoke.loop import _UNFORESEEN_TICKS
from miragen.daemon.spoke.wire import Unsendable, encode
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


# -- size -------------------------------------------------------------------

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
