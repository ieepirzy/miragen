"""One deadline for a whole agent request, against real sockets."""

from __future__ import annotations

import socket
import threading
import time
from contextlib import contextmanager

import httpx
import pytest

from miragen.daemon.spoke.agents import AgentClient, AgentOutcomeUnknown, AgentUnreachable

HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
BODY = b'{"run_id": "r", "status": "running"}'
WHOLE = HEAD + b"Content-Length: %d\r\n\r\n" % len(BODY) + BODY


@contextmanager
def _server(answer):
    """A server that takes one connection after another; `answer(conn, stop)`
    writes to each."""
    stop = threading.Event()
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(0.1)

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn:
                try:
                    answer(conn, stop)
                except OSError:
                    pass  # the client hung up, as it should

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        stop.set()
        thread.join(5)
        listener.close()


def _drip(data: bytes):
    def answer(conn: socket.socket, stop: threading.Event) -> None:
        conn.recv(65536)
        for byte in data:
            conn.sendall(bytes([byte]))
            if stop.wait(0.1):
                return
        stop.wait(30)
    return answer


def _answer(conn: socket.socket, stop: threading.Event) -> None:
    conn.recv(65536)
    conn.sendall(WHOLE)


def test_an_ordinary_answer():
    with _server(_answer) as url:
        agents = AgentClient(timeout=5)
        for _ in range(2):
            assert agents.run_record(url, "t", "r") == {"run_id": "r", "status": "running"}


@pytest.mark.parametrize("data", [
    WHOLE,                                                   # the whole answer, slowly
    HEAD + b"X-Filler: " + b"x" * 10_000,                    # headers that never end
    HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + b"1\r\n \r\n" * 1_000,
], ids=["body", "headers", "chunks"])
def test_a_byte_now_and_then_does_not_extend_the_deadline(data):
    with _server(_drip(data)) as url:
        started = time.monotonic()
        with pytest.raises(AgentOutcomeUnknown):
            AgentClient(timeout=1).run_record(url, "t", "r")
        assert time.monotonic() - started < 8


def test_an_agent_that_does_not_read_its_request_is_cut_off():
    with _server(lambda conn, stop: stop.wait(30)) as url:
        started = time.monotonic()
        with pytest.raises(AgentOutcomeUnknown):
            AgentClient(timeout=1).start_turn(
                url, "t", instance="main", prompt="x" * 20_000_000, idempotency_key="k")
        assert time.monotonic() - started < 8


def test_requests_together_end_within_their_share():
    with _server(_drip(WHOLE)) as url:
        agents = AgentClient(timeout=30)
        started = time.monotonic()
        with agents.within(1):
            with pytest.raises(AgentOutcomeUnknown):
                agents.run_record(url, "t", "r")
            # Nothing left: not even sent.
            with pytest.raises(AgentUnreachable):
                agents.run_record(url, "t", "r")
        assert time.monotonic() - started < 8


def test_a_refused_connection_sent_nothing():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    with pytest.raises(AgentUnreachable):
        AgentClient(timeout=2).run_record(f"http://127.0.0.1:{port}", "t", "r")


def test_query_and_body_arrive_unchanged():
    seen = []

    def answer(conn: socket.socket, stop: threading.Event) -> None:
        request = b""
        # Headers and body may arrive apart.
        while not request.endswith(b"}"):
            request += conn.recv(65536)
        seen.append(request)
        conn.sendall(WHOLE)

    with _server(answer) as url:
        AgentClient(timeout=5).control_run(url, "secret", "r", "resume",
                                           params={"a": "b c"}, json={"prompt": "ä"})
    request = httpx.Request("POST", f"{url}/runs/r/resume", params={"a": "b c"},
                            json={"prompt": "ä"})
    head, _, body = seen[0].partition(b"\r\n\r\n")
    assert head.splitlines()[0] == b"POST " + request.url.raw_path + b" HTTP/1.1"
    assert b"x-miragen-token: secret" in head.lower()
    assert body == request.content
