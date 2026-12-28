"""HTTP requests with a limit on the whole request, in time and in size.

httpx's timeouts are per read and per write: a server that sends one byte
now and then never runs into them. The spoke handles its workloads one after
another, so one such agent would hold up all the others. This transport
gives each request one deadline, from connecting to the last byte of the
answer, by shortening every socket wait to what is left of it. An answer
over `max_bytes` is cut off as it arrives, before it fills the spoke's memory.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

import httpcore
import httpx

DEADLINE = "miragen_deadline"
# A write waits per send, so a large one is handed over in parts and the
# deadline is looked at between them.
_WRITE_BYTES = 16 * 1024


class AnswerTooLarge(httpx.TransportError):
    """The answer has more bytes than the transport takes."""


class _Stream(httpcore.NetworkStream):
    def __init__(self, stream: httpcore.NetworkStream, left: Callable[[], float]) -> None:
        self._stream = stream
        self._left = left

    def _wait(self, timeout: float | None, expired: type[Exception]) -> float:
        left = self._left()
        if left <= 0:
            raise expired("the request's deadline has passed")
        return left if timeout is None else min(timeout, left)

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._stream.read(max_bytes, self._wait(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        for start in range(0, len(buffer), _WRITE_BYTES):
            self._stream.write(buffer[start:start + _WRITE_BYTES],
                               self._wait(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._stream.close()

    def start_tls(self, ssl_context: Any, server_hostname: str | None = None,
                  timeout: float | None = None) -> httpcore.NetworkStream:
        return _Stream(
            self._stream.start_tls(ssl_context, server_hostname,
                                   self._wait(timeout, httpcore.ConnectTimeout)),
            self._left)

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)


class _Backend(httpcore.NetworkBackend):
    def __init__(self, left: Callable[[], float]) -> None:
        self._backend = httpcore.SyncBackend()
        self._left = left

    def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                    local_address: str | None = None,
                    socket_options: Iterable[Any] | None = None) -> httpcore.NetworkStream:
        left = max(self._left(), 0.001)
        stream = self._backend.connect_tcp(
            host, port, timeout=left if timeout is None else min(timeout, left),
            local_address=local_address, socket_options=socket_options)
        return _Stream(stream, self._left)


class DeadlineTransport(httpx.BaseTransport):
    """One connection per request. The deadline is `time.monotonic()` seconds
    in the request's `extensions[DEADLINE]`; without one, only the ordinary
    timeouts apply. The answer is read whole before it is returned, and only
    as it is: a compressed one could be many times larger than it looks."""

    def __init__(self, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        until = request.extensions.get(DEADLINE)

        def left() -> float:
            return float("inf") if until is None else until - time.monotonic()

        url = httpcore.URL(scheme=request.url.raw_scheme, host=request.url.raw_host,
                           port=request.url.port, target=request.url.raw_path)
        extensions = {k: v for k, v in request.extensions.items() if k == "timeout"}
        headers = [(name, value) for name, value in request.headers.raw
                   if name.lower() != b"accept-encoding"]
        body = bytearray()
        try:
            with (
                httpcore.ConnectionPool(network_backend=_Backend(left)) as pool,
                pool.stream(request.method, url, content=request.read(), extensions=extensions,
                            headers=[*headers, (b"Accept-Encoding", b"identity")]) as answer,
            ):
                if any(name.lower() == b"content-encoding" and value.lower() != b"identity"
                       for name, value in answer.headers):
                    raise httpx.DecodingError("the answer is compressed", request=request)
                for chunk in answer.iter_stream():
                    body += chunk
                    if len(body) > self._max_bytes:
                        raise AnswerTooLarge(f"over {self._max_bytes} bytes", request=request)
        except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
            # Nothing was sent.
            raise httpx.ConnectError(str(exc), request=request) from exc
        except httpcore.TimeoutException as exc:
            raise httpx.ReadTimeout(str(exc), request=request) from exc
        except (httpcore.NetworkError, httpcore.ProtocolError) as exc:
            raise httpx.TransportError(str(exc), request=request) from exc
        return httpx.Response(answer.status, headers=answer.headers, content=bytes(body),
                              request=request)
