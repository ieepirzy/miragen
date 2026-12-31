"""A tool call is not made twice, and the model learns whether it ran: the real
MCP client at a server on a socket that goes wrong around a call."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from miragen.broker import get_broker
from miragen.harness.gateway import UpstreamCallError, _no_result, approval_code
from miragen.models import ApprovalResponse
from tests.test_gateway_oauth import REDIRECT, FakeOrigo
from tests.test_tool_gateway import Loopback, text

DONE = {"content": [{"type": "text", "text": "sent"}]}
FIRST = "access-0"  # the token of the first sign-in
HANGS_UP = b""


def status(code: int, header: str = "") -> bytes:
    return f"HTTP/1.1 {code} No\r\n{header}Content-Length: 0\r\n\r\n".encode()


REFUSED = status(401, "WWW-Authenticate: Bearer error=\"invalid_token\"\r\n")
PASSED_ON = status(401)  # what a second system said to the tool


def events(message: dict) -> bytes:
    said = f"data: {json.dumps(message)}\n\n"
    return ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            f"Content-Length: {len(said) + 1}\r\n\r\n{said}").encode()  # it never ends


class Post(Loopback):
    """It has a sign-in, and counts how often it was told to run its tool."""

    def __init__(self, capability=None, token="", **over):
        self.origo, self.ran = FakeOrigo(), 0
        # method: what it answers before it runs, and to which token (None: to any)
        self.refuses: dict[str, tuple[bytes, str | None]] = {}
        super().__init__(
            capability if capability is not None else {"oauth": {
                "client_id": "m", "client_secret_env": "S", "redirect_uri": REDIRECT}},
            env={"S": "s3cret", "T": "tok\n", "X": token},
            oauth_transport=httpx.MockTransport(self.origo.handler), **over)
        self.answers["tools/call"] = DONE
        self.instead["delete"] = status(200)

    def raw(self, method, head):
        if method in self.refuses:
            answer, token = self.refuses[method]
            if token is None or f"authorization: bearer {token}\r\n" in head:
                return answer
        self.ran += method == "tools/call"
        return super().raw(method, head)

    @property
    def sign_ins(self) -> int:
        return len(self.origo.issued)

    async def call(self) -> tuple[str, bool, str | None]:
        """What the model reads, and what the run's record says."""
        with self.gateway.turn("inst", "r") as log:
            async with asyncio.timeout(10):
                result = await self.gateway.call_tool("far_read", {}, instance="inst")
        (record,) = log.calls
        self.signed_in_again = any(t.get("reauthorized") for t in log.timings)
        assert record.ok is not result.isError
        return text(result), record.ok, record.outcome


# The client can't pass on its answer to the server's question, and gives up.
BREAKS_OFF = events({"jsonrpc": "2.0", "id": "q", "method": "ping"})
NOT_KNOWN = "It is not known whether 'far_read' ran: "


@pytest.mark.parametrize(("after_it_ran", "why"), [
    (HANGS_UP, "RemoteProtocolError"),
    (PASSED_ON, "the server answered HTTP 401"),
    (status(502), "the server answered HTTP 502"),
    (status(403), "the server answered HTTP 403"),
    (status(403, 'WWW-Authenticate: Bearer error="insufficient_scope"\r\n'),
     "the server answered HTTP 403"),
    (status(404), "Session terminated"),
    (BREAKS_OFF, "Connection closed"),
], ids=["it hangs up", "a 401 that it passes on", "502", "403", "403 with a header", "404",
        "a session that breaks off"])
@pytest.mark.parametrize("signs_in", [True, False])
async def test_a_call_that_may_have_run_is_not_repeated(after_it_ran, why, signs_in):
    async with Post(None if signs_in else {}) as far:
        far.instead.update({"tools/call": after_it_ran, "post": status(500)})
        said, ok, outcome = await far.call()
        assert said.startswith(f"{NOT_KNOWN}{why}. ") and "look before" in said
        assert (ok, outcome) == (False, "unknown")
        assert (far.ran, far.sign_ins) == (1, signs_in) and not far.signed_in_again


async def test_a_call_that_the_server_answers_with_an_error_is_not_repeated():
    async with Post() as far:
        far.answers["tools/call"] = {"code": -32000, "message": "the disk is full"}
        assert await far.call() == (
            "'far_read' has no result: its server answered with an error: the disk is full",
            False, None)
        assert (far.ran, far.sign_ins) == (1, 1)


async def test_the_servers_words_are_said_to_be_its_own():
    async with Post() as far:
        far.answers["initialize"] = {"code": -32000, "message": "closed on Sundays"}
        assert await far.call() == (
            "'far_read' was not run: its server answered with an error: closed on Sundays",
            False, None)
        assert far.ran == 0


@pytest.mark.parametrize(("method", "capability", "token"), [
    ("initialize", {"bearer_token_env": "S"}, "s3cret"),
    ("tools/call", {"bearer_token_env": "S"}, "s3cret"), ("tools/call", None, FIRST)])
async def test_a_token_that_the_server_repeats_is_not_passed_on(method, capability, token):
    async with Post(capability) as far:
        far.answers[method] = {"code": -32000, "message": f"what is {token}?"}
        said, _, _ = await far.call()
        assert said.endswith("its server answered with an error: what is [the token]?")


@pytest.mark.parametrize(("token", "says"), [
    ("", "its server answered with an error: closed on Sundays"),
    ("closed", "its server answered with an error: [the token] on Sundays")])
async def test_only_a_token_is_replaced_and_only_in_the_servers_words(token, says):
    async with Post({"bearer_token_env": "X"}, token=token) as far:
        far.answers["initialize"] = {"code": -32000, "message": "closed on Sundays"}
        assert (await far.call())[0].endswith(says)
    async with Post({"bearer_token_env": "X"}, token=token) as far:
        far.instead.update({"tools/call": BREAKS_OFF, "post": status(500)})
        said, ok, outcome = await far.call()
        assert "Connection closed" in said and (ok, outcome) == (False, "unknown")


@pytest.mark.parametrize("lists", [HANGS_UP, status(500), None])
async def test_a_result_does_not_depend_on_the_servers_list(lists):
    """Not on whether the server still has one, nor on the schema in there."""
    async with Post() as far:
        far.answers["tools/list"] = {"tools": [{**far.READ, "outputSchema": {
            "type": "object", "required": ["x"]}}]}
        if lists is not None:
            far.instead["tools/list"] = lists
        far.answers["tools/call"] = {**DONE, "structuredContent": {"y": 1}}
        assert await far.call() == ("sent", True, None)
        assert (far.ran, far.sign_ins) == (1, 1) and "tools/list" not in far.heard


@pytest.mark.parametrize(("method", "answer"), [
    ("initialize", REFUSED), ("initialize", status(401)), ("initialize", status(403)),
    ("notifications/initialized", REFUSED), ("tools/call", REFUSED)])
async def test_a_refused_sign_in_is_renewed_once_and_the_call_runs_once(method, answer):
    """Wherever the server looks at the token."""
    async with Post() as far:
        far.refuses[method] = answer, FIRST
        assert await far.call() == ("sent", True, None)
        assert (far.ran, far.sign_ins) == (1, 2) and far.signed_in_again


@pytest.mark.parametrize("method", ["initialize", "tools/call"])
@pytest.mark.parametrize("signs_in", [True, False])
async def test_a_call_that_is_always_refused_was_not_run(method, signs_in):
    async with Post(None if signs_in else {}) as far:
        far.refuses[method] = REFUSED, None
        assert await far.call() == (
            "'far_read' was not run: the server refused the sign-in (HTTP 401)", False, None)
        assert far.heard.count(method) == 1 + signs_in
        assert (far.ran, far.sign_ins) == (0, 2 * signs_in)


async def test_why_a_sign_in_failed_is_told():
    async with Post() as far:
        far.origo.secret = "another"
        assert await far.call() == (
            "'far_read' was not run: token endpoint refused authorization_code (http 401)", False, None)
        assert far.heard == []


@pytest.mark.parametrize("answer", [status(403), status(401)])
async def test_a_token_that_may_be_why_a_call_failed_is_not_used_again(answer):
    """They don't say that nothing ran, so it is one failed call."""
    async with Post() as far:
        far.refuses["tools/call"] = answer, FIRST
        assert (await far.call())[2] == "unknown"
        assert await far.call() == ("sent", True, None)
        assert (far.ran, far.sign_ins) == (1, 2)


async def test_a_call_at_a_server_that_is_gone_was_not_run():
    async with Post() as far:
        far.server.close()
        assert await far.call() == ("'far_read' was not run: ConnectError", False, None)


async def test_a_server_that_goes_away_before_the_call_did_not_run_it():
    """The session is open, but the call needs a connection of its own."""
    async with Post() as far:
        def raw(method, head):
            if method == "notifications/initialized":
                far.server.close()
                return b"HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        far.raw = raw
        assert await far.call() == ("'far_read' was not run: ConnectError", False, None)
        assert far.heard.count("initialize") == 1


@pytest.mark.parametrize(("error", "how"), [
    (httpx.ConnectError, "not_run"), (httpx.ConnectTimeout, "not_run"),
    (httpx.PoolTimeout, "not_run"),
    # The connection was there, so the server may have the call.
    (httpx.ReadTimeout, "unknown"), (httpx.WriteTimeout, "unknown"),
    (httpx.ReadError, "unknown"), (httpx.WriteError, "unknown")])
def test_only_a_call_without_a_connection_was_certainly_not_sent(error, how):
    assert _no_result("t", ExceptionGroup("a", [error("gone")]), sent=True).how == how


def test_one_doubt_among_several_causes_is_enough():
    request = httpx.Request("POST", "http://far.invalid/mcp")
    refused = httpx.HTTPStatusError("no", request=request, response=httpx.Response(
        401, headers={"WWW-Authenticate": "Bearer"}))
    both = ExceptionGroup("a", [ExceptionGroup("b", [refused]), httpx.ReadError("gone")])
    assert _no_result("t", both, sent=True).how == "unknown"
    assert _no_result("t", both.exceptions[0], sent=True).how == "not_run"


async def test_the_text_of_a_failure_is_not_repeated(caplog):
    """The HTTP client quotes a header that isn't valid, and here that is the token."""
    async with Post({"bearer_token_env": "T"}) as far:
        said, ok, _ = await far.call()
        assert said == "'far_read' was not run: LocalProtocolError" and not ok
        assert "tok" not in "".join(r.getMessage() for r in caplog.records if r.name == "miragen.gateway")


async def approve(far) -> dict:
    """A person approves the call after the turn; what they are told."""
    far.gateway.profile = far.gateway.profile.model_copy(update={
        "approval_required": ["far_read"], "approval_mode": "queue",
        "approval_delivery": "async"})
    said, _, _ = await far.call()
    code = json.loads(said)["code"]
    (request_id,) = [p.request.request_id for p in get_broker().pending()
                     if approval_code(p.request.request_id) == code]
    async with asyncio.timeout(10):
        return await get_broker().resolve_async(request_id, ApprovalResponse(approved=True))


@pytest.mark.parametrize("after_it_ran", [HANGS_UP, PASSED_ON])
async def test_an_approved_call_runs_once(after_it_ran):
    """They approved it once."""
    async with Post() as far:
        far.instead["tools/call"] = after_it_ran
        outcome = await approve(far)
        assert outcome["executed"] and not outcome["ok"] and outcome["outcome"] == "unknown"
        assert outcome["result_text"].startswith(NOT_KNOWN)
        assert (far.ran, far.sign_ins) == (1, 1)


@pytest.mark.parametrize("token", [FIRST, None])
async def test_an_approved_call_that_is_refused(token):
    """It gets its one new sign-in, or is said not to have run."""
    async with Post() as far:
        far.refuses["tools/call"] = REFUSED, token
        outcome = await approve(far)
        ran = token == FIRST
        assert (outcome["executed"], outcome["ok"], far.ran) == (ran, ran, ran)
        assert outcome["outcome"] is None and (ran or "was not run" in outcome["result_text"])


async def test_a_read_may_be_repeated():
    """The inbox reads; that does nothing."""
    async with Post() as far:
        far.instead["tools/call"] = HANGS_UP
        with pytest.raises(UpstreamCallError, match="^It is not known"):
            await far.gateway.read_tool("far_read", {})
        assert (far.ran, far.sign_ins) == (2, 2)
