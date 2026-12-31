"""The built-in `pydantic-ai` model plugin, against a server on this machine:
what goes over the wire, and what its answers mean to the harness."""

from __future__ import annotations

import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pydantic_ai.exceptions import ContentFilterError, ModelAPIError, UnexpectedModelBehavior

from miragen.harness.base import TurnStopped
from miragen.harness.native import loop
from miragen.harness.native.api import Message, ModelRequest, ToolCall
from miragen.harness.native.builtin import pydantic_ai_model
from tests.native_fakes import Agent

OPENAI, ANTHROPIC = "openai-chat:m", "anthropic:m"
# Made up, and put together here, so that no scanner takes them for real ones.
DEFAULT_KEY = "-".join(("the", "default", "providers"))
OWN_KEY = "-".join(("the", "endpoints", "own"))


def openai(text=None, *calls, finish=None):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [{"id": i, "type": "function", "function": {
            "name": name, "arguments": args}} for i, name, args in calls]
    return 200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m-1", "choices": [
        {"index": 0, "message": message,
         "finish_reason": finish or ("tool_calls" if calls else "stop")}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 7, "total_tokens": 1007,
                  "prompt_tokens_details": {"cached_tokens": 800}}}


def anthropic(*blocks, stop="end_turn"):
    return 200, {"id": "msg", "type": "message", "role": "assistant", "model": "m-1",
                 "content": list(blocks), "stop_reason": stop, "stop_sequence": None,
                 "usage": {"input_tokens": 100, "output_tokens": 7, "cache_read_input_tokens": 800,
                           "cache_creation_input_tokens": 100}}


def problem(status, message, **more):
    return status, {"error": {"message": message, "type": "invalid_request_error", **more}}


@pytest.fixture
def server(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"])).decode()
            httpd.seen.append((self.headers, body))
            status, answer = httpd.reads(json.loads(body)) or httpd.script.pop(0)
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("x-should-retry", "false")  # the client library's own retries
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.seen, httpd.script, httpd.reads = [], [], lambda body: None
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("OPENAI_API_KEY", DEFAULT_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", DEFAULT_KEY)
    monkeypatch.setattr(loop, "RETRY_S", (0.0,))
    yield httpd
    httpd.shutdown()


@pytest.fixture
def agent(tmp_path, monkeypatch, server):
    made = Agent(tmp_path, monkeypatch)

    def shout(text: str) -> str:
        """Say it louder."""
        return text.upper()
    made.tools = [shout]
    use(made, server, OPENAI)
    return made


def use(agent, server, model, **settings):
    agent.spec = {"model": f"native:{model}"}
    base = f"{server.url}/v1" if model is OPENAI else server.url
    agent.plugins = {"pydantic-ai": {"base_url": base, **settings}}
    agent.restart()


async def run(agent, server, *script, **over):
    server.script = [*script]
    return await agent.harness.run(agent.turn(**over))


def raw(body: str, key: str) -> str:
    """The value of a top-level key, as it stands in the body."""
    start = body.index(f'"{key}":') + len(key) + 3
    return body[start:json.JSONDecoder().raw_decode(body, start)[1]]


# ── the cached prefix ────────────────────────────────────────────────────────

THOUGHT = {"type": "thinking", "thinking": "Hm.", "signature": "c2ln"}


@pytest.mark.parametrize("model, first, answer", [
    (OPENAI, openai("Yes.", ("c1", "shout", '{"text":  "a"}')), openai("done")),
    (ANTHROPIC, anthropic(THOUGHT, {"type": "text", "text": "Yes."}, {
        "type": "tool_use", "id": "c1", "name": "shout", "input": {"text": "a"}}, stop="tool_use"),
     anthropic({"type": "text", "text": "done"}))])
async def test_the_bytes_of_the_last_request_are_a_prefix_of_the_next(agent, server, model, first,
                                                                     answer):
    use(agent, server, model)
    await run(agent, server, first, answer, extra_instructions="It is Monday.")
    agent.restart()  # what is sent after a restart comes from the log alone
    await run(agent, server, first, answer, extra_instructions="It is Tuesday.")
    await run(agent, server, answer)
    bodies = [body for _, body in server.seen]
    assert len(bodies) == 5
    for body in bodies[1:]:
        for key in ("tools", *(["system"] if model is ANTHROPIC else [])):
            assert raw(body, key) == raw(bodies[0], key)
    for before, after in zip(bodies, bodies[1:], strict=False):
        assert raw(after, "messages").startswith(raw(before, "messages")[:-1] + ",")
    assert '"signature":"c2ln"' in bodies[-1] or model is OPENAI
    assert '"cache_control"' in bodies[0] or model is OPENAI


async def test_usage_effort_and_the_providers_own_reply_are_kept(agent, server):
    use(agent, server, OPENAI)
    agent.spec = {"model": "native:openai-chat:o-series"}  # one that can think
    result = await run(agent, server, openai("hi"), effort="high")
    usage = result.usage
    assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (1000, 800, 7)
    assert usage.calls[0].model == "m-1"
    assert json.loads(server.seen[0][1])["reasoning_effort"] == "high"
    [entry] = [r for r in agent.lines("entry") if r["role"] == "assistant"]
    assert entry["raw_kind"] == pydantic_ai_model.RAW_KIND and entry["raw"]["kind"] == "response"


# ── keys ─────────────────────────────────────────────────────────────────────

async def test_an_endpoint_gets_its_own_key_or_none(agent, server, monkeypatch):
    await run(agent, server, openai("hi"))
    monkeypatch.setenv("EXAMPLE_API_KEY", OWN_KEY)
    use(agent, server, OPENAI, api_key_env="EXAMPLE_API_KEY")
    await run(agent, server, openai("hi"))
    sent = [headers["authorization"] for headers, _ in server.seen]
    assert DEFAULT_KEY not in sent[0] and sent[1] == f"Bearer {OWN_KEY}"
    # The log names the variable, never the key.
    assert OWN_KEY not in (agent.folder / "log-0001.jsonl").read_text()


# ── what an answer means ─────────────────────────────────────────────────────

@pytest.mark.parametrize("answers, reason", [
    ([openai("half", finish="length")] * 3, "cut_off"),
    ([openai("no", finish="content_filter")], "refused"),
    ([problem(400, "This model's maximum context length is 8192 tokens",
              code="context_length_exceeded")], "context_full"),
    ([problem(413, "request too large")], "context_full"),
    ([problem(400, "messages.3: unknown field")], "model_error"),
    ([problem(401, "bad key")], "model_error"),
    ([problem(429, "slow down")] * 2, "model_error"),
    ([problem(503, "overloaded")] * 2, "model_error")])
async def test_a_reply_that_is_no_answer_stops_the_turn(agent, server, answers, reason):
    with pytest.raises(TurnStopped) as stopped:
        await run(agent, server, *answers)
    assert stopped.value.reason == reason, stopped.value
    assert server.script == []  # an unavailable provider was asked again, and no other


async def test_a_provider_that_comes_back_is_no_failure(agent, server):
    assert (await run(agent, server, problem(503, "overloaded"), openai("hi"))).output == "hi"


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 413, 422, 429, 500, 503])
async def test_a_server_that_repeats_the_key_gets_it_nowhere(agent, server, monkeypatch, status,
                                                              named):
    key = OWN_KEY if named else DEFAULT_KEY
    if named:
        monkeypatch.setenv("EXAMPLE_API_KEY", OWN_KEY)
        use(agent, server, OPENAI, api_key_env="EXAMPLE_API_KEY")
    else:  # the provider's own address and key
        monkeypatch.setenv("OPENAI_BASE_URL", f"{server.url}/v1")
        use(agent, server, OPENAI, base_url=None)
    with pytest.raises(TurnStopped) as stopped:
        await run(agent, server, *[problem(status, f"no such key: {key}, sorry")] * 2)
    if status not in (401, 403):
        assert "no such key: [the key], sorry" in str(stopped.value)
    everything = "".join(p.read_text() for p in agent.folder.rglob("*") if p.is_file())
    printed = "".join(traceback.format_exception(stopped.value))
    assert server.seen[0][0]["authorization"] == f"Bearer {key}"
    assert key not in everything + printed


@pytest.mark.parametrize("status", [401, 403])
async def test_what_a_provider_says_of_a_key_it_refuses_is_not_quoted(agent, server, status):
    """It can be a part of the key, which nobody could find to take it out."""
    part = f"the***{DEFAULT_KEY[-6:]}"
    use(agent, server, OPENAI)
    with pytest.raises(TurnStopped) as stopped:
        await run(agent, server, problem(status, f"Incorrect key provided: {part}"))
    everything = "".join(p.read_text() for p in agent.folder.rglob("*") if p.is_file())
    printed = "".join(traceback.format_exception(stopped.value))
    assert f"the provider refused the key (HTTP {status})" in str(stopped.value)
    assert part not in everything + printed


@pytest.mark.parametrize("settings, says", [
    ({"api_key_env": "EXAMPLE_API_KEY"}, "api_key_env names EXAMPLE_API_KEY, but neither"),
    ({"base_url": None}, "OPENAI_API_KEY")])
async def test_a_key_that_is_missing_is_named(agent, server, monkeypatch, settings, says):
    monkeypatch.delenv("OPENAI_API_KEY")
    use(agent, server, OPENAI, **settings)
    with pytest.raises(TurnStopped, match=says):
        await run(agent, server)


@pytest.mark.parametrize("written", ['{"text": "a', '{"text": NaN}'])
async def test_arguments_that_are_not_json_come_back_to_the_model(agent, server, written):
    await run(agent, server, openai(None, ("c1", "shout", written)), openai("sorry"))
    last = json.loads(server.seen[-1][1])["messages"][-1]
    assert last["role"] == "tool" and "not a JSON object" in last["content"]


@pytest.mark.parametrize("where, error", [
    ("model_request", ContentFilterError(f"filtered: {DEFAULT_KEY}")),
    ("model_request", ModelAPIError("m", f"no connection with {DEFAULT_KEY}")),
    ("model_request", UnexpectedModelBehavior("cannot be read", DEFAULT_KEY)),
    ("infer_model", ValueError(f"no provider takes {DEFAULT_KEY}"))])
async def test_no_other_error_of_a_provider_has_the_key_in_it(agent, server, monkeypatch, where,
                                                              error):
    def fail(*args, **kwargs):
        raise error
    use(agent, server, OPENAI, base_url=None)
    monkeypatch.setattr(pydantic_ai_model, where, fail)
    with pytest.raises(TurnStopped) as stopped:
        await run(agent, server)
    everything = "".join(p.read_text() for p in agent.folder.rglob("*") if p.is_file())
    assert DEFAULT_KEY not in everything + "".join(traceback.format_exception(stopped.value))


@pytest.mark.parametrize("model, variables", [
    ("google:m", ("GOOGLE_API_KEY", "GEMINI_API_KEY")), ("huggingface:m", ("HF_TOKEN",)),
    ("heroku:m", ("HEROKU_INFERENCE_KEY",)), ("bedrock:m", ("AWS_BEARER_TOKEN_BEDROCK",)),
    ("vercel:m", ("VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN")),
    ("gateway/openai:m", ("PYDANTIC_AI_GATEWAY_API_KEY", "PAIG_API_KEY"))])
def test_every_key_a_provider_may_be_given_is_taken_out(monkeypatch, model, variables):
    for at, variable in enumerate(variables):
        monkeypatch.setenv(variable, OWN_KEY + "-more" * at)
    keys = pydantic_ai_model._keys(pydantic_ai_model.Settings(), model)
    assert len(keys) == len(variables)
    says = pydantic_ai_model._without(keys, ValueError(f"bad: {', '.join(keys)}."))
    assert says == f"bad: {', '.join(['[the key]'] * len(keys))}."


async def test_a_server_without_a_key_is_quoted_as_it_is(agent, server):
    use(agent, server, OPENAI)
    with pytest.raises(TurnStopped, match="the unused field"):
        await run(agent, server, problem(422, "the unused field"))


def strict(body):
    """A server that reads the calls of the conversation, as some do."""
    for message in body["messages"]:
        for made in message.get("tool_calls") or []:
            read = json.loads(made["function"]["arguments"], parse_constant=lambda name: None)
            if not isinstance(read, dict) or None in read.values():
                return problem(400, "a call's arguments are not a JSON object")


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("written, finish", [
    ('{"text": "a long fi', "length"), ("[1, 2]", None), ('{"text": NaN}', None), ("", None)])
async def test_a_call_that_was_written_by_half_does_not_end_the_session(agent, server, written,
                                                                       finish, edited):
    if edited:  # sent as text and calls, not in the provider's own form
        agent.plugin("shorten", lambda r: r.view(shorten_first))
        agent.restart()
    good = ("c1", "shout", '{"text": "a"}')
    server.reads = strict
    first = openai("Long story.", good, ("c1", "shout", written), finish=finish)
    for answers in ([first, openai("done")], [openai("two")], [openai("three")]):
        assert (await run(agent, server, *answers)).output == answers[-1][1][
            "choices"][0]["message"]["content"]
    [calls] = [m["tool_calls"] for m in json.loads(server.seen[-1][1])["messages"]
               if m.get("tool_calls")]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"text": "a"}, {"INVALID_JSON": written} if written else {}]


def shorten_first(view):
    return [{"id": e.id} | ({"text": "(short)"} if e.text == "Long story." else {})
            for e in view.entries]


# ── replies it did not get itself, or that were edited ───────────────────────

def as_sent(*messages):
    return pydantic_ai_model._messages(ModelRequest(
        model=OPENAI, system="s", tools=(), messages=messages))


async def test_a_reply_of_another_plugin_is_sent_as_text_and_calls():
    [asked, answered, result] = as_sent(
        Message(role="user", text="go"),
        Message(role="assistant", text="Yes.", calls=(ToolCall(id="c1", name="shout", args={"text": "a"}),),
                raw={"what": "ever"}, raw_kind="other/1"),
        Message(role="tool", text="A", call_id="c1", tool="shout"))
    assert [p.part_kind for p in answered.parts] == ["text", "tool-call"]
    assert asked.instructions == result.instructions == "s"
    assert result.parts[0].tool_call_id == "c1"


def thinks(text, call_id, signature):
    return anthropic({"type": "thinking", "thinking": "Hm.", "signature": signature},
                     {"type": "text", "text": text},
                     {"type": "tool_use", "id": call_id, "name": "shout", "input": {"text": "a"}},
                     stop="tool_use")


def shorten(view):
    """The first reply, as soon as there is another one."""
    old, new = "Long story.", {"text": "(short)"}
    late = any(e.text == "Yes." for e in view.entries)
    return [{"id": e.id} | (new if late and e.text == old else {}) for e in view.entries]


async def test_an_edited_reply_goes_among_others_that_are_as_the_provider_gave_them(agent, server):
    """What the edit took out is not sent in any form. The provider's own form of
    the replies around it stays, with its signature."""
    use(agent, server, ANTHROPIC)
    agent.plugin("shorten", lambda r: r.view(shorten))
    agent.restart()
    await run(agent, server, thinks("Long story.", "c1", "Zmlyc3Q="),
              thinks("Yes.", "c2", "c2Vjb25k"), anthropic({"type": "text", "text": "done"}))
    sent = json.loads(server.seen[-1][1])["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert [b["type"] for b in sent[1]["content"]] == ["text", "tool_use"]
    assert sent[1]["content"][0]["text"] == "(short)" and sent[1]["content"][1]["id"] == "c1"
    assert [b["type"] for b in sent[3]["content"]] == ["thinking", "text", "tool_use"]
    assert "c2Vjb25k" in server.seen[-1][1]
    assert "Long story." not in server.seen[-1][1] and "Zmlyc3Q=" not in server.seen[-1][1]


async def test_a_provider_that_wants_the_signature_back_gets_the_old_reply(agent, server):
    """An edit of the very last reply can cost the signed reasoning that a provider
    wants to see again while a call is open. It refuses, and the edit is undone."""
    use(agent, server, ANTHROPIC)
    agent.plugin("shorten", lambda r: r.view(shorten_first))
    agent.restart()
    result = await run(
        agent, server, thinks("Long story.", "c1", "Zmlyc3Q="),
        problem(400, "messages.1.content.0.type: Expected `thinking`, but found `text`"),
        anthropic({"type": "text", "text": "done"}))
    assert result.output == "done"
    assert "Zmlyc3Q=" not in server.seen[1][1] and "Zmlyc3Q=" in server.seen[2][1]
    assert "the edit was undone" in server.seen[2][1]
