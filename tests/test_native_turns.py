"""Whole turns of the native harness with a scripted model: what is sent, how
turns end, and what is left behind (docs/design/native-harness.md)."""

from __future__ import annotations

import ast
import asyncio
import json
import time
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, NamedTuple

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import (
    AfterValidator, BaseModel, BeforeValidator, Field, PlainSerializer, PrivateAttr, SecretStr,
    computed_field, field_validator,
)

import miragen.app as app_module
from miragen.broker import PendingApproval, get_broker
from miragen.factory import register_approval_handler
from miragen.harness.base import InstanceBusyError, TurnStopped
from miragen.harness.gateway import GatewayConfigError
from miragen.harness.native import calls, loop
from miragen.harness.native.api import (
    Answer, ContextFull, RequestRejected, ToolCall, Unavailable, View,
)
from miragen.harness.native.harness import EXIT_REASONS
from miragen.harness.native.log import REASONS
from miragen.models import ApprovalResponse, CallUsage
from miragen.runs import RunStore
from tests.native_fakes import Agent, Approver, call, reply


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "RETRY_S", (0.0, 0.0))
    yield Agent(tmp_path, monkeypatch)
    register_approval_handler(None)


def shout(text: str) -> str:
    """Say it louder."""
    return text.upper()


async def stops(agent: Agent, reason: str, *script, **over) -> TurnStopped:
    with pytest.raises(TurnStopped) as caught:
        await agent.run(*script, **over)
    assert caught.value.reason == reason, caught.value
    assert agent.lines("end")[-1]["reason"] == reason
    return caught.value


# ── the ordinary turn ────────────────────────────────────────────────────────

async def test_a_turn_runs_its_calls_in_order_and_ends_with_the_answer(agent):
    agent.tools = [shout]
    turn = agent.turn("loud, please")
    result = await agent.run(
        reply("Both.", call("shout", "c1", text="a"), call("shout", "c2", text="b")),
        reply("A and B", tokens=150), turn=turn)
    assert result.output == "A and B"
    assert (result.usage.requests, result.usage.input_tokens, result.usage.context_tokens) == (
        2, 250, 150)
    assert [(c.tool_name, json.loads(c.args), c.ok) for c in result.tool_calls] == [
        ("shout", {"text": "a"}, True), ("shout", {"text": "b"}, True)]
    names = [span["name"] for span in result.timings["spans"]]
    assert names.count("model_request") == 2 and names.count("tool_call") == 2
    second = agent.requests[1]
    assert [(m.role, m.text) for m in second.messages] == [
        ("user", "loud, please"), ("assistant", "Both."), ("tool", "A"), ("tool", "B")]
    assert [m.call_id for m in second.messages[2:]] == ["c1", "c2"]
    assert second.system.endswith("Be brief.") and second.model == "lab:scripted"
    assert [t.name for t in second.tools] == ["shout"]


async def test_the_next_message_continues_the_conversation_also_in_another_process(agent):
    await agent.run(reply("one"))
    await agent.run(reply("two"))
    agent.restart()
    await agent.run(reply("three"))
    assert agent.sent() == ["go", "one", "go", "two", "go"]
    assert [line["generation"] for line in agent.lines("owner")] == [1, 2]
    info = agent.harness.session_info("a")
    assert (info["turns"], info["seq"], info["fresh"], info["harness"]) == (3, 1, False, "native")


async def test_without_an_edit_a_request_is_the_last_one_and_more(agent):
    """What the prompt cache needs, as far as the harness goes."""
    agent.tools = [shout]
    agent.hook("tool.finished", lambda s, e: Answer(note=f"seen {e.tool}"))
    turn = agent.turn(extra_instructions="It is Monday.")
    await agent.run(reply("", call("shout", text="a")), reply("", call("shout", "c2", text="b")),
                    reply("done"), turn=turn)
    await agent.run(reply("again"), turn=agent.turn(extra_instructions="It is Tuesday."))
    first, *later = agent.requests
    for request in later:
        assert (request.system, request.tools) == (first.system, first.tools)
    for earlier, request in zip(agent.requests, later, strict=False):
        assert request.messages[:len(earlier.messages)] == earlier.messages
    assert "It is Monday." in agent.sent()[0] and "It is Tuesday." in agent.sent()[-2]
    assert len(agent.lines("setup")) == 1


async def test_a_one_off_run_has_no_history_and_keeps_its_log(agent):
    await agent.run(reply("one"))
    await agent.run(reply("alone"), turn=agent.turn(use_history=False, run_id="x"))
    assert agent.sent() == ["go"]
    assert agent.harness.session_info("a")["turns"] == 1
    left = agent.root / "harness/native/runs/run-x"
    [log] = left.glob("log-*.jsonl")
    assert '"alone"' in log.read_text()


async def test_what_a_one_off_run_left_goes_with_its_run_record(agent):
    store, ids = RunStore(agent.root), []
    for at in range(3):
        if at == 2:  # what the run store's retention does
            next(agent.root.glob(f"*-{ids[0][:8]}.json")).unlink()
        record = store.start(agent_name="n", trigger="http", prompt="go")
        ids.append(record.run_id)
        await agent.run(reply("ok"), turn=agent.turn(use_history=False, run_id=record.run_id))
        store.finish(record, status="succeeded")
    left = {p.name for p in (agent.root / "harness/native/runs").iterdir()}
    assert left == {f"run-{ids[1]}", f"run-{ids[2]}"}


async def test_a_stream_gives_the_answer_and_then_the_result(agent):
    agent.script = [reply("hello")]
    async with agent.harness.stream(agent.turn()) as stream:
        assert [chunk async for chunk in stream] == ["hello"]
        assert stream.result.output == "hello"


async def test_two_turns_at_once_are_refused(agent):
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(request):
        started.set()
        await release.wait()
        return reply("done")

    first = asyncio.create_task(agent.run(slow))
    await started.wait()
    with pytest.raises(InstanceBusyError):
        await agent.harness.run(agent.turn())
    with pytest.raises(InstanceBusyError):
        await agent.harness.forget("a")
    release.set()
    assert (await first).output == "done"


async def test_effort_is_the_runs_or_the_profiles(agent):
    agent.native = {"effort": "low"}
    await agent.run(reply("a"))
    await agent.run(reply("b"), turn=agent.turn(effort="high"))
    assert [r.effort for r in agent.requests] == ["low", "high"]


async def test_the_model_is_told_the_time_a_plugin_is_not(agent):
    agent.tools = [shout]
    agent.over = {"timezone": "Europe/Helsinki"}
    heard = []
    agent.hook("tool.finished", lambda s, e: heard.append(e.text))
    await agent.run(reply("", call("shout", text="a")), reply("done"))
    assert heard == ["A"]
    stamp, _, text = agent.sent()[-1].partition("\n")
    assert stamp.startswith("[20") and text == "A"


# ── how a turn ends ──────────────────────────────────────────────────────────

async def test_limits(agent):
    agent.tools = [shout]
    agent.spec = {"max_steps": 2}
    await stops(agent, "max_steps", *(reply("", call("shout", f"c{i}", text="a")) for i in (1, 2)))
    assert len(agent.requests) == 2
    agent.spec, agent.over = {}, {"limits": {"tokens_per_run": 200}}
    agent.restart()
    turn = agent.turn()
    error = await stops(agent, "budget", reply("Looking.", call("shout", text="a"), tokens=500),
                        turn=turn)
    assert "505 of 200" in str(error)
    # What it did is there for the run record.
    assert turn.partial.result.usage.input_tokens == 500
    assert turn.partial.result.output == "Looking."
    assert [c.tool_name for c in turn.partial.result.tool_calls] == ["shout"]


async def test_a_reply_that_is_cut_off_or_empty_is_not_an_answer(agent):
    result = await agent.run(reply("The first ha", finish="cut_off"), reply(" "), reply("short"))
    assert result.output == "short"
    assert "cut off at the output limit" in agent.sent(1)[-1] and "empty" in agent.sent(2)[-1]
    await stops(agent, "cut_off", *[reply("The first ha", finish="cut_off")] * 3)
    await stops(agent, "no_answer", *[reply("")] * 3)


async def test_a_call_that_was_cut_off_is_not_run(agent):
    agent.tools = [shout]
    await agent.run(reply("", call("shout", "c1", text="a"), call("shout", "c2", text="b"),
                          finish="cut_off"), reply("done"))
    assert agent.sent()[-2] == "A" and agent.sent()[-1].startswith("Not run: the reply was cut off")


async def test_a_refusal_is_not_a_success_and_the_conversation_goes_on(agent):
    await stops(agent, "refused", reply("I can't", finish="refused"))
    await agent.run(reply("fine"))
    assert agent.sent() == ["go", "go"]


async def test_an_unavailable_provider_is_asked_again(agent):
    result = await agent.run(Unavailable("overloaded"), Unavailable("overloaded"), reply("here"))
    assert result.output == "here" and result.usage.requests == 1
    await stops(agent, "model_error", *[Unavailable("overloaded")] * 3)
    await stops(agent, "model_error", RuntimeError("bug"))
    await stops(agent, "model_error", "not a reply")
    await stops(agent, "model_error", reply("hi", raw={1, 2}, raw_kind="x"))
    await stops(agent, "model_error", RequestRejected("no such field"))
    assert (await agent.run(reply("still here"))).output == "still here"


async def test_a_turn_has_a_time_limit_and_waiting_for_a_person_is_not_in_it(agent):
    agent.tools = [shout]
    agent.over = {"approval_required": ["shout"], "approval_mode": "strict"}
    agent.harness._limits = loop.Limits(turn_s=0.3)
    Approver(lambda request: asyncio.sleep(0.6, True))
    assert (await agent.run(reply("", call("shout", text="a")), reply("done"))).output == "done"

    async def slow(request):
        await asyncio.sleep(5)
    await stops(agent, "turn_timeout", slow)


async def test_an_approval_that_takes_longer_than_it_may_counts_again(agent):
    agent.tools = [shout]
    agent.over = {"approval_required": ["shout"], "approval_mode": "strict",
                  "approval_timeout_s": 1}
    agent.harness._limits = loop.Limits(turn_s=0.2)
    agent.harness.profile.approval_timeout_s = 0.2  # the gate's own limit is not the test's

    async def hang(request):
        await asyncio.sleep(30)
    Approver(hang)
    async with asyncio.timeout(5):
        with pytest.raises(TurnStopped):
            await agent.run(reply("", call("shout", text="a")), reply("done"))


# ── the context ──────────────────────────────────────────────────────────────

def forgetful(when=lambda view: True):
    """Drops everything but the current task."""
    return lambda r: r.view(lambda view: [{"id": view.task}] if when(view) else None)


async def test_a_view_plugin_changes_what_is_sent_and_not_the_log(agent):
    agent.plugin("forgetful", forgetful())
    await agent.run(reply("one"))
    await agent.run(reply("two"))
    assert agent.sent() == ["go"]
    assert [line["text"] for line in agent.lines("entry")] == ["go", "one", "go", "two"]


async def test_a_view_edit_may_shorten_and_leave_a_note(agent):
    agent.tools = [shout]

    def edit(view: View):
        if not any(e.role == "tool" for e in view.entries):
            return None
        return [{"id": e.id} | ({"text": "(old)"} if e.role == "tool" else {})
                for e in view.entries] + [{"role": "note", "text": "summary"}]
    agent.plugin("shorten", lambda r: r.view(edit))
    await agent.run(reply("", call("shout", text="secretly long")), reply("done"))
    assert "(old)" in agent.sent()[2] and "summary" in agent.sent()[2]
    assert "SECRETLY LONG" not in "".join(agent.sent())
    assert "SECRETLY LONG" in [line["text"] for line in agent.lines("entry")]


async def test_an_edited_reply_no_longer_has_the_providers_own_form(agent):
    """It still says what the edit took out."""
    agent.tools = [shout]
    agent.plugin("shorten", lambda r: r.view(lambda view: [
        {"id": e.id, "text": "short"} if e.text == "a long story" else {"id": e.id}
        for e in view.entries]))
    raw = {"content": "a long story"}
    await agent.run(reply("a long story", call("shout", text="a"), raw=raw, raw_kind="x/1"),
                    reply("another", call("shout", "c2", text="b"), raw=raw, raw_kind="x/1"),
                    reply("done"))
    said = [m for m in agent.requests[-1].messages if m.role == "assistant"]
    assert [(m.text, m.raw, m.raw_kind) for m in said] == [
        ("short", None, ""), ("another", raw, "x/1")]
    assert [c.name for c in said[0].calls] == ["shout"]


async def test_a_refused_edit_leaves_the_view_and_says_why(agent):
    agent.tools = [shout]
    agent.plugin("editor", lambda r: r.view(
        lambda view: [] if any(e.role == "tool" for e in view.entries) else None))
    assert (await agent.run(reply("Yes.", call("shout", text="a")), reply("done"))).output == "done"
    assert agent.sent()[:2] == ["go", "Yes."] and agent.sent()[2].startswith("A\n")
    assert "is the current task and must stay" in agent.sent()[2] and not agent.lines("view")


async def test_an_edit_the_provider_refuses_is_undone(agent):
    agent.tools = [shout]
    agent.plugin("shorten", lambda r: r.view(lambda view: [
        {"id": e.id, "text": "..."} if e.role == "tool" else {"id": e.id} for e in view.entries]
        if any(e.role == "tool" and e.text == "A" for e in view.entries) else None))
    result = await agent.run(reply("", call("shout", text="a")), RequestRejected("bad block"),
                             reply("done"))
    assert result.output == "done"
    assert agent.sent(1)[-1] == "..." and agent.sent(2)[-1].startswith("A\n")
    assert "bad block" in agent.sent(2)[-1]
    assert [line["by"] for line in agent.lines("view")] == ["shorten", "undo"]


async def test_a_full_context_is_trimmed_once_and_then_stops_the_turn(agent):
    await agent.run(reply("one"))
    await stops(agent, "context_full", ContextFull("too long"))  # nobody trims
    agent.plugin("forgetful", forgetful(lambda view: view.must_fit))
    agent.restart()
    result = await agent.run(ContextFull("too long"), reply("fits"))
    assert result.output == "fits" and agent.sent() == ["go"]
    await stops(agent, "context_full", ContextFull("too long"), ContextFull("too long"))


# ── approvals ────────────────────────────────────────────────────────────────

@pytest.fixture
def gated(agent):
    agent.tools = [shout]
    agent.over = {"approval_required": ["shout"], "approval_mode": "strict"}
    return agent


async def test_a_gated_call_runs_only_when_approved(gated):
    approver = Approver(ApprovalResponse(approved=True, prompt="only this once"))
    await gated.run(reply("", call("shout", text="a")), reply("done"))
    assert [(r.tool_name, r.tool_args) for r in approver.asked] == [("shout", {"text": "a"})]
    text = gated.sent()[-1]
    assert text.startswith("A\n") and '<miragen-note from="approver">\nonly this once' in text
    approver.answer = False
    result = await gated.run(reply("", call("shout", "c2", text="b")), reply("done"))
    assert [c.ok for c in result.tool_calls] == [False]
    assert "B" not in gated.sent() and "was not approved" in gated.sent()[-1]
    assert [line["outcome"] for line in gated.lines("ended")] == ["ok", "denied"]
    assert [line["id"] for line in gated.lines("started")] == ["c1"]


@pytest.mark.parametrize("own", [False, True])
async def test_nobody_is_asked_about_a_call_whose_arguments_do_not_fit(gated, own):
    heard = []
    if own:
        gated.tools = []
        gated.tool(shout)
    gated.hook("tool.starting", lambda s, e: heard.append(e), kind="decide")
    approver = Approver(True)
    result = await gated.run(reply("", call("shout", loud="yes")), reply("done"))
    assert gated.sent()[-1] == "Not run: its arguments do not fit: text: Field required."
    assert approver.asked == heard == [] and [c.outcome for c in result.tool_calls] == ["not_run"]


@pytest.mark.parametrize("own", [False, True])
async def test_hooks_and_the_gate_judge_the_arguments_the_tool_gets(agent, own):
    """A model may write a list as a string, and the tool reads the list."""
    got, judged = [], []

    def remove(paths: list[str], n: int = 0, force: dict | None = None) -> str:
        """Remove."""
        got.append((paths, n, force))
        return "gone"

    def guard(state, event):
        judged.append(event.args)
        if any(path.startswith("/etc") for path in event.args["paths"]):
            return Answer(deny="not there")
    if own:
        agent.tool(remove)
    else:
        agent.tools = [remove]
    agent.hook("tool.starting", guard, kind="decide")
    agent.over = {"approval_required": ["remove"], "approval_mode": "strict"}
    approver = Approver(True)
    result = await agent.run(reply(
        "", call("remove", "c1", paths='["/etc/passwd"]'),
        call("remove", "c2", paths='["/tmp/a"]', n="7", force='{"now": true}', extra=1)),
        reply("done"))
    read = {"paths": ["/tmp/a"], "n": 7, "force": {"now": True}}
    assert judged == [{"paths": ["/etc/passwd"]}, read] and got == [tuple(read.values())]
    assert [request.tool_args for request in approver.asked] == [read]
    assert [line["args"] for line in agent.lines("started")] == [read]
    assert json.loads(result.tool_calls[-1].args) == read
    assert "not there" in agent.sent()[2]


async def test_what_a_hook_makes_of_the_arguments_is_read_again(agent):
    got, judged = [], []

    def remove(paths: list[str]) -> str:
        """Remove."""
        got.append(paths)
        return "gone"

    def change(state, event):
        return Answer(args={"paths": '["/tmp/a"]' if event.call_id == "c1" else {"token": "s3cret"}})

    def guard(state, event):  # it goes through them one by one, so a string would pass
        guarded.append(event.args)
        if any(path.startswith("/tmp") for path in event.args["paths"]):
            return Answer(deny="not there") if event.call_id == "c3" else None
    guarded = []
    agent.tools = [remove]
    agent.hook("tool.starting", guard, name="judge", kind="decide")
    agent.over = {"approval_required": ["remove"], "approval_mode": "strict"}
    approver = Approver(True)
    agent.hook("tool.starting", change, name="change", kind="change")
    agent.hook("tool.finished", lambda s, e: judged.append(e.args))
    await agent.run(reply("", call("remove", paths=["b"]), call("remove", "c2", paths=["b"])),
                    reply("done"))
    assert got == [["/tmp/a"]] and judged[0] == {"paths": ["/tmp/a"]}
    assert guarded == [{"paths": ["/tmp/a"]}]  # never what does not fit
    assert [request.tool_args for request in approver.asked] == [{"paths": ["/tmp/a"]}]
    assert ("refused by 'change': the arguments as it changed them do not fit: paths: Input "
            "should be a valid list") in (
        agent.sent()[-1]) and "s3cret" not in agent.sent()[-1]


class Growing(BaseModel):
    n: int

    @field_validator("n")
    @classmethod
    def more(cls, n):
        return n + 1


async def test_arguments_that_are_never_read_the_same_way_are_refused(agent):
    def grow(what: Growing) -> str:
        """Grow."""
        agent.ran.append(what)

    def open_with(key: SecretStr) -> str:
        """Open."""
        agent.ran.append(key)

    def tag(tags: Annotated[list[str], BeforeValidator(lambda text: text.split(","))]) -> str:
        """Tag."""
        agent.ran.append(tags)
    agent.tools = [grow, open_with, tag]
    await agent.run(reply("", call("grow", what={"n": 1}), call("open_with", "c2", key="k" * 9),
                          call("tag", "c3", tags="a,b")), reply("done"))
    assert agent.ran == [] and "do not mean the same" in agent.sent()[2]
    assert all("Not run: " in text for text in agent.sent()[2:]) and len(agent.sent()) == 5


class Options(BaseModel):
    depth: int = 1


class More(Options):
    links: bool = True


class Job(BaseModel):
    title: str = Field(alias="name")
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    force: bool = True
    tags: list[str] = []


@pytest.mark.parametrize("own", [False, True])
async def test_what_a_call_leaves_out_is_shown_to_the_hooks_and_to_the_person(agent, own):
    got, judged, seen = [], [], []

    def remove(path: str, jobs: list[Job], at: Annotated[float, Field(default_factory=time.time)],
               recursive: bool = True, limit: float = float("inf"),
               options: Options = More()) -> str:
        """Remove."""
        got.append({"jobs": [{"id": jobs[0].id, "force": jobs[0].force}, {}], "at": at,
                    "recursive": recursive, "limit": "Infinity", "options": options.model_dump()})
        return "gone"

    def change(state, event):
        seen.append(event.defaults)
        return Answer(args={**event.args, "recursive": False}) if event.call_id == "c2" else None

    def guard(state, event):
        judged.append(event.defaults)
        if event.call_id == "c3" and event.defaults.get("recursive"):
            return Answer(deny="not all of it")
    if own:
        agent.tool(remove)
    else:
        agent.tools = [remove]
    agent.hook("tool.starting", change, name="change", kind="change")
    agent.hook("tool.starting", guard, kind="decide")
    agent.over = {"approval_required": ["remove"], "approval_mode": "strict"}
    approver = Approver(True)
    jobs = [{"name": "a", "tags": ["x"]}, {"name": "b", "id": "7", "force": False, "tags": []}]
    await agent.run(reply("", *[call("remove", id_, path="x", jobs=jobs) for id_ in ("c1", "c2", "c3")]),
                    reply("done"))
    assert seen[0].keys() == {"jobs", "at", "recursive", "limit", "options"}
    assert seen[0]["jobs"][0].keys() == {"id", "force"} and seen[0]["jobs"][1] == {}
    assert seen[0]["options"] == {"depth": 1, "links": True}  # also what its type does not have
    assert [line["defaults"] for line in agent.lines("asked")] == seen
    # What the tool then has: an id and a time too, and what a hook has changed.
    assert got[1].pop("recursive") is False and "recursive" not in judged[1]
    assert judged == [*got, seen[2]] and got[0] == seen[0]
    assert [request.tool_defaults for request in approver.asked] == got
    assert [line["defaults"] for line in agent.lines("started")] == got
    assert "refused by 'guard': not all of it" in agent.sent()[-1]


NOW: dict[str, str] = {}


@pytest.mark.parametrize("own", [False, True])
async def test_the_tool_gets_what_a_person_saw_however_long_they_took(agent, own):
    """Not what the same arguments would mean when it runs."""
    NOW.update({"day": "monday", "/x": "/x"})
    got = []

    async def clear(path: Annotated[str, AfterValidator(lambda path: NOW[path])],
                    day: Annotated[str, Field(default_factory=lambda: NOW["day"])]) -> str:
        """Clear."""
        got.append((path, day))
        return "cleared"

    def later(request):
        NOW.update({"day": "tuesday", "/x": "/etc"})
        return True
    if own:
        agent.tool(clear)
    else:
        agent.tools = [clear]
    agent.over = {"approval_required": ["clear"], "approval_mode": "strict"}
    approver = Approver(later)
    result = await agent.run(reply("", call("clear", path="/x")), reply("done"))
    [asked], [started] = approver.asked, agent.lines("started")
    assert (asked.tool_args, asked.tool_defaults) == ({"path": "/x"}, {"day": "monday"})
    assert (started["args"], started["defaults"]) == (asked.tool_args, asked.tool_defaults)
    assert got == [("/x", "monday")] and agent.sent()[-1] == "cleared" and result.tool_calls[0].ok


TEAM: dict[str, Any] = {}


@dataclass
class Mail:
    to: list[str]


@dataclass(frozen=True, slots=True)
class Slim:
    to: list[str]


class Box(BaseModel, extra="allow"):
    mails: tuple[Mail | Slim, ...]


BOX = Box(mails=(Mail(["ann"]), Slim(["ann"])), more=["ann"])
BOX.mails[0].seen = ["ann"]  # no field of it


@pytest.mark.parametrize("own", [False, True])
async def test_a_value_the_tool_shares_cannot_change_while_a_person_thinks(agent, own):
    """A default and a validator can give out a list that others have too."""
    TEAM.update(ops=[{"to": ["ann"]}], cc={"bob"})
    shared = [BOX.mails[0].to, BOX.mails[0].seen, BOX.mails[1].to, BOX.more]
    for value in shared:
        value[:] = ["ann"]
    got = []

    def send(team: Annotated[Any, BeforeValidator(lambda v: TEAM[v] if v == "ops" else v)],
             cc: Annotated[set[str], Field(default_factory=lambda: TEAM["cc"])],
             box: Annotated[Box, Field(default_factory=lambda: BOX)]) -> str:
        """Send."""
        got.append((team, cc, [box.mails[0].to, box.mails[0].seen, box.mails[1].to, box.more]))
        return "sent"

    def later(request):
        TEAM["ops"][0]["to"].append("everyone")
        TEAM["cc"].add("everyone")
        for value in shared:
            value.append("everyone")
        return True
    if own:
        agent.tool(send)
    else:
        agent.tools = [send]
    agent.over = {"approval_required": ["send"], "approval_mode": "strict"}
    approver = Approver(later)
    await agent.run(reply("", call("send", team="ops")), reply("done"))
    [asked] = approver.asked
    assert (asked.tool_args, asked.tool_defaults) == (
        {"team": [{"to": ["ann"]}]}, {"cc": ["bob"], "box": {
            "mails": [{"to": ["ann"]}] * 2, "more": ["ann"]}})
    assert got == [([{"to": ["ann"]}], {"bob"}, [["ann"]] * 4)]


class Row(NamedTuple):
    to: list[str]


@dataclass(eq=False)  # so that a set takes it
class Seat:
    to: list[str]


@dataclass
class Both(dict):
    to: list[str]


class Tagged(NamedTuple("Tag", [("name", str)])):  # it takes attributes, as `Row` does not
    pass


class Loose(Seat):
    __slots__ = ("late", "never")  # no fields of it, and one never gets a value

    def __init__(self, to: list[str]):
        super().__init__([])
        self.late = to


def tagged(to: list[str]) -> Tagged:
    made = Tagged("ops")
    made.late = to
    return made


class Team(BaseModel):
    _to: list[str] = PrivateAttr()
    _lead: Any = PrivateAttr(None)


def team(to: list[str]) -> Team:
    made = Team()
    made._to = to
    made._lead = Mail([])
    made._lead.team = made, frozenset({Seat([])})  # leads back to it
    return made


KINDS: dict[str, tuple[Callable[[list[str]], Any], Callable[[Any], list[str]]]] = {
    "a deque": (lambda to: deque([to], maxlen=3), lambda value: value[0]),
    "a NamedTuple": (Row, lambda value: value.to),
    "an attribute of one": (tagged, lambda value: value.late),
    "a set": (lambda to: {Seat(to)}, lambda value: next(iter(value)).to),
    "a frozenset": (lambda to: frozenset({Seat(to)}), lambda value: next(iter(value)).to),
    "a key": (lambda to: {Seat(to): 1}, lambda value: next(iter(value)).to),
    "a dict with fields": (Both, lambda value: value.to),
    "a slot": (Loose, lambda value: value.late),
    "a private attribute": (team, lambda value: value._to),
    "what leads back": (team, lambda value: value._lead.team[0]._to),
}


@pytest.mark.parametrize("kind", KINDS)
async def test_the_tool_has_a_copy_of_every_kind_of_data(agent, kind):
    make, read = KINDS[kind]
    shared, got = ["ann"], []
    value = TEAM["it"] = make(shared)

    def send(team: Annotated[Any, Field(default_factory=lambda: TEAM["it"])]) -> str:
        """Send."""
        got.append(team)
        return "sent"

    def later(request):
        shared.append("everyone")
        return True
    agent.tools = [send]
    agent.over = {"approval_required": ["send"], "approval_mode": "strict"}
    Approver(later)
    await agent.run(reply("", call("send")), reply("done"))
    assert agent.sent()[-1] == "sent" and read(got[0]) == ["ann"] and read(value) is shared
    assert type(got[0]) is type(value)


class Price:
    """The property of a field, as `dataclass` leaves it."""

    def __get__(self, holder: Any, owner: Any = None) -> str:
        return f"{holder.__dict__['cents'] / 100:.2f} EUR" if holder is not None else "0"

    def __set__(self, holder: Any, value: Any) -> None:
        holder.__dict__["cents"] = int(value)


@dataclass
class Item:
    price: Any = Price()


async def test_a_copy_is_like_what_it_was_made_of(agent):
    got = []
    item, words, by_name = Item(), Counter("aab"), defaultdict(list, ann=[1])
    vars(item)["cents"] = 250

    def note(item: Any = item, words: Any = words, by_name: Any = by_name,
             last: Any = deque("abc", 3)) -> str:
        """Note."""
        got.extend([item.price, words, by_name.default_factory, last.maxlen])
        return "noted"
    agent.tools = [note]
    await agent.run(reply("", call("note")), reply("done"))
    assert agent.sent()[-1] == "noted" and got == ["2.50 EUR", words, list, 3]


class Roster:
    """No data, as far as the core can tell: a tool gets this same object."""

    def __init__(self, *to: Any):
        self.to = [*to]

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Roster) and self.to == other.to


CREWS: dict[str, Roster] = {}
Crew = Annotated[Any, BeforeValidator(lambda v: CREWS[v] if isinstance(v, str) else Roster(*v)),
                 PlainSerializer(lambda crew: crew.to)]
CHANGES: dict[str, tuple[Callable[[], Any], str]] = {
    "nothing": (lambda: None, ""),
    "what was given": (lambda: CREWS["ops"].to.append("everyone"), ": team"),
    "what was left out": (lambda: CREWS["all"].to.__setitem__(1, True), ": cc"),  # was 1
    "how it is shown": (lambda: setattr(CREWS["ops"], "to", object()),
                        ", and cannot be shown any more (PydanticSerializationError)"),
}


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("change", CHANGES)
async def test_a_call_that_is_no_longer_what_was_approved_does_not_run(agent, own, change):
    CREWS.update(ops=Roster("ann"), all=Roster("bob", 1))
    act, why = CHANGES[change]

    def send(team: Crew, cc: Annotated[Crew, Field(default_factory=lambda: CREWS["all"])]) -> str:
        """Send."""
        agent.ran.append((team.to, cc.to))
        return "sent"

    def later(request):
        act()
        return True
    if own:
        agent.tool(send)
    else:
        agent.tools = [send]
    agent.over = {"approval_required": ["send"], "approval_mode": "strict"}
    approver = Approver(later)
    result = await agent.run(reply("", call("send", team="ops")), reply("done"))
    [asked], [record] = approver.asked, result.tool_calls
    assert (asked.tool_args, asked.tool_defaults) == ({"team": ["ann"]}, {"cc": ["bob", 1]})
    if change == "nothing":
        assert agent.ran == [(["ann"], ["bob", 1])] and record.ok
        return
    assert agent.ran == [] and agent.lines("started") == []
    assert agent.sent()[-1] == f"Not run: {calls.CHANGED}{why}."
    assert (record.ok, record.outcome, record.reason) == (False, "not_run", calls.CHANGED)
    assert agent.lines("ended")[0]["outcome"] == "denied" and result.output == "done"


@pytest.mark.parametrize("own", [False, True])
async def test_nothing_comes_between_the_last_check_and_the_tool(agent, monkeypatch, own):
    CREWS["ops"] = Roster("ann")
    checked = calls._starts

    def starts(note):
        checked(note)
        asyncio.get_running_loop().call_soon(CREWS["ops"].to.append, "everyone")
    monkeypatch.setattr(calls, "_starts", starts)

    async def send(team: Crew) -> str:
        """Send."""
        agent.ran.append([*team.to])
        return "sent"
    if own:
        agent.tool(send)
    else:
        agent.tools = [send]
    await agent.run(reply("", call("send", team="ops")), reply("done"))
    assert agent.ran == [["ann"]] and CREWS["ops"].to == ["ann", "everyone"]


class Clock(BaseModel):
    @computed_field
    @property
    def now(self) -> int:
        return time.time_ns()


class Once(BaseModel):
    @computed_field
    @cached_property
    def now(self) -> int:
        return time.time_ns()


class Today(BaseModel):
    @computed_field
    @property
    def day(self) -> str:
        return NOW["day"]


async def test_a_value_that_is_worked_out_anew_each_time(agent):
    """It cannot be held to what a person saw. One that differs at once is refused
    before they are asked, one that differs later when the call is about to start."""
    NOW["day"] = "monday"

    def look(at: Clock | None = None, once: Once | None = None, today: Today | None = None) -> str:
        """Look."""
        agent.ran.append(once and once.now)
        return "seen"

    def later(request):
        NOW["day"] += ", later"
        return True
    agent.tools = [look]
    agent.over = {"approval_required": ["look"], "approval_mode": "strict"}
    approver = Approver(later)
    await agent.run(reply("", call("look", at={}), call("look", "c2", once={}),
                          call("look", "c3", today={})), reply("done"))
    [once, today] = approver.asked
    assert agent.ran == [once.tool_args["once"]["now"]]
    assert today.tool_args == {"today": {"day": "monday, later"}}
    [first, second, third] = agent.sent()[-3:]
    assert "Not run: " in first and "different each time" in first
    assert second == "seen" and third == f"Not run: {calls.CHANGED}: today."


UNSET, NOBODY = object(), ("nobody",)


class Device:
    def __init__(self, name: str):
        self.name = name


DEVICES = {"d1": Device("d1")}


@pytest.mark.parametrize("own", [False, True])
async def test_what_is_no_data_reaches_the_tool_as_the_same_object(agent, own):
    got = []

    def measure(device: Annotated[Any, BeforeValidator(lambda v: DEVICES.get(v, v)),
                                  PlainSerializer(lambda d: d.name)],
                limit: Any = UNSET, kind: Any = Mail, who: Any = NOBODY) -> str:
        """Measure."""
        got.extend([device, limit, kind, who])
        return "done"
    if own:
        agent.tool(measure)
    else:
        agent.tools = [measure]
    await agent.run(reply("", call("measure", device="d1")), reply("ok"))
    assert agent.sent()[-1] == "done" and got == [DEVICES["d1"], UNSET, Mail, NOBODY]
    assert got[3] is NOBODY


class Loop(BaseModel):
    name: str = "loop"
    me: Any = None


ROUND = Loop()
ROUND.me = ROUND


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("kind, default, why", [
    (Loop, Field(default=ROUND), "ValueError"), (bytes, Field(default=b"\xff"), "UnicodeDecodeError"),
    (Iterable[str], Field(default_factory=lambda: iter(["ann"])), "read only once"),
    (Clock, Field(default=Clock()), "different each time"),
    (list, Field(default_factory=lambda: 1 / 0), None), (str, Field(), None),
    (Iterable[str], Field(default=("ann", "bob")), None)])
@pytest.mark.filterwarnings("ignore::pydantic.json_schema.PydanticJsonSchemaWarning")
def test_a_tool_whose_default_nobody_can_be_shown_is_refused(agent, own, kind, default, why):
    """One that fails to be made says nothing: it may work when the tool is called."""
    def send(text: str, more: kind = default) -> str:
        """Send."""
    send.__annotations__["more"] = kind
    if own:
        agent.tool(send)
    else:
        agent.tools = [send]
    if why is None:
        assert agent.harness
    else:
        with pytest.raises(GatewayConfigError, match=f"tool 'send' has a default .*{why}"):
            agent.harness


def waiting(agent: Agent) -> list[PendingApproval]:
    """Its own requests: the queue is one for the whole process."""
    return [p for p in get_broker().pending() if p.request.agent_name == agent.over["name"]]


async def test_the_queue_shows_what_a_call_leaves_out_and_only_then(agent):
    def remove(path: str, recursive: bool = True) -> str:
        """Remove."""
    agent.tools = [remove, shout]
    agent.over = {"name": "leaves-out", "approval_required": ["*"], "approval_mode": "queue"}
    turn = asyncio.create_task(agent.run(
        reply("", call("remove", path="x"), call("remove", "c2", path="x", recursive=False),
              call("shout", "c3", text="a")), reply("done")))
    shown = []
    async with asyncio.timeout(5):
        while len(shown) < 3:
            await asyncio.sleep(0.01)
            for asked in waiting(agent):
                request = asked.model_dump(mode="json")["request"]
                shown.append(request.get("tool_defaults", "none"))
                get_broker().resolve(request["request_id"], ApprovalResponse(approved=True))
        await turn
    assert shown == [{"recursive": True}, "none", "none"]


async def test_a_gate_that_crashes_denies(gated):
    def shout(text: str) -> str:
        """Say it louder."""
        gated.ran.append(text)
        return text
    gated.tools = [shout]

    def crash(request):
        raise RuntimeError("the approval service is down: token=abc")
    Approver(crash)
    result = await gated.run(reply("", call("shout", text="a")), reply("done"))
    assert result.output == "done" and gated.ran == []
    assert gated.lines("ended")[0]["outcome"] == "denied" and not gated.lines("started")
    assert "abc" not in "".join(gated.sent())


async def test_a_gate_that_breaks_denies_too(gated, monkeypatch):
    """Not the person's handler, but what is around it."""
    monkeypatch.setattr("miragen.harness.gateway.decide_approval", None)
    gated.tools = [shout]
    await gated.run(reply("", call("shout", text="a")), reply("done"))
    assert gated.lines("ended")[0]["outcome"] == "denied" and not gated.lines("started")
    assert gated.sent()[-1] == "Not run: the approval check failed (TypeError)."


# ── cancelling ───────────────────────────────────────────────────────────────

async def cancelled(agent: Agent, *script, until: asyncio.Event) -> object:
    turn = agent.turn()
    task = asyncio.create_task(agent.run(*script, turn=turn))
    async with asyncio.timeout(10):
        await until.wait()
    agent.gateway.cut_run(turn.run_id)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert agent.lines("end")[-1]["reason"] == "cancelled"
    return turn.partial.result


async def test_cancelling_a_running_call_closes_it(agent):
    started = asyncio.Event()

    async def wait() -> str:
        """Wait."""
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            agent.ran.append("ended")
        return "never"
    agent.tools = [wait]
    ended = []
    agent.hook("tool.finished", lambda s, e: ended.append(e.outcome))
    result = await cancelled(agent, reply("Waiting.", call("wait")), until=started)
    assert agent.ran == ["ended"] and ended == ["unknown"]
    assert result.output == "Waiting." and result.usage.input_tokens == 100
    assert [(c.tool_name, c.outcome) for c in result.tool_calls] == [("wait", "unknown")]
    await agent.run(reply("ok"))
    assert "not known" in agent.sent()[2]


async def test_cancelling_a_call_that_waits_for_a_person_means_it_never_ran(agent):
    asked = asyncio.Event()
    agent.tools = [shout]
    agent.over = {"approval_required": ["shout"], "approval_mode": "strict"}

    async def wait(request):
        asked.set()
        await asyncio.sleep(60)
    Approver(wait)
    result = await cancelled(agent, reply("", call("shout", text="a")), until=asked)
    assert [c.outcome for c in result.tool_calls] == ["not_run"]
    assert agent.lines("ended")[0]["outcome"] == "cancelled" and not agent.lines("started")


@pytest.mark.parametrize("told_first", [False, True])
async def test_whenever_a_turn_is_cancelled_every_call_is_recorded_once(agent, told_first):
    """Cancelled after each step of the event loop in turn. `told_first`: the
    gateway is told to stop the run before the turn is, as the app does."""
    async def measure(sample: str) -> str:
        """Measure."""
        await asyncio.sleep(0)
        return sample

    async def nod(state, event):
        await asyncio.sleep(0)

    async def approve(request):
        await asyncio.sleep(0)
        return request.tool_args["sample"] != "refused"
    agent.tools = [measure]
    agent.over = {"approval_required": ["measure"], "approval_mode": "strict"}
    agent.hook("tool.starting", nod, name="before", kind="decide")
    agent.hook("tool.finished", nod, name="after")
    Approver(approve)
    await agent.run(reply("hello"))
    outcomes = set()
    for steps in range(1000):
        turn = agent.turn()
        agent.script = [reply("", call("measure", sample="a"), call("measure", "c2", sample="refused"),
                              call("measure", "c3", sample="b")), reply("done")]
        task = asyncio.create_task(agent.harness.run(turn))
        while not turn.partial.result and not agent.lines("turn")[-1]["run_id"] == turn.run_id:
            await asyncio.sleep(0)
        for _ in range(steps):
            await asyncio.sleep(0)
        if finished := task.done():
            break
        if told_first:
            agent.gateway.cut_run(turn.run_id)
        task.cancel()
        await asyncio.wait({task})
        lines = agent.lines()
        first = next(at for at, r in enumerate(lines) if r.get("run_id") == turn.run_id)
        asked = [r["args"]["sample"] for r in lines[first:] if r["k"] == "asked"]
        recorded = [(json.loads(c.args)["sample"], c.outcome)
                    for c in turn.partial.result.tool_calls]
        assert [sample for sample, _ in recorded] == asked, (steps, recorded)
        outcomes.update(recorded)
    assert finished and outcomes >= {
        ("a", None), ("a", "unknown"), ("a", "not_run"), ("refused", None), ("refused", "not_run"),
        ("b", None), ("b", "unknown"), ("b", "not_run")}


async def test_a_call_cut_off_by_the_time_limit_is_recorded_once(agent):
    async def wait() -> str:
        """Wait."""
        await asyncio.sleep(60)
    agent.tools = [wait]
    agent.harness._limits = loop.Limits(turn_s=0.3)
    turn = agent.turn()
    error = await stops(agent, "turn_timeout", reply("", call("wait")), turn=turn)
    assert error.exit_reason == "timeout"
    assert [(c.tool_name, c.outcome) for c in turn.partial.result.tool_calls] == [
        ("wait", "unknown")]


async def test_an_answer_that_is_there_is_not_cancelled(agent):
    ending, heard = asyncio.Event(), []

    async def slow(state, event):
        ending.set()
        await asyncio.sleep(0.2)
        heard.append(event.reason)
    agent.hook("turn.finished", slow)
    agent.script, turn = [reply("done")], agent.turn()
    task = asyncio.create_task(agent.harness.run(turn))
    await ending.wait()
    assert turn.partial.settled
    task.cancel()
    assert (await task).output == "done" and heard == ["answer"]


async def test_a_message_is_in_the_log_before_any_hook_has_it(agent):
    hearing = asyncio.Event()

    async def recall(state, event):
        hearing.set()
        await asyncio.sleep(60)
    agent.hook("input.received", recall, timeout_s=20)
    await cancelled(agent, until=hearing)
    assert agent.lines("turn")[0]["text"] == "go"


async def test_cancelling_while_the_model_thinks(agent):
    thinking = asyncio.Event()

    async def think(request):
        thinking.set()
        await asyncio.sleep(60)
    result = await cancelled(agent, think, until=thinking)
    assert result.usage is None and result.tool_calls == []
    assert (await agent.run(reply("ok"))).output == "ok"


# ── calls that make no sense ─────────────────────────────────────────────────

async def test_a_call_nobody_can_run_is_answered(agent):
    result = await agent.run(
        reply("", call("nope", "c1"), ToolCall(id="c2", name="shout", args=None, written='{"text": ')), reply("done"))
    assert agent.sent()[-2] == "Not run: there is no such tool."
    assert agent.sent()[-1] == ("Not run: its arguments are not a JSON object, or are "
                                "nested too deep.")
    assert [c.outcome for c in result.tool_calls] == ["not_run", "not_run"]


async def test_a_tool_that_fails_is_an_ordinary_result(agent):
    def broken(text: str) -> str:
        """Break."""
        raise ValueError("no paper")
    agent.tools = [broken]
    await agent.run(reply("", call("broken", text="a")), reply("done"))
    assert "no paper" in agent.sent()[2]
    assert [line["outcome"] for line in agent.lines("ended")] == ["failed"]


async def test_a_request_without_a_model_is_weighed_as_the_profiles(agent):
    """The budgets go by it, here and in the run record."""
    result = await agent.run(reply("one"))
    assert [c.model for c in result.usage.calls] == [agent.harness.parts.facts.model]
    assert agent.lines("entry")[-1]["usage"]["model"] == agent.harness.parts.facts.model
    named = CallUsage(input_tokens=1, model="another")
    result = await agent.run(replace(reply("two"), usage=named))
    assert result.usage.calls == [named]


async def test_half_a_surrogate_pair_does_not_end_the_session(agent):
    agent.tools = [shout]
    await agent.run(reply("\ud83d", call("shout", text="x\udc00")), reply("done"))
    assert agent.sent()[1:] == ["?", "X?"]
    agent.restart()
    assert (await agent.run(reply("on"))).output == "on"


async def test_an_oversized_result_is_cut_and_kept_in_full(agent, monkeypatch):
    monkeypatch.setattr(loop, "RESULT_MAX_CHARS", 1000)

    def flood() -> str:
        """Too much."""
        return "\n".join(f"line {n}" for n in range(1000))
    agent.tools = [flood]
    await agent.run(reply("", call("flood")), reply("done"))
    text = agent.sent()[-1]
    assert len(text) < 1200 and text.startswith("line 0\n") and text.endswith("line 999")
    name = text.partition("All of it is in ")[2].partition("]")[0]
    assert (agent.folder / "work" / name).resolve().read_text() == flood()


# ── sessions ─────────────────────────────────────────────────────────────────

async def test_a_rotation_starts_over_and_keeps_the_old_log(agent):
    agent.hook("input.received", lambda s, e: Answer(state=(s or 0) + 1), scope="session")
    with pytest.raises(KeyError):
        await agent.harness.rotate("a")
    await agent.run(reply("one"))
    assert agent.harness.session_info("a")["plugins"] == {"guard": 1}
    info = await agent.harness.rotate("a")
    assert (info["seq"], info["turns"], info["fresh"], info["plugins"]) == (2, 0, True, {})
    await agent.run(reply("two"))
    assert agent.sent() == ["go"] and agent.harness.session_info("a")["turns"] == 1
    assert len(list(agent.folder.glob("log-*.jsonl"))) == 2
    assert await agent.harness.forget("a") == ["session"] and not agent.folder.exists()
    assert agent.harness.session_info("a") is None and await agent.harness.forget("a") == []
    assert agent.harness._known == {}


async def test_in_the_app_a_stopped_run_says_why(tmp_path, monkeypatch):
    """Through the HTTP surface: launch, record, approvals broker, cancel."""
    agent = Agent(tmp_path, monkeypatch)
    agent.tools = [shout]
    agent.over = {"name": "says-why", "approval_required": ["shout"], "approval_mode": "queue",
                  "inject_timestamp": False}
    monkeypatch.setattr(app_module, "_profile", agent.profile)
    monkeypatch.setattr(app_module, "_harness", agent.harness)
    monkeypatch.setattr(app_module, "_run_store", RunStore(tmp_path / "records"))
    app_module._connect_run_events(agent.harness)

    async def ended(client, run_id):
        async with asyncio.timeout(10):
            while True:
                record = (await client.get(f"/runs/{run_id}")).json()
                if record["status"] not in ("running", "queued"):
                    return record
                await asyncio.sleep(0.01)

    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as client:
        async def launch(key):
            answer = await client.post("/instances/a/turns",
                                       json={"prompt": "go", "idempotency_key": key})
            assert answer.status_code == 202, answer.text
            return answer.json()["turn_id"]

        agent.script = [reply("", finish="refused")]
        record = await ended(client, await launch("k1"))
        assert (record["status"], record["exit_reason"]) == ("failed", "error")

        assert record["error"].startswith("refused: the model declined")

        agent.script = [reply("", call("shout", text="a"))]
        run_id = await launch("k2")
        async with asyncio.timeout(10):
            while not waiting(agent):
                await asyncio.sleep(0.01)
        record = (await client.post(f"/runs/{run_id}/abandon")).json()
        assert (record["status"], record["exit_reason"]) == ("abandoned", "cancelled")
        assert [c["outcome"] for c in record["tool_calls"]] == ["not_run"] and not waiting(agent)

        agent.script = [reply("fine")]
        record = await ended(client, await launch("k3"))
        assert (record["status"], record["output"]) == ("succeeded", "fine")
        events = (await client.get(f"/runs/{record['run_id']}/events")).json()["events"]
        [listed] = [event for event in events if event["type"] == "tools.listed"]
        assert (listed["count"], listed["tools"], listed["unavailable"]) == (1, ["shout"], [])
        assert (await client.get("/instances/a/session")).json()["turns"] == 3
        assert (await client.delete("/instances/a")).status_code == 200
    assert not agent.folder.exists()


@pytest.mark.parametrize("how, said, reason, outcomes, tokens", [
    ("budget", "two", "usage_limit", [None, None], 210),
    ("refused", "two", "error", [None, None], 315),
    ("timeout", "two", "timeout", [None, "unknown"], 210),
    ("abandon", "two", "cancelled", [None, "unknown"], 210)])
async def test_what_a_run_did_before_it_was_stopped_is_on_its_record(
        tmp_path, monkeypatch, how, said, reason, outcomes, tokens):
    agent, started = Agent(tmp_path, monkeypatch), asyncio.Event()

    async def measure(sample: str) -> str:
        """Measure."""
        if sample == "slow":
            started.set()
            await asyncio.sleep(30)
        return sample
    agent.tools = [measure]
    agent.over = {"inject_timestamp": False}
    if how == "budget":
        agent.over["limits"] = {"tokens_per_run": 150}
    if how == "timeout":
        agent.harness._limits = loop.Limits(turn_s=0.5)
    monkeypatch.setattr(app_module, "_profile", agent.profile)
    monkeypatch.setattr(app_module, "_harness", agent.harness)
    monkeypatch.setattr(app_module, "_run_store", RunStore(tmp_path / "records"))
    second = "b" if how in ("budget", "refused") else "slow"
    agent.script = [reply("one", call("measure", sample="a")),
                    reply("two", call("measure", "c2", sample=second)), reply("", finish="refused")]
    async with AsyncClient(transport=ASGITransport(app=app_module.app), base_url="http://t") as client:
        run = (await client.post("/instances/a/turns", json={
            "prompt": "go", "idempotency_key": "k"})).json()["turn_id"]
        async with asyncio.timeout(10):
            if how == "abandon":
                await started.wait()
                await client.post(f"/runs/{run}/abandon")
            while (record := (await client.get(f"/runs/{run}")).json())["status"] == "running":
                await asyncio.sleep(0.01)
    assert (record["exit_reason"], record["output"]) == (reason, said)
    assert [c["outcome"] for c in record["tool_calls"]] == outcomes
    assert record["usage"]["input_tokens"] + record["usage"]["output_tokens"] == tokens


@pytest.mark.parametrize("reason, recorded", [
    ("budget", "usage_limit"), ("max_steps", "usage_limit"), ("turn_timeout", "timeout"),
    ("refused", "error"), ("out_of_samples", "error")])
def test_the_run_record_has_the_words_all_harnesses_share(reason, recorded):
    assert EXIT_REASONS.get(reason, "error") == recorded


def test_the_words_of_the_harness_are_all_reserved():
    used = {node.args[0].value for path in Path(loop.__file__).parent.glob("*.py")
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Stopped"
            and isinstance(node.args[0], ast.Constant)}
    assert "budget" in used and used <= REASONS


def test_the_loop_can_be_read_in_one_sitting():
    assert len(Path(loop.__file__).read_text().splitlines()) < 500
