"""The loop. What it decides itself is a limit or a record; the rest is asked
of the plugins.

    until the model replies without a call and no hook sends it back:
        limits, then the model
        each call: hooks, gate, run, hooks
        the hooks on the step, then the view
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from collections.abc import Awaitable, Callable, Container
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from miragen.harness.gateway import ToolGateway, TurnLog
from miragen.harness.native import calls, view
from miragen.harness.native.api import (
    ContextFull, Event, InputReceived, ModelError, ModelReply, ModelRequest, RequestRejected, StepCall,
    StepFinished, ToolCall, ToolFinished, ToolSpec, ToolStarting, TurnFinished, TurnFinishing,
    Unavailable, View, cut_middle,
)
from miragen.harness.native.hooks import (
    EVENTS, Hooks, NoAnswer, Notes, Outcome, States, call_plugin, fault, plugin_dir,
)
from miragen.harness.native.log import TURN, Log, Stopped
from miragen.harness.native.parts import Parts
from miragen.harness.native.usage import usage_of
from miragen.harness.procs import uncancelled
from miragen.harness.timing import TurnTimer
from miragen.models import AgentProfile, CallUsage, RunUsage, ToolCallRecord, budget_tokens

logger = logging.getLogger("miragen.native")

# Ceilings of the core. A plugin's setting can be lower, never higher.
RESULT_MAX_CHARS = 100_000  # of a result, for the model
NOTES_MAX_CHARS = 20_000  # of all notes on one thing together
MAX_SENT_BACK = 8  # times in a row the hooks may refuse the end
MAX_UNUSABLE = 3  # empty or cut-off replies in a row
RETRY_S = (2.0, 8.0, 30.0, 60.0)  # waits before asking an unavailable provider again
VIEW_TIMEOUT_S = 5.0
ENDING_S = 15.0  # for all hooks after the turn has ended

Done = tuple[bool, str, Notes]  # a call: whether it went well, what the model reads, notes


@dataclass(frozen=True)
class Limits:
    turn_s: float
    steps: int | None = None
    tokens: int | None = None
    metered: bool = False  # there is a budget, for the run or for the day
    calls: int = 64  # run in one reply
    approval_s: float = 3600  # of waiting for people in a turn that its clock leaves out
    log_bytes: int = 64_000_000  # of the session's log


class Turn:
    """One message, worked on until it is answered or stopped."""

    def __init__(self, *, profile: AgentProfile, parts: Parts, system: str, log: Log,
                 gateway: ToolGateway, served: TurnLog, limits: Limits, instance: str,
                 timer: TurnTimer, effort: str | None = None,
                 on_answer: Callable[[], None] = lambda: None):
        self.profile, self.parts, self.system, self.log = profile, parts, system, log
        self.gateway, self.served, self.limits = gateway, served, limits
        self.instance, self.model, self.timer = instance, parts.facts.model, timer
        self.effort, self.on_answer = effort or parts.effort, on_answer
        self.states = States(log, (served.secret_env or {}).values())
        self.hooks = Hooks(parts.hooks, self.states)
        self.started = time.monotonic()
        self.step = 0
        self.usage: list[CallUsage] = []
        self.tools: tuple[ToolSpec, ...] = ()
        self.conversation = view.Conversation()
        self.task = 0  # the entry this turn answers
        self.last_text = ""
        self.begun = False  # its line is in the log

    async def run(self, prompt: str, context: str | None,
                  mirarun: dict[str, str] | None = None) -> str:
        """The answer. Raises Stopped, or what cancelled it, once every open
        call is closed and the plugins have heard how it ended. `on_answer`: there
        is an answer now, and only the ending is left."""
        reason = "error"
        try:
            text = await self._in_time(self._work(prompt, context, mirarun))
            reason = "answer"
            self.on_answer()
            return text
        except Stopped as exc:
            reason = exc.reason
            raise
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        finally:
            await uncancelled(self._end(reason))

    # ── the loop ─────────────────────────────────────────────────────────
    async def _work(self, prompt: str, context: str | None,
                    mirarun: dict[str, str] | None) -> str:
        await self._open(prompt, context, mirarun)
        sent_back = unusable = 0
        while True:
            self._check_limits()
            reply = await self._ask_model()
            if reply.calls:
                sent_back = unusable = 0
                await self._run_step(reply)
            elif reply.finish == "cut_off" or not reply.text.strip():
                unusable += 1
                cut = reply.finish == "cut_off"
                if unusable == MAX_UNUSABLE:
                    raise Stopped("cut_off" if cut else "no_answer", f"{unusable} replies in a "
                                  "row were empty or cut off at the output limit")
                self._note("harness", "Your reply was cut off at the output limit. Go on in "
                           "smaller steps." if cut else
                           "Your reply was empty. Go on with the task, or answer.")
            elif (why := await self._refused_end(reply.text, sent_back)) is not None:
                sent_back += 1
                if sent_back == MAX_SENT_BACK:
                    raise Stopped("not_accepted", f"the answer was sent back {sent_back} times in "
                                                  f"a row, last by '{why[0]}': {why[1]}")
                self._note(*why)
            else:
                return reply.text

    def _check_limits(self) -> None:
        if self.limits.steps is not None and self.step >= self.limits.steps:
            raise Stopped("max_steps", f"reached spec.max_steps ({self.limits.steps})")
        if self.limits.tokens is not None and self.spent() >= self.limits.tokens:
            raise Stopped("budget", f"spent {self.spent():,} of {self.limits.tokens:,} tokens "
                                    "(limits.tokens_per_run)")
        if self.log.size >= self.limits.log_bytes:
            raise Stopped("log_full", f"the session's log has reached {self.log.size:,} bytes. "
                                      "Rotate the session to start a new conversation")

    async def _open(self, prompt: str, context: str | None,
                    mirarun: dict[str, str] | None) -> None:
        self._check_limits()
        busy = {h.plugin.name for h in self.parts.hooks if h.kind != "observe"} | {
            t.plugin.name for t in self.parts.tools.values()}
        for found in self.parts.plugins:
            self.states.prepare(found.plugin, observes=found.plugin.name not in busy)
        await self._catch_up()
        before = self.log.setup or {}
        setup = {"system": self.system, "plugins": self.parts.described(),
                 "tools": await calls.list_tools(self.gateway, before.get("tools", []))}
        if any(before.get(key) != value for key, value in setup.items()):
            self.log.append("setup", **setup)
        self.tools = tuple(ToolSpec(**t) for t in setup["tools"])
        self.log.append("turn", run_id=self.served.run_id, text=prompt, mirarun=mirarun or None)
        self.begun = True
        out = await self.ask_hooks(InputReceived, text=prompt, context=context)
        self._notes(out.notes)
        self.task = self.log.entry("user", prompt)
        await self._edit_view()

    async def _ask_model(self) -> ModelReply:
        assert self.parts.model is not None
        self.step += 1
        waits, fitted = iter(RETRY_S), False
        while True:
            request = ModelRequest(
                model=self.model, system=self.system, tools=self.tools,
                messages=self.conversation.of(self.log), effort=self.effort)
            try:
                with self.timer.span("model_request", step=self.step):
                    reply = await call_plugin(self.parts.model, request, timeout_s=None)
                if not isinstance(reply, ModelReply):
                    raise ModelError(f"the model part returned a {type(reply).__name__}")
                reply = calls.sound(reply)
                break
            except Unavailable as exc:
                if (wait := next(waits, None)) is None:
                    raise Stopped("model_error", f"the provider stayed unavailable: {exc}") from exc
                await asyncio.sleep(wait)
            except ContextFull as exc:
                if fitted or not await self._edit_view(must_fit=True):
                    raise Stopped("context_full", "the conversation no longer fits the model's "
                                  "window. Rotate the session to start a new one, or use a model "
                                  f"with a larger window: {exc}") from exc
                fitted = True
            except RequestRejected as exc:
                if (accepted := self.log.before_edit) is None:
                    raise Stopped("model_error", f"the provider refused the request: {exc}") from exc
                self.log.append("view", ids=accepted, by="undo")
                self._note("harness", "The provider refused the conversation as last edited, so "
                                      f"the edit was undone: {str(exc)[:500]}")
            except ModelError as exc:
                raise Stopped("model_error", f"the model request failed: {exc}") from exc
            except Exception as exc:
                raise Stopped("model_error", f"the model request failed: {fault(exc)}") from None
        spent = self.spent()
        if reply.usage is not None:
            self.usage.append(reply.usage)
        self.last_text = reply.text or self.last_text
        said_something = reply.finish != "refused" and (reply.calls or reply.text.strip())
        try:
            entry = self.log.entry(
                "assistant", reply.text, calls=reply.calls, raw=reply.raw, raw_kind=reply.raw_kind,
                finish=reply.finish, joins=None if said_something else False,
                usage=reply.usage and reply.usage.model_dump(mode="json", exclude_none=True))
        except (TypeError, ValueError):
            raise Stopped("model_error", "the model part returned what is not JSON") from None
        if reply.finish == "refused":
            raise Stopped("refused", f"the model declined: {reply.text[:500] or 'no reason given'}")
        if self.limits.metered and self.spent() == spent:
            raise Stopped("no_usage", "the model part did not say what its reply cost, and without "
                                      "that the budget in `limits` cannot be kept")
        return replace(reply, calls=self.log.entries[entry].calls)  # with ids of their own

    async def _run_step(self, reply: ModelReply) -> None:
        done = []
        for at, call in enumerate(reply.calls):
            if reply.finish == "cut_off" and call is reply.calls[-1]:
                ok, text, notes = self._not_asked(call, "the reply was cut off at the output limit "
                                                        "while this call was written")
            elif at >= self.limits.calls:
                ok, text, notes = self._not_asked(call, "too many calls in one reply; the first "
                                                        f"{self.limits.calls} were taken")
            else:
                ok, text, notes = await self.perform(call)
            self._notes(notes)
            done.append(StepCall(id=call.id, tool=call.name, args=call.args or {}, ok=ok, text=text))
        out = await self.ask_hooks(StepFinished, calls=tuple(done), **self._meter())
        self._notes(out.notes)
        if out.failed:
            raise Stopped("hook_failed", f"hook '{out.by}' failed, so the turn was stopped")
        if out.stop is not None:
            raise Stopped(out.stop, f"stopped by '{out.by}': {out.stop}")
        await self._edit_view()

    async def _refused_end(self, text: str, sent_back: int) -> tuple[str, str] | None:
        out = await self.ask_hooks(TurnFinishing, text=text, sent_back=sent_back)
        if out.failed:
            raise Stopped("hook_failed", f"hook '{out.by}' failed, so the answer was not accepted")
        return None if out.deny is None else (out.by, out.deny)

    # ── one call ─────────────────────────────────────────────────────────
    async def perform(self, call: ToolCall) -> Done:
        """One call: hooks, gate, run, hooks. Everything the agent can do goes
        through here. The end of the turn closes a call that it cuts off."""
        if call.args is None:
            return self._not_asked(call, "its arguments are not a JSON object, or are nested "
                                         "too deep")
        if call.name not in {t.name for t in self.tools}:
            return self._not_asked(call, "there is no such tool")
        try:
            args = calls.as_read(self.gateway, call.name, call.args)
        except ValueError as exc:
            return self._not_asked(call, f"its arguments do not fit: {str(exc)[:2000]}")
        self.log.append("asked", id=call.id, tool=call.name, args=args)
        try:
            before = await self.ask_hooks(ToolStarting, call_id=call.id, tool=call.name, args=args)
        except BaseException:  # cancelled, or the log cannot be written
            self.record(call.name, args, "not_run")
            raise
        why, args = "", before.event.args
        if before.failed:
            why = f"hook '{before.by}' failed, and it has to agree"
        elif before.deny is not None:
            why = f"refused by '{before.by}': {before.deny}"
        elif before.changed_by:
            try:
                args = calls.as_read(self.gateway, call.name, args)
            except ValueError as exc:
                why = (f"its arguments, as changed by '{before.changed_by[-1]}', do not fit: "
                       f"{str(exc)[:2000]}")
        if why:
            self.record(call.name, args, "not_run")
            return await self._ended(call, args, "denied", f"Not run: {why}.")
        serving = calls.ServedCall(self, call.id, call.name, args)
        if before.changed_by:
            serving.notes.append((before.changed_by[-1], "The arguments of this call were changed "
                                  f"to {json.dumps(args, ensure_ascii=False)[:2000]}"))
        recorded = len(self.served.calls)
        try:
            outcome, text = await calls.through_gateway(serving)
        finally:
            # The gateway records the calls it knows the end of, and some of the others.
            if len(self.served.calls) == recorded:
                self.record(call.name, args, "unknown" if serving.started else "not_run")
        ok, seen, notes = await self._ended(call, args, outcome, text, self.served.calls[-1])
        return ok, seen, [*serving.notes, *notes]

    async def _ended(self, call: ToolCall, args: dict[str, Any], outcome: str, text: str,
                     record: ToolCallRecord | None = None, **how: Any) -> Done:
        """Tell the hooks how a call ended, and log its result as they leave it."""
        line = self.log.append("ended", id=call.id, tool=call.name, outcome=outcome)
        name = f"{self.log.stem}-{line:05d}"
        # A word of the result is on the run record, but not if a hook may have removed it.
        status = record and record.result_status
        if record is not None:
            record.result_status = None
        out = await self.ask_hooks(
            ToolFinished, call_id=call.id, tool=call.name, args=args, outcome=outcome, text=text,
            file=f"../files/{name}.txt", **how)
        seen, keep = out.event.text, out.keep
        if record is not None and seen == text:
            record.result_status = status
        if not out.failed and out.changed_by and out.discard_by is None and keep != text:
            self.log.save(f"{name}.original.txt", text)
        if keep is None and len(seen) > RESULT_MAX_CHARS:
            keep = seen
        whole = keep is None or self.log.save(f"{name}.txt", keep)
        seen = cut_middle(seen, RESULT_MAX_CHARS, f"{'All' if whole else 'Only the start'} of it "
                                                  f"is in ../files/{name}.txt")
        if self.profile.timezone:
            seen = f"[{datetime.now(ZoneInfo(self.profile.timezone)):%Y-%m-%d %H:%M %Z}]\n{seen}"
        self._result(call, seen, ok=outcome == "ok")
        return outcome == "ok", seen, out.notes

    def _not_asked(self, call: ToolCall, why: str) -> Done:
        """A call that no hook hears of: there is nothing they could judge."""
        self.record(call.name, call.args or {}, "not_run")
        text = f"Not run: {why}."
        self._result(call, text)
        return False, text, []

    def _result(self, call: ToolCall, text: str, ok: bool = False) -> None:
        self.log.entry("tool", text, call_id=call.id, tool=call.name, ok=ok)

    def record(self, tool: str, args: dict[str, Any], outcome: Any) -> None:
        """A call that the gateway did not record, on the run record."""
        self.served.calls.append(ToolCallRecord(
            tool_name=tool, args=json.dumps(args, default=str)[:2000], ok=False, outcome=outcome))

    # ── endings ──────────────────────────────────────────────────────────
    async def _catch_up(self) -> None:
        """What the turn before left undone: calls without a result, and hooks
        that have not heard how something ended. Each hears it at least once."""
        await self._close_open()
        if self.log.running:  # its process died
            spent = usage_of([CallUsage(**u) for u in self.log.usage])
            await self._finish("interrupted", self.log.last_text, budget_tokens(spent, self.model),
                               run_id=self.log.run_id, heard=self.log.heard.get(TURN, ()))
        for line, owed in sorted(self.log.owed.items()):
            event = self._event(EVENTS[owed.event], **owed.about)
            self._notes(await self.hooks.tell_late(event, line, owed.hooks))
        self.states.new_turn()

    async def _end(self, reason: str) -> None:
        if not self.begun:
            return  # the next turn does what this one could not
        until = time.monotonic() + ENDING_S
        try:
            await self._close_open(until)
            await self._finish(reason, self.last_text, self.spent(), until=until)
        except Exception as exc:  # as above
            logger.warning("ending a turn (%s): %s", reason,
                           exc if isinstance(exc, Stopped) else fault(exc))

    async def _finish(self, reason: str, text: str, spent: int, **how: Any) -> None:
        await self.ask_hooks(TurnFinished, reason=reason, text=text, spent_tokens=spent, **how)
        self.log.append("end", reason=reason, spent_tokens=spent)

    async def _close_open(self, until: float | None = None) -> None:
        """Give every call without a result one, after a stop or a crash."""
        for call_id in list(self.log.open):
            self._notes(await self._close_call(call_id, until))
        entries = [self.log.entries[i] for i in self.log.view]
        answered = {e.call_id for e in entries if e.role == "tool"}
        for call in next((e.calls for e in reversed(entries) if e.role == "assistant"), ()):
            if call.id not in answered:
                self._result(call, "Not run: the turn ended first.")

    async def _close_call(self, call_id: str, until: float | None = None) -> Notes:
        """End a call that was cut off. Nothing is run again."""
        at = self.log.open[call_id]
        call = ToolCall(id=call_id, name=at["tool"], args=at["args"])
        if at["k"] == "ended":  # not all its hooks have been told
            text = f"This call ended ({at['outcome']}), but its result is lost."
            out = await self.ask_hooks(
                ToolFinished, call_id=call_id, tool=call.name, args=at["args"],
                outcome=at["outcome"], text=text, file="", run_id=at["run_id"], until=until,
                heard=self.log.heard.get(call_id, ()))
            self._result(call, text)
            return out.notes
        outcome, text = ("cancelled", "Not run: it was called off before it was allowed.") if (
            at["k"] == "asked") else ("unknown", "This call was called off while it ran. Whether it "
                                      "took effect is not known. Look before you repeat it.")
        _, _, notes = await self._ended(call, at["args"], outcome, text, run_id=at["run_id"],
                                        until=until)
        return notes

    async def _in_time(self, work: Awaitable[str]) -> str:
        """`work`, for at most the turn's time. Waiting for a person is not
        part of it, so the clock is looked at again when it seems to be over."""
        loop, timer = asyncio.get_running_loop(), None

        def look() -> None:
            nonlocal timer
            if (left := self.limits.turn_s - self.elapsed()) <= 0:
                limit.reschedule(loop.time())
            else:
                timer = loop.call_later(max(left, 0.05), look)
        try:
            async with asyncio.timeout(None) as limit:
                look()
                return await work
        except TimeoutError as exc:
            if not limit.expired():
                raise
            raise Stopped("turn_timeout", f"the turn took longer than {self.limits.turn_s:g} s") from exc
        finally:
            if timer is not None:
                timer.cancel()

    def elapsed(self) -> float:
        """Seconds this turn has worked: without the time somebody was asked for an
        approval, as long as the profile lets them take, and all of it within a limit."""
        now, waited, until = time.monotonic(), 0.0, self.started
        for wait in sorted(self.served.approval_waits, key=lambda w: w["start"]):
            end = min(wait.get("end", now), wait["start"] + self.profile.approval_timeout_s)
            waited += max(0.0, end - max(wait["start"], until))
            until = max(until, end)
        return now - self.started - min(waited, self.limits.approval_s)

    # ── around it ────────────────────────────────────────────────────────
    async def ask_hooks(self, kind: type[Event], *, until: float | None = None,
                        heard: Container[str] = (), **fields: Any) -> Outcome:
        return await self.hooks.ask(self._event(kind, **fields), until=until, heard=heard)

    def _event(self, kind: type[Event], **fields: Any) -> Event:
        return kind(**{"instance": self.instance, "run_id": self.served.run_id, "step": self.step,
                       "dir": self.log.folder, **fields})

    async def _edit_view(self, must_fit: bool = False) -> bool:
        """Let the view plugins change what the next request holds."""
        changed = False
        for _, name, fn in self.parts.views:
            if f"{name} view" in self.hooks.hung:
                continue
            seen = View(entries=tuple(copy.deepcopy(self.log.entries[i]) for i in self.log.view),
                        task=self.task,
                        context_tokens=self._context_tokens(), must_fit=must_fit,
                        window_tokens=self.parts.facts.window_tokens, dir=plugin_dir(self.log, name))
            try:
                items = await call_plugin(fn, seen, timeout_s=VIEW_TIMEOUT_S)
                if items is not None:
                    changed |= view.apply_edit(self.log, items, task=self.task, by=name)
            except Stopped:
                raise
            except Exception as exc:
                self.log.append("failed", plugin=name, part="view", error=(
                    str(exc) if isinstance(exc, view.BadEdit) else fault(exc)))
                if isinstance(exc, view.BadEdit):
                    self._note(name, "The edit of the conversation was refused and nothing was "
                                     f"changed: {exc}.")
                elif isinstance(exc, NoAnswer):
                    self.hooks.hung.add(f"{name} view")
        return changed

    def _context_tokens(self) -> int:
        """The size of the next request: the last one's, and a guess at what
        has joined since (4 characters a token)."""
        since = 0
        for entry_id in reversed(self.log.view):
            if (entry := self.log.entries[entry_id]).role == "assistant":
                break
            since += len(entry.text)
        return self.log.context_tokens + since // 4

    def _note(self, source: str, text: str) -> None:
        self.log.entry("note", text, source=source)

    def _notes(self, notes: Notes) -> None:
        room = NOTES_MAX_CHARS
        for at, (source, text) in enumerate(notes):
            if not room:
                self._note("harness", f"{len(notes) - at} more notes were too long to be shown.")
                break
            self._note(source, cut_middle(text, room, "The rest is not kept"))
            room = max(0, room - len(text))

    def run_usage(self) -> RunUsage | None:
        return usage_of(self.usage)

    def spent(self) -> int:
        return budget_tokens(self.run_usage(), self.model)

    def _meter(self) -> dict[str, Any]:
        usage = self.run_usage()
        return {"context_tokens": self._context_tokens(),
                "window_tokens": self.parts.facts.window_tokens,
                "input_tokens": (usage.input_tokens or 0) if usage else 0,
                "cached_tokens": (usage.cached_input_tokens or 0) if usage else 0,
                "spent_tokens": self.spent(), "budget_tokens": self.limits.tokens,
                "elapsed_s": self.elapsed(), "limit_s": self.limits.turn_s}
