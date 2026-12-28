"""The default harness: miragen's own PydanticAI loop.

Behaviour is exactly what the app tier did inline before the harness seam:
the startup agent is reused unless the turn carries ephemeral credentials or
a memory packet (both are baked into capabilities/instructions at build
time, so those turns get a per-run agent); history is PydanticAI message JSON
persisted by the app tier's history store.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from typing import Any

from pydantic_ai import Agent, UnexpectedModelBehavior, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.usage import RunUsage as PaiUsage

from miragen.approval import ApprovalFailed, awaiting_approval
from miragen.harness.base import (
    EXIT_USAGE_LIMIT, PYDANTIC_AI, HarnessResult, HarnessTurn, LoadHistory, SaveHistory, cuttable,
)
from miragen.harness.threads import TOOL_THREADS, tracked_threads
from miragen.harness.timing import APPROVAL, MODEL, TOOL, TurnTimer, current_timer
from miragen.runs import approval_failures, extract_partial_details, extract_run_details

logger = logging.getLogger(__name__)

# (secret_env, extra_instructions) -> (agent, limits)
BuildRunAgent = Callable[[dict | None, str | None], tuple[Any, Any]]


# Fewer spans than a CLI harness keeps: these come on top of the per-request
# `usage.calls`, and a record has to stay small enough to be pushed to a hub.
SPANS_KEPT = 200


@dataclass
class _Progress:
    """How far a turn has come, for one that ends without a result."""

    # PydanticAI's own counter, which it fills in as it goes. It includes a
    # response that broke the token limit, which never joins the messages.
    usage: PaiUsage = field(default_factory=PaiUsage)
    # Response streams opened, the last of them, and the counter from before it:
    # a streamed response is counted only once it is complete.
    opened: int = 0
    response: Any = None
    before: PaiUsage | None = None

    def result(self, messages: list, waiting: set[str]) -> HarnessResult:
        usage = self.usage
        if self.opened > sum(m.kind == "response" for m in messages):
            # The last one never joined the messages: it broke off, or broke
            # the token limit. What the provider reported of it still counts;
            # its tool calls were never handed out.
            usage = self.before + self.response.usage
            usage.requests = self.usage.requests
            response = self.response.get()
            messages = [*messages, replace(response, parts=[
                p for p in response.parts if p.part_kind != "tool-call"])]
        output, spent, calls = extract_partial_details(messages, waiting, usage)
        return HarnessResult(output=output, usage=spent, tool_calls=calls)


# The streaming turn whose response streams are noted as they open.
_streaming: ContextVar[_Progress | None] = ContextVar("streaming_turn", default=None)


class _NotingModel(WrapperModel):
    """Notes each response stream as it opens: the only trace of a response
    when the run ends before it is complete."""

    def __init__(self, wrapped: Any, progress: _Progress):
        super().__init__(wrapped)
        self._progress = progress

    @asynccontextmanager
    async def request_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        before = copy(self._progress.usage)
        async with self.wrapped.request_stream(*args, **kwargs) as response:
            self._progress.opened += 1
            self._progress.response, self._progress.before = response, before
            yield response


class TurnTimingCapability(AbstractCapability[Any]):
    """Times each model request and tool execution into the current turn's
    TurnTimer. Innermost, so an approval gate or any other hook around a tool
    call is not taken for the tool's own time. An agent built without it
    leaves the measurements unknown instead of 0. Notes the response streams
    of a streaming turn on the way (_NotingModel)."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")

    async def for_run(self, ctx: Any) -> "TurnTimingCapability":
        timer = current_timer.get()
        if timer is not None:
            timer.observe(MODEL, TOOL, APPROVAL)
        return self

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        timer = current_timer.get()
        if timer is None:
            return await handler(request_context)
        progress = _streaming.get()
        if progress is not None:
            request_context = replace(
                request_context, model=_NotingModel(request_context.model, progress))
        token = timer.begin("model_request", id=uuid.uuid4().hex[:12])
        try:
            response = await handler(request_context)
        except BaseException:
            timer.end(token, ok=False)
            raise
        timer.end(token, model=getattr(response, "model_name", None))
        return response

    async def wrap_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any,
                                handler: Any) -> Any:
        timer = current_timer.get()
        if timer is None:
            return await handler(args)
        # A model request made inside a tool (a sub-agent) is that tool's time.
        nested = current_timer.set(None)
        token = timer.begin("tool_call", tool=call.tool_name)
        ok = False
        try:
            result = await handler(args)
            ok = True
            return result
        finally:
            timer.end(token, ok=ok)
            current_timer.reset(nested)


def _timings(timer: TurnTimer, usage: Any) -> dict | None:
    """The turn's timings; measuring never fails a turn."""
    try:
        models = {call.model for call in (usage.calls if usage is not None else None) or []}
        timer.model = models.pop() if len(models) == 1 else None
        return timer.as_dict()
    except Exception:
        logger.debug("pydantic-ai harness: timings failed", exc_info=True)
        return None


def _carry_timings(exc: BaseException, timer: TurnTimer) -> None:
    """A failed turn's timings travel on its error, as the app tier expects."""
    with suppress(Exception):
        exc.timings = _timings(timer, None)  # type: ignore[attr-defined]


def _name_failed_approval(exc: BaseException) -> None:
    """A run that used up a tool's retries ends with an error that says only
    that. If its last try failed for want of an approval, say so as well."""
    cause: BaseException | None = exc
    while cause is not None and not isinstance(cause, ApprovalFailed):
        cause = cause.__cause__
    if cause is not None and isinstance(exc, UnexpectedModelBehavior):
        exc.message = f"{exc.message}. {cause}"


def _new_timer() -> TurnTimer:
    timer = TurnTimer(PYDANTIC_AI, spans_cap=SPANS_KEPT)
    timer.harness_revision = version("pydantic-ai-slim")
    return timer


class PydanticAIHarness:
    name = PYDANTIC_AI

    def __init__(self, agent: Any, limits: Any, *, build_run_agent: BuildRunAgent,
                 load_history: LoadHistory, save_history: SaveHistory):
        self.agent = agent
        self.limits = limits
        self._build_run_agent = build_run_agent
        self._load_history = load_history
        self._save_history = save_history

    def _agent_for(self, turn: HarnessTurn) -> tuple[Any, Any]:
        if turn.secret_env or turn.extra_instructions is not None:
            return self._build_run_agent(turn.secret_env, turn.extra_instructions)
        return self.agent, self.limits

    def _history(self, turn: HarnessTurn) -> list | None:
        if not turn.use_history:
            return None
        try:
            return self._load_history(turn.instance, turn.run_id) or None
        except Exception:
            logger.warning("Failed to load history, starting fresh")
            return None

    def _persist(self, turn: HarnessTurn, messages: list) -> None:
        if not turn.use_history:
            return
        try:
            self._save_history(turn.instance, messages, turn.run_id)
        except Exception:
            logger.warning("Failed to save history")

    @asynccontextmanager
    async def _keep_partial(self, turn: HarnessTurn, history: list | None):
        """If the turn fails or is cancelled, keep what it had done. A
        cancelled one doesn't end before a synchronous tool it started has: a
        thread cannot be interrupted, and the run is not over while one works.
        The history is left as it was before the turn: a tool call without a
        result in it would be refused by the model on the next one."""
        progress = _Progress()
        waiting: set[str] = set()
        token = awaiting_approval.set(waiting)
        try:
            with (tracked_threads() as threads, Agent.using_thread_executor(TOOL_THREADS),
                  capture_run_messages() as messages):
                try:
                    yield progress
                except (Exception, asyncio.CancelledError) as exc:
                    try:
                        turn.partial.result = progress.result(
                            messages[len(history or []):], waiting)
                    except Exception:  # never in place of what ended the turn
                        logger.warning("what the turn had done is unknown", exc_info=True)
                    if isinstance(exc, asyncio.CancelledError):
                        await threads.idle()
                    elif isinstance(exc, UsageLimitExceeded):
                        exc.exit_reason = EXIT_USAGE_LIMIT  # type: ignore[attr-defined]
                    raise
        finally:
            awaiting_approval.reset(token)

    async def run(self, turn: HarnessTurn) -> HarnessResult:
        return await cuttable(turn, self._run(turn))

    async def _run(self, turn: HarnessTurn) -> HarnessResult:
        timer = _new_timer()
        approval_failures.set({})
        token = current_timer.set(timer)
        try:
            agent, limits = self._agent_for(turn)
            history = self._history(turn)
            async with self._keep_partial(turn, history) as progress:
                result = await agent.run(turn.prompt, usage_limits=limits,
                                         message_history=history, usage=progress.usage)
            self._persist(turn, result.all_messages())
            usage, tool_calls = extract_run_details(result)
        except BaseException as exc:
            _carry_timings(exc, timer)
            _name_failed_approval(exc)
            raise
        finally:
            current_timer.reset(token)
        return HarnessResult(output=str(result.output), usage=usage, tool_calls=tool_calls,
                             timings=_timings(timer, usage))

    @asynccontextmanager
    async def stream(self, turn: HarnessTurn) -> AsyncIterator["_PydanticStream"]:
        timer = _new_timer()
        # The model requests and tool calls up to the final response start while
        # the stream opens. Cleared by setting, not resetting: a generator may
        # be closed from another context, where a reset raises.
        current_timer.set(timer)
        approval_failures.set({})
        try:
            agent, limits = self._agent_for(turn)
            history = self._history(turn)
            async with self._keep_partial(turn, history) as progress:
                _streaming.set(progress)
                async with agent.run_stream(turn.prompt, usage_limits=limits,
                                            message_history=history,
                                            usage=progress.usage) as stream:
                    current_timer.set(None)
                    yield _PydanticStream(self, turn, stream, timer)
        except BaseException as exc:
            _carry_timings(exc, timer)
            _name_failed_approval(exc)
            raise
        finally:
            current_timer.set(None)
            _streaming.set(None)

    async def aclose(self) -> None:
        return None


class _PydanticStream:
    def __init__(self, harness: PydanticAIHarness, turn: HarnessTurn, stream: Any,
                 timer: TurnTimer):
        self._timer = timer
        self._harness = harness
        self._turn = turn
        self._stream = stream
        self._chunks: list[str] = []
        self._result: HarnessResult | None = None

    async def __aiter__(self):
        async for chunk in self._stream.stream_text(delta=True):
            self._chunks.append(chunk)
            yield chunk
        # The final request's hook returns only once the stream is closed; its
        # response is complete now.
        self._timer.end_all("model_request")
        self._harness._persist(self._turn, self._stream.all_messages())
        try:
            usage, tool_calls = extract_run_details(self._stream)
        except Exception:
            usage, tool_calls = None, []
        self._result = HarnessResult(output="".join(self._chunks), usage=usage,
                                     tool_calls=tool_calls,
                                     timings=_timings(self._timer, usage))
        self._turn.partial.settled = True

    @property
    def partial_output(self) -> str:
        return "".join(self._chunks)

    @property
    def result(self) -> HarnessResult:
        if self._result is None:
            raise RuntimeError("stream not finished")
        return self._result
