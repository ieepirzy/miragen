"""Run a checked graph.

Order. Nodes that may change something run alone, in the order written (moved
only as far as `needs` demand); read-only nodes run next to each other but
never across such a node. So a graph does exactly what the same calls would
do one at a time in that order, only sooner, and what a call sees does not
depend on which other call happened to finish first.

Authority. Every call goes through the host's dispatcher with its final
arguments, at the time it runs. The engine retries nothing, guesses nothing
ahead, and reads anything but a clear `ok` as "did not succeed".
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, get_args

from graph_exec import filters, refs
from graph_exec.limits import DEFAULT, Limits
from graph_exec.protocol import Dispatcher, Left, ResultStatus, ToolCall, ToolResult
from graph_exec.spec import ITEM, Graph, Node

Status = Literal["ok", "failed", "denied", "timeout", "unknown", "cancelled", "skipped"]
# Statuses `when: failed` reacts to. A denial is not among them: "no" is an
# answer, not a fault to work around.
_WENT_WRONG = ("failed", "timeout", "unknown")


@dataclass
class CallRun:
    """One tool call of a node."""

    index: int | None
    args: dict[str, Any]
    args_digest: str
    label: str = ""  # which item, or which arguments the references became
    status: Status = "skipped"
    reason: str = "not run"
    # What became of the call itself, whatever a filter or a time limit made
    # of the node: "cancelled" is "it never ran", "unknown" "cut off while it
    # ran". These are the words of the host's own record.
    outcome: ResultStatus = "cancelled"
    text: str = ""  # after the filters
    data: Any = None
    output_chars: int = 0  # as the tool returned it
    cut: bool = False  # it was over output_chars
    missing: bool = False  # it should have a value (`data`) and has none
    started: float | None = None
    ended: float | None = None


@dataclass
class NodeRun:
    node: Node
    status: Status | None = None  # None: not over yet
    reason: str = ""
    calls: list[CallRun] = field(default_factory=list)
    left_out: int = 0  # items past max_each
    started: float | None = None
    ended: float | None = None
    claimed: int = 0  # calls it has announced and not started

    @property
    def text(self) -> str:
        return "\n".join(call.text for call in self.calls if call.text)


class _Stop(Exception):
    """This node cannot go on: (status, reason)."""

    def __init__(self, status: Status, reason: str) -> None:
        super().__init__(reason)
        self.status: Status = status
        self.reason = reason


def args_digest(tool: str, args: dict[str, Any]) -> str:
    canonical = json.dumps([tool, args], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def one_line(text: str, most: int = 200) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= most else flat[:most - 1] + "…"


class GraphRun:
    """One run of one graph. `run()` returns when every node is over; after
    `cancel()` too, soon. If its task is cancelled it stops its calls, waits
    for them, and raises; what had finished is still in `nodes`."""

    def __init__(self, graph: Graph, dispatcher: Dispatcher, limits: Limits = DEFAULT, *,
                 graph_id: str | None = None, left: Callable[[], Left] | None = None) -> None:
        """`left`: what the host can still give, asked whenever it matters."""
        self.graph = graph
        self.limits = limits
        self.graph_id = graph_id or uuid.uuid4().hex
        self.nodes = [NodeRun(node) for node in graph.nodes]
        self.began = self.over = 0.0
        self._dispatcher = dispatcher
        self._by_id = {run.node.id: run for run in self.nodes}
        self._slots = asyncio.Semaphore(limits.max_parallel)
        self._running: dict[asyncio.Task[None], NodeRun] = {}
        self._stopping: dict[asyncio.Task[None], tuple[Status, str, float]] = {}
        self._host_left = left or Left
        self._halted: str | None = None  # why nothing more starts
        # Resolved when `_halted` changed: the loop looks again.
        self._news: asyncio.Future[None] | None = None

    # ── from outside ─────────────────────────────────────────────────────
    def cancel(self, reason: str = "cancelled") -> None:
        """Stop: cancel what runs, start nothing more, and let `run()` return
        with what there is."""
        self._halted = self._halted or reason
        self._stop_running("cancelled", reason)
        self._wake()

    async def run(self) -> GraphRun:
        self.began = time.monotonic()
        try:
            while True:
                self._check_clocks()
                self._start_ready()
                if not self._running:
                    return self
                self._news = asyncio.get_running_loop().create_future()
                await asyncio.wait({self._news, *self._running}, timeout=self._next_deadline(),
                                   return_when=asyncio.FIRST_COMPLETED)
                self._collect()
        except BaseException:
            self.cancel("the caller went away")
            await self._drain()
            raise
        finally:
            for run in self.nodes:
                if run.status is None:
                    run.status, run.reason = "skipped", self._halted or "not run"
            self.over = time.monotonic()

    @property
    def stopped(self) -> str | None:
        """Why the graph was cut short, or None."""
        return self._halted

    def _wake(self) -> None:
        if self._news is not None and not self._news.done():
            self._news.set_result(None)

    # ── the schedule ─────────────────────────────────────────────────────
    def _start_ready(self) -> None:
        """Start, or skip, every node whose turn it is. One pass is enough:
        a node only ever waits for nodes before it in the order."""
        open_before = False  # a node before this one is not over
        for at in self.graph.order:
            run = self.nodes[at]
            if run.status is not None:
                continue
            alone = run.node.exclusive or self.graph.stop_on_error
            ready = run.started is None and not (alone and open_before) \
                and all(self._by_id[need].status is not None for need in run.node.needs)
            if ready and (why := self._halted or self._skip_reason(run.node)) is not None:
                run.status, run.reason = "skipped", why
                continue
            if ready:
                run.started = time.monotonic()
                self._running[asyncio.create_task(self._run_node(run))] = run
            if alone:
                return  # nothing passes a node that runs alone
            open_before = True

    def _skip_reason(self, node: Node) -> str | None:
        """Why this node is not to run, or None."""
        needs = [self._by_id[n] for n in node.needs]
        if node.when == "failed":
            if not any(n.status in _WENT_WRONG for n in needs):
                return "nothing it needs failed"
        elif node.when == "ok":
            for need in needs:
                if need.status != "ok":
                    return f"{need.node.id} {_did(need)}"
            if self.graph.stop_on_error:
                for run in self.nodes:
                    if run.status not in (None, "ok", "skipped"):
                        return f"stopped after {run.node.id} {_did(run)}"
        return None

    def _collect(self) -> None:
        for task in [t for t in self._running if t.done()]:
            run = self._running.pop(task)
            stopped = self._stopping.pop(task, None)
            if not task.cancelled() and (exc := task.exception()) is not None:
                self._end(run, "failed", one_line(f"{type(exc).__name__}: {exc}"))
            elif run.calls and all(call.ended is not None for call in run.calls):
                self._finish(run)  # stopped, but only after its last call had ended
            elif task.cancelled() or stopped is not None:
                status, reason, _ = stopped or ("cancelled", "cancelled", 0.0)
                self._end(run, status, reason)
            elif run.status is None:
                self._end(run, "failed", "it ended without a result")

    def _end(self, run: NodeRun, status: Status, reason: str) -> None:
        if run.status is not None:
            return
        run.claimed = 0
        for call in run.calls:
            if call.status == "skipped" and call.started is not None:  # cut while it ran
                call.status, call.ended = status, time.monotonic()
                call.reason = reason
        if run.node.exclusive and status in ("timeout", "cancelled") \
                and any(c.started is not None and c.status == status for c in run.calls):
            reason += "; it may have taken effect"
        run.status, run.reason, run.ended = status, reason, time.monotonic()

    # ── time ─────────────────────────────────────────────────────────────
    def _left(self, run: NodeRun) -> float | None:
        """Seconds until the node's limit."""
        if run.started is None:
            return None
        return run.node.timeout_s - (time.monotonic() - run.started)

    def _graph_left(self) -> tuple[float, str]:
        """Seconds until the graph has to stop, and why it has to."""
        limit = self.limits.graph_timeout_s
        own = limit - (time.monotonic() - self.began)
        host = self._host_left().seconds
        if host is not None and host - self.limits.reserve_s < own:
            return host - self.limits.reserve_s, "the time for this turn is nearly up"
        return own, f"the graph is over its limit of {limit:g} s"

    def _next_deadline(self) -> float | None:
        now = time.monotonic()
        due = [deadline - now for _, _, deadline in self._stopping.values()]
        due += [left for task, run in self._running.items()
                if task not in self._stopping and (left := self._left(run)) is not None]
        if self._halted is None:
            due.append(self._graph_left()[0])
        return max(0.0, min(due)) if due else None

    def _check_clocks(self) -> None:
        now = time.monotonic()
        for task, (status, reason, deadline) in list(self._stopping.items()):
            if now >= deadline and not task.done():
                # It ignores its cancellation. Whatever it is doing, nothing
                # may run next to it, and the model must not wait forever.
                run = self._running.pop(task)
                del self._stopping[task]
                _ABANDONED.add(task)
                task.add_done_callback(_forget)
                self._end(run, status, f"{reason}; it did not stop when told to")
                run.calls = [replace(call) for call in run.calls]  # no longer the task's
                self.cancel(f"{run.node.id} did not stop when told to")
        for task, run in self._running.items():
            if task not in self._stopping and (left := self._left(run)) is not None and left <= 0:
                self._stop(task, "timeout", f"over its limit of {run.node.timeout_s:g} s")
        if self._halted is None:
            left, reason = self._graph_left()
            if left <= 0:
                self._halted = reason
                self._stop_running("timeout", reason)

    def _stop(self, task: asyncio.Task[None], status: Status, reason: str) -> None:
        if task not in self._stopping:
            self._stopping[task] = (status, reason, time.monotonic() + self.limits.cancel_grace_s)
            task.cancel()

    def _stop_running(self, status: Status, reason: str) -> None:
        for task in self._running:
            self._stop(task, status, reason)

    async def _drain(self) -> None:
        """Wait for the calls being stopped, however often we are cancelled
        meanwhile: none may be left working when this returns."""
        while self._running:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait(set(self._running), timeout=self._next_deadline())
            self._collect()
            self._check_clocks()

    # ── one node ─────────────────────────────────────────────────────────
    async def _run_node(self, run: NodeRun) -> None:
        node = run.node
        try:
            items = self._items(run)
            if items is None:
                run.calls = [self._prepare(node, None, None)]
            else:
                run.calls = [self._prepare(node, i, item) for i, item in enumerate(items)]
            self._claim(run)
        except _Stop as stop:
            self._end(run, stop.status, stop.reason)
            return
        if node.exclusive:
            for call in run.calls:
                if run.status is not None or asyncio.current_task() in self._stopping:
                    raise asyncio.CancelledError  # the last call swallowed ours
                await self._call(run, call)
                if call.status != "ok":
                    break  # what follows was planned on it having worked
        else:
            await _all(self._in_slot(run, call) for call in run.calls)
        self._finish(run)

    def _claim(self, run: NodeRun) -> None:
        """All of a node's calls fit into what the host still gives, or none is
        made, and nothing more starts."""
        calls = self._host_left().calls
        if calls is not None:
            free = calls - sum(other.claimed for other in self.nodes)
            if len(run.calls) > free:
                need, run.calls = len(run.calls), []
                self._halted = self._halted or "no calls are left for it in this turn"
                raise _Stop("skipped", f"it needs {need} calls, and {max(0, free)} are left in this turn")
        run.claimed = len(run.calls)

    def _finish(self, run: NodeRun) -> None:
        """The node's status from its calls'."""
        bad = [call for call in run.calls if call.status != "ok"]
        if not bad:
            self._end(run, "ok", "")
            return
        first = next((c for c in bad if c.status == "denied"), bad[0])
        reason = first.reason
        if first.index is not None:
            count = sum(call.status == "ok" for call in run.calls)
            reason = f"{count} of {len(run.calls)} calls ok; {run.node.id}[{first.index}]: {reason}"
        self._end(run, first.status, reason)

    def _items(self, run: NodeRun) -> list[Any] | None:
        each = run.node.each
        if each is None or isinstance(each, list):
            return each
        name, path = each
        try:
            value = self._lookup(name, path) if path else _list_of(self._source(name))
        except refs.RefError as exc:
            raise _Stop("failed", str(exc)) from None
        if not isinstance(value, list):
            raise _Stop("failed", f"each: {name}{path} is not a list")
        if len(value) > self.limits.max_each:
            if run.node.exclusive:
                raise _Stop("failed", f"{name} has {len(value)} items; at most "
                            f"{self.limits.max_each} are run, and doing part of a change is "
                            f'not safe to assume: add {{"head": n}} to {name}')
            run.left_out = len(value) - self.limits.max_each
            value = value[:self.limits.max_each]
        return value

    def _prepare(self, node: Node, index: int | None, item: Any) -> CallRun:
        def lookup(name: str, path: str) -> Any:
            if name == ITEM and node.each is not None:
                return refs.walk(item, path)
            return self._lookup(name, path)

        try:
            args = refs.fill(copy.deepcopy(node.args), lookup)
        except refs.EmptyRef as exc:
            raise _Stop("skipped", f"{exc} is empty") from None
        except refs.RefError as exc:
            raise _Stop("failed", str(exc)) from None
        if len(refs.dumps(args)) > self.limits.resolved_args_chars:
            raise _Stop("failed", f"its args are over {self.limits.resolved_args_chars} "
                                  "characters once the references are filled in")
        label = ""
        if index is not None:
            label = one_line(item if isinstance(item, str) else refs.dumps(item), 100)
        elif refs.find(node.args):
            label = one_line(refs.dumps(args), 100)
        return CallRun(index=index, args=args, args_digest=args_digest(node.tool, args), label=label)

    def _source(self, name: str) -> NodeRun:
        source = self._by_id[name]
        if source.status == "skipped" or (source.status != "ok" and not source.calls):
            raise refs.RefError(f"{name} has no output: it {_did(source)}")
        if any(call.cut for call in source.calls):
            raise refs.RefError(f"the output of {name} was too long and part of it is missing: "
                                "narrow that call")
        return source

    def _lookup(self, name: str, path: str) -> Any:
        source = self._source(name)
        if not path:
            return source.text.removesuffix("\n")
        if source.node.each is not None:
            raise refs.RefError(f"{name} made one call per item, so its output has no '{path}'")
        call = source.calls[0]
        if call.missing:
            raise refs.RefError(f"{name}{path}: {filters.MISSING}")
        try:
            return refs.walk(filters.parsed(call.text, call.data), path)
        except (refs.RefError, filters.FilterError) as exc:
            raise refs.RefError(f"{name}{path}: {exc}") from None

    async def _in_slot(self, run: NodeRun, call: CallRun) -> None:
        async with self._slots:
            await self._call(run, call)

    async def _call(self, run: NodeRun, call: CallRun) -> None:
        call.started, call.outcome = time.monotonic(), "unknown"
        run.claimed = max(0, run.claimed - 1)
        request = ToolCall(tool=run.node.tool, args=copy.deepcopy(call.args),
                           graph_id=self.graph_id, node_id=run.node.id, index=call.index,
                           args_digest=call.args_digest)
        try:
            result = await self._dispatcher.call(request)
        except Exception as exc:  # noqa: BLE001 — whatever it is, the call did not succeed
            result = ToolResult("failed", reason=one_line(f"{type(exc).__name__}: {exc}"))
        if not isinstance(result, ToolResult) or not isinstance(result.text, str) \
                or result.status not in get_args(ResultStatus):
            result = ToolResult("failed", reason="the host gave no usable result")
        call.outcome = result.status
        await self._keep(run.node, call, result)
        call.ended = time.monotonic()

    async def _keep(self, node: Node, call: CallRun, result: ToolResult) -> None:
        text, data = result.text, result.structured
        call.output_chars, call.cut = len(text), result.cut
        call.missing = node.structured and data is None
        if len(text) > self.limits.output_chars:
            text, data = text[:self.limits.output_chars], None
            # The first lines are all there if that is what the node asks for.
            first = node.filters[0].get("head") if node.filters else None
            call.cut = result.cut or first is None or text.count("\n") < first
        status: Status = result.status
        reason = one_line(result.reason)
        if status != "ok" and not reason:
            reason = one_line(next((line for line in text.splitlines() if line.strip()), ""))
        if node.filters:
            try:
                kept, kept_data = await filters.apply(node.filters, text, data, call.missing)
            except (filters.FilterError, refs.RefError) as exc:
                if status == "ok":
                    status, reason = "failed", one_line(f"filter: {exc}")
            else:
                # A filter written for the good case must not hide the error.
                if status == "ok" or kept:
                    text, data, call.missing = kept, kept_data, False
        call.text, call.data, call.status, call.reason = text, data, status, reason


# Tasks that ignored their cancellation: kept from the garbage collector, and
# their late errors from the log.
_ABANDONED: set[asyncio.Task[None]] = set()


def _forget(task: asyncio.Task[None]) -> None:
    _ABANDONED.discard(task)
    if not task.cancelled():
        task.exception()


async def _all(coros: Iterable[Awaitable[None]]) -> None:
    """Run them side by side; if one breaks or we are cancelled, stop the
    others and wait until they have stopped."""
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    if not tasks:
        return
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        while left := [t for t in tasks if not t.done()]:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait(left)
        for task in tasks:
            if not task.cancelled():
                task.exception()
        raise


def _list_of(source: NodeRun) -> list[Any]:
    """What `each: id` goes over: the items of a JSON list, else the lines."""
    if len(source.calls) == 1:
        call = source.calls[0]
        if call.missing:
            raise refs.RefError(f"{source.node.id}: {filters.MISSING}")
        value = filters.parsed_or_none(call.text, call.data)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
    return [line for line in filters.lines(source.text) if line.strip()]


def _did(run: NodeRun) -> str:
    return {"ok": "succeeded", "failed": "failed", "denied": "was denied",
            "timeout": "timed out", "unknown": "was cut off",
            "cancelled": "was cancelled", "skipped": "was skipped"}.get(run.status or "", "is not over")
