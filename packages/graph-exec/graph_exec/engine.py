"""Run a checked graph.

Order. Nodes that may change something run alone, in the order written (moved
only as far as `needs` demand); read-only nodes run next to each other but
never across such a node. So a graph does exactly what the same calls would
do one at a time in that order, only sooner, and what a call sees does not
depend on which other call happened to finish first.

Authority. Every call goes through the host's dispatcher with its final
arguments, at the time it runs. The engine retries nothing, guesses nothing
ahead, and reads anything but a clear `ok` as "did not succeed".

Outputs. `_keep` is where they come in: what is over a limit is cut before
anything looks at it. Everything that goes through one afterwards, or through
the graph's own arguments, does so in `self.reader`: see `reading`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, get_args

from graph_exec import filters, refs
from graph_exec.limits import DEFAULT, Limits
from graph_exec.protocol import Dispatcher, Left, ResultStatus, ToolCall, ToolResult
from graph_exec.reading import AS_WRITTEN, TOO_MUCH, Reader, TooMuch, size, spend
from graph_exec.spec import ITEM, MAX_NESTED, Graph, Node, referred

# "unread" is only for a node: its calls succeeded, and there was too much for
# the graph to read in what they returned.
Status = Literal["ok", "unread", "failed", "denied", "timeout", "unknown", "cancelled", "skipped"]
# Statuses `when: failed` reacts to. A denial is not among them: "no" is an
# answer, not a fault to work around.
_WENT_WRONG = ("failed", "timeout", "unknown")

_log = logging.getLogger(__name__)


@dataclass
class CallRun:
    """One tool call of a node."""

    index: int | None
    args: dict[str, Any]
    args_digest: str
    # The host's own copy, for when the call is made. Made with the rest, in the thread.
    for_host: dict[str, Any] = field(default_factory=dict, repr=False)
    label: str = ""  # which item, or which arguments the references became
    status: Status = "skipped"
    reason: str = "not run"
    # What became of the call in the words of the host's own record:
    # "cancelled" is "it never ran", "unknown" "cut off while it ran".
    outcome: ResultStatus = "cancelled"
    text: str = ""  # after the filters
    data: Any = None
    data_chars: int = 0  # about, as JSON
    output_chars: int = 0  # as the tool returned it
    cut: bool = False  # part of the output is missing from `text`
    misfit: str = ""  # why the filters could not be applied; `text` is unfiltered
    missing: bool = False  # it should have a value (`data`) and has none
    counted: str = ""  # what its last filter counted, see filters.Output
    started: float | None = None
    ended: float | None = None


@dataclass
class NodeRun:
    node: Node
    status: Status | None = None  # None: not over yet
    reason: str = ""  # what stopped it; `why()` also counts the calls of an `each`
    by_condition: bool = False  # skipped because of its `when`
    calls: list[CallRun] = field(default_factory=list)
    launched: bool = False
    started: float | None = None  # its first call
    ended: float | None = None

    @property
    def text(self) -> str:
        return "\n".join(call.text for call in self.calls if call.text)

    @property
    def not_run(self) -> int:
        """Items of an `each` that no call was made for."""
        return sum(call.started is None for call in self.calls)

    def why(self, most: int = 200) -> str:
        """Why it is not `ok`, in at most `most` characters."""
        if self.node.each is None or not self.calls or self.status == "ok":
            return one_line(self.reason, most)
        return one_line("; ".join(filter(None, (_tally(self, most), self.reason))), most)


def _tally(run: NodeRun, most: int) -> str:
    """What became of the items: how many are done, one word on each that is
    not, and how many were never run. If there is no room for all of them, the
    rest is a number."""
    done = sum(call.status == "ok" for call in run.calls)
    idle = sum(call.started is None for call in run.calls)
    wrong = [call for call in run.calls if call.status != "ok" and call.started is not None]
    parts = [f"{done} done"]
    room = most - len(f"{done} done, {idle} not run, {len(wrong)} more went wrong")
    for at, call in enumerate(wrong):
        said = f"[{call.index}] {'unknown' if call.outcome == 'unknown' else call.status}"
        if call.reason and not run.reason.startswith(call.reason):
            said += f": {one_line(call.reason, max(60, most // 10))}"
        room -= len(said) + 2
        if room < 0:
            parts.append(f"{len(wrong) - at} more went wrong" if at else f"{len(wrong)} went wrong")
            break
        parts.append(said)
    if idle:
        parts.append(f"{idle} not run")
    return ", ".join(parts)


class _Stop(Exception):
    """This node cannot go on."""

    def __init__(self, status: Status, reason: str) -> None:
        super().__init__(reason)
        self.status: Status = status
        self.reason = reason


def args_digest(tool: str, args: dict[str, Any]) -> str:
    canonical = json.dumps([tool, args], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def one_line(text: str, most: int = 200) -> str:
    flat = " ".join(text[:most * 20].split())
    return flat if len(flat) <= most else flat[:most - 1] + "…"


@dataclass
class _Stopping:
    """A task that was cancelled and has not ended yet."""

    status: Status  # what its node will be
    reason: str
    deadline: float
    overdue: bool = False


class GraphRun:
    """One run of one graph. `run()` returns when every node is over; after
    `cancel()` too, soon. If its task is cancelled it stops its calls, waits
    for them, and raises; what had finished is still in `nodes`.

    A call that goes on although it was cancelled is given up after
    `cancel_grace_s` (and up to a second more). It may still be running when
    `run()` returns or raises: the result says so, and so does the log, which
    is all that is left of it if `run()` raises.

    `run_graph` refuses a graph with a wrong regular expression before anything
    runs. A host that uses this class directly gets it as a filter that did not
    fit: the call is made, and its output is shown unfiltered."""

    def __init__(self, graph: Graph, dispatcher: Dispatcher, limits: Limits = DEFAULT, *,
                 graph_id: str | None = None, left: Left | None = None) -> None:
        """`left`: what the host can still give, counted from now."""
        self.graph = graph
        self.limits = limits
        self.graph_id = graph_id or uuid.uuid4().hex
        self.nodes = [NodeRun(node) for node in graph.nodes]
        self.began = self.over = 0.0
        self._dispatcher = dispatcher
        self._by_id = {run.node.id: run for run in self.nodes}
        self._as_written = {node.id for node in graph.nodes if not referred(node)}
        self._slots = asyncio.Semaphore(limits.max_parallel)
        self._running: dict[asyncio.Task[None], NodeRun] = {}
        self._stopping: dict[asyncio.Task[None], _Stopping] = {}
        left = left or Left()
        self._calls_left = None if left.calls is None else max(0, left.calls)
        self._ends = float("inf")
        self._ends_because = ""
        if left.seconds is not None:
            self._ends = time.monotonic() + left.seconds - limits.reserve_s
            self._ends_because = "the time for this turn is nearly up"
        self.reader = Reader(limits.reading)
        self._room = limits.kept_outputs * limits.output_chars  # for what the calls keep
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
        limit = self.limits.graph_timeout_s
        if self.began + limit <= self._ends:
            self._ends = self.began + limit
            self._ends_because = f"the graph is over its limit of {limit:g} s"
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
                    self._end(run, "skipped", self._halted or "not run")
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
            alone = run.node.exclusive
            ready = not run.launched and not (alone and open_before) \
                and all(self._by_id[need].status is not None for need in run.node.needs)
            if ready and (why := self._halted or self._skip_reason(run.node)) is not None:
                run.by_condition = self._halted is None
                self._end(run, "skipped", why)
                continue
            if ready:
                run.launched = True
                self._running[asyncio.create_task(self._run_node(run))] = run
            if alone:
                return  # nothing passes a node that runs alone
            open_before = True

    def _skip_reason(self, node: Node) -> str | None:
        """Why this node is not to run, or None."""
        needs = [self._by_id[n] for n in node.needs]
        if node.when == "failed":
            if not any(need.status in _WENT_WRONG for need in needs):
                return "the calls it needs succeeded" if any(need.status == "unread" for need in needs) \
                    else "nothing it needs failed"
        elif node.when == "ok":
            for need in needs:
                if need.status != "ok":
                    return f"{need.node.id} {_did(need)}"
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
                status = stopped.status if stopped else "cancelled"
                reason = stopped.reason if stopped else "cancelled"
                if all(call.started is None for call in run.calls):
                    run.calls, status = [], "skipped"  # it had not begun
                self._end(run, status, reason)
            elif run.status is None:
                self._end(run, "failed", "it ended without a result")

    def _end(self, run: NodeRun, status: Status, reason: str) -> None:
        if run.status is not None:
            return
        if self._calls_left is not None:
            self._calls_left += run.not_run  # it had claimed them
        for call in run.calls:
            if call.started is not None and call.ended is None:  # cut while it ran
                call.status, call.ended = status, time.monotonic()
                call.reason = reason
        if run.node.exclusive and status in ("timeout", "cancelled") \
                and any(c.outcome == "unknown" for c in run.calls):
            reason += "; it may have taken effect"
        run.status, run.reason, run.ended = status, reason, time.monotonic()

    # ── time ─────────────────────────────────────────────────────────────
    def _left(self, run: NodeRun) -> float | None:
        """Seconds until the node's limit. Waiting for others to make room
        does not count."""
        if run.started is None:
            return None
        return run.node.timeout_s - (time.monotonic() - run.started)

    @property
    def _clock_counts(self) -> bool:
        """Whether the graph's own end still matters. Also after nothing more
        may start, as long as a call runs that nobody has told to stop."""
        return self._halted is None or len(self._stopping) < len(self._running)

    def _next_deadline(self) -> float | None:
        now = time.monotonic()
        due = [stopping.deadline - now for stopping in self._stopping.values()]
        due += [left for task, run in self._running.items()
                if task not in self._stopping and (left := self._left(run)) is not None]
        if self._clock_counts:
            due.append(self._ends - now)
        return max(0.0, min(due)) if due else None

    def _check_clocks(self) -> None:
        now = time.monotonic()
        for task, stopping in list(self._stopping.items()):
            if now < stopping.deadline or task.done():
                continue
            if not stopping.overdue:
                # If this whole process stood still, the call has not had the
                # time it seems to have had: look a second time.
                stopping.overdue = True
                stopping.deadline = now + min(1.0, self.limits.cancel_grace_s)
            else:
                # It ignores its cancellation. Whatever it is doing, nothing
                # may run next to it, and the model must not wait forever.
                run = self._running.pop(task)
                del self._stopping[task]
                _log.warning("graph %s: told to stop and may still be running: %s", self.graph_id,
                             ", ".join(f"{call_name(run, call)} ({run.node.tool})" for call in run.calls
                                       if call.started is not None and call.ended is None))
                _ABANDONED.add(task)
                task.add_done_callback(_forget)
                self._end(run, stopping.status, f"{stopping.reason}; it did not stop when told to")
                run.calls = [replace(call) for call in run.calls]  # no longer the task's
                self.cancel(f"{run.node.id} did not stop when told to")
        for task, run in self._running.items():
            if task not in self._stopping and (left := self._left(run)) is not None and left <= 0:
                self._stop(task, "timeout", f"over its limit of {run.node.timeout_s:g} s")
        if self._clock_counts and now >= self._ends:
            self._halted = self._halted or self._ends_because
            self._stop_running("timeout", self._ends_because)

    def _stop(self, task: asyncio.Task[None], status: Status, reason: str) -> None:
        if task not in self._stopping:
            self._stopping[task] = _Stopping(
                status, reason, time.monotonic() + self.limits.cancel_grace_s)
            task.cancel()

    def _stop_running(self, status: Status, reason: str) -> None:
        for task in self._running:
            self._stop(task, status, reason)

    async def _drain(self) -> None:
        """Wait for the calls being stopped, however often we are cancelled
        meanwhile. When this returns none is left working, but for one that
        ignored its cancellation until it was given up."""
        while self._running:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait(set(self._running), timeout=self._next_deadline())
            self._collect()
            self._check_clocks()

    # ── one node ─────────────────────────────────────────────────────────
    async def _run_node(self, run: NodeRun) -> None:
        node = run.node
        try:
            # Nodes that refer to nothing as well: so the last calls that are
            # left go to the first nodes, as written.
            own = AS_WRITTEN if node.id in self._as_written else 0
            run.calls = await self.reader.read(lambda: self._planned(node), own)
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
        if self._calls_left is None:
            return
        if (need := len(run.calls)) > self._calls_left:
            run.calls = []
            self._halted = self._halted or "no calls are left for it in this turn"
            raise _Stop("skipped", f"it needs {need} calls, and {self._calls_left} are left in this turn")
        self._calls_left -= need

    def _finish(self, run: NodeRun) -> None:
        """The node's status from its calls'."""
        bad = [call for call in run.calls if call.status != "ok"]
        if not bad:
            # No advice for a call that may have changed something: it could be
            # taken as advice to make it again.
            unread = any(call.misfit == TOO_MUCH for call in run.calls)
            advice = "" if run.node.exclusive else ": narrow the call"
            self._end(run, "unread" if unread else "ok", TOO_MUCH + advice if unread else "")
            return
        first = next((c for c in bad if c.status == "denied"), bad[0])
        self._end(run, first.status, first.reason if first.index is None else "")

    def _planned(self, node: Node) -> list[CallRun]:
        try:
            items = self._items(node)
            if items is None:
                return [self._prepare(node, None, None)]
            return [self._prepare(node, i, item) for i, item in enumerate(items)]
        except TooMuch:
            stop = _Stop("failed", "there is too much in its args: make them shorter" if node.id in self._as_written
                         else f"{TOO_MUCH}: take less from the outputs before it")
        except _Stop as exc:
            stop = exc
        if stop.status == "failed":
            # Such a reason says how to write the graph better. Whoever sends all
            # of it again would make the same change twice. First, because the
            # end of a reason can be cut off. What to do about it is in the
            # result's first line: a later node can still undo the change.
            sources = referred(node)
            if done := already_done([self._by_id[name] for name in node.needs if name in sources], 3, advice=False):
                stop.reason = f"{done}. {stop.reason}"
        raise stop

    def _items(self, node: Node) -> list[Any] | None:
        each = node.each
        if each is None or isinstance(each, list):
            return each
        name, path = each
        try:
            value, lines = (self._lookup(name, path), False) if path else _items_of(self._source(name))
        except refs.RefError as exc:
            raise _Stop("failed", str(exc)) from None
        if not isinstance(value, list):
            raise _Stop("failed", f"each: {name}{path} is not a list")
        if len(value) > (most := self.limits.max_each):
            # Not the first ones only: what needs this node would take a part
            # of the work for all of it.
            raise _Stop("failed", f"{name}{path} has {len(value)} items and at most {most} can be run, "
                        f"so none was. {self._first(name, path, lines)}")
        return value

    def _first(self, name: str, path: str, lines: bool) -> str:
        """What to write for the first of the items, which are too many."""
        source = self._by_id[name]
        head = {"head": max(1, self.limits.max_each // len(source.calls))}
        if not (said := _add(source, [head] if lines else [*_picks(source, path), head])):
            return "Narrow that call"
        if source.node.each is not None:
            said += f" (it counts for each of its {len(source.calls)} calls)"
        return f"To take the first: {said}" + (f', and "each": "{name}"' if path else "")

    def _prepare(self, node: Node, index: int | None, item: Any) -> CallRun:
        def lookup(name: str, path: str) -> Any:
            if name == ITEM and node.each is not None:
                return refs.walk(item, path)
            return self._lookup(name, path)

        most = self.limits.resolved_args_chars
        too_long = f"its args are over {most} characters once the references are filled in"
        try:
            args = refs.fill(node.args, lookup, most)
            if refs.too_deep(args, MAX_NESTED):
                raise refs.RefError(f"its args are over {MAX_NESTED} levels deep once the "
                                    "references are filled in")
            if len(said := refs.dumps(args)) > most:
                raise refs.TooLong
            for_host = json.loads(said)
        except refs.EmptyRef as exc:
            raise _Stop("skipped", f"{exc} is empty" + ("" if index is None else f" in [{index}]")
                        ) from None
        except refs.TooLong:
            raise _Stop("failed", too_long) from None
        except refs.RefError as exc:
            raise _Stop("failed", str(exc)) from None
        except (TypeError, ValueError, RecursionError):
            raise _Stop("failed", "a value it refers to cannot be written as JSON") from None
        label = ""
        if index is not None:
            label = one_line(item if isinstance(item, str) else refs.dumps(item), 100)
        elif refs.find(node.args):
            label = one_line(said, 100)
        return CallRun(index=index, args=args, args_digest=args_digest(node.tool, args),
                       for_host=for_host, label=label)

    def _source(self, name: str) -> NodeRun:
        """The node, if there is all of its output, as the filters were to
        leave it: another call may change something because of what it reads
        there, and a note about a missing part would come after that."""
        source = self._by_id[name]
        spend(len(source.calls))
        if source.status == "skipped" or (source.status != "ok" and not source.calls):
            raise refs.RefError(f"{name} has no output: it {_did(source)}")
        if source.not_run:
            raise refs.RefError(f"the output of {name} is not whole: {source.not_run} of its items "
                                "were not run")
        for call in source.calls:
            which = call_name(source, call)
            if call.outcome not in ("ok", "failed"):
                raise refs.RefError(f"{which} has no output: it {_did(call)}")
            if call.index is not None and call.status != "ok":
                raise refs.RefError(f"the output of {name} is not whole: {which} {_did(call)}")
            if call.cut:
                raise refs.RefError(f"the output of {which} was too long and part of it is "
                                    "missing: narrow that call")
            if call.misfit or call.status != "ok" and source.node.filters:
                raise refs.RefError(f"the output of {which} is not what its filter was to leave: "
                                    + ("the filter did not fit" if call.misfit else "the call failed"))
            if call.counted == "start":
                raise refs.RefError(f"the output of {which} was cut and starts like JSON, and its filter "
                                    "counts lines, not items: narrow that call")
            if call.counted in ("list", "object"):
                first = '{"json":"[*]"}, or ' if call.counted == "list" else ""
                raise refs.RefError(f"the output of {which} is JSON, and its filter counts lines, not "
                                    f"items: put {first}the path of what you need, first")
        return source

    def _lookup(self, name: str, path: str) -> Any:
        source = self._source(name)
        if not path:
            if all(filters.nothing(call.text) for call in source.calls):
                return ""
            if sum(len(call.text) for call in source.calls) > self.limits.resolved_args_chars + 1:
                raise refs.TooLong  # before they are joined
            return source.text.removesuffix("\n")
        if source.node.each is not None:
            raise refs.RefError(f"{name} made one call per item, so its output has no '{path}'")
        call = source.calls[0]
        if call.missing:
            raise refs.RefError(f"{name}{path}: {filters.MISSING}")
        try:
            call.data = filters.parsed(call.text, call.data)  # read once, however often it is used
            return refs.walk(call.data, path)
        except (refs.RefError, filters.FilterError) as exc:
            raise refs.RefError(f"{name}{path}: {exc}") from None

    async def _in_slot(self, run: NodeRun, call: CallRun) -> None:
        async with self._slots:
            await self._call(run, call)

    async def _call(self, run: NodeRun, call: CallRun) -> None:
        call.started, call.outcome = time.monotonic(), "unknown"
        if run.started is None:
            run.started = call.started
            self._wake()  # its limit counts from here
        args, call.for_host = call.for_host, {}
        request = ToolCall(tool=run.node.tool, args=args,
                           graph_id=self.graph_id, node_id=run.node.id, index=call.index,
                           args_digest=call.args_digest)
        try:
            result = await self._dispatcher.call(request)
        except Exception as exc:  # noqa: BLE001 — whatever it is, the call did not succeed
            result = ToolResult("failed", reason=one_line(f"{type(exc).__name__}: {exc}"))
        if not isinstance(result, ToolResult) or not isinstance(result.text, str) \
                or result.status not in get_args(ResultStatus):
            result = ToolResult("failed", reason="the host gave no usable result")
        await self._keep(run.node, call, result)

    async def _keep(self, node: Node, call: CallRun, result: ToolResult) -> None:
        """Take over what the call said, then filter its output. The first is
        settled before the second starts: whatever becomes of the filter, a
        change that was made counts as made."""
        text, most = result.text, self.limits.output_chars
        cut: filters.Cut = "part" if result.cut else "end" if len(text) > most else ""
        call.status = call.outcome = result.status
        call.reason = one_line(result.reason)
        if call.status != "ok" and not call.reason:
            call.reason = one_line("".join(text[:5_000].strip().splitlines()[:1]))
        call.output_chars, call.cut = len(text), bool(cut)
        call.text = text if len(text) <= most else both_ends(text, most)
        call.missing = node.structured and result.structured is None
        call.ended = time.monotonic()
        # A filter is written for the good case: it would hide an error.
        chain = node.filters if call.status == "ok" else ()
        try:
            if chain or result.structured is not None:
                # What holds if this does not come to its end. Without a filter
                # the text is all there, and only the value is missing.
                call.misfit = "there was no time for it" if chain else ""
                call.cut = call.cut or not chain
                await self.reader.read(lambda: self._look(call, chain, text[:most], result.structured, cut))
                call.misfit = ""
        except TooMuch:
            call.misfit = TOO_MUCH if chain else ""
        except (filters.FilterError, refs.RefError) as exc:
            call.misfit = one_line(str(exc))
        except Exception as exc:  # noqa: BLE001 — the call succeeded, whatever this is
            call.misfit = one_line(f"{type(exc).__name__}: {exc}")
        finally:
            self._make_room(call)

    def _look(self, call: CallRun, chain: tuple[dict[str, Any], ...], text: str, data: Any,
              cut: filters.Cut) -> None:
        most = self.limits.output_chars
        if data is not None:
            if (chars := size(data, most)) > most:
                data, chars, cut = None, 0, "part"
            call.data, call.data_chars, call.cut = data, chars, bool(cut)
        if chain:
            call.text, call.data, cut, call.counted = filters.apply(
                chain, text, data, missing=call.missing, cut=cut)
            call.cut, call.data_chars = bool(cut), 0 if call.data is None else len(call.text)

    def _make_room(self, call: CallRun) -> None:
        least = max(self._room, self.limits.result_chars)
        if len(call.text) + call.data_chars > least:
            call.text = call.text if len(call.text) <= least else both_ends(call.text, least)
            call.data, call.data_chars, call.cut = None, 0, True
        self._room = max(0, self._room - len(call.text) - call.data_chars)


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


def _picks(source: NodeRun, path: str = "") -> list[dict[str, Any]]:
    """The filters that pick from the items at `path`. What counted lines so far
    is there once more, all of it: whoever wrote it would get what it was to drop."""
    chain = source.node.filters
    after_json = max((at + 1 for at, one in enumerate(chain) if "json" in one), default=0)
    return [{"json": path.removeprefix(".") or "[*]"},
            *(chain[after_json:] if any(call.counted for call in source.calls) else ())]


def _add(source: NodeRun, more: list[dict[str, Any]]) -> str:
    """How to add to a node's filter, or "" if that would be too many."""
    if len(source.node.filters) + len(more) > filters.MAX_FILTERS:
        return ""
    return f"add {refs.dumps(more)[1:-1]} at the end of the filter of {source.node.id}" \
        if source.node.filters else f'"filter": {refs.dumps(more)} in {source.node.id}'


def _items_of(source: NodeRun) -> tuple[list[Any], bool]:
    """What `each: id` goes over, and whether that is lines. Each output is read
    by itself: joined, two JSON lists would be read as lines."""
    found, all_lines = [], True
    for call in source.calls:
        if call.missing and not source.node.filters:
            raise refs.RefError(f"{call_name(source, call)}: {filters.MISSING}")
        items, lines = (filters.lines_of(call.text), True) if call.missing \
            else filters.items(call.text, call.data)
        if call.counted == "lines" and not lines and call.text.lstrip()[:1] == "[":
            said = _add(source, _picks(source))
            raise refs.RefError(f"the filter of {source.node.id} counts lines, and it left all of a JSON "
                                f"list of {len(items)} in {call_name(source, call)}, as one line: "
                                + (f"to pick from its items, {said}" if said else "narrow that call"))
        found += items
        all_lines = all_lines and lines
    return found, all_lines


def call_name(run: NodeRun, call: CallRun) -> str:
    return run.node.id if call.index is None else f"{run.node.id}[{call.index}]"


def already_done(nodes: Iterable[NodeRun], most: int, *, advice: bool = True) -> str:
    """The changes that were made, and those that nobody knows of, in at most
    `most` names of each. The words come first: the end can be cut off. `nodes`
    are in the order they ran in: one with a `when` can be there to undo those
    before it, and then they have to be made again. Nobody but the model knows,
    so up to three of these are named."""
    done: list[str] = []
    maybe: list[str] = []
    undid: list[str] = []
    for node in nodes:
        if node.node.exclusive:
            if (done or maybe) and node.node.when != "ok" \
                    and any(call.outcome not in ("denied", "cancelled") for call in node.calls):
                undid.append(node.node.id)
            # It ends with the first call that does not succeed. The others are
            # still to be done.
            if made := sum(call.status == "ok" for call in node.calls):
                ends = [call_name(node, node.calls[at]) for at in dict.fromkeys((0, made - 1))]
                done.append(node.node.id if made == len(node.calls) else " to ".join(ends))
            maybe += [call_name(node, call) for call in node.calls if call.outcome == "unknown"]

    def some(names: list[str], most: int = most) -> str:
        return ", ".join(names[:most]) + (f", and {len(names) - most} more" if len(names) > most else "")

    said = [f"{words}: {some(names)}" for words, names in (
        ("do not run again, already done" if advice and not undid else "already done", done),
        ("may have been done", maybe)) if names]
    if advice and undid:
        said.append(f"{some(undid, 3)} may have undone some of it: look before you run any again")
    return "; ".join(said)


def both_ends(text: str, most: int) -> str:
    half = most // 2
    return (f"{text[:half]}\n({len(text) - 2 * half:,} characters are missing here)\n"
            f"{text[len(text) - half:]}")


def _did(run: NodeRun | CallRun) -> str:
    return {"ok": "succeeded", "unread": "is done, and its output was not read",
            "failed": "failed", "denied": "was denied", "timeout": "timed out",
            "unknown": "was cut off", "cancelled": "was cancelled",
            "skipped": "was skipped"}.get(run.status or "", "is not over")
