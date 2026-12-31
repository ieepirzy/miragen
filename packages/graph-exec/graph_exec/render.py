"""The result of a graph as the model reads it, and as the host stores it.

The text is a function of the graph and of what its calls returned, nothing
else: no times, durations, run ids or counters. The same calls with the same
results give the same bytes, so the text does not disturb a prompt cache.
Everything that varies is in `to_dict()`.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, replace
from typing import Any

from graph_exec import refs
from graph_exec.engine import CallRun, GraphRun, NodeRun, already_done, both_ends, call_name
from graph_exec.protocol import Spill
from graph_exec.reading import Reader, TooMuch, spend
from graph_exec.spec import referred

# The order the statuses are listed in: what needs attention first.
_LISTED = ("failed", "timeout", "unknown", "denied", "unread", "cancelled", "skipped", "ok")
_NAMES = {"unknown": "cut off while it ran", "unread": "done, output not read"}
MOST_DONE = 10  # names of changes that were made
MIN_SHARE = 400  # characters: a smaller piece of an output is not worth its header
# If all fit but for the room of those that come later, all are shown as long as
# this much is left of each that is cut: something to read, beside its header and,
# where cut outputs are kept, the line that says in which file.
LEAST, LEAST_WITH_FILES = 133, 250
# A line of an output that starts like one of ours, after anything that may
# read as the end of a line.
_LIKE_OURS = re.compile(r"(^|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029])(?=== |\[\.\.\. )")


@dataclass(frozen=True)
class GraphResult:
    # Every node succeeded, or was skipped because of its `when`.
    ok: bool
    text: str
    run: GraphRun
    spilled: dict[str, str]  # "node" or "node[2]" -> the file its output is in

    def to_dict(self) -> dict[str, Any]:
        """For the host's records: times, digests, sizes. Nothing in it comes
        from an argument, an output or a tool's own message; the host's own
        record of each call has those."""
        run = self.run
        return {
            "graph_id": run.graph_id,
            "ok": self.ok,
            "duration_ms": _ms(run.began, run.over),
            "nodes": [{
                "id": node.node.id, "tool": node.node.tool, "status": node.status,
                "calls": [{
                    "index": call.index, "args_digest": call.args_digest, "status": call.status,
                    "outcome": call.outcome, "cut": call.cut, "filter_did_not_fit": bool(call.misfit),
                    "output_chars": call.output_chars, "kept_chars": len(call.text),
                    "spilled": self.spilled.get(call_name(node, call)),
                    "start_ms": _ms(run.began, call.started),
                    "duration_ms": _ms(call.started, call.ended),
                } for call in node.calls],
            } for node in run.nodes],
        }


def _ms(start: float | None, end: float | None) -> float | None:
    return None if start is None or end is None else round((end - start) * 1000, 1)


@dataclass(frozen=True)
class _Section:
    name: str
    frame: str  # its first line or two, ours
    text: str  # as the tool gave it, or a filter left it
    whole: bool  # nothing is missing from `text`


async def render(run: GraphRun, spill: Spill | None = None) -> GraphResult:
    """There is always a result: if the outputs are too much to go through,
    one of what they start and end with."""
    try:
        return await Reader(run.limits.reading).read(lambda: _render(run, run.nodes, spill))
    except TooMuch:
        most = run.limits.result_chars
        nodes = [replace(node, calls=[call if len(call.text) <= most else replace(
            call, text=both_ends(call.text, most), cut=True) for call in node.calls]) for node in run.nodes]
        return await Reader(sys.maxsize).read(lambda: _render(run, nodes, spill))


def _render(run: GraphRun, nodes: list[NodeRun], spill: Spill | None) -> GraphResult:
    most = run.limits.result_chars
    # What a change said cannot be had again. If a node was to use it and made
    # no call, it is shown, unless the graph says `show: false`.
    lost = {name for node in nodes if not (node.calls or node.status == "ok")
            and not (node.by_condition and node.node.when == "failed") for name in referred(node.node)}
    lost = {node.node.id for node in nodes if node.node.id in lost and node.node.exclusive
            and not (node.node.show or node.node.hidden)}
    nodes = [replace(node, node=replace(node.node, show=True)) if node.node.id in lost else node for node in nodes]
    head, sections, last = _summary(run, nodes, lost)
    spilled: dict[str, str] = {}
    body = _sections(sections, most - len(head), _least(last), spill, spilled)
    body += _sections(last, most - len(head) - len(body), 0, spill, spilled)
    # Half a surrogate pair (JSON can hold one) could not be sent as UTF-8.
    text = (head + body).encode("utf-8", "replace").decode("utf-8")
    return GraphResult(ok=_all_well(nodes), text=text, run=run, spilled=spilled)


def _section(node: NodeRun, call: CallRun, body: str) -> _Section:
    name = call_name(node, call)
    frame = f"\n== {name}{' ' + call.label if call.label else ''}\n"
    if call.misfit:
        done = "already done; " if node.node.exclusive and call.status == "ok" else ""
        frame += f"({done}the filter did not fit: {call.misfit})\n"
    return _Section(name, frame, body, whole=not call.cut)


def _said(call: CallRun, reason: int) -> str:
    """What there is to show of a call beside its status, which has `reason`
    characters of the reason."""
    spend(0, len(call.text))
    if call.status == "denied" and call.label:
        # The model has not seen what the references became, and it may have
        # to make this call by itself.
        args = f"args: {refs.dumps(call.args)}"
        return args if call.text.strip() in ("", call.reason) else f"{args}\n{call.text}"
    if call.index is None and call.text.strip() == call.reason and len(call.reason) <= reason:
        return ""  # the status line says it
    return call.text


def _summary(run: GraphRun, nodes: list[NodeRun], lost: set[str]) -> tuple[str, list[_Section], list[_Section]]:
    """Every node's status, and what comes after it: the outputs, and those of
    `lost`, which get the room that the others leave. The statuses are first, so
    an output that imitates them cannot pass for them. The reasons are only
    shortened, then left out, if there is no room for them: they get what the
    outputs leave, or half. Statuses stay, and so does every word on something
    that is missing."""
    most = run.limits.result_chars
    # If something went wrong, the whole graph may be sent again.
    order = [] if _all_well(nodes) else [nodes[at] for at in run.graph.order]
    lengths = [0, 80, 200, 4_000]
    while True:
        reason = lengths.pop()
        text = _statuses(nodes, reason, already_done(order, MOST_DONE))
        if not lengths and most - len(text) < MIN_SHARE:  # very long names, and no room for an error
            text = _statuses(nodes, reason, already_done(order, 3))
        sections: list[_Section] = []
        last: list[_Section] = []
        for node in nodes:
            (last if node.node.id in lost else sections).extend(
                _section(node, call, body) for call in node.calls
                if (node.node.show or call.status != "ok" or call.misfit) and (body := _said(call, reason)))
        free = most - _size(sections) - _least(last)
        if not lengths or len(text) <= (free if reason > 200 else max(free, most // 2)):
            return text, sections, last


def _statuses(nodes: list[NodeRun], reason: int, done: str) -> str:
    out = [done] if done else []
    for status in _LISTED:
        found = [node for node in nodes if node.status == status]
        name = _NAMES.get(status, status)
        if reason and status != "ok":
            whys = {id(node): "; ".join(filter(None, (node.why(reason), _cut_note(node))))
                    for node in found}
            for why in dict.fromkeys(whys.values()):
                ids = ", ".join(node.node.id for node in found if whys[id(node)] == why)
                out.append(f"{name}: {ids}" + (f" ({why})" if why else ""))
        elif found:
            notes = _notes if reason else _short_notes
            out.append(f"{name}: " + ", ".join(
                node.node.id + (f" ({', '.join(said)})" if (said := notes(node)) else "")
                for node in found))
    return "\n".join(out) + "\n"


def _all_well(nodes: list[NodeRun]) -> bool:
    return all(node.status == "ok" or node.by_condition for node in nodes)


def _cut_note(node: NodeRun) -> str:
    return "output cut" if any(call.cut for call in node.calls) else ""


def _short_notes(node: NodeRun) -> list[str]:
    return ([f"{node.not_run} NOT run"] if node.not_run else []) + (
        ["cut"] if _cut_note(node) else [])


def _notes(node: NodeRun) -> list[str]:
    """Beside an `ok`."""
    notes = [f"{len(node.calls)} calls"] if node.node.each is not None else []
    if cut := _cut_note(node):
        notes.append(cut)
    if any(call.misfit for call in node.calls):
        notes.append("the filter did not fit")
    elif not node.node.show and (hidden := sum(
            call.text.count("\n") + 1 for call in node.calls if call.text)):
        notes.append(f"{hidden} lines hidden")
    if node.calls and not any(call.text for call in node.calls):
        notes.append("no output")
    return notes


def _safe(text: str) -> str:
    """An output cannot look like one of our own lines."""
    spend(len(text))  # odd ones cost ten times as much as others
    return _LIKE_OURS.sub(r"\1 ", text)


def _sections(sections: list[_Section], room: int, others: int, spill: Spill | None,
              spilled: dict[str, str]) -> str:
    """The outputs, each cut to a fair share of `room`: a short one leaves
    what it does not use to the others. `others`: what is kept free of it for
    those that come later. That makes these shorter, but none is left out for it
    as long as there is something to read of each."""
    if not sections:
        return ""
    fits = max(1, room // MIN_SHARE - 1)
    least = LEAST if spill is None else LEAST_WITH_FILES
    sizes = [len(one.frame) + len(one.text) + 1 for one in sections]
    shares = _shares(sizes, room - others)
    readable = all(share >= min(size, least) for share, size in zip(shares, sizes, strict=True))
    enough = room if readable else room - others
    room -= others
    left_out = ""
    if len(sections) > fits and sum(sizes) > enough:
        rest = sections[fits:]
        # Several outputs in one file need our lines between them, there too.
        kept = _keep("\n".join(one.frame + _safe(one.text) for one in rest), spill)
        if kept:
            spilled.update((one.name, kept) for one in rest)
        what = "all of them" if all(one.whole for one in rest) else "what there is of them"
        left_out = (f"\n== {len(rest)} more outputs do not fit; "
                    + (f"{what}: {kept}\n" if kept else "they were not kept\n"))
        sections = sections[:fits]
        room -= len(left_out)
    texts = [_safe(one.text) for one in sections]
    shares = _shares([len(one.frame) + len(text) + 1 for one, text
                      in zip(sections, texts, strict=True)], room)
    out = []
    for one, text, share in zip(sections, texts, shares, strict=True):
        body = text if text.endswith("\n") else text + "\n"
        if len(one.frame) + len(body) > share:
            body = _cut(one, text, share - len(one.frame), spill, spilled)
        out.append(one.frame + body)
    return "".join(out) + left_out


def _size(sections: list[_Section]) -> int:
    return sum(len(one.frame) + len(one.text) + 1 for one in sections)


def _least(sections: list[_Section]) -> int:
    """What is kept free for them: enough for one, or for a line that says where they are."""
    return min(_size(sections), MIN_SHARE)


def _shares(sizes: list[int], room: int) -> list[int]:
    shares = [0] * len(sizes)
    todo = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
    while todo:
        fair = room // len(todo)
        i = todo.pop(0)
        shares[i] = min(sizes[i], fair)
        room -= shares[i]
    return shares


def _keep(text: str, spill: Spill | None) -> str | None:
    return spill(text) if spill is not None else None


def _cut(one: _Section, text: str, most: int, spill: Spill | None, spilled: dict[str, str]) -> str:
    """The start and the end of `text`, whole lines where possible, and where
    the rest is. The file has the output as it was."""
    kept = _keep(one.text, spill)
    where = "the rest was not kept"
    if kept:
        spilled[one.name] = kept
        where = (f"all of it: {kept}" if one.whole
                 else f"not all of it, but {len(one.text):,} characters: {kept}")
    marker = f"[... {{}} characters cut; {where} ...]\n"
    room = most - len(marker) - 16  # the number, two newlines, a space
    if room < 40:
        return (marker.format(f"{len(text):,}"))[:max(0, most)]
    front, back = text[:room - room // 2], text[-(room // 2):]
    if (at := front.rfind("\n")) > len(front) // 2:
        front = front[:at]
    if 0 <= (at := back.find("\n")) < len(back) // 2:
        back = back[at + 1:]
    gone = len(text) - len(front) - len(back)
    end = "" if back.endswith("\n") else "\n"
    return f"{front}\n{marker.format(f'{gone:,}')}{_safe(back)}{end}"
