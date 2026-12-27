"""The result of a graph as the model reads it, and as the host stores it.

The text is a function of the graph and of what its calls returned, nothing
else: no times, durations, run ids or counters. The same calls with the same
results give the same bytes, so the text does not disturb a prompt cache.
Everything that varies is in `to_dict()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graph_exec import refs
from graph_exec.engine import CallRun, GraphRun, NodeRun, one_line
from graph_exec.protocol import Spill

# The order the statuses are listed in: what needs attention first.
_LISTED = ("failed", "timeout", "unknown", "denied", "cancelled", "skipped", "ok")
_NAMES = {"unknown": "cut off while it ran"}
MIN_SHARE = 400  # characters: a smaller piece of an output is not worth its header


@dataclass(frozen=True)
class GraphResult:
    ok: bool  # every node succeeded, or was skipped because of its own condition
    text: str
    run: GraphRun
    spilled: dict[str, str]  # "node" or "node[2]" -> where its whole output is

    def to_dict(self) -> dict[str, Any]:
        """For the host's records: times, digests, sizes. Arguments and
        outputs are left out; the host's own record of each call has them."""
        run = self.run
        return {
            "graph_id": run.graph_id,
            "ok": self.ok,
            "duration_ms": _ms(run.began, run.over),
            "nodes": [{
                "id": node.node.id, "tool": node.node.tool, "status": node.status,
                "reason": node.reason,
                "calls": [{
                    "index": call.index, "args_digest": call.args_digest, "status": call.status,
                    "outcome": call.outcome,
                    "output_chars": call.output_chars, "kept_chars": len(call.text),
                    "spilled": self.spilled.get(_name(node, call)),
                    "start_ms": _ms(run.began, call.started),
                    "duration_ms": _ms(call.started, call.ended),
                } for call in node.calls],
            } for node in run.nodes],
        }


def _ms(start: float | None, end: float | None) -> float | None:
    return None if start is None or end is None else round((end - start) * 1000, 1)


def render(run: GraphRun, spill: Spill | None = None) -> GraphResult:
    most = run.limits.result_chars
    head = _summary(run.nodes, most // 2)
    sections = [(_title(node, call), body, _name(node, call))
                for node in run.nodes for call in node.calls
                if (node.node.show or call.status != "ok") and (body := _said(call))]
    spilled: dict[str, str] = {}
    body = _sections(sections, most - len(head), spill, spilled)
    ok = run.stopped is None and all(node.status in ("ok", "skipped") for node in run.nodes)
    # Half a surrogate pair (JSON can hold one) could not be sent as UTF-8.
    text = (head + body).encode("utf-8", "replace").decode("utf-8")
    return GraphResult(ok=ok, text=text, run=run, spilled=spilled)


def _name(node: NodeRun, call: CallRun) -> str:
    return node.node.id if call.index is None else f"{node.node.id}[{call.index}]"


def _title(node: NodeRun, call: CallRun) -> str:
    return f"{_name(node, call)}{' ' + call.label if call.label else ''}"


def _said(call: CallRun) -> str:
    """What there is to show of a call beside its status."""
    if call.status == "denied" and call.label:
        # The model has not seen what the references became, and it may have
        # to make this call by itself.
        args = f"args: {refs.dumps(call.args)}"
        return args if call.text.strip() in ("", call.reason) else f"{args}\n{call.text}"
    if call.index is None and call.text.strip() == call.reason:
        return ""  # the status line says it
    return call.text


def _summary(nodes: list[NodeRun], most: int) -> str:
    """Every node's status. It comes before any output, so an output that
    imitates it cannot pass for it. Reasons are shortened, then left out,
    when there are too many of them; a status never is."""
    for reason in (200, 80, 0):
        text = _statuses(nodes, reason)
        if len(text) <= most:
            break
    return text


def _statuses(nodes: list[NodeRun], reason: int) -> str:
    out = []
    for status in _LISTED:
        found = [node for node in nodes if node.status == status]
        name = _NAMES.get(status, status)
        if reason and status != "ok":
            for why in dict.fromkeys(node.reason for node in found):
                ids = ", ".join(node.node.id for node in found if node.reason == why)
                out.append(f"{name}: {ids}" + (f" ({one_line(why, reason)})" if why else ""))
        elif found:
            out.append(f"{name}: "
                       + ", ".join(node.node.id + (_note(node) if reason else "") for node in found))
    return "\n".join(out) + "\n"


def _note(node: NodeRun) -> str:
    notes = []
    if node.node.each is not None:
        notes.append(f"{len(node.calls)} calls")
    if node.left_out:
        notes.append(f"{node.left_out} more items were NOT run")
    if any(call.cut for call in node.calls):
        notes.append("output cut")
    if not node.text:
        if node.calls:
            notes.append("no output")
    elif not node.node.show:
        notes.append(f"{node.text.count(chr(10)) + 1} lines hidden")
    return f" ({', '.join(notes)})" if notes else ""


def _sections(sections: list[tuple[str, str, str]], room: int, spill: Spill | None,
              spilled: dict[str, str]) -> str:
    """The outputs, each cut to a fair share of `room`: a short one leaves
    what it does not use to the others."""
    if not sections:
        return ""
    fits = max(1, room // MIN_SHARE - 1)
    left_out = ""
    if len(sections) > fits:
        rest = sections[fits:]
        kept = _keep("\n".join(f"\n== {title}\n{text}" for title, text, _ in rest), spill)
        if kept:
            spilled.update((name, kept) for _, _, name in rest)
        left_out = (f"\n== {len(rest)} more outputs do not fit; "
                    + (f"all of them: {kept}\n" if kept else "they were not kept\n"))
        sections = sections[:fits]
        room -= len(left_out)
    framed = [f"\n== {title}\n" for title, _, _ in sections]
    shares = _shares([len(frame) + len(text) + 1 for frame, (_, text, _)
                      in zip(framed, sections, strict=True)], room)
    out = []
    for frame, share, (_, text, name) in zip(framed, shares, sections, strict=True):
        body = text if text.endswith("\n") else text + "\n"
        if len(frame) + len(body) > share:
            body = _cut(text, share - len(frame), spill, spilled, name)
        out.append(frame + body)
    return "".join(out) + left_out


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


def _cut(text: str, most: int, spill: Spill | None, spilled: dict[str, str], name: str) -> str:
    """The start and the end of `text`, whole lines where possible, and
    where the rest is."""
    kept = _keep(text, spill)
    if kept:
        spilled[name] = kept
    where = f"all of it: {kept}" if kept else "the rest was not kept"
    marker = f"[... {{}} characters cut; {where} ...]\n"
    room = most - len(marker) - 12  # the number, two newlines
    if room < 40:
        return (marker.format(f"{len(text):,}"))[:max(0, most)]
    front, back = text[:room - room // 2], text[-(room // 2):]
    if (at := front.rfind("\n")) > len(front) // 2:
        front = front[:at]
    if 0 <= (at := back.find("\n")) < len(back) // 2:
        back = back[at + 1:]
    gone = len(text) - len(front) - len(back)
    end = "" if back.endswith("\n") else "\n"
    return f"{front}\n{marker.format(f'{gone:,}')}{back}{end}"
