"""What the model is sent, made from the log; and changes to it.

The view is a list of entry ids. An edit, whoever makes it, is checked as a
whole and then either taken over or refused; the log itself never changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from miragen.harness.native.api import Entry, Message
from miragen.harness.native.log import Log, Story


class BadEdit(ValueError):
    """An edit of the view that cannot be used, and why."""


# How a note looks to the model. The mark is defused in what a plugin, a tool or
# the user writes, so that nobody can fake a note or close one.
_MARK = "miragen-note"


# A model reads what only looks like the mark as one too: with a dash of another
# kind, say, or something invisible in it.
_LOOKS_LIKE_IT = re.compile(
    r"[<＜](?=[\W_]{0,9}" + r"[\W_]{0,3}".join("miragennote") + ")", re.IGNORECASE)


def defused(value: Any) -> Any:
    """A JSON value from outside, with no text in it that looks like a note."""
    if isinstance(value, dict):
        return {defused(key): defused(of) for key, of in value.items()}
    if isinstance(value, list):
        return [*map(defused, value)]
    return _LOOKS_LIKE_IT.sub("<_", value) if isinstance(value, str) else value


def _as_note(entry: Entry) -> str:
    return f'<{_MARK} from="{entry.source}">\n{defused(entry.text)}\n</{_MARK}>'


class Conversation:
    """The view as messages. Made once and then added to, until it is edited."""

    def __init__(self) -> None:
        self._ids: list[int] = []
        self._messages: list[Message] = []

    def of(self, log: Story) -> tuple[Message, ...]:
        if log.view[:len(self._ids)] != self._ids:
            self._ids, self._messages = [], []
        _add(self._messages, log, log.view[len(self._ids):])
        self._ids = list(log.view)
        return tuple(self._messages)


def _add(out: list[Message], log: Story, ids: Iterable[int]) -> None:
    """The entries as messages, after those that are there. A note after a tool
    result travels as part of that result, any other as a user message."""
    given = log.given
    for entry_id in ids:
        e = log.entries[entry_id]
        if e.role == "note" and out and out[-1].role == "tool":
            out[-1] = replace(out[-1], text=f"{out[-1].text}\n\n{_as_note(e)}")
        elif e.role == "note":
            out.append(Message(role="user", text=_as_note(e)))
        elif e.role == "assistant":
            raw, kind = log.raws.get(entry_id, (None, ""))
            out.append(Message(
                role="assistant", text=e.text, raw=raw, raw_kind=kind,
                calls=tuple(replace(c, id=given.get(c.id, c.id)) for c in e.calls)))
        elif e.role == "tool":
            out.append(Message(role="tool", text=defused(e.text), tool=e.tool, ok=e.ok,
                               call_id=given.get(e.call_id, e.call_id)))
        else:
            out.append(Message(role="user", text=defused(e.text)))


def apply_edit(log: Log, items: Any, *, task: int, by: str) -> bool:
    """Take over an edited view. Raises BadEdit and changes nothing when it
    cannot be used; returns whether anything changed."""
    plan = _checked(log, items, task)
    if plan == [{"id": i} for i in log.view]:
        return False
    ids = []
    for item in plan:
        if "id" not in item:
            ids.append(log.entry("note", item["text"], source=by, joins=False))
        elif "text" in item:
            ids.append(log.edited(item["id"], item["text"], by))
        else:
            ids.append(item["id"])
    log.append("view", ids=ids, by=by)
    return True


def _checked(log: Log, items: Any, task: int) -> list[dict[str, Any]]:
    if not isinstance(items, Sequence) or isinstance(items, str):
        raise BadEdit("the view must be a list")
    plan: list[dict[str, Any]] = []
    kept: list[Entry | None] = []
    used: set[int] = set()
    for at, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise BadEdit(f"item {at} is not an object")
        text = item.get("text")
        if text is not None and not isinstance(text, str):
            raise BadEdit(f"item {at}: text must be a string")
        if "id" not in item:
            if item.get("role") != "note" or not text or set(item) != {"role", "text"}:
                raise BadEdit(f"item {at}: something new must be exactly "
                              '{"role": "note", "text": "..."}')
            plan.append({"text": text})
            kept.append(None)
            continue
        if type(item["id"]) is not int or set(item) - {"id", "text"}:
            raise BadEdit(f"item {at}: only an `id`, which is a number, and `text` can be given")
        if (entry := log.entries.get(item["id"])) is None:
            raise BadEdit(f"item {at}: no entry {item['id']}")
        if entry.id in used:
            raise BadEdit(f"entry {entry.id} is in it twice")
        used.add(entry.id)
        changed = text is not None and text != entry.text
        if changed and (entry.role == "user" or entry.source == "approver"):
            raise BadEdit(f"entry {entry.id} is a person's: it can be dropped, not rewritten")
        plan.append({"id": entry.id, "text": text} if changed else {"id": entry.id})
        kept.append(entry)
    if task not in used:
        raise BadEdit(f"entry {task} is the current task and must stay")
    _check_calls(kept)
    return plan


def _check_calls(kept: list[Entry | None]) -> None:
    """Every call is followed by its results, before anything else is said.
    Notes may stand after a result: they are sent as part of it."""
    waiting: list[str] = []
    after_result = False
    for entry in kept:
        role = entry.role if entry is not None else "note"
        if entry is not None and role == "tool":
            if entry.call_id not in waiting:
                raise BadEdit(f"entry {entry.id} is a result without its call before it")
            waiting.remove(entry.call_id)
            after_result = True
            continue
        if waiting and not (role == "note" and after_result):
            break
        if entry is not None and role == "assistant":
            waiting = [c.id for c in entry.calls]
        after_result = after_result and role == "note"
    if waiting:
        raise BadEdit(f"the result of call {waiting[0]} must stay with the call")
