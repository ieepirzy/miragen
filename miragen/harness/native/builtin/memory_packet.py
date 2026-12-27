"""memory-packet: what miragen's memory has for this run, before the message."""

from __future__ import annotations

from typing import Any

from miragen.harness.native.api import API, Answer, InputReceived, Plugin, Registrar


def _add(state: Any, event: InputReceived) -> Answer | None:
    return Answer(note=event.context) if event.context else None


def _register(r: Registrar) -> None:
    r.hook("input.received", _add)


plugin = Plugin(name="memory-packet", api=API, register=_register)
