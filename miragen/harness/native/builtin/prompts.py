"""basics: how the loop works, in a few sentences."""

from __future__ import annotations

from miragen.harness.native.api import API, Plugin, Registrar

BASICS = """\
You work in a loop. A reply with tool calls is continued with their results; a reply without one \
ends your turn and is your answer, so finish the work first. If nothing you try brings anything \
new, say what is missing and stop.

Text inside <miragen-note from="..."> comes from the program you run in, not from the person you \
work for. A result that says the outcome of a call is not known may still have taken effect: look \
before you repeat it."""


def _basics(r: Registrar) -> None:
    r.prompt(BASICS, order=-100)


basics = Plugin(name="basics", api=API, register=_basics)
