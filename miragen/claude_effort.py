"""The reasoning effort a profile names for Claude Code: ``Thinking: {effort: …}``, the
field an API model takes it from too."""

from __future__ import annotations

import re
from typing import Any

LEVELS = ("low", "medium", "high", "xhigh", "max")
_WITHOUT_XHIGH = ("low", "medium", "high", "max")
# The first version of each family with every level, and with every level but xhigh
# (code.claude.com/docs/en/model-config, "Adjust effort level"). Older ones have none.
_EVERY_LEVEL = {"opus": (4, 7), "sonnet": (5, 0), "haiku": (5, 5), "fable": (0, 0)}
_SOME_LEVELS = {"opus": (4, 6), "sonnet": (4, 6)}
_ID = re.compile(r"claude-(opus|sonnet|haiku|fable)-(\d+)(?:-(\d{1,2}))?(?!\d)")
_OLD_ID = re.compile(r"claude-\d")


def levels_of(model: str) -> tuple[str, ...]:
    """The levels a Claude Code model takes. An alias means a current model, and a name
    that is not known here is taken for a newer one: both have every level."""
    if _OLD_ID.match(model):
        return ()
    if (found := _ID.match(model)) is None:
        return LEVELS
    family, version = found[1], (int(found[2]), int(found[3] or 0))
    if version >= _EVERY_LEVEL[family]:
        return LEVELS
    return _WITHOUT_XHIGH if version >= _SOME_LEVELS.get(family, (99, 0)) else ()


def profile_effort(model: str, capabilities: list[str | dict] | None) -> str | None:
    """The level these capabilities name for this Claude Code model. None: none of them
    does, and Claude Code decides. ValueError: one that it can't run at."""
    given: list[Any] = []
    for entry in capabilities or []:
        if entry == "Thinking":
            given.append(None)
        elif isinstance(entry, dict) and "Thinking" in entry:
            given.append(entry["Thinking"])
    if not given:
        return None
    if len(given) > 1:
        raise ValueError("the Thinking capability appears more than once")
    config = given[0]
    if not isinstance(config, dict) or set(config) != {"effort"}:
        raise ValueError(
            "with a claude-code: model the Thinking capability names the effort and nothing "
            "else: {Thinking: {effort: medium}}")
    levels = levels_of(model)
    if not levels:
        raise ValueError(f"{model} takes no effort level: leave the Thinking capability out")
    if config["effort"] not in levels:
        raise ValueError(
            f"Thinking: {config['effort']!r} is not an effort level of "
            f"{model or 'Claude Code'} (one of {', '.join(levels)})")
    return config["effort"]
