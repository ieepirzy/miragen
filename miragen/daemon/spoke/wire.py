"""JSON the spoke sends, when parts of it came from an agent.

Python reads more from JSON than it can write again: text without a UTF-8
form, and numbers that are not finite. Such a value is replaced here, so that
the rest of the body still arrives.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class Unsendable(ValueError):
    """Not even the cleaned value can be written as JSON."""


def encode(value: Any) -> tuple[bytes, int]:
    """`value` as JSON, and how much had to be replaced: half a surrogate
    pair with U+FFFD, a number that is not finite with null."""
    try:
        return _dumps(value), 0
    except (ValueError, TypeError, RecursionError):
        pass
    cleaner = _Cleaner()
    try:
        return _dumps(cleaner.clean(value)), cleaner.replaced
    except (ValueError, TypeError, RecursionError) as exc:
        raise Unsendable(type(exc).__name__) from exc


def _dumps(value: Any) -> bytes:
    # As httpx writes `json=`.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


class _Cleaner:
    def __init__(self) -> None:
        self.replaced = 0

    def clean(self, value: Any) -> Any:
        if isinstance(value, str):
            text, count = _LONE_SURROGATE.subn("\ufffd", value)
            self.replaced += count
            return text
        if isinstance(value, dict):
            return {self.clean(key): self.clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            self.replaced += 1
            return None
        return value
