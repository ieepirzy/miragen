"""Why a step of a migration did not happen. The messages are for people and for
callers of the API; they name files and settings, never content."""

from __future__ import annotations

import time
from collections.abc import Sequence


class MigrationError(Exception):
    pass


class CannotCarry(MigrationError):
    """This cannot move, or a bundle is not what it says it is."""


class Busy(MigrationError):
    """Something runs that must not be interrupted. Trying again later helps."""


class NotHere(MigrationError):
    """This runtime may not run the instance, now or for good."""

    code = "instance_suspended"
    retry_after_s: int | None = 30  # None: trying again changes nothing

    def __init__(self, message: str, **more: str) -> None:
        super().__init__(message)
        self.answer = {"error": self.code, "message": message, **more}


class RanOut(NotHere):
    """A suspend whose time is over. The next turn ends it."""


class Unclear(NotHere):
    """And nobody knows who may: a person has to look. Until then no answer that asks to
    try again, or a hub would send the turn for ever."""

    code = "instance_unclear"
    retry_after_s = None


class Waits(NotHere):
    """It has arrived, and a person or a driver has to go on with the move."""

    code = "instance_waiting"
    retry_after_s = None


class HandedOver(NotHere):
    code = "instance_moved"
    retry_after_s = None


def quoted(names: Sequence[str], *, most: int = 5, longest: int = 60) -> str:
    """Names that somebody else chose, for a message: short, and in plain ASCII."""
    shown = [ascii(name if len(name) <= longest else name[:longest] + "...")
             for name in names[:most]]
    return ", ".join(shown) + (f" and {len(names) - most} more" if len(names) > most else "")


def in_time(deadline: float, what: str) -> None:
    if time.monotonic() >= deadline:
        raise CannotCarry(f"{what} took too long")
