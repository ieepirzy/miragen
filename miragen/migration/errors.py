"""Why a step of a migration did not happen. The messages are for people and for
callers of the API; they name files and settings, never content."""

from __future__ import annotations

from collections.abc import Sequence


class MigrationError(Exception):
    pass


class CannotCarry(MigrationError):
    """This cannot move, or a bundle is not what it says it is."""


def quoted(names: Sequence[str], *, most: int = 5, longest: int = 60) -> str:
    """Names that somebody else chose, for a message: short, and in plain ASCII."""
    shown = [ascii(name if len(name) <= longest else name[:longest] + "...")
             for name in names[:most]]
    return ", ".join(shown) + (f" and {len(names) - most} more" if len(names) > most else "")
