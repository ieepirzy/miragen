"""What one kind of agent keeps of an instance, and where it looks for it
(docs/design/instance-migration.md, "What a harness has to offer").

The steps of a move know only this much. They take the parts out of the agent's sight and
bring them back, and by its sha256 they tell if a part is the one that a record speaks of.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from miragen.migration import disk
from miragen.migration.bundle import HISTORY, SAVES


class Slot(Protocol):
    """One part, at the place where the agent looks for it. `hide` and `put` go through
    `disk`, never overwrite, and leave the part in one of the two places when they are
    cut short."""

    def sha256(self) -> str | None:
        """None: it is not there."""

    def hide(self, to: Path) -> None: ...

    def put(self, source: Path) -> None: ...


class Keeps(Protocol):
    """By the names that the parts have in a bundle."""

    # The conversation itself is the first. It goes out of sight first and comes back last.
    parts: tuple[str, ...]

    def slots(self, instance: str) -> dict[str, Slot]: ...


class Plain:
    """A part that is a file with a place of its own."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def sha256(self) -> str | None:
        return sha256(self.path)

    def hide(self, to: Path) -> None:
        disk.move(self.path, to)

    def put(self, source: Path) -> None:
        disk.move(source, self.path)


class Messages:
    """The model tier: miragen itself stores the conversation."""

    parts = (HISTORY, SAVES)

    def __init__(self, histories: Path) -> None:
        self.histories = histories

    def slots(self, instance: str) -> dict[str, Slot]:
        return {HISTORY: Plain(self.histories / f"{instance}.json"),
                SAVES: Plain(self.histories / f"{instance}.runs.jsonl")}


def sha256(path: Path) -> str | None:
    try:
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except FileNotFoundError:
        return None
