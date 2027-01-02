"""What a turn checks before anything is sent to the model, and how the result
is recorded (docs/design/harnesses.md, "Preflight").

Only the agent's own process has its network, credential and tools, so the
checks are made here. A control plane records the result: the
`preflight.completed` event, and EXIT_PREFLIGHT on the run that failed.

Nothing in here may hold an error's own text: it can name an address, a path
or a credential. A reason is a word from REASONS.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from miragen.harness.base import EXIT_PREFLIGHT

Result = Literal["passed", "failed", "skipped", "unknown"]

REASONS = frozenset({
    # a tool server
    "unreachable",      # no connection, or an answer that is not a list of tools
    "refused",          # it said 401 or 403 to this turn's credential
    "no_credential",    # the sign-in for it gave no credential
    "timeout",
    "no_tools",         # it answered, and has none for this turn
    "tools_missing",    # it lacks names of `allowed_tools`
    "list_incomplete",  # its list doesn't end, so what is on it isn't known
    "name_taken",       # another server or a local tool has an allowed tool's name
    "listed_recently",  # not asked in this turn: it answered minutes ago
    "not_configured",   # optional, and left out: its credential is not set
    # the harness, and servers it has from elsewhere
    "none_required",
    "not_connected",
    "status_unreadable",
    "needs_auth",
    "pending",
    "disabled",
    "not_checked",      # the preflight ended first
})

# What the event holds at most.
CHECKS_MAX = 50
MISSING_MAX = 20
NAME_MAX = 80


@dataclass(frozen=True)
class Check:
    """One check of one thing. `required`: the agent should not be without it."""

    check: str
    result: Result
    reason: str | None = None
    server: str | None = None
    required: bool = True
    duration_ms: int | None = None
    missing: tuple[str, ...] = ()  # names of `allowed_tools` that the agent lacks

    def __post_init__(self) -> None:
        if (self.reason is None) != (self.result == "passed") or not (
                self.reason is None or self.reason in REASONS):
            raise ValueError(f"a check that is {self.result} with the reason {self.reason!r}")

    def entry(self) -> dict[str, Any]:
        out: dict[str, Any] = {"check": self.check}
        if self.server is not None:
            out["server"] = self.server[:NAME_MAX]
        out |= {"required": self.required, "result": self.result, "reason": self.reason,
                "duration_ms": self.duration_ms}
        if self.missing:
            out["missing"] = [name[:NAME_MAX] for name in self.missing[:MISSING_MAX]]
        return out

    def words(self) -> str:
        """For the run's error."""
        missing = f": {', '.join(self.missing[:MISSING_MAX])}" if self.missing else ""
        return f"{self.server or self.check} ({self.reason}{missing})"


def failed(checks: Iterable[Check]) -> list[Check]:
    """The checks of what the agent should not be without that failed."""
    return [c for c in checks if c.required and c.result == "failed"]


def overall(checks: Iterable[Check]) -> Result:
    """`unknown` if a required check is, so that it never reads as passed."""
    results = {c.result for c in checks if c.required}
    for result in ("failed", "unknown", "passed"):
        if result in results:
            return result  # type: ignore[return-value]
    return "skipped"


def event(checks: list[Check], duration_s: float, *, started: bool) -> dict[str, Any]:
    """The `preflight.completed` event. `started`: whether the turn went on,
    because a harness may start one although a check failed. Required checks
    come first, so that the limit never leaves out the one that failed."""
    ordered = sorted(checks, key=lambda c: (not c.required, c.result != "failed"))
    return {"type": "preflight.completed", "result": overall(checks), "started": started,
            "duration_ms": round(duration_s * 1000),
            "checks": [c.entry() for c in ordered[:CHECKS_MAX]],
            "omitted": max(0, len(ordered) - CHECKS_MAX)}


def not_started(error: type[Exception], message: str) -> Exception:
    """A harness's own error for a turn that its preflight did not let start."""
    exc = error(f"{message}; no turn was started")
    exc.exit_reason = EXIT_PREFLIGHT  # type: ignore[attr-defined]
    return exc
