"""Example data for `miragen-console --demo`: the UI with no miragend running.

Everything here is invented and the UI labels it as example data. One run
grows while you watch (a step every few seconds, looping), so the tail can
be seen live. Approving or denying the example approval only changes this
process's memory.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta

from miragen.console.sources import SourceError

_T0 = time.time()
_STEP_S = 4.0


def _iso(seconds_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds_ago)).isoformat()


def _call(name: str, status: str = "completed", **args) -> dict:
    return {"type": "item.completed",
            "item": {"type": "tool_call", "name": name, "args": json.dumps(args), "status": status}}


def _message(text: str) -> dict:
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


_LIVE_SCRIPT = [
    _call("mcp__github__list_pull_requests", state="open", label="needs-review"),
    _call("mcp__github__get_pull_request", number=212),
    _call("mcp__miragen__shell", command="git diff origin/main...pr-212 --stat"),
    _call("mcp__fs__read_file", path="miragen/harness/gateway.py"),
    _call("mcp__fs__search_files", pattern="_record(", path="miragen/"),
    _call("mcp__fs__read_file", path="tests/test_gateway.py"),
    _call("mcp__miragen__shell", command="uv run pytest tests/test_gateway.py -q"),
    _call("mcp__miragen__shell", command="uv run pytest tests/ -q -x", status="failed"),
    _call("mcp__fs__read_file", path="tests/test_events.py"),
    _call("mcp__fs__edit_file", path="miragen/events.py"),
    _call("mcp__fs__edit_file", path="tests/test_events.py"),
    _call("mcp__miragen__shell", command="uv run pytest tests/test_events.py -q"),
    _call("mcp__miragen__shell", command="uv run pytest tests/ -q"),
    _call("mcp__miradesign__post", kind="update", body="Review of #212 ready: one fix pushed."),
    _call("mcp__github__create_review", number=212, event="COMMENT"),
    _message("Reviewed #212. The gateway change is sound; one test assumed a single writer per "
             "file and failed under two runs at once, so I pushed a fix to the test. "
             "Left a comment on the PR with the details."),
    {"type": "turn.completed", "usage": {"input_tokens": 48210, "output_tokens": 3120}},
]

_TRIAGE = [
    _call("mcp__mail__list_messages", folder="inbox", unread=True),
    _call("mcp__mail__get_message", id="m-1841"),
    _call("mcp__mail__get_message", id="m-1842"),
    _call("mcp__miradesign__propose", title="Reply to the removal quote for Kallio"),
    _call("mcp__miragen__ask_human", question="Archive the two newsletters?"),
    {"type": "intervention.requested", "question": "Archive the two newsletters?"},
    {"type": "intervention.answered", "answer": "yes"},
    _call("mcp__mail__move_message", id="m-1843", folder="archive"),
    _message("Triaged 3 unread: one quote request proposed as a work item, two newsletters "
             "archived on your answer."),
    {"type": "turn.completed", "usage": {"input_tokens": 9120, "output_tokens": 640}},
]

_SCOUT = [
    _call("WebSearch", query="pydantic-ai hooks tool_execute ordering"),
    _call("WebFetch", url="https://ai.pydantic.dev/hooks/"),
    _call("mcp__memory__memory_recall", query="pydantic-ai hooks"),
    _message("The tool_execute hook wraps the call, so an outer hook sees denials from an inner "
             "approval gate."),
    {"type": "turn.failed", "error": {"message": "budget reached before the summary was saved"}},
]


def _seq(events: list[dict]) -> list[dict]:
    return [{**e, "seq": i + 1, "schema": "miragen/run-event/v1", "ts": _iso((len(events) - i) * 9)}
            for i, e in enumerate(events)]


class DemoSources:
    mode = "demo"

    def __init__(self) -> None:
        self._approvals = [{
            "agent": "nightly-pr-review", "source": "local",
            "request_id": "3f2a9c1e-demo", "tool_name": "mcp__github__merge_pull_request",
            "tool_args": {"number": 209, "merge_method": "squash"},
            "created_at": _iso(140), "expires_at": _iso(-760), "delivery": "blocking",
        }]

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _live() -> tuple[int, int]:
        """(loop number, steps so far). Each loop is a new run, so the run that
        just finished stays finished: the whole script, a pause, then again."""
        ticks = int((time.time() - _T0) / _STEP_S)
        length = len(_LIVE_SCRIPT) + 6
        return ticks // length, min(len(_LIVE_SCRIPT), ticks % length + 4)

    def _runs(self) -> dict[tuple[str, str], list[dict]]:
        loop, live_n = self._live()
        live_done = live_n >= len(_LIVE_SCRIPT)
        return {
            ("local", "nightly-pr-review"): [
                {"run_id": f"a81c{loop:08x}", "agent_name": "nightly-pr-review", "trigger": "schedule",
                 "status": "succeeded" if live_done else "running", "instance": "default",
                 "prompt_preview": "Review open PRs labelled needs-review.",
                 "started_at": _iso(live_n * 9 + 20), "finished_at": _iso(1) if live_done else None,
                 "executor": "claude-code", "model": "claude-sonnet-5-5",
                 "_events": _seq(_LIVE_SCRIPT[:live_n])},
                {"run_id": "77d03b91aa10", "agent_name": "nightly-pr-review", "trigger": "schedule",
                 "status": "succeeded", "instance": "default",
                 "prompt_preview": "Review open PRs labelled needs-review.",
                 "started_at": _iso(86400), "finished_at": _iso(86100), "duration_s": 300,
                 "executor": "claude-code", "model": "claude-sonnet-5-5",
                 "_events": _seq(_LIVE_SCRIPT)},
            ],
            ("local", "inbox-triage"): [
                {"run_id": "c4e8f1029b3d", "agent_name": "inbox-triage", "trigger": "watch",
                 "status": "succeeded", "instance": "ilari",
                 "prompt_preview": "New mail in inbox (3).", "started_at": _iso(1800),
                 "finished_at": _iso(1700), "duration_s": 100, "executor": "pydantic-ai",
                 "model": "claude-haiku-5-5", "_events": _seq(_TRIAGE)},
            ],
            ("remote", "research-scout"): [
                {"run_id": "e19a77c0b5f2", "agent_name": "research-scout", "trigger": "http",
                 "status": "failed", "instance": "default",
                 "prompt_preview": "How do pydantic-ai hooks order around the approval gate?",
                 "started_at": _iso(5400), "finished_at": _iso(5280), "duration_s": 120,
                 "error": "budget reached before the summary was saved",
                 "executor": "grok-build", "model": "grok-5", "_events": _seq(_SCOUT)},
            ],
        }

    async def overview(self) -> dict:
        runs = self._runs()
        live = runs[("local", "nightly-pr-review")][0]["status"] == "running"
        return {
            "mode": self.mode,
            "sources": [
                {"id": "miragend", "label": "miragend", "status": "ok", "detail": "example data"},
                {"id": "remote", "label": "Remote agents", "status": "ok", "detail": "2 connected"},
                {"id": "sessions", "label": "External sessions", "status": "ok", "detail": "2 known"},
            ],
            "agents": [
                {"id": "local:nightly-pr-review", "source": "local", "name": "nightly-pr-review",
                 "status": "running", "mode": "scheduled", "model": "claude-sonnet-5-5",
                 "harness": "claude-code", "busy": live, "started_at": _iso(7200), "can_act": True},
                {"id": "local:inbox-triage", "source": "local", "name": "inbox-triage",
                 "status": "running", "mode": "watch", "model": "claude-haiku-5-5",
                 "harness": "pydantic-ai", "busy": False, "started_at": _iso(90000), "can_act": True},
                {"id": "local:booking-relay", "source": "local", "name": "booking-relay",
                 "status": "exited", "mode": "interactive", "model": "gpt-5.5", "harness": "codex",
                 "busy": False, "started_at": None, "can_act": True},
                {"id": "remote:research-scout", "source": "remote", "name": "research-scout",
                 "status": "online", "agent": "research-scout", "harness": "grok-build",
                 "mode": "", "model": "grok-5", "busy": False, "can_act": False},
                {"id": "remote:desk-mac", "source": "remote", "name": "desk-mac",
                 "status": "offline", "mode": "", "model": "", "busy": False, "can_act": False},
            ],
            "sessions": [
                {"key": "claude-code:7f1c", "harness": "claude-code", "state": "active",
                 "cwd": "~/code/miragen", "host": "this machine", "remote": False,
                 "counters": {"prompts": 6, "turns": 6, "tool_failures": 1, "memory_writes": 2},
                 "first_prompt": "Fix the flaky gateway test", "last_seen_at": _iso(40)},
                {"key": "codex:a02e", "harness": "codex", "state": "idle",
                 "cwd": "~/code/mirarun", "host": "this machine", "remote": False,
                 "counters": {"prompts": 2, "turns": 2, "tool_failures": 0, "memory_writes": 0},
                 "first_prompt": "Explain the projector", "last_seen_at": _iso(3600)},
            ],
            "approvals": list(self._approvals),
        }

    def _find(self, source: str, agent: str) -> list[dict]:
        runs = self._runs().get((source, agent))
        if runs is None:
            raise SourceError("not found", 404)
        return runs

    async def runs(self, source: str, agent: str, limit: int) -> dict:
        runs = [{k: v for k, v in r.items() if k != "_events"} for r in self._find(source, agent)]
        return {"count": len(runs[:limit]), "runs": runs[:limit]}

    async def run(self, source: str, agent: str, run_id: str) -> dict:
        for r in self._find(source, agent):
            if r["run_id"] == run_id:
                calls = [e["item"] for e in r["_events"] if e.get("item", {}).get("type") == "tool_call"]
                return {**{k: v for k, v in r.items() if k != "_events"},
                        "tool_call_count": len(calls),
                        "tool_call_failures": sum(c["status"] == "failed" for c in calls)}
        raise SourceError("not found", 404)

    async def events(self, source: str, agent: str, run_id: str, after: int) -> list[dict]:
        for r in self._find(source, agent):
            if r["run_id"] == run_id:
                return [e for e in r["_events"] if e["seq"] > after]
        raise SourceError("not found", 404)

    async def resolve_approval(self, agent: str, request_id: str, approved: bool,
                               note: str | None) -> dict:
        for pending in self._approvals:
            if pending["agent"] == agent and pending["request_id"] == request_id:
                self._approvals.remove(pending)
                return {"resolved": True}
        raise SourceError("already answered or expired", 404)
