"""The memory bridge's MCP servers over stdio, on seeded fixture data, for
Tyyni's MCP response budget gate (.tyyni/mcp-budget.json,
qa/mcp-budget/contract.json, .github/workflows/mcp-budget.yml).

    python ci/mcp_stdio.py bridge   # miragend's /mcp (build_bridge_mcp)
    python ci/mcp_stdio.py memory   # a run's /mcp/memory (build_memory_mcp)

Both run on the plane the tests use (tests/test_sessions_plane.py Harness):
the in-process ephemeral Loimi memory service and the fake artifact store,
in a temporary directory. No network, no credentials: the only tokens are
the fixtures' own. The seed is the largest realistic data the tools serve,
with fixed ids so the configuration's cases can name them: 200 sessions
with full-length first prompts over 50 projects, 60 full-length memory
records, 250 artifacts in one run, a long design document and an artifact
with 100 direct sources, plus a record and an open run for the write
cases to correct and close.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from miragen.daemon.sessions.bridge_mcp import build_bridge_mcp  # noqa: E402
from miragen.memory_mcp import build_memory_mcp  # noqa: E402
from tests.test_sessions_plane import Harness, envelope  # noqa: E402

PROJECT = "github.com/org/repo"
QUERY = "budjettimittaus"
RECORD = "5e1d0600-0000-4000-8000-000000000001"
# The record the write case corrects, kept apart from the ones read.
CORRECTED = "5e1d0600-0000-4000-8000-000000000002"
RUN = "5e1d0600-0000-4000-8000-000000000010"
BIG = "5e1d0600-0000-4000-8000-000000000011"
DERIVED = "5e1d0600-0000-4000-8000-000000000012"
# An open run the store_close_run case closes.
CLOSABLE = "5e1d0600-0000-4000-8000-000000000013"
LOCAL = "claude-code:budget-local"
SESSIONS = 200
PROJECTS = 50
RECORDS = 60
ARTIFACTS = 250
NAMESPACES = 40
SOURCES = 100
# A record's text as remember stores it is at most 2,000 characters
# (MemoryLifecycle.remember); a prompt is kept at 300 (models._PROMPT_CHARS).
LONG = "Muuttokuorman budjettimittaus, varastointi ja pakkaus; the bridge keeps it. "
# A long design document, as agents file them (ADRs run 30,000-40,000).
DOCUMENT_CHARS = 45_000


def _text(i: int, chars: int) -> str:
    head = f"{QUERY} {i:03d}: "
    return (head + LONG * (chars // len(LONG) + 1))[:chars]


def _rekey(service, old: str, new: str) -> None:
    """Give a seeded memory record the fixed id the cases name."""
    record = service.records.pop(old)
    record["record_id"] = new
    service.records[new] = record
    for revision in service.revisions.values():
        if revision["record_id"] == old:
            revision["record_id"] = new


def _checkout(path: Path) -> Path:
    """A committed checkout of github.com/org/repo (as tests/test_hosted_bridge.py)."""
    (path / "pkg").mkdir(parents=True)
    for args in (["init", "-q", "-b", "main"], ["config", "user.name", "t"],
                 ["config", "user.email", "t@example.invalid"],
                 ["config", "commit.gpgsign", "false"],
                 ["remote", "add", "origin", "https://github.com/org/repo.git"]):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)
    for i in range(20):
        (path / "pkg" / f"module_{i:02d}.py").write_text(
            f"def handler_{i:02d}():\n    return {i}\n")
    (path / "pkg" / "__init__.py").write_text("")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "seed"], check=True,
                   capture_output=True)
    return path


def _seed_store(store) -> None:
    store.namespaces = {
        f"ns-{i:02d}": {"id": f"ns-{i:02d}", "description": _text(i, 160)}
        for i in range(NAMESPACES)
    }
    store.namespaces["mira"] = {"id": "mira", "description": "mira"}
    store.runs[RUN] = {"id": RUN, "agent_id": "assistant", "task": _text(0, 200),
                       "namespace": "mira", "parent_run_id": None, "status": "running",
                       "finished_at": None}
    store.runs[CLOSABLE] = {**store.runs[RUN], "id": CLOSABLE}

    def artifact(aid: str, content: str, sources=()) -> dict:
        return {"id": aid, "kind": "report", "content": content,
                "properties": {"title": content[:120]},
                "producer": {"agent_id": "assistant", "run_id": RUN},
                "sources": list(sources),
                "namespaces": [{"namespace": "mira", "tier": "provenance",
                                "status": "confirmed", "source": "run"}]}

    others = [f"5e1d0600-0000-4000-8000-{1000 + i:012d}" for i in range(ARTIFACTS)]
    for i, aid in enumerate(others):
        store.artifacts[aid] = artifact(aid, _text(i, 1_500))
    store.artifacts[BIG] = artifact(BIG, _text(999, DOCUMENT_CHARS))
    store.artifacts[DERIVED] = artifact(DERIVED, _text(998, 1_500), others[:SOURCES])


async def seed(workdir: Path) -> Harness:
    h = Harness(workdir)
    plane = h.plane
    for i in range(SESSIONS):
        session = f"budget-{i:03d}"
        remote = f"https://github.com/org/repo-{i % PROJECTS:02d}.git"
        await plane.handle(envelope("SessionStart", source="startup", session=session,
                                    cwd=f"/w/repo-{i % PROJECTS:02d}", host="cloud-vm",
                                    remote=True, project_remote=remote))
        await plane.handle(envelope("UserPromptSubmit", session=session, prompt=_text(i, 300),
                                    prompt_id=f"p-{i}", cwd=f"/w/repo-{i % PROJECTS:02d}",
                                    host="cloud-vm", remote=True, project_remote=remote))
    repo = _checkout(workdir / "repo")
    await plane.handle(envelope("SessionStart", source="startup", session=LOCAL.split(":")[1],
                                cwd=str(repo / "pkg"),
                                project_remote="https://github.com/org/repo.git"))
    lifecycle, _, _ = await plane.lifecycle_for_project(plane.resolve_identity(PROJECT))
    seeded = []
    for i in range(RECORDS):
        result = await lifecycle.remember(instance="seed", run_id=f"seed-{i}",
                                          content=_text(i, 2_000))
        assert result["status"] == "accepted", result
        seeded.append(result["record_id"])
    _rekey(h.service, seeded[0], RECORD)
    _rekey(h.service, seeded[1], CORRECTED)
    await plane.drain()
    _seed_store(h.fake_store)
    return h


async def build(server: str, workdir: Path):
    h = await seed(workdir)
    if server == "bridge":
        return h, build_bridge_mcp(lambda: h.plane)
    lifecycle, _, _ = await h.plane.lifecycle_for_project(h.plane.resolve_identity(PROJECT))
    return h, build_memory_mcp(lambda: (lifecycle, None))


async def _serve(server: str) -> None:
    with tempfile.TemporaryDirectory(prefix="miragen-mcp-budget-") as tmp:
        _, mcp = await build(server, Path(tmp))
        await mcp.run_stdio_async()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("server", choices=("bridge", "memory"))
    asyncio.run(_serve(parser.parse_args(argv).server))


if __name__ == "__main__":
    main()
