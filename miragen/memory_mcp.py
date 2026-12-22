"""The MCP memory tools — the memory lifecycle (§18.8) as an MCP server,
mirroring voice_mcp's serving pattern.

Mounted at `/mcp/memory` behind the MIRAGEN_INTERNAL_TOKEN guard. Model-tier
agents have the in-process memory tools instead; this mount served the
retired executor tier's `executor.mcp_servers` entries. Run binding: an
explicit run_id, else the single running run — that run's instance is the
state scope the tools act on.
"""

from __future__ import annotations

import json
import logging

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from miragen.memory.response_budget import dump, read_record

logger = logging.getLogger("miragen.memory_mcp")


class MemoryToolError(Exception):
    """Raised when a memory tool cannot run; the message says what to do."""


def _resolve_run(run_store, run_id: str | None):
    if run_store is None:
        return None
    if run_id is not None:
        return run_store.get(run_id)
    running = run_store.list(limit=100, status="running")
    if len(running) == 1:
        return run_store.get(running[0].run_id)
    return None


def build_memory_mcp(get_state) -> FastMCP:
    """`get_state` is a zero-arg callable returning
    (lifecycle | None, run_store | None), read per call so the mounted
    server sees what the lifespan wired later."""
    mcp = FastMCP(
        "miragen-memory",
        instructions=(
            "miragen's memory tools. memory_checkpoint persists durable "
            "working state; memory_remember proposes one focused durable "
            "observation; memory_read fetches a record by id. A write "
            "counts as saved only when the result says accepted."
        ),
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        # The SDK's DNS-rebinding protection admits only localhost Hosts,
        # which 421s a client reaching miragen through a Docker service
        # name. This endpoint is same-deployment by design and guarded by
        # MIRAGEN_INTERNAL_TOKEN (the app-level ASGI guard); Host-header
        # checking adds nothing a browser isn't involved in.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    def _lifecycle_and_run(run_id: str | None):
        lifecycle, run_store = get_state()
        if lifecycle is None:
            raise MemoryToolError(
                "this agent has no memory configured — add a `memory:` block "
                "to the profile"
            )
        record = _resolve_run(run_store, run_id)
        return lifecycle, record

    @mcp.tool()
    async def memory_checkpoint(state: dict, run_id: str | None = None) -> str:
        """Persist durable working state (shallow-merged; null removes a key).

        Args:
            state: Fields to merge, e.g. {"goal": ..., "pending_actions": [...]}.
            run_id: Only needed when several runs are active.
        """
        lifecycle, record = _lifecycle_and_run(run_id)
        result = await lifecycle.checkpoint(
            instance=record.instance if record else None, patch=state
        )
        return json.dumps(result)

    @mcp.tool()
    async def memory_remember(content: str, run_id: str | None = None) -> str:
        """Propose one focused durable observation worth recalling later.

        Args:
            content: The observation, self-contained and specific.
            run_id: Only needed when several runs are active.
        """
        lifecycle, record = _lifecycle_and_run(run_id)
        result = await lifecycle.remember(
            instance=record.instance if record else None,
            run_id=record.run_id if record else None,
            content=content,
        )
        return json.dumps(result)

    @mcp.tool()
    async def memory_correct(
        record_id: str, correction: dict, reason: str = "", run_id: str | None = None
    ) -> str:
        """Correct an erroneous stored memory record (evidence-backed;
        history stays queryable).

        Args:
            record_id: The record to correct.
            correction: The corrected payload, e.g. {"text": ...}.
            reason: Why — quote the user's correction when relaying one.
            run_id: Only needed when several runs are active.
        """
        lifecycle, record = _lifecycle_and_run(run_id)
        result = await lifecycle.correct(
            instance=record.instance if record else None,
            run_id=record.run_id if record else None,
            record_id=record_id, corrected_payload=correction, reason=reason,
        )
        return json.dumps(result)

    @mcp.tool()
    async def memory_read(record_id: str, payload_offset: int = 0) -> str:
        """Read one memory record by id. A payload too long for one response
        comes as windows of its JSON (payload_window, next_payload_offset:
        pass it as `payload_offset`); join the windows and parse.

        Args:
            record_id: The record id to fetch.
            payload_offset: Where in the payload's JSON to start; 0 for the beginning.
        """
        lifecycle, _ = _lifecycle_and_run(None)
        # The same encoding the budget counts (non-ASCII text unescaped).
        return dump(read_record(await lifecycle.read(record_id), payload_offset))

    return mcp
