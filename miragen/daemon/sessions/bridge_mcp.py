"""The bridge's MCP surface: memory_* and store_* tools for external
sessions (§18.8), served by miragend at /mcp.

A MiraGen agent gets these tools inside its own container (/mcp/memory,
bound to a run). An external session — Claude Code on this machine, a
cloud VM, a claude.ai chat — has no container, so the daemon serves one
shared MCP server and every call names what it acts on: a `project`
(remote URL, slug, repository name or session key; None = the configured
default project) for memory, a `run_id` or `session` for artifacts. The
daemon resolves those into scopes and runs exactly as it does for hook
events — a tool argument can name a project, never a scope, a principal
or a credential.

Credentials that open the mount (api.py): the daemon bearer (automation,
`claude mcp add --header`; not once OAuth is configured), an origo OAuth
token (claude.ai custom connector), and, when configured, an agent run's
run token (run_tokens.py). Every caller acts through the daemon's one
memory principal. Results are JSON strings; a write counts only when its
status says accepted/captured.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from typing import Any, Callable

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from miragen.daemon.sessions.store import StoreAPIError, StoreUnavailable

logger = logging.getLogger("miragend.bridge_mcp")

INSTRUCTIONS = (
    "miragen-bridge: memory and artifact tools for external agent sessions. "
    "Memory tools take `project` (the repository remote or name, or a session "
    "key from the injected session header); omit it for the default project. "
    "store_put_artifact needs a run: pass this session's `run_id` (from the "
    "session header's store_run=…) or `session`, or open one with "
    "store_open_run. Provenance is one hop: list only DIRECT sources. A write "
    "is saved only when the result says accepted/captured; pending or "
    "persistence_unavailable is not saved. Harnesses that cannot show you "
    "the session header (Grok Build) identify the session on the connection: "
    "there, omitting `project`/`session` in the memory_* tools, store_open_run "
    "and store_put_artifact means this session's project/run."
)

# Sent by harnesses whose model never sees the injected session header
# (Grok Build expands `{{session_id}}` in plugin MCP headers). A routing
# hint with exactly the authority of the `session` argument the model could
# type itself — it can only select a session the daemon already knows.
HARNESS_SESSION_HEADER = "x-harness-session"
_SESSION_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}:[A-Za-z0-9._-]{1,128}$")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# What one tool result may carry, in characters. Claude Code keeps a tool
# result of up to 25,000 tokens (~40,000 characters of dense JSON) in the
# model's context and saves a longer one to a file; claude.ai cuts at
# ~150,000. Tyyni's MCP response budget gate (.tyyni/mcp-budget.json) holds
# every tool to 40,000 and warns from 32,000, so a page stops at 30,000. A
# `-> str` tool's result reaches the client twice, as text and as
# structuredContent ({"result": "<the text, JSON-escaped>"}); the escaped one
# is the larger, and is what _size counts.
RESPONSE_BUDGET_CHARS = 30_000
_OFFSET_CURSOR = re.compile(r"^o:(\d{1,6})$")


def _size(value: Any) -> int:
    return len(json.dumps(_dump(value), ensure_ascii=False))


def _fitting(build: Callable[[list], Any], items: list, budget: int = RESPONSE_BUDGET_CHARS) -> int:
    """How many leading `items` fit in `build(items[:n])` within the budget
    (binary search: the size grows with n)."""
    low, high = 0, len(items)
    while low < high:
        mid = (low + high + 1) // 2
        if _size(build(items[:mid])) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def _offset(cursor: str | None) -> int:
    if cursor is None or cursor == "":
        return 0
    match = _OFFSET_CURSOR.match(cursor)
    if match is None:
        raise ValueError("cursor must be a next_cursor this tool returned")
    return int(match.group(1))


def build_bridge_mcp(get_plane: Callable[[], Any]) -> FastMCP:
    """`get_plane` is a zero-arg callable returning the SessionPlane (read
    per call so the mounted server sees what the lifespan wired)."""
    mcp = FastMCP(
        "miragen-bridge",
        instructions=INSTRUCTIONS,
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        # Behind NPM the Host header is the public name; the mount is
        # guarded by bearer/OAuth instead (see api.py).
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    def _connection_session(ctx: Context | None) -> str | None:
        """The session named by the connection's X-Harness-Session header,
        if it is one the daemon knows (an unknown key would otherwise be
        read as a directory name and provision a junk scope)."""
        try:
            request = ctx.request_context.request if ctx is not None else None
        except (AttributeError, LookupError, ValueError):
            return None
        headers = getattr(request, "headers", None)
        value = headers.get(HARNESS_SESSION_HEADER, "").strip() if headers is not None else ""
        if not _SESSION_KEY_RE.match(value):
            return None
        return value if get_plane().find_session(value) is not None else None

    async def _lifecycle(project: str | None):
        plane = get_plane()
        identity = plane.resolve_identity(project)
        lifecycle, write, detail = await plane.lifecycle_for_project(identity)
        return plane, identity, lifecycle, write, detail

    def _store(plane):
        if plane.store is None:
            raise RuntimeError("the artifact store is disabled on this daemon (store.enabled: false)")
        if not plane.store.configured():
            raise RuntimeError("the artifact store is not configured (no endpoint/credential)")
        return plane.store

    async def _store_call(plane, coro):
        try:
            result = await coro
        except StoreAPIError as exc:
            plane.stats.note_store(True)
            return {"status": "rejected", "detail": str(exc), "http_status": exc.status_code}
        except StoreUnavailable as exc:
            plane.stats.note_store(False, str(exc))
            return {"status": "persistence_unavailable", "detail": str(exc)}
        plane.stats.note_store(True)
        return result

    # ── orientation ──────────────────────────────────────────────────────────

    def _caller(ctx: Context | None) -> dict | None:
        """The run-token caller the mount guard verified, if any."""
        try:
            request = ctx.request_context.request if ctx is not None else None
        except (AttributeError, LookupError, ValueError):
            return None
        state = getattr(request, "scope", {}).get("state") if request is not None else None
        caller = state.get("bridge_caller") if isinstance(state, dict) else None
        return dict(caller) if isinstance(caller, dict) else None

    @mcp.tool()
    async def bridge_status(ctx: Context | None = None) -> str:
        """What this bridge is connected to: principal, Loimi/store health,
        known projects and how to name one in the other tools; for an agent
        run, also who the run token says the caller is."""
        plane = get_plane()
        described = plane.describe()
        projects = sorted({
            p.id for p in list(plane._projects.values()) + list(plane._known_by_name.values())
        })
        return _dump({
            "principal": described["principal"], "loimi": described["loimi"],
            "store": described["store"], "known_projects": projects,
            "default_project": plane.config.mcp.default_project,
            "caller": _caller(ctx),
            "naming": "project = remote URL ('github.com/org/repo'), slug, repository name, "
                      "or a session key ('claude-code:<session_id>')",
        })

    @mcp.tool()
    async def bridge_sessions(active: bool = True, limit: int = 20, cursor: str | None = None) -> str:
        """External sessions the daemon knows (key, harness, project, store
        run, namespace, first prompt), newest first — to find your own run
        or a sibling session's project. A page stops at `limit` sessions or
        at the response budget, whichever comes first; with more to list,
        the result carries next_cursor: pass it as `cursor` for the next page.

        Args:
            active: Only sessions still active.
            limit: At most this many sessions on a page (1-200).
            cursor: next_cursor from the previous page; omit for the newest.
        """
        plane = get_plane()
        start = _offset(cursor)
        listed = plane.registry.list(active_only=active)
        rows = []
        for session in listed[start:start + max(1, min(limit, 200))]:
            rows.append({
                "session": session.key, "harness": session.harness, "state": session.state,
                "project": session.project.id if session.project else None,
                "scope": session.scope, "run_id": session.run_id, "namespace": session.namespace,
                "remote": session.remote, "host": session.host,
                "first_prompt": session.prompts[0] if session.prompts else None,
                "last_seen_at": session.last_seen_at,
            })

        def page(kept: list) -> dict:
            end = start + len(kept)
            return {"count": len(kept), "sessions": kept,
                    "next_cursor": f"o:{end}" if end < len(listed) else None}

        rows = rows[:max(1, _fitting(page, rows))]
        return _dump(page(rows))

    # ── memory ────────────────────────────────────────────────────────────────

    @mcp.tool()
    async def memory_recall(
        query: str, project: str | None = None, limit: int = 8, types: list[str] | None = None,
        ctx: Context | None = None,
    ) -> str:
        """Search memory readable from a project (its own scope plus the
        shared read layers): lexical recall over accepted records. An empty
        result does not mean nothing is stored — it means nothing matched.

        Args:
            query: Free text to match (Finnish or English).
            project: Repository remote/name or session key; omit for the default project.
            limit: Max records (1-50).
            types: Restrict to record types: observation, claim, procedure, intention.
        """
        plane, identity, lifecycle, write, detail = await _lifecycle(
            project or _connection_session(ctx))
        body: dict[str, Any] = {
            "scope_ids": list(lifecycle.spec.scopes.read), "query_text": query,
            "limit": max(1, min(int(limit), 50)),
        }
        if types:
            body["types"] = types
        try:
            found = await lifecycle.client.search_memory(body)
        except Exception as exc:  # noqa: BLE001 - reported, never raised at the model
            return _dump({"status": "persistence_unavailable", "detail": str(exc),
                          "project": identity.id, "scopes": body["scope_ids"]})
        result = {"status": "ok", "project": identity.id, "scopes": body["scope_ids"],
                  "scope_detail": detail, **found}
        items = found.get("items") if isinstance(found, dict) else None
        if isinstance(items, list) and _size(result) > RESPONSE_BUDGET_CHARS:
            # Ranked best first: the lowest-ranked matches give way, and the
            # result says so (memory search has no cursor to continue from).
            def page(kept: list) -> dict:
                return {**result, "items": kept, "truncated": {
                    "returned": len(kept), "omitted": len(items) - len(kept),
                    "detail": "lower-ranked matches omitted to fit the response; narrow the "
                              "query or the types, or read a record with memory_read"}}

            result = page(items[:_fitting(page, items)])
        return _dump(result)

    @mcp.tool()
    async def memory_for_resources(
        resources: list[dict], project: str | None = None, query: str = "",
        inspect: bool = False, ctx: Context | None = None,
    ) -> str:
        """Recall by exact observed Python path/qualified symbol in a local checkout.

        resources: explicit {path, symbol?} locators obtained from source inspection.
        inspect: include labelled historical/stale evidence for revalidation only.
        project must be a local session key; omitted, the connection's session
        is used. Remote harness filesystems are unavailable. Not available to
        agent run tokens: it reads files on the daemon's host.
        """
        from miragen.memory.client import MemoryAPIError, MemoryUnavailable
        from miragen.memory.grounded import recall
        from miragen.memory.resources import repository_root, snapshot
        import asyncio
        # Reading a checkout on this host is for the person (daemon bearer or
        # sign-in) whose sessions these are, not for an agent run: a run
        # token could otherwise name any local session from bridge_sessions.
        if _caller(ctx) is not None:
            return _dump({"status": "rejected", "detail": (
                "local checkout inspection is not available to run-token callers")})
        plane = get_plane()
        project = project or _connection_session(ctx)
        # Require an observed local session, never a guessed or remote path.
        session = plane.registry.get(project) if project else None
        if session is None or session.remote:
            return _dump({"status": "unverified", "detail": "provide an observed local session key; remote checkout inspection unavailable"})
        if session.project is None or not session.project.root:
            # Resolving it would fall through to a name-derived identity and
            # provision a scope for the session key itself.
            return _dump({"status": "unverified",
                          "detail": "the session has no resolved project checkout"})
        plane, identity, lifecycle, _, _ = await _lifecycle(project)
        try:
            root = await asyncio.to_thread(repository_root, identity.root)
            observed = await asyncio.to_thread(snapshot, root)
            if observed["repository"] != identity.id:
                return _dump({"status": "unverified", "detail": "project/checkout identity mismatch"})
            return _dump(await recall(lifecycle, identity.root, resources, query=query, inspect=inspect))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            # Subprocess and OS errors carry the command line and paths on
            # this host: the caller gets the type only.
            logger.warning("memory_for_resources: checkout inspection failed: %s", exc)
            return _dump({"status": "unverified",
                          "detail": f"{type(exc).__name__}: checkout inspection unavailable"})
        # The inspection lookup calls Loimi directly (the current-recall path
        # degrades inside the lane): report an outage or a refusal as the
        # other memory tools do, never as a protocol-level tool failure.
        except MemoryUnavailable as exc:
            return _dump({"status": "persistence_unavailable", "detail": str(exc),
                          "project": identity.id})
        except MemoryAPIError as exc:
            return _dump({"status": "rejected", "detail": str(exc),
                          "http_status": exc.status_code, "project": identity.id})

    @mcp.tool()
    async def memory_read(
        record_id: str, project: str | None = None, ctx: Context | None = None,
    ) -> str:
        """Read one memory record by id (current revision; history stays queryable).

        Args:
            record_id: The record id.
            project: Which project's principal view to read through (usually irrelevant).
        """
        _, _, lifecycle, _, _ = await _lifecycle(project or _connection_session(ctx))
        return _dump(await lifecycle.read(record_id))

    @mcp.tool()
    async def memory_remember(
        content: str, project: str | None = None, session: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        """Propose one focused, self-contained durable observation into a
        project's memory scope. Rooted in its own source event (the agent
        said this, then). Saved only when status is accepted.

        Args:
            content: The observation — specific, self-contained, one thing.
            project: Repository remote/name or session key; omit for the default project.
            session: Session key to attribute the note to (its run ref). Names
                the scope only when `project` is omitted.
        """
        if not session:
            session = _connection_session(ctx)
        # `project` names the scope; `session` only attributes the note.
        plane, identity, lifecycle, write, detail = await _lifecycle(project or session)
        result = await lifecycle.remember(
            instance=identity.slug, run_id=session, content=content,
        )
        if result.get("status") == "accepted":
            plane.note_memory_write(session or _connection_session(ctx) or project,
                                    ref=result.get("record_id"))
        return _dump({**result, "project": identity.id, "scope": write, "scope_detail": detail})

    @mcp.tool()
    async def memory_correct(
        record_id: str, correction: dict, reason: str = "", project: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        """Correct an erroneous stored memory record with evidence; the
        correction is its own event and history stays queryable.

        Args:
            record_id: The record to correct.
            correction: Corrected payload, e.g. {"text": "..."}.
            reason: Why — quote the user's correction when relaying one.
            project: Repository remote/name or session key.
        """
        plane, identity, lifecycle, _, _ = await _lifecycle(project or _connection_session(ctx))
        result = await lifecycle.correct(
            instance=identity.slug, run_id=None, record_id=record_id,
            corrected_payload=correction, reason=reason,
        )
        if isinstance(result, dict) and result.get("status") == "accepted":
            plane.note_memory_write(_connection_session(ctx) or project,
                                    ref=result.get("record_id") or result.get("revision_id"))
        return _dump(result)

    @mcp.tool()
    async def memory_checkpoint(
        state: dict, project: str | None = None, ctx: Context | None = None,
    ) -> str:
        """Persist durable working state for a project (shallow-merged; a
        null value removes a key). Use before finishing or when the goal,
        constraints or pending actions materially change.

        Args:
            state: Fields to merge, e.g. {"goal": ..., "pending_actions": [...]}.
            project: Repository remote/name or session key; omit for the default project.
        """
        plane, identity, lifecycle, write, _ = await _lifecycle(project or _connection_session(ctx))
        result = await lifecycle.checkpoint(instance=identity.slug, patch=state)
        if result.get("status") == "accepted":
            plane.note_memory_write(_connection_session(ctx) or project,
                                    ref=f"ctx:{result.get('context_id')}:{result.get('state_revision')}")
        return _dump({**result, "project": identity.id, "scope": write})

    # ── artifact store ────────────────────────────────────────────────────────

    def _resolve_run(plane, run_id: str | None, session: str | None) -> str | None:
        if run_id:
            return run_id
        found = plane.find_session(session)
        return found.run_id if found is not None else None

    @mcp.tool()
    async def store_open_run(
        task: str, namespace: str | None = None, project: str | None = None,
        parent_run_id: str | None = None,
        ctx: Context | None = None,
    ) -> str:
        """Open a Loimi run — the unit of provenance — for work that is not
        already covered by this session's run. Returns the Run; pass its id
        as run_id to store_put_artifact and store_close_run.

        Args:
            task: What the run is for.
            namespace: Loimi namespace; omit to derive it from the project (or the default).
            project: Used only to derive the namespace when it is omitted.
            parent_run_id: The run this work was delegated from, if any.
        """
        plane = get_plane()
        store = _store(plane)
        if namespace is None:
            project = project or _connection_session(ctx)
            identity = plane.resolve_identity(project) if project else None
            namespace = store.namespace_for(identity)
        return _dump(await _store_call(plane, store.open_run(
            task=task, namespace=namespace, parent_run_id=parent_run_id,
        )))

    @mcp.tool()
    async def store_close_run(run_id: str, status: str = "succeeded") -> str:
        """Close a run you opened with store_open_run: succeeded, failed or
        cancelled. Session runs are closed by the daemon at session end.

        Args:
            run_id: The run.
            status: succeeded | failed | cancelled.
        """
        plane = get_plane()
        return _dump(await _store_call(plane, _store(plane).close_run(run_id, status)))

    @mcp.tool()
    async def store_put_artifact(
        kind: str,
        content: str | None = None,
        run_id: str | None = None,
        session: str | None = None,
        content_ref: str | None = None,
        properties: dict | None = None,
        sources: list[str] | None = None,
        suggested_namespaces: list[str] | None = None,
        as_of: str | None = None,
        skip_provenance: bool = False,
        ctx: Context | None = None,
    ) -> str:
        """Write an immutable artifact to Loimi under a run. Pass `run_id`, or
        `session` (this session's key from the injected header) to use its
        run. Provenance inheritance is exactly ONE HOP from direct sources —
        list in `sources` only the artifact ids this was DIRECTLY derived
        from, never everything you read. The server derives the content
        hash, derived_from edges and confirmed provenance tags.

        Args:
            kind: e.g. review, note, decision, report, code_diff, markdown.
            content: Inline text (or give content_ref).
            run_id: An open run's id.
            session: Session key whose run to use when run_id is omitted.
            content_ref: URI to a large/binary payload instead of content.
            properties: Kind-specific bag, e.g. {"title": "..."}.
            sources: DIRECT source artifact ids.
            suggested_namespaces: Extra namespaces you believe relevant (recorded as suggestions).
            as_of: RFC3339 — when the claim became true, if that differs from now.
            skip_provenance: Waive the provenance floor (rare; leave false).
        """
        plane = get_plane()
        store = _store(plane)
        if not run_id and not session:
            session = _connection_session(ctx)
        resolved = _resolve_run(plane, run_id, session)
        if not resolved:
            return _dump({"status": "rejected", "detail": (
                "no run: pass run_id, or session=<session key> for a session with a store run, "
                "or open one with store_open_run")})
        result = await _store_call(plane, store.put_artifact(
            run_id=resolved, kind=kind, content=content, content_ref=content_ref,
            properties=properties, sources=sources, suggested_namespaces=suggested_namespaces,
            as_of=as_of, skip_provenance=skip_provenance,
        ))
        if isinstance(result, dict) and result.get("id"):
            plane.stats.artifacts_written += 1
            found = plane.find_session(session) if session else None
            if found is not None:
                found.artifacts_written.append(f"tool:{result['id']}")
            return _dump({"status": "accepted", "artifact": result})
        return _dump(result)

    @mcp.tool()
    async def store_get_artifact(artifact_id: str, content_offset: int = 0) -> str:
        """Fetch one artifact with its one-hop edges. Content longer than
        one response comes in windows: the result's content_window says
        where this one starts and next_content_offset where the next does;
        pass that as `content_offset` to read on.

        Args:
            artifact_id: The artifact id.
            content_offset: Where in the content to start (characters); 0 for the beginning.
        """
        plane = get_plane()
        result = await _store_call(plane, _store(plane).get_artifact(artifact_id))
        content = result.get("content") if isinstance(result, dict) else None
        if not isinstance(content, str):
            return _dump(result)
        offset = max(0, int(content_offset))
        if offset == 0 and _size(result) <= RESPONSE_BUDGET_CHARS:
            return _dump(result)

        def window(chars: int) -> dict:
            end = min(len(content), offset + chars)
            return {**result, "content": content[offset:end], "content_window": {
                "offset": offset, "chars": end - offset, "total_chars": len(content),
                "next_content_offset": end if end < len(content) else None}}

        low, high = 0, max(0, len(content) - offset)
        while low < high:
            mid = (low + high + 1) // 2
            if _size(window(mid)) <= RESPONSE_BUDGET_CHARS:
                low = mid
            else:
                high = mid - 1
        return _dump(window(max(low, 1)))

    @mcp.tool()
    async def store_lineage(artifact_id: str, direction: str = "up", max_depth: int = 10) -> str:
        """Full-depth lineage tree of an artifact: `up` = what it derives
        from, `down` = what derives from it.

        Args:
            artifact_id: The artifact id.
            direction: up | down.
            max_depth: Traversal depth (1-50).
        """
        plane = get_plane()
        depth = max(1, min(int(max_depth), 50))
        while True:
            result = await _store_call(plane, _store(plane).lineage(
                artifact_id, direction=direction, max_depth=depth,
            ))
            if depth == 1 or _size(result) <= RESPONSE_BUDGET_CHARS:
                break
            # Too deep for one response: the same tree, shallower.
            depth = max(1, depth // 2)
        if isinstance(result, dict) and depth < max(1, min(int(max_depth), 50)):
            result = {**result, "depth_limited": {
                "max_depth": depth, "detail": "the full tree does not fit one response; "
                "call store_lineage on a deeper node to continue"}}
        return _dump(result)

    @mcp.tool()
    async def store_search(
        q: str | None = None, namespaces: list[str] | None = None,
        kinds: list[str] | None = None, limit: int = 20, cursor: str | None = None,
    ) -> str:
        """Search artifacts (full text over content and properties; confirmed
        namespace tags outrank suggested). Compact summaries — fetch full
        artifacts by id with store_get_artifact. A page stops at `limit`
        items or at the response budget; with more to list, the result
        carries next_cursor: pass it as `cursor` for the next page.

        Args:
            q: Free text.
            namespaces: Restrict to these namespaces.
            kinds: Restrict to these kinds.
            limit: Max items on a page (1-200).
            cursor: next_cursor from the previous page.
        """
        plane = get_plane()
        store = _store(plane)
        limit = max(1, min(int(limit), 200))

        async def search(n: int):
            return await _store_call(plane, store.search(
                q=q, namespaces=namespaces, kinds=kinds, limit=n, cursor=cursor or None,
            ))

        result = await search(limit)
        items = result.get("items") if isinstance(result, dict) else None
        if isinstance(items, list) and _size(result) > RESPONSE_BUDGET_CHARS:
            # Ask again for only what fits, so next_cursor is the store's own
            # and continues exactly after the last item returned.
            fits = max(1, _fitting(lambda kept: {**result, "items": kept}, items))
            result = await search(fits)
        return _dump(result)

    @mcp.tool()
    async def store_list_namespaces() -> str:
        """The registered Loimi namespaces (runs and artifacts must name one)."""
        plane = get_plane()
        return _dump(await _store_call(plane, _store(plane).list_namespaces()))

    @mcp.tool()
    async def store_run_tree(run_id: str, artifacts_offset: int = 0) -> str:
        """A run's delegation tree with artifact summaries — a session's
        run shows everything it produced. A run with more artifacts than
        one response holds lists them in pages: artifacts_page says how
        many there are and next_artifacts_offset where the next page
        starts; pass it as `artifacts_offset`.

        Args:
            run_id: The run.
            artifacts_offset: The first artifact to list; 0 for the beginning.
        """
        plane = get_plane()
        result = await _store_call(plane, _store(plane).run_tree(run_id))
        artifacts = result.get("artifacts") if isinstance(result, dict) else None
        offset = max(0, int(artifacts_offset))
        if not isinstance(artifacts, list) or (
                offset == 0 and _size(result) <= RESPONSE_BUDGET_CHARS):
            return _dump(result)
        rest = artifacts[offset:]

        def page(kept: list) -> dict:
            end = offset + len(kept)
            return {**result, "artifacts": kept, "artifacts_page": {
                "offset": offset, "returned": len(kept), "total": len(artifacts),
                "next_artifacts_offset": end if end < len(artifacts) else None,
                "detail": "fetch one artifact in full with store_get_artifact"}}

        return _dump(page(rest[:max(1, _fitting(page, rest))] if rest else []))

    return mcp
