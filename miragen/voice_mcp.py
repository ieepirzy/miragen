"""The MCP `speak` tool — the voice backend as an MCP server
(docs/design/voice.md), for an MCP client running beside the agent.

miragen's own FastAPI app mounts this server (streamable HTTP, stateless)
at `/mcp/voice`, behind the MIRAGEN_INTERNAL_TOKEN guard. Model-tier agents
have the in-process `speak` tool instead; this mount served the retired
executor tier's `executor.mcp_servers` entries.

Synthesized audio (a provider that returns bytes rather than playing them)
is stored against the calling run: the app supplies a store callable that
resolves `run_id` (explicit, or the single running run) and writes into
that run's audio/ directory. Unresolvable = synthesized-but-not-stored,
reported honestly in the tool result — voice is best-effort by design.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from miragen.voice import SpeechAudio, VoiceBackend, VoiceError

logger = logging.getLogger("miragen.voice_mcp")


def build_voice_mcp(get_state) -> FastMCP:
    """Build the FastMCP server. `get_state` is a zero-arg callable returning
    (voice_backend | None, store_audio) — read per call so the server mounted
    at import time sees the state the lifespan (or a test) wired later.
    `store_audio(run_id | None, SpeechAudio) -> str | None` stores returned
    bytes against a run and answers the saved path, or None when no run is
    resolvable."""
    mcp = FastMCP(
        "miragen-voice",
        instructions=(
            "miragen's voice front door. Call speak to say something aloud "
            "through this agent's configured speech provider."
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

    @mcp.tool()
    async def speak(text: str, voice: str | None = None, run_id: str | None = None) -> str:
        """Speak `text` aloud through this agent's configured voice provider.

        Args:
            text: What to say (required).
            voice: Provider-defined voice id; the profile's default when omitted.
            run_id: Bind synthesized audio to this run — only needed when
                several runs are active and the provider returns audio files.
        """
        backend: VoiceBackend | None
        store_audio: Callable[[str | None, SpeechAudio], str | None]
        backend, store_audio = get_state()
        if backend is None:
            raise VoiceError(
                "this agent has no voice configured — add a `voice:` block "
                "to the profile"
            )
        audio = await backend.speak(text, voice=voice)
        if audio is None:
            return "Spoken."
        saved = store_audio(run_id, audio)
        if saved is not None:
            return f"Audio synthesized and stored at {saved}."
        return (
            "Audio synthesized, but no run could be resolved to store it "
            "against — pass run_id if you need the file kept."
        )

    return mcp
