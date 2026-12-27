"""Base-tier harnesses (docs/design/harnesses.md)."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miragen.harness.base import (
    PYDANTIC_AI, Effort, Harness, HarnessResult, HarnessStream, HarnessTurn, InstanceBusyError,
    TaskStream, parse_harness_model,
)
from miragen.harness.gateway import ToolGateway
from miragen.harness.native import harness as native
from miragen.harness.native import parts
from miragen.harness.pydantic_ai import PydanticAIHarness
from miragen.harness.served import ServedLedger
from miragen.models import AgentProfile

__all__ = [
    "PYDANTIC_AI", "Effort", "Harness", "HarnessResult", "HarnessStream", "HarnessTurn",
    "InstanceBusyError", "PydanticAIHarness", "TaskStream", "build_model_harness", "check_profile",
    "forget_inactive_harnesses",
    "parse_harness_model", "profile_harness", "pydantic_ai_model",
]


def profile_harness(profile: AgentProfile) -> str:
    """Which harness runs this profile's base-tier turns ('pydantic-ai'
    when the profile has no spec)."""
    if profile.spec is None:
        return PYDANTIC_AI
    return parse_harness_model(profile.spec.model)[0]


def pydantic_ai_model(profile: AgentProfile) -> str | None:
    """spec.model when it is a pydantic-ai model string, else None.

    For fallbacks that hand spec.model to PydanticAI (the memory recall
    selector, the extraction worker): a harness model such as
    ``grok-build:grok-4.6`` is not something PydanticAI can call, so those
    features need their own explicit model on such profiles."""
    if profile.spec is None or profile_harness(profile) != PYDANTIC_AI:
        return None
    return profile.spec.model


def _build_native(profile: AgentProfile, *, runs_root: Path, runtime_tools, registered_tools,
                  bind_context, system_guidance, session_key_for, profile_dir: Path | None):
    gateway = ToolGateway(profile, runtime_tools=runtime_tools, registered_tools=registered_tools,
                          bind_context=bind_context, session_key_for=session_key_for)
    return native.NativeHarness(
        profile, gateway, native.NativeSettings.from_env(runs_root=runs_root),
        profile_dir=profile_dir, system_guidance=system_guidance,
        served=ServedLedger(runs_root / "harness" / "served.json")), gateway


def _check_native(profile: AgentProfile, home: Path, *, builtin_plugins_only: bool) -> None:
    parts.load(profile, home, builtins_only=builtin_plugins_only)


def _purge_native(instance: str, runs_root: Path) -> list[str]:
    return native.purge_instance(native.NativeSettings.from_env(runs_root=runs_root), instance)


@dataclass(frozen=True)
class HarnessEntry:
    """A harness as data (#250): how to check a profile for it, how to build
    it, and how to delete what it keeps of an instance when another harness is
    running."""

    check: Callable[..., None]
    build: Callable[..., tuple[Any, ToolGateway]]
    purge: Callable[[str, Path], list[str]]


HARNESSES: dict[str, HarnessEntry] = {
    native.NAME: HarnessEntry(check=_check_native, build=_build_native, purge=_purge_native),
}


def check_profile(profile: AgentProfile, home: Path, *, builtin_plugins_only: bool = False) -> None:
    """What the profile's harness wants to check when it is loaded. `home`:
    the profile's folder. Raises ValueError."""
    entry = HARNESSES.get(profile_harness(profile))
    if entry is not None:
        entry.check(profile, home, builtin_plugins_only=builtin_plugins_only)


def build_model_harness(
    profile: AgentProfile,
    *,
    runs_root: Path,
    runtime_tools: list | None = None,
    registered_tools: dict | None = None,
    bind_context=None,
    gateway_url: str | None = None,
    system_guidance: str | None = None,
    session_key_for=None,
    profile_dir: Path | None = None,
):
    """A long-lived non-PydanticAI harness for this profile, plus the tool
    gateway it acts through: (harness, gateway)."""
    name = profile_harness(profile)
    if name in HARNESSES:
        return HARNESSES[name].build(
            profile, runs_root=runs_root, runtime_tools=runtime_tools,
            registered_tools=registered_tools, bind_context=bind_context,
            system_guidance=system_guidance, session_key_for=session_key_for,
            profile_dir=profile_dir)
    if name not in ("grok-build", "claude-code", "codex"):
        raise ValueError(f"harness '{name}' is not available in this build")
    if name == "grok-build":
        from miragen.harness.grok import GrokHarness as cls, GrokSettings as settings_cls
    elif name == "claude-code":
        from miragen.harness.claude_code import (
            ClaudeCodeHarness as cls, ClaudeCodeSettings as settings_cls,
        )
    else:
        from miragen.harness.codex import CodexHarness as cls, CodexSettings as settings_cls
    built: dict = {}
    if name == "claude-code":
        from miragen.harness.engineer import build_ask_human_tool, harness_spec, is_engineer

        spec = harness_spec(profile)

        def session_for(instance: str) -> str | None:
            # Bound once the harness exists (it is built after its gateway).
            harness = built.get("harness")
            return harness.current_session_id(instance) if harness is not None else None

        if is_engineer(profile) and spec.ask_human is not None:
            from miragen.harness.gateway import current_call

            # A gateway runtime tool (engineer posture only): files a
            # MiraDesign question and returns at once.
            runtime_tools = [*(runtime_tools or []),
                             build_ask_human_tool(spec.ask_human, profile.name, current_call,
                                                  session_for)]
    gateway = ToolGateway(profile, runtime_tools=runtime_tools,
                          registered_tools=registered_tools, bind_context=bind_context,
                          native_capabilities=cls.native_capabilities,
                          session_key_for=session_key_for)
    url = gateway_url or f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/mcp/gateway/"
    # Which harness last served each instance, shared by all of them, so a
    # swap of spec.model shows up as `fresh` (miragen/harness/served.py).
    served = ServedLedger(runs_root / "harness" / "served.json")
    # Conversations that predate the ledger were all Grok's: record that
    # once, so the first swap away from Grok already reads as a swap.
    seeded = served.seed("grok-build", Path(os.environ.get("MIRAGEN_GROK_HOME", "/agent/grok-home"))
                         / "miragen-instances.json")
    if seeded:
        logging.getLogger("miragen.harness").info(
            "harness ledger seeded with %d Grok instance(s)", seeded)
    harness = cls(profile, gateway, settings_cls.from_env(gateway_url=url),
                  system_guidance=system_guidance, served=served)
    built["harness"] = harness
    return harness, gateway


def forget_inactive_harnesses(instance: str, *, active: str | None, runs_root: Path) -> list[str]:
    """Delete an instance's state held by every harness except the running
    one (whose own ``forget`` handles its process too).

    A profile can swap harnesses, and each keeps its own conversation on
    disk. An instance-level DELETE discards the conversation, so it must
    discard all of them: otherwise swapping back to a harness that served the
    instance earlier would resume the deleted conversation. Also drops the
    instance from the shared served-by ledger, so nothing reports a switch
    from a conversation that no longer exists."""
    from miragen.harness import claude_code

    removed: list[str] = []
    for name, entry in HARNESSES.items():
        if active != name:
            removed += [f"{name}:{item}" for item in entry.purge(instance, runs_root)]
    if active != claude_code.NAME:
        removed += [f"{claude_code.NAME}:{item}" for item in claude_code.purge_instance(
            claude_code.ClaudeCodeSettings.from_env(gateway_url=""), instance)]
    if active != "grok-build":
        try:
            from miragen.harness import grok
        except ImportError:
            # grok-build-client is an optional extra: a build without it has
            # never run the Grok harness, so it holds no Grok state.
            grok = None
        if grok is not None:
            removed += [f"{grok.NAME}:{item}" for item in grok.purge_instance(
                grok.GrokSettings.from_env(gateway_url=""), instance)]
    ServedLedger(runs_root / "harness" / "served.json").forget(instance)
    return removed
