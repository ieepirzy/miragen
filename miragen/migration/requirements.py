"""What an instance needs of the runtime it goes on in.

Both runtimes describe themselves the same way and the two descriptions are
compared. A description has names and hashes, never a value: the profile is taken
as written, with `${VAR}` not filled in.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import platform
from collections.abc import Callable, Mapping
from importlib.metadata import version
from typing import Any

from pydantic import BaseModel, ConfigDict

from miragen.credentials import env_references, variable_names
from miragen.models import AgentProfile

# Every field of a profile is in one of these; tests/migration/test_requirements.py
# fails for one that is not.
COMPARED = frozenset({
    "agent_type", "approval_delivery", "approval_mode", "approval_required", "approval_timeout_s",
    "approval_webhook", "credentials", "history_max_messages", "inject_timestamp", "limits",
    "memory", "runtime_tools", "spec", "timezone", "tools", "voice", "watch",
})
NOTED = frozenset({"api_version", "mode", "name", "on_complete"})
TRIGGERS = "triggers"  # those that name the instance are compared, the others noted

NOT_CHECKED = (
    "the network and sandbox rules around the container",
    "modules that a tool imports, and installed programs",
    "whether a credential of the same name has the same rights",
)


class Runtime(BaseModel):
    """Versions and machine, for the record."""

    model_config = ConfigDict(extra="forbid")

    miragen: str
    pydantic_ai: str
    python: str
    system: str
    machine: str


class Requirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    harness: str
    format: str  # of the conversation
    model: str | None  # with variables filled in: it is no secret, and it decides
    compared: dict[str, str]  # profile field, `spec.<field>` or trigger set -> hash
    noted: dict[str, str]
    tools: dict[str, str | None]  # name -> hash of its source; None: there is none to read
    bindings: list[str]  # variables the profile names and this runtime has set
    filled_in: list[str]  # `${VAR}`s of the profile: their values are the runtime's own


class Compatibility(BaseModel):
    problems: list[str]  # any of these: no
    notes: list[str]
    not_checked: list[str] = list(NOT_CHECKED)


def this_runtime() -> Runtime:
    return Runtime(miragen=version("miragen"), pydantic_ai=version("pydantic-ai-slim"),
                   python=platform.python_version(), system=platform.system(),
                   machine=platform.machine())


def describe(
    instance: str,
    *,
    harness: str,
    history_format: str,
    profile: AgentProfile,
    document: Mapping[str, Any],
    tools: Mapping[str, Callable[..., Any]],
    environ: Mapping[str, str],
) -> Requirements:
    """`document`: the profile as written (load.profile_document)."""
    triggers = document.get(TRIGGERS) or []
    own = [t for t in triggers if isinstance(t, Mapping) and t.get("instance") == instance]
    others = [t for t in triggers if t not in own]
    compared = {name: _hash(value) for name, value in document.items()
                if name in COMPARED and name != "spec"}
    compared |= {f"spec.{name}": _hash(value)
                 for name, value in (document.get("spec") or {}).items()}
    names = variable_names(profile, document)
    return Requirements(
        harness=harness,
        format=history_format,
        model=str(profile.spec.model) if profile.spec is not None else None,
        compared=compared | {"triggers of this instance": _hash(own)},
        noted={name: _hash(value) for name, value in document.items() if name in NOTED}
        | {"other triggers": _hash(others)},
        tools={name: _source_hash(tools.get(name)) for name in profile.tools or []},
        bindings=sorted(name for name in names if environ.get(name)),
        filled_in=sorted(set(env_references(document))),
    )


def compare(needs: Requirements, here: Requirements, *, source: Runtime,
            target: Runtime) -> Compatibility:
    """Can an instance that needs `needs` go on in a runtime that is `here`?"""
    problems: list[str] = []
    notes: list[str] = []
    for what in ("harness", "format", "model"):
        want, have = getattr(needs, what), getattr(here, what)
        if want != have:
            problems.append(f"{what}: needs {want}, this runtime has {have}")
    problems += [f"profile: '{field}' differs" for field in _different(needs.compared, here.compared)]
    notes += [f"profile: '{field}' differs" for field in _different(needs.noted, here.noted)]
    for name, wanted in sorted(needs.tools.items()):
        if name not in here.tools:
            problems.append(f"tool '{name}' is missing")
        elif wanted is None or here.tools[name] is None:
            notes.append(f"tool '{name}': there is no source to compare")
        elif wanted != here.tools[name]:
            problems.append(f"tool '{name}' has other source code here")
    problems += [f"variable '{name}' is not set here"
                 for name in needs.bindings if name not in here.bindings]
    if needs.filled_in:
        notes.append("the profile takes these from its runtime, and their values were not "
                     "compared: " + ", ".join(needs.filled_in))
    notes += [f"{field}: {old} there, {new} here" for field, old in source
              if (new := getattr(target, field)) != old]
    return Compatibility(problems=problems, notes=notes)


def _different(needs: Mapping[str, str], here: Mapping[str, str]) -> list[str]:
    return sorted(name for name in needs.keys() | here.keys() if needs.get(name) != here.get(name))


def _hash(value: Any) -> str:
    # default=str: YAML reads some plain words as dates.
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _source_hash(tool: Callable[..., Any] | None) -> str | None:
    if tool is None:
        return None
    try:
        return _hash(inspect.getsource(tool))
    except (OSError, TypeError):
        return None
