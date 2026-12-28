"""What an instance needs of the runtime it goes on in.

Both runtimes describe themselves the same way and the two descriptions are
compared. A description has names and hashes, never a value: the profile is taken
as written, with `${VAR}` not filled in. It is the profile that the process started
from, not the file that is on the disk now: the agent's own tools can write that.

This finds mistakes, not lies: a runtime can describe itself as it likes.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import platform
from collections.abc import Callable, Iterable, Mapping
from importlib.metadata import version
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, FailFast, Field

from miragen.credentials import env_references, variable_names
from miragen.migration.errors import quoted
from miragen.migration.records import unknown_fields
from miragen.models import AgentProfile

# Every field of a profile is in one of these; tests/migration/test_requirements.py
# fails for one that is not.
COMPARED = frozenset({
    "agent_type", "approval_delivery", "approval_mode", "approval_required", "approval_timeout_s",
    "approval_webhook", "credentials", "history_max_messages", "inject_timestamp", "limits",
    "memory", "runtime_tools", "spec", "timezone", "tools", "voice", "watch",
})
# And none of the triggers may name the instance.
NOTED = frozenset({"api_version", "mode", "name", "on_complete", "triggers"})

NOT_CHECKED = (
    "the network and sandbox rules around the container",
    "modules that a tool imports, and installed programs",
    "whether a credential of the same name has the same rights",
    "what answers at the addresses that the profile uses",
)


# A description may come from another runtime, so its lists have an end, and one wrong
# entry is enough to refuse it.
type Few[T] = Annotated[list[T], Field(max_length=1_000), FailFast()]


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
    compared: dict[str, str]  # profile field or `spec.<field>` -> hash
    noted: dict[str, str]
    own_triggers: int  # how many of the profile's triggers name this instance
    tools: dict[str, str | None]  # name -> hash of its source; None: there is none to read
    # The same for the registered approval handler, which decides before the profile
    # does. "": there is no handler.
    approval_handler: str | None
    bindings: Few[str]  # variables the profile names and this runtime has set
    filled_in: dict[str, Few[str]]  # field -> its `${VAR}`s, whose values are the runtime's own
    # At the source the fields that the instance's run records use, at the target those
    # that it can store (records.used_fields, records.known_fields).
    run_fields: Few[str]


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
    approval_handler: Callable[..., Any] | None,
    environ: Mapping[str, str],
    run_fields: Iterable[str],
) -> Requirements:
    """`document`: the profile as written (load.profile_document), `profile`: the same
    with its variables filled in. Both as they were when this process started."""
    fields = {name: value for name, value in document.items() if name != "spec"}
    fields |= {f"spec.{name}": value for name, value in (document.get("spec") or {}).items()}
    names = variable_names(profile, document)
    return Requirements(
        harness=harness,
        format=history_format,
        model=str(profile.spec.model) if profile.spec is not None else None,
        compared={name: _hash(value) for name, value in fields.items() if name not in NOTED},
        noted={name: _hash(value) for name, value in fields.items() if name in NOTED},
        own_triggers=sum(getattr(trigger, "instance", None) == instance
                         for trigger in profile.triggers),
        tools={name: _source_hash(tools.get(name)) for name in profile.tools or []},
        approval_handler=_source_hash(approval_handler) if approval_handler else "",
        bindings=sorted(name for name in names if environ.get(name)),
        filled_in={name: sorted(set(used)) for name, value in fields.items()
                   if (used := env_references(value))},
        run_fields=sorted(run_fields),
    )


def compare(needs: Requirements, here: Requirements, *, source: Runtime,
            target: Runtime) -> Compatibility:
    """Can an instance that needs `needs` go on in a runtime that is `here`?"""
    problems: list[str] = []
    notes: list[str] = []
    for what in ("harness", "format", "model"):
        want, have = getattr(needs, what), getattr(here, what)
        if want != have:
            problems.append(f"{what}: needs {_shown(want)}, this runtime has {_shown(have)}")
    problems += [f"profile: {_shown(field)} differs" for field in _different(needs.compared, here.compared)]
    if needs.own_triggers or here.own_triggers:
        problems.append("a trigger of the profile names this instance, and triggers do not move")
    notes += [f"profile: {_shown(field)} differs" for field in _different(needs.noted, here.noted)]
    for name, wanted in sorted(needs.tools.items()):
        if name not in here.tools:
            problems.append(f"tool {_shown(name)} is missing")
        elif wanted is None or here.tools[name] is None:
            notes.append(f"tool {_shown(name)}: there is no source to compare")
        elif wanted != here.tools[name]:
            problems.append(f"tool {_shown(name)} has other source code here")
    if needs.approval_handler != here.approval_handler:
        problems.append("another approval handler is registered here, or one where there was none")
    elif needs.approval_handler is None:
        problems.append("the approval handlers cannot be compared: there is no source to read")
    problems += [f"a run record uses {_shown(name)}, which this version would drop"
                 for name in unknown_fields(needs.run_fields, here.run_fields)]
    problems += [f"variable {_shown(name)} is not set here"
                 for name in needs.bindings if name not in here.bindings]
    if needs.filled_in:
        notes.append("these take a value from their runtime, and it was not compared: " + ", ".join(
            f"{_shown(field)} ({quoted(used, most=20)})" for field, used in sorted(needs.filled_in.items())))
    notes += [f"{field}: {_shown(old)} there, {_shown(new)} here" for field, old in source
              if (new := getattr(target, field)) != old]
    return Compatibility(problems=problems, notes=notes)


def _shown(name: str | None) -> str:
    """The other runtime chose it."""
    return "none" if name is None else quoted([name])


def _different(needs: Mapping[str, str], here: Mapping[str, str]) -> list[str]:
    return sorted(name for name in needs.keys() | here.keys() if needs.get(name) != here.get(name))


def _hash(value: Any) -> str:
    # default=str: YAML reads some plain words as dates.
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _source_hash(function: Callable[..., Any] | None) -> str | None:
    if function is None:
        return None
    try:
        return _hash(inspect.getsource(function))
    except (OSError, TypeError):
        return None
