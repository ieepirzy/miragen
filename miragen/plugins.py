"""Plugins: how a package adds something to miragen (docs/design/native-harness.md).

One declaration, one way to find it and one set of trust rules, for every
level that can be extended: a whole harness (entry-point group
``miragen.harnesses``) and a part of the native harness (``miragen.native``).

A plugin is code in the agent's process. It loads only when it is installed
AND the profile names it: nothing here downloads or installs, and an installed
plugin that nobody names is listed but never imported. Anything wrong with a
named plugin raises PluginError with its name in the message; nothing is
skipped with a warning, because an unattended agent has nobody to read it.

What a plugin wants to tell the operator it says in a PluginError. Of any other
exception only the type and the place are written down (`blame`).
"""

from __future__ import annotations

import importlib
import re
import threading
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, ValidationError
from pydantic_core import core_schema

# The plugin API this build speaks. Raised only when a working plugin would
# break; new optional fields do not change it.
API = 1
# How long importing a plugin and calling its `register` may take.
LOAD_TIMEOUT_S = 10.0
# The kinds of finding that pydantic words itself, without the value.
_PYDANTIC_SAYS = {*get_args(core_schema.ErrorType)} - {"value_error", "assertion_error",
                                                       "union_tag_invalid"}


class PluginError(ValueError):
    """A plugin the profile names cannot be used. Refuses the profile."""


@dataclass(frozen=True, kw_only=True)
class Plugin:
    name: str
    api: int
    # Called with a registrar: what the plugin adds, it adds there. More than once in
    # a process: to check a profile, and for the agent that runs with it.
    register: Callable[[Any], None]
    # The schema of the plugin's settings in the profile. None = it takes none.
    settings: type[BaseModel] | None = None
    # What it cannot work without. There is one: the permission to start
    # programs, "run_code".
    needs: frozenset[str] = field(default_factory=frozenset)
    # The version of the states it keeps in a session. Raise it when an older
    # state can no longer be read: sessions that have one must then be rotated.
    state_version: int = 1


@dataclass(frozen=True)
class Found:
    plugin: Plugin
    package: str  # that it came from
    version: str  # of the package; "built-in" for miragen's own
    builtin: bool


def blame(exc: BaseException) -> str:
    """The type of a plugin's exception, and the line of the plugin it came from.
    Never its text: a plugin that removes a secret may fail over just that, and
    the secret is then in the text."""
    at = [(frame.f_code.co_filename, line) for frame, line in traceback.walk_tb(exc.__traceback__)
          if not _ours(frame.f_globals.get("__name__") or "")]
    if not at:
        return type(exc).__name__
    file, line = [place for place in at if place[0] == at[0][0]][-1]
    return f"{type(exc).__name__} at {'/'.join(Path(file).parts[-2:])}:{line}"


_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")


def _ours(module: str) -> bool:
    return module.partition(".")[0] in ("miragen", "importlib", "asyncio", "pydantic") and (
        not module.startswith("miragen.harness.native.builtin."))


def bounded(work: Callable[[], Any], what: str, timeout_s: float = LOAD_TIMEOUT_S) -> Any:
    """Run plugin code that must not hang the process. A thread that never
    returns is left behind: containment in one process ends there."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["value"] = work()
        except BaseException as exc:  # SystemExit in a plugin must not end the agent
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True, name=f"miragen-plugin {what}")
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise PluginError(f"{what} did not finish within {timeout_s:g} s")
    if isinstance(error := out.get("error"), PluginError):
        raise error
    if error is not None:
        raise PluginError(f"{what} failed: {blame(error)}") from None
    return out["value"]


def find(group: str, name: str, builtins: Mapping[str, str]) -> Found:
    """The plugin `name`: miragen's own (`builtins`: name -> "module:attribute")
    or the one installed package that declares it in the entry-point `group`."""
    if not _NAME.fullmatch(name):  # it becomes part of paths
        raise PluginError(f"{name!r} is not a name a plugin can have: small letters, digits, "
                          "- and _, at most 63")
    installed = list(metadata.entry_points(group=group, name=name))
    if name in builtins:
        if installed:
            raise PluginError(f"plugin '{name}': an installed package claims the name of a "
                              "built-in plugin; uninstall it or have it renamed")
        module, _, attribute = builtins[name].partition(":")
        # The module comes from the caller's own table, a constant in miragen's
        # code. A profile only picks a name that is in it.
        plugin = bounded(lambda: getattr(importlib.import_module(module), attribute),  # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import
                         f"plugin '{name}': loading it")
        return Found(checked(plugin, name), "miragen", "built-in", True)
    if not installed:
        raise PluginError(f"plugin '{name}' is not installed (no package declares it in the "
                          f"entry-point group '{group}'). A profile cannot install one: add the "
                          "package to the image")
    if len(installed) > 1:
        owners = sorted(_owner(entry)[0] for entry in installed)
        raise PluginError(f"plugin '{name}' is declared by more than one package: "
                          f"{', '.join(owners)}")
    entry = installed[0]
    plugin = bounded(entry.load, f"plugin '{name}': loading it")
    return Found(checked(plugin, name), *_owner(entry), False)


def _owner(entry: metadata.EntryPoint) -> tuple[str, str]:
    """The package and its version, as far as its metadata says them."""
    about = entry.dist.metadata if entry.dist else None
    return tuple(str((about and about[key]) or "?") for key in ("Name", "Version"))  # type: ignore[return-value]


def checked(plugin: Any, name: str) -> Plugin:
    if not isinstance(plugin, Plugin):
        raise PluginError(f"plugin '{name}': its entry point is a {type(plugin).__name__}, "
                          "not a miragen Plugin")
    if plugin.name != name:
        raise PluginError(f"plugin '{name}' calls itself '{plugin.name}'")
    if plugin.api != API:
        raise PluginError(f"plugin '{name}' is written for plugin API {plugin.api!r}; "
                          f"this miragen speaks {API}")
    return plugin


def settings_of(plugin: Plugin, given: Mapping[str, Any]) -> BaseModel | None:
    """The plugin's typed settings from what the profile says."""
    if plugin.settings is None:
        if given:
            raise PluginError(f"plugin '{plugin.name}' takes no settings, "
                              f"got {', '.join(sorted(given))}")
        return None
    try:
        return plugin.settings.model_validate(dict(given))
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'settings'}: {_said(e)}"
                             for e in exc.errors())
        raise PluginError(f"plugin '{plugin.name}': {problems}") from None


def _said(error: Any) -> str:
    """What pydantic says of a setting. What the plugin's own check says can quote
    the value, which may be a secret from the environment: only its PluginError is
    passed on."""
    raised = error.get("ctx", {}).get("error")
    if isinstance(raised, PluginError):
        return str(raised)
    if error["type"] in _PYDANTIC_SAYS:
        return error["msg"]
    return f"the plugin's own check refused it ({type(raised).__name__ if raised else error['type']})"
