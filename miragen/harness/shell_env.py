"""An agent's variables, for the commands it runs in its shell (MiraRun ADR-066).

**Off unless the platform names a file** in ``MIRAGEN_SHELL_ENV_FILE``. No spoke
does yet.

The spoke writes the file with ``shell_file``, before the agent starts, and
mounts it read-only. Claude Code runs it before each Bash command
(``CLAUDE_ENV_FILE``). That is the only way the variables reach anything: they
are never in the environment of MiraGen, of the harness, of a hook or of an MCP
server, and nothing here reads the file. So no name in it can change how those
behave.

``CLAUDE_CODE_SHELL_PREFIX`` is not used: it would also wrap hooks and stdio MCP
servers, which are the platform's.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from miragen.edf_v1alpha2 import validate_environment
from miragen.harness.base import PYDANTIC_AI, parse_harness_model
from miragen.models import AgentProfile

# Where the spoke mounted the file. Not a name an environment, or a profile's
# env_passthrough, may use.
FILE_ENV = "MIRAGEN_SHELL_ENV_FILE"
# Claude Code's own name for it.
CLAUDE_ENV_FILE = "CLAUDE_ENV_FILE"

# Harnesses that give an agent no way to run a command in its container.
_WITHOUT_SHELL = frozenset({PYDANTIC_AI, "grok-build", "codex"})


class ShellEnvError(RuntimeError):
    """The file cannot be used. Never says what is in it."""


def has_shell(profile: AgentProfile) -> bool:
    """Whether MiraGen gives this agent a way to run commands. Whatever is not
    known to have none counts as having one: a new harness, and a plugin of the
    native harness that is not built in.

    A tool the profile brings itself, such as an MCP server that runs commands
    somewhere, is not looked at."""
    if profile.spec is None:
        return True
    name = parse_harness_model(profile.spec.model)[0]
    if name in _WITHOUT_SHELL:
        return False
    if name == "claude-code":
        harness = profile.spec.harness
        return harness is not None and harness.posture != "locked"
    if name == "native":
        from miragen.harness.native.parts import BUILTINS

        native = profile.spec.native
        return native is not None and any(
            settings is not False and plugin not in BUILTINS
            for plugin, settings in native.plugins.items())
    return True


def shell_file(document: Any) -> str:
    """The file for a v1alpha2 environment. Takes the document, not a list of
    variables, so that nothing unchecked can be written: EDFValidationError for
    a refused name or value."""
    variables = validate_environment(document).spec.variables
    return "".join(f"export {name}={_quoted(value)}\n" for name, value in sorted(variables.items()))


def _quoted(value: str) -> str:
    # Inside single quotes the shell takes everything as it is, newlines too.
    return "'" + value.replace("'", "'\\''") + "'"


def _changeable(path: Path) -> bool:
    """Whether this process, and so the agent, could change `path`. The owner
    can, whatever the mode says, unless the file system is read-only."""
    if os.access(path, os.W_OK):
        return True
    read_only = bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    return path.stat().st_uid == os.geteuid() and not read_only


def shell_env_file() -> Path | None:
    """The file the platform named, or None. One that is missing, or that the
    agent could change for its next run, is refused: an agent does not start
    without the variables it was given, or with some that nobody gave it."""
    raw = os.environ.get(FILE_ENV)
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        raise ShellEnvError(f"{FILE_ENV} is not an absolute path")
    try:
        # A mounted ConfigMap's files are links: judge where they lead too.
        real = path.resolve(strict=True)
        if not stat.S_ISREG(real.stat().st_mode) or not os.access(real, os.R_OK):
            raise ShellEnvError(f"{FILE_ENV}: not a readable file")
        if any(_changeable(p) for p in {real, real.parent, path.parent}):
            raise ShellEnvError(f"{FILE_ENV}: the agent could change this file; mount it read-only")
    except OSError as error:
        raise ShellEnvError(f"{FILE_ENV}: {error.strerror or type(error).__name__}") from error
    return path


__all__ = ["CLAUDE_ENV_FILE", "FILE_ENV", "ShellEnvError", "has_shell", "shell_env_file", "shell_file"]
