"""What the operator allows, from a TOML file."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_exec.limits import DEFAULT

BUILT_IN = ("read", "list", "search", "git")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Command:
    """A command the model may run by its name."""

    name: str
    argv: tuple[str, ...]
    # Every further argument has to match one of these, whole. None by default.
    args: tuple[re.Pattern[str], ...] = ()
    read_only: bool = False

    def allows(self, arg: str) -> bool:
        # A pattern meant for file names must not let a flag through.
        return any(pattern.fullmatch(arg) and (
            not arg.startswith("-") or pattern.pattern.startswith(("-", r"\-", "(?:-")))
            for pattern in self.args)


@dataclass(frozen=True)
class Config:
    roots: tuple[Path, ...] = ()
    refuse: tuple[str, ...] = ()
    commands: tuple[Command, ...] = ()
    result_chars: int = DEFAULT.result_chars
    time_limit_s: float = DEFAULT.graph_timeout_s
    log: Path | None = None
    source: Path | None = None


def load(path: Path) -> Config:
    try:
        raw = tomllib.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from None
    try:
        known = {"roots", "refuse", "commands", "result_chars", "time_limit_s", "log"}
        if unknown := sorted(raw.keys() - known):
            raise ConfigError(f"unknown setting {', '.join(unknown)}; there is: "
                              + ", ".join(sorted(known)))
        base = path.resolve().parent
        chars = raw.get("result_chars", DEFAULT.result_chars)
        if not isinstance(chars, int) or not 2_000 <= chars <= 100_000:
            raise ConfigError("result_chars is a number from 2,000 to 100,000")
        seconds = raw.get("time_limit_s", DEFAULT.graph_timeout_s)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 1 <= seconds <= 86_400:
            raise ConfigError("time_limit_s is a number of seconds, 1 or more")
        log = raw.get("log")
        return Config(
            roots=tuple(base / os.path.expanduser(root) for root in _texts(raw, "roots")),
            refuse=_texts(raw, "refuse"), result_chars=chars, source=path,
            time_limit_s=float(seconds),
            log=base / os.path.expanduser(log) if isinstance(log, str) else None,
            commands=tuple(_command(name, one) for name, one
                           in _table(raw.get("commands", {}), "commands").items()))
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from None


def _command(name: str, raw: Any) -> Command:
    where = f"commands.{name}"
    one = _table(raw, where)
    if name in BUILT_IN or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", name):
        raise ConfigError(f"{where}: choose another name (lower case; not {', '.join(BUILT_IN)})")
    if unknown := sorted(one.keys() - {"argv", "args", "read_only"}):
        raise ConfigError(f"{where}: unknown setting {', '.join(unknown)}")
    argv = _texts(one, "argv")
    if not argv:
        raise ConfigError(f'{where}: "argv" is the command as a list, e.g. ["pytest", "-q"]')
    try:
        args = tuple(re.compile(pattern) for pattern in _texts(one, "args"))
    except re.error as exc:
        raise ConfigError(f"{where}: args: {exc}") from None
    read_only = one.get("read_only", False)
    if not isinstance(read_only, bool):
        raise ConfigError(f"{where}: read_only is true or false")
    return Command(name, argv, args, read_only)


def _table(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} is a table")
    return raw


def _texts(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    found = raw.get(key, [])
    if not isinstance(found, list) or not all(isinstance(one, str) and one for one in found):
        raise ConfigError(f"{key} is a list of texts")
    return tuple(found)
