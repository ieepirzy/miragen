"""What the operator allows, from a TOML file."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from graph_exec import filters
from graph_exec.limits import DEFAULT
from graph_exec.reading import Reader

BUILT_IN = ("read", "list", "search", "git")
MAX_ARG = 200
_UP = re.compile(r"(?<!\.)\.\.(?:/|\Z)")  # not "./...", nor "main..topic"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Command:
    """A command the model may run by its name."""

    name: str
    argv: tuple[str, ...]
    # Every further argument has to match one of these, whole: `flags` if it
    # starts with "-", else `args`. So a pattern for file names lets no flag
    # through. None by default.
    args: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    read_only: bool = False

    async def refuses(self, given: Sequence[str]) -> str | None:
        """Why these arguments are not taken, or None."""
        for arg in given:
            if len(arg) > MAX_ARG:
                return f"an argument of {self.name} has at most {MAX_ARG} characters"
            if _UP.search(arg):
                return f"{self.name} does not take {arg!r}: '..' leads out of a folder"
        flags = [arg for arg in given if arg.startswith("-")]
        others = [arg for arg in given if not arg.startswith("-")]
        for allowed, asked in ((self.flags, flags), (self.args, others)):
            try:
                fit = await Reader(DEFAULT.reading).read(partial(filters.fit, allowed, asked))
            except (TimeoutError, filters.FilterError) as exc:
                return f"the arguments of {self.name} could not be checked ({exc or 'it took too long'})"
            if wrong := [arg for arg in asked if arg not in fit]:
                return (f"{self.name} does not take {wrong[0]!r}; it takes: "
                        + (" or ".join((*self.flags, *self.args)) or "no arguments"))
        return None


@dataclass(frozen=True)
class Config:
    roots: tuple[Path, ...] = ()
    refuse: tuple[str, ...] = ()
    commands: tuple[Command, ...] = ()
    result_chars: int = DEFAULT.result_chars
    time_limit_s: float = DEFAULT.graph_timeout_s
    log: Path | None = None
    git_needs_landlock: bool = False
    source: Path | None = None


def load(path: Path) -> Config:
    try:
        raw = tomllib.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from None
    try:
        known = {"roots", "refuse", "commands", "result_chars", "time_limit_s", "log",
                 "git_needs_landlock"}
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
        needs = raw.get("git_needs_landlock", False)
        if not isinstance(needs, bool):
            raise ConfigError("git_needs_landlock is true or false")
        log = raw.get("log")
        return Config(
            roots=tuple(base / os.path.expanduser(root) for root in _texts(raw, "roots")),
            refuse=_texts(raw, "refuse"), result_chars=chars, source=path,
            time_limit_s=float(seconds), git_needs_landlock=needs,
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
    if unknown := sorted(one.keys() - {"argv", "args", "flags", "read_only"}):
        raise ConfigError(f"{where}: unknown setting {', '.join(unknown)}")
    argv = _texts(one, "argv")
    if not argv:
        raise ConfigError(f'{where}: "argv" is the command as a list, e.g. ["pytest", "-q"]')
    args, flags = _texts(one, "args"), _texts(one, "flags")
    for pattern in (*args, *flags):
        try:
            re.compile(pattern)  # by itself first: "a)(b" is only valid within the brackets
            re.compile(filters.whole(pattern))
        except re.error as exc:
            raise ConfigError(f"{where}: {pattern!r}: {exc}") from None
    if misplaced := [pattern for pattern in args if pattern.startswith("-")]:
        raise ConfigError(f'{where}: "args" is for arguments that do not start with "-"; put '
                          f'{misplaced[0]!r} into "flags"')
    read_only = one.get("read_only", False)
    if not isinstance(read_only, bool):
        raise ConfigError(f"{where}: read_only is true or false")
    return Command(name, argv, args, flags, read_only)


def _table(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} is a table")
    return raw


def _texts(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    found = raw.get(key, [])
    if not isinstance(found, list) or not all(isinstance(one, str) and one for one in found):
        raise ConfigError(f"{key} is a list of texts")
    return tuple(found)
