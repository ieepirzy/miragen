"""Keeps an agent's own credentials out of a bundle.

A credential that the agent has now, in its environment and under a name that says so,
stops an export: whoever gets the bundle could use it. What was next to one and may be anything, and what only looks
like a key, is listed in the answer, and the export goes on: it is encrypted for one
known target, and an account's number or test data looks the same.

Neither proves that content is free of secrets. A conversation can hold anything
somebody printed or pasted, so at both ends a bundle's content needs the same
protection as the conversation itself.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

from miragen.migration.errors import CannotCarry, quoted
from miragen.migration.secret_parts import SecretParts
from miragen.migration.streams import CHUNK, Readable
from miragen.observability import TOKEN_SHAPES

# The shapes that hardly ever mean anything else. The rest of the list (any bearer
# header, any URL with a password) fills documentation, and nobody reads a list of
# fifty of those. With each, in lower case, what every match has in it: most content
# has none of these and is not searched further.
_CLEAR_SHAPES = {
    "private_key_block": ("private key",),
    "anthropic_key": ("sk-ant-",),
    "openai_key": ("sk-",),
    "github_token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    "slack_token": ("xox",),
}
_SHAPES = tuple((name, _CLEAR_SHAPES[name], shape) for name, shape, _ in TOKEN_SHAPES
                if name in _CLEAR_SHAPES)
# A line break as JSON writes it, also in JSON inside JSON. Its letter would hide
# where the next word starts. (?<!\\): a long run of backslashes is tried once.
_ESCAPE = re.compile(r"(?<!\\)\\+(?:[nrtbf]|u[0-9a-fA-F]{4})")
_ASCII = bytes(byte if byte < 0x80 else 0x20 for byte in range(256))
_SHOWN = 20
_OVERLAP = 16 << 10  # longer than a key, and than the values an environment holds


class Finding(BaseModel):
    """Where something was found and what kind of thing, never the thing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    where: str
    kind: Literal["live_value", "beside_secret", "looks_like"]
    # Of the variable that has this value, with the name inside it (`X_KEYS: 'laptop'`)
    # when it was only next to a secret. Or of the kind of key.
    name: str


def refuse_live_values(findings: Iterable[Finding]) -> None:
    """Nobody can allow one of these. The way on is to change the credential: then
    the old value, wherever it is, is worth nothing."""
    if live := _shown(findings, "live_value"):
        raise CannotCarry(f"change these credentials first, their values would travel: {live}")


def to_look_at(findings: Iterable[Finding]) -> str:
    """For the answer of an export that goes on. Empty when there is nothing."""
    beside = _shown(findings, "beside_secret")
    return beside and ("these values stand next to a credential in the agent's environment, and they "
                       f"travel: {beside}. Look whether they are secrets too, and change those that are")


def _shown(findings: Iterable[Finding], kind: str) -> str:
    places = sorted({(found.name, found.where) for found in findings if found.kind == kind})
    more = f" and {len(places) - _SHOWN} more" if len(places) > _SHOWN else ""
    return ", ".join(f"{name} (in {quoted([where])})" for name, where in places[:_SHOWN]) + more


@dataclass(frozen=True)
class LiveValues:
    """The secrets this process has, by variable, and what is next to them there under
    another name (`X_KEYS: 'laptop'`). Both are searched for. And the variables that
    hold, or by their name may hold, something that is not, with its name in the value
    as well. One variable can be in all three."""

    searched: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)
    beside: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)
    skipped: tuple[str, ...] = ()


def live_values(environ: Mapping[str, str]) -> LiveValues:
    """The name of a variable decides: then its whole value is searched for and each
    part of it. What opens an address counts whatever the name, and so does what a
    name inside the value calls a secret."""
    parts = {name: SecretParts(name, value) for name, value in sorted(environ.items())}
    return LiveValues(
        {name: tuple(sorted(held.found)) for name, held in parts.items() if held.found},
        {name + (f": {quoted([inner])}" if inner else ""): tuple(sorted(texts))
         for name, held in parts.items() for inner, texts in held.beside.items()},
        tuple(name + (f": {quoted(inner)}" if (inner := sorted(held.missed - {""})) else "")
              for name, held in parts.items() if held.missed))


class SecretScan:
    """Searches content for live values and for the shapes of well-known keys."""

    def __init__(self, live: LiveValues | None = None) -> None:
        live = live or LiveValues()
        values = [(kind, name, form)
                  for kind, named in (("live_value", live.searched), ("beside_secret", live.beside))
                  for name, values in named.items() for value in values for form in _forms(value)]
        # The longest first: of a value that is part of another, nothing is left.
        self._values = sorted(values, key=lambda value: -len(value[2]))
        self._overlap = max([_OVERLAP, *(len(form) for *_, form in self._values)])

    def stream(self, where: str, source: Readable) -> list[Finding]:
        """What `source` holds, read to its end."""
        where = self.without_live_values(where)
        findings: set[Finding] = set()
        window, chunk = b"", source.read(CHUNK)
        while chunk:
            window, chunk = window[-self._overlap:] + chunk, source.read(CHUNK)
            findings |= {Finding(where=where, kind=kind, name=name)
                         for kind, name in self._search(window, last=not chunk)}
        return sorted(findings, key=lambda found: (found.kind, found.name))

    def content(self, where: str, data: bytes) -> list[Finding]:
        return self.stream(where, io.BytesIO(data))

    def without_live_values(self, text: str) -> str:
        """For a message or a list: a file can have a secret as its name."""
        for _, name, form in self._values:
            text = text.replace(form.decode(errors="surrogateescape"), f"<{name}>")
        return text

    def _search(self, data: bytes, *, last: bool) -> Iterator[tuple[str, str]]:
        yield from ((kind, name) for kind, name, form in self._values if form in data)
        text = data.translate(_ASCII).decode("ascii")
        lower = text.lower()
        shapes = [(name, shape) for name, marks, shape in _SHAPES if any(mark in lower for mark in marks)]
        if not shapes:
            return
        text = _ESCAPE.sub(" ", text)
        for name, shape in shapes:
            matches = list(shape.finditer(text))
            # One that ends with the text may go on; the next window has all of it.
            if any(match.end() < len(text) or last or len(match[0]) >= self._overlap
                   for match in matches):
                yield "looks_like", name
            if matches:  # an Anthropic key would be an OpenAI key as well
                text = shape.sub(" ", text)


def _forms(value: str) -> set[bytes]:
    """As it is, as a JSON document has it, and as one inside a string of another."""
    def written(text: str) -> set[str]:
        return {json.dumps(text, ensure_ascii=escaped)[1:-1] for escaped in (True, False)}

    once = written(value)
    # Bytes that are no UTF-8 are in the environment as Python writes them.
    return {form.encode(errors="surrogateescape") for form in {value} | once | {f for text in once for f in written(text)}}
