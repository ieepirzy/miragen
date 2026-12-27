"""Keeps an agent's own credentials out of a bundle.

A value that the agent has now, in its environment, stops an export: whoever gets the
bundle could use it. Something that only looks like a key is listed in the answer, and
the export goes on: it is encrypted for one known target, and test data looks the same.

Neither proves that content is free of secrets. A conversation can hold anything
somebody printed or pasted, so at both ends a bundle's content needs the same
protection as the conversation itself.
"""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from copy import copy
from dataclasses import dataclass, field
from fnmatch import translate
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict

from miragen.migration.errors import CannotCarry
from miragen.migration.streams import CHUNK, Readable
from miragen.observability import TOKEN_SHAPES

# Files that hold credentials, by name. Lower case, as they are compared.
_NAMES = frozenset({
    ".envrc", "auth.json", ".credentials.json", "credentials.json", ".netrc", "_netrc",
    ".git-credentials", ".pgpass", ".pypirc", ".npmrc", ".htpasswd", "service-account.json",
    "service_account.json", "kubeconfig", ".vault-token", ".dockercfg", ".my.cnf", ".s3cfg", ".boto",
})
_PATTERNS = (
    ".env", ".env[.~-]*", "*.env", ".envrc.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks",
    "*.keystore", "*.kdbx", "*.ppk", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    "client_secret*.json",
)
# What a project commits to show which variables it wants, and public keys.
_HARMLESS = (".env.example", ".env.sample", ".env.template", ".env.dist", "example.env",
             "sample.env", "template.env", "id_*.pub")
_BY_PATTERN, _NO_CREDENTIAL = (re.compile("|".join(map(translate, patterns)))
                               for patterns in (_PATTERNS, _HARMLESS))
_DIRECTORIES = frozenset({".ssh", ".aws", ".gnupg", ".azure", ".gcloud"})
# Of these directories, files or whole trees below them.
_PATHS = (
    ".docker/config.json", ".kube/config", ".config/gh/hosts.yml", ".config/gcloud",
    ".config/git/credentials", ".cargo/credentials", ".cargo/credentials.toml", ".gem/credentials",
    ".terraform.d/credentials.tfrc.json", ".m2/settings.xml",
)

_LAST = frozenset(path.rpartition("/")[2] for path in _PATHS)

# Variables whose value is a secret. The short words only as a word of their own:
# COMPAT is no PAT, and PWD is the working directory.
_SECRET_NAME = re.compile(
    r"(?:(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|COOKIE)S?"
    r"|(?:^|_)(?:PASS|PAT|PW|DSN|AUTH|HEADERS?)|_PWD)"
    r"(?:_(?:[0-9]+|RO|RW|B64|BASE64))?(?:_FILE)?$")
_URL_PASSWORD = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^/?#@:\s]*:([^/?#\s]+)@")
_SCHEME = re.compile(r"^(?:Basic|Bearer|Token|ApiKey)\s+(\S.*)$", re.IGNORECASE)
_MIN_VALUE = 12
# Words, also several of them: `production`, `local-development`. In capitals and
# small letters mixed, it may be a key.
_PLAIN = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+)(?:[-_. ](?:[A-Z]?[a-z]+|[A-Z]+))*")
_MAX_SECRET_FILE = 64 << 10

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
_ADDRESSES = tuple((name, ("://",), shape) for name, shape, _ in TOKEN_SHAPES
                   if name == "url_credentials")
# A line break as JSON writes it, also in JSON inside JSON. Its letter would hide
# where the next word starts. (?<!\\): a long run of backslashes is tried once.
_ESCAPE = re.compile(r"(?<!\\)\\+(?:[nrtbf]|u[0-9a-fA-F]{4})")
_ASCII = bytes(byte if byte < 0x80 else 0x20 for byte in range(256))
_OVERLAP = 16 << 10  # longer than a key, and than the values an environment holds


class Finding(BaseModel):
    """Where something was found and what kind of thing, never the thing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    where: str
    kind: Literal["live_value", "looks_like"]
    name: str  # of the variable that has this value, or of what it looks like


def credential_file(where: str) -> Finding:
    """Listed, not left out: git has this file, so without it the copy would differ."""
    return Finding(where=where, kind="looks_like", name="credential_file")


def is_credential_path(path: str) -> bool:
    path = path.lower()
    parts = path.split("/")
    if _NO_CREDENTIAL.fullmatch(parts[-1]):
        return False
    return (parts[-1] in _NAMES or not _DIRECTORIES.isdisjoint(parts)
            or _BY_PATTERN.fullmatch(parts[-1]) is not None
            or any(f"/{below}/" in f"/{path}/" for below in _PATHS))


@lru_cache(maxsize=1 << 16)  # a history has the same few names again and again
def may_be_credential(name: str) -> bool:
    """Whether a path that ends with `name` can be one, whatever comes before."""
    return is_credential_path(name) or name.lower() in _LAST


def refuse_live_values(findings: Iterable[Finding]) -> None:
    """Nobody can allow one of these. The way on is to change the credential: then
    the old value, wherever it is, is worth nothing."""
    if live := sorted({(found.name, found.where) for found in findings
                       if found.kind == "live_value"}):
        raise CannotCarry("change these credentials first, their values would travel: "
                          + ", ".join(f"{name} (in {where})" for name, where in live))


@dataclass(frozen=True)
class LiveValues:
    """The secrets this process has: what is searched for, by variable, and the
    variables that hold something which cannot be told from ordinary text."""

    searched: dict[str, tuple[str, ...]] = field(default_factory=dict)
    skipped: tuple[str, ...] = ()


def live_values(environ: Mapping[str, str]) -> LiveValues:
    """What counts as a secret: a value by the name of its variable, what a
    variable's file holds, and the password in any address."""
    searched: dict[str, tuple[str, ...]] = {}
    skipped = []
    for name, value in sorted(environ.items()):
        parts = _secret_parts(name, value.strip())
        if parts is None:
            continue
        if fit := tuple(sorted({part for part in parts if _can_be_told(part)})):
            searched[name] = fit
        else:
            skipped.append(name)
    return LiveValues(searched, tuple(skipped))


def _secret_parts(name: str, value: str) -> list[str] | None:
    """None: this variable holds no secret."""
    if not value:
        return None
    parts = []
    if password := _URL_PASSWORD.match(value):
        parts += [password[1], unquote(password[1])]
    name = name.upper()
    if _SECRET_NAME.search(name) and "PUBLIC" not in name:
        if name.endswith("_FILE") or (value.startswith("/") and os.path.isfile(value)):
            # The path is no secret, and a conversation may well mention it.
            return [*parts, _file_secret(Path(value))]
        parts.append(value)
        for header in value.split(",") if "HEADER" in name else [value]:
            header = unquote(header.partition("=")[2]).strip() if "HEADER" in name else header
            scheme = _SCHEME.match(header)
            parts.append(scheme[1] if scheme else header)
    return parts or None


def _file_secret(path: Path) -> str:
    """Empty when there is nothing that can be searched for."""
    try:
        if not os.path.isfile(path) or path.stat().st_size > _MAX_SECRET_FILE:
            return ""
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def _can_be_told(value: str) -> bool:
    return len(value) >= _MIN_VALUE and not _PLAIN.fullmatch(value)


class SecretScan:
    """Searches content for live values and for the shapes of well-known keys."""

    def __init__(self, live: LiveValues | None = None) -> None:
        self._shapes = _SHAPES
        self._values = [(name, form) for name, values in (live or LiveValues()).searched.items()
                        for value in values for form in _forms(value)]
        self._overlap = max([_OVERLAP, *(len(form) for _, form in self._values)])

    def with_addresses(self) -> SecretScan:
        """The same, which also knows an address with a password in it."""
        other = copy(self)
        other._shapes = _SHAPES + _ADDRESSES
        return other

    def stream(self, where: str, source: Readable) -> list[Finding]:
        """What `source` holds, read to its end."""
        findings: set[Finding] = set()
        window, chunk = b"", source.read(CHUNK)
        while chunk:
            window, chunk = window[-self._overlap:] + chunk, source.read(CHUNK)
            findings |= {Finding(where=where, kind=kind, name=name)
                         for kind, name in self._search(window, last=not chunk)}
        return sorted(findings, key=lambda found: (found.kind, found.name))

    def content(self, where: str, data: bytes) -> list[Finding]:
        return self.stream(where, io.BytesIO(data))

    def _search(self, data: bytes, *, last: bool) -> Iterator[tuple[str, str]]:
        yield from (("live_value", name) for name, form in self._values if form in data)
        text = data.translate(_ASCII).decode("ascii")
        lower = text.lower()
        shapes = [(name, shape) for name, marks, shape in self._shapes if any(mark in lower for mark in marks)]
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
    return {form.encode() for form in {value} | once | {f for text in once for f in written(text)}}
