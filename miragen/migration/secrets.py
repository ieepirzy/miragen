"""Keeps an agent's own credentials out of a bundle.

Two different questions:

- `is_credential_path`: does the file's *name* say that it holds credentials?
- `SecretScan`: does this content hold a secret value the agent has right now,
  or something that looks like a key?

Neither proves that content is free of secrets. A conversation or a file can hold
anything somebody printed or pasted, so a bundle needs the same protection as the
workspace it came from.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict

from miragen.migration.streams import CHUNK, Readable
from miragen.observability import TOKEN_SHAPES

FindingKind = Literal["live_secret", "credential_shape", "tracked_credential_file"]

_NAMES = frozenset({
    ".env", ".envrc", "auth.json", ".credentials.json", "credentials.json", ".netrc", "_netrc",
    ".git-credentials", ".pgpass", ".pypirc", ".npmrc", ".htpasswd", "id_rsa", "id_dsa",
    "id_ecdsa", "id_ed25519", "service-account.json", "service_account.json",
})
_PATTERNS = (".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx", "*.ppk")
_PATHS = (".docker/config.json", ".kube/config")
_DIRECTORIES = frozenset({".ssh", ".aws", ".gnupg", ".azure", ".gcloud"})
# What a project commits to show which variables it wants.
_ENV_EXAMPLES = frozenset({".env.example", ".env.sample", ".env.template", ".env.dist"})

_SECRET_NAME = re.compile(
    r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|DSN|COOKIE)(?:_FILE)?$")
# A shorter value would match ordinary words.
_MIN_VALUE = 8

# The shapes that hardly ever mean anything else. The rest of the list (any bearer
# header, any URL with a password) fills test data and documentation, and a person
# who has to accept fifty of those accepts them all. With each, in lower case, what
# every match has in it: most content has none of these and is not searched further.
_CLEAR_SHAPES = {
    "private_key_block": ("private key",),
    "anthropic_key": ("sk-ant-",),
    "openai_key": ("sk-",),
    "github_token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    "slack_token": ("xox",),
}
_SHAPES = tuple((_CLEAR_SHAPES[name], shape, group) for name, shape, group in TOKEN_SHAPES
                if name in _CLEAR_SHAPES)
# A line break as JSON writes it, also in JSON inside JSON. Its letter would hide
# where the next word starts.
_ESCAPE = re.compile(r"\\+(?:[nrtbf]|u[0-9a-fA-F]{4})")
_ASCII = bytes(byte if byte < 0x80 else 0x20 for byte in range(256))
_OVERLAP = 16 << 10  # longer than a key, and than the values an environment holds


class Finding(BaseModel):
    """Where something was found and what kind of thing, never the thing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    kind: FindingKind
    where: str


def is_credential_path(path: str) -> bool:
    parts = PurePosixPath(path.lower()).parts
    name = parts[-1]
    if name in _ENV_EXAMPLES:
        return False
    return (name in _NAMES or any(part in _DIRECTORIES for part in parts)
            or any(fnmatchcase(name, pattern) for pattern in _PATTERNS)
            or "/".join(parts[-2:]) in _PATHS)


def live_values(environ: Mapping[str, str], extra: Iterable[str] = ()) -> list[str]:
    """The secret values this process holds, by the names of their variables."""
    named = (value for name, value in environ.items() if _SECRET_NAME.search(name.upper()))
    return sorted({value.strip() for value in (*named, *extra) if len(value.strip()) >= _MIN_VALUE})


class SecretScan:
    """Searches content for `values` and for the shapes of well-known keys."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        found: set[bytes] = set()
        for value in values:
            # As it is, and as it looks inside a JSON document.
            for text in (value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]):
                found.add(text.encode())
        self._values = sorted(found)
        self._overlap = max([_OVERLAP, *map(len, self._values)])

    def stream(self, where: str, source: Readable) -> list[Finding]:
        """What `source` holds, read to its end."""
        findings: dict[str, Finding] = {}
        window, chunk = b"", source.read(CHUNK)
        while chunk:
            window, chunk = window[-self._overlap:] + chunk, source.read(CHUNK)
            findings |= {f.id: f for f in self._search(where, window, last=not chunk)}
        return list(findings.values())

    def content(self, where: str, data: bytes) -> list[Finding]:
        return self.stream(where, io.BytesIO(data))

    def _search(self, where: str, data: bytes, *, last: bool) -> Iterator[Finding]:
        if any(value in data for value in self._values):
            # Without a digest of the value: it could be tried against guesses.
            yield Finding(id=_finding_id("live_secret", where.encode()), kind="live_secret", where=where)
        text = data.translate(_ASCII).decode("ascii")
        lower = text.lower()
        shapes = [(shape, group) for marks, shape, group in _SHAPES
                  if any(mark in lower for mark in marks)]
        if not shapes:
            return
        text = _ESCAPE.sub(" ", text)
        for shape, group in shapes:
            for match in shape.finditer(text):
                if match.end() == len(text) and not last and len(match[0]) < self._overlap:
                    continue  # may go on; the next window has all of it
                yield Finding(id=_finding_id("credential_shape", match[group].encode()),
                              kind="credential_shape", where=where)


def tracked_credential_file(path: str) -> Finding:
    return Finding(id=_finding_id("tracked_credential_file", path.encode()),
                   kind="tracked_credential_file", where=path)


def _finding_id(kind: str, what: bytes) -> str:
    """The same find gets the same id again, so that accepting one accepts that one.
    A key that is in twenty versions of a test file is one find in twenty places."""
    return hashlib.sha256(kind.encode() + b"\0" + what).hexdigest()[:16]
