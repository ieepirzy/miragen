"""The secrets in one variable of the environment.

A variable can hold more than one: a list of keys, JSON, headers, a private key of many
lines. Each may turn up alone, so the whole value counts and each part of it as well.

Whatever could be a secret and is not searched for makes the answer name the variable.
That does not depend on knowing every way to write a list: at the end each run of
letters and digits that is long enough has to be accounted for (`_account`).
"""

from __future__ import annotations

import json
import os
import re
from base64 import b64decode, b64encode
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

# Names whose value is a secret. The short words only as a word of their own: COMPAT
# is no PAT, and PWD is the working directory.
_SECRET_NAME = re.compile(
    r"(?:(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|COOKIE)S?|AUTHORIZATION"
    r"|(?:^|_)(?:PASS|PAT|PW|DSN|AUTH|HEADERS?)|_PWD)"
    r"(?:_(?:V?[0-9]+|RO|RW|B64|BASE64|PROD(?:UCTION)?|LIVE|TEST|STAGING|DEV))?(?:_FILE)?$")
_PUBLIC_KEY = re.compile(r"(?:^|_)PUBLIC_KEYS?(?:_|$)")
# Any other name with one of these is not searched for, and the answer says so. PATH is
# no PAT and AUTHOR no AUTH; the socket of an ssh agent opens nothing elsewhere.
_MAY_BE_SECRET = re.compile(
    r"KEY|TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|COOKIE|CREDS|PASS(?:_|$)"
    r"|(?:^|_)(?:AUTH(?!_SOCK)|PAT)(?:_|$)")
# Names inside a value for what is no secret, when another one there says which is. Half
# of all conversations have the project, the region or `application/json` in them.
# Searched for, that would stop every export, and changing the credential would not help.
_HARMLESS = re.compile(
    r"^(?:TYPE|NAME|MODEL|REGION|PROJECT(?:_ID)?|CLIENT_(?:ID|EMAIL)|EMAIL|USER(?:NAME)?"
    r"|HOST(?:NAME)?|PORT|UNIVERSE_DOMAIN|CONTENT_TYPE|ACCEPT|USER_AGENT)$|_URIS?$|_CERT_URL$")

_MIN_VALUE = 12
# Words, also several of them: `production`, `local-development`. In capitals and
# small letters mixed, it may be a key.
_PLAIN = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+)(?:[-_. ](?:[A-Z]?[a-z]+|[A-Z]+))*")
_MAX_FILE = 64 << 10

# Commas, semicolons, line ends, and the space before the next `name=`.
_BETWEEN = re.compile(r"[,;\r\n]+|(?<!\s)\s+(?=[\w.-]+=[^=\s])")
_AROUND = " \t\r\n\"'`{}[]()<>-:"
# `name: value` or `name=value`, and not the `=` at the end of base64.
_PAIR = re.compile(r"([\w.-]+)[\"']?\s*[:=]\s*(?![=\s])(.+)", re.DOTALL)
_SECTION = re.compile(r"\[[\w .-]{1,40}\]")  # of an INI file
_SCHEME = re.compile(r"(?:Basic|Bearer|Token|ApiKey)\s+(\S.*)", re.IGNORECASE | re.DOTALL)

_LOGIN = re.compile(r"://([^/?#\s]*)@")
_QUERY = re.compile(r"[?&]([\w.-]+)=([^&#\s\"']+)")
_ADDRESS = re.compile(r"[a-zA-Z][\w+.-]*://\S+")
_HOST = re.compile(r"://[^/?#\s]*")
# GitHub takes a token as the user name, and this in place of a password.
_NO_PASSWORD = ("", "x-oauth-basic")

# What a key is made of. Base64 has a / in it, and a path may have a key at its end.
_RUN = re.compile(r"[\w+/.~%-]{12,}={0,2}")
_BASE64 = re.compile(r"(?:[A-Za-z0-9+/]{4})+|[A-Za-z0-9+/]+={1,2}")

# With \n written as two characters too, as some keep a key in a variable.
_PEM = re.compile(r"-----BEGIN ([A-Z0-9 ]+)-----(.*?)(?:-----END [A-Z0-9 ]+-----(?:\\[nr])*|\Z)",
                  re.DOTALL)
_KEY_LINE = re.compile(r"[A-Za-z0-9+/]{40,}=*")
_OPENSSH = "b3BlbnNzaC1rZXktdjEA"  # openssh-key-v1
_LONGEST_EC = 400  # characters; the shortest RSA key has twice as many


def _says_secret(name: str) -> bool:
    name = name.upper().replace("-", "_")
    return _SECRET_NAME.search(name) is not None and _PUBLIC_KEY.search(name) is None


def _says_secret_inside(name: str) -> bool:
    """A name in a value. There PWD is a password."""
    return _says_secret("_" + name)


def _is_harmless(name: str) -> bool:
    return _HARMLESS.search(name.upper().replace("-", "_")) is not None


def _label(name: str) -> str:
    """For the answer. A name that could be a key itself is not repeated there."""
    return "" if _can_be_told(name) else name


class SecretParts:
    """`found` is what to search for. `missed` is what the variable holds, or by its name
    may hold, besides: too short, a plain word, a file that cannot be read, or written in
    a way that is not known here. By its name inside the value, "" if it has none."""

    def __init__(self, name: str, value: str) -> None:
        self.found: set[str] = set()
        self.missed: set[str] = set()
        self._no_secret: set[str] = set()  # names and harmless values, for `_account`
        if not (value := value.strip()):
            return
        name = name.upper()
        if _says_secret(name):
            if name.endswith("_FILE") or (value.startswith("/") and os.path.isfile(value)):
                # The path is no secret, and a conversation may well mention it.
                value = _content(Path(value))
            self._value(value, "")
        else:
            if _MAY_BE_SECRET.search(name):
                self.missed.add("")
            self._ordinary(value)

    def _add(self, text: str, name: str) -> None:
        if _can_be_told(text):
            self.found.add(text)
        else:
            self.missed.add(name)

    def _value(self, text: str, name: str) -> None:
        self._add(text, name)
        self._addresses(text, name)
        self._text(text, name)

    def _ordinary(self, text: str) -> None:
        """The variable's own name says nothing. What opens an address counts, and so does
        what a name inside the value calls a secret."""
        waiting: list[Any] = [text]
        while waiting:
            node = waiting.pop()
            if isinstance(node, dict):
                for name, value in node.items():
                    headers = isinstance(value, dict) and name.lower().endswith("headers")
                    if value and _says_secret_inside(name) and not headers:
                        self._document(value, _label(name))
                    else:
                        waiting += [name, value]
            elif isinstance(node, list):
                waiting += node
            elif isinstance(node, str):
                if (document := _json(node.strip())) is not None and document != node:
                    waiting.append(document)
                    continue
                self._addresses(node, "")
                for item in _BETWEEN.split(node):
                    pair = _PAIR.match(item.strip(_AROUND))
                    if pair and _says_secret_inside(pair[1]):
                        self._inside(pair[2], _label(pair[1]))

    def _addresses(self, text: str, name: str) -> None:
        for match in _LOGIN.finditer(text):
            first = match[1].partition("@")[0]
            # A password may have an @ in it, and text may go on after the address.
            for login in {match[1], first} if ":" in first else {match[1]}:
                user, _, password = login.partition(":")
                if password not in _NO_PASSWORD:
                    self._add(password, name)
                    self._add(unquote(password), name)
                elif len(user) >= _MIN_VALUE:  # `git` or `postgres` is no token
                    self._add(user, name)
                    self._add(unquote(user), name)
        if "://" in text:
            for inner, value in _QUERY.findall(text):
                if _says_secret_inside(inner):
                    self._add(value, name)
                    self._add(unquote(value), name)

    def _text(self, text: str, name: str) -> None:
        if (document := _json(text.strip())) is not None:
            return self._document(document, name)
        for kind, body in _PEM.findall(text):
            lines = _key_lines(body) if "PRIVATE KEY" in kind else set()
            self.found |= lines
            if not lines:
                self.missed.add(name)
        rest = _PEM.sub("\n", text)
        items = []
        for item in _BETWEEN.split(rest):
            if _SECTION.fullmatch(item.strip()) and not _can_be_told(item.strip(" []")):
                continue
            item = item.strip(_AROUND)
            pair = _PAIR.match(item)
            items.append((pair[1], pair[2]) if pair else ("", item))
        for inner, item in self._to_search(items, name):
            for form in {item, unquote(item)}:
                self._inside(form, inner)
        self._account(rest, name)

    def _document(self, document: Any, name: str) -> None:
        waiting = [(name, document)]
        while waiting:
            name, node = waiting.pop()
            if isinstance(node, dict):
                names = [inner for inner in node if _can_be_told(inner)]
                if any(map(_says_secret_inside, node)):
                    if not all(_is_harmless(inner) or _says_secret_inside(inner) for inner in names):
                        self.missed.add(name)
                else:  # {"the key": "whose it is"}, or a name with more below it
                    waiting += [(name, inner) for inner in names if isinstance(node[inner], str)]
                    if not all(isinstance(node[inner], str) for inner in names):
                        self.missed.add(name)
                waiting += self._to_search(node.items(), name)
            elif isinstance(node, list):
                waiting += [(name, one) for one in node]
            elif isinstance(node, str) and node:
                self._value(node, name)

    def _to_search[T](self, named: Iterable[tuple[str, T]], above: str) -> list[tuple[str, T]]:
        """All, but if a name says which one is a secret, not what is harmless next to it.
        With the name that the answer may show for each."""
        named = [(name, value) for name, value in named if value]
        if not any(_says_secret_inside(name) for name, _ in named):
            self._names(name for name, _ in named)
            return [(above, value) for _, value in named]
        left = []
        for name, value in named:
            if name and isinstance(value, str) and _is_harmless(name):
                self._ordinary(value)
                self._no_secret |= _runs(value)
            elif name and _ADDRESS.fullmatch(str(value)) and not _says_secret_inside(name):
                # What opens it counts, and a long part of its path may be a key.
                self._addresses(str(value), _label(name))
                self._account(str(value), _label(name))
                self._no_secret |= _runs(str(value))
            else:
                left.append((_label(name) or above, value))
        self._names(name for name, _ in named)
        return left

    def _names(self, names: Iterable[str]) -> None:
        self._no_secret |= {run for name in names for run in _runs(name)
                            if not _can_be_told(name) or _says_secret_inside(name) or _is_harmless(name)}

    def _inside(self, text: str, name: str, deeper: int = 2) -> None:
        text = text.strip(_AROUND)
        if scheme := _SCHEME.fullmatch(text):
            text = scheme[1]
        if len(words := text.split()) > 1:
            parts = words
        elif pair := _PAIR.match(text):  # user:password, or a cookie in a header
            self._names([pair[1]])
            parts = [pair[2]]
        elif "@" in text and "://" not in text:  # password@host
            parts = [text.rpartition("@")[0]]
        else:
            parts = []
        if text:
            self._add(text, name)
        for part in parts if deeper else []:
            self._inside(part, name, deeper - 1)

    def _account(self, text: str, name: str) -> None:
        """Whatever separates two keys here, each of them is searched for or named."""
        for run in _RUN.findall(text):
            if "/" in run and _BASE64.fullmatch(run):  # one key, or two: search for both
                self.found |= {part for part in run.split("/") if _can_be_told(part)}
        known = self.found | self._no_secret
        if any(run not in known and run.rstrip("=") not in known
               for run in _runs(_HOST.sub(" ", text))):
            self.missed.add(name)


def _runs(text: str) -> set[str]:
    """What could be a key on its own."""
    parts = (part.strip(_AROUND) for run in _RUN.findall(text) for part in run.split("/"))
    return {part for part in parts if len(part) >= _MIN_VALUE}


def _can_be_told(text: str) -> bool:
    return len(text) >= _MIN_VALUE and not _PLAIN.fullmatch(text)


def _content(path: Path) -> str:
    """Empty when there is nothing that can be searched for."""
    try:
        if not os.path.isfile(path) or path.stat().st_size > _MAX_FILE:
            return ""
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def _json(text: str) -> Any:
    if not text.startswith(("{", "[", '"')):
        return None
    try:
        return json.loads(text, parse_int=str, parse_float=str)
    except (ValueError, RecursionError):
        return None


def _key_lines(body: str) -> set[str]:
    """The lines of a private key, whatever stands between them here. Not the ones that
    other texts have too: the first lines of an RSA key are its public half, which is
    shown to everybody, and a short last line may be only a comment."""
    written = [line for line in re.split(r"\s+|\\[nr]", body) if _KEY_LINE.fullmatch(line)]
    joined = "".join(written)
    widths, start, public = {64}, 0, ""
    if joined.startswith(_OPENSSH):
        # ssh-keygen writes 70, Python 76. The first line is the same in most keys.
        widths, start, public = {70, 76}, 1, _public_half(joined)
    elif len(joined) > _LONGEST_EC:
        start = len(joined) * 3 // 10
    if len(written) > 1:
        widths.add(len(written[0]))
    lines = {joined[at:at + width] for width in widths
             for at in range(-(-start // width) * width, len(joined), width)}
    return {line for line in lines if len(line) >= 40 and line not in public}


def _public_half(key: str) -> str:
    """As it is in the file beside an OpenSSH key, whose name ends with .pub."""
    try:
        data = b64decode(key[:len(key) // 4 * 4])
    except ValueError:
        return ""
    at = len("openssh-key-v1") + 1
    for _ in range(3):  # the cipher and how its key is made
        at += 4 + int.from_bytes(data[at:at + 4])
    at += 4  # how many keys: one
    size = int.from_bytes(data[at:at + 4])
    return b64encode(data[at + 4:at + 4 + size]).decode()
