"""The secrets in one variable of the environment.

A variable can hold more than one: a list of keys, JSON, headers, a private key of many
lines. Each may turn up alone, so the whole value counts and each part of it as well.
What cannot be searched for makes the variable incomplete, and the answer names it.
"""

from __future__ import annotations

import json
import os
import re
from base64 import b64decode, b64encode
from collections.abc import Iterable, Iterator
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
# Any other name with one of these is not searched for, and the answer says so.
_MAY_BE_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|COOKIE")

_MIN_VALUE = 12
# Words, also several of them: `production`, `local-development`. In capitals and
# small letters mixed, it may be a key.
_PLAIN = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+)(?:[-_. ](?:[A-Z]?[a-z]+|[A-Z]+))*")
_MAX_FILE = 64 << 10

# Commas, semicolons, line ends, and the space before the next `name=`.
_BETWEEN = re.compile(r"[,;\r\n]+|(?<!\s)\s+(?=[\w.-]+=[^=\s])")
_AROUND = " \t\r\n\"'`{}[]()<>-"
# `name: value` or `name=value`, and not the `=` at the end of base64.
_PAIR = re.compile(r"([\w.-]+)[\"']?\s*[:=]\s*(?![=\s])(.+)", re.DOTALL)
_SCHEME = re.compile(r"(?:Basic|Bearer|Token|ApiKey)\s+(\S.*)", re.IGNORECASE | re.DOTALL)

_LOGIN = re.compile(r"://([^/?#\s]*)@")
_QUERY = re.compile(r"[?&]([\w.-]+)=([^&#\s\"']+)")
# GitHub takes a token as the user name, and this in place of a password.
_NO_PASSWORD = ("", "x-oauth-basic")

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


class SecretParts:
    """`found` is what to search for. `complete` is false if the variable holds, or by
    its name may hold, something else: too short, a plain word, a file that cannot be read."""

    def __init__(self, name: str, value: str) -> None:
        self.found: set[str] = set()
        self.complete = True
        if not (value := value.strip()):
            return
        name = name.upper()
        if _says_secret(name):
            if name.endswith("_FILE") or (value.startswith("/") and os.path.isfile(value)):
                # The path is no secret, and a conversation may well mention it.
                value = _content(Path(value))
            self._value(value)
        else:
            self.complete = _MAY_BE_SECRET.search(name) is None
            for text in _strings(value):
                self._addresses(text)

    def _add(self, text: str) -> None:
        if _can_be_told(text):
            self.found.add(text)
        else:
            self.complete = False

    def _value(self, text: str) -> None:
        self._add(text)
        self._addresses(text)
        self._text(text)

    def _addresses(self, text: str) -> None:
        for match in _LOGIN.finditer(text):
            first = match[1].partition("@")[0]
            # A password may have an @ in it, and text may go on after the address.
            for login in {match[1], first} if ":" in first else {match[1]}:
                user, _, password = login.partition(":")
                if password not in _NO_PASSWORD:
                    self._add(password)
                    self._add(unquote(password))
                elif len(user) >= _MIN_VALUE:  # `git` or `postgres` is no token
                    self._add(user)
                    self._add(unquote(user))
        if "://" in text:
            for name, value in _QUERY.findall(text):
                if _says_secret_inside(name):
                    self._add(value)
                    self._add(unquote(value))

    def _text(self, text: str) -> None:
        if (document := _json(text.strip())) is not None:
            return self._document(document)
        for kind, body in _PEM.findall(text):
            lines = _key_lines(body) if "PRIVATE KEY" in kind else set()
            self.found |= lines
            self.complete &= bool(lines)
        items = []
        for item in _BETWEEN.split(_PEM.sub("\n", text)):
            item = item.strip(_AROUND)
            pair = _PAIR.match(item)
            items.append((pair[1], pair[2]) if pair else ("", item))
        for item in self._secret_ones(items):
            for form in {item, unquote(item)}:
                self._inside(form)

    def _document(self, document: Any) -> None:
        waiting = [document]
        while waiting:
            node = waiting.pop()
            if isinstance(node, dict):
                if not any(map(_says_secret_inside, node)):
                    names = {name: value for name, value in node.items() if _can_be_told(name)}
                    # {"the key": "whose it is"}, or a name with more below it.
                    waiting += [name for name, value in names.items() if isinstance(value, str)]
                    self.complete &= all(isinstance(value, str) for value in names.values())
                waiting += self._secret_ones(node.items())
            elif isinstance(node, list):
                waiting += node
            elif isinstance(node, str) and node:
                self._value(node)

    def _secret_ones[T](self, named: Iterable[tuple[str, T]]) -> list[T]:
        """All, unless names say which one is the secret. The project, the user or the
        address next to it is in half of the conversations, and is not a reason to stop."""
        named = [(name, value) for name, value in named if value]
        if not any(_says_secret_inside(name) for name, _ in named):
            return [value for _, value in named]
        kept = [value for name, value in named if not name or _says_secret_inside(name)]
        self.complete &= len(kept) == len(named)
        return kept

    def _inside(self, text: str, deeper: int = 2) -> None:
        text = text.strip(_AROUND)
        if scheme := _SCHEME.fullmatch(text):
            text = scheme[1]
        if len(words := text.split()) > 1:
            parts = words
        elif pair := _PAIR.match(text):  # user:password, or a cookie in a header
            parts = [pair[2]]
        elif "@" in text and "://" not in text:  # password@host
            parts = [text.rpartition("@")[0]]
        else:
            parts = []
        if text:
            self._add(text)
        for part in parts if deeper else []:
            self._inside(part, deeper - 1)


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


def _strings(text: str) -> Iterator[str]:
    """`text`, or if it is JSON the strings in it."""
    if (document := _json(text)) is None:
        yield text
        return
    waiting = [document]
    while waiting:
        node = waiting.pop()
        if isinstance(node, dict):
            waiting += [*node, *node.values()]
        elif isinstance(node, list):
            waiting += node
        elif isinstance(node, str):
            yield node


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
