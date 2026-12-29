"""The secrets in one variable of the environment.

A variable can hold more than one: a list of keys, JSON, headers, a private key of many
lines. Each may turn up alone, so the whole value counts and each part of it as well.

Next to a part whose name says secret (`client_secret`), the others may be anything: an
account's number, or one more key. They are searched for too, but on their own: finding
one of them is worth a look, and no reason to stop.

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
from typing import Any, NamedTuple
from urllib.parse import unquote

# Names whose value is a secret. The short words only as a word of their own: COMPAT
# is no PAT, and PWD is the working directory.
_SECRET_NAME = re.compile(
    r"(?:(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|COOKIE)S?|AUTHORIZATION"
    r"|(?:^|_)(?:PASS|PAT|PW|DSN|AUTH|HEADERS?)|_PWD)"
    r"(?:_(?:V?[0-9]+|RO|RW|B64|BASE64|PROD(?:UCTION)?|LIVE|TEST|STAGING|DEV"
    r"|DATA|PEM|VALUE|JSON))*(?:_FILE)?$")
_PUBLIC_KEY = re.compile(r"(?:^|_)PUBLIC_KEYS?(?:_|$)")
# Any other name with one of these is not searched for, and the answer says so. PATH is
# no PAT and AUTHOR no AUTH; the socket of an ssh agent opens nothing elsewhere.
_MAY_BE_SECRET = re.compile(
    r"KEY|TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|COOKIE|CREDS|SIGNATURE|WEBHOOK|PASS(?:_|$)"
    r"|(?:^|_)(?:AUTH(?!_SOCK)|PAT)(?:_|$)")
# Names inside a value that say it there as well. Who has the address of a webhook can
# use it.
_SIGNATURE = re.compile(r"_SIG(?:NATURE)?$")
_WEBHOOK = re.compile(r"WEBHOOKS?(?:_UR[IL]S?)?$")
# Not worth a look when they are next to a secret: half of all conversations have the
# project, the region or `application/json` in them.
_HARMLESS = re.compile(
    r"^(?:TYPE|NAME|MODEL|REGION|PROJECT(?:_ID)?|CLIENT_(?:ID|EMAIL)|EMAIL|USER(?:NAME)?"
    r"|HOST(?:NAME)?|PORT|UNIVERSE_DOMAIN|CONTENT_TYPE|ACCEPT|USER_AGENT)$|_CERT_URL$")
# Where a word starts in `projectId` and `APIKey`.
_WORD = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[-. ]")

_MIN_VALUE = 12
# Words, also several of them: `production`, `local-development`. In capitals and
# small letters mixed, it may be a key.
_PLAIN = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+)(?:[-_. ](?:[A-Z]?[a-z]+|[A-Z]+))*")
_MAX_FILE = 64 << 10

# Commas, semicolons, line ends, and the space before the next `name=`, but `Cookie: a=b`
# is one.
_BETWEEN = re.compile(r"[,;\r\n]+|(?<![\s:])\s+(?=[\w.-]+=[^=\s])")
_AROUND = " \t\r\n\"'`{}[]()<>-:"
# `name: value` or `name=value`, and not the `=` at the end of base64 or `https://`.
_PAIR = re.compile(r"([\w.-]+)[\"']?\s*(?::(?!//)|=)\s*(?![=\s])(.+)", re.DOTALL)
_SECTION = re.compile(r"\[[\w .-]{1,40}\]")  # of an INI file
_IS_NETRC = re.compile(r"^[ \t]*(?:machine\s+\S+|default)\s+(?:login|password|account)\s", re.MULTILINE)
_NETRC = re.compile(r"(?<!\S)(machine|login|password|account)\s+(\S+)")
_SCHEME = re.compile(r"(?:Basic|Bearer|Token|ApiKey)\s+(\S.*)", re.IGNORECASE | re.DOTALL)

_LOGIN = re.compile(r"://([^/?#\s]*)@")
_QUERY = re.compile(r"[?&]([\w.-]+)=([^&#\s\"']+)")
_ADDRESS = re.compile(r"[a-zA-Z][\w+.-]*://\S+")
_HOST = re.compile(r"://[^/?#\s|,;&]*")
_LOCAL = re.compile(r"[a-z][\w+.-]*://(?:localhost|127(?:\.\d{1,3}){3}|\[::1\]?)(?::\d+)?"
                    r"(?:[/?#][\w./?#=&%~+-]*)?", re.IGNORECASE)
# Some take a token as the user name, and one of these in place of a password.
_NO_PASSWORD = ("", "x", "X", "x-oauth-basic")

# What a key is made of. Base64 has a / in it, and a path may have a key at its end.
_RUN = re.compile(r"[\w+/.~%-]{12,}={0,2}")
_BASE64 = re.compile(r"(?:[A-Za-z0-9+/]{4})+|[A-Za-z0-9+/]+={1,2}")
_PIECES = re.compile(r"[\s,;|:&=<>\[\](){}/]+")  # for a password with other characters in it

# With \n written as two characters too, as some keep a key in a variable.
_PEM = re.compile(r"-----BEGIN ([A-Z0-9 ]+)-----(.*?)(?:-----END [A-Z0-9 ]+-----(?:\\[nr])*|\Z)",
                  re.DOTALL)
_KEY_LINE = re.compile(r"[A-Za-z0-9+/]{40,}=*")
_OPENSSH = "b3BlbnNzaC1rZXktdjEA"  # openssh-key-v1
_LONGEST_EC = 400  # characters; the shortest RSA key has twice as many


class Part(NamedTuple):
    """Where a text of a variable is from."""

    name: str = ""  # inside the value, as the answer may show it
    secret: bool = True  # by its own name, or by the variable's if it has none
    webhook: bool = False  # then an address that does not look like one is worth a look


def _forms(name: str) -> set[str]:
    return {name.upper().replace("-", "_"), _WORD.sub("_", name).upper()}


def _says_secret(name: str) -> bool:
    forms = _forms(name)
    return any(map(_SECRET_NAME.search, forms)) and not any(map(_PUBLIC_KEY.search, forms))


def _says_secret_inside(name: str, value: Any = None) -> bool:
    """A name in a value. There PWD is a password."""
    if _says_secret("_" + name) or any(_SIGNATURE.search("_" + form) for form in _forms(name)):
        return True
    return _is_webhook(name) and not (
        isinstance(value, str) and (_LOCAL.fullmatch(value) or _is_open_address(value)))


def _is_webhook(name: str) -> bool:
    return any(map(_WEBHOOK.search, _forms(name)))


def _is_harmless(name: str) -> bool:
    return any(map(_HARMLESS.search, _forms(name)))


def _may_be_key(name: str) -> bool:
    """`subscriptionId` is none: a few words of some length."""
    words = _WORD.sub("_", name).upper()
    return _can_be_told(name) and not (
        _PLAIN.fullmatch(words) and len(name) >= 5 * (words.count("_") + 1))


def _label(name: str) -> str:
    """For the answer. A name that could be a secret itself is not repeated there."""
    return "" if _may_be_key(name) or re.search(r"\d", name) else name


class SecretParts:
    """What to search for: a text in `found` is a secret, one in `beside` was next to one
    and has another name, which is the key here. `missed` is what the variable holds, or
    by its name may hold, besides: too short, a plain word, a file that cannot be read, or
    written in a way that is not known here. By its name inside the value, "" if it has
    none."""

    def __init__(self, name: str, value: str) -> None:
        self.found: set[str] = set()
        self.beside: dict[str, set[str]] = {}
        self.missed: set[str] = set()
        self._no_secret: set[str] = set()  # names and harmless values, for `_account`
        if not (value := value.strip()):
            return
        name = name.upper()
        if _says_secret(name):
            if name.endswith("_FILE") or (value.startswith("/") and os.path.isfile(value)):
                # The path is no secret, and a conversation may well mention it.
                value = _content(Path(value))
            self._value(value, Part())
        else:
            if _MAY_BE_SECRET.search(name):
                self.missed.add("")
            self._ordinary(value)
        self.beside = {name: left for name, texts in self.beside.items() if (left := texts - self.found)}

    def _add(self, text: str, part: Part) -> None:
        """An address that opens nothing is not worth a look. That of a webhook may have
        a short key in it, or one in its host, or be public: only this machine's own is
        left out, whatever is in it."""
        is_open = (part.webhook or not part.secret) and _is_open_address(text)
        if _LOCAL.fullmatch(text) if part.webhook else is_open:
            self._no_secret |= _runs(text)
        elif not _can_be_told(text):
            self.missed.add(part.name)
        elif part.secret and not is_open:
            self.found.add(text)
        else:
            self.beside.setdefault(part.name, set()).add(text.rstrip("/") if is_open else text)

    def _value(self, text: str, part: Part) -> None:
        self._add(text, part)
        self._addresses(text, part.name)
        self._text(text, part)

    def _ordinary(self, text: str) -> None:
        """The variable's own name says nothing. What opens an address counts, and so does
        what a name inside the value calls a secret."""
        waiting: list[Any] = [text]
        while waiting:
            node = waiting.pop()
            if (fields := _fields(node)) is not None:
                for name, value in fields:
                    headers = isinstance(value, dict) and name.lower().endswith("headers")
                    if value and _says_secret_inside(name) and not headers:
                        self._document(value, Part(_label(name), webhook=_is_webhook(name)))
                    else:
                        waiting += [name, value]
            elif isinstance(node, list):
                waiting += node
            elif isinstance(node, str):
                if (document := _json(node.strip())) is not None and document != node:
                    waiting.append(document)
                    continue
                self._addresses(node, "")
                for item in _items(node):
                    pair = _PAIR.match(item.strip(_AROUND))
                    if pair and _says_secret_inside(pair[1]):
                        self._inside(pair[2], Part(_label(pair[1]), webhook=_is_webhook(pair[1])))

    def _addresses(self, text: str, name: str) -> None:
        """What opens an address is a secret, whatever the name says."""
        part = Part(name)
        for match in _LOGIN.finditer(text):
            first = match[1].partition("@")[0]
            # A password may have an @ in it, and text may go on after the address.
            for login in {match[1], first} if ":" in first else {match[1]}:
                user, _, password = login.partition(":")
                if password not in _NO_PASSWORD:
                    self._add(password, part)
                    self._add(unquote(password), part)
                elif len(user) >= _MIN_VALUE:  # `git` or `postgres` is no token
                    self._add(user, part)
                    self._add(unquote(user), part)
        if "://" in text:
            for inner, value in _QUERY.findall(text):
                self._names([inner])
                if _says_secret_inside(inner):
                    part = Part(name, webhook=_is_webhook(inner))
                    self._add(value, part)
                    self._add(unquote(value), part)

    def _text(self, text: str, part: Part) -> None:
        if (document := _json(text.strip())) is not None:
            return self._document(document, part)
        for kind, body in _PEM.findall(text):
            lines = _key_lines(body) if "PRIVATE KEY" in kind else set()
            self.found |= lines
            if not lines:
                self.missed.add(part.name)
        rest = _PEM.sub("\n", text)
        items = []
        for item in _items(rest):
            kind = "section" if _SECTION.fullmatch(item.strip()) else ""
            item = item.strip(_AROUND)
            if item.startswith("#"):
                kind, item = "comment", item.lstrip("# ")
            if kind == "section" and not _can_be_told(item):
                continue
            pair = _PAIR.match(item)
            items.append((pair[1], pair[2]) if pair else (kind, item))
        for inner, item in self._to_search(items, part):
            for form in {item, unquote(item)}:
                self._inside(form, inner)
            if not inner.secret:
                self._account(item, inner)
        self._account(rest, part)

    def _document(self, document: Any, part: Part) -> None:
        waiting = [(part, document)]
        while waiting:
            part, node = waiting.pop()
            if (fields := _fields(node)) is not None:
                keys = [(name, value) for name, value in fields if _may_be_key(name)]
                if any(_says_secret_inside(*field) for field in fields):
                    if not all(_is_harmless(name) or _says_secret_inside(name) for name, _ in keys):
                        self.missed.add(part.name)
                else:  # {"the key": "whose it is"}, or a name with more below it
                    waiting += [(part, name) for name, value in keys if isinstance(value, str)]
                    if not all(isinstance(value, str) for _, value in keys):
                        self.missed.add(part.name)
                waiting += self._to_search(fields, part)
            elif isinstance(node, list):
                waiting += [(part, one) for one in node]
            elif isinstance(node, str) and node:
                self._value(node, part)

    def _to_search[T](self, named: Iterable[tuple[str, T]], above: Part) -> list[tuple[Part, T]]:
        """Each with where it is from. When a name says which one is a secret, the others
        are only next to it, and what is harmless there is left out."""
        named = [(name, value) for name, value in named if value]
        self._names(name for name, _ in named)
        if not any(_says_secret_inside(*field) for field in named):
            return [(Part(_label(name) or above.name, webhook=True) if _is_webhook(name) else above, value)
                    for name, value in named]
        left = []
        for name, value in named:
            texts = value if isinstance(value, list) else [value]
            webhook = above.webhook or _is_webhook(name)
            if not name:
                left.append((above, value))
            elif _says_secret_inside(name):
                left.append((Part(_label(name) or above.name, webhook=webhook), value))
            elif _is_harmless(name) and all(isinstance(text, str) for text in texts):
                for text in texts:
                    self._ordinary(text)
                    self._no_secret |= _runs(text)
            else:
                left.append((Part(_label(name) or above.name, secret=False, webhook=webhook), value))
        return left

    def _names(self, names: Iterable[str]) -> None:
        self._no_secret |= {run for name in names for run in _runs(name)
                            if not _may_be_key(name) or _says_secret_inside(name) or _is_harmless(name)}

    def _inside(self, text: str, part: Part, deeper: int = 2) -> None:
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
            self._add(text, part)
        for one in parts if deeper else []:
            self._inside(one, part, deeper - 1)

    def _account(self, text: str, part: Part) -> None:
        """Whatever separates two keys here, each of them is searched for or named."""
        known = self._no_secret.union(*self.beside.values())
        for run in _RUN.findall(text):
            if "/" in run and _BASE64.fullmatch(run):  # one key, or two: search for both
                for one in run.split("/"):
                    if _can_be_told(one) and one not in known:
                        self._add(one, part)
        known = self.found.union(self._no_secret, *self.beside.values())
        left = {run for run in _runs(_HOST.sub(" ", text))
                if run not in known and run.rstrip("=") not in known}
        if part.secret and left:
            self.missed.add(part.name)
        elif not part.secret:
            for run in left:
                if _can_be_told(run):
                    self._add(run, part)
                else:
                    self._no_secret.add(run)


def _items(text: str) -> list[str]:
    """What stands between commas or line ends. In a netrc file each name with its value."""
    if _IS_NETRC.search(text):
        text = _NETRC.sub(r"\n\1=\2\n", text)
    return _BETWEEN.split(text)


def _fields(node: Any) -> list[tuple[str, Any]] | None:
    """What has a name in it, also when that is written {"name": "X_KEY", "value": "..."}."""
    if isinstance(node, dict):
        node = [node]
    elif not (isinstance(node, list) and node and all(map(_is_named, node))):
        return None
    fields = []
    for one in node:
        if _is_named(one):
            fields.append((one["name"], one["value"]))
            one = {name: value for name, value in one.items() if name not in ("name", "value")}
        fields += one.items()
    return fields


def _is_named(node: Any) -> bool:
    return isinstance(node, dict) and isinstance(node.get("name"), str) and "value" in node


def _is_open_address(text: str) -> bool:
    """Nothing in it that could open something: no user, no query and nothing long in its path."""
    return (_ADDRESS.fullmatch(text) is not None and "?" not in text and "@" not in text
            and not any(map(_can_be_told, _runs(_HOST.sub(" ", text)))))


def _runs(text: str) -> set[str]:
    """What could be a key on its own."""
    parts = {part.strip(_AROUND) for run in _RUN.findall(text) for part in run.split("/")}
    parts |= {piece.strip(_AROUND) for piece in _PIECES.split(text) if not _RUN.search(piece)}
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
