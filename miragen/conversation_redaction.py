"""Redaction for a captured agent conversation (docs/design/conversation-capture.md).

A Claude Code session holds everything the agent read and ran: files, command
output, environments. Before a copy of it may leave the run's environment,
every string in it goes through here.

**How.** Each string is read as it stands and as what it encodes: without
colour codes and invisible characters, with JSON, shell, HTML and URL escapes
undone, layer by layer (`_views`). Every detector looks at every reading.
What they find is mapped back to the original text, and only then is the union
of all of it replaced. So no replacement can hide a value from another
detector.

**What.**

- *Values the run is known to have held*, in any of those readings, in base64
  or hex, wrapped or doubly encoded, and any part of ten letters and digits or
  more (a value cut short, or split between two results).
- *Credentials by format* (key blocks, vendor tokens, JWTs, signed URLs).
- *Credentials by name*: assignments, fields, options, headers, netrc,
  Kubernetes `name`/`value` pairs, YAML blocks.
- *Personal data with a recognisable format*: email addresses, phone numbers,
  IBANs, payment cards, Finnish personal identity codes, numbered street
  addresses, the user name in a home directory path.
- *What cannot be read as text*: images, documents, long opaque blobs and the
  signatures of thinking blocks are left out.

Each replacement is marked ``[redacted:<type>]`` or ``[omitted:<type>]``.
It over-redacts on purpose. What it cannot find is listed in the design
document; the result is confidential, never public. The second look at the
finished text is another module with another method
(miragen/conversation_check.py).
"""

from __future__ import annotations

import base64
import html
import json
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any
from urllib.parse import quote, unquote

VERSION = "conversation-redaction/3"

# ── readings of a text ───────────────────────────────────────────────────────

Span = tuple[int, int]

# Rendered as nothing, so they can split a value: format characters, variation
# selectors, the grapheme joiner, blank letters.
_INVISIBLE = ("\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
              "\u2060-\u206f\u2800\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff9-\ufffb"
              "\U000e0000-\U000e0fff")
_ESCAPES = re.compile(
    r"\x1b\[[0-9;:?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]"  # terminal codes
    rf"|[{_INVISIBLE}]+"
    r"|'\\''|'\"'\"'"                                          # a quote inside shell quotes
    r"|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\0[0-3][0-7]{1,2}|\\\r?\n|\\[^\w\s]|\\[nrtbfe0]"
    r"|&(?:\#\d{1,7}|\#[xX][0-9a-fA-F]{1,6}|amp|lt|gt|quot|apos|nbsp);"
    r"|(?:%[0-9a-fA-F]{2})+")
# What Read, `cat -n`, `nl`, `grep -n`, `grep -r` and pagers put before a line:
# numbers, a file name, or both; and the sign of a diff.
# `git grep` puts the revision before the name.
_LINE_MARK = re.compile(
    r"(?m)^[ \t]*(?:(?:(?:[^\s:]{1,100}:)?[^\n:]{1,200}[:-])?"
    r"(?:\d{1,7}(?:[ \t]*(?:[→:|│┃-]|[.)](?=[ \t]))|[ \t]+)[ \t]*){1,3}(?:[+-](?=[A-Za-z0-9+/]))?"
    r"|(?:[^\s:]{1,100}:)?[^\n:]{1,200}:(?=\S)|[+-](?=[A-Za-z0-9+/]))[ \t]*")
_LETTER_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "", "f": "\n", "e": "\x1b", "0": ""}
_MAX_LAYERS = 6


def unescaped(match: re.Match[str]) -> str:
    raw = match.group(0)
    if raw[0] == "%":
        return unquote(raw, errors="replace")
    if raw[0] == "&":
        return html.unescape(raw)
    if raw[0] == "'":
        return "'"
    if raw[0] != "\\":
        return ""  # a terminal code, an invisible character
    if raw[1] in "ux":
        return chr(int(raw[2:], 16))
    if len(raw) > 2 and raw[1] == "0":
        return chr(int(raw[1:], 8))
    if raw[1] in "\r\n":
        return ""  # a continued line
    return _LETTER_ESCAPES.get(raw[1], raw[1])


class _View:
    """A reading of a text, and where each part of it came from."""

    def __init__(self, text: str, parent: "_View | None" = None,
                 starts: list[int] | None = None, sources: list[tuple[int, int, bool]] | None = None):
        self.text, self._parent = text, parent
        self._starts, self._sources = starts or [], sources or []

    def next_layer(self) -> "_View | None":
        return self._replaced(_ESCAPES, unescaped)

    def without_line_marks(self) -> "_View | None":
        """Without what a tool puts before each line it shows (_LINE_MARK)."""
        return self._replaced(_LINE_MARK, lambda _match: "")

    def _replaced(self, pattern: re.Pattern[str],
                  reading: Callable[[re.Match[str]], str]) -> "_View | None":
        out: list[str] = []
        starts: list[int] = []
        sources: list[tuple[int, int, bool]] = []
        at = position = 0

        def add(piece: str, start: int, end: int, literal: bool) -> None:
            nonlocal at
            if piece:
                starts.append(at)
                sources.append((start, end, literal))
                out.append(piece)
                at += len(piece)

        for match in pattern.finditer(self.text):
            add(self.text[position:match.start()], position, match.start(), True)
            add(reading(match), match.start(), match.end(), False)
            position = match.end()
        if not position:
            return None
        add(self.text[position:], position, len(self.text), True)
        return _View("".join(out), self, starts, sources)

    def _source(self, index: int, end: bool) -> int:
        piece = bisect_right(self._starts, index) - 1
        start, stop, literal = self._sources[piece]
        if literal:
            return start + index - self._starts[piece] + (1 if end else 0)
        return stop if end else start

    def original(self, span: Span) -> Span:
        if self._parent is None or span[0] >= span[1]:
            return span
        return self._parent.original((self._source(span[0], False), self._source(span[1] - 1, True)))


def _views(text: str) -> Iterator[_View]:
    view: _View | None = _View(text)
    for _ in range(_MAX_LAYERS):
        yield view
        view = view.next_layer()
        if view is None:
            return
    yield view


# ── known values ─────────────────────────────────────────────────────────────

_WORDS = re.compile(r"[A-Za-z0-9]+")
_ARMOUR = re.compile(r"-----(?:BEGIN|END)[^-\n]*-----")
# So many letters and digits in a row of a known value give it away, wherever
# they are. Shorter values are matched whole.
FRAGMENT = 10
MIN_KNOWN = 4


def _compact(text: str) -> str:
    return "".join(_WORDS.findall(text))


def encodings(secret: str) -> set[str]:
    """The value as letters and digits only: itself, and what of its base64
    (also base64 of base64, and of hex) does not depend on its neighbours."""

    def in_base64(raw: bytes) -> set[str]:
        cores = set()
        for shift in range(3):
            encoded = base64.b64encode(b"\0" * shift + raw).decode().rstrip("=")
            core = encoded[(0, 2, 3)[shift]:]
            cores.add(core[:-1] if (shift + len(raw)) % 3 else core)
        return cores

    raw = secret.encode("utf-8", "surrogatepass")
    once = in_base64(raw)
    written = {secret, quote(secret, safe=""), json.dumps(secret)[1:-1], raw.hex(), *once}
    for core in once:
        written |= in_base64(core.encode())
    written |= in_base64(raw.hex().encode())
    return {_compact(form) for form in written}


class _Known:
    def __init__(self, values: Iterable[str]):
        self.fragments: set[str] = set()
        whole: set[str] = set()
        words: set[str] = set()
        for value in values:
            value = _ARMOUR.sub("", value).strip()
            if len(value) < MIN_KNOWN:
                continue
            own = _compact(value)
            for form in encodings(value):
                folded = form.lower()
                if len(folded) >= FRAGMENT:
                    self.fragments |= {folded[i:i + FRAGMENT]
                                       for i in range(len(folded) - FRAGMENT + 1)}
                elif form != own and len(folded) >= 6:
                    whole.add(re.escape(folded))
            if len(own) < FRAGMENT:
                # A short one ("postgres", "a&b c!") only as a word of its own.
                words.add(re.escape(value))
        self._whole = re.compile("|".join(sorted(whole, key=len, reverse=True))) if whole else None
        self._words = re.compile(
            r"(?<![A-Za-z0-9])(?:" + "|".join(sorted(words, key=len, reverse=True))
            + r")(?![A-Za-z0-9])", re.IGNORECASE) if words else None

    def find(self, text: str) -> Iterator[Span]:
        if self._words is not None:
            for match in self._words.finditer(text):
                yield match.span()
        if not self.fragments and self._whole is None:
            return
        # Letters and digits only: quotes, wrapping, separators and the two
        # base64 alphabets make no difference.
        starts, sources, parts, at = [], [], [], 0
        for match in _WORDS.finditer(text):
            starts.append(at)
            sources.append(match.start())
            parts.append(match.group(0))
            at += match.end() - match.start()
        compact = "".join(parts).lower()

        def source(index: int) -> int:
            piece = bisect_right(starts, index) - 1
            return sources[piece] + index - starts[piece]

        if self._whole is not None:
            for match in self._whole.finditer(compact):
                yield source(match.start()), source(match.end() - 1) + 1
        begin = end = -1
        fragments = self.fragments
        for i in range(len(compact) - FRAGMENT + 1 if fragments else 0):
            if compact[i:i + FRAGMENT] in fragments:
                if i > end:
                    if begin >= 0:
                        yield source(begin), source(end - 1) + 1
                    begin = i
                end = i + FRAGMENT
        if begin >= 0:
            yield source(begin), source(end - 1) + 1


# ── credentials by name ──────────────────────────────────────────────────────

_SEGMENT = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_CREDENTIAL_ENDS = frozenset({
    "password", "passwd", "passphrase", "passcode", "pass", "pwd", "pw", "secret", "secrets",
    "token", "pat", "credential", "credentials", "authorization", "auth", "cookie", "dsn",
    "apikey", "accesskey", "secretkey", "privatekey", "authtoken", "accesstoken", "pgpassword",
    "pgpwd", "sshpass", "jwt", "bearer"})
_KEY_KINDS = frozenset({
    "api", "access", "private", "secret", "signing", "encryption", "master", "client", "service",
    "account", "app", "deploy", "shared", "auth", "license", "hmac", "aes", "ssh", "host"})
_NOT_SECRET_KEYS = frozenset({"public", "primary", "foreign", "sort", "cache", "partition"})
_NAME_SUFFIXES = frozenset({"b", "b64", "base64", "hex", "value", "plain", "raw", "json"})


def credential_name(name: str) -> bool:
    """Whether a name is one a credential goes by: `DB_PASS`, `accessToken`,
    `FORGEJO_PAT`, `x-api-key`. Not `token_count` or `secret_env`."""
    parts = [part.lower() for part in _SEGMENT.findall(name)]
    while len(parts) > 1 and (parts[-1] in _NAME_SUFFIXES or parts[-1].isdigit()):
        parts.pop()
    if not parts:
        return False
    if parts[-1] in _CREDENTIAL_ENDS:
        return True
    if parts[-1] != "key" or len(parts) < 2:
        return False
    return parts[-2] in _KEY_KINDS or (name.upper() == name and parts[-2] not in _NOT_SECRET_KEYS)


# Values that say something about a credential and are not one.
SETTING_WORDS = frozenset({
    "true", "false", "none", "null", "nil", "undefined", "yes", "no", "on", "off", "required",
    "optional", "enabled", "disabled", "default", "auto", "enforce", "warn", "string", "bearer",
    "basic", "oidc", "oauth", "oauth2", "str", "bytes", "bool", "int", "any", "self", "secretstr",
    "missing", "unset", "empty", "invalid", "expired", "valid", "changeme"})
_TYPE = re.compile(r"(?:str|bytes|bool|int|float|None|Optional|Any|SecretStr|dict|list|set|tuple|"
                   r"string|number|boolean|String|Uuid|UUID)\b(?!\s*[-_/&@])")
_CODE = re.compile(
    r"(?:await\s+|new\s+|not\s+|f(?=[\"']))?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\s*[(\[{]"
    r"|[{(\[<]|\$\{?\w|%[sdr(]|lambda\b|os\.environ")


def is_code(value: str, *, constant: bool = False) -> bool:
    """Whether the right-hand side of an assignment is an expression, a type
    or a setting. `constant`: the name is in capitals, as in an environment
    file, where a bare word is a value."""
    if value.strip("\"'`,;:.)}] ").lower() in SETTING_WORDS or not value.strip("\"'`,;:.)}] "):
        return True
    if _CODE.match(value):
        return True
    if constant:
        return False
    if _TYPE.match(value):
        return True
    word = re.match(r"[A-Za-z_][\w.]*", value)
    if word is None or len(word.group(0)) != len(value.rstrip(",;:)}] ")):
        return False
    if any(c.isdigit() for c in word.group(0)):
        return False  # a value may end like a name, too ("Hq83nFk29sLxPw")
    names = word.group(0).strip(".").split(".")
    # `token=token`, `password=args.password`, `secret=settings.shared`.
    return credential_name(names[-1]) or len(names) > 1


_NAME = r"(?P<name>(?<![\w$])[A-Za-z_][\w.-]{1,99}?)"
_ASSIGNED = re.compile(
    _NAME + r"[\"'`]?\s{0,60}(?P<op>=>|:=|==|!=|=|:)[ \t]{0,60}(?P<v>"
    r"\"(?:[^\"\\\n]|\\.){0,4096}\"?|'(?:[^'\\\n]|\\.){0,4096}'?|`[^`\n]{0,4096}`?|[^\n]{1,4096})")
_YAML_BLOCK = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?:- )?[\"']?(?P<name>[A-Za-z_][\w.-]{1,99})[\"']?:[ \t]*[|>][-+0-9]*[ \t]*\n"
    r"(?P<v>(?:(?P=indent)[ \t]+[^\n]*(?:\n|\Z)|[ \t]*\n)+)")
_PAIR = re.compile(
    r"(?i)[\"']?\b(?:name|key)[\"']?\s*[:=]\s*[\"']?(?P<name>[A-Za-z_][\w.-]{1,99})[\"']?\s*,?\s*"
    r"[\"']?\bvalue[\"']?\s*[:=]\s*(?P<v>\"(?:[^\"\\\n]|\\.)*\"|'[^'\n]*'|[^\n,}]+)")
_OPTION = re.compile(
    r"(?<![\w-])--?(?P<name>[A-Za-z][\w-]{1,60})(?:[ \t]+|=)"
    r"(?P<v>\"(?:[^\"\\]|\\.){1,4096}\"|'[^']{1,4096}'|[^\s\"'|;<>-][^\s|;<>]*)")
_USER_OPTION = re.compile(
    r"(?<![\w-])(?:-u|--user|--proxy-user|-U)[ \t=]*(?P<v>\"[^\"\n]*:[^\"\n]*\"|'[^'\n]*:[^'\n]*'"
    r"|[^\s\"':/]+:[^\s\"'/]\S*)")
_NETRC = re.compile(
    r"(?i)\b(?:machine\s+\S+|default|login\s+\S+)(?:\s+(?:login|account)\s+\S+){0,3}\s+password\s+(?P<v>\S+)")
_HEADER = re.compile(
    r"(?i)\b(?:proxy-)?authorization[\"']?\s*[:=,]\s*[\"']?(?P<v>[^\"'\r\n]{4,8192})")
_BEARER = re.compile(r"(?i)\b(?:bearer|basic|token)\s+(?P<v>[\w.~+/-]{16,}=*)")
# SQL: PASSWORD '…', SET PASSWORD FOR x = '…', IDENTIFIED BY '…', IDENTIFIED WITH plugin AS '…'.
_SQL = re.compile(
    r"(?i)\b(?:password\s+for\s+\S{1,100}\s{0,20}=\s{0,20}"
    r"|(?:password|identified\s+(?:with\s+\S{1,60}\s+(?:by|as)|by)(?:\s+password)?)\s+)"
    r"(?P<v>'(?:[^'\n]|''){1,4096}'|\"[^\"\n]{1,4096}\")")
# Passwords given to a one-letter option, of the commands that take them so.
_SHORT_OPTION = re.compile(
    r"(?<![\w-])(?:(?:mysql|mariadb)[\w-]{0,20}\b[^\n|;&]{0,300}?\s-p(?![\d.]+:\d)"
    r"|sshpass\s+-p\s*|redis-cli\b[^\n|;&]{0,300}?\s-a\s*"
    r"|(?:docker|podman|helm)\s(?:[^\n|;&]{0,40}?\s)?login\b[^\n|;&]{0,120}?\s-p\s*)"
    r"(?P<v>'[^'\n]{1,4096}'|\"[^\"\n]{1,4096}\"|[^\s\"'`|;&<>]{1,4096})")
# A list or an object under a credential's name, in JSON or Python text, and
# what it is made of.
_NESTED = re.compile(r"[\"'](?P<name>[A-Za-z_][\w.-]{1,99})[\"']\s{0,20}:\s{0,20}(?=[\[{])")
_PART = re.compile(
    r"(?:\"(?P<d>(?:[^\"\\\n]|\\.){0,4096})\"|'(?P<s>(?:[^'\\\n]|\\.){0,4096})')(?P<key>\s{0,20}:)?"
    r"|(?P<number>(?<![\w.-])\d{4,}(?![\w-]))|(?P<open>[\[{])|(?P<close>[\]}])")
_NESTED_LIMIT = 20_000


def _nested(text: str) -> Iterator[Span]:
    """Every value inside such a list or object, however deep, to its closing
    bracket."""
    at = 0
    while (start := _NESTED.search(text, at)) is not None:
        # On from the bracket: what is in an object of another name counts too.
        at = start.end()
        if not credential_name(start["name"]):
            continue
        depth, limit = 0, min(len(text), at + _NESTED_LIMIT)
        while (part := _PART.search(text, at, limit)) is not None:
            at = part.end()
            if part["open"]:
                depth += 1
            elif part["close"]:
                depth -= 1
                if depth == 0:
                    break
            elif part["number"]:
                yield part.span()
            elif not part["key"]:
                group = "d" if part["d"] is not None else "s"
                if part[group] and part[group].lower() not in SETTING_WORDS:
                    yield part.span(group)


_CONSTANT = re.compile(r"[A-Z][A-Z0-9_]*")


def _by_name(text: str) -> Iterator[tuple[Span, str]]:
    position = 0
    while (match := _ASSIGNED.search(text, position)) is not None:
        # On, from inside the value: `a: {token: x}`, `A=1 TOKEN=x`.
        position = match.end("op")
        name, value, start = match["name"], match["v"], match.start("v")
        if match["op"] in ("==", "!=") or not credential_name(name):
            continue
        constant = _CONSTANT.fullmatch(name) is not None
        if value[0] in "\"'`":
            if len(value) > 2 and value.strip("\"'`").lower() not in SETTING_WORDS:
                yield (start, start + len(value)), "credential_value"
            continue
        line = text[text.rfind("\n", 0, match.start()) + 1:match.start()].strip(" \t-\"'")
        if not line or line in ("export", "set", "ENV", "ARG", "env"):
            # A line of its own, as in an env file or YAML: to its end.
            value = value.rstrip()
        else:
            value = re.match(r"[^\s\"'`]*", value).group(0)
        if value and not is_code(value, constant=constant):
            yield (start, start + len(value)), "credential_value"
    for pattern in (_YAML_BLOCK, _PAIR):
        for match in pattern.finditer(text):
            if credential_name(match["name"]) and match["v"].strip():
                yield match.span("v"), "credential_value"
    for match in _OPTION.finditer(text):
        if credential_name(match["name"]) and not is_code(match["v"], constant=True):
            yield match.span("v"), "credential_value"
    for span in _nested(text):
        yield span, "credential_value"
    for pattern in (_USER_OPTION, _NETRC, _HEADER, _BEARER, _SQL, _SHORT_OPTION):
        for match in pattern.finditer(text):
            if match["v"].strip("\"' ").lower() not in SETTING_WORDS and not _CODE.match(match["v"]):
                yield match.span("v"), "authorization"


# ── credentials by format ────────────────────────────────────────────────────

_START = r"(?<![A-Za-z0-9])"
_FORMATS: tuple[tuple[str, re.Pattern[str], int | str], ...] = (
    ("private_key", re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        # To its end, or as far as it still looks like one.
        r"(?:(?:(?!-----BEGIN)[\s\S]){0,20000}?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
        r"|(?:[\s>|\"',]*(?:[A-Z][\w-]*: [^\n]*|[A-Za-z0-9+/=]{8,}))*)"), 0),
    ("anthropic_key", re.compile(r"sk-ant-[\w-]{16,}"), 0),
    ("api_key", re.compile(_START + r"(?:sk|rk|pk)[-_](?:proj-|live_|test_|svcacct-)?[A-Za-z0-9_-]{20,}"), 0),
    ("github_token", re.compile(r"gh[pousr]_\w{20,}(?:\.[\w-]+)*|github_pat_\w{20,}"), 0),
    ("gitlab_token", re.compile(r"gl[a-z]{2,5}-[\w-]{16,}"), 0),
    ("aws_key", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"), 0),
    ("google_key", re.compile(r"AIza[\w-]{30,}|ya29\.[\w.-]{20,}"), 0),
    ("slack_token", re.compile(
        r"(?:xox[a-z]|xapp)-[A-Za-z0-9-]{10,}|hooks\.slack\.com/services/[\w/]+"), 0),
    ("discord_webhook", re.compile(
        r"discord(?:app)?\.com/api/(?:v\d+/)?webhooks/(?P<v>\d+/[\w-]{20,})"), "v"),
    ("telegram_token", re.compile(r"(?<!\d)\d{6,12}:[A-Za-z0-9_-]{35}(?![\w-])"), 0),
    ("webhook_secret", re.compile(_START + r"whsec_[A-Za-z0-9+/=_-]{16,}"), 0),
    ("sendgrid_key", re.compile(_START + r"SG\.[\w-]{16,}\.[\w-]{16,}"), 0),
    ("huggingface_token", re.compile(_START + r"hf_[A-Za-z0-9]{20,}"), 0),
    ("package_token", re.compile(r"npm_[A-Za-z0-9]{30,}|pypi-[\w-]{40,}|dckr_pat_[\w-]{20,}|hvs\.[\w-]{20,}"), 0),
    # From the start of the word that holds it, so each word is read once.
    ("jwt", re.compile(r"(?<![\w-])(?=[\w-]*eyJ[\w-]{8})[\w-]+(?:\.[\w-]*){1,2}"), 0),
    ("mira_token", re.compile(_START + r"mr[a-z]{2}_[\w-]{40,}"), 0),
    ("url_credentials", re.compile(
        r"(?<![a-z0-9+.-])[a-z][a-z0-9+.-]{1,20}://(?P<v>[^\s/@\"'<>]{0,256}:[^\s\"'<>]{1,512}?)"
        r"@(?=[\w.\[-])(?![^\s\"'<>/]*@)"), "v"),
    ("url_credentials", re.compile(r"(?<![a-z0-9+.-])https?://(?P<v>[^\s/@:\"'<>]{16,512})@"), "v"),
    ("signed_url", re.compile(r"(?i)[?&](?:X-Amz-Signature|X-Amz-Credential|sig|signature)=(?P<v>[^\s&\"'<>]{8,})"), "v"),
)
_KEY_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
_KEY_BODY = re.compile(r"[A-Za-z0-9+/=]+")
# Nothing readable is this long without a space or punctuation, or fills
# line after line; a hash (hexadecimal, 128 at most) is let through.
_BLOB = re.compile(r"(?<![A-Za-z0-9+/_=-])(?![0-9a-fA-F]{1,128}(?![A-Za-z0-9+/_=-]))"
                   r"(?=[A-Za-z+/_=-]*\d)(?=[\d+/_=-]*[A-Za-z])[A-Za-z0-9+/_=-]{120,}")
_WRAPPED = re.compile(r"(?m)(?:^[ \t>|+-]{0,64}(?=[A-Za-z+/_-]*\d)(?=[^A-Z\s]*[A-Z])(?=[^a-z\s]*[a-z])[A-Za-z0-9+/_-]{56,}[ \t]*(?:\r?\n|\Z))+"
                      # and its last, shorter line
                      r"(?:[ \t>|+-]{0,64}(?:[A-Za-z0-9+/_-]*={1,2}|(?=[a-z+/]*\d)(?=[^A-Z\s]*[A-Z])"
                      r"[A-Za-z0-9+/_-]+)(?=\s|\Z))?")
_LINE_HASH = re.compile(r"\s*[0-9a-fA-F]{56,128}\s*")


def _key_begin(text: str, end: int) -> int:
    """Where the rest of a key block that ends here begins, when its first
    lines were cut off: as far back as its lines go."""
    begin = end
    while begin > 0 and end - begin < 20_000:
        line = text.rfind("\n", 0, begin - 1) + 1
        if _KEY_BODY.fullmatch(text[line:begin].strip(" \t\r\n>|\"',+-")) is None:
            break
        begin = line
    return begin


def _key_blocks(text: str) -> Iterator[tuple[Span, str]]:
    name, pattern, _ = _FORMATS[0]
    for match in pattern.finditer(text):
        yield match.span(), name
    for match in _KEY_END.finditer(text):
        yield (_key_begin(text, match.start()), match.end()), name


def _blobs(text: str) -> Iterator[tuple[Span, str]]:
    for match in _BLOB.finditer(text):
        yield match.span(), "blob"
    for match in _WRAPPED.finditer(text):
        if not all(_LINE_HASH.fullmatch(line) for line in match.group(0).split("\n") if line):
            yield match.span(), "blob"


# ── personal data ────────────────────────────────────────────────────────────

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}")
# Addresses that name no person.
_MACHINE_EMAIL = re.compile(r"(?i)(?:git|noreply|no-reply)@.*|.*@users\.noreply\.github\.com")
_HETU = re.compile(
    r"(?<!\d)(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])\d\d[-+A-FU-Ya-fu-y]\d{3}[0-9A-FHJ-NPR-Ya-fhj-npr-y](?![0-9A-Za-z])")
_IBAN = re.compile(r"(?<![0-9A-Za-z])[A-Z]{2}\d{2}(?:[ -]?[0-9A-Z]{4}){2,7}(?:[ -]?[0-9A-Z]{1,3})?(?![0-9A-Za-z])")
_CARD = re.compile(r"(?<![\w.-])\d(?:[ -]?\d){12,18}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w.+/-])(?:\(?\+\d{1,3}\)?|00[1-9]\d{0,2}|0(?=[ ()-]{0,2}[1-9]))(?:[ ()-]{0,2}\d){6,13}(?![\w-])")
_STREET = re.compile(
    r"(?i)(?<!\w)[^\W\d_]{2,40}(?:katu|tie|kuja|polku|väylä|kaari|rinne|raitti|gatan|vägen)"
    r"[ \t]\d{1,4}(?:[ \t]?[A-Z](?![A-Za-z]))?(?:[ \t]\d{1,3})?(?!\w)")
_HOME = re.compile(r"(?<=/home/)[^/\s\"':]{1,64}|(?<=/Users/)[^/\s\"':]{1,64}")


def _iban_ok(text: str) -> bool:
    compact = re.sub(r"[ -]", "", text)
    if not 15 <= len(compact) <= 34:
        return False
    # A Finnish account number is taken even when mistyped.
    if compact.startswith("FI") and len(compact) == 18 and compact[2:].isdigit():
        return True
    digits = "".join(str(int(c, 36)) for c in compact[4:] + compact[:4])
    return int(digits) % 97 == 1


def _luhn_ok(text: str) -> bool:
    digits = [int(c) for c in text if c.isdigit()]
    total = sum(digits[-1::-2]) + sum(sum(divmod(2 * d, 10)) for d in digits[-2::-2])
    return len(set(digits)) > 1 and total % 10 == 0


_PERSONAL: tuple[tuple[str, re.Pattern[str], Callable[[str], bool]], ...] = (
    ("email", _EMAIL, lambda m: _MACHINE_EMAIL.fullmatch(m) is None),
    ("personal_identity_code", _HETU, lambda _m: True),
    ("iban", _IBAN, _iban_ok),
    ("payment_card", _CARD, _luhn_ok),
    ("phone", _PHONE, lambda _m: True),
    ("street_address", _STREET, lambda _m: True),
    ("user_name", _HOME, lambda _m: True),
)

# ── all of it ────────────────────────────────────────────────────────────────

# Which type a merged span is called by: the earliest here.
_RANK = {name: rank for rank, name in enumerate(
    ["known_secret", *dict.fromkeys(name for name, _, _ in _FORMATS), "authorization",
     "credential_value", "blob"])}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Redactor:
    """Redacts JSON values. ``counts`` says how many of each type went."""

    def __init__(self, known_secrets: Iterable[str] = ()):
        self.counts: Counter[str] = Counter()
        self._known = _Known(set(known_secrets))

    def text(self, text: str) -> str:
        found: list[tuple[int, int, str]] = []
        for view in _views(text):
            for span, name in self._find(view.text):
                found.append((*view.original(span), name))
            # Keys and blobs run over lines, so what stands before each line
            # would hide them. Nothing else is looked for in this reading.
            # Again on what is left: a file name with a number in it is taken
            # off in two steps.
            plain = view.without_line_marks()
            for _ in range(3):
                if plain is None:
                    break
                for span, name in (*_key_blocks(plain.text), *_blobs(plain.text)):
                    found.append((*plain.original(span), name))
                plain = plain.without_line_marks()
        if not found:
            return text
        found.sort()
        merged: list[tuple[int, int, str]] = []
        for start, end, name in found:
            if merged and start < merged[-1][1]:
                begun, until, called = merged[-1]
                called = min(called, name, key=lambda n: _RANK.get(n, len(_RANK)))
                merged[-1] = (begun, max(until, end), called)
            else:
                merged.append((start, end, name))
        out, position = [], 0
        for start, end, name in merged:
            self.counts[name] += 1
            word = "omitted" if name == "blob" else "redacted"
            out += [text[position:start], f"[{word}:{name}]"]
            position = end
        out.append(text[position:])
        return "".join(out)

    def _find(self, text: str) -> Iterator[tuple[Span, str]]:
        for span in self._known.find(text):
            yield span, "known_secret"
        for name, pattern, group in _FORMATS[1:]:
            for match in pattern.finditer(text):
                yield match.span(group), name
        yield from _key_blocks(text)
        yield from _by_name(text)
        yield from _blobs(text)
        for name, pattern, real in _PERSONAL:
            for match in pattern.finditer(text):
                if real(match.group(0)):
                    yield match.span(), name

    # ── JSON ─────────────────────────────────────────────────────────────
    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {self.text(key): self._field(value, key, item) for key, item in value.items()}
        if _number(value) and next(self._known.find(str(value)), None) is not None:
            return self._gone("known_secret", "redacted")
        return value

    def _under_credential(self, item: Any) -> Any:
        """All a credential's name stands over, whatever its shape."""
        if isinstance(item, list):
            return [self._under_credential(one) for one in item]
        if isinstance(item, dict):
            return {self.text(key): self._under_credential(one) for key, one in item.items()}
        if isinstance(item, str) and item and item.lower() not in SETTING_WORDS:
            return self._gone("credential_field", "redacted")
        # A shorter number is a count or a switch.
        if _number(item) and sum(c.isdigit() for c in str(item)) >= MIN_KNOWN:
            return self._gone("credential_field", "redacted")
        return item

    def _field(self, owner: dict, key: str, item: Any) -> Any:
        if isinstance(item, str) and item:
            kind = owner.get("type")
            if key == "base64" or (key == "data" and kind in ("base64", "redacted_thinking")):
                return self._gone("binary", "omitted")
            if key == "signature" and kind == "thinking":
                return self._gone("signature", "omitted")
        named = owner.get("name") or owner.get("key") if key == "value" else key
        if isinstance(named, str) and credential_name(named):
            return self._under_credential(item)
        return self.value(item)

    def _gone(self, name: str, word: str) -> str:
        self.counts[name] += 1
        return f"[{word}:{name}]"
