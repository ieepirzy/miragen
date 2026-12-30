"""The second look at a redacted conversation, before it may be kept.

It shares no pattern and no code with the redaction (miragen/
conversation_redaction.py) and works the other way round. The redaction
encodes the secrets and searches the text; this decodes the text and searches
it for the secrets. It answers one question, does anything remain, and a yes
means that nothing is stored.

For each finished line it takes every string, decodes it with the standard
library until nothing changes, adds what its base64 and hexadecimal parts
decode to, and then looks for:

- a known value, or ten letters and digits in a row of one, in the line as a
  whole, so that neighbouring strings count as one;
- the marks of well-known credentials, by plain comparison;
- a credential word followed by something random-looking.
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import math
import string
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any
from urllib.parse import unquote

_ALNUM = frozenset(string.ascii_letters + string.digits)
_KEEP = str.maketrans({chr(c): None for c in range(128) if chr(c) not in _ALNUM})
_B64 = frozenset(string.ascii_letters + string.digits + "+/-_")
_HEX = frozenset(string.hexdigits)
_LENGTH = 10
_ROUNDS = 6
_MARKERS = ("[redacted:", "[omitted:")
# What each starts with, and how many token characters follow a real one.
_PREFIXES = (
    ("ghp_", 20), ("gho_", 20), ("ghu_", 20), ("ghs_", 20), ("ghr_", 20), ("github_pat_", 20),
    ("glpat-", 16), ("sk-ant-", 16), ("sk-proj-", 16), ("sk_live_", 10), ("rk_live_", 10),
    ("xoxb-", 10), ("xoxp-", 10), ("xoxa-", 10), ("AKIA", 16), ("ASIA", 16), ("AIza", 30),
    ("whsec_", 20), ("ya29.", 20), ("mrbk_", 40), ("mrsp_", 40), ("npm_", 30), ("dckr_pat_", 20), ("hvs.", 20))
_WORDS = ("password", "passwd", "passphrase", "secret", "token", "apikey", "api_key", "api-key",
          "access_key", "private_key", "authorization")


def _decoded(text: str) -> str:
    """Escapes undone until nothing changes, and nothing invisible left."""
    for _ in range(_ROUNDS):
        before = text
        text = unquote(html.unescape(text), errors="replace")
        if "\\" in text:
            text = _unslash(text)
        if "\x1b" in text:
            text = _without_terminal_codes(text)
        if text == before:
            break
    return "".join(c for c in text if c.isprintable() or c in "\n\t ") if not text.isprintable() \
        else text


def _unslash(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c != "\\" or i + 1 == len(text):
            out.append(c)
            i += 1
            continue
        kind = text[i + 1]
        size = {"u": 4, "x": 2}.get(kind, 0)
        digits = text[i + 2:i + 2 + size]
        if size and len(digits) == size and all(d in _HEX for d in digits):
            out.append(chr(int(digits, 16)))
            i += 2 + size
        elif text.startswith("033", i + 1):
            out.append("\x1b")
            i += 4
        else:
            out.append({"n": "\n", "r": "\n", "t": "\t", "e": "\x1b", "\n": ""}.get(kind, kind))
            i += 2
    return "".join(out)


def _without_terminal_codes(text: str) -> str:
    head, *rest = text.split("\x1b")
    out = [head]
    for part in rest:
        if part.startswith("["):
            end = next((i for i, c in enumerate(part[1:], 1) if "@" <= c <= "~"), len(part) - 1)
            part = part[end + 1:]
        out.append(part)
    return "".join(out)


def _hidden(text: str, depth: int = 3) -> Iterator[str]:
    """What the base64 and hexadecimal in a text decode to. Line breaks and
    separators inside such a part are ignored, as decoders do."""
    if depth == 0:
        return
    for alphabet, joiners, least in ((_B64, "\r\n", 12), (_HEX, " \r\n:", 16)):
        for part in _parts(text, alphabet, joiners, least):
            for raw in _decode(part, alphabet is _HEX):
                plain = raw.decode("utf-8", "ignore")
                if len(plain) >= 4:
                    # Escapes inside it, too: a URL-encoded password in Basic
                    # authentication.
                    plain = _decoded(plain)
                    yield plain
                    yield from _hidden(plain, depth - 1)


def _parts(text: str, alphabet: frozenset[str], joiners: str, least: int) -> Iterator[str]:
    part: list[str] = []
    for c in text:
        if c in alphabet:
            part.append(c)
        elif c not in joiners or not part:
            if len(part) >= least:
                yield "".join(part)
            part = []
    if len(part) >= least:
        yield "".join(part)


def _decode(part: str, hexadecimal: bool) -> Iterator[bytes]:
    # It may begin in the middle of a group: every offset is tried.
    for offset in range(2 if hexadecimal else 4):
        piece = part[offset:]
        if hexadecimal:
            yield bytes.fromhex(piece[:len(piece) // 2 * 2])
            continue
        piece = piece.replace("-", "+").replace("_", "/")
        if len(piece) % 4 == 1:
            piece = piece[:-1]
        try:
            yield base64.b64decode(piece + "=" * (-len(piece) % 4))
        except (binascii.Error, ValueError):
            continue


def _bare(text: str) -> str:
    return text.translate(_KEEP).lower()


class Checker:
    def __init__(self, known_secrets: Iterable[str]):
        self._fragments: set[str] = set()
        self._short: set[str] = set()
        for secret in known_secrets:
            kept = [line for line in secret.strip().splitlines() if not line.startswith("-----")]
            bare = _bare("".join(kept))
            if len(bare) >= _LENGTH:
                self._fragments |= {bare[i:i + _LENGTH] for i in range(len(bare) - _LENGTH + 1)}
            elif len(secret.strip()) >= 6:
                self._short.add(secret.strip().lower())

    def remains(self, line: str) -> str | None:
        """What kind of thing a finished line still holds, or None. Never the
        thing itself."""
        decoded = [_decoded(text) for text in _strings(json.loads(line))]
        if any(_beside_a_key(text) for text in decoded):
            return "credential"
        strings = [_unmarked(text) for text in decoded]
        whole = "\n".join(strings)
        for text in (whole, *_hidden(whole)):
            if self._known_in(text):
                return "known_secret"
            if _marked_credential(text):
                return "credential"
            if text is not whole and _assigned(text):
                return "assignment"
        return "assignment" if any(_assigned(text) for text in strings) else None

    def _known_in(self, text: str) -> bool:
        if self._fragments:
            bare = _bare(text)
            fragments = self._fragments
            if any(bare[i:i + _LENGTH] in fragments for i in range(len(bare) - _LENGTH + 1)):
                return True
        if self._short:
            words = set(text.lower().split())
            words |= {word.strip("\"'`,;:()[]{}<>=") for word in words}
            return not words.isdisjoint(self._short)
        return False


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)


def _unmarked(text: str) -> str:
    """Without the redaction's own marks, which stand where a value was."""
    for marker in _MARKERS:
        head, *rest = text.split(marker)
        # \0 keeps what stood on either side apart.
        text = head + "".join("\0" + part.partition("]")[2] for part in rest)
    return text


def _token_after(text: str, at: int, extra: str = "") -> int:
    end = at
    while end < len(text) and (text[end] in _B64 or text[end] in extra):
        end += 1
    return end - at


def _letters_after(text: str, at: int, extra: str = "") -> int:
    """How many follow, a hundred at most: enough for any mark, and a text made
    of one mark only is still read in one pass."""
    end, limit = at, min(len(text), at + 100)
    while end < limit and (text[end] in _ALNUM or text[end] in extra):
        end += 1
    return end - at


def _strictly_marked(text: str) -> bool:
    """Marks that ordinary names begin with as well (`hf_cache/…`,
    `SG.internal_…`): what follows has to have the shape of a real one."""
    for prefix in ("hf_", "xapp-", "SG."):
        at = text.find(prefix)
        while at >= 0:
            after = at + len(prefix)
            if at == 0 or text[at - 1] not in _ALNUM:
                if prefix == "hf_":
                    found = _letters_after(text, after) >= 20
                elif prefix == "xapp-":
                    part = text[after:after + _letters_after(text, after, "-")]
                    found = len(part) >= 20 and any(c.isdigit() for c in part)
                else:
                    first = _letters_after(text, after, "-_")
                    found = (first >= 16 and text[after + first:after + first + 1] == "."
                             and _letters_after(text, after + first + 1, "-_") >= 16)
                if found:
                    return True
            at = text.find(prefix, at + 1)
    return False


def _inside(text: str, at: int) -> tuple[bool, int]:
    """Whether the list or object that opens here holds something random as a
    value, up to its closing bracket; and how far that was."""
    depth, end, quotes = 0, min(len(text), at + 20_000), "\"'"
    while at < end:
        c = text[at]
        if c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth <= 0:
                return False, at + 1
        elif c in quotes and not (c == "'" and text[at - 1] in _ALNUM):
            stop = text.find(c, at + 1, end)
            if stop < 0:
                quotes = quotes.replace(c, "")  # none to come: do not look again
                at += 1
                continue
            inside = text[at + 1:stop]
            # A sentence is no credential.
            if not any(one.isspace() for one in inside) and _random(inside) \
                    and text[stop + 1:stop + 20].lstrip()[:1] != ":":
                return True, stop
            at = stop
        at += 1
    return False, end


def _marked_credential(text: str) -> bool:
    if _strictly_marked(text):
        return True
    for prefix, length in _PREFIXES:
        at = text.find(prefix)
        while at >= 0:
            if _token_after(text, at + len(prefix)) >= length and (
                    at == 0 or text[at - 1] not in _ALNUM):
                return True
            at = text.find(prefix, at + 1)
    at = text.find("PRIVATE KEY-----")
    while at >= 0:
        after = "".join(text[at + 16:at + 200].split())
        before = "".join(text[max(0, at - 200):at].split())
        begins = before.rpartition("-----")[2].startswith("BEGIN")
        if begins and _token_after(after, 0) >= 20:
            return True
        ends = before.rpartition("-----")
        if ends[2].startswith("END") and len(ends[0]) >= 20 and all(
                c in _B64 or c == "=" for c in ends[0][-20:]):
            return True
        if begins and _key_line(text[at + 16:at + 1000].split("\n")[:8]):
            return True
        if ends[2].startswith("END") and _key_line(text[max(0, at - 600):at].split("\n")[-4:-1]):
            return True
        at = text.find("PRIVATE KEY-----", at + 1)
    at = text.find(":AA")
    while at >= 0:  # a Telegram bot's: its number, then 35 characters
        if at >= 8 and text[at - 8:at].isdigit() and _token_after(text, at + 1) >= 35:
            return True
        at = text.find(":AA", at + 1)
    at = text.find("/webhooks/")
    while at >= 0:
        if "discord" in text[max(0, at - 40):at] and _token_after(text, at + 10) >= 40:
            return True
        at = text.find("/webhooks/", at + 1)
    at = text.find("eyJ")
    while at >= 0:
        first = _token_after(text, at)
        dot = at + first
        if first >= 12 and text[dot:dot + 1] == "." and _token_after(text, dot + 1) >= 12:
            return True
        at = text.find("eyJ", dot)  # on after this word: each is read once
    return False


def _beside_a_key(text: str) -> bool:
    """Whether a key was replaced in part: the line before or after its mark
    still ends like one of its lines."""
    mark = "[redacted:private_key]"
    at = text.find(mark)
    while at >= 0:
        after = text[at + len(mark):at + 600].split("\n")[:3]
        before = text[max(0, at - 600):at].split("\n")[-3:]
        if _key_line(after) or _key_line(before):
            return True
        at = text.find(mark, at + 1)
    return False


def _key_line(lines: list[str]) -> bool:
    """Whether one of these lines ends like a line of a key, whatever a tool
    put before it: a number, a file name."""
    for line in lines:
        line = line.rstrip(" \t\r\"',|>").rstrip("=")
        start = len(line)
        while start and line[start - 1] in _B64:
            start -= 1
        tail = line[start:]
        if len(tail) >= 40 and any(c.isdigit() for c in tail) and any(
                c.isupper() for c in tail) and any(c.islower() for c in tail):
            return True
    return False


def _assigned(text: str) -> bool:
    folded = text.lower()
    for word in _WORDS:
        walked = 0
        at = folded.find(word)
        while at >= 0:
            i = at + len(word)
            seen = 0
            while i < len(text) and seen < 6 and text[i] in "\"'`=: \t":
                i, seen = i + 1, seen + (text[i] != " ")
            if seen and any(c in "=:" for c in text[at + len(word):i]):
                opens = i
                while opens < min(len(text), i + 20) and text[opens] in " \t\n":
                    opens += 1
                # Each stretch is walked once.
                if opens >= walked and text[opens:opens + 1] in ("[", "{"):
                    found, walked = _inside(text, opens)
                    if found:
                        return True
                end = i
                while end < min(len(text), i + 512) and text[end] not in "\"'`,; \t\r\n\0()[]{}<>":
                    end += 1
                follows = text[end:end + 1]
                if follows not in ("(", "[", "{", "<") and _random(text[i:end]):
                    return True
            at = folded.find(word, at + 1)
    return False


def _random(value: str) -> bool:
    """Letters and digits mixed, long, and no name or path in a program."""
    if len(value) < 12 or "." in value and all(p.isidentifier() for p in value.split(".")):
        return False
    if not any(c.isdigit() for c in value) or not any(c.isalpha() for c in value):
        return False
    if "_" in value or "/" in value or "://" in value:
        return False
    counts = Counter(value)
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values()) >= 3.0
