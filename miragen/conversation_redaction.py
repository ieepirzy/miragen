"""Redaction for a captured agent conversation (docs/design/conversation-capture.md).

A Claude Code session holds everything the agent read and ran: files, command
output, environments. Before a copy of it may leave the run's environment,
every string in it goes through here:

- **secrets the run is known to have held** (its credentials, the container's
  credential-named environment), as written and in base64 or URL encoding;
- **well-known credential formats**, credential-named fields and assignments;
- **personal data with a recognisable format**: email addresses, phone
  numbers, IBANs, payment cards, Finnish personal identity codes, numbered
  street addresses, the user name in a home directory path;
- **what cannot be read as text**: images, documents, long opaque blobs and
  the signatures of thinking blocks are left out, not scanned.

Each replacement is marked ``[redacted:<type>]`` or ``[omitted:<type>]``.
It over-redacts on purpose. It does not find names or other free-text personal
data, so the result is still confidential, never public.

``leftovers`` is the second look: whatever it finds in finished output means
the redaction failed, and nothing may be stored.
"""

from __future__ import annotations

import base64
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote

VERSION = "conversation-redaction/1"

# Shorter values are not matched literally: they would replace ordinary words.
MIN_KNOWN_SECRET = 8
# A known secret cut short (a truncated log line) still gives away this much.
_PREFIX = 16
_PREFIX_OF = 24

# Where a value may begin: not inside a word, but right after an escape in
# JSON quoted inside a string ("\\n+358…") or a terminal colour code.
def _start(inside: str) -> str:
    return rf"(?:(?<![{inside}])|(?<=\\[nrt])|(?<=\[\dm)|(?<=\[\d\dm)|(?<=\[\d;\d\dm))"


_CREDENTIAL_WORD = (
    r"(?:password|passwd|passphrase|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key"
    r"|client[_-]?secret|credentials?|authorization|cookie)"
)
# A field that holds a credential: the word ends the name ("accessToken",
# "MIRADESIGN_API_KEY"), so "token_count" and "secret_env" are not taken.
_CREDENTIAL_FIELD = re.compile(rf"(?i)(?:.*[_\-. ])?{_CREDENTIAL_WORD}|.*(?:Token|Secret|Password|ApiKey)")

# (type, pattern, group replaced)
_SECRETS: tuple[tuple[str, re.Pattern[str], int | str], ...] = (
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
        r"(?:.*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|.*\Z)", re.DOTALL), 0),
    ("anthropic_key", re.compile(r"sk-ant-[\w-]{16,}"), 0),
    ("api_key", re.compile(_start("A-Za-z0-9") + r"(?:sk|rk|pk)[-_](?:proj-|live_|test_|svcacct-)?[A-Za-z0-9_-]{20,}"), 0),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}"), 0),
    ("gitlab_token", re.compile(r"glpat-[\w-]{16,}"), 0),
    ("aws_key", re.compile(_start("A-Z0-9") + r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"), 0),
    ("google_key", re.compile(r"AIza[\w-]{30,}|ya29\.[\w.-]{20,}"), 0),
    ("slack_token", re.compile(r"xox[a-z]-[A-Za-z0-9-]{10,}|hooks\.slack\.com/services/[\w/]+"), 0),
    # From the start of the word that holds it, so each word is read once.
    ("jwt", re.compile(r"(?<![\w-])(?=[\w-]*eyJ[\w-]{8})[\w-]+\.[\w-]{8,}(?:\.[\w-]*)?"), 0),
    ("mira_token", re.compile(_start("A-Za-z0-9") + r"mr[a-z]{2}_[\w-]{40,}"), 0),
    ("url_credentials", re.compile(
        _start("a-z0-9+.-") + r"[a-z][a-z0-9+.-]{1,20}://(?P<v>[^\s/:@\[\]\"']{0,256}:[^\s/@\[\]\"']{1,512})@"), "v"),
    ("signed_url", re.compile(r"(?i)[?&](?:X-Amz-Signature|sig|signature)=(?P<v>[\w%+/=-]{16,})"), "v"),
    ("authorization", re.compile(r"(?i)\b(?:bearer|basic)\s+(?P<v>[\w.~+/-]{16,}=*)"), "v"),
)
_ASSIGNMENTS: tuple[re.Pattern[str], ...] = (
    # A value with letters and digits both: `token = get_token()` stays.
    re.compile(
        rf"(?i){_CREDENTIAL_WORD}[\"']?\s{{0,4}}[:=]\s{{0,4}}[\"']?"
        r"(?P<v>(?=[^\s\"',;&()\[\]{}<>]{0,256}\d)(?=[^\s\"',;&()\[\]{}<>]{0,256}[A-Za-z])"
        r"[^\s\"',;&()\[\]{}<>]{6,})"),
    # A quoted password may be all letters.
    re.compile(r"(?i)(?:password|passwd|passphrase|pwd)[\"']?\s{0,4}[:=]\s{0,4}"
               r"(?P<q>[\"'])(?P<v>[^\"'\n\[]{4,256})(?P=q)"),
)
# Nothing readable is this long without a space or punctuation.
_BLOB = re.compile(r"[A-Za-z0-9+/_=-]{256,}")

_EMAIL = re.compile(_start(r"\w.+-") + r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}")
# Addresses that name no person.
_MACHINE_EMAIL = re.compile(r"(?i)(?:git|noreply|no-reply)@.*|.*@users\.noreply\.github\.com")
_HETU = re.compile(
    r"(?<!\d)(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])\d\d[-+A-FU-Ya-fu-y]\d{3}[0-9A-FHJ-NPR-Ya-fhj-npr-y](?![0-9A-Za-z])")
_IBAN = re.compile(_start("0-9A-Za-z") + r"[A-Z]{2}\d{2}(?:[ -]?[0-9A-Z]{4}){2,7}(?:[ -]?[0-9A-Z]{1,3})?(?![0-9A-Za-z])")
_CARD = re.compile(_start(r"\w.-") + r"\d(?:[ -]?\d){12,18}(?![\w-])")
_PHONE = re.compile(
    _start(r"\w.+/-") + r"(?:\(?\+\d{1,3}\)?|00[1-9]\d{0,2}|0(?=[ ()-]{0,2}[1-9]))(?:[ ()-]{0,2}\d){6,13}(?![\w-])")
_STREET = re.compile(
    r"(?i)" + _start(r"\w") + r"[^\W\d_]{2,40}(?:katu|tie|kuja|polku|väylä|kaari|rinne|raitti|gatan|vägen)"
    r"[ \t]\d{1,4}(?:[ \t]?[A-Z](?![A-Za-z]))?(?:[ \t]\d{1,3})?(?!\w)")
_HOME = re.compile(r"(?<=/home/)[^/\s\"':]{1,64}|(?<=/Users/)[^/\s\"':]{1,64}")


class Redactor:
    """Redacts JSON values. ``counts`` says how many of each type went."""

    def __init__(self, known_secrets: Iterable[str] = ()):
        self.counts: Counter[str] = Counter()
        values = {v.strip() for v in known_secrets}
        self.known = sorted((v for v in values if len(v) >= MIN_KNOWN_SECRET), key=len, reverse=True)
        self._literals = sorted({form for v in self.known for form in _forms(v)}, key=len, reverse=True)
        prefixes = sorted({v[:_PREFIX] for v in self.known if len(v) >= _PREFIX_OF})
        parts = [re.escape(form) for form in self._literals]
        parts += [re.escape(p) + r"[\w.~+/=-]*" for p in prefixes]
        self._known = re.compile("|".join(parts)) if parts else None

    # ── text ─────────────────────────────────────────────────────────────
    def text(self, text: str) -> str:
        # Matched without invisible characters, which could split a value.
        visible = text if text.isascii() else "".join(
            c for c in text if unicodedata.category(c) != "Cf")
        before = self.counts.total()
        if self._known is not None:
            visible = self._sub(self._known, visible, "known_secret")
        for name, pattern, group in _SECRETS:
            visible = self._sub(pattern, visible, name, group)
        for pattern in _ASSIGNMENTS:
            visible = self._sub(pattern, visible, "credential_value", "v")
        visible = self._sub(_BLOB, visible, "blob", word="omitted")
        visible = self._sub(_EMAIL, visible, "email",
                            keep=lambda m: _MACHINE_EMAIL.fullmatch(m) is not None)
        visible = self._sub(_HETU, visible, "personal_identity_code")
        visible = self._sub(_IBAN, visible, "iban", keep=lambda m: not _iban_ok(m))
        visible = self._sub(_CARD, visible, "payment_card", keep=lambda m: not _luhn_ok(m))
        visible = self._sub(_PHONE, visible, "phone")
        visible = self._sub(_STREET, visible, "street_address")
        visible = self._sub(_HOME, visible, "user_name")
        return visible if self.counts.total() != before else text

    def _sub(self, pattern: re.Pattern[str], text: str, name: str, group: int | str = 0, *,
             word: str = "redacted", keep=None) -> str:
        def replace(match: re.Match[str]) -> str:
            value = match.group(group)
            if value.startswith("[redacted:") or (keep is not None and keep(value)):
                return match.group(0)
            self.counts[name] += 1
            start, end = match.span(group)
            whole, at = match.group(0), match.start()
            return f"{whole[:start - at]}[{word}:{name}]{whole[end - at:]}"

        return pattern.sub(replace, text)

    # ── JSON ─────────────────────────────────────────────────────────────
    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {self.text(key): self._field(value, key, item) for key, item in value.items()}
        return value

    def _field(self, owner: dict, key: str, item: Any) -> Any:
        if isinstance(item, str) and item:
            kind = owner.get("type")
            if key == "base64" or (key == "data" and kind in ("base64", "redacted_thinking")):
                return self._omit("binary")
            if key == "signature" and kind == "thinking":
                return self._omit("signature")
            if _CREDENTIAL_FIELD.fullmatch(key):
                self.counts["credential_field"] += 1
                return "[redacted:credential_field]"
        return self.value(item)

    def _omit(self, name: str) -> str:
        self.counts[name] += 1
        return f"[omitted:{name}]"

    # ── the second look ──────────────────────────────────────────────────
    def leftovers(self, line: str) -> bool:
        """Whether a finished line still holds a known secret or anything
        shaped like a credential. Looks at the encoded line and at every
        string in it, so an escape cannot hide a value."""
        if self._known is not None and self._known.search(line):
            return True
        return any(self._secret_in(text) for text in _strings(json.loads(line)))

    def _secret_in(self, text: str) -> bool:
        if self._known is not None and self._known.search(text):
            return True
        return any(not m.group(group).startswith("[redacted:")
                   for _, pattern, group in _SECRETS for m in pattern.finditer(text))


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)


def _forms(secret: str) -> set[str]:
    """The secret as it may be written: itself, URL-encoded, JSON-escaped,
    and the part of its base64 that does not depend on what is around it."""
    forms = {secret, quote(secret, safe=""), json.dumps(secret)[1:-1],
             json.dumps(secret, ensure_ascii=False)[1:-1]}
    raw = secret.encode()
    for shift in range(3):
        encoded = base64.b64encode(b"\0" * shift + raw).decode().rstrip("=")
        # Drop the characters that also encode a neighbouring byte.
        core = encoded[(0, 2, 3)[shift]:]
        if (shift + len(raw)) % 3:
            core = core[:-1]
        if len(core) >= MIN_KNOWN_SECRET:
            forms |= {core, core.replace("+", "-").replace("/", "_")}
    return forms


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
