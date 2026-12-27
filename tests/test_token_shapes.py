"""The credential patterns read a text once, and still find what they found before."""

from __future__ import annotations

import itertools
import re
import time

from miragen.observability import _TOKEN_SHAPES, redact_text


def test_a_long_word_that_begins_like_a_token_is_read_once():
    started = time.monotonic()
    assert redact_text("eyJ-" * 25_000) == "eyJ-" * 25_000
    assert time.monotonic() - started < 5


# How these two were written before they read a text only once.
OLD_KEY_BLOCK = re.compile(
    r"-{2,}\s*BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?\s*-{2,}"
    r"(?:.*?-{2,}\s*END [A-Z ]*PRIVATE KEY(?: BLOCK)?\s*-{2,}|.*\Z)",
    re.DOTALL | re.IGNORECASE,
)
OLD_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")


def _pattern(name: str) -> tuple[re.Pattern[str], int | str]:
    return next((pattern, group) for shape, pattern, group in _TOKEN_SHAPES
                if shape == name)


def test_every_key_block_found_before_is_still_found():
    pattern, _ = _pattern("private_key_block")
    begin, end = "BEGIN RSA PRIVATE KEY", "end private key block"
    pieces = [f"-----{begin}-----", f"--{begin} --", f"-----{end}-----", "-- " + end + "--",
              "-", "---", "\\nMIIE\n", " ", "text"]
    compared = 0
    for parts in itertools.chain.from_iterable(itertools.product(pieces, repeat=n) for n in range(1, 6)):
        text = "".join(parts)
        old, new = ([m.span() for m in p.finditer(text)] for p in (OLD_KEY_BLOCK, pattern))
        compared += bool(old)
        # The one difference: when the end line follows the begin line with nothing but
        # dashes between them, the block now goes on, to the next end line or the end
        # of the text.
        if not re.search(rf"(?i){begin}\s*-+{end}", text):
            assert new == old, text
        for start, stop in old:
            assert any(s <= start and stop <= e for s, e in new), text
    assert compared > 10_000


def test_every_token_found_before_is_still_found():
    pattern, group = _pattern("jwt")
    pieces = ["eyJ", "a" * 10, "-", ".", "b" * 9, " ", "\u00e9", "aeyJ"]
    compared = 0
    for before, *parts in itertools.product(("", "a-", "a"), *[pieces] * 6):
        text = before + "eyJabcdefghij" + "".join(parts)
        old, new = ([m.span() for m in OLD_JWT.finditer(text)],
                    [m.span(group) for m in pattern.finditer(text)])
        assert new == old, text
        compared += bool(old)
    assert compared > 500
