"""What may never survive redaction, planted in the places a Claude Code
session keeps text, and what must survive for the conversation to be of use.

Every credential here is made up; they are assembled at run time so that no
secret scanner mistakes this file for a leak."""

from __future__ import annotations

import base64
import json
from urllib.parse import quote

import pytest

from miragen.conversation_redaction import Redactor

RUN_SECRET = "Zq7/xV+" + "9pLmN2wRt4Ks8Yb"
LOGIN = "a:" + "b1c2d3"
GATEWAY = "gwT0ken_" + "a8Kd02mXq91LzPv7"
SHAPES = {
    "anthropic": "sk-ant-" + "api03-" + "Ab3" * 12,
    "openai": "sk-proj-" + "Zx9" * 12,
    "github": "ghp_" + "a1B2" * 9,
    "github_pat": "github_pat_" + "11ABC" * 8,
    "aws": "AKIA" + "IOSFODNN7EXAMPLE",
    "google": "AIza" + "Sy0" * 12,
    "slack": "xoxb-" + "123456789012-abcdefABCDEF",
    "jwt": "eyJhbGciOiJFUzI1NiJ9." + "eyJzdWIiOiJ4In0abc" + ".c2lnbmF0dXJlLXZhbHVl",
    "broker": "mrbk_" + "Q" * 43,
    "pem": "-----BEGIN OPENSSH " + "PRIVATE KEY-----\nb3BlbnNzaC1rZXk\nAAAA\n-----END OPENSSH "
           + "PRIVATE KEY-----",
}
PERSONAL = {
    "email": "maija.meikalainen@example.fi",
    "phone": "+358 40 123 4567",
    "national_phone": "040-1234567",
    "hetu": "131052-308T",
    "iban": "FI21 1234 5600 0007 85",
    "card": "4111 1111 1111 1111",
    "address": "Mannerheimintie 12 B 34",
}


def test_planted_values_do_not_survive_in_any_place_a_session_keeps_text():
    everything = "\n".join([*SHAPES.values(), *PERSONAL.values(), RUN_SECRET])
    record = {
        "type": "user", "cwd": "/home/maija/work",
        "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": f"$ env\nUPSTREAM={RUN_SECRET}\n{everything}\nexit 0"}]},
            {"type": "tool_use", "name": "Bash",
             "input": {"command": f"curl -H 'X-Key: {RUN_SECRET}' https://{LOGIN}@h.invalid/"}},
        ]},
        "toolUseResult": {"stdout": everything, "nested": json.dumps({"inner": everything})},
        everything: "as a key",
    }
    redactor = Redactor([RUN_SECRET])
    line = json.dumps(redactor.value(record), ensure_ascii=False)
    for name, value in {**SHAPES, **PERSONAL, "run": RUN_SECRET}.items():
        for piece in value.split("\n"):
            assert piece not in line, name
            assert json.dumps(piece)[1:-1] not in line, name
    assert "b1c2d3" not in line and "maija" not in line
    assert not redactor.leftovers(line)
    # What it was about can still be read.
    assert "$ env" in line and "exit 0" in line and "https://" in line and "curl -H" in line


@pytest.mark.parametrize("form", [
    lambda s: s,
    lambda s: quote(s, safe=""),
    lambda s: base64.b64encode(s.encode()).decode(),
    lambda s: base64.b64encode(b"user:" + s.encode()).decode(),
    lambda s: base64.b64encode(b"x-token:" + s.encode() + b"\n").decode(),
    lambda s: s[:18],                          # a truncated log line
    lambda s: s[:9] + "\u200b" + s[9:],        # split by an invisible character
])
def test_a_known_secret_is_found_in_other_forms(form):
    for secret in (RUN_SECRET + "xy", GATEWAY):
        redactor = Redactor([secret])
        out = redactor.text(f"before {form(secret)} after")
        assert "[redacted:known_secret]" in out and out.startswith("before ")
        core = form(secret)[4:-4]
        assert core not in out


def test_credentials_by_field_name_and_assignment():
    redactor = Redactor()
    out = redactor.value({
        "MIRADESIGN_API_KEY": "plain-looking", "accessToken": "plain", "password": "correct horse",
        "input_tokens": 12, "secret_env_names": ["A"],
        "text": 'DB_PASSWORD=hunter22 api_key: "k9k9k9k9" password = "correcthorse"',
    })
    assert out["MIRADESIGN_API_KEY"] == out["accessToken"] == out["password"] \
        == "[redacted:credential_field]"
    assert out["input_tokens"] == 12 and out["secret_env_names"] == ["A"]
    for value in ("hunter22", "k9k9k9k9", "correcthorse"):
        assert value not in out["text"]


def test_what_cannot_be_read_is_left_out():
    blob = base64.b64encode(b"\x89PNG" + b"\0" * 400).decode()
    redactor = Redactor()
    out = redactor.value([
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": blob}},
        {"type": "thinking", "thinking": "the test fails because", "signature": blob},
        {"type": "redacted_thinking", "data": blob},
        {"file": {"base64": blob}}, f"see {blob} here", {"file": {"base64": "c2hvcnQ="}},
    ])
    assert blob not in json.dumps(out) and out[5] == {"file": {"base64": "[omitted:binary]"}}
    assert out[1]["thinking"] == "the test fails because"
    assert out[4] == "see [omitted:blob] here"


def test_ordinary_engineering_text_is_left_exactly_as_it_was():
    text = (
        "def f(token: str) -> None:\n    token = get_token(env)\n    secret_env=turn.secret_env\n"
        "@@ -460,6 +467,13 @@ version 1.107.7 at 2026-12-27T10:11:12.123Z took 0.123456789 s\n"
        "commit 7d724aff595e51e57b6c6575bd267d29958f6729\n"
        "sha256:0e8f7a1c5b7f1d7a9c3e5b2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a1c3e5b7d9f1a\n"
        "run 0c529817-e016-4c39-bd1a-b44d668f6d67 at 10.200.0.12:8080, exit code 137\n"
        "Co-Authored-By: Bot <noreply@anthropic.com> git@github.com:o/r.git\n"
        "SELECT count(*) FROM runs WHERE id = 1234567890123;")
    redactor = Redactor([RUN_SECRET])
    assert redactor.text(text) == text and redactor.counts.total() == 0


def test_redacting_twice_changes_nothing_more():
    first = Redactor([RUN_SECRET])
    once = first.text("\n".join([*SHAPES.values(), *PERSONAL.values(), RUN_SECRET]))
    second = Redactor([RUN_SECRET])
    assert second.text(once) == once


def test_the_second_look_sees_what_the_first_missed():
    redactor = Redactor([RUN_SECRET])
    assert redactor.leftovers(json.dumps({"a": f"x {RUN_SECRET}"}))
    assert redactor.leftovers(json.dumps({SHAPES["github"]: 1}))
    assert redactor.leftovers(json.dumps({"a": SHAPES["pem"]}))
    assert not redactor.leftovers(json.dumps({"a": "[redacted:jwt] https://h.invalid/a?b=c"}))


def test_a_long_awkward_text_is_not_slow():
    import time

    started = time.monotonic()
    for text in ("a.a+" * 50_000, "0 " * 100_000, "password" * 25_000, "eyJ" * 60_000,
                 "FI21 " * 40_000, "a@" * 100_000, "x" * 200_000, "/home/" * 30_000):
        Redactor([RUN_SECRET]).text(text)
    assert time.monotonic() - started < 20
