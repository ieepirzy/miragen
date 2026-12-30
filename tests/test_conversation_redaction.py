"""What may never survive redaction, planted in the places a Claude Code
session keeps text, and what must survive for the conversation to be of use.

Every credential here is made up; they are assembled at run time so that no
secret scanner mistakes this file for a leak."""

from __future__ import annotations

import base64
import html
import json
import re
import shlex
import textwrap
from pathlib import Path
from urllib.parse import quote, unquote

import pytest

from miragen.conversation_check import Checker
from miragen.conversation_redaction import Redactor, credential_name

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
    "slack app": "xapp-" + "1-A012345-" + "9f8e7d" * 5,
    "webhook secret": "whsec_" + "Mf9Ka2" * 5,
    "sendgrid": "SG." + "aB3dE5" * 4 + "." + "Zx9Yw8" * 7,
    "huggingface": "hf_" + "QwErTy" * 6,
    "telegram": "123456789" + ":AA" + "Hx7_k-Lm2Pq" * 3,
    "discord": "discord.com/api/" + "webhooks/112233445566778899/" + "aZ3-_kP9q" * 7,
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
    assert Checker([RUN_SECRET]).remains(line) is None
    # What it was about can still be read.
    assert "$ env" in line and "exit 0" in line and "https://" in line and "curl -H" in line


def redact(text: str, *known: str) -> str:
    """What is stored of a text, which the second look has to pass."""
    out = Redactor(known).text(text)
    assert Checker(known).remains(json.dumps(out)) is None, out
    return out


def kept(secret: str, out: str) -> list[str]:
    """The parts of a value, ten characters long, that are still there."""
    bare = "".join(c for c in out if c.isalnum()).lower()
    own = "".join(c for c in secret if c.isalnum()).lower()
    return [own[i:i + 10] for i in range(max(1, len(own) - 9)) if own[i:i + 10] in bare]


def b64(raw: bytes | str) -> str:
    return base64.b64encode(raw.encode() if isinstance(raw, str) else raw).decode()


LONG = "Zq7/xV+" + "9pLmN2wRt4Ks8Yb" + "&u%Gh3Jk5" * 6
FORMS = {
    "as it is": lambda s: s,
    "URL-encoded": lambda s: quote(s, safe=""),
    "partly URL-encoded": lambda s: s.replace("/", "%2F"),
    "one letter URL-encoded": lambda s: s.replace("p", "%70"),
    "base64": b64,
    "base64 behind a user name": lambda s: b64("user:" + s),
    "base64 with something after": lambda s: b64("x-token:" + s + "\n"),
    "base64 wrapped at 76": lambda s: base64.encodebytes((s * 2).encode()).decode(),
    "base64 wrapped at 20": lambda s: "\n".join(textwrap.wrap(b64(s), 20)),
    "base64 twice": lambda s: b64(b64(s)),
    "base64 of a line, twice": lambda s: b64(b64("k=" + s + "\n") + "\n"),
    "hex": lambda s: s.encode().hex(),
    "HEX": lambda s: s.encode().hex().upper(),
    "hex with colons": lambda s: s.encode().hex(":"),
    "a hex dump": lambda s: s.encode().hex(" ", 2),
    "base64 of hex": lambda s: b64(s.encode().hex()),
    "its first half": lambda s: s[:len(s) // 2],
    "its second half": lambda s: s[len(s) // 2:],
    "in colour": lambda s: f"{s[:9]}\x1b[01;31m\x1b[K{s[9:12]}\x1b[m\x1b[K{s[12:]}",
    "in colour, escaped": lambda s: f"{s[:9]}\\u001b[31m{s[9:]}",
    "with a zero-width space": lambda s: s[:9] + "\u200b" + s[9:],
    "with a variation selector": lambda s: s[:9] + "\ufe0f" + s[9:],
    "with a grapheme joiner": lambda s: s[:9] + "\u034f" + s[9:],
    "in shell quotes": lambda s: shlex.quote(s[:8] + "'" + s[8:]),
    "with shell escapes": lambda s: "".join(c if c.isalnum() else "\\" + c for c in s),
    "in HTML": lambda s: html.escape(s),
    "in HTML, by number": lambda s: "".join(f"&#{ord(c)};" for c in s),
    "in JSON": json.dumps,
    "in JSON in JSON": lambda s: json.dumps(json.dumps({"k": s})),
    "in JSON by number": lambda s: "".join(f"\\u{ord(c):04x}" for c in s),
    "continued on the next line": lambda s: s[:9] + "\\\n" + s[9:],
}


@pytest.mark.parametrize("form", FORMS)
def test_a_known_secret_is_found_in_every_form(form):
    for secret in (LONG, GATEWAY, "correct horse battery staple", "å" + LONG[:30]):
        out = redact(f"before\n{FORMS[form](secret)}\nafter", secret)
        assert "known_secret" in out, secret
        # A letter beside the value may go with it.
        assert out.startswith("befor") and out.endswith("fter")
        assert not kept(secret, out), out


@pytest.mark.parametrize("form", FORMS)
def test_the_second_look_finds_each_form_by_itself(form):
    """It shares nothing with the first, so it has to be right alone."""
    for secret in (LONG, GATEWAY):
        line = json.dumps({"file": 0, "record": {"text": f"x {FORMS[form](secret)} y"}})
        assert Checker([secret]).remains(line) == "known_secret"


@pytest.mark.parametrize("inner", ["URL-encoded", "in HTML, by number", "in JSON by number",
                                   "in colour", "base64", "in JSON in JSON"])
def test_one_form_inside_another_is_replaced_or_refused(inner):
    """Ten letters and digits in a row of it are never stored, whatever the
    order it was wrapped in."""
    for outer, wrap in FORMS.items():
        written = wrap(FORMS[inner](LONG))
        out = Redactor([LONG]).text(f"x {written} y")
        if Checker([LONG]).remains(json.dumps(out)) is not None:
            continue  # refused: nothing is stored
        assert not kept(LONG, "\n".join(readings(out))), outer


def readings(text: str, rounds: int = 3) -> set[str]:
    """What a person with a decoder could get out of a text."""
    found = {text}
    for _ in range(rounds):
        for one in list(found):
            found |= {unquote(one, errors="ignore"), html.unescape(one),
                      re.sub(r"\\u([0-9a-f]{4})", lambda m: chr(int(m[1], 16)), one),
                      re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", one), re.sub(r"\\(.)", r"\1", one)}
            for part in re.findall(r"[A-Za-z0-9+/\n]{12,}", one):
                part = part.replace("\n", "")
                for at in range(4):
                    piece = part[at:]
                    piece = piece[:len(piece) // 4 * 4]
                    found.add(base64.b64decode(piece).decode("latin-1"))
            for part in re.findall(r"(?:[0-9a-fA-F]{2}[: \n]?){8,}", one):
                found.add(bytes.fromhex(re.sub(r"[: \n]", "", part)).decode("latin-1"))
    return found


def test_a_secret_split_between_two_results_leaves_neither_half():
    redactor = Redactor([LONG])
    halves = [redactor.text(f"chunk: {LONG[:25]}"), redactor.text(f"{LONG[25:]} done")]
    assert not kept(LONG, halves[0]) and not kept(LONG, halves[1])
    # And the second look reads the strings of a line as one.
    assert Checker(["abcdefgh12345678"]).remains(json.dumps(["x abcdefg", "h1234567", "8 y"]))


KEY_LINES = [b64(bytes((i * 7 + n) % 251 for i in range(48))) for n in range(6)]
PEM = ("-----BEGIN RSA " + "PRIVATE KEY-----\n" + "\n".join(KEY_LINES)
       + "\n-----END RSA " + "PRIVATE KEY-----")
OTHER = PEM.replace(KEY_LINES[0], b64("another key altogether, not known")).replace(
    KEY_LINES[3], b64("nor is this line of that one here"))


def test_a_known_value_does_not_hide_another_secret():
    """What one detector finds used to be cut out before the next one looked."""
    out = redact(f"{PEM}\n--\n{OTHER}", PEM)
    assert not any(line in out for text in (PEM, OTHER) for line in text.splitlines()[1:-1])
    out = redact("postgres://postgres:" + "hunter2x" + "@db:5432/app", "postgres")
    assert "hunter2x" not in out and "@db:5432/app" in out
    # Even a known value inside the marks a pattern goes by.
    out = redact("Authorization: Bearer abcdef0123456789abcdef", "Bearer", "Authorization")
    assert "abcdef0123456789" not in out


def test_a_key_block_without_its_beginning_or_its_end():
    lines = PEM.splitlines()
    for part in (lines[:4], lines[3:], lines[2:5], ["   " + x for x in lines[3:]]):
        out = redact("$ tail key\n" + "\n".join(part) + "\n$ exit")
        assert not any(line in out for line in KEY_LINES), out
        assert out.startswith("$ tail key") and out.endswith("$ exit")
    assert not any(line in redact(json.dumps({"key": PEM})) for line in KEY_LINES)


NUMBERED = {
    "Read": lambda lines: [f"{n:>6}→{x}" for n, x in enumerate(lines, 1)],
    "cat -n": lambda lines: [f"{n:>6}\t{x}" for n, x in enumerate(lines, 1)],
    "nl -s' '": lambda lines: [f"{n:>6} {x}" for n, x in enumerate(lines, 1)],
    "grep -n": lambda lines: [f"{n}:{x}" for n, x in enumerate(lines, 1)],
    "grep -n, context": lambda lines: [f"{n}-{x}" for n, x in enumerate(lines, 1)],
    "grep -rn": lambda lines: [f"etc/id-1.pem:{n}:{x}" for n, x in enumerate(lines, 1)],
    "grep -rn, context": lambda lines: [f"etc/id-1.pem-{n}-{x}" for n, x in enumerate(lines, 1)],
    "grep -r": lambda lines: [f"etc/id-1.pem:{x}" for x in lines],
    "git grep -n": lambda lines: [
        f"HEAD:etc/my id.pem:{n}:{x}" for n, x in enumerate(lines, 1)],
    "a numbered list": lambda lines: [f"{n}. {x}" for n, x in enumerate(lines, 1)],
    "two columns": lambda lines: [f"{n:>5} {n + 7:>5}  {x}" for n, x in enumerate(lines, 1)],
    "a diff": lambda lines: [f"+{x}" for x in lines],
    "a numbered diff": lambda lines: [f"{n:>5} +{x}" for n, x in enumerate(lines, 1)],
    "grep -r, numbers in the name": lambda lines: [
        f"old/backup-2026-01-key 2.pem:{x}" for x in lines],
    "a pager": lambda lines: [f"{n:>4} │ {x}" for n, x in enumerate(lines, 1)],
}


@pytest.mark.parametrize("tool", NUMBERED)
def test_a_key_shown_with_something_before_each_line(tool):
    lines = NUMBERED[tool](PEM.splitlines())
    for part in (lines, lines[:4], lines[3:], lines[2:5]):
        shown = "$ show\n" + "\n".join(part) + "\n$ exit"
        for text in (shown, json.dumps({"content": shown})):
            out = redact(text)
            assert not kept("".join(KEY_LINES), out), out
            assert "$ show" in out and "$ exit" in out
    # The second look sees one with its beginning or its end by itself.
    for part in (lines, lines[:4], lines[3:]):
        assert Checker([]).remains(json.dumps("\n".join(part))) == "credential"


def test_the_second_look_sees_a_key_replaced_in_part():
    mark = "[redacted:private_key]"
    for text in (f"$ show\n{mark}\n<2> {KEY_LINES[1]}\n<3> {KEY_LINES[2]}",
                 f"<2> {KEY_LINES[1]}\n{mark}\n$ exit"):
        assert Checker([]).remains(json.dumps(text)) == "credential"
    assert Checker([]).remains(json.dumps(f"$ show\n{mark}\nmade a key\n$ exit")) is None


def test_this_repositorys_own_files_are_not_refused():
    """A refusal drops the whole conversation, so ordinary files must pass."""
    root = Path(__file__).parent.parent
    for path in (root / "tests/contracts/spoke-api.openapi.json", root / "pyproject.toml",
                 root / "README.md", root / "miragen/models.py"):
        redact(path.read_text())
    redact("token: { description: 'Valid for 24 hours after login', it's: 'A1b2C3 d4E5f6g7' }")


def test_numbered_lines_that_are_no_key_stay_as_they_are():
    code = ["import os", "", "def begin(name):", "    return name.upper()", "x = 1", "END"]
    for number in NUMBERED.values():
        text = "\n".join(number(code))
        assert redact(text) == text


P = "correcthorse"     # no digit, nothing random about it
Q = "p&ss/w rd;x"      # what a careless pattern stops at
# Joined here: a secret scanner takes them for real ones when written out.
LOGIN_P, LOGIN_Q = "admin:" + P, "admin:" + Q
ORDINARY = {
    "env file": f"DB_PASS={P}\nPGPWD={P}\nFORGEJO_PAT={P}\nSECRET_KEY={P}",
    "env file, special characters": f"DB_PASSWORD={Q}",
    "exported": f'export API_TOKEN="{Q}"',
    "in a command": f"PGPASSWORD={P} psql -h db",
    "query string": f"https://h.invalid/x?token={P}&page=2",
    "JSON": json.dumps({"password": Q, "n": 1}),
    "JSON in JSON": json.dumps({"body": json.dumps({"password": Q, "n": 1})}),
    "JSON in JSON in JSON": json.dumps(json.dumps(json.dumps({"apiKey": P}))),
    "Python": f"password = '{P}'",
    "YAML": f"db:\n  password: {Q}\n  port: 5432",
    "YAML block": f"stringData:\n  password: |\n    {P}\n    second{P}\n  port: 5432",
    "YAML folded": f"  api_key: >-\n    {P}\nnext: 1",
    "Kubernetes": f"env:\n  - name: DB_PASSWORD\n    value: {P}\n  - name: PORT\n    value: '80'",
    "Kubernetes as JSON": json.dumps([{"name": "DB_PASSWORD", "value": P}]),
    "option": f"mysql --user root --password {P} db",
    "option with =": f"tool --api-token={P} run",
    "quoted option": f"tool --password '{Q}' run",
    "curl": f"curl -u {LOGIN_P} https://h.invalid",
    "curl, quoted": f"curl --user '{LOGIN_Q}' https://h.invalid",
    "netrc": f"machine h.invalid login me password {P}",
    "netrc over lines": f"machine h.invalid\n  login me\n  password {P}\n",
    "header": f"Authorization: {P}",
    "header with a scheme": f"Authorization: token {P}",
    "header in curl": f"curl -H 'X-Api-Key: {P}' -H 'Private-Token: {P}' https://h.invalid",
    "JSON list": json.dumps({"password": [P, Q], "n": 1}),
    "JSON object": json.dumps({"token": {"value": P, "kind": "x"}, "n": 1}, indent=2),
    "JSON object in JSON": json.dumps(json.dumps({"token": {"value": P}})),
    "JSON deeper": json.dumps({"config": {"db": {"password": [P]}}}),
    "JSON deeper, in JSON": json.dumps(json.dumps({"config": {"password": [P]}})),
    "JSON after an object": json.dumps({"credentials": {"db": {"user": "u"}, "api": P}}, indent=1),
    "JSON after an object, in JSON": json.dumps(json.dumps(
        {"credentials": {"db": {"user": "u"}, "api": P}})),
    "JSON, a bracket in a string": json.dumps({"password": ["a]b", P]}),
    "JSON, a bracket in a string, in JSON": json.dumps(json.dumps({"password": ["a]b", P]})),
    "Python dict": f"{{'password': ['{P}'], 'n': 1}}",
    "SQL, set": f"SET PASSWORD FOR 'app'@'%' = '{P}';",
    "SQL": f"CREATE ROLE app LOGIN PASSWORD '{Q}';",
    "MySQL": f"CREATE USER app IDENTIFIED BY '{P}';",
    "MySQL with a plugin": f"ALTER USER app IDENTIFIED WITH caching_sha2_password BY '{P}';",
    "mysql": f"mysql -h db -u root -p{P} app",
    "mysqldump, quoted": f"mysqldump --all-databases -p'{Q}' > x",
    "sshpass": f"sshpass -p {P} ssh h.invalid",
    "redis-cli": f"redis-cli -h db -a {P} ping",
    "docker login": f"docker login -u me -p {P} h.invalid",
    "URL": f"amqp://me:{P}@h.invalid/v",
    "URL, a password with @ and /": f"postgres://me:{P}/a@b@h.invalid/db",
    "URL, only a token": f"https://{P}{P}@h.invalid/o/r.git",
}


@pytest.mark.parametrize("case", ORDINARY)
def test_credentials_in_ordinary_formats(case):
    out = redact(ORDINARY[case])
    assert P not in out and "p&ss" not in out and "w rd;x" not in out, out
    for rest in ("psql -h db", "port: 5432", "https://h.invalid",
                 "--user root", "name: PORT", "machine h.invalid"):
        if rest in ORDINARY[case] and case not in ("in a command", "URL"):
            assert rest in out, out


def test_credential_fields_of_a_record():
    out = Redactor().value({
        "MIRADESIGN_API_KEY": P, "accessToken": P, "password": Q, "input_tokens": 12,
        "secret_env_names": ["A"], "token": "required",
        "env": [{"name": "DB_PASSWORD", "value": P}, {"name": "PORT", "value": "80"}]})
    assert P not in json.dumps(out) and Q not in json.dumps(out)
    assert out["input_tokens"] == 12 and out["secret_env_names"] == ["A"]
    assert out["token"] == "required" and out["env"][1] == {"name": "PORT", "value": "80"}


def test_a_credential_that_is_no_plain_string():
    number, known = 84729103, 5566778899
    out = Redactor([str(known)]).value({
        "password": number, "secret": [P, number], "token": {"value": P, "ttl": 60},
        "accessToken": {"a": [{"b": P}]}, "pass": True, "n": number, "seen": [known]})
    line = json.dumps(out)
    assert P not in line and str(known) not in line
    assert line.count(str(number)) == 1 and out["n"] == number
    assert Redactor().value({"password": 0.25}) == {"password": 0.25}
    assert out["pass"] is True and out["token"]["ttl"] == 60
    # The second look reads numbers, too.
    assert Checker([str(known)]).remains(json.dumps({"n": known})) == "known_secret"
    # And the same written out in a text.
    text = json.dumps({"password": number, "secret": [number], "n": number})
    assert redact(text).count(str(number)) == 1


def test_what_real_sessions_showed_the_first_look_missed():
    """Found by the second look on real sessions, which refused them."""
    header = "eyJhbGciOiJSUzI1NiJ9"
    token = "ghs_" + "12345_" + header + "." + "Q9x" * 9 + "." + "Z8y" * 9
    for text in (token, f'"ghs_12345_{header}."+PAYLOAD+"."+SIG', f'"{header}." + rest',
                 "token:" + " " * 24 + "Hq83nFk29sLxPw"):
        out = redact(f"x {text} y")
        assert header not in out and "Q9xQ9x" not in out and "Hq83" not in out


def test_which_names_mean_a_credential():
    for name in ("DB_PASS", "PGPWD", "FORGEJO_PAT", "accessToken", "x-api-key", "SECRET_KEY",
                 "client_secret", "AWS_SECRET_ACCESS_KEY", "TOKEN_2", "githubToken", "pw",
                 "SIGNING_KEY_B64", "SENTRY_DSN"):
        assert credential_name(name), name
    for name in ("token_count", "input_tokens", "secret_env", "path", "compass", "author",
                 "sort_key", "PRIMARY_KEY", "PUBLIC_KEY", "key", "tokenizer", "PATH", "bypass"):
        assert not credential_name(name), name


def test_what_cannot_be_read_is_left_out():
    blob = b64(b"\x89PNG" + bytes(range(256)))
    out = Redactor().value([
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
        "def f(token: str, password: str | None = None) -> None:\n"
        "    token = get_token(env)\n    secret_env=turn.secret_env\n"
        "    client = Client(token=token, api_key=settings.api_key, auth=None)\n"
        "    if token == expected: return self.token\n"
        "@@ -460,6 +467,13 @@ version 1.107.7 at 2026-12-27T10:11:12.123Z took 0.123456789 s\n"
        "commit 7d724aff595e51e57b6c6575bd267d29958f6729\n"
        "sha256:0e8f7a1c5b7f1d7a9c3e5b2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a1c3e5b7d9f1a\n"
        "run 0c529817-e016-4c39-bd1a-b44d668f6d67 at 10.200.0.12:8080, exit code 137\n"
        "cp -r hf_cache/hub/models--org--some-model-name-v2 SG.internal_load_balancer_1\n"
        "xapp-config/of-something-else\n"
        "docker run --name mysql -p3306:3306 mysql:8\n"
        "docker run --name mysql -p127.0.0.1:3306:3306 mysql:8\n"
        "The failure was identified as 'race condition' in the relay\n"
        '{"config": {"names": ["a", "b"], "limit": 5000}}\n'
        "Co-Authored-By: Bot <noreply@anthropic.com> git@github.com:o/r.git\n"
        "The token: required. Auth: OIDC. grep -rn '\\bfoo\\s+(bar)' src/ && git log -p --stat\n"
        "SELECT count(*) FROM runs WHERE id = 1234567890123;\n"
        + "\n".join(f"{n:064x}  file{n}" for n in range(2**250, 2**250 + 3)))
    redactor = Redactor([RUN_SECRET, "postgres"])
    assert redactor.text(text) == text and redactor.counts.total() == 0
    assert Checker([RUN_SECRET, "postgres"]).remains(json.dumps(text)) is None


def test_the_second_look_knows_credentials_by_itself():
    check = Checker([])
    for value in (SHAPES["github"], SHAPES["aws"], SHAPES["anthropic"], SHAPES["jwt"],
                  SHAPES["broker"], SHAPES["slack app"], SHAPES["webhook secret"],
                  SHAPES["sendgrid"], SHAPES["huggingface"], SHAPES["telegram"],
                  SHAPES["discord"], SHAPES["pem"].replace("AAAA", "A" * 40), PEM,
                  "\n".join(PEM.splitlines()[4:]), "api_key: " + "k9Xk2LmQ8vRt4",
                  'token = "' + 'Hq83nFk29sLx"',
                  '{"config": {"password": ["' + 'k9Xk2LmQ8vRt4"]}}',
                  '{"token": {"a": ["x"], "b": \n"' + 'k9Xk2LmQ8vRt4"}}',
                  '{"token": ["a"], "n": 1, "token": ["' + 'k9Xk2LmQ8vRt4"]}'):
        assert check.remains(json.dumps({"a": f"x {value}"})), value
        assert check.remains(json.dumps({"a": b64(f"x {value}")})), value
    for value in ("[redacted:jwt] https://h.invalid/a?b=c", "token = get_token2(environment)",
                  "password=[redacted:credential_value]", "token: cfg2.token_name",
                  "-----BEGIN PRIVATE KEY----- goes here"):
        assert check.remains(json.dumps({"a": value})) is None, value


def test_a_long_awkward_text_is_not_slow():
    import time

    started = time.process_time()
    for text in ("a.a+" * 25_000, "0 " * 50_000, "password" * 12_000, "eyJ" * 30_000,
                 "FI21 " * 20_000, "a@" * 50_000, "x" * 100_000, "/home/" * 15_000,
                 "token=" * 15_000, "token: '" * 12_000, "\\" * 50_000, "%41" * 30_000,
                 "&amp;" * 20_000, "name: value: " * 8_000, "-u a:b " * 14_000,
                 "https://a:" * 10_000, "abcd " * 20_000, "-----BEGIN " * 9_000,
                 "login a password " * 6_000, (b64(b"x" * 48) + "\n") * 1_500,
                 "docker login " * 8_000, "mysql -h x " * 9_000, '"password": [' * 8_000,
                 "xapp-" * 20_000, "hf_" * 33_000, "SG." * 33_000, "SG.a-" * 20_000,
                 "{'token': {" + "it's " * 20_000, '{"token": {' + "' " * 40_000,
                 "1 2 3 " * 16_000, "-" * 100_000, "+" * 100_000, "1:" + "-" * 100_000, "a:b " * 25_000,
                 '"token": ["a"], ' * 6_000, '"token": "' * 10_000, "'token': [" * 9_000,
                 "a/b:12:" * 14_000, "identified with a " * 6_000, "1:" + "Ab1" * 30_000,
                 "  password: |\n    x\n" * 4_000, "machine a login b " * 5_000):
        before = time.process_time()
        out = Redactor([RUN_SECRET]).text(text)
        Checker([RUN_SECRET]).remains(json.dumps(out))
        assert time.process_time() - before < 15, text[:20]
    assert time.process_time() - started < 120
