"""What counts as a secret, and that it is found where an agent leaves such things."""

import io
import json
import os
import time

import pytest

from miragen.migration.errors import CannotCarry
from miragen.migration.secrets import (
    LiveValues,
    SecretScan,
    is_credential_path,
    live_values,
    may_be_credential,
    refuse_live_values,
)
from tests.migration.fakes import FAKE_KEY, LIVE, address, key, private_key_start

SCAN = SecretScan(LiveValues({"X_TOKEN": (LIVE,)}))


# ── Files by name ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", [
    ".env", "sub/.env.local", ".env-prod", ".env~", "prod.env", "secrets.env", ".envrc.local",
    "auth.json", "a/.CREDENTIALS.json", ".netrc", ".git-credentials", ".npmrc", "server.pem",
    "id_rsa", "id_ed25519_work", "id_ed25519.bak", "client_secret_123.json", "kubeconfig",
    ".ssh/config", "home/.aws/credentials", ".docker/config.json", ".kube/config",
    ".config/gh/hosts.yml", ".config/gcloud/application_default_credentials.json",
    "x/.config/gcloud/legacy/a.db", ".cargo/credentials.toml", ".cargo/credentials",
    ".m2/settings.xml",
])
def test_a_name_that_says_credentials(path):
    assert is_credential_path(path)


@pytest.mark.parametrize("path", [
    ".env.example", "example.env", "keys.py", "tokens.md", "docker/config.json", "id_ed25519.pub",
    "config/gh/hosts.yml", "environment.yml", "env", "my.config/gcloud.md",
])
def test_a_name_that_says_nothing(path):
    assert not is_credential_path(path)


@pytest.mark.parametrize("name", [".env", "config.json", "HOSTS.yml", "gcloud", "credentials.toml"])
def test_a_name_that_needs_its_directory_to_tell(name):
    assert may_be_credential(name)
    assert not may_be_credential("notes.txt")


# ── Values of the environment ────────────────────────────────────────────────


@pytest.mark.parametrize("name", [
    "PROVIDER_API_KEY", "API_KEYS", "OPENAI_API_KEY_2", "PGPASSWORD", "SMTP_PASS", "GH_PAT",
    "GITHUB_TOKEN_RO", "SESSION_SECRET_B64", "SSH_PASSPHRASE", "DB_PWD", "SENTRY_DSN",
    "MIRAGEN_OTLP_AUTH", "session_cookie",
])
def test_a_variable_whose_name_says_secret(name):
    assert live_values({name: f" {LIVE}\n"}).searched == {name: (LIVE,)}


@pytest.mark.parametrize("name", [
    "HOME", "PWD", "OLDPWD", "LIBC_COMPAT", "OAUTH_TOKEN_URL", "LANGFUSE_PUBLIC_KEY",
    "SSH_AUTH_SOCK", "AWS_ACCESS_KEY_ID", "KEYBOARD",
])
def test_a_variable_that_holds_no_secret(name):
    assert live_values({name: LIVE}) == LiveValues()


def test_the_password_in_an_address_counts_whatever_the_name():
    database = address("p%40ss-word-4711", "db.example.com:5432/app", scheme="postgres")
    found = live_values({"DATABASE_URL": database,
                         "CACHE": address("0123456789abc", "cache.example.com", scheme="redis", user=""),
                         "SITE_URL": "https://example.com" + ":8443/a@b"})
    assert found.searched == {"DATABASE_URL": ("p%40ss-word-4711", "p@ss-word-4711"),
                              "CACHE": ("0123456789abc",)}
    assert found.skipped == ()


def test_the_values_in_a_list_of_headers_count():
    login, team_key = "bG9naW4" * 4, "k-" + "0123456789"
    headers = ",".join(("authorization=Basic%20" + login, "x-team=blue", "x-api-key=" + team_key))
    found = live_values({"OTEL_EXPORTER_OTLP_HEADERS": headers, "X_AUTH": f"Bearer {LIVE}"})
    assert set(found.searched["OTEL_EXPORTER_OTLP_HEADERS"]) == {
        headers, login, team_key}
    assert set(found.searched["X_AUTH"]) == {f"Bearer {LIVE}", LIVE}


def test_what_cannot_be_told_from_ordinary_text_is_named_and_not_searched_for():
    found = live_values({
        "A_PASSWORD": "postgres", "B_PASSWORD": "elevenchars", "C_PASSWORD": "local-development",
        "D_PASSWORD": "Production Environment", "E_PASSWORD": "aBcDeFgHiJkLmNoP",
        "F_URL": address("postgres", "db/x", scheme="postgres", user="postgres"),
        "G_PASSWORD": "", "H_PASSWORD": "word-word-word1"})
    assert found.skipped == ("A_PASSWORD", "B_PASSWORD", "C_PASSWORD", "D_PASSWORD", "F_URL")
    assert sorted(found.searched) == ["E_PASSWORD", "H_PASSWORD"]


def test_a_file_counts_with_what_it_holds_and_not_with_its_path(tmp_path):
    secret, big, folder = (tmp_path / name for name in ("a-secret-file-1", "a-big-file-1", "folder-1"))
    secret.write_text(f"{LIVE}\n")
    big.write_text("x1" * 40_000)
    folder.mkdir()
    os.mkfifo(tmp_path / "pipe-1")  # reading it would wait for ever
    found = live_values({"AWS_WEB_IDENTITY_TOKEN_FILE": str(secret), "CLOUD_CREDENTIALS": str(secret),
                         "BIG_KEY_FILE": str(big), "GONE_KEY_FILE": str(tmp_path / "gone"),
                         "FOLDER_KEY_FILE": str(folder), "PIPE_KEY_FILE": str(tmp_path / "pipe-1"),
                         "SSL_CERT_FILE": str(secret)})
    assert found.searched == {"AWS_WEB_IDENTITY_TOKEN_FILE": (LIVE,), "CLOUD_CREDENTIALS": (LIVE,)}
    assert found.skipped == ("BIG_KEY_FILE", "FOLDER_KEY_FILE", "GONE_KEY_FILE",
                             "PIPE_KEY_FILE")


def test_a_key_that_begins_like_a_path_is_still_a_key():
    value = "/" + "a1B2" * 90  # longer than a file name can be
    assert live_values({"X_KEY": value}).searched == {"X_KEY": (value,)}


def test_long_values_are_judged_at_once():
    started = time.monotonic()
    live_values({"X_KEY": "aa-" * 40_000 + "1", "Y_URL": "x://" + "a:" * 40_000})
    assert time.monotonic() - started < 5


# ── Content ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("content", "kind", "name"), [
    (f"x {LIVE} y", "live_value", "X_TOKEN"),
    (f"key: {FAKE_KEY}", "looks_like", "anthropic_key"),
    (private_key_start("OPENSSH "), "looks_like", "private_key_block"),
    (key("sk-", "proj-"), "looks_like", "openai_key"),
    (key("xox", "b-"), "looks_like", "slack_token"),
    *((key(*prefix), "looks_like", "github_token") for prefix in (
        ("gh", "p_"), ("gh", "o_"), ("gh", "u_"), ("gh", "s_"), ("gh", "r_"), ("github", "_pat_"))),
])
def test_a_secret_is_found_and_never_quoted(content, kind, name):
    [finding] = SCAN.content("notes.txt", content.encode())
    assert finding.model_dump() == {"where": "notes.txt", "kind": kind, "name": name}


def test_only_a_live_value_stops_an_export():
    found = SCAN.content("a", FAKE_KEY.encode())
    assert found
    refuse_live_values(found)
    found += SCAN.content("a", LIVE.encode()) + SCAN.content("b", LIVE.encode())
    with pytest.raises(CannotCarry, match=r"X_TOKEN \(in a\), X_TOKEN \(in b\)$"):
        refuse_live_values(found)


@pytest.mark.parametrize("before", [(1 << 20) - 10, (1 << 20) - 1, 1 << 20])
def test_a_secret_across_a_read_boundary_is_found_once(before):
    found = SCAN.stream("x", io.BytesIO(b" " * before + FAKE_KEY.encode() + b" " + LIVE.encode()
                                        + b" " * (3 << 20)))
    assert sorted(f.kind for f in found) == ["live_value", "looks_like"]


def test_a_private_key_without_an_end_is_found_wherever_it_starts():
    start = (private_key_start() + "\n").encode()
    for before in (0, (1 << 20) - 40_000, (1 << 20) - 5, 3 << 20):
        found = SCAN.stream("x", io.BytesIO(b" " * before + start + b"MII" * 20_000))
        assert {f.kind for f in found} == {"looks_like"}


def test_a_key_at_the_start_of_a_line_is_found_in_a_stored_conversation():
    # JSON writes the line break as a letter, right before the key.
    text = f"the key:\n{FAKE_KEY}\n"
    for encoded in (json.dumps({"content": text}), json.dumps({"content": json.dumps([text])})):
        [finding] = SCAN.content("conversation", encoded.encode())
        assert finding.name == "anthropic_key"


@pytest.mark.parametrize("value", ['quote"and\\slash-é', "line-one-1\nline-two-2"])
def test_a_value_that_json_escapes_is_found_also_in_json_inside_json(value):
    scan = SecretScan(LiveValues({"X": (value,)}))
    for plain in (True, False):
        once = json.dumps({"a": value}, ensure_ascii=plain)
        twice = json.dumps({"args": once}, ensure_ascii=plain)
        assert scan.content("x", once.encode()) and scan.content("x", twice.encode())


def test_a_long_run_of_backslashes_is_read_once():
    # "sk-": without it no pattern is tried at all.
    started = time.monotonic()
    assert SCAN.content("x", b"sk-" + b"\\" * 200_000) == []
    assert time.monotonic() - started < 5


def test_an_address_with_a_password_only_when_asked():
    text = f"pull {address('hunter2-hunter2', 'git.example.com/a.git')} main".encode()
    assert SCAN.content("x", text) == []
    [finding] = SCAN.with_addresses().content("x", text)
    assert finding.name == "url_credentials"
    assert SCAN.with_addresses().content("x", LIVE.encode())
