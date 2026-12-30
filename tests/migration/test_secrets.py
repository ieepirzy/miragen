"""What counts as a secret, and that it is found where an agent leaves such things."""

import io
import json
import os
import re
import time
from base64 import b64encode

import pytest

from miragen.migration.errors import CannotCarry
from miragen.migration.secrets import (
    LiveValues,
    SecretScan,
    is_credential_path,
    live_values,
    may_be_credential,
    refuse_live_values,
    to_look_at,
)
from tests.migration.fakes import (
    FAKE_KEY,
    LIVE,
    address,
    key,
    private_key,
    private_key_start,
    rsa_key,
    ssh_key,
)

SCAN = SecretScan(LiveValues({"X_TOKEN": (LIVE,)}))
KEYS = [f"{name}-9f8e7d6c5b4a" for name in ("alpha", "beta", "gamma")]


def is_found(environ: dict[str, str], text: str) -> bool:
    return any(found.kind == "live_value"
               for found in SecretScan(live_values(environ)).content("x", text.encode()))


def listed(environ: dict[str, str], text: str) -> list[str]:
    """The names of what is in `text` and was only next to a secret."""
    found = SecretScan(live_values(environ)).content("x", text.encode())
    refuse_live_values(found)
    return [one.name for one in found if one.kind == "beside_secret"]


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
    "MIRAGEN_OTLP_AUTH", "session_cookie", "REPUBLIC_API_KEY", "PUBLIC_CLOUD_TOKEN",
    "OPENAI_API_KEY_PROD", "API_TOKEN_V2", "STRIPE_KEY_LIVE", "HTTP_AUTHORIZATION",
    "BASIC_AUTH_VALUE", "PRIVATE_KEY_PEM", "GCP_CREDENTIALS_JSON", "CLIENT_KEY_DATA", "CREDENTIALS_JSON_B64",
])
def test_a_variable_whose_name_says_secret(name):
    assert live_values({name: f" {LIVE}\n"}).searched == {name: (LIVE,)}


@pytest.mark.parametrize("name", ["HOME", "PWD", "OLDPWD", "LIBC_COMPAT", "SSH_AUTH_SOCK", "PATH",
                                  "GIT_AUTHOR_NAME", "PASSENGERS"])
def test_a_variable_that_holds_no_secret(name):
    assert live_values({name: LIVE}) == LiveValues()


@pytest.mark.parametrize("name", [
    "OAUTH_TOKEN_URL", "LANGFUSE_PUBLIC_KEY", "PUBLIC_KEY_FILE", "AWS_ACCESS_KEY_ID", "KEYBOARD",
    "API_KEY_OF_THE_TEAM", "tokens_by_name", "SECRET_SANTA", "PASSWORD_PLAIN", "CREDENTIALS_NEW",
    "GCP_CREDS", "DBPASS", "GH_PAT_CI", "SLACK_WEBHOOK_URL", "BLOB_SIGNATURE",
])
def test_a_variable_that_may_hold_one_by_its_name_is_named(name):
    assert live_values({name: LIVE}) == LiveValues(skipped=(name,))
    assert live_values({name: ""}) == LiveValues()


def test_the_password_in_an_address_counts_whatever_the_name():
    database = address("p%40ss-word-4711", "db.example.com:5432/app", scheme="postgres")
    found = live_values({"DATABASE_URL": database,
                         "CACHE": address("0123456789abc", "cache.example.com", scheme="redis", user=""),
                         "SITE_URL": "https://example.com" + ":8443/a@b"})
    assert found.searched == {"DATABASE_URL": ("p%40ss-word-4711", "p@ss-word-4711"),
                              "CACHE": ("0123456789abc",)}
    assert found.skipped == ()


@pytest.mark.parametrize("url", [
    f"https://{KEYS[0]}@git.example.com/a.git",
    f"https://{KEYS[0]}:@git.example.com/a.git",
    *(address(nothing, "git.example.com/a.git", user=KEYS[0]) for nothing in ("x-oauth-basic", "x", "X")),
    "https://a.example.com/s " + address(KEYS[0], "b.example.com/s"),
    "https://a.example.com/s," + address(KEYS[0], "b.example.com/s"),
    json.dumps({"site": "https://a.example.com", "db": address(KEYS[0], "db"), "mail": "me@x"}),
    str({"site": "https://a.example.com", "db": address(KEYS[0], "db"), "mail": "me@x"}).replace(" ", ""),
    json.dumps([address(KEYS[0], "db")]).replace("/", "\\/"),
    json.dumps({address(KEYS[0], "db"): "main"}),
    f"https://{KEYS[0].replace('-', '%2D')}@git.example.com/a.git",
    f"https://a.example.com/hook?team=1&token={KEYS[0]}#x",
    f"https://a.example.com/?api_key={KEYS[0].replace('-', '%2D')}",
    f"https://a.example.com/blob?sig={KEYS[0]}", f"https://a.example.com/blob?X-Signature={KEYS[0]}",
])
def test_every_address_counts_with_whatever_opens_it(url):
    assert is_found({"UPSTREAM": url}, KEYS[0]) and is_found({"DB_DSN": url}, KEYS[0])
    assert not is_found({"UPSTREAM": url}, "https://a.example.com/s and git.example.com/a.git")


@pytest.mark.parametrize("url", ["ssh://git@example.com/a", "postgres://postgres@db/x",
                                 "https://user1@example.com", "https://example.com/?page=2"])
def test_an_ordinary_user_name_is_no_token(url):
    assert live_values({"UPSTREAM": url}) == LiveValues()


def test_an_at_sign_can_be_in_a_password_and_in_a_user_name():
    assert is_found({"UPSTREAM": address("p@ss-word-4711", "example.com")}, "p@ss-word-4711")
    environ = {"UPSTREAM": address(KEYS[0], "example.com", user="someone-4711@corp")}
    assert is_found(environ, KEYS[0]) and not is_found(environ, "someone-4711")


@pytest.mark.parametrize("value", [
    ",".join(KEYS), "; ".join(KEYS), "\n".join(KEYS), "\r\n".join(KEYS), " ".join(KEYS),
    json.dumps(KEYS), json.dumps({"a": KEYS[0], "b": {"c": KEYS[1:]}}),
    json.dumps(json.dumps(KEYS)), json.dumps({name: "me" for name in KEYS}),
    str({"a": KEYS[0], "b": KEYS[1], "c": KEYS[2]}),
    "\n".join(f"- {one}" for one in KEYS), "\n".join(f"team: '{one}'" for one in KEYS),
    ",".join(f"team={one}" for one in KEYS), ";".join(f"someone:{one}" for one in KEYS),
    f"X-Key: {KEYS[0]}\nX-Token: Bearer {KEYS[1]}\nCookie: session={KEYS[2]}",
    f"https://example.com,{KEYS[0]};{KEYS[1]},{KEYS[2]}",
    f"X-Secret: {KEYS[0]}\nX-Auth: someone:{KEYS[1]}\nX-Token: {KEYS[2]}",
    f"password={KEYS[0]},{KEYS[1]},{KEYS[2]}",
    f"a={KEYS[0]} b={KEYS[1]} c={KEYS[2]}",
    f"a=Bearer%20{KEYS[0]},b=ApiKey%20{KEYS[1]},c={KEYS[2]}",
    ",".join(f"user:{one}@tcp(db:3306)/x" for one in KEYS),
])
@pytest.mark.parametrize("in_a_file", [False, True])
def test_each_secret_of_a_variable_that_has_several_is_found(tmp_path, value, in_a_file):
    environ = {"SVC_KEYS": value}
    if in_a_file:
        (tmp_path / "keys").write_text(value)
        environ = {"SVC_KEYS_FILE": str(tmp_path / "keys")}
    for text in (*KEYS, value):
        assert is_found(environ, f"it is {text}.")
    assert not is_found(environ, "nothing of it")


def test_a_part_that_is_too_short_makes_the_variable_named_as_well():
    for value in (f"{KEYS[0]},short1", json.dumps([KEYS[0], "password"]), f"a={KEYS[0]},b=1",
                  json.dumps({"a": KEYS[0], "b": 5})):
        found = live_values({"X_TOKENS": value})
        assert list(found.searched) == ["X_TOKENS"] and found.skipped == ("X_TOKENS",)
    for value in (",".join(KEYS), f"Bearer {KEYS[0]}", f"{KEYS[0]}:", f"[default]\na = {KEYS[0]}",
                  f"[{KEYS[0]}]", f"{KEYS[0]}-,{KEYS[1]}", f"{KEYS[0]}==,{KEYS[1]}=", address(KEYS[0], "db.example.com")):
        assert live_values({"X_TOKENS": value}).skipped == ()


@pytest.mark.parametrize("write", [
    json.dumps, str,
    lambda fields: json.dumps({"installed": fields}),
    lambda fields: "[default]\n" + "\n".join(f"{name} = {value}" for name, value in fields.items()),
    lambda fields: ";".join(f"{name}={value}" for name, value in fields.items()),
    lambda fields: " ".join(f"{name}={value}" for name, value in fields.items()),
])
def test_what_is_harmless_next_to_a_secret_is_no_reason_to_stop(write):
    environ = {"CLOUD_CREDENTIALS": write({
        "project_id": "project-4711-x", "client-secret": KEYS[0], "auth_uri": "https://example.com/o/oauth2",
        "Pwd": KEYS[1]})}
    assert is_found(environ, KEYS[0]) and is_found(environ, KEYS[1])
    assert not is_found(environ, "project-4711-x at https://example.com/o/oauth2")
    assert live_values(environ).skipped == ()


def test_a_service_account_is_no_entry_in_the_list_of_what_was_missed():
    account = {
        "type": "service_account", "project_id": "project-4711-x", "private_key_id": "0f1e2d3c4b5a69788796",
        "private_key": private_key(bytes(range(256)) * 4), "client_email": "x@p4711.iam.example.com",
        "client_id": "123456789012345678901", "auth_uri": "https://example.com/o/oauth2/auth",
        "token_uri": "https://example.com/token", "universe_domain": "example.com",
        "auth_provider_x509_cert_url": "https://example.com/oauth2/v1/certs",
        "client_x509_cert_url": "https://example.com/robot/v1/metadata/x509/x%40p4711.iam.example.com"}
    environ = {"CLOUD_CREDENTIALS": json.dumps(account)}
    assert live_values(environ).skipped == ()
    assert is_found(environ, account.pop("private_key"))
    for name, value in account.items():
        assert listed(environ, value) == (
            ["CLOUD_CREDENTIALS: 'private_key_id'"] if name == "private_key_id" else [])


@pytest.mark.parametrize(("value", "name"), [
    (f"csrftoken={KEYS[0]}; sessionid={KEYS[1]}", "sessionid"),
    (json.dumps({"ci_token": KEYS[0], "laptop": KEYS[1]}), "laptop"),
    (json.dumps({"ci_token": KEYS[0], "laptop": {"a": [KEYS[1]]}}), "laptop"),
    (json.dumps({"ci_token": KEYS[0], "laptop": {"host": "x", "password": LIVE, "tag": KEYS[1]}}), "tag"),
    (json.dumps({"ci_token": KEYS[0], "user": {"laptop": KEYS[1]}}), "user"),
    (json.dumps({"access": KEYS[1], "refresh_token": KEYS[0]}), "access"),
    (json.dumps({"team-4711_token": KEYS[0], "laptop": f"someone:{KEYS[1]}"}), "laptop"),
    (json.dumps({"token": KEYS[0], "hook_url": f"https://example.com/T0/{KEYS[1]}"}), "hook_url"),
    (json.dumps({"token": KEYS[0], "hook_uri": f"https://example.com/T0/{KEYS[1]}"}), "hook_uri"),
    (json.dumps({"token": KEYS[0], "docs": f"https://example.com/?page={KEYS[1]}"}), "docs"),
    (json.dumps({"token": KEYS[0], "urls": ["http://localhost", f"https://example.com/{KEYS[1]}"]}), "urls"),
    (json.dumps([{"name": "CI_TOKEN", "value": KEYS[0]}, {"name": "LAPTOP", "value": KEYS[1]}]), "LAPTOP"),
    (f"token={KEYS[0]}\nhook_url=https://example.com/T0/{KEYS[1]}", "hook_url"),
    (f"consent=yes; session={KEYS[1]}; csrftoken={KEYS[0]}", "session"),
    (f"X-From: {KEYS[1]}\nCookie: session={KEYS[0]}", "X-From"),
    (f"password={KEYS[0]} laptop={KEYS[1]}", "laptop"),
    (json.dumps({"clientSecret": KEYS[0], "subscriptionId": KEYS[1]}), "subscriptionId"),
    (f"Authorization: Bearer {KEYS[0]}\nOpenAI-Organization: {KEYS[1]}", "OpenAI-Organization"),
])
def test_what_is_only_next_to_a_secret_is_listed_and_stops_nothing(value, name):
    environ = {"SVC_KEYS": value}
    assert is_found(environ, KEYS[0]) and is_found(environ, value)
    assert listed(environ, f"it is {KEYS[1]}.") == [f"SVC_KEYS: {name!r}"]


def test_a_part_with_a_slash_that_is_only_next_to_a_secret_stops_nothing_in_halves():
    environ = {"SVC_KEYS": f"token={LIVE}\nlaptop=AbCdEfGh12345/ZyXwVuTs987654"}
    for half in ("AbCdEfGh12345", "ZyXwVuTs987654"):
        assert listed(environ, half) == ["SVC_KEYS: 'laptop'"]


@pytest.mark.parametrize("docs", ["https://example.com/?pin=4711", "https://someone@example.com/a",
                                  "https://example.com/a-4711-long-path"])
def test_an_address_with_something_in_it_is_listed_as_a_whole(docs):
    for value in (json.dumps({"token": LIVE, "docs": docs}), f"token={LIVE}\ndocs={docs}/installation-guide"):
        environ = {"SVC_KEYS": value}
        assert listed(environ, f"{docs}/installation-guide") == ["SVC_KEYS: 'docs'"]
        assert live_values(environ).skipped == ()


SHORT_HOOKS = ["https://hooks.example.com/catch/1234567/ab3de7k/", "https://eoab3de7kfg12x9.example.com",
               "http://localhost.example.com/ab3de7k", "http://127.0.0.1.example.com/ab3de7k",
               "http://127.example.com/ab3de7k", "https://my-app.example.com/webhooks/github"]


@pytest.mark.parametrize("hook", SHORT_HOOKS)
@pytest.mark.parametrize("environ", [
    lambda hook: {"HOOK_SECRETS": json.dumps({"signing_secret": LIVE, "webhook_url": hook})},
    lambda hook: {"HOOK_SECRETS": json.dumps({"signing_secret": LIVE, "webhook_urls": [hook, "http://localhost"]})},
    lambda hook: {"HOOK_SECRETS": json.dumps({"webhook_url": hook, "a": LIVE})},
    lambda hook: {"HOOK_SECRETS": f"signing_secret={LIVE}\nwebhook_url={hook}"},
    lambda hook: {"HOOK_SECRETS": json.dumps({"signing_secret": LIVE, "webhook": {"url": hook, "token": KEYS[0]}})},
    lambda hook: {"SETTINGS": json.dumps({"a": {"webhook_url": hook}})},
    lambda hook: {"SETTINGS": f"a=b;webhook_url={hook}"},
])
def test_the_address_of_a_webhook_with_nothing_long_in_it_is_listed(hook, environ):
    [name] = listed(environ(hook), f"see {hook} there")
    assert name in ("HOOK_SECRETS: 'webhook_url'", "HOOK_SECRETS: 'webhook_urls'", "HOOK_SECRETS: 'url'",
                    "SETTINGS: 'webhook_url'")


def test_the_address_of_a_webhook_is_listed_without_its_last_slash_and_inside_another_address():
    environ = {"SETTINGS": json.dumps({"webhook_url": SHORT_HOOKS[0]})}
    assert listed(environ, SHORT_HOOKS[0].rstrip("/")) == ["SETTINGS: 'webhook_url'"]
    environ = {"SETTINGS": f"https://example.com/register?webhook_url={SHORT_HOOKS[1]}"}
    assert listed(environ, SHORT_HOOKS[1]) == ["SETTINGS"]


@pytest.mark.parametrize("hook", [
    "http://localhost", "http://localhost:3000/hook?source=dev", "HTTP://LocalHost/a#b", "http://[::1]:80/hook",
    "http://127.0.0.1:3000/webhooks/github-events-v2", "https://127.1.2.3/hook/", "https://[::1]",
])
def test_the_address_of_a_webhook_on_this_machine_is_not_worth_a_look(hook):
    for environ in ({"HOOK_SECRETS": json.dumps({"signing_secret": LIVE, "webhook_url": hook})},
                    {"HOOK_SECRETS": f"signing_secret={LIVE}\nwebhook_url={hook}"},
                    {"SETTINGS": json.dumps({"webhook_url": hook})}):
        assert listed(environ, f"see {hook} there") == [] and live_values(environ).skipped == ()


@pytest.mark.parametrize("hook", [*SHORT_HOOKS, "http://localhost/hook?source=dev", "http://localhost/github-events-v2"])
def test_the_address_of_a_webhook_that_stops_nothing_does_not_speak_for_the_others(hook):
    # Only next to something whose name says secret, another part may be anything.
    assert is_found({"HOOK_SECRETS": json.dumps({"webhook_url": hook, "a": KEYS[0]})}, KEYS[0])


@pytest.mark.parametrize("hook", [
    f"http://localhost@hooks.example.com/{KEYS[0]}",
    address("3000", f"hooks.example.com/{KEYS[0]}", scheme="http", user="localhost"),
    f"http://localhost|https://hooks.example.com/{KEYS[0]}", f"http://localhost.example.com/{KEYS[0]}",
    f"http://localhost:x/{KEYS[0]}", f"http://localhost/a,{KEYS[0]}",
])
def test_what_only_begins_like_an_address_on_this_machine_stops(hook):
    for environ in ({"HOOK_SECRETS": json.dumps({"signing_secret": LIVE, "webhook_url": hook})},
                    {"SETTINGS": json.dumps({"webhook_url": hook})}):
        assert is_found(environ, hook)


@pytest.mark.parametrize("rest", ["api?session={}", "api/{}", "api#{}", "{}/api", "?a=b&c={}"])
def test_a_key_in_an_address_on_this_machine_is_listed_when_its_name_is_no_webhooks(rest):
    address_ = "http://localhost:8080/" + rest.format(KEYS[0])
    environ = {"SVC_KEYS": json.dumps({"token": LIVE, "endpoint": address_, "home": "http://localhost:8080/api"})}
    assert listed(environ, f"see {address_} there") == ["SVC_KEYS: 'endpoint'"]
    assert listed(environ, KEYS[0]) == ["SVC_KEYS: 'endpoint'"]
    assert listed(environ, "see http://localhost:8080/api there") == []


def test_a_token_in_an_address_on_this_machine_still_counts():
    environ = {"SETTINGS": json.dumps({"webhook_url": f"http://localhost:3000/hook?token={KEYS[0]}"})}
    assert is_found(environ, KEYS[0])


def test_the_address_of_a_webhook_at_home_makes_no_secret_of_it_and_nothing_else_of_the_rest():
    environ = {"SVC_KEYS": json.dumps({"webhook_url": "http://localhost:3000/hook", "laptop": KEYS[0]})}
    assert is_found(environ, KEYS[0])


def test_a_text_that_is_a_secret_and_also_next_to_one_is_a_secret():
    environ = {"SVC_KEYS": json.dumps({"token": KEYS[0], "copy": KEYS[0]})}
    assert is_found(environ, KEYS[0]) and live_values(environ).beside == {}


@pytest.mark.parametrize("value", [
    {"redirect_uris": ["http://localhost", "http://localhost:3000/hook"], "redirect_uri": "http://localhost"},
    {"projectId": "project-4711-x", "clientId": "0f1e2d3c-4b5a-6978", "hosts": "https://example.com/a/b"},
    {"client_id": ["0f1e2d3c-4b5a-6978"], "webhook_url": "http://localhost:3000/hook"},
])
def test_what_is_harmless_is_not_even_listed(value):
    environ = {"SVC_KEYS": json.dumps({"clientSecret": LIVE} | value)}
    assert listed(environ, "http://localhost:3000/hook https://example.com/a/b 0f1e2d3c-4b5a-6978 project-4711-x") == []
    assert live_values(environ).skipped == ()


@pytest.mark.parametrize("name", ["webhook", "webhook_url", "webhookUri", "WEBHOOK_URLS", "signature", "sig",
                                  "clientSecret", "dbPass", "passWord", "x-api-key", "accessToken", "password"])
def test_a_name_inside_a_value_that_says_secret(name):
    secret = f"https://example.com/T0/{KEYS[0]}"
    for environ in ({"SVC_KEYS": json.dumps({"token": LIVE, name: secret})},
                    {"SETTINGS": json.dumps({"a": {name: secret}})}):
        assert is_found(environ, secret)


@pytest.mark.parametrize(("value", "left_out"), [
    (json.dumps({"token": KEYS[0], "db_url": address(KEYS[1], "db/app")}).replace("/", "\\/"), ""),
    (f"consent=1; sessiontoken={KEYS[0]}; csrftoken={KEYS[1]}", ": 'consent'"),
    (f"Authorization: Bearer {KEYS[0]}\nX-Key: {KEYS[1]}\nContent-Type: application/json", ""),
    (f"password={KEYS[0]} token={KEYS[1]} region=eu-central-1 base_url=https://example.com/v1", ""),
    (json.dumps({"api_key": KEYS[0], "secret": KEYS[1], "pin": 1234, "b": "x"}), ": 'b', 'pin'"),
    (json.dumps({"api_key": KEYS[0], "secret": KEYS[1], "password": "postgres"}), ": 'password'"),
    (json.dumps({"api_key": KEYS[0], "secret": KEYS[1], "tok-9f8e7d_key": "postgres"}), ""),
    (json.dumps({"api_key": KEYS[0], "name": json.dumps({"password": KEYS[1]}), "type": address(LIVE, "x")}), ""),
])
def test_each_secret_with_a_name_is_found_and_what_is_left_out_is_named(value, left_out):
    environ = {"SVC_KEYS": value}
    assert is_found(environ, KEYS[0]) and is_found(environ, KEYS[1])
    assert not is_found(environ, "application/json in eu-central-1 at https://example.com/v1")
    assert live_values(environ).skipped == ((f"SVC_KEYS{left_out}",) if left_out or "postgres" in value else ())


@pytest.mark.parametrize("value", [
    "|".join(KEYS), ":".join(KEYS), "&".join(f"{name}={one}" for name, one in zip("abc", KEYS, strict=True)),
    f"call({KEYS[0]})({KEYS[1]})", f"svc/{KEYS[0]}", f"https://example.com/services/T0/{KEYS[0]}",
    f"{KEYS[0]}:{KEYS[1]}", f"{KEYS[0]}\\{KEYS[1]}", json.dumps({"token": LIVE, KEYS[0]: "me"}),
    json.dumps({"token": LIVE, KEYS[0]: KEYS[1]}),
    json.dumps({"token": LIVE, "webhook_uri": f"https://example.com/T0/{KEYS[0]}"}),
    *(f"https://example.com{mark}{KEYS[0]}" for mark in "|&"), "bob|aB3$kL9!mN2#", "aB3$kL9!mN2#&x:y",
])
def test_keys_that_are_written_in_a_way_nobody_thought_of_are_at_least_named(value):
    [skipped] = live_values({"SVC_KEYS": value}).skipped
    assert skipped in ("SVC_KEYS", "SVC_KEYS: 'webhook_uri'")


def test_a_part_whose_name_cannot_be_shown_has_the_name_of_what_it_is_in():
    value = {"token": LIVE, "laptop": {"token": KEYS[1], "team-4711": KEYS[0]}}
    assert listed({"SVC_KEYS": json.dumps(value)}, KEYS[0]) == ["SVC_KEYS: 'laptop'"]
    value = {"token": LIVE, "laptop": {"team-4711_token": "short"}}
    assert live_values({"SVC_KEYS": json.dumps(value)}).skipped == ("SVC_KEYS: 'laptop'",)


KUBECONFIG = f"""\
apiVersion: v1
clusters:
- cluster:
    certificate-authority-data: {b64encode(b"certificate-1" * 9).decode()}
    server: https://k8s-4711-a.example.com:6443
  name: cluster-4711-a
contexts:
- context:
    cluster: cluster-4711-a
    user: admin-4711-abc
  name: admin-4711-abc@cluster-4711-a
current-context: admin-4711-abc@cluster-4711-a
kind: Config
users:
- name: admin-4711-abc
  user:
    client-certificate-data: {b64encode(b"certificate-2" * 9).decode()}
    client-key-data: {b64encode(private_key(bytes(range(256))).encode()).decode()}
"""


@pytest.mark.parametrize("name", ["KUBE_CONFIG", "KUBE_CREDENTIALS"])
def test_the_key_in_a_kubeconfig_stops_an_export_and_nothing_else_in_it_does(name):
    environ = {name: KUBECONFIG}
    lines = dict(line.strip(" -").split(": ", 1) for line in KUBECONFIG.splitlines() if ": " in line)
    assert is_found(environ, lines.pop("client-key-data"))
    listed(environ, "\n".join(lines.values()))  # would raise


@pytest.mark.parametrize("netrc", [
    f"machine git.example.com login someone password {KEYS[0]}\n", f"default login someone password {KEYS[0]}",
    f"# mine\n\n  machine git.example.com\n\tlogin someone\n\n\tpassword {KEYS[0]}\n",
])
def test_the_password_in_a_netrc_stops_an_export(netrc):
    assert is_found({"NETRC": netrc}, KEYS[0]) and is_found({"NETRC_SECRET": netrc}, KEYS[0])


def test_prose_is_no_netrc():
    prose = "Rules:\nmachine build-server-01 is ours. The password policy-2026-v3 says so.\nmachine\n\nlogin first"
    assert live_values({"PROMPT": prose}) == live_values({})


def test_many_blank_lines_take_no_time():
    environ = {"PROMPT": "a" + "\n" * 125_000 + "machine" + "\n" * 125_000 + "b"}
    began = time.process_time()
    live_values(environ)
    assert time.process_time() - began < 10  # it was 44 s for one of the two


def test_what_a_netrc_and_a_file_of_profiles_have_besides_their_keys_is_listed():
    for netrc in (f"machine git-4711.example.com login someone-4711 password {KEYS[0]}\n",
                  f"machine git-4711.example.com\n  login someone-4711\n  password {KEYS[0]}\n"):
        environ = {"GIT_CREDENTIALS": netrc}
        assert is_found(environ, KEYS[0])
        assert listed(environ, "git-4711.example.com") == ["GIT_CREDENTIALS: 'machine'"]
        assert listed(environ, "someone-4711") == ["GIT_CREDENTIALS: 'login'"]
        assert is_found({"NETRC": netrc}, KEYS[0])
    environ = {"CLOUD_CREDENTIALS": f"# made on 2024-05-16 by ops-4711-team\n[prod-account-01]\n"
                                    f"secret_access_key = {KEYS[0]}\n# old_access_key = {KEYS[1]}\n"}
    assert is_found(environ, KEYS[0]) and is_found(environ, KEYS[1])
    assert listed(environ, "ops-4711-team") == ["CLOUD_CREDENTIALS: 'comment'"]
    assert listed(environ, "prod-account-01") == ["CLOUD_CREDENTIALS: 'section'"]
    assert is_found({"CLOUD_CREDENTIALS": f"[{KEYS[0]}]\n# {KEYS[1]}"}, KEYS[1])


@pytest.mark.parametrize("value", [
    f"production-laptop={KEYS[0]},staging={KEYS[1]}", f"team-4711_token={KEYS[0]} b={KEYS[1]}",
    f"private_key={KEYS[0]}\nauth_provider_x509_cert_url=https://example.com/certs",
    f"Cookie: remember-the-team={KEYS[0]}; team-4711_token={KEYS[1]}",
    json.dumps({"team-4711_token": KEYS[0]}), json.dumps({"team-4711_token": KEYS[0], "laptop": KEYS[1]}),
    address(KEYS[0], "db/app?sslmode=require&connect_timeout=10", scheme="postgres"),
])
def test_a_long_name_in_a_list_is_not_taken_for_a_key(value):
    assert live_values({"SVC_KEYS": value}).skipped == ()


def test_an_address_that_is_the_secret_counts_as_a_whole():
    hook = "https://example.com/hooks/a4711"
    assert is_found({"SVC_KEYS": json.dumps({"api_key": KEYS[0], "hook_token": hook})}, hook)


def test_a_key_with_a_slash_in_it_may_be_one_or_two():
    one = "wJalrXUtnFE4/K7MDENG4/bPxRfiCY4KLMNOPQRS"
    assert live_values({"X_KEY": one}) == LiveValues({"X_KEY": ("bPxRfiCY4KLMNOPQRS", "wJalrXUtnFE4", one)})
    assert live_values({"X_KEY": "projects/team-4711-abc/x"}).skipped == ("X_KEY",)


@pytest.mark.parametrize(("name", "value"), [
    ("STORAGE_CONNECTION", f"Protocol=https;AccountName=one4711;AccountKey={KEYS[0]};Suffix=example.com"),
    ("MCP_SERVERS", json.dumps({"a": {"url": "https://example.com/mcp-4711-ab",
                                      "headers": {"Authorization": f"Bearer {KEYS[0]}", "X-From": "agent-4711-ab"}},
                                "b": {"headers": {"X-From": "agent-4711-ab"}}})),
    ("MCP_SERVERS", json.dumps(json.dumps([{"env": {"API_KEY": KEYS[0]}}]))),
    ("EXTRA_ENV", json.dumps([{"name": "REGION", "value": "agent-4711-ab"}, {"name": "X_API_KEY", "value": KEYS[0]}])),
    ("REGISTRIES", json.dumps({"auths": {"registry-4711.example.com": {"auth": KEYS[0]}}})),
    ("LEGACY_DB", f"Server=db1.example.com;Uid=app-4711-reader;Pwd={KEYS[0]};"),
    ("PG_CONNINFO", f"host=db1.example.com user=app-4711-reader password={KEYS[0]} dbname=x"),
])
def test_a_variable_with_an_ordinary_name_whose_value_names_a_secret(name, value):
    environ = {name: value}
    assert is_found(environ, KEYS[0]) and live_values(environ).skipped == ()
    assert not is_found(environ, "agent-4711-ab, app-4711-reader and registry-4711.example.com")
    assert live_values({name: value.replace(KEYS[0], "changeme")}).skipped


def test_no_name_in_the_answer_could_be_a_key():
    for value in ({KEYS[0]: "me"}, {"token": LIVE, KEYS[0]: "x"}, {"token": LIVE, "a": {KEYS[0]: "x"}}):
        for environ in ({"SVC_KEYS": json.dumps(value)}, {"SVC": json.dumps({"tokens": value})}):
            assert KEYS[0] not in repr(live_values(environ))
    for name in ("tok-9f8e7d", "aBcDeFgHiJkLmNoP"):
        for value in ("short", KEYS[1]):
            environ = {"SVC_KEYS": json.dumps({name: value, "token": LIVE})}
            found = live_values(environ)
            assert name not in f"{found.skipped} {list(found.beside)}" and "SVC_KEYS" in f"{found.skipped} {list(found.beside)}"


def test_names_with_more_below_them_are_not_searched_for():
    environ = {"SVC_TOKENS": json.dumps({"gateway-4711-a": {"api_key": KEYS[0]}})}
    assert is_found(environ, KEYS[0]) and not is_found(environ, "gateway-4711-a")
    assert live_values(environ).skipped == ("SVC_TOKENS",)


@pytest.mark.parametrize("make", [rsa_key, ssh_key])
@pytest.mark.parametrize("held", [
    str, lambda pem: pem.replace("\n", "\\n"), lambda pem: pem.replace("\n", " "),
    lambda pem: json.dumps({"type": "x", "private_key": pem}), lambda pem: f"note\n{pem}",
    lambda pem: re.sub(r"(?<=[^-])\n(?=[^-])", "", pem),
])
def test_a_private_key_is_found_however_its_lines_stand(make, held):
    pem, public = make()
    environ = {"DEPLOY_KEY": held(pem)}
    lines = pem.split("\n")[1:-2]
    for text in (pem, pem.replace("\n", "\r\n"), pem.replace("\n", "\n    "), pem.replace("\n", " "),
                 json.dumps(pem), "\n".join(lines), "".join(lines), lines[len(lines) // 2]):
        assert is_found(environ, text)
    assert not is_found(environ, public)
    assert not is_found(environ, make()[0])
    assert live_values(environ).skipped == (("DEPLOY_KEY",) if "note" in environ["DEPLOY_KEY"] else ())


def test_a_private_key_with_lines_of_another_length_is_found_too():
    pem = private_key(bytes(range(256)), width=48)
    lines = pem.split("\n")[1:-2]
    assert all(is_found({"DEPLOY_KEY": pem}, line) for line in lines[:-1])


def test_a_short_private_key_counts_and_a_certificate_does_not():
    pem = private_key(b"\1\2\3\4" * 12)
    certificate = private_key(b"\5\6\7\x08" * 200).replace("PRIVATE KEY", "CERTIFICATE")
    environ = {"TLS_KEY": certificate + pem}
    assert is_found(environ, pem.split("\n")[1]) and not is_found(environ, certificate)
    assert live_values(environ).skipped == ("TLS_KEY",)
    assert live_values({"TLS_KEY": pem}).skipped == ()
    assert live_values({"TLS_KEY": private_key(b"short")}).skipped == ("TLS_KEY",)


def test_a_key_of_ssh_that_is_cut_off_is_judged_too():
    pem, _ = ssh_key()
    for size in range(40, 200, 7):
        live_values({"DEPLOY_KEY": pem[:size]})


def test_a_value_that_is_no_text_is_found():
    value = os.fsdecode(b"\xff-9f8e7d6c5b4a-\xfe")
    scan = SecretScan(live_values({"X_KEY": value}))
    assert scan.content("x", b"it is " + os.fsencode(value))
    assert scan.without_live_values(value) == "<X_KEY>"


def test_the_values_are_in_no_log():
    found = live_values({"X_KEY": LIVE, "Y_KEY": "short", "Z": json.dumps({"tokens": {"a": KEYS[0], "token": KEYS[1]}})})
    assert found.beside
    assert not any(text in repr(found) for text in (LIVE, *KEYS)) and "Y_KEY" in repr(found)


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
    for value in ("aa-" * 40_000 + "1", "x://" + "a:" * 40_000, "a: " * 40_000, "?a=b" * 30_000,
                  "[" * 100_000, "-----BEGIN A-----" * 7_000, "a" * 60_000 + " " * 60_000 + "=",
                  "a=b " * 30_000, "://@" * 30_000, '"' * 120_000):
        live_values({"X_KEY": value, "Y_URL": value})
    assert time.monotonic() - started < 15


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
    with pytest.raises(CannotCarry, match=r"X_TOKEN \(in 'a'\), X_TOKEN \(in 'b'\)$"):
        refuse_live_values(found)


def test_the_answer_says_what_to_do_with_what_was_next_to_a_secret():
    scan = SecretScan(LiveValues(beside={"X_KEYS: 'laptop'": (LIVE,)}))
    found = scan.content(f"{LIVE}.txt", LIVE.encode()) + scan.content("b", FAKE_KEY.encode())
    refuse_live_values(found)
    assert to_look_at(found) == (
        "these values stand next to a credential in the agent's environment, and they travel: "
        "X_KEYS: 'laptop' (in \"<X_KEYS: 'laptop'>.txt\"). Look whether they are secrets too, and "
        "change those that are")
    assert to_look_at(SCAN.content("a", f"{LIVE} {FAKE_KEY}".encode())) == ""


def test_the_refusal_has_no_secret_and_no_control_characters_and_an_end():
    found = [finding for number in range(30)
             for finding in SCAN.content(f"{number:02}-{LIVE}\x1b[31m.txt", LIVE.encode())]
    with pytest.raises(CannotCarry) as refused:
        refuse_live_values(found)
    message = str(refused.value)
    assert LIVE not in message and message.isascii() and message.isprintable()
    assert "X_TOKEN (in '00-<X_TOKEN>\\x1b[31m.txt')" in message
    assert message.endswith(" and 10 more") and "'20-" not in message


def test_of_a_secret_that_is_part_of_another_nothing_is_left():
    scan = SecretScan(LiveValues({"A_KEY": (LIVE,), "B_KEYS": (LIVE + "," + KEYS[0], KEYS[0])}))
    assert scan.without_live_values(f"x{LIVE},{KEYS[0]}y{LIVE}") == "x<B_KEYS>y<A_KEY>"


@pytest.mark.parametrize("before", [(1 << 20) - 10, (1 << 20) - 1, 1 << 20])
def test_a_secret_across_a_read_boundary_is_found_once(before):
    found = SCAN.stream("x", io.BytesIO(b" " * before + FAKE_KEY.encode() + b" " + LIVE.encode()
                                        + b" " * (3 << 20)))
    assert sorted(f.kind for f in found) == ["live_value", "looks_like"]


@pytest.mark.parametrize("before", [1, 16_385, 20_000, 39_999, 40_001])
def test_a_value_longer_than_most_is_found_across_a_boundary(before):
    value = "Z9y8" * 10_000
    scan = SecretScan(LiveValues({"X_KEY": (value,)}))
    assert scan.stream("x", io.BytesIO(b" " * ((1 << 20) - before) + value.encode() + b" " * 100))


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
