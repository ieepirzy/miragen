"""An agent's environment, `mirarun.io/v1alpha2` (MiraRun ADR-066): validation,
canonical form and hash.

**Nothing calls this yet.** It is the first slice: `variables`, and the one
network level `closed`. A field or a level that is not built is refused.

This is not a newer launch file. `miragen.edf` (v1alpha1) stays what a launch
and a resolve take, and refuses this version; its models, defaults and hashes
are not touched. This module therefore has its own models and its own resolver
version.

Canonical form: every optional field that is absent is left out, and the
network level is always written. A field added later so never changes the hash
of a stored document. (v1alpha1 writes its defaults out, which is why it can't
grow.) An empty `variables` is the same as none.

Values are not secret, and what looks like a credential is refused. No error
repeats a value. MiraRun makes the same checks when a document is saved
(`mirarun.domain.edf_v1alpha2`); the vectors in
tests/contracts/edf-v1alpha2-vectors.json are the same file in both
repositories.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from miragen.edf import EDFMetadata, EDFValidationError, canonical_json, canonical_sha256

API_VERSION = "mirarun.io/v1alpha2"

# Its own, apart from miragen.edf.RESOLVER_VERSION: bump on any change to what
# this module accepts or how it canonicalizes.
RESOLVER_VERSION = "v1alpha2/1"

MAX_VARIABLES = 64
MAX_VALUE_BYTES = 4 * 1024
# All variables as shell_line writes them. Claude Code puts them and the agent's
# command into one argument, and Linux takes 128 KiB there.
MAX_TOTAL_BYTES = 32 * 1024

# Names a variable may not have. Not the main protection (variables reach only
# the setup script and the agent's own shell commands), a second one: those
# commands use the platform's git credential, proxy and certificates.
# Names that start with "_" are refused by _NAME already.
REFUSED_NAME_PATTERN = (
    # the platform's own
    r"^(?:(?:ENVIRONMENT_|MIRAGEN_|MIRARUN_|MIRADESIGN_|ENGINEER_|AGENT_|KUBERNETES_|OTEL_"
    # harnesses and models
    r"|CLAUDE|ANTHROPIC_|OPENAI_|CODEX_|XAI_|GROK_|KIMI_|MCP_|DISABLE_"
    # TLS, loader and libraries
    r"|SSL_|CURL_|NODE_TLS_|LD_|DYLD_|GLIBC_|GCONV_|MALLOC_|OPENSSL_"
    # shells and interpreters
    r"|BASH|PYTHON|PERL5|RUBY"
    # git and GitHub, and where they look for settings
    r"|GIT_|GH_|GITHUB_|SSH_|XDG_).*"
    r"|.*_PROXY"
    # whose certificates are trusted, and the file TLS keys are written to
    r"|.*_(?:CA_BUNDLE|CA_CERTS?|CA_FILE|CAFILE|CAINFO)|NPM_CONFIG_CA|PIP_CERT|DENO_CERT"
    r"|(?:.*_)?CACERTS?|.*_(?:CA_PATH|CAPATH|CA_DIR)|DENO_TLS_.*"
    r"|GNUTLS_.*|P11_.*|SSLKEYLOGFILE"
    # a certificate or integrity check turned off, for any tool
    r"|.*(?:INSECURE|TRUSTED_HOST|REJECT_UNAUTHORIZED|STRICT_SSL|SKIP_(?:SSL_|TLS_)?VERIFY|NO_VERIFY"
    r"|(?:SSL|TLS|HTTPS|CERT|CERTIFICATE)_?VERIF(?:Y|ICATION)"
    r"|VERIFY_?(?:SSL|TLS|HTTPS|CERT|PEER|HOST)).*"
    r"|POETRY_CERTIFICATES_.*|GOFLAGS|GOENV|GOSUMDB|GONOSUMDB|GONOSUMCHECK"
    # a settings file that can turn the check off, or holds logins
    r"|WGETRC|SYSTEM_WGETRC|NETRC|GNUPGHOME|PIP_CONFIG_FILE|UV_CONFIG_FILE|YARN_RC_FILENAME"
    r"|BUNDLE_CONFIG|CONDARC|HGRCPATH"
    r"|NPM_CONFIG_(?:USERCONFIG|GLOBALCONFIG|NODE_OPTIONS|SCRIPT_SHELL|GIT)"
    # how glibc finds hosts and its own files
    r"|HOSTALIASES|LOCALDOMAIN|RES_OPTIONS|RESOLV_HOST_CONF|NIS_PATH"
    r"|LOCPATH|NLSPATH|GETCONF_DIR|TZDIR"
    r"|VIRTUAL_ENV|NODE_OPTIONS|NODE_PATH"
    r"|PATH|HOME|USER|SHELL|PWD|TMPDIR|IFS|ENV|SHELLOPTS|PS4|PROMPT_COMMAND"
    # bash: read-only (an error before every command), or it replaces the value
    r"|UID|EUID|PPID|DIRSTACK|EPOCHREALTIME|EPOCHSECONDS|FUNCNAME|GROUPS|HISTCMD|LINENO"
    r"|OLDPWD|OPTARG|OPTERR|OPTIND|PIPESTATUS|RANDOM|SRANDOM|SECONDS|SHLVL"
    # bash: changes how every command runs
    r"|CDPATH|EXECIGNORE|FUNCNEST|GLOBIGNORE|GLOBSORT|INPUTRC|POSIXLY_CORRECT|TMOUT"
    r"|JAVA_TOOL_OPTIONS|JDK_JAVA_OPTIONS"
    # code that an interpreter loads at start, like NODE_OPTIONS
    r"|BUN_OPTIONS|NODE_REPL_EXTERNAL_MODULE|PHPRC|PHP_INI_SCAN_DIR|LUA_INIT.*|DOTNET_STARTUP_HOOKS"
    # programs that git and gh start, with the platform's credential at hand,
    # and what those start
    r"|PAGER|MANPAGER|EDITOR|VISUAL|BROWSER|LV|LESS|LESSOPEN|LESSCLOSE|LESSKEY.*)$"
)
# Allowed on purpose: where packages come from (PIP_INDEX_URL, UV_INDEX_URL,
# NPM_CONFIG_REGISTRY, GOPROXY). Another source is a real need, and the network
# level is what limits it.
# Also allowed: GOPRIVATE, which skips Go's checksum database, but only for the
# modules it names, and private ones need it; MAVEN_OPTS, GRADLE_OPTS and
# JAVA_OPTS, which set memory (a flag in them can still turn a check off); LANG
# and LC_*.
# The same check the spoke has for a pod's variables.
CREDENTIAL_NAME_PATTERN = r"(TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY|CREDENTIAL)"

_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_REFUSED_NAME = re.compile(REFUSED_NAME_PATTERN)
_CREDENTIAL_NAME = re.compile(CREDENTIAL_NAME_PATTERN)
_SHOWN = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,31}")

# Credential shapes: a copy of mirarun.redaction's, so that a document the hub
# saved is not refused here for its shape. miragen.observability's list is for
# log lines: it knows fewer kinds, and takes "token <any word>" for one. The
# vectors hold a checksum of the patterns, so a change on one side alone fails.
_SHAPES: tuple[tuple[str, re.Pattern[str], int | str], ...] = (
    (
        "private_key_block",
        re.compile(
            # To its END line, or to the end of the text when the text was
            # cut before it: a header alone would leave the body readable.
            # Any case, spaces inside the dashes, typographic dashes, PGP's
            # "KEY BLOCK". The lookbehinds start a dash run only at its first
            # dash: without them a long row of dashes was tried again from
            # each one (quadratic; 3.5 s on 16,000 dashes).
            r"(?<![-\u2013\u2014])[-\u2013\u2014]{2,}\s*BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?"
            r"\s*[-\u2013\u2014]{2,}"
            r"(?:.*?(?<![-\u2013\u2014])[-\u2013\u2014]{2,}\s*END [A-Z ]*PRIVATE KEY(?: BLOCK)?"
            r"\s*[-\u2013\u2014]{2,}|.*\Z)",
            re.DOTALL | re.IGNORECASE,
        ),
        0,
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), 0),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}"), 0),
    ("stripe_live_key", re.compile(r"\b(?:sk|rk|pk)_live_[A-Za-z0-9]{10,}"), 0),
    ("stripe_test_key", re.compile(r"\b(?:sk|rk|pk)_test_[A-Za-z0-9]{10,}"), 0),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"), 0),
    ("gitlab_token", re.compile(r"\bgl(?:pat|rt)-[A-Za-z0-9_-]{20,}"), 0),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}"), 0),
    ("hugging_face_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}"), 0),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{30,}"), 0),
    ("sendgrid_key", re.compile(r"\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}"), 0),
    (
        "slack_webhook",
        re.compile(r"https://hooks\.slack\.com/services/T[A-Za-z0-9]+/B[A-Za-z0-9]+/[A-Za-z0-9]+"),
        0,
    ),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), 0),
    (
        "jwt",
        # Looks once, from where a run of token characters starts, whether
        # three parts follow, and only then for the "eyJ" in the first part
        # (which may come after a dash, "session-eyJ..."). Trying each "eyJ"
        # on its own read the rest of the run every time (quadratic).
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"(?=[A-Za-z0-9_-]+\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
            r"[A-Za-z0-9_-]*?\b"
            r"(?P<secret>eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
        ),
        "secret",
    ),
    # MiraRun's own: a GitHub broker credential (domain/github_broker.py)
    # and a spoke token (domain/workloads.py), each 43 URL-safe characters.
    ("mirarun_broker_credential", re.compile(r"\bmrbk_[A-Za-z0-9_-]{43}"), 0),
    ("mirarun_spoke_token", re.compile(r"\bmrsp_[A-Za-z0-9_-]{43}"), 0),
    # user:password in a URL, or a password alone ("redis://:secret@host"); the
    # scheme and host stay readable.
    (
        "url_credentials",
        # The lookbehind starts a scheme only where one can start: without
        # it, text like "a.a.a." retried the scan at every position
        # (quadratic; 26 s on 200,000 characters).
        re.compile(
            r"(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://(?P<secret>[^\s/:@\[\]]*:[^\s/@\[\]]+)@"
        ),
        "secret",
    ),
    (
        "bearer_header",
        re.compile(
            r"(?i:authorization)\s*:\s*(?i:bearer|basic|token)\s+(?P<secret>[^\s\[\]]{8,})"
        ),
        "secret",
    ),
    (
        "bearer_token",
        re.compile(r"(?i:\bbearer)\s+(?P<secret>[A-Za-z0-9._~+/-]{20,}=*)"),
        "secret",
    ),
)


def _holds_credential(text: str) -> bool:
    # Without format characters (zero-width spaces, direction marks), which
    # could split a credential so that no shape matches.
    visible = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return any(pattern.search(visible) for _, pattern, _ in _SHAPES)


def _shown(key: Any) -> str:
    """A key as a message may repeat it. Anything can be typed where a name
    belongs, a credential too, and an answer never repeats one. The known
    shapes are not all there are, so a long key is not repeated either."""
    if isinstance(key, str) and _SHOWN.fullmatch(key) and not _holds_credential(key):
        return key
    return "<name>"


def _name_problem(name: Any) -> str | None:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return "a name is A-Z, 0-9 and _, starts with a letter and has at most 64 characters"
    if _REFUSED_NAME.fullmatch(name):
        return "this name is reserved for the platform or changes how its tools behave"
    if _CREDENTIAL_NAME.search(name) or _holds_credential(name):
        return "looks like a credential; an environment's variables are not secret"
    return None


def _value_problem(value: Any) -> str | None:
    if not isinstance(value, str):
        return "the value must be a string"
    if any(unicodedata.category(char) == "Cs" for char in value):
        return "the value is not valid Unicode text"
    if any(unicodedata.category(char) == "Cc" and char not in "\t\n" for char in value):
        return "the value has a control character other than tab and newline"
    if len(value.encode("utf-8")) > MAX_VALUE_BYTES:
        return f"the value is larger than {MAX_VALUE_BYTES} bytes"
    if _holds_credential(value):
        return "the value looks like a credential; an environment's variables are not secret"
    return None


def shell_line(name: str, value: str) -> str:
    """The line that sets a variable in a shell. Inside single quotes the shell
    takes everything as it is, newlines too; a ' takes four characters."""
    return f"export {name}='" + value.replace("'", "'\\''") + "'\n"


def _variable_problems(variables: dict[Any, Any]) -> list[tuple[str, str]]:
    """(name as shown, why) for each variable that is refused; "" for the
    whole set. Never a value."""
    if len(variables) > MAX_VARIABLES:
        return [("", f"more than {MAX_VARIABLES} variables")]
    problems = [
        (_shown(name), problem)
        for name, value in variables.items()
        if (problem := _name_problem(name) or _value_problem(value)) is not None
    ]
    if not problems:
        size = sum(len(shell_line(*variable).encode("utf-8")) for variable in variables.items())
        if size > MAX_TOTAL_BYTES:
            problems.append(("", f"larger than {MAX_TOTAL_BYTES} bytes together, as written for a shell"))
    return problems


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnvironmentNetwork(_Model):
    level: Literal["closed"] = "closed"


class EnvironmentSpec(_Model):
    # Checked by _variable_problems, which reports each variable and no value.
    variables: dict[Any, Any] = Field(default_factory=dict)
    network: EnvironmentNetwork = Field(default_factory=EnvironmentNetwork)


class AgentEnvironment(_Model):
    api_version: Literal["mirarun.io/v1alpha2"] = Field(alias="apiVersion")
    kind: Literal["Environment"]
    metadata: EDFMetadata
    spec: EnvironmentSpec


def validate_environment(document: Any) -> AgentEnvironment:
    """The parsed document, or EDFValidationError with every problem found."""
    if not isinstance(document, dict):
        raise EDFValidationError(
            [{"loc": "", "message": f"an environment must be a JSON object, got {type(document).__name__}"}]
        )
    if document.get("apiVersion") != API_VERSION:
        raise EDFValidationError([{"loc": "apiVersion", "message": f"must be '{API_VERSION}'"}])
    errors: list[dict[str, str]] = []
    parsed: AgentEnvironment | None = None
    try:
        parsed = AgentEnvironment.model_validate(document)
    except ValidationError as error:
        errors += [
            {"loc": ".".join(_shown(part) for part in item["loc"]), "message": item["msg"]}
            for item in error.errors(include_url=False, include_context=False, include_input=False)
        ]
    metadata, spec = document.get("metadata"), document.get("spec")
    name = metadata.get("name") if isinstance(metadata, dict) else None
    if isinstance(name, str) and _holds_credential(name):
        errors.append({"loc": "metadata.name", "message": "looks like a credential"})
    variables = spec.get("variables") if isinstance(spec, dict) else None
    if isinstance(variables, dict):
        errors += [
            {"loc": f"spec.variables.{shown}" if shown else "spec.variables", "message": problem}
            for shown, problem in _variable_problems(variables)
        ]
    if errors or parsed is None:
        raise EDFValidationError(errors)
    return parsed


def canonical_environment(environment: AgentEnvironment) -> dict[str, Any]:
    """The document that is hashed. Absent optional fields are left out."""
    spec: dict[str, Any] = {"network": {"level": environment.spec.network.level}}
    if environment.spec.variables:
        spec["variables"] = dict(environment.spec.variables)
    return {
        "apiVersion": API_VERSION,
        "kind": environment.kind,
        "metadata": {"name": environment.metadata.name},
        "spec": spec,
    }


def environment_sha256(environment: AgentEnvironment) -> str:
    return canonical_sha256(canonical_environment(environment))


__all__ = [
    "API_VERSION",
    "RESOLVER_VERSION",
    "AgentEnvironment",
    "canonical_environment",
    "canonical_json",
    "environment_sha256",
    "shell_line",
    "validate_environment",
]
