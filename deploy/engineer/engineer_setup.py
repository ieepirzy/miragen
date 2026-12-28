#!/usr/bin/env python3
"""Engineer image entrypoint: prepare one lane container, then exec miragen.

Runs as the unprivileged agent user every time the container starts, before
`miragen run` (Dockerfile.engineer). Stdlib only. Steps:

1. **Credentials become files.** The plugin tokens and the GitHub broker
   credential reach the container as per-profile grants (miragend forwards
   only what the profile lists under `credentials:`). Each one found, as
   NAME or NAME_FILE, is written to ``/run/engineer/secrets/<name>`` (0400)
   and removed from the environment `miragen run` inherits. Profiles point
   at the files (git_broker.credential_file, ask_human.token_file).
2. **Broker CA.** ``ENGINEER_EXTRA_CA_B64`` (base64 PEM, not a secret) is
   appended to the system roots in ``/run/engineer/ca-bundle.pem`` for
   ``git_broker.ca_bundle``.
3. **Plugins.** Installed into Claude Code's user scope under
   ``CLAUDE_CONFIG_DIR`` (= MIRAGEN_CLAUDE_HOME), which the engineer posture
   loads (setting_sources=["user"]):
   - miragen-memory from the directory marketplace baked into the image;
   - miradesign from the MiraDesign daemon's own bundle
     (``GET $MIRADESIGN_URL/v1/harness/cloud/plugin.tar.gz``, bearer, https
     only, no redirects), unpacked into the container-local ``/run/engineer``
     (never the agent's volume), so the plugin never speaks a newer hook
     protocol than the daemon and the image carries no unpublished code.
   Before that, the user-level Claude Code configuration on the agent's
   volume is rebuilt from scratch: a session could otherwise persist hooks,
   ``env``, ``apiKeyHelper``, MCP servers or plugins across restarts.
   Only ``projects/`` (session resume) and miragen's own harness files stay.
   Options (URL, token) go through ``claude plugin configure --values-stdin``,
   so no token is ever on a command line. MiraDesign's idle wake is turned
   off: MiraRun's lane supervisor is the only thing that starts turns.
   With ``ENGINEER_PLUGIN_ON_FIRST_TURN=1`` (an engineer on a spoke, which
   starts with no credential at all) the miradesign plugin is not fetched
   here. The harness runs this script again with ``--miradesign-plugin``
   before its first session, with that turn's MiraDesign run token on stdin.
   The token only fetches the bundle; it is never stored as a plugin option.
4. Every remaining credential value in the environment (``*_TOKEN``,
   ``*_API_KEY``, ``*_SECRET``) becomes a file and a ``NAME_FILE`` path, so
   PID 1's environment (``/proc/1/environ``) holds no secret. miragen reads
   ``*_FILE`` at startup.
5. A status file, ``/run/engineer/status.json``, says what was set up (names
   and versions, never values), and the same summary goes to the log.

A configured plugin that cannot be set up stops the container (fail
closed): a lane without coordination does nothing useful, and a cached copy
from a writable volume is not trusted. ``ENGINEER_SETUP_STRICT=0`` logs it
and starts anyway.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import stat
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, MutableMapping
from pathlib import Path

RUN_DIR = Path(os.environ.get("ENGINEER_RUN_DIR", "/run/engineer"))
# What survives the per-boot rebuild of the Claude Code user configuration:
# session transcripts and miragen's harness files (claude_code.py,
# engineer.py). Everything else under CLAUDE_CONFIG_DIR is removed.
KEEP_IN_CONFIG_DIR = frozenset({
    "projects", "repos", "workspaces", "todos",
    "miragen-claude", "miragen-instances.json", "miragen-gitconfig",
    ".claude.json",
})
# `.claude.json` is rebuilt from these top-level keys only (no projects, no
# MCP servers, no per-project allowed tools).
CLAUDE_JSON_KEEP = frozenset({
    "userID", "firstStartTime", "hasCompletedOnboarding", "lastOnboardingVersion",
    "numStartups", "installMethod",
})
# What survives in each shared bare clone's config (repos/<name>.git): the
# repository format and the remote the harness set. Hooks, filters, aliases,
# fsmonitor, credential helpers, includes, url rewrites are dropped.
GIT_CONFIG_KEEP = re.compile(
    r"^(core\.(repositoryformatversion|filemode|bare|logallrefupdates)"
    r"|remote\.origin\.(url|fetch)|extensions\.objectformat)$")
# User settings every boot starts from. The env applies to every Claude Code
# session and the tools it runs: no auto memory (a session could plant
# instructions for later ones), and git never runs hooks or an fsmonitor,
# whatever a repository's own config says (GIT_CONFIG_* is command-line
# precedence).
BASE_SETTINGS = {
    "env": {
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.hooksPath",
        "GIT_CONFIG_VALUE_0": "/dev/null",
        "GIT_CONFIG_KEY_1": "core.fsmonitor",
        "GIT_CONFIG_VALUE_1": "false",
    },
}
# Credential-looking variables turned into files before miragen starts.
SECRET_SUFFIXES = ("_TOKEN", "_API_KEY", "_SECRET", "_PASSWORD")
SYSTEM_ROOTS = Path("/etc/ssl/certs/ca-certificates.crt")
MIRAGEN_MARKETPLACE = Path(os.environ.get(
    "ENGINEER_MIRAGEN_MARKETPLACE", "/opt/engineer/marketplaces/miragen"))
BUNDLE_PATH = "/v1/harness/cloud/plugin.tar.gz"
# Tells the harness which script installs the plugin on the first turn
# (miragen/harness/claude_code.py reads it).
PLUGIN_SETUP_ENV = "MIRAGEN_ENGINEER_PLUGIN_SETUP"
MAX_BUNDLE_BYTES = 20 * 1024 * 1024
CLI_TIMEOUT_S = 90

# Grants turned into files. The broker credential is per lane, so any
# GH_BROKER[_<LANE>]_API_KEY counts.
FIXED_SECRETS = ("MIRADESIGN_API_KEY", "MIRAGEN_BRIDGE_API_KEY")
BROKER_SECRET = re.compile(r"^GH_BROKER(?:_[A-Z0-9]+)*_API_KEY$")


def log(message: str) -> None:
    print(f"engineer-setup: {message}", file=sys.stderr, flush=True)


# ── 1. credentials → files ──────────────────────────────────────────────────

def secret_names(environ: Mapping[str, str]) -> list[str]:
    found = set()
    for key in environ:
        name = key[: -len("_FILE")] if key.endswith("_FILE") else key
        if name in FIXED_SECRETS or BROKER_SECRET.fullmatch(name):
            found.add(name)
    return sorted(found)


def _read_value(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name)
    if value:
        return value.strip()
    path = environ.get(f"{name}_FILE")
    if path:
        try:
            return Path(path).read_text().strip() or None
        except OSError as exc:
            log(f"{name}_FILE unreadable ({type(exc).__name__}); skipped")
    return None


def materialize_secrets(environ: MutableMapping[str, str], run_dir: Path) -> dict[str, Path]:
    """Write each granted credential to run_dir/secrets/<lowercase name>
    (0400) and drop NAME / NAME_FILE from ``environ``. Returns name → path.
    With exactly one broker credential, ``broker_credential`` names it too."""
    secrets_dir = run_dir / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    secrets_dir.chmod(0o700)
    written: dict[str, Path] = {}
    for name in secret_names(environ):
        value = _read_value(environ, name)
        environ.pop(name, None)
        environ.pop(f"{name}_FILE", None)
        if not value:
            continue
        target = secrets_dir / name.lower()
        _write_private(target, value)
        written[name] = target
    brokers = [n for n in written if BROKER_SECRET.fullmatch(n)]
    if len(brokers) == 1:
        alias = secrets_dir / "broker_credential"
        _write_private(alias, written[brokers[0]].read_text())
        written["broker_credential"] = alias
    return written


def _write_private(target: Path, value: str, mode: int = 0o400) -> None:
    """Atomic replace: works over an existing read-only file (a restart)."""
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(value)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ── 2. broker CA ────────────────────────────────────────────────────────────

def write_ca_bundle(environ: Mapping[str, str], run_dir: Path,
                    system_roots: Path = SYSTEM_ROOTS) -> Path | None:
    raw = (environ.get("ENGINEER_EXTRA_CA_B64") or "").strip()
    if not raw:
        return None
    try:
        pem = base64.b64decode(raw, validate=True).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        log("ENGINEER_EXTRA_CA_B64 is not base64 PEM; no CA bundle written")
        return None
    if "-----BEGIN CERTIFICATE-----" not in pem:
        log("ENGINEER_EXTRA_CA_B64 holds no certificate; no CA bundle written")
        return None
    target = run_dir / "ca-bundle.pem"
    _write_private(target, system_roots.read_text().rstrip("\n") + "\n" + pem.strip() + "\n",
                   mode=0o444)
    return target


# ── 3. plugins ──────────────────────────────────────────────────────────────

class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Any 3xx is an error: the bearer must never follow a redirect to
    another host or to plain http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({code})",
                                     headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirects())


def fetch_bundle(url: str, token: str | None, *,
                 opener: Callable = _NO_REDIRECT_OPENER.open) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("MIRADESIGN_URL must be https (a token is sent)")
    request = urllib.request.Request(url.rstrip("/") + BUNDLE_PATH)
    if token:
        # Not resent on a redirect even by an opener that follows them.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with opener(request, timeout=30) as response:
        final = urllib.parse.urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != parsed.hostname:
            raise ValueError("the plugin bundle was served from another origin")
        data = response.read(MAX_BUNDLE_BYTES + 1)
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("plugin bundle too large")
    return data


def unpack_marketplace(data: bytes, dest: Path, plugin: str) -> Path:
    """Unpack a directory-marketplace tarball into ``dest`` (replacing it
    only once the new copy is complete and valid). Refuses links, absolute
    paths and traversal (tarfile's data filter)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A fresh, unpredictable directory: a pre-planted `.x.new` symlink is
    # never followed.
    staging = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.new-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(staging, filter="data")
        manifest = staging / ".claude-plugin" / "marketplace.json"
        plugin_json = staging / "plugins" / plugin / ".claude-plugin" / "plugin.json"
        if not manifest.is_file() or not plugin_json.is_file():
            raise ValueError(f"bundle is not a marketplace holding '{plugin}'")
        json.loads(manifest.read_text())
        json.loads(plugin_json.read_text())
        _remove(dest)
        staging.rename(dest)
        return dest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _remove(path: Path) -> None:
    """Remove a file, symlink or directory without following links."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISDIR(mode):
        shutil.rmtree(path)
    else:
        path.unlink()


def reset_claude_config(config_dir: Path, *, git: str = "git") -> list[str]:
    """Rebuild the user-level Claude Code configuration on the agent's
    volume. Everything a session could plant to run in a later one goes:
    every entry but KEEP_IN_CONFIG_DIR (settings, hooks, plugins, secrets,
    CLAUDE.md, home/ with its dotfiles), auto memory under projects/,
    `.claude.json` beyond an allowlist, and hooks and config in the shared
    bare clones. Returns what was removed (names only)."""
    removed = []
    config_dir.mkdir(parents=True, exist_ok=True)
    for entry in config_dir.iterdir():
        if entry.name in KEEP_IN_CONFIG_DIR:
            continue
        _remove(entry)
        removed.append(entry.name)

    projects = config_dir / "projects"
    if projects.is_dir() and not projects.is_symlink():
        for project in projects.iterdir():
            memory = project / "memory"
            if memory.exists() or memory.is_symlink():
                _remove(memory)
                removed.append(f"projects/{project.name}/memory")

    state = config_dir / ".claude.json"
    if state.is_symlink():
        state.unlink()
        removed.append(".claude.json")
    elif state.is_file():
        try:
            data = json.loads(state.read_text())
        except ValueError:
            data = None
        kept = {k: v for k, v in data.items() if k in CLAUDE_JSON_KEEP} \
            if isinstance(data, dict) else {}
        if kept != data:
            _write_private(state, json.dumps(kept), mode=0o600)
            removed.append(".claude.json:rebuilt")

    repos = config_dir / "repos"
    if repos.is_dir() and not repos.is_symlink():
        for repo in repos.iterdir():
            if repo.is_symlink() or not repo.is_dir():
                _remove(repo)
                removed.append(f"repos/{repo.name}")
                continue
            removed += [f"repos/{repo.name}/{x}" for x in reset_bare_repo(repo, git=git)]

    _write_private(config_dir / "settings.json", json.dumps(BASE_SETTINGS), mode=0o644)
    return removed


def reset_bare_repo(repo: Path, *, git: str = "git") -> list[str]:
    """Empty hooks/ and rebuild config from GIT_CONFIG_KEEP."""
    changed = []
    hooks = repo / "hooks"
    if hooks.is_symlink() or (hooks.exists() and any(hooks.iterdir())):
        _remove(hooks)
        changed.append("hooks")
    if not hooks.exists():
        hooks.mkdir()
    config = repo / "config"
    if config.is_symlink():
        config.unlink()
        changed.append("config")
    if config.is_file():
        listing = subprocess.run(
            [git, "config", "--file", str(config), "--null", "--list"],
            capture_output=True, timeout=30, check=False)
        entries = []
        for item in listing.stdout.decode("utf-8", "replace").split("\0"):
            if not item:
                continue
            key, _, value = item.partition("\n")
            entries.append((key, value))
        kept = [(k, v) for k, v in entries if GIT_CONFIG_KEEP.match(k)]
        if kept != entries:
            fresh = repo / ".config.miragen-reset"
            fresh.unlink(missing_ok=True)
            for key, value in kept:
                subprocess.run([git, "config", "--file", str(fresh), "--add", key, value],
                               capture_output=True, timeout=30, check=True)
            if not kept:
                fresh.write_text("")
            os.replace(fresh, config)
            changed.append("config")
    return changed


def secrets_to_files(environ: MutableMapping[str, str], run_dir: Path) -> list[str]:
    """Every credential-looking value left in the environment becomes
    run_dir/secrets/<name> and NAME_FILE, so PID 1's environment holds none."""
    moved = []
    secrets_dir = run_dir / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    for key in sorted(environ):
        value = environ[key]
        if not value or not key.endswith(SECRET_SUFFIXES):
            continue
        target = secrets_dir / key.lower()
        _write_private(target, value)
        del environ[key]
        environ[f"{key}_FILE"] = str(target)
        moved.append(key)
    return moved


def plugin_version(marketplace: Path, plugin: str) -> str | None:
    try:
        manifest = marketplace / "plugins" / plugin / ".claude-plugin" / "plugin.json"
        return json.loads(manifest.read_text()).get("version")
    except (OSError, ValueError):
        return None


class ClaudeCLI:
    """`claude plugin …` against one config dir. Output is scrubbed of the
    secrets it was given before it is logged."""

    def __init__(self, binary: str, config_dir: Path, *, secrets: tuple[str, ...] = (),
                 run: Callable = subprocess.run) -> None:
        self.binary = binary
        self.config_dir = config_dir
        self.secrets = tuple(s for s in secrets if s)
        self._run = run
        home = config_dir / "home"
        home.mkdir(parents=True, exist_ok=True)
        self.env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(home),
            "CLAUDE_CONFIG_DIR": str(config_dir),
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    def __call__(self, *args: str, stdin: str | None = None) -> None:
        result = self._run(
            [self.binary, "plugin", *args], input=stdin, capture_output=True, text=True,
            env=self.env, timeout=CLI_TIMEOUT_S,
        )
        if result.returncode != 0:
            out = (result.stderr or result.stdout or "").strip()
            for secret in self.secrets:
                out = out.replace(secret, "<redacted>")
            raise RuntimeError(f"claude plugin {args[0]} failed: {out[-400:]}")


def install_plugin(cli: ClaudeCLI, marketplace: Path, plugin_id: str,
                   options: Mapping[str, object]) -> None:
    """Add (or refresh) the directory marketplace, install the plugin at user
    scope, and set its options from stdin. Every step is idempotent."""
    settings = cli.config_dir / "settings.json"
    if settings.exists():
        # miragen's harness leaves it read-only after prepare(); the CLI
        # replaces it atomically, but keep it writable for older CLIs.
        settings.chmod(0o644)
    cli("marketplace", "add", str(marketplace))
    cli("install", plugin_id, "--scope", "user")
    cli("configure", plugin_id, "--values-stdin", stdin=json.dumps(dict(options)))


def setup_plugins(environ: Mapping[str, str], secrets: Mapping[str, Path], cli: ClaudeCLI,
                  *, opener: Callable | None = None,
                  marketplace_dir: Path | None = None) -> dict:
    opener = opener or _NO_REDIRECT_OPENER.open
    marketplace_dir = marketplace_dir or (RUN_DIR / "marketplaces")
    status: dict[str, dict] = {}

    memory_url = (environ.get("MIRAGEN_MEMORY_URL") or "").strip()
    bridge = secrets.get("MIRAGEN_BRIDGE_API_KEY")
    if memory_url:
        try:
            options = {"daemon_url": memory_url.rstrip("/")}
            if bridge:
                options["token"] = bridge.read_text()
            install_plugin(cli, MIRAGEN_MARKETPLACE, "miragen-memory@miragen", options)
            status["miragen-memory"] = {
                "installed": True, "version": plugin_version(MIRAGEN_MARKETPLACE, "miragen-memory"),
                "token": bool(bridge)}
        except Exception as exc:  # noqa: BLE001 - reported, setup continues
            status["miragen-memory"] = {"installed": False, "configured": True, "error": str(exc)}
    else:
        status["miragen-memory"] = {"installed": False, "error": "MIRAGEN_MEMORY_URL unset"}

    design_url = (environ.get("MIRADESIGN_URL") or "").strip().rstrip("/")
    design_token = secrets.get("MIRADESIGN_API_KEY")
    if design_url and plugin_on_first_turn(environ):
        status["miradesign"] = {"installed": False, "deferred": "to the first turn"}
    elif design_url:
        try:
            token = design_token.read_text() if design_token else None
            version = install_miradesign(design_url, token, cli, marketplace_dir, opener=opener,
                                         keep_token=True)
            status["miradesign"] = {
                "installed": True, "source": "daemon", "version": version,
                "token": bool(design_token)}
        except Exception as exc:  # noqa: BLE001
            status["miradesign"] = {"installed": False, "configured": True, "error": str(exc)}
    else:
        status["miradesign"] = {"installed": False, "error": "MIRADESIGN_URL unset"}
    return status


def plugin_on_first_turn(environ: Mapping[str, str]) -> bool:
    return environ.get("ENGINEER_PLUGIN_ON_FIRST_TURN") == "1"


def install_miradesign(design_url: str, token: str | None, cli: ClaudeCLI, marketplace_dir: Path,
                       *, opener: Callable, keep_token: bool) -> str | None:
    """Fetch the daemon's plugin bundle with ``token`` and install it.
    ``keep_token``: also store it as the plugin's own (a static grant, never
    a turn's run token). Returns the version."""
    marketplace = marketplace_dir / "miradesign"
    unpack_marketplace(fetch_bundle(design_url, token, opener=opener), marketplace, "miradesign")
    options: dict[str, object] = {"daemon_url": design_url, "wake_idle_sessions": "false"}
    if token and keep_token:
        options["token"] = token
    install_plugin(cli, marketplace, "miradesign@miradesign", options)
    return plugin_version(marketplace, "miradesign")


def first_turn_main(environ: Mapping[str, str], token: str, *,
                    opener: Callable = _NO_REDIRECT_OPENER.open,
                    run: Callable = subprocess.run) -> None:
    """``--miradesign-plugin``: the harness's call before its first session."""
    design_url = (environ.get("MIRADESIGN_URL") or "").strip().rstrip("/")
    if not design_url or not token:
        raise SystemExit("engineer-setup: the plugin needs MIRADESIGN_URL and a run token")
    cli = ClaudeCLI(environ.get("CLAUDE_BIN") or "claude",
                    Path(environ.get("MIRAGEN_CLAUDE_HOME", "/agent/claude-home")),
                    secrets=(token,), run=run)
    try:
        version = install_miradesign(design_url, token, cli, RUN_DIR / "marketplaces",
                                     opener=opener, keep_token=False)
    except Exception as exc:  # noqa: BLE001 - one line for the harness, never the token
        detail = str(exc).replace(token, "<redacted>")
        raise SystemExit(f"engineer-setup: miradesign plugin not set up: {detail}") from None
    log(f"miradesign plugin {version} installed for the first turn")


def fatal_failures(plugins: Mapping[str, dict], environ: Mapping[str, str]) -> list[str]:
    """Configured plugins that failed: fatal unless ENGINEER_SETUP_STRICT=0."""
    if environ.get("ENGINEER_SETUP_STRICT", "1") == "0":
        return []
    return [name for name, entry in plugins.items()
            if entry.get("configured") and not entry.get("installed")]


# ── main ────────────────────────────────────────────────────────────────────

def main(argv: list[str]) -> None:
    if not argv:
        argv = ["miragen", "run"]
    environ = dict(os.environ)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    secrets = materialize_secrets(environ, RUN_DIR)
    ca = write_ca_bundle(environ, RUN_DIR)

    config_dir = Path(environ.get("MIRAGEN_CLAUDE_HOME", "/agent/claude-home"))
    reset = reset_claude_config(config_dir)
    cli = ClaudeCLI(
        environ.get("CLAUDE_BIN") or "claude", config_dir,
        secrets=tuple(p.read_text() for p in secrets.values()),
    )
    plugins = setup_plugins(environ, secrets, cli)
    environ.pop(PLUGIN_SETUP_ENV, None)
    if "deferred" in plugins["miradesign"]:
        environ[PLUGIN_SETUP_ENV] = str(Path(__file__).resolve())

    moved = secrets_to_files(environ, RUN_DIR)
    status = {
        "secrets": sorted(str(p) for p in secrets.values()),
        "env_secrets_to_files": moved,
        "config_reset": sorted(reset),
        "ca_bundle": str(ca) if ca else None,
        "plugins": plugins,
    }
    (RUN_DIR / "status.json").write_text(json.dumps(status, indent=1, sort_keys=True))
    log(json.dumps(status, sort_keys=True))
    failed = fatal_failures(plugins, environ)
    if failed:
        raise SystemExit(f"engineer-setup: plugins not set up: {', '.join(failed)}")

    os.execvpe(argv[0], argv, environ)


if __name__ == "__main__":
    if sys.argv[1:] == ["--miradesign-plugin"]:
        first_turn_main(os.environ, sys.stdin.read().strip())
    else:
        main(sys.argv[1:])
