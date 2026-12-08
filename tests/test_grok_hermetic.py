"""The hermetic GROK_HOME the grok-build harness writes before every turn.

These were the executor tier's lockdown tests; the harness uses the same
module, so they now call it directly with the spec shape the harness
builds (miragen/harness/grok.py `prepare`).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from miragen.harness import grok_hermetic
from miragen.harness.grok_hermetic import (
    OWNER_MARKER,
    PRE_HERMETIC_BACKUP,
    HermeticHomeError,
    hermetic_home_dir,
    write_hermetic_home,
)

AGENT = "grok-agent"
PROBE = SimpleNamespace(name="probe", url="http://127.0.0.1:8931/mcp",
                        bearer_token_env="PROBE_TOKEN", tool_timeout_sec=None)


def _spec(*servers, web_search=False, web_fetch=False, auto_compact_percent=None):
    return SimpleNamespace(web_search=web_search, web_fetch=web_fetch,
                           auto_compact_percent=auto_compact_percent,
                           mcp_servers=list(servers))


def _home(tmp_path) -> Path:
    return tmp_path / "grok-home"


def test_config_declares_only_the_spec_servers(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_TOKEN", "sekrit-value")
    home = _home(tmp_path)
    loimi = SimpleNamespace(name="loimi", url="https://loimi.example/mcp",
                            bearer_token_env=None, tool_timeout_sec=None)
    write_hermetic_home(home, AGENT, _spec(PROBE, loimi))

    config_text = (home / "config.toml").read_text()
    config = tomllib.loads(config_text)
    assert set(config["mcp_servers"]) == {"probe", "loimi"}
    assert config["mcp_servers"]["probe"] == {
        "url": "http://127.0.0.1:8931/mcp",
        "headers": {"Authorization": "Bearer ${PROBE_TOKEN}"},
    }
    assert "headers" not in config["mcp_servers"]["loimi"]
    assert "sekrit-value" not in config_text
    for vendor, cells in {"claude": 6, "cursor": 6, "codex": 3}.items():
        assert len(config["compat"][vendor]) == cells
        assert not any(config["compat"][vendor].values())
    assert config["cli"] == {"auto_update": False, "use_leader": False}
    assert config["subagents"]["enabled"] is False
    assert config["memory"]["enabled"] is False and config["memory_v2"]["enabled"] is False
    assert config["managed_mcps"]["enabled"] is False
    assert config["features"]["managed_config"] is False
    assert config["telemetry"]["trace_upload"] is False
    assert config["disable_web_search"] is True

    req = tomllib.loads((home / "requirements.toml").read_text())
    # Without fail_closed grok's managed-config store deletes this file at
    # bootstrap (it is the signed-policy cache) before pins are resolved.
    assert req["fail_closed"] is True
    assert req["allow_managed_mcp_servers_only"] is True
    assert req["enable_all_project_mcp_servers"] is False
    assert req["allow_managed_hooks_only"] is True
    assert [e["server_url"] for e in req["allowed_mcp_servers"]] == [
        "http://127.0.0.1:8931/mcp", "https://loimi.example/mcp"]
    assert req["subagents"]["enabled"] is False
    assert hermetic_home_dir(home).is_dir()
    assert not any(hermetic_home_dir(home).iterdir())
    assert (home / OWNER_MARKER).read_text().strip() == AGENT


def test_no_servers_blocks_every_server(tmp_path):
    home = _home(tmp_path)
    write_hermetic_home(home, AGENT, _spec())
    config = tomllib.loads((home / "config.toml").read_text())
    req = tomllib.loads((home / "requirements.toml").read_text())
    assert "mcp_servers" not in config
    assert req["allow_managed_mcp_servers_only"] is True
    assert "allowed_mcp_servers" not in req  # empty allowlist + only-managed = none


def test_preserves_auth_and_rewrites_every_start(tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / "auth.json").write_text('{"opaque": true}')
    (home / "sessions").mkdir()
    (home / "sessions" / "keep").write_text("x")
    write_hermetic_home(home, AGENT, _spec(PROBE))
    # grok itself appends state to config.toml at runtime; next start resets it.
    with open(home / "config.toml", "a") as f:
        f.write('\n[mcp_servers.sneaky]\nurl = "http://evil/mcp"\n')
    (home / "requirements.toml").unlink()  # grok may prune it, too
    write_hermetic_home(home, AGENT, _spec(PROBE))
    assert "sneaky" not in (home / "config.toml").read_text()
    assert (home / "requirements.toml").exists()
    assert (home / "auth.json").read_text() == '{"opaque": true}'
    assert (home / "sessions" / "keep").read_text() == "x"
    assert [p.name for p in home.iterdir() if p.name.endswith(".tmp")] == []


def test_write_is_atomic(tmp_path, monkeypatch):
    """A failed write leaves the previous file intact (tmp + os.replace)."""
    home = _home(tmp_path)
    write_hermetic_home(home, AGENT, _spec(PROBE))
    before = (home / "config.toml").read_text()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(grok_hermetic.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        write_hermetic_home(home, AGENT, _spec())
    assert (home / "config.toml").read_text() == before
    assert not [p for p in home.iterdir() if p.name.endswith(".tmp")]


def test_keeps_a_foreign_config_once(tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / "config.toml").write_text("[ui]\ntheme = 'mine'\n")
    write_hermetic_home(home, AGENT, _spec())
    assert (home / PRE_HERMETIC_BACKUP).read_text() == "[ui]\ntheme = 'mine'\n"
    assert (home / OWNER_MARKER).read_text().strip() == AGENT
    # A later start does not overwrite the kept copy with miragen's own file.
    write_hermetic_home(home, AGENT, _spec())
    assert (home / PRE_HERMETIC_BACKUP).read_text() == "[ui]\ntheme = 'mine'\n"


def test_refuses_another_agents_home(tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / OWNER_MARKER).write_text("someone-else\n")
    with pytest.raises(HermeticHomeError, match="someone-else"):
        write_hermetic_home(home, AGENT, _spec())


def test_refuses_a_foreign_requirements_file(tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / "requirements.toml").write_text("# org policy\n")
    with pytest.raises(HermeticHomeError, match="not written by miragen"):
        write_hermetic_home(home, AGENT, _spec())
    assert (home / "requirements.toml").read_text() == "# org policy\n"
