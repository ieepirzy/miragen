import logging
import os
import subprocess
import sys

import pytest
import yaml
from unittest.mock import patch

from miragen.load import (
    _CAPABILITY_REGISTRY,
    load_profile,
    register_capability,
    resolve_capabilities,
)


class TestResolveCapabilities:
    def test_empty_list(self):
        assert resolve_capabilities([]) == []

    def test_string_form(self):
        caps = resolve_capabilities(["WebSearch"])
        assert len(caps) == 1

    def test_dict_form_with_config(self):
        caps = resolve_capabilities([{"Thinking": {"effort": "high"}}])
        assert len(caps) == 1

    def test_dict_form_null_config(self):
        caps = resolve_capabilities([{"Thinking": None}])
        assert len(caps) == 1

    def test_mcp_with_url(self):
        caps = resolve_capabilities([{"MCP": {"url": "http://localhost:8080", "name": "test"}}])
        assert len(caps) == 1

    def test_mcp_url_required(self):
        with pytest.raises(KeyError):
            resolve_capabilities([{"MCP": {}}])

    def test_image_generation_default(self):
        caps = resolve_capabilities(["ImageGeneration"])
        assert len(caps) == 1

    def test_image_generation_custom_model(self):
        caps = resolve_capabilities([{"ImageGeneration": {"fallback_model": "openai-responses:gpt-4o-mini"}}])
        assert len(caps) == 1

    def test_unknown_capability_raises(self):
        with pytest.raises(ValueError, match="register_capability"):
            resolve_capabilities(["NoSuchCap"])

    def test_multi_key_dict_raises(self):
        with pytest.raises(ValueError, match="exactly one key"):
            resolve_capabilities([{"WebSearch": {}, "Thinking": {}}])

    def test_unexpected_type_raises(self):
        with pytest.raises(ValueError, match="Unexpected capability format"):
            resolve_capabilities([42])  # type: ignore

    def test_multiple_capabilities(self):
        caps = resolve_capabilities(["WebSearch", {"Thinking": {"effort": "low"}}, "WebFetch"])
        assert len(caps) == 3

    def test_all_builtin_names_present(self):
        assert set(_CAPABILITY_REGISTRY.keys()) == {
            "WebSearch", "WebFetch", "Thinking", "ImageGeneration", "MCP", "Peer",
        }


class TestRegisterCapability:
    def test_registers_and_resolves(self):
        class FakeCap:
            def __init__(self, size: int):
                self.size = size

        with patch.dict("miragen.load._CAPABILITY_REGISTRY", {}, clear=False):
            @register_capability("FakeCap")
            def _(cfg):
                return FakeCap(cfg.get("size", 10))

            caps = resolve_capabilities([{"FakeCap": {"size": 42}}])
            assert len(caps) == 1
            assert caps[0].size == 42

    def test_returns_factory_unchanged(self):
        sentinel = lambda cfg: None
        with patch.dict("miragen.load._CAPABILITY_REGISTRY", {}):
            result = register_capability("SentinelCap")(sentinel)
        assert result is sentinel

    def test_overwrites_existing(self):
        calls = []
        with patch.dict("miragen.load._CAPABILITY_REGISTRY", {}):
            @register_capability("DupCap")
            def first(cfg):
                return "first"

            @register_capability("DupCap")
            def second(cfg):
                calls.append("second")
                return "second"

            resolve_capabilities(["DupCap"])
        assert calls == ["second"]


class TestLoadProfile:
    def _valid_data(self, **kw):
        return {
            "name": "test",
            "mode": "autonomous",
            "triggers": [{"type": "cron", "schedule": "0 * * * *"}],
            "spec": {"model": "anthropic:claude-haiku-4-5", "instructions": "Test."},
            **kw,
        }

    def _write(self, tmp_path, data):
        p = tmp_path / "agent.yaml"
        p.write_text(yaml.dump(data))
        return p

    def test_loads_valid_profile(self, tmp_path):
        path = self._write(tmp_path, self._valid_data())
        p = load_profile(path)
        assert p.name == "test"
        assert p.mode == "autonomous"

    @pytest.mark.parametrize("change,same", [
        (lambda text: "# a comment\n" + text, True),
        (lambda text: yaml.dump(yaml.safe_load(text), sort_keys=False), True),
        (lambda text: text.replace("Test.", "Test!"), False),
        (lambda text: text.replace("${KEY}", "${OTHER}"), False),
    ])
    def test_the_hash_is_of_what_the_author_wrote(self, tmp_path, monkeypatch, change, same):
        monkeypatch.setenv("KEY", "secret")
        monkeypatch.setenv("OTHER", "secret")
        path = self._write(tmp_path, self._valid_data(on_complete={
            "post_to": "https://example.com/${KEY}"}))
        before = load_profile(path).canonical_sha256
        assert len(before) == 64
        path.write_text(change(path.read_text()))
        assert (load_profile(path).canonical_sha256 == before) is same

    def test_a_new_secret_is_not_another_profile(self, tmp_path, monkeypatch):
        path = self._write(tmp_path, self._valid_data(on_complete={
            "post_to": "https://example.com/${KEY}"}))
        found = {}
        for value in ("old", "new"):
            monkeypatch.setenv("KEY", value)
            profile = load_profile(path)
            found[str(profile.on_complete.post_to)] = profile.canonical_sha256
        assert len(found) == 2 and len(set(found.values())) == 1

    def test_an_instructions_file_counts_by_its_text(self, tmp_path, monkeypatch):
        """The same words inline are another profile: there ${VAR} is filled in."""
        monkeypatch.setenv("NAME", "Bob")
        hashes, prompts = [], []
        (tmp_path / "words.md").write_text("Hello ${NAME}")
        for words in ({"instructions": "Hello ${NAME}"}, {"instructions_file": "words.md"}):
            path = self._write(tmp_path, self._valid_data(
                spec={"model": "anthropic:claude-haiku-4-5", **words}))
            profile = load_profile(path)
            hashes.append(profile.canonical_sha256)
            prompts.append(profile.spec.instructions)
        assert prompts == ["Hello Bob", "Hello ${NAME}"]
        (tmp_path / "words.md").write_text("Other.")
        hashes.append(load_profile(path).canonical_sha256)
        (tmp_path / "words.md").rename(tmp_path / "moved.md")
        path.write_text(path.read_text().replace("words.md", "moved.md"))
        assert load_profile(path).canonical_sha256 == hashes[-1]
        assert None not in hashes and len(set(hashes)) == 3

    def test_a_voice_instructions_file_counts_by_its_text(self, tmp_path):
        """It becomes a part of the system instructions."""
        path = self._write(tmp_path, self._valid_data(voice={
            "url": "http://127.0.0.1:9/", "instructions_file": "speak.md"}))
        hashes = []
        for text in ("Speak softly.", "Read every number out loud."):
            (tmp_path / "speak.md").write_text(text)
            hashes.append(load_profile(path).canonical_sha256)
        assert None not in hashes and len(set(hashes)) == 2

    def _with_config(self, tmp_path, config: str):
        """A profile with a capability of the operator's own; `config` is YAML."""
        path = tmp_path / "agent.yaml"
        path.write_text(yaml.dump(self._valid_data()).replace(
            "spec:\n", f"spec:\n  capabilities:\n  - Custom: {config}\n"))
        return path

    @pytest.mark.parametrize("config,other", [
        ("{closed: {2026-12-24: Christmas Eve}}", "{closed: {2026-12-25: Christmas Eve}}"),
        ("{since: 2026-12-24}", "{since: 2026-12-25}"),
        ("{1: x, y: x}", "{2: x, y: x}"),
        ("{? !!binary aGk= : x}", "{? !!binary aGo= : x}"),
        ("{days: !!set {a, b}}", "{days: !!set {a, c}}"),
        ("{days: !!omap [a: 2026-12-24]}", "{days: !!omap [a: 2026-12-25]}"),
    ])
    def test_yaml_that_json_does_not_know_is_in_the_hash(
            self, tmp_path, monkeypatch, config, other):
        given = []
        monkeypatch.setitem(_CAPABILITY_REGISTRY, "Custom", given.append)
        found = [load_profile(self._with_config(tmp_path, text)).canonical_sha256
                 for text in (config, other)]
        assert given == [yaml.safe_load(config), yaml.safe_load(other)]
        assert None not in found and found[0] != found[1]

    @pytest.mark.parametrize("config,kind", [
        ('{x: "\\ud800"}', "UnicodeEncodeError"), ("{x: 0x" + "f" * 5000 + "}", "ValueError")])
    def test_a_profile_that_cannot_be_hashed_still_loads(
            self, tmp_path, monkeypatch, caplog, config, kind):
        given = []
        monkeypatch.setitem(_CAPABILITY_REGISTRY, "Custom", given.append)
        with caplog.at_level(logging.WARNING, logger="miragen.load"):
            profile = load_profile(self._with_config(tmp_path, config))
        assert given == [yaml.safe_load(config)]
        assert profile.canonical_sha256 is None
        assert caplog.messages == [f"Agent 'test': no hash of this profile ({kind} in spec)"]

    @pytest.mark.parametrize("content,kind", [
        (None, "FileNotFoundError"), (b"", "ValueError"), (b"\xff\xfe", "UnicodeDecodeError")])
    def test_a_bad_voice_file_is_left_to_the_start_of_the_agent(
            self, tmp_path, monkeypatch, caplog, content, kind):
        """The log does not say what the variable holds."""
        monkeypatch.setenv("VOICE_DIR", str(tmp_path / "private"))
        (tmp_path / "private").mkdir()
        if content is not None:
            (tmp_path / "private" / "speak.md").write_bytes(content)
        path = self._write(tmp_path, self._valid_data(voice={
            "url": "http://127.0.0.1:9/", "instructions_file": "${VOICE_DIR}/speak.md"}))
        assert load_profile(path).canonical_sha256 is None
        assert caplog.messages == [
            f"Agent 'test': no hash of this profile ({kind} in voice.instructions_file)"]
        assert "private" not in caplog.text

    @pytest.mark.parametrize("change", [
        lambda text: text + "tools: !!set {a, b, c, d, e, f}\n",
        lambda text: text.replace("spec:\n", "spec:\n  capabilities:\n  - WebSearch: "
                                  "{x: !!omap [y: !!set {a, b, c, d, e, f}]}\n"),
    ])
    def test_a_set_hashes_the_same_in_every_process(self, tmp_path, change):
        """The order of a set of text depends on the seed of the process."""
        path = tmp_path / "agent.yaml"
        path.write_text(change(yaml.dump(self._valid_data())))
        script = ("import sys; from miragen.load import load_profile; "
                  "print(load_profile(sys.argv[1]).canonical_sha256)")
        found = {
            subprocess.run([sys.executable, "-c", script, str(path)], check=True,
                           capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip()
            for seed in ("1", "2", "3")}
        assert len(found) == 1 and len(found.pop()) == 64

    def test_accepts_string_path(self, tmp_path):
        path = self._write(tmp_path, self._valid_data())
        p = load_profile(str(path))
        assert p.name == "test"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_profile(tmp_path / "missing.yaml")

    def test_non_dict_yaml_raises(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("- just a list\n")
        with pytest.raises(ValueError, match="YAML mapping"):
            load_profile(p)

    def test_unknown_capability_raises_at_load(self, tmp_path):
        data = self._valid_data()
        data["spec"]["capabilities"] = ["NoSuchCap"]
        path = self._write(tmp_path, data)
        with pytest.raises(ValueError, match="register_capability"):
            load_profile(path)

    def test_valid_capabilities_resolve_at_load(self, tmp_path):
        data = self._valid_data()
        data["spec"]["capabilities"] = ["WebSearch"]
        path = self._write(tmp_path, data)
        p = load_profile(path)
        assert p.spec.capabilities == ["WebSearch"]

    def test_model_settings_parsed(self, tmp_path):
        data = self._valid_data()
        data["spec"]["model_settings"] = {"max_tokens": 100, "temperature": 0.5}
        path = self._write(tmp_path, data)
        p = load_profile(path)
        assert p.spec.model_settings.max_tokens == 100

    def test_on_complete_parsed(self, tmp_path):
        data = self._valid_data()
        data["on_complete"] = {"log_to": "miradb"}
        path = self._write(tmp_path, data)
        p = load_profile(path)
        assert p.on_complete.log_to == "miradb"

    def test_full_example_yaml(self, tmp_path):
        example = (
            (tmp_path.parent.parent / "example.yaml")
            if (tmp_path.parent.parent / "example.yaml").exists()
            else None
        )
        if example is None:
            pytest.skip("example.yaml not found")
        p = load_profile(example)
        assert p.name == "morning-briefing"


class TestMCPCapabilityScoping:
    """Per-agent scoping of a shared MCP server (issue #70).

    These assert on the constructed capability rather than just the count:
    the bug they cover was a silently-dropped kwarg, which a length check
    cannot see — resolve_capabilities returned one perfectly valid capability
    the whole time, just without the scoping the profile asked for.
    """

    def test_allowed_tools_reaches_the_capability(self):
        caps = resolve_capabilities([
            {"MCP": {"url": "http://localhost:8080", "name": "marketing",
                     "allowed_tools": ["seo_fetch_page", "seo_fetch_robots"]}}
        ])
        assert caps[0].allowed_tools == ["seo_fetch_page", "seo_fetch_robots"]

    def test_defer_loading_reaches_the_capability(self):
        caps = resolve_capabilities([
            {"MCP": {"url": "http://localhost:8080", "defer_loading": True}}
        ])
        assert caps[0].defer_loading is True

    def test_defaults_are_unscoped_and_eager(self):
        caps = resolve_capabilities([{"MCP": {"url": "http://localhost:8080"}}])
        assert caps[0].allowed_tools is None
        assert caps[0].defer_loading is False

    def test_bearer_token_env_still_resolves_alongside(self):
        import os
        with patch.dict(os.environ, {"MARKETING_TOKEN": "s3cret"}):
            caps = resolve_capabilities([
                {"MCP": {"url": "http://localhost:8080",
                         "bearer_token_env": "MARKETING_TOKEN",
                         "allowed_tools": ["seo_fetch_page"]}}
            ])
        assert caps[0].allowed_tools == ["seo_fetch_page"]

    def test_unknown_key_raises_rather_than_being_dropped(self):
        with pytest.raises(ValueError, match="Unknown MCP capability config key"):
            resolve_capabilities([
                {"MCP": {"url": "http://localhost:8080", "allow_tools": ["typo"]}}
            ])

    def test_allowed_tools_must_be_a_list_of_strings(self):
        with pytest.raises(ValueError, match="list of tool-name strings"):
            resolve_capabilities([
                {"MCP": {"url": "http://localhost:8080", "allowed_tools": "seo_fetch_page"}}
            ])

    def test_defer_loading_must_be_boolean(self):
        with pytest.raises(ValueError, match="must be true or false"):
            resolve_capabilities([
                {"MCP": {"url": "http://localhost:8080", "defer_loading": "yes"}}
            ])
