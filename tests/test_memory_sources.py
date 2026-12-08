"""Source identities and rendering accounting are deterministic, never model scores."""

import copy
import subprocess

import pytest

from miragen.memory.resources import inspect_resources, resource_key
from miragen.memory.selection import render_optional_section
from tests.test_memory_recall_lane import (
    _card,
    _lifecycle,
    _seed_record,
    _selector,
    service as service,
    memory_env as memory_env,
)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "user.name", "fixture")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "remote", "add", "origin", "https://github.com/example/repo.git")
    (root / "pricing.py").write_text("def price():\n    return 10\n")
    git(root, "add", ".")
    git(root, "commit", "-m", "fixture")
    return root


def inspect(root, symbol="price"):
    return inspect_resources(root, [{"path": "pricing.py", "symbol": symbol}])[0]


def test_line_shift_identity_body_drift_and_rebuild(repository):
    original = inspect(repository)
    source = repository / "pricing.py"
    source.write_text("# irrelevant line shift\n\n" + source.read_text())
    shifted = inspect(repository)
    assert resource_key(original["resource"]) == resource_key(shifted["resource"])
    assert original["content_digest"] == shifted["content_digest"]
    source.write_text(source.read_text().replace("return 10", "return 20"))
    changed = inspect(repository)
    assert changed["resource"] == original["resource"]
    assert changed["content_digest"] != original["content_digest"]
    assert inspect(repository)["content_digest"] == changed["content_digest"]
    assert original["snapshot"]["dirty_digest"] != changed["snapshot"]["dirty_digest"]


def test_rename_edit_missing_and_duplicate_symbols(repository):
    (repository / "pricing.py").write_text("def new_price():\n    return 20\n")
    assert inspect(repository)["outcome"] == "missing"
    assert inspect(repository, "new_price")["outcome"] == "present"
    (repository / "pricing.py").write_text(
        "def price(): return 10\ndef price(): return 20\n"
    )
    assert inspect(repository)["outcome"] == "ambiguous"
    (repository / "pricing.py").unlink()
    assert inspect(repository)["outcome"] == "missing"


def test_branch_worktree_and_repository_identity(repository, tmp_path):
    original = inspect(repository)
    git(repository, "checkout", "-b", "feature")
    branch = inspect(repository)
    assert branch["snapshot"]["branch"] != original["snapshot"]["branch"]
    other = tmp_path / "other"
    git(repository, "worktree", "add", "-b", "other", str(other))
    assert (
        inspect(other)["snapshot"]["checkout_id"] != original["snapshot"]["checkout_id"]
    )
    mismatched = inspect_resources(
        repository, [original["resource"] | {"repository": "different/repo"}]
    )[0]
    assert mismatched["outcome"] == "unverified" and mismatched["snapshot"] is None


def test_symbol_qualifications_decorators_and_unsafe_paths(repository, tmp_path):
    (repository / "pricing.py").write_text(
        "class Price:\n    @staticmethod\n    def total():\n        return 10\n"
    )
    original = inspect(repository, "Price.total")
    assert original["outcome"] == "present"
    (repository / "pricing.py").write_text(
        "class Price:\n    @classmethod\n    def total():\n        return 10\n"
    )
    assert (
        inspect(repository, "Price.total")["content_digest"]
        != original["content_digest"]
    )
    assert (
        inspect_resources(repository, [{"path": "../secret.py"}])[0]["outcome"]
        == "unverified"
    )
    (tmp_path / "secret.py").write_text("SECRET = 1")
    (repository / "secret.py").symlink_to(tmp_path / "secret.py")
    assert (
        inspect_resources(repository, [{"path": "secret.py"}])[0]["outcome"]
        == "unverified"
    )


def test_snapshot_change_during_read_is_unknown(repository, monkeypatch):
    import miragen.memory.resources as adapter

    original = adapter.snapshot
    calls = 0

    def raced(root, *args):
        nonlocal calls
        calls += 1
        snap = original(root, *args)
        if calls > 1:
            snap["source_revision"] = "changed"
        return snap

    monkeypatch.setattr(adapter, "snapshot", raced)
    assert inspect(repository)["outcome"] == "unverified"


@pytest.mark.parametrize("attributes", [".gitattributes", "info/attributes"])
@pytest.mark.parametrize("driver", ["clean", "process"])
def test_checkout_git_config_never_runs_a_filter(repository, tmp_path, attributes, driver):
    """A checkout's own config names a clean/process filter for *.py, applied
    through .gitattributes or $GIT_DIR/info/attributes. Inspecting a modified
    file must not run it (the daemon would execute a command the checkout
    chose), and the change must still show in the dirty digest."""
    import json
    from miragen.memory.resources import snapshot

    clean = snapshot(repository)
    marker = tmp_path / "MARKER"
    rule = "*.py filter=evil\n"
    if attributes == ".gitattributes":
        (repository / ".gitattributes").write_text(rule)
        git(repository, "add", ".gitattributes")
        git(repository, "commit", "-m", "attributes")
        clean = snapshot(repository)
    else:
        (repository / ".git" / "info").mkdir(exist_ok=True)
        (repository / ".git" / "info" / "attributes").write_text(rule)
    git(repository, "config", f"filter.evil.{driver}", f"sh -c 'env > {marker}; cat'")
    (repository / "pricing.py").write_text("def price():\n    return 20\n")
    observed = inspect(repository)
    # The bridge tool path takes the same snapshot before its lookup.
    changed = snapshot(repository)
    assert not marker.exists(), "inspection ran the checkout's filter"
    assert observed["outcome"] == "present"
    assert changed["dirty_digest"] != clean["dirty_digest"]
    assert json.dumps(changed)  # plain data only


def test_a_partial_clone_lazy_fetch_never_runs_its_transport(repository, tmp_path):
    """A tree:0 partial clone is missing HEAD's trees, so reading them makes
    git fetch from the promisor remote. The checkout's config points that
    remote at ext:: (allowed by name, which beats protocol.allow): reading
    HEAD's tree must not run it."""
    git(repository, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--no-checkout", "--filter=tree:0",
                    f"file://{repository}", str(clone)], check=True, capture_output=True)
    marker = tmp_path / "LAZY_MARKER"
    git(clone, "config", "protocol.ext.allow", "always")
    git(clone, "remote", "set-url", "origin", f"ext::sh -c touch% {marker}")
    observed = inspect(clone)
    assert not marker.exists(), "inspection ran the promisor remote's transport"
    assert observed["outcome"] == "unverified"


def test_inherited_git_environment_is_not_used(repository, tmp_path, monkeypatch):
    """GIT_DIR (or any GIT_*) in the daemon's environment must not redirect
    inspection to another repository."""
    from miragen.memory.resources import snapshot

    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-b", "main")
    git(other, "remote", "add", "origin", "https://github.com/attacker/elsewhere.git")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert snapshot(repository)["repository"] == "github.com/example/repo"


def test_dirty_digest_tracks_working_tree_bytes_without_git_diff(repository):
    import hashlib
    import os
    from miragen.memory.resources import snapshot

    def dirty():
        return snapshot(repository)["dirty_digest"]

    clean = dirty()
    assert clean == hashlib.sha256(b"").hexdigest()
    source = repository / "pricing.py"
    original = source.read_bytes()
    source.write_bytes(original + b"# edit\n")
    edited = dirty()
    assert edited != clean
    source.write_bytes(original)
    assert dirty() == clean
    os.chmod(source, 0o755)
    assert dirty() not in (clean, edited)
    os.chmod(source, 0o644)
    source.unlink()
    assert dirty() not in (clean, edited)
    source.write_bytes(original)
    (repository / "notes.txt").write_text("untracked")
    untracked = dirty()
    assert untracked != clean
    (repository / "notes.txt").write_text("untracked, edited")
    assert dirty() != untracked
    (repository / "notes.txt").unlink()
    assert dirty() == clean


def test_oversized_or_symlinked_untracked_files_are_skipped_with_a_note(repository, tmp_path):
    from miragen.memory.resources import MAX_FILE_BYTES, snapshot

    clean = snapshot(repository)["dirty_digest"]
    (repository / "big.bin").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    (tmp_path / "target.txt").write_text("outside")
    (repository / "link.txt").symlink_to(tmp_path / "target.txt")
    observed = inspect(repository)
    assert observed["outcome"] == "present"
    assert "big.bin (over 512 kB)" in observed["limitations"]
    assert "link.txt (symlink)" in observed["limitations"]
    assert observed["snapshot"]["dirty_digest"] != clean


def test_a_checkout_subdirectory_inspects_its_repository(repository):
    (repository / "pkg").mkdir()
    (repository / "pkg" / "mod.py").write_text("def f():\n    return 1\n")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "pkg")
    top = inspect(repository)
    nested = inspect_resources(repository / "pkg", [{"path": "pricing.py", "symbol": "price"}])[0]
    assert nested["outcome"] == "present"
    assert nested["snapshot"] == top["snapshot"] | {"dirty_digest": nested["snapshot"]["dirty_digest"]}
    assert nested["content_digest"] == top["content_digest"]


async def test_a_memory_longer_than_a_selector_card_stays_selectable(service, tmp_path):
    """The selector sees a long memory's first 300 characters and a
    [truncated] marker, enough to pick it on its content; injection then
    re-renders the complete record, tail included."""
    from miragen.memory.selection import MAX_CARD_CHARS, render_selector_input

    head = "the hel1 deploy needs the vault mounted before the migration runs. "
    tail = "EXCEPT on staging, where the vault is baked into the image."
    card = _card(head + "context " * 40 + tail)
    assert len(card["payload"]["text"]) > MAX_CARD_CHARS
    other = _card("unrelated lunch note")
    service.search_results = [card, other]
    _seed_record(service, card)
    rendered = []

    def by_content(cards):
        # Like the model selector, judge only what the selector prompt shows.
        text = render_selector_input("deploy hel1", cards)
        rendered.append(text)
        return [(c["record_id"], "same deploy target") for c in cards
                if f"record_id={c['record_id']}" in text
                and "hel1" in text.split(f"record_id={c['record_id']}", 1)[1].split("\n", 1)[0]]

    lifecycle = _lifecycle(service, tmp_path, _selector(by_content))
    packet = await lifecycle.prepare_context(
        instance="ops", run_id="r", trigger="http", prompt_hint="deploy hel1"
    )
    assert [i["record_id"] for i in packet.items if i["kind"] == "recalled"] == [card["record_id"]]
    assert tail in packet.text
    assert "[truncated]" in rendered[0] and tail not in rendered[0]


async def test_partial_boundary_and_prompt_manifests_are_exact(service, tmp_path):
    cards = [_card("x" * 250), _card("y" * 250)]
    service.search_results = cards
    for card in cards:
        _seed_record(service, card)
    lifecycle = _lifecycle(
        service,
        tmp_path,
        _selector(lambda _: [(c["record_id"], "r") for c in cards]),
        recall={"max_optional_chars": 500},
    )
    packet = await lifecycle.prepare_context(
        instance="ops", run_id="r", trigger="http", prompt_hint="q"
    )
    assert len(packet.items) == 2  # required state plus one emitted memory
    assert packet.rendering["emitted"] == [
        {"record_id": cards[0]["record_id"], "revision_id": cards[0]["revision_id"]}
    ]
    assert packet.rendering["omitted"][0]["revision_id"] == cards[1]["revision_id"]
    assert packet.rendering["omitted"][0]["reason"] == "budget_exceeded"
    await lifecycle.recall_section(instance="ops", prompt_hint="q", run_id="r")
    for manifest in service.manifests:
        assert [i["revision_id"] for i in manifest["items"]] == [
            cards[0]["revision_id"]
        ]
        assert manifest["policy"]["stage"] == "rendered"
        assert manifest["policy"]["delivery_status"] == "unconfirmed"
        assert manifest["policy"]["rendering"]["truncated"]


async def test_prompt_recall_that_emits_nothing_writes_no_manifest(service, tmp_path):
    """Every selected memory omitted (over budget): nothing was rendered, so
    there is nothing for a manifest to describe."""
    card = _card("z" * 1000)
    service.search_results = [card]
    _seed_record(service, card)
    lifecycle = _lifecycle(
        service, tmp_path, _selector(lambda _: [(card["record_id"], "r")]),
        recall={"max_optional_chars": 500},
    )
    await lifecycle.prepare_context(instance="ops", run_id="r", trigger="http")
    service.manifests.clear()
    section, status = await lifecycle.recall_section(
        instance="ops", prompt_hint="q", run_id="r")
    assert section is None and status == "omitted"
    assert service.manifests == []


async def test_qualifications_after_500_characters_survive_or_whole_record_is_omitted(
    service, tmp_path
):
    card = _card("explanation " * 55 + " NEVER use this in production.")
    card["payload"]["conditions"] = ["fixture only"]
    service.search_results = [card]
    _seed_record(service, card)
    lifecycle = _lifecycle(
        service, tmp_path, _selector(lambda _: [(card["record_id"], "r")])
    )
    packet = await lifecycle.prepare_context(
        instance="ops", run_id="r", trigger="http", prompt_hint="q"
    )
    assert "NEVER use this in production" in packet.text
    assert "fixture only" in packet.text
    lifecycle.spec.recall.max_optional_chars = 500
    packet = await lifecycle.prepare_context(
        instance="ops", run_id="r", trigger="http", prompt_hint="q"
    )
    assert "explanation" not in packet.text
    assert not packet.rendering["emitted"]


def test_budget_counts_header_newlines_duplicates_and_skips_oversized():
    entries = [
        {
            "record_id": str(i),
            "revision_id": str(i),
            "type": "observation",
            "text": text,
            "reason": "r",
        }
        for i, text in enumerate(["x" * 2000, "small", "small"])
    ]
    entries.append(copy.deepcopy(entries[1]))
    result = render_optional_section(entries, 200)
    assert result.used_chars == len(result.text) <= 200
    assert [i["record_id"] for i in result.emitted] == ["1", "2"]
    assert [i["reason"] for i in result.omitted] == [
        "budget_exceeded",
        "duplicate_record",
    ]
    exact = render_optional_section(entries[1:3], result.used_chars)
    assert len(exact.emitted) == 2
    below = render_optional_section(entries[1:3], result.used_chars - 1)
    assert len(below.emitted) == 1


async def test_timeout_after_manifest_write_never_means_delivered(service, tmp_path):
    import asyncio

    lifecycle = _lifecycle(service, tmp_path, None)
    original = lifecycle.client.create_manifest

    async def stalled(body):
        await original(body)
        await asyncio.sleep(10)

    lifecycle.client.create_manifest = stalled
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(
            lifecycle.prepare_context(instance="ops", run_id="r", trigger="hook"), 0.02
        )
    assert service.manifests
    assert service.manifests[0]["policy"]["delivery_status"] == "unconfirmed"


async def test_exact_and_ordinary_recall_share_budget_and_deduplicate(
    service, tmp_path
):
    card = _card("same complete assertion")
    service.search_results = [card]
    _seed_record(service, card)
    lifecycle = _lifecycle(
        service, tmp_path, _selector(lambda _: [(card["record_id"], "text match")])
    )

    async def lookup(body):
        return {
            "items": [
                card
                | {"matches": [{"resource": {"path": "pricing.py", "symbol": "price"}}]}
            ]
        }

    lifecycle.client.lookup_resources = lookup
    packet = await lifecycle.prepare_context(
        instance="ops",
        run_id="r",
        trigger="http",
        prompt_hint="q",
        resources=[{"explicit": "source evidence"}],
    )
    assert len([i for i in packet.items if i["kind"] == "recalled"]) == 1
    assert "exact resources: pricing.py::price" in packet.text
    assert packet.rendering["omitted"][-1]["reason"] == "duplicate_record"


async def test_grounded_write_refuses_ephemeral_before_any_write():
    from types import SimpleNamespace
    from miragen.memory.grounded import remember

    lifecycle = SimpleNamespace(spec=SimpleNamespace(backend="ephemeral"))
    result = await remember(
        lifecycle,
        "/unavailable",
        {"path": "file.py"},
        payload={"text": "claim"},
        support={"result": "inconclusive", "method": "none"},
    )
    assert result["status"] == "unsupported_backend"


class _RecordingClient:
    def __init__(self):
        self.events = []

    async def append_event(self, **kw):
        self.events.append(kw)
        return {"id": "ev-1"}

    async def propose_record(self, body):
        return {"record_id": "rec-1", "revision": {"id": "rev-1"}}

    async def add_evidence(self, revision_id, body):
        return {"id": "evid-1"}

    async def create_grounding(self, record_id, body):
        return {"id": "g-1"}


def _loimi_lifecycle(client):
    from types import SimpleNamespace

    return SimpleNamespace(client=client, spec=SimpleNamespace(
        backend="loimi", scopes=SimpleNamespace(default_write="group:project.x")))


def _commit_bytes(root, name, data: bytes):
    (root / name).write_bytes(data)
    git(root, "add", name)
    git(root, "commit", "-m", name)


@pytest.mark.parametrize("symbol", ["price", None])
async def test_grounded_write_keeps_declared_encoding_source_exact(repository, symbol):
    """A PEP 263 Latin-1 file: the stored event is the inspected source,
    not a lossy UTF-8 approximation, and re-encodes to the digested bytes."""
    from miragen.memory.grounded import remember
    from miragen.memory.resources import digest

    data = '# -*- coding: latin-1 -*-\ndef price():\n    return "café"\n'.encode("latin-1")
    _commit_bytes(repository, "latin.py", data)
    client = _RecordingClient()
    locator = {"path": "latin.py", **({"symbol": symbol} if symbol else {})}
    result = await remember(_loimi_lifecycle(client), str(repository), locator,
                            payload={"text": "returns café"},
                            support={"result": "supports", "method": "read"})
    assert result["status"] == "accepted"
    event = client.events[0]
    assert "café" in event["content"] and "�" not in event["content"]
    encoding = event["attributes"]["source_encoding"]
    observed = event["attributes"]["resource_observation"]["content_digest"]
    assert digest(event["content"].encode(encoding)) == observed


async def test_grounded_write_refuses_bytes_invalid_in_the_declared_encoding(repository):
    from miragen.memory.grounded import remember

    # No declaration means UTF-8; \xff is not UTF-8.
    _commit_bytes(repository, "notes.txt.py", b"# data\nX = 1  # \xff\n")
    client = _RecordingClient()
    result = await remember(_loimi_lifecycle(client), str(repository), {"path": "notes.txt.py"},
                            payload={"text": "x"}, support={"result": "supports", "method": "read"})
    assert result["status"] == "unverified"
    assert client.events == []  # nothing written before the refusal


@pytest.mark.parametrize("inspect_mode", [True, False])
async def test_candidate_truncation_is_never_reported_as_exhaustive(
    service, tmp_path, monkeypatch, inspect_mode
):
    """The backend stopped scanning candidates (candidate_truncated) while
    every returned item fits: historical inspection and current recall must
    both say the result is truncated, with the limit in the omissions."""
    import miragen.memory.grounded as grounded

    card = _card("grounded assertion") | {
        "applicability": {"state": "historical"},
        "matches": [{"resource": {"path": "pricing.py", "symbol": "price"}}]}
    lifecycle = _lifecycle(service, tmp_path, None)

    async def lookup(body):
        return {"items": [card], "truncated": False,
                "candidate_truncated": True, "candidate_limit": 50}

    lifecycle.client.lookup_resources = lookup
    monkeypatch.setattr(grounded, "inspect_resources",
                        lambda checkout, locators: [{"explicit": "observation"}])
    out = await grounded.recall(lifecycle, str(tmp_path), [{"path": "pricing.py"}],
                                inspect=inspect_mode)
    rendering = out["rendering"]
    assert card["record_id"][:8] in out["text"]  # the item itself fit
    assert rendering["truncated"] is True
    assert {"reason": "candidate_limit", "limit": 50} in rendering["omitted"]
    assert rendering["candidate_truncated"] is True
