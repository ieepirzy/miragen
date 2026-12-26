"""The bundle file: the same state gives the same bytes, ordinary tar reads it,
and a changed or made-up one is refused before anything is written."""

import hashlib
import io
import json
import tarfile
from datetime import UTC, datetime

import pytest

from miragen.migration import bundle as b
from miragen.migration.errors import CannotCarry
from miragen.migration.requirements import Requirements, this_runtime
from miragen.migration.secrets import SecretScan
from miragen.migration.tree import capture
from miragen.runs import RunStore

HISTORY = b'[ {"kept": "byte for byte"} ]'


def manifest(parts: dict[str, bytes], **changes) -> bytes:
    fields = {
        "format": b.BUNDLE_FORMAT, "purpose": "move", "tier": "instance-state",
        "migration_id": "a" * 32, "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        "instance": {"name": "default", "uid": "b" * 32, "epoch": 2, "holders": []},
        "source_runtime_id": "here", "source": this_runtime(), "grant_key": "c" * 64,
        "requirements": Requirements(harness="h", format="f", model=None, compared={}, noted={},
                                     tools={}, bindings=[], filled_in=[]),
        "environment": None, "usage": {"runs": 0, "input_tokens": 0, "output_tokens": 0},
        "pending_interventions": [], "left_out": [], "left_behind": [], "accepted_findings": [],
        "parts": [b.part(name, data) for name, data in parts.items()], **changes}
    return b.encode(b.Manifest.model_validate(fields))


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a" * 1000)
    (root / "sub" / "same.txt").write_text("a" * 1000)
    (root / "sub" / "empty").write_text("")
    (root / "link").symlink_to("a.txt")
    return root


@pytest.fixture
def records(tmp_path):
    store = RunStore(root=tmp_path / "runs")
    run = store.start(agent_name="t", trigger="http", prompt="p", use_history=True, instance="default")
    return [json.loads(store.finish(run, status="succeeded").model_dump_json())]


def packed(work, records, *, runs=None, change=None, **fields) -> tuple[bytes, str]:
    captured = capture(work, scan=SecretScan())
    parts = {b.HISTORY: HISTORY, b.SAVES: b"{}\n",
             b.RUNS: json.dumps(runs or {"records": records, "environments": {}}).encode(),
             b.FILES: b.encode(captured.tree)}
    if change:
        change(parts)
    head = manifest(parts, **fields)
    out = io.BytesIO()
    b.write(out, head, parts, captured.tree.blobs(), captured.open)
    return out.getvalue(), b.bundle_id(head)


def test_it_comes_back_as_it_was(work, records, tmp_path):
    data, bid = packed(work, records)
    assert packed(work, records) == (data, bid)
    read = b.Bundle(io.BytesIO(data), bid)
    assert read.parts[b.HISTORY] == HISTORY
    assert read.runs.records == records
    read.restore(tmp_path / "copy")
    assert capture(tmp_path / "copy", scan=SecretScan()).tree == read.files


def test_ordinary_tar_reads_it(work, records):
    data, _ = packed(work, records)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = tar.getmembers()
        assert [m.name for m in members[:5]] == [b.MANIFEST, b.HISTORY, b.SAVES, b.RUNS, b.FILES]
        assert all(m.isreg() and m.mode == 0o600 for m in members)
        assert len(members) == 5 + 2  # two files have the same content
        assert tar.extractfile(b.HISTORY).read() == HISTORY


def test_another_id_is_refused(work, records):
    data, _ = packed(work, records)
    with pytest.raises(CannotCarry, match="announced"):
        b.Bundle(io.BytesIO(data), "0" * 64)


def test_no_byte_can_change(work, records, tmp_path):
    data, bid = packed(work, records)
    # One in every block, and every byte of the first two.
    places = [*range(1024), *range(1024, len(data), 97)]
    for number, place in enumerate(places):
        changed = bytearray(data)
        changed[place] ^= 1
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(bytes(changed)), bid).restore(tmp_path / f"{number}")


@pytest.mark.parametrize("cut", [0, 100, 512, 5000, -1, -1024])
def test_a_part_of_it_is_refused(work, records, tmp_path, cut):
    data, bid = packed(work, records)
    with pytest.raises(CannotCarry):
        b.Bundle(io.BytesIO(data[:cut]), bid).restore(tmp_path / "t")


def test_anything_after_the_end_is_refused(work, records, tmp_path):
    data, bid = packed(work, records)
    with pytest.raises(CannotCarry, match="after the end"):
        b.Bundle(io.BytesIO(data + b"\0"), bid).restore(tmp_path / "t")


def test_a_huge_manifest_is_not_read():
    header = b._header(b.MANIFEST, 1 << 32)
    with pytest.raises(CannotCarry, match="not a bundle"):
        b.Bundle(io.BytesIO(header), "0" * 64)


def test_what_a_newer_version_adds_is_not_dropped_in_silence(work, records):
    data, bid = packed(work, [{**records[0], "new_field": 1}])
    with pytest.raises(CannotCarry, match="would drop new_field"):
        b.Bundle(io.BytesIO(data), bid)
    head = json.loads(manifest({}))
    with pytest.raises(CannotCarry, match="not valid at surprise"):
        b._parse(b.Manifest, json.dumps({**head, "surprise": 1}).encode(), "m")


def test_an_approval_that_waits_cannot_travel(work, records):
    head = json.loads(manifest({}))
    with pytest.raises(CannotCarry, match="not valid at pending_interventions"):
        b._parse(b.Manifest, json.dumps({**head, "pending_interventions": ["r"]}).encode(), "m")


@pytest.mark.parametrize("change", [
    {"run_id": "../../../etc/cron.d/x"}, {"run_id": "é" * 32}, {"instance": "other"},
    {"status": "running"}, {"status": "nonsense"},
])
def test_a_run_that_does_not_belong_is_refused(work, records, change):
    data, bid = packed(work, [records[0] | change])
    with pytest.raises(CannotCarry, match="runs.json"):
        b.Bundle(io.BytesIO(data), bid)


def test_runs_twice_or_an_environment_of_another_run_are_refused(work, records):
    for runs in ({"records": records * 2, "environments": {}},
                 {"records": records, "environments": {"../x": {}}}):
        data, bid = packed(work, records, runs=runs)
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(data), bid)


def test_parts_have_one_order(work, records):
    def swap(parts):
        parts[b.HISTORY] = parts.pop(b.HISTORY)

    data, bid = packed(work, records, change=swap)
    with pytest.raises(CannotCarry, match="the parts"):
        b.Bundle(io.BytesIO(data), bid)


def test_a_file_that_changes_during_the_export_stops_it(work, records):
    captured = capture(work, scan=SecretScan())
    (work / "a.txt").write_text("b" * 1000)
    (work / "sub" / "same.txt").write_text("b" * 1000)
    with pytest.raises(CannotCarry, match="changed while it was read"):
        b.write(io.BytesIO(), b"{}", {}, captured.tree.blobs(), captured.open)


def test_a_refusal_does_not_quote_the_input(work, records):
    data, bid = packed(work, [records[0] | {"status": "a-secret-somebody-typed"}])
    with pytest.raises(CannotCarry) as refused:
        b.Bundle(io.BytesIO(data), bid)
    assert "secret" not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


def test_the_id_is_the_hash_of_the_manifest(work, records):
    data, bid = packed(work, records)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert hashlib.sha256(tar.extractfile(b.MANIFEST).read()).hexdigest() == bid
