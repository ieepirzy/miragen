"""The bundle file: the same state gives the same bytes, ordinary tar reads it,
and a changed or made-up one is refused before anything is written."""

import hashlib
import inspect
import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime

import pytest

from miragen.migration import bundle as b
from miragen.migration.errors import CannotCarry
from miragen.migration.requirements import Requirements, this_runtime
from miragen.migration.tree import Tree
from miragen.models import CALLS_CAP, CallUsage, RunUsage
from miragen.runs import RunStore
from tests.migration.workspace import capture, git, private, repository

HISTORY = b'[ {"kept": "byte for byte"} ]'


def manifest(parts: dict[str, bytes], **changes) -> bytes:
    fields = {
        "format": b.BUNDLE_FORMAT, "purpose": "move", "tier": "instance-state",
        "migration_id": "a" * 32, "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        "instance": {"name": "default", "uid": "b" * 32, "epoch": 2, "holders": []},
        "source_runtime_id": "d" * 32, "source": this_runtime(), "grant_key": "c" * 64,
        "requirements": Requirements(harness="h", format="f", model=None, compared={}, noted={},
                                     own_triggers=0, tools={}, approval_handler="", bindings=[],
                                     filled_in={}, run_fields=[]),
        "environment": None, "left_behind": [], "to_look_at": ["X_KEYS: 'laptop'"],
        "parts": [b.part(name, data) for name, data in parts.items()], **changes}
    return b.encode(b.Manifest.model_validate(fields))


@pytest.fixture
def records(tmp_path):
    store = RunStore(root=tmp_path / "runs")
    run = store.start(agent_name="t", trigger="http", prompt="p", use_history=True, instance="default")
    return [json.loads(store.finish(run, status="succeeded").model_dump_json())]


def packed(records, *, runs=None, change=None, **fields) -> tuple[bytes, str]:
    parts = {b.HISTORY: HISTORY, b.SAVES: b"{}\n",
             b.RUNS: json.dumps(runs or {"records": records, "environments": {}}).encode()}
    if change:
        change(parts)
    head = manifest(parts, **fields)
    out = io.BytesIO()
    b.write(out, head, parts)
    return out.getvalue(), b.bundle_id(head)


def test_it_comes_back_as_it_was(records):
    data, bid = packed(records)
    assert packed(records) == (data, bid)
    read = b.Bundle(io.BytesIO(data), bid)
    assert read.parts[b.HISTORY] == HISTORY
    assert read.parts[b.SAVES] == b"{}\n"
    assert read.runs.records == records


def test_only_the_run_records_have_to_be_there(records):
    def without(parts):
        del parts[b.HISTORY], parts[b.SAVES]

    data, bid = packed(records, change=without)
    assert list(b.Bundle(io.BytesIO(data), bid).parts) == [b.RUNS]
    data, bid = packed(records, change=lambda parts: parts.pop(b.RUNS))
    with pytest.raises(CannotCarry, match="the parts"):
        b.Bundle(io.BytesIO(data), bid)


def test_ordinary_tar_reads_it(records):
    data, _ = packed(records)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = tar.getmembers()
        assert [m.name for m in members] == [b.MANIFEST, b.HISTORY, b.SAVES, b.RUNS]
        assert all(m.isreg() and m.mode == 0o600 for m in members)
        assert tar.extractfile(b.HISTORY).read() == HISTORY


def test_another_id_is_refused(records):
    data, _ = packed(records)
    with pytest.raises(CannotCarry, match="announced"):
        b.Bundle(io.BytesIO(data), "0" * 64)


def test_no_byte_can_change(records):
    data, bid = packed(records)
    # One in every block, and every byte of the first two.
    places = [*range(1024), *range(1024, len(data), 97)]
    for place in places:
        changed = bytearray(data)
        changed[place] ^= 1
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(bytes(changed)), bid)


@pytest.mark.parametrize("cut", [0, 100, 512, 5000, -1, -1024])
def test_a_part_of_it_is_refused(records, cut):
    data, bid = packed(records)
    with pytest.raises(CannotCarry):
        b.Bundle(io.BytesIO(data[:cut]), bid)


def test_anything_after_the_end_is_refused(records):
    data, bid = packed(records)
    with pytest.raises(CannotCarry, match="after the end"):
        b.Bundle(io.BytesIO(data + b"\0"), bid)


def test_a_huge_part_is_not_read(records):
    header = b._header(b.MANIFEST, 1 << 32)
    with pytest.raises(CannotCarry, match="not a bundle"):
        b.Bundle(io.BytesIO(header), "0" * 64)
    head = json.loads(manifest({b.RUNS: b""}))
    head["parts"][0]["size"] = 1 << 32
    raw = json.dumps(head).encode()
    out = io.BytesIO()
    b.write(out, raw, {})
    with pytest.raises(CannotCarry, match="runs.json: too large"):
        b.Bundle(io.BytesIO(out.getvalue()), b.bundle_id(raw))


def test_too_much_is_refused_before_it_leaves():
    b.part(b.SAVES, b"x" * (16 << 20))
    with pytest.raises(CannotCarry, match="16777217 bytes, and at most 16777216"):
        b.part(b.SAVES, b"x" * ((16 << 20) + 1))


def refusal(model, raw: bytes) -> str:
    with pytest.raises(CannotCarry) as refused:
        b._parse(model, raw, "m")
    # Pydantic's own error quotes the input.
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
    return str(refused.value)


def test_a_field_that_this_version_does_not_know_is_refused(records):
    head = json.loads(manifest({}))
    assert refusal(b.Manifest, json.dumps({**head, "surprise": 1}).encode()) == (
        "m: not valid at 'surprise'")
    head["parts"] = [{"name": "events.jsonl", "sha256": "d" * 64, "size": 1}]
    assert refusal(b.Manifest, json.dumps(head).encode()) == "m: not valid at 'parts.0.name'"
    loud = refusal(b.Manifest, json.dumps({**head, "\x1b[2J" + "x" * 500: 1}).encode())
    assert loud.isprintable() and len(loud) < 120
    data, bid = packed([{**records[0], "newer": 1}])
    with pytest.raises(CannotCarry, match="runs.json: this version would drop 'newer'"):
        b.Bundle(io.BytesIO(data), bid)


def test_the_largest_store_fits(records):
    retention = inspect.signature(RunStore).parameters["retention"].default
    call = CallUsage(input_tokens=100_000, output_tokens=1_000, cached_input_tokens=90_000)
    usage = RunUsage(requests=1_000, input_tokens=1, output_tokens=1, calls=[call] * CALLS_CAP,
                     input_convention="inclusive")
    record = records[0] | {"usage": json.loads(usage.model_dump_json())}
    raw = json.dumps({"records": [record] * retention, "environments": {}}, separators=(",", ":"))
    assert len(b._parse(b.Runs, raw.encode(), "m").records) == retention
    assert b.part(b.RUNS, raw.encode())


MADE_UP = """
import resource
import sys
from miragen.migration import bundle as b
from miragen.migration.errors import CannotCarry

N = 1_000_000
RECORD = b'{"run_id":"r","agent_name":"t","trigger":"http","prompt":"p","tool_calls":['
raw = {
    "wrong records": b'{"records":[' + b"1," * N + b'1],"environments":{}}',
    "too many records": b'{"records":[' + b"{}," * N + b'{}],"environments":{}}',
    "a wrong list in a record": b'{"records":[' + RECORD + b"1," * N + b'1]}],"environments":{}}',
    "wrong environments":
        b'{"records":[],"environments":{' + b",".join(b'"%x":1' % n for n in range(N)) + b"}}",
    "unknown keys": b'{"records":[],"environments":{},'
        + b",".join(b'"%x":1' % n for n in range(N)) + b"}",
    "too many values": b'{"records":[{"x":[' + b"[]," * 9 * N + b'[]]}],"environments":{}}',
}[sys.argv[1]]
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
try:
    b._check_runs(b._parse(b.Runs, raw, "m"), "mira")
except CannotCarry as refused:
    print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) >> 10, refused)
"""


@pytest.mark.parametrize(("what", "answer"), [
    ("wrong records", "m: not valid at 'records.0'"),
    ("too many records", "m: not valid at 'records'"),
    ("a wrong list in a record", "runs.json: a run record has a list of more than 10000 entries"),
    ("wrong environments", "runs.json: an environment of a run that is not in it"),
    ("unknown keys", "runs.json: not valid at '0', '1', '10', '100', '1000' and 999995 more"),
    ("too many values", "m: too many values"),
])
def test_a_made_up_part_does_not_take_all_memory(what, answer):
    # A process of its own: the peak of this one says what an earlier test took.
    done = subprocess.run([sys.executable, "-c", MADE_UP, what], capture_output=True, text=True,
                          check=True)
    grown, said = done.stdout.strip().split(" ", 1)
    assert said == answer
    assert int(grown) < 200  # MiB


@pytest.mark.parametrize("change", [
    {"purpose": "fork"}, {"created_at": "2026-01-01T00:00:00"}, {"grant_key": "x"},
    {"left_behind": ["x"] * 1_001},
], ids=str)
def test_a_manifest_that_is_not_one_is_refused(change):
    assert next(iter(change)) in refusal(
        b.Manifest, json.dumps(json.loads(manifest({})) | change).encode())


def test_one_wrong_entry_is_enough():
    # Otherwise a list of nothing but wrong ones costs an error object for each.
    head = json.loads(manifest({})) | {"left_behind": [1, 1]}
    assert refusal(b.Manifest, json.dumps(head).encode()) == "m: not valid at 'left_behind.0'"


def test_runs_twice_or_an_environment_of_another_run_are_refused(records):
    for runs in ({"records": records * 2, "environments": {}},
                 {"records": records, "environments": {"../x": {}}},
                 {"records": records, "environments": {records[0]["run_id"]: 1}}):
        data, bid = packed(records, runs=runs)
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(data), bid)


def test_parts_have_one_order(records):
    def swap(parts):
        parts[b.HISTORY] = parts.pop(b.HISTORY)

    data, bid = packed(records, change=swap)
    with pytest.raises(CannotCarry, match="the parts"):
        b.Bundle(io.BytesIO(data), bid)


def test_a_run_of_another_instance_is_refused(records):
    data, bid = packed([records[0] | {"instance": "other"}])
    with pytest.raises(CannotCarry, match="runs.json: run .* does not belong"):
        b.Bundle(io.BytesIO(data), bid)


def test_the_id_is_the_hash_of_the_manifest(records):
    data, bid = packed(records)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert hashlib.sha256(tar.extractfile(b.MANIFEST).read()).hexdigest() == bid


# ── A workspace ──────────────────────────────────────────────────────────────


@pytest.fixture
def work(tmp_path):
    root = repository(tmp_path / "work")
    (root / "new.txt").write_text("not committed\n")
    (root / "same.txt").write_text("not committed\n")
    (root / "x.log").write_text("ignored")
    return root


def packed_files(records, captured, files=None) -> tuple[bytes, str]:
    files = files or b.Files(tree=captured.tree, left_out=captured.left_out)
    parts = {b.RUNS: json.dumps({"records": records, "environments": {}}).encode(),
             b.STATE: b'{"session": "x"}', b.FILES: b.encode(files)}
    head = manifest(parts)
    out = io.BytesIO()
    b.write(out, head, parts, captured)
    return out.getvalue(), b.bundle_id(head)


def test_a_workspace_comes_back(records, work, tmp_path):
    captured = capture(work)
    data, bid = packed_files(records, captured)
    assert packed_files(records, capture(work)) == (data, bid)
    read = b.Bundle(io.BytesIO(data), bid)
    assert read.parts[b.STATE] == b'{"session": "x"}'
    assert {item.path for item in read.files.left_out} >= {"x.log", ".git/hooks"}
    read.restore(tmp_path / "copy", private(work))
    assert git(tmp_path / "copy", "status", "--porcelain") == git(work, "status", "--porcelain")
    assert (tmp_path / "copy" / "same.txt").read_text() == "not committed\n"
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        blobs = [m.name for m in tar.getmembers() if m.name.startswith("blobs/")]
    assert blobs == [f"blobs/{sha256}" for sha256 in captured.tree.blobs()]


def test_no_byte_of_a_file_can_change(records, work, tmp_path):
    data, bid = packed_files(records, capture(work))
    start = data.index(b"blobs/")
    for number, place in enumerate(range(start, len(data), 1009)):
        changed = bytearray(data)
        changed[place] ^= 1
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(bytes(changed)), bid).restore(tmp_path / f"{number}", private(work))
    for wrong in (data[:-1], data + b"\0"):
        number += 1
        with pytest.raises(CannotCarry):
            b.Bundle(io.BytesIO(wrong), bid).restore(tmp_path / f"{number}", private(work))


def test_a_file_that_changes_during_the_export_stops_it(records, work):
    captured = capture(work)
    (work / "new.txt").write_text("NOT committed\n")
    (work / "same.txt").write_text("NOT committed\n")
    with pytest.raises(CannotCarry, match="changed while it was read"):
        packed_files(records, captured)


def test_a_listing_that_the_target_reads_in_another_way_is_refused(records, work, tmp_path):
    # Tracked at the source, says the listing. Its own .gitignore says otherwise.
    captured = capture(work)
    (work / "x.log").rename(work / "x.txt")
    more = capture(work)
    entries = [e.model_copy(update={"path": "x.log"}) if e.path == "x.txt" else e
               for e in more.tree.entries]
    files = b.Files(tree=Tree(entries=sorted(entries, key=lambda e: e.path.split("/"))),
                    left_out=captured.left_out)
    data, bid = packed_files(records, more, files)
    with pytest.raises(CannotCarry, match="does not come out as it is listed"):
        b.Bundle(io.BytesIO(data), bid).restore(tmp_path / "copy", private(work))


def test_a_bundle_without_a_workspace_restores_none(records, tmp_path):
    data, bid = packed(records)
    with pytest.raises(CannotCarry, match="no workspace"):
        b.Bundle(io.BytesIO(data), bid).restore(tmp_path / "copy", tmp_path)
