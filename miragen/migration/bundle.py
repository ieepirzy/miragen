"""The file an instance travels in (docs/design/instance-migration.md, "The bundle").

A plain tar: `manifest.json`, the parts it names, then file contents by hash. The
bundle's id is the sha256 of the manifest, and the manifest has the sha256 of
every part, so the id fixes all of it.

The reader trusts nothing but the id it was given. It does not interpret tar
headers: it works out from the manifest what each one has to be and compares. So
an archive cannot name a path, hold a link or a device, or expand.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from miragen.migration.errors import CannotCarry
from miragen.migration.requirements import Requirements, Runtime
from miragen.migration.secrets import Finding
from miragen.migration.streams import Hashing, Slice
from miragen.migration.tree import DEFAULT_LIMITS, LeftOut, Limits, Restore, Tree
from miragen.models import DEFAULT_INSTANCE, INSTANCE_NAME_PATTERN, RunRecord

BUNDLE_FORMAT = "miragen/instance-bundle/v1"

MANIFEST = "manifest.json"
# In this order. The first two are the model tier's stored files, unchanged.
HISTORY = "conversation/history.json"
SAVES = "conversation/runs.jsonl"
RUNS = "runs.json"
FILES = "files.json"
_PARTS = (HISTORY, SAVES, RUNS, FILES)

_BLOCK = 512
_END = b"\0" * (2 * _BLOCK)
_MAX_JSON = 256 << 20
_HEX64 = r"^[0-9a-f]{64}$"


class _Model(BaseModel):
    # A field this version does not know would otherwise be dropped in silence.
    model_config = ConfigDict(extra="forbid")


class Holder(_Model):
    """A runtime that owned the instance, and from which epoch on."""

    runtime_id: str
    epoch: int


class Identity(_Model):
    name: str = Field(pattern=INSTANCE_NAME_PATTERN)
    uid: str = Field(pattern=r"^[0-9a-f]{32}$")
    epoch: int = Field(ge=2)  # the one the target will have
    holders: list[Holder]


class Environment(_Model):
    """What the last run launched with an environment recorded about it."""

    run_id: str
    snapshot_sha256: str | None
    environment_id: str | None
    environment_revision: str | None


class Usage(_Model):
    """For people. The run records are what counts."""

    runs: int
    input_tokens: int
    output_tokens: int


class Part(_Model):
    name: Literal["conversation/history.json", "conversation/runs.jsonl", "runs.json", "files.json"]
    sha256: str = Field(pattern=_HEX64)
    size: int = Field(ge=0, le=_MAX_JSON)


class Manifest(_Model):
    format: Literal["miragen/instance-bundle/v1"]
    # Only its grant can start it: a second live copy has to be a fork, which is
    # another purpose with an identity of its own.
    purpose: Literal["move"]
    tier: Literal["instance-state"]
    migration_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: datetime
    instance: Identity
    source_runtime_id: str
    source: Runtime
    grant_key: str = Field(pattern=_HEX64)  # Ed25519, public
    requirements: Requirements
    environment: Environment | None
    usage: Usage
    # An approval that waits lives in a running turn, and an instance does not
    # move during one.
    pending_interventions: list[str] = Field(max_length=0)
    left_out: list[LeftOut]
    left_behind: list[str]
    accepted_findings: list[Finding]
    parts: list[Part]


class Runs(_Model):
    """The instance's run records, oldest first, and by run id the resolved
    environment some were launched with."""

    records: list[dict[str, Any]]
    environments: dict[str, dict[str, Any]]


Opener = Callable[[], BinaryIO]


def encode(model: BaseModel) -> bytes:
    return model.model_dump_json().encode()


def bundle_id(manifest: bytes) -> str:
    return hashlib.sha256(manifest).hexdigest()


def part(name: str, data: bytes) -> Part:
    return Part(name=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))


# ── Writing ───────────────────────────────────────────────────────────────────


def write(out: BinaryIO, manifest: bytes, parts: Mapping[str, bytes], blobs: Mapping[str, int],
          contents: Mapping[str, Opener]) -> None:
    """`parts` in the manifest's order; `blobs`: sha256 -> size."""
    _member(out, MANIFEST, manifest)
    for name, data in parts.items():
        _member(out, name, data)
    for sha256, size in blobs.items():
        out.write(_header(f"blobs/{sha256}", size))
        with contents[sha256]() as source:
            reader = Hashing(source, limit=size, where=f"blobs/{sha256}")
            reader.copy(out)
        if (reader.hexdigest(), reader.size) != (sha256, size):
            raise CannotCarry("a file changed while it was read; is something still running?")
        out.write(_padding(size))
    out.write(_END)


def _member(out: BinaryIO, name: str, data: bytes) -> None:
    out.write(_header(name, len(data)) + data + _padding(len(data)))


def _padding(size: int) -> bytes:
    return b"\0" * (-size % _BLOCK)


def _header(name: str, size: int) -> bytes:
    """The one tar header that a member of this name and size may have (ustar)."""
    def field(text: str, width: int) -> bytes:
        return text.encode().ljust(width, b"\0")

    before = (field(name, 100) + field("0000600", 8) + field("0000000", 8) * 2
              + field(f"{size:011o}", 12) + field("0" * 11, 12))
    after = (b"0" + field("", 100) + b"ustar\x0000" + field("", 32) * 2 + field("", 8) * 2
             + field("", 155) + field("", 12))
    checksum = sum(before) + sum(after) + 8 * ord(" ")
    return before + field(f"{checksum:06o}\0 ", 8) + after


# ── Reading ───────────────────────────────────────────────────────────────────


class Bundle:
    """A bundle file, checked against the id somebody trusted gave for it."""

    def __init__(self, source: BinaryIO, expected_id: str,
                 limits: Limits = DEFAULT_LIMITS) -> None:
        self._source, self._limits = source, limits
        raw = self._manifest()
        if bundle_id(raw) != expected_id:
            raise CannotCarry("this is not the bundle that was announced")
        self.id = expected_id
        self.manifest = manifest = _parse(Manifest, raw, MANIFEST)
        names = [listed.name for listed in manifest.parts]
        if names != [name for name in _PARTS if name in names] or RUNS not in names:
            raise CannotCarry("the parts are not the ones a bundle has")
        self.parts = {listed.name: self._part(listed) for listed in manifest.parts}
        self.runs = _parse(Runs, self.parts[RUNS], RUNS)
        _check_runs(self.runs, manifest.instance.name)
        self.files = _parse(Tree, self.parts[FILES], FILES) if FILES in self.parts else None

    def restore(self, directory: Path) -> None:
        """Reads the rest: every file, into `directory`, which must not exist."""
        made = Restore(self.files, directory, self._limits) if self.files else None
        for sha256, size in (self.files.blobs() if self.files else {}).items():
            self._expect(_header(f"blobs/{sha256}", size))
            made.blob(sha256, Slice(self._source, size))
            self._expect(_padding(size))
        if made:
            made.finish()
        self._expect(_END)
        if self._source.read(1):
            raise CannotCarry("there is something after the end of the bundle")

    def _manifest(self) -> bytes:
        header = self._read(_BLOCK)
        try:
            size = int(header[124:135], 8)
        except ValueError:
            raise CannotCarry("this is not a bundle") from None
        if not 0 <= size <= _MAX_JSON or header != _header(MANIFEST, size):
            raise CannotCarry("this is not a bundle")
        return self._padded(size)

    def _part(self, listed: Part) -> bytes:
        self._expect(_header(listed.name, listed.size))
        data = self._padded(listed.size)
        if hashlib.sha256(data).hexdigest() != listed.sha256:
            raise CannotCarry(f"{listed.name}: not what the manifest says")
        return data

    def _padded(self, size: int) -> bytes:
        data = self._read(size)
        self._expect(_padding(size))
        return data

    def _expect(self, wanted: bytes) -> None:
        if self._read(len(wanted)) != wanted:
            raise CannotCarry("the archive is not laid out as its manifest says")

    def _read(self, size: int) -> bytes:
        data = self._source.read(size)
        if len(data) != size:
            raise CannotCarry("the bundle ends too early")
        return data


def _parse[M: BaseModel](model: type[M], raw: bytes, where: str) -> M:
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        # Only places: pydantic's own text quotes the input.
        places = sorted({".".join(map(str, error["loc"])) or "(top)" for error in exc.errors()})
        raise CannotCarry(f"{where}: not valid at {', '.join(places[:5])}") from None


def _check_runs(runs: Runs, instance: str) -> None:
    ids = set()
    for given in runs.records:
        try:
            record = RunRecord.model_validate(given)
        except ValidationError:
            raise CannotCarry(f"{RUNS}: a run record is not valid") from None
        if lost := given.keys() - RunRecord.model_fields.keys():
            raise CannotCarry(f"{RUNS}: this version would drop {', '.join(sorted(lost))}")
        # The id becomes part of file names.
        if not (record.run_id.isascii() and record.run_id.isalnum() and len(record.run_id) == 32):
            raise CannotCarry(f"{RUNS}: a run id is not one")
        if record.status == "running" or not belongs_to(record, instance) or record.run_id in ids:
            raise CannotCarry(f"{RUNS}: run {record.run_id} does not belong in this bundle")
        ids.add(record.run_id)
    if not runs.environments.keys() <= ids:
        raise CannotCarry(f"{RUNS}: an environment of a run that is not in it")


def belongs_to(record: RunRecord, instance: str) -> bool:
    """A run without a name that used the history talked to `default`."""
    return (record.instance or (DEFAULT_INSTANCE if record.use_history else None)) == instance
