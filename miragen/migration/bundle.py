"""What an instance travels in (docs/design/instance-migration.md, "The bundle").

A plain tar: `manifest.json`, the parts it names, then file contents by hash. It leaves a runtime only
encrypted for its target, which happens elsewhere. The bundle's id is the sha256 of the manifest, and the manifest has the sha256 of
every part, so the id fixes all of it.

The reader trusts nothing but the id it was given. It does not interpret tar
headers: it works out from the manifest what each one has to be and compares. So
an archive cannot name a path, hold a link or a device, or expand.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, BinaryIO, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    FailFast,
    Field,
    ValidationError,
)

from miragen.migration.errors import CannotCarry, quoted
from miragen.migration.records import check_records
from miragen.migration.requirements import Few, Requirements, Runtime
from miragen.migration.secrets import SecretScan
from miragen.migration.streams import Hashing, Slice
from miragen.migration.tree import (
    MAX_ENTRIES,
    Captured,
    LeftOut,
    Restore,
    Tree,
    capture,
)
from miragen.models import INSTANCE_NAME_PATTERN

BUNDLE_FORMAT = "miragen/instance-bundle/v1"

MANIFEST = "manifest.json"
# In this order. The first two are the model tier's stored files, unchanged.
HISTORY = "conversation/history.json"
SAVES = "conversation/runs.jsonl"
RUNS = "runs.json"
STATE = "harness/state.json"  # what a harness keeps about the instance, as it wrote it
FILES = "files.json"
# The most bytes of each: a bundle is read into memory. A full store of run records,
# 200 with 1,000 model calls each, is 33 MiB and two million values.
_PARTS = {HISTORY: 64 << 20, SAVES: 16 << 20, RUNS: 64 << 20, STATE: 1 << 20, FILES: 64 << 20}
_MAX_MANIFEST = 1 << 20
# And the most values in one that is parsed: `[]` is two bytes here and sixty in memory.
_MAX_VALUES = 4_000_000

_BLOCK = 512
_END = b"\0" * (2 * _BLOCK)
_HEX64 = r"^[0-9a-f]{64}$"


class _Model(BaseModel):
    # A field this version does not know would otherwise be dropped in silence.
    model_config = ConfigDict(extra="forbid")


class Holder(_Model):
    """A runtime that owned the instance, and from which epoch on."""

    runtime_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    epoch: int


class Identity(_Model):
    name: str = Field(pattern=INSTANCE_NAME_PATTERN)
    uid: str = Field(pattern=r"^[0-9a-f]{32}$")
    epoch: int = Field(ge=2)  # the one the target will have
    holders: Few[Holder]


class Environment(_Model):
    """What the last run launched with an environment recorded about it."""

    run_id: str
    snapshot_sha256: str | None
    environment_id: str | None
    environment_revision: str | None


class Part(_Model):
    # Another part than these is one that this version would leave behind.
    name: Literal["conversation/history.json", "conversation/runs.jsonl", "runs.json",
                  "harness/state.json", "files.json"]
    sha256: str = Field(pattern=_HEX64)
    size: int = Field(ge=0)


class Manifest(_Model):
    format: Literal["miragen/instance-bundle/v1"]
    # Only its grant can start it: a second live copy has to be a fork, which is
    # another purpose with an identity of its own.
    purpose: Literal["move"]
    tier: Literal["instance-state"]
    migration_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: AwareDatetime
    instance: Identity
    source_runtime_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    source: Runtime
    grant_key: str = Field(pattern=_HEX64)  # Ed25519, public
    requirements: Requirements
    environment: Environment | None
    left_behind: Few[str]
    # Variables of the source, with the name inside (`X_KEYS: 'laptop'`), whose value is
    # in here: it stands next to a secret there and may be one too. Whoever fills this
    # has to cut it at the limit, or the target refuses the bundle.
    to_look_at: Few[str]
    parts: Few[Part]


class Runs(_Model):
    """The instance's run records, oldest first, and by run id the resolved
    environment some were launched with.

    `_check_runs` refuses unknown fields and environments that are no objects:
    pydantic would make an error object for each of a million."""

    model_config = ConfigDict(extra="allow")

    records: Annotated[list[dict[str, Any]], Field(max_length=10_000), FailFast()]
    environments: dict[str, Any]


class Files(_Model):
    """The instance's workspace: each path that travels, and each that does not."""

    tree: Tree
    left_out: Annotated[list[LeftOut], Field(max_length=MAX_ENTRIES), FailFast()]


def encode(model: BaseModel) -> bytes:
    return model.model_dump_json().encode()


def bundle_id(manifest: bytes) -> str:
    return hashlib.sha256(manifest).hexdigest()


def part(name: str, data: bytes) -> Part:
    if len(data) > _PARTS[name]:
        raise CannotCarry(f"{name}: {len(data)} bytes, and at most {_PARTS[name]} can travel")
    return Part(name=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))


# ── Writing ───────────────────────────────────────────────────────────────────


def write(out: BinaryIO, manifest: bytes, parts: Mapping[str, bytes],
          files: Captured | None = None) -> None:
    """`parts` in the manifest's order. `files`: what the part FILES lists."""
    _member(out, MANIFEST, manifest)
    for name, data in parts.items():
        _member(out, name, data)
    for sha256, size in (files.tree.blobs() if files else {}).items():
        out.write(_header(f"blobs/{sha256}", size))
        with files.open[sha256]() as source:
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
    """A bundle, checked against the id somebody trusted gave for it. One with `files`
    is read to its end, and checked to its end, by `restore`."""

    def __init__(self, source: BinaryIO, expected_id: str) -> None:
        self._source = source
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
        self.files = _parse(Files, self.parts[FILES], FILES) if FILES in self.parts else None
        if self.files is None:
            self._finish()

    def restore(self, directory: Path, private: Path) -> None:
        """Makes the workspace in `directory`, which must not exist yet. `private` as
        for tree.capture. After an error the directory is of no use."""
        if self.files is None:
            raise CannotCarry("this bundle has no workspace")
        made = Restore(self.files.tree, directory)
        for sha256, size in self.files.tree.blobs().items():
            self._expect(_header(f"blobs/{sha256}", size))
            made.blob(sha256, Slice(self._source, size))
            self._expect(_padding(size))
        made.finish()
        self._finish()
        if capture(directory, scan=SecretScan(), private=private).tree != self.files.tree:
            raise CannotCarry("the workspace does not come out as it is listed")

    def _finish(self) -> None:
        self._expect(_END)
        if self._source.read(1):
            raise CannotCarry("there is something after the end of the bundle")

    def _manifest(self) -> bytes:
        header = self._read(_BLOCK)
        try:
            size = int(header[124:135], 8)
        except ValueError:
            raise CannotCarry("this is not a bundle") from None
        if not 0 <= size <= _MAX_MANIFEST or header != _header(MANIFEST, size):
            raise CannotCarry("this is not a bundle")
        return self._padded(size)

    def _part(self, listed: Part) -> bytes:
        if listed.size > _PARTS[listed.name]:
            raise CannotCarry(f"{listed.name}: too large")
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
    if raw.count(b"[") + raw.count(b"{") + raw.count(b",") > _MAX_VALUES:
        raise CannotCarry(f"{where}: too many values")
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        # Only places: pydantic's own text quotes the input.
        places = {".".join(map(str, error["loc"])) or "(top)" for error in exc.errors()}
        raise CannotCarry(f"{where}: not valid at {quoted(sorted(places))}") from None


def _check_runs(runs: Runs, instance: str) -> None:
    if runs.model_extra:
        raise CannotCarry(f"{RUNS}: not valid at {quoted(sorted(runs.model_extra))}")
    try:
        ids = check_records(runs.records, instance)
    except CannotCarry as exc:
        raise CannotCarry(f"{RUNS}: {exc}") from None
    if not runs.environments.keys() <= ids:
        raise CannotCarry(f"{RUNS}: an environment of a run that is not in it")
    if not all(isinstance(environment, dict) for environment in runs.environments.values()):
        raise CannotCarry(f"{RUNS}: an environment that is not one")
