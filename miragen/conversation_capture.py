"""Keep a run's conversation for later evaluation (docs/design/conversation-capture.md).

MiraRun starts a run; Claude Code writes its session file; the harness deletes
it when a one-off run ends, and the container goes away sooner or later. When
the run's change turns out to have broken something, the conversation is gone.

So, when capture is on, every MiraRun-started Claude Code run's session is
copied as the run ends, redacted here (miragen/conversation_redaction.py) and
kept under its sha256 until whoever collects it (the spoke) has stored it.

- **Off unless a retention is set** (``MIRAGEN_CONVERSATION_RETENTION_DAYS``).
- **The guarantee starts at the hub.** What waits here lives and dies with the
  container; only once the hub has stored the bytes are they kept. How long is
  the hub's business: the days set here are only noted in the header.
- **Never fails or delays a run.** The run's ending is written first; the
  redaction is a separate low-priority process with a deadline.
- **Redacted or not at all.** Any doubt (a line that is not JSON, a leftover
  credential, a timeout) keeps nothing and says why.
- **Never silent.** The run record's ``conversation`` and the run's events
  say captured, stored, or why not. No reason ever carries content.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import parse_qsl, unquote, urlsplit

from miragen.conversation_check import Checker
from miragen.conversation_redaction import VERSION as REDACTION_VERSION
from miragen.conversation_redaction import SETTING_WORDS, Redactor, credential_name

logger = logging.getLogger("miragen.conversation_capture")

SCHEMA = "miragen/conversation/v1"
RETENTION_ENV = "MIRAGEN_CONVERSATION_RETENTION_DAYS"
MAX_BYTES_ENV = "MIRAGEN_CONVERSATION_MAX_BYTES"
DEFAULT_MAX_BYTES = 32 * 1024 * 1024
MAX_RETENTION_DAYS = 3650
# About 30 s per 15 MiB on a developer machine; a sandbox is slower.
REDACT_TIMEOUT_S = 600.0
# A live CLI may still be writing the turn's last lines when the turn ends.
QUIET_S = 1.0
QUIET_LIMIT_S = 15.0
# A redacted copy nobody collected goes after this long.
UNCOLLECTED_S = 24 * 3600.0
# A conversation in one of these is not settled yet.
OPEN_STATUSES = frozenset({"pending", "ready"})
SUPPORTED_HARNESSES = frozenset({"claude-code"})
# Where the engineer image and Docker keep credentials as files.
SECRET_DIRS = (Path("/run/engineer/secrets"), Path("/run/secrets"))
_USERINFO = re.compile(r"://([^/\s\"']+)@")
# Upper and lower case and digits, unbroken: no id, digest, version or word.
_LOOKS_RANDOM = re.compile(r"(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[\w+/=~-]{20,}")


@dataclass(frozen=True)
class CaptureSettings:
    retention_days: int
    max_bytes: int = DEFAULT_MAX_BYTES
    # A setting that cannot be read turns capture off, and each run says so.
    problem: str | None = None


def settings_from_env(env: Mapping[str, str] | None = None) -> CaptureSettings | None:
    env = os.environ if env is None else env
    days = (env.get(RETENTION_ENV) or "").strip()
    if not days:
        return None
    try:
        settings = CaptureSettings(int(days), int(env.get(MAX_BYTES_ENV) or DEFAULT_MAX_BYTES))
        if not 1 <= settings.retention_days <= MAX_RETENTION_DAYS or settings.max_bytes < 1:
            raise ValueError
    except ValueError:
        logger.error("%s or %s is not valid: no conversation is captured",
                     RETENTION_ENV, MAX_BYTES_ENV)
        return CaptureSettings(0, 0, problem="invalid_setting")
    return settings


def environment_secrets(env: Mapping[str, str] | None = None,
                        directories: Iterable[Path] = SECRET_DIRS) -> set[str]:
    """Every credential this container holds: by the name of its variable, by
    its place in a URL, by looking like one, or by the directory it is in."""
    env = os.environ if env is None else env
    found: set[str] = set()
    for name, value in env.items():
        value = value.strip()
        if "://" in value:
            found |= _url_secrets(value)
        elif value.startswith("/") or value.lower() in SETTING_WORDS:
            continue
        elif credential_name(name):
            found.add(value)
        elif credential_name(name.removesuffix("S")):  # MIRARUN_OPERATOR_TOKENS
            found |= {part.strip() for part in value.split(",") if not part.strip().isdigit()}
        elif _LOOKS_RANDOM.fullmatch(value):
            found.add(value)
    for directory in directories:
        with contextlib.suppress(OSError):
            for path in directory.iterdir():
                with contextlib.suppress(OSError, ValueError):
                    if path.is_file() and path.stat().st_size <= 64 * 1024:
                        text = path.read_text()
                        found |= {text, *text.splitlines()}
    return found


def _url_secrets(value: str) -> set[str]:
    """What is secret in the URLs of a value: not the host, which is all over
    a conversation and has to stay readable."""
    found = set()
    for match in _USERINFO.finditer(value):
        user, _, password = match.group(1).partition(":")
        secret = password or (user if len(user) >= 16 else "")
        if secret:
            found |= {secret, unquote(secret)}
    for _, secret in parse_qsl(urlsplit(value.split()[0]).query):
        if _LOOKS_RANDOM.fullmatch(secret):
            found.add(secret)
    return found


class CaptureFailed(Exception):
    """Nothing is stored. ``str()`` is a fixed reason word, never content."""


@dataclass
class RunCapture:
    """One run's capture, from its start until ``settle``."""

    run_id: str
    header: dict[str, Any]
    raw: Path
    max_bytes: int
    secrets: set[str] = field(default_factory=set, repr=False)
    problem: str | None = None
    session: Path | None = None
    _live: bool = False
    _shared: Callable[[], bool] = lambda: False

    def take(self, session: Path, *, leaving: bool,
             shared: Callable[[], bool] = lambda: False) -> None:
        """The harness hands over the session file. ``leaving``: it is about
        to be deleted, so it is copied now. ``shared``: whether the session
        holds anything but runs, a person's turns above all. Never raises."""
        self.session, self._live, self._shared = session, not leaving, shared
        if leaving and self.problem is None:
            try:
                copy_session(session, self.raw, self.max_bytes)
            except CaptureFailed as exc:
                self.problem = str(exc)
            except Exception as exc:
                logger.warning("copying the session of run %s failed: %s",
                               self.run_id, type(exc).__name__)
                self.problem = "copy_failed"

    async def copied(self) -> None:
        if self.problem:
            raise CaptureFailed(self.problem)
        if self.session is None:
            raise CaptureFailed("no_transcript")
        if self._live:
            if self._shared():
                raise CaptureFailed("shared_session")
            await _quiet(self.session)
            await asyncio.to_thread(copy_session, self.session, self.raw, self.max_bytes)
            # Asked again: a person's turn marks the session before it writes
            # its first line, so a copy that has any of it is seen here.
            if self._shared():
                raise CaptureFailed("shared_session")


async def _quiet(path: Path) -> None:
    deadline = time.monotonic() + QUIET_LIMIT_S
    size = -1
    while time.monotonic() < deadline:
        try:
            now = path.stat().st_size
        except OSError:
            raise CaptureFailed("no_transcript") from None
        if now == size:
            return
        size = now
        await asyncio.sleep(QUIET_S)


def copy_session(session: Path, raw: Path, max_bytes: int) -> None:
    """Copy the session file and its subagents' files into ``raw``. Links are
    never followed: the agent can write in that directory."""
    # The mode is for the last directory only, so the one above it comes first.
    raw.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw.mkdir(exist_ok=True, mode=0o700)
    side = session.with_suffix("")
    names = [(session, "session.jsonl")]
    if side.is_dir() and not side.is_symlink():
        names += [(p, str(p.relative_to(side))) for p in sorted(side.rglob("*.jsonl"))
                  if not any(q.is_symlink() for q in (p, *p.parents) if q.is_relative_to(side))]
    left = max_bytes
    for index, (source, name) in enumerate(names):
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            raise CaptureFailed("no_transcript") from None
        with os.fdopen(fd, "rb") as src:
            info = os.fstat(src.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CaptureFailed("not_a_file")
            left -= info.st_size
            if left < 0:
                raise CaptureFailed("too_large")
            target = raw / f"{index:04d}.jsonl"
            with open(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as dst:
                # No more than was counted, should the file still grow.
                dst.write(src.read(info.st_size))
        (raw / f"{index:04d}.name").write_text(name)


# ── the redaction process ────────────────────────────────────────────────────


def build(raw: Path, out: Path, header: dict[str, Any], secrets: Iterable[str],
          max_bytes: int) -> dict[str, Any]:
    """Write the redacted conversation to ``out``: a header line, then one
    line per session record. Returns its sha256 and size. Raises
    CaptureFailed, leaving nothing, when it cannot vouch for the result."""
    secrets = set(secrets)
    redactor, checker = Redactor(secrets), Checker(secrets)
    files, lines = [], []
    for index, path in enumerate(sorted(raw.glob("*.jsonl"))):
        records = 0
        with path.open(encoding="utf-8", errors="strict") as source:
            for line in source:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    raise CaptureFailed("unreadable_transcript") from None
                lines.append(_line({"file": index, "record": redactor.value(record)}))
                records += 1
        files.append({"name": redactor.text(path.with_suffix(".name").read_text()),
                      "records": records})
    if not lines:
        raise CaptureFailed("empty_transcript")
    head = {**redactor.value(header), "schema": SCHEMA, "redaction": REDACTION_VERSION,
            "files": files, "redactions": dict(sorted(redactor.counts.items()))}
    digest, size = hashlib.sha256(), 0
    try:
        with open(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as target:
            for line in (_line(head), *lines):
                if checker.remains(line) is not None:
                    raise CaptureFailed("redaction_incomplete")
                data = line.encode() + b"\n"
                size += len(data)
                if size > max_bytes:
                    raise CaptureFailed("too_large")
                digest.update(data)
                target.write(data)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return {"sha256": digest.hexdigest(), "bytes": size}


def _line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _worker() -> NoReturn:
    """``python -m miragen.conversation_capture``: the job on stdin (so no
    secret is on a command line), the outcome as one JSON object on stdout."""
    with contextlib.suppress(OSError):
        os.nice(10)
    try:
        job = json.load(sys.stdin)
        answer = build(Path(job["raw"]), Path(job["out"]), job["header"], job["secrets"],
                       job["max_bytes"])
    except CaptureFailed as exc:
        answer = {"reason": str(exc)}
    except UnicodeDecodeError:
        answer = {"reason": "unreadable_transcript"}
    except BaseException:
        answer = {"reason": "redaction_failed"}
    print(json.dumps(answer))
    sys.exit(0)


async def redact(raw: Path, out: Path, header: dict[str, Any], secrets: Iterable[str],
                 max_bytes: int, *, timeout: float) -> dict[str, Any]:
    process = await asyncio.create_subprocess_exec(
        # -P: never import from the working directory, which the agent may write.
        sys.executable, "-P", "-m", "miragen.conversation_capture",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        # The secrets it needs come on stdin; it inherits no others.
        env={k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "PYTHONPATH")})
    job = json.dumps({"raw": str(raw), "out": str(out), "header": header,
                      "secrets": sorted(secrets), "max_bytes": max_bytes}).encode()
    try:
        async with asyncio.timeout(timeout):
            stdout, _ = await process.communicate(job)
    except BaseException as exc:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        out.unlink(missing_ok=True)
        if isinstance(exc, TimeoutError):
            raise CaptureFailed("redaction_timed_out") from None
        raise
    try:
        answer = json.loads(stdout)
    except ValueError:
        answer = {}
    if "sha256" not in answer:
        out.unlink(missing_ok=True)
        raise CaptureFailed(answer.get("reason") or "redaction_failed")
    return answer


# ── the app's side ───────────────────────────────────────────────────────────


class ConversationCaptures:
    """Capture for one agent. ``store`` is its RunStore; ``emit(run_id,
    event)`` appends to the run's events; ``observe(run_id, state)`` reports
    each outcome to telemetry."""

    def __init__(self, store: Any, settings: CaptureSettings, *,
                 emit: Callable[[str, dict], None],
                 observe: Callable[[str, dict], None] = lambda _run, _state: None):
        self.store, self.settings = store, settings
        self._emit, self._observe = emit, observe
        self.root = Path(store.root) / "conversations"
        self._one_at_a_time = asyncio.Lock()

    def begin(self, record: Any, *, harness: str | None,
              secrets: Iterable[str] = ()) -> RunCapture | None:
        """The run's capture, or None when it is not one to keep: only a run
        MiraRun started, never a person's own session."""
        provenance = getattr(record, "provenance", None)
        refs = getattr(provenance, "mirarun", None)
        if not isinstance(refs, dict) or not refs.get("run_id"):
            return None
        capture = RunCapture(
            run_id=record.run_id, raw=self.root / f"{record.run_id}.raw",
            max_bytes=self.settings.max_bytes,
            header={"run_id": record.run_id, "mirarun": dict(refs), "agent": record.agent_name,
                    "harness": harness, "retention_days": self.settings.retention_days},
            secrets={*environment_secrets(), *secrets})
        if self.settings.problem:
            capture.problem = self.settings.problem
        elif harness not in SUPPORTED_HARNESSES:
            capture.problem = "harness_not_supported"
        # Saved with the run, so its record says from the start that one is due.
        record.conversation = {"status": "pending"}
        self.store.save(record)
        return capture

    async def settle(self, capture: RunCapture) -> None:
        """After the run has ended: redact and keep, or say why not."""
        out = self.path(capture.run_id)
        try:
            # Copied before waiting for a turn to redact: the session may go on.
            await capture.copied()
            async with self._one_at_a_time:
                record = self.store.get(capture.run_id)
                if record is not None:
                    capture.header.update(
                        model=record.model, status=record.status,
                        started_at=record.started_at.isoformat(),
                        finished_at=record.finished_at and record.finished_at.isoformat())
                found = await redact(capture.raw, out, capture.header, capture.secrets,
                                     capture.max_bytes, timeout=REDACT_TIMEOUT_S)
        except CaptureFailed as exc:
            self._set(capture.run_id, "failed", reason=str(exc))
        except asyncio.CancelledError:
            self._set(capture.run_id, "failed", reason="interrupted")
            raise
        except Exception as exc:
            logger.warning("capturing run %s failed: %s", capture.run_id, type(exc).__name__)
            self._set(capture.run_id, "failed", reason="capture_failed")
        else:
            self._set(capture.run_id, "ready", schema=SCHEMA,
                      retention_days=self.settings.retention_days, **found)
            self._drop_later(UNCOLLECTED_S)
        finally:
            capture.secrets.clear()
            shutil.rmtree(capture.raw, ignore_errors=True)
            self.drop_uncollected()

    def path(self, run_id: str) -> Path:
        return self.root / f"{run_id}.jsonl"

    def collected(self, run_id: str, *, stored: bool, reason: str | None = None,
                  sha256: str | None = None) -> bool:
        """What became of a captured conversation, from whoever stores it.
        False when there is none waiting, or not this one."""
        record = self.store.get(run_id)
        state = record.conversation if record is not None else None
        if not state or state.get("status") not in OPEN_STATUSES:
            return False
        if (stored or sha256 is not None) and state.get("sha256") != sha256:
            return False
        kept = {k: v for k, v in state.items() if k != "status"}
        if stored:
            self._set(run_id, "stored", **kept)
        else:
            self._set(run_id, "not_stored", **{**kept, "reason": reason or "unknown"})
        self.path(run_id).unlink(missing_ok=True)
        return True

    def sweep(self) -> None:
        """At start-up: what an ended process left half done is dropped."""
        for raw in self.root.glob("*.raw"):
            shutil.rmtree(raw, ignore_errors=True)
        for record in list(self.store._iter_records()):
            if (record.conversation or {}).get("status") == "pending":
                self.path(record.run_id).unlink(missing_ok=True)
                self._set(record.run_id, "failed", reason="interrupted")
        self.drop_uncollected()
        for path in self.root.glob("*.jsonl"):
            with contextlib.suppress(OSError):
                self._drop_later(path.stat().st_mtime + UNCOLLECTED_S - time.time())

    def _drop_later(self, delay: float) -> None:
        """An agent with nothing more to do drops an uncollected copy, too."""
        with contextlib.suppress(RuntimeError):  # no loop: nothing runs here
            asyncio.get_running_loop().call_later(max(0.0, delay) + 1.0, self.drop_uncollected)

    def drop_uncollected(self) -> None:
        for path in self.root.glob("*.jsonl"):
            with contextlib.suppress(OSError):
                if time.time() - path.stat().st_mtime > UNCOLLECTED_S:
                    if not self.collected(path.stem, stored=False, reason="not_collected"):
                        path.unlink(missing_ok=True)

    def _set(self, run_id: str, status: str, **details: Any) -> None:
        state = {"status": status, **details}
        try:
            record = self.store.get(run_id)
            if record is not None:
                self.store.annotate(record, conversation=state)
            event = {"ready": "captured", "stored": "stored"}.get(status, "failed")
            self._emit(run_id, {"type": f"conversation.{event}", "conversation": state})
            if event == "failed":
                logger.warning("the conversation of run %s was not kept: %s",
                               run_id, details.get("reason"))
            self._observe(run_id, state)
        except Exception as exc:
            logger.error("recording the conversation state of run %s failed: %s",
                         run_id, type(exc).__name__)


if __name__ == "__main__":
    _worker()
