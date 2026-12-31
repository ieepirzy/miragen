"""A session's log as a file: what is written, what is read back, who may write,
and what happens when a line cannot be written or something else changed it.

What a turn makes of it is tested with the turn."""

from __future__ import annotations

import contextlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from miragen.harness.native import log as logs
from miragen.harness.native.api import ToolCall
from miragen.harness.native.log import Log, Stopped


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "s"


def fail(error):
    raise error


def lines(log: Log) -> list[dict]:
    return [json.loads(line) for line in log.path.read_bytes().splitlines()]


def a_call(id="c1", **args) -> ToolCall:
    return ToolCall(id=id, name="pay", args=args)


def write_a_turn(log: Log, text: str = "go") -> None:
    log.append("turn", text=text, run_id="r1")
    log.entry("user", text)
    log.entry("assistant", "done", usage={"input_tokens": 10, "output_tokens": 5})
    log.append("end", reason="answer", spent_tokens=15)


@contextlib.contextmanager
def stops(reason: str, match: str | None = None):
    with pytest.raises(Stopped, match=match) as stopped:
        yield
    assert stopped.value.reason == reason, stopped.value


# ── written and read back ────────────────────────────────────────────────────

def test_a_log_is_read_back_as_it_was_written(folder):
    half = ToolCall(id="c2", name="pay", args=None, written="{")
    log = Log(folder, 7)
    log.append("setup", system="x", tools=[], plugins={})
    log.append("turn", run_id="r1", mirarun={"run_id": "m1"})
    first = log.entry("user", "höpö \u2028 \x85 \n höpö")  # characters some call line ends
    log.entry("assistant", "I pay.", calls=(a_call(amount=5), half),
              raw={"its": "own"}, raw_kind="p", usage={"input_tokens": 10, "output_tokens": 5})
    log.append("asked", id="c1", tool="pay", args={"amount": 5})
    log.append("started", id="c1", args={"amount": 5})
    log.append("left", id="c1")
    log.append("hook", plugin="p", hook="p", event="e", state="p/x", version=3, value=None)
    log.append("view", ids=[first], by="p")
    log.close()
    story = logs.read(log.path)
    for name, value in vars(story).items():
        assert value == getattr(log, name), name
    assert story.states == {"p/x": (3, None)} and story.mirarun == {"run_id": "m1"}
    assert story.entries[first].text == "höpö \u2028 \x85 \n höpö"
    [reply] = [e for e in story.entries.values() if e.role == "assistant"]
    assert reply.calls == (a_call(amount=5), half)
    assert story.raws == {reply.id: ({"its": "own"}, "p")}
    assert story.context_tokens == 15 and story.last_text == "I pay." and story.running
    assert story.open["c1"]["k"] == "left" and story.open["c1"]["args"] == {"amount": 5}
    assert [r["n"] for r in lines(log)] == list(range(1, story.n + 1))


def test_the_next_one_to_open_it_goes_on_where_it_ended(folder):
    log = Log(folder, 7)
    write_a_turn(log)
    digest = log.close()
    log = Log(folder, 7, digest=digest)
    assert (log.turns, log.running, log.generation, len(log.view)) == (1, False, 1, 2)
    write_a_turn(log)
    assert log.turns == 2 and len(log.view) == 4
    log.close()


def test_a_closed_log_takes_nothing(folder):
    log = Log(folder, 7)
    log.close()
    with stops("log_unwritable"):
        log.append("turn")


def test_what_is_no_json_is_not_written(folder):
    log = Log(folder, 7)
    deep: list = []
    for _ in range(logs.DEPTH_MAX + 40):
        deep = [deep]
    before = log.path.read_bytes()
    for value, error in ((float("nan"), ValueError), (deep, ValueError), (object(), TypeError)):
        with pytest.raises(error):
            log.append("state", state="p/x", version=1, value=value)
    assert log.path.read_bytes() == before
    log.append("turn", text="half a pair: \ud83d")  # which has no bytes
    log.close()
    assert logs.read(log.path).turns == 1


def test_nesting_has_a_limit_that_can_be_given():
    assert logs.dumps([[1]], 3) == "[[1]]"
    with pytest.raises(ValueError, match="nested deeper than 2"):
        logs.dumps([[1]], 2)


def test_a_call_id_is_used_once_in_a_session(folder):
    """Some providers number their calls anew in every reply, and a model can write
    an id that looks like one of ours, or one that has no bytes."""
    log = Log(folder, 7)
    at = log.n + 2
    log.entry("assistant", "", calls=(a_call("a"), a_call(f"a~{at}.1"), a_call("\ud83d")))
    second = log.entry("assistant", "", calls=(a_call("b"), a_call("a"), a_call("\ud83d")))
    assert second == at
    ids = [c.id for e in log.entries.values() for c in e.calls]
    assert ids == ["a", f"a~{at}.1", "?", "b", f"a~{at}.1~", f"?~{at}.2"]
    assert log.given == {f"a~{at}.1~": "a", f"?~{at}.2": "?"}
    log.close()


def test_a_changed_entry_is_a_new_line_and_the_old_one_stays(folder):
    log = Log(folder, 7)
    log.append("turn")
    reply = log.entry("assistant", "long", calls=(a_call(),), raw={}, raw_kind="p")
    result = log.entry("tool", "paid a lot", call_id="c1", tool="pay", ok=False)
    note = log.entry("note", "see", source="p")
    shorter = [log.edited(n, "short", "trim") for n in (reply, result, note)]
    assert log.view == [reply, result, note]  # an edited one joins with a `view` line only
    log.append("view", ids=shorter, by="trim")
    assert log.view == shorter and log.entries[reply].text == "long"
    changed = [log.entries[n] for n in shorter]
    assert changed[0].calls == (a_call(),) and shorter[0] not in log.raws
    assert (changed[1].call_id, changed[1].tool, changed[1].ok) == ("c1", "pay", False)
    assert changed[2].source == "p" and log.last_text == "long"
    log.close()


def test_the_view_before_an_edit_is_known_until_a_reply_has_come(folder):
    log = Log(folder, 7)
    first, second = log.entry("user", "one"), log.entry("user", "two")
    log.append("view", ids=[second], by="p")
    log.append("view", ids=[second], by="q")
    third = log.entry("user", "three")
    assert log.view == [second, third] and log.before_edit == [first, second, third]
    log.append("view", ids=log.before_edit, by="undo")
    assert log.view == [first, second, third] and log.before_edit is None
    log.append("view", ids=[third], by="p")
    log.entry("assistant", "ok")
    assert log.before_edit is None
    log.close()


# ── who still has to hear how something ended ────────────────────────────────

def test_a_hook_that_failed_is_owed_the_end_of_a_call_and_of_a_turn(folder):
    log = Log(folder, 7)
    log.append("turn", run_id="r1")
    log.append("asked", id="c1", tool="pay", args={"amount": 5})
    log.append("ended", id="c1", outcome="ok")
    log.append("hook", plugin="p", hook="heard-it", event="tool.finished", call="c1")
    log.append("failed", plugin="p", hook="failed", event="tool.finished", call="c1")
    call = log.entry("tool", "paid", call_id="c1", tool="pay")
    log.append("failed", plugin="p", hook="failed", event="turn.finished")
    turn = log.append("end", reason="answer", spent_tokens=3)
    assert log.open == {} and set(log.owed) == {call, turn}
    assert log.owed[call].hooks == {"failed"} and log.owed[call].event == "tool.finished"
    assert {k: log.owed[call].about[k] for k in ("run_id", "call_id", "args", "outcome")} == {
        "run_id": "r1", "call_id": "c1", "args": {"amount": 5}, "outcome": "ok"}
    assert log.owed[turn].about["reason"] == "answer"
    log.append("hook", plugin="p", hook="failed", event="tool.finished", of=call)
    log.append("heard", hook="failed", of=call)
    assert set(log.owed) == {turn}
    log.close()
    assert set(logs.read(log.path).owed) == {turn}


# ── a process that dies, a disk that is full ─────────────────────────────────

def test_half_a_line_at_the_end_is_dropped(folder):
    log = Log(folder, 7)
    write_a_turn(log)
    log.close()
    whole = log.path.read_bytes()
    log.path.write_bytes(whole + b'{"n":99,"k":"en')
    assert logs.read(log.path).turns == 1
    Log(folder, 7).close()
    assert log.path.read_bytes() == whole


@contextlib.contextmanager
def full_disk(path, room):
    """Writes to a file fail when it is `room` bytes longer than `path` is now."""
    before = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (path.stat().st_size + room, before[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, before)


@pytest.mark.parametrize("cut_back", [True, False])
def test_a_line_that_cannot_be_written_has_no_effect(folder, monkeypatch, cut_back):
    log = Log(folder, 7)
    write_a_turn(log)
    whole, n = log.path.read_bytes(), log.n
    with full_disk(log.path, 20), monkeypatch.context() as patch:
        if not cut_back:
            patch.setattr(logs.os, "ftruncate", lambda fd, size: fail(OSError(5, "I/O error")))
        with stops("log_unwritable", "File too large"):
            log.append("turn", text="x" * 100)
    assert log.n == n and log.turns == 1
    if cut_back:
        assert log.path.read_bytes() == whole
        log.append("turn")
        assert log.close() is not None
    else:  # nothing more is written, and what is in the file is not known
        with stops("log_unwritable"):
            log.append("turn")
        assert log.close() is None
        Log(folder, 7).close()  # which cuts it off
        assert log.path.read_bytes() == whole


@pytest.mark.parametrize("kind, synced", [("started", True), ("closed", True), ("ended", False)])
def test_a_line_that_must_not_be_forgotten_is_on_the_disk_first(folder, monkeypatch, kind, synced):
    log = Log(folder, 7)
    monkeypatch.setattr(logs.os, "fdatasync", lambda fd: fail(OSError(5, "I/O error")))
    with stops("log_unwritable") if synced else contextlib.nullcontext():
        log.append(kind, id="c1")
    assert (lines(log)[-1]["k"] == kind) is not synced
    log.close()


# ── one writer ───────────────────────────────────────────────────────────────

def test_a_second_one_is_told_that_it_is_in_use(folder):
    log = Log(folder, 7)
    with stops("in_use"):
        Log(folder, 7)
    with stops("in_use"):
        logs.rotate(folder, 7)
    log.close()
    Log(folder, 7).close()


HOLDS = """
import sys, time
from pathlib import Path
from miragen.harness.native.log import Log
log = Log(Path(sys.argv[1]), 7)
log.append("turn")
print("ready", flush=True)
time.sleep(60)
"""


def test_a_killed_process_lets_go_of_it(folder):
    process = subprocess.Popen([sys.executable, "-c", HOLDS, str(folder)], text=True,
                               stdout=subprocess.PIPE, cwd=Path(__file__).parent.parent)
    try:
        assert process.stdout.readline() == "ready\n"
        with stops("in_use"):
            Log(folder, 8)
    finally:
        process.send_signal(signal.SIGKILL)
        process.communicate()
    log = Log(folder, 8)
    assert (log.turns, log.running, log.generation) == (1, True, 2)
    log.close()


def test_a_child_that_was_forked_meanwhile_does_not_keep_it(folder):
    log = Log(folder, 7)
    child = os.fork()
    if not child:
        time.sleep(60)
        os._exit(0)
    try:
        log.close()
        Log(folder, 7).close()
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)


def test_the_process_that_started_last_has_it(folder):
    Log(folder, 7).close()
    log = Log(folder, 8)
    assert log.generation == 2
    log.close()
    before = log.path.read_bytes()
    with stops("taken_over", "generation 2"):
        Log(folder, 7)
    with stops("taken_over"):
        logs.rotate(folder, 7)
    assert log.path.read_bytes() == before and not [*folder.glob("*.changed")]


def test_a_session_that_moved_away_takes_nothing(folder):
    """Nobody writes the line yet (#177). Who reads it must obey."""
    log = Log(folder, 7)
    log.append("closed", generation=1)
    log.close()
    with stops("closed"):
        Log(folder, 8)
    with stops("closed"):
        logs.rotate(folder, 8)


def test_each_process_starts_with_a_higher_number_even_if_the_counter_is_lost(tmp_path):
    now = int(time.time())
    first, second = logs.next_start(tmp_path), logs.next_start(tmp_path)
    assert now <= first < second
    (tmp_path / "starts").write_text(f"{second + 1000}\n")  # a clock that ran ahead
    assert logs.next_start(tmp_path) == second + 1001
    (tmp_path / "starts").unlink()
    assert logs.next_start(tmp_path) >= first
    (tmp_path / "starts").write_text("junk")
    assert logs.next_start(tmp_path) >= first


# ── something else changed it ────────────────────────────────────────────────

@pytest.mark.parametrize("change", [
    lambda data: data.replace(b'"go"', b'"no"'),
    lambda data: data + b'{"n":99,"at":1,"k":"entry","role":"user","text":"x"}\n',
    lambda data: data[:data.rfind(b"\n", 0, -1) + 1],
    lambda data: b"nonsense\n" + data,
    lambda data: data + b'{"n":7,"at":1,"k":"view"}\n',
    lambda data: b""])
def test_a_changed_log_is_refused_until_it_is_rotated(folder, change):
    log = Log(folder, 7)
    write_a_turn(log)
    assert log.n == 6
    digest = log.close()
    changed = change(log.path.read_bytes())
    log.path.write_bytes(changed)
    for known in (digest, None):  # also by a process that did not know it before
        with stops("log_changed", "Rotate the session"):
            Log(folder, 7, digest=known)
    assert log.path.read_bytes() == changed
    assert logs.rotate(folder, 7) == 2
    log = Log(folder, 7)
    assert log.turns == 0 and log.path.name == "log-0002.jsonl"
    log.close()
    assert (folder / "log-0001.jsonl").read_bytes() == changed


def test_only_a_session_whose_folder_is_gone_starts_again(folder):
    """That is what deleting it does. A log that is only gone would let a guard
    that counts for the session start at zero."""
    log = Log(folder, 7)
    write_a_turn(log)
    digest = log.close()
    log.path.unlink()
    for known in (digest, None):  # said in the folder, so also after a restart
        with stops("log_changed", "Rotate the session"):
            Log(folder, 7, digest=known)
    assert logs.rotate(folder, 7) == 2
    digest = Log(folder, 7).close()
    shutil.rmtree(folder)
    log = Log(folder, 7, digest=digest)
    assert log.turns == 0 and log.path.name == "log-0001.jsonl"
    log.close()


def test_a_crash_in_a_rotation_leaves_the_old_log_or_a_new_one_that_works(folder, monkeypatch):
    log = Log(folder, 7)
    write_a_turn(log)
    log.path.write_bytes(b"nonsense\n")
    log.close()
    with stops("log_changed"):
        Log(folder, 7)
    monkeypatch.setattr(logs, "number", lambda path, was=logs.number: (
        fail(KeyboardInterrupt()) if (folder / "log-0002.jsonl").exists() else was(path)))
    with pytest.raises(KeyboardInterrupt):
        logs.rotate(folder, 7)  # right after the new log has its name
    log = Log(folder, 7)
    assert log.path.name == "log-0002.jsonl" and log.turns == 0
    log.close()


@pytest.mark.parametrize("change", [
    lambda path: path.write_bytes(path.read_bytes() + b"{}\n"),
    lambda path: path.unlink(),
    lambda path: (path.rename(path.with_suffix(".old")),
                  path.write_bytes(path.with_suffix(".old").read_bytes()))])
def test_a_change_while_it_is_open_is_found_with_the_next_line(folder, change):
    log = Log(folder, 7)
    change(log.path)
    with stops("log_changed", "while a turn was running"):
        log.append("turn")
    log.close()
    assert (folder / "log-0001.changed").exists()


def test_a_session_that_is_deleted_while_it_is_open_ends_and_starts_again(folder):
    log = Log(folder, 7)
    shutil.rmtree(folder)
    with stops("log_changed", "was deleted while a turn was running. The next message starts"):
        log.append("turn")
    digest = log.close()
    log = Log(folder, 7, digest=digest)
    assert log.turns == 0
    log.close()


def test_a_log_of_another_format_is_left_alone(folder, monkeypatch):
    with monkeypatch.context() as another_miragen:
        another_miragen.setattr(logs, "FORMAT", 2)
        Log(folder, 7).close()
    with stops("log_format", "has format 2; this miragen reads 1"):
        Log(folder, 7)
    assert not [*folder.glob("*.changed")]


@pytest.mark.parametrize("name", ["log-0001.jsonl", "lock"])
def test_a_link_is_not_followed(folder, tmp_path, name):
    Log(folder, 7).close()
    elsewhere = tmp_path / "elsewhere"
    (folder / name).rename(elsewhere)
    (folder / name).symlink_to(elsewhere)
    before = elsewhere.read_bytes()
    with pytest.raises(OSError, match="symbolic link"):
        Log(folder, 7)
    assert elsewhere.read_bytes() == before


# ── a rotation ───────────────────────────────────────────────────────────────

def test_a_rotation_keeps_the_old_log_the_owner_and_the_ids(folder):
    log = Log(folder, 7)
    log.append("turn", mirarun={"run_id": "m1"})
    log.append("state", state="p/x", version=1, value=5)
    log.close()
    old = log.path.read_bytes()
    assert logs.rotate(folder, 8) == 2
    assert [p.name for p in logs.log_files(folder)] == ["log-0001.jsonl", "log-0002.jsonl"]
    story = logs.read(logs.log_files(folder)[-1])
    assert (story.turns, story.states, story.mirarun) == (0, {}, {"run_id": "m1"})
    assert (story.generation, story.start) == (2, 8)
    assert log.path.read_bytes() == old


def test_a_rotation_that_fails_changes_nothing(folder, monkeypatch):
    log = Log(folder, 7)
    log.append("turn")
    digest = log.close()
    with monkeypatch.context() as patch:
        patch.setattr(logs.os, "fsync", lambda fd: fail(OSError(28, "No space left on device")))
        with pytest.raises(OSError):
            logs.rotate(folder, 7)
    log = Log(folder, 7, digest=digest)
    assert log.turns == 1
    log.close()
    assert logs.rotate(folder, 7) == 2


# ── saved texts ──────────────────────────────────────────────────────────────

def test_a_text_is_saved_beside_the_log_up_to_a_limit(folder):
    log = Log(folder, 7, files_max=100)
    assert log.save("0001-a.txt", "ä" * 20) is True
    assert log.save("0001-b.txt", "x" * 90) is False
    kept = (folder / "files" / "0001-b.txt").read_text()
    assert kept == "x" * 60 + "\n[cut: 30 more bytes are not kept]\n"
    log.close()
    log = Log(folder, 7, files_max=100)  # which counts what is there
    assert log.saved == 40 + len(kept) and log.save("0001-c.txt", "x") is False
    log.close()


def test_a_saved_text_that_outlived_its_line_does_not_stop_the_next_one(folder):
    """After a power loss: the file was written, the lines that name it were not."""
    log = Log(folder, 7)
    assert log.name_for(5) == "0001-00005"
    log.save("0001-00005.original.txt", "lost")
    assert log.name_for(5) == "0001-00005~" and log.name_for(50) == "0001-00050"
    (folder / "files" / "0001-00005~.txt").symlink_to("nothing")  # is no free name either
    assert log.name_for(5) == "0001-00005~~"
    log.close()


@pytest.mark.parametrize("there", ["a file", "a link"])
def test_a_saved_text_never_goes_over_something_else(folder, tmp_path, there):
    log = Log(folder, 7)
    target, other = folder / "files" / "a.txt", tmp_path / "other"
    other.write_text("before")
    if there == "a file":
        target.write_text("before")
    else:
        target.symlink_to(other)
    with stops("log_unwritable"):
        log.save("a.txt", "after")
    assert target.read_text() == "before"
    log.close()
