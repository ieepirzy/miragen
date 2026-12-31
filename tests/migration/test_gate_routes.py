"""Every way to start work for an instance: what an agent that has never moved notices of
the gate (nothing), and what the others are told."""

import asyncio
import builtins
import errno
import fcntl
import io
import json
import os
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

import miragen.app as app_module
from miragen.broker import get_broker
from miragen.harness.gateway import ToolGateway, approval_code
from miragen.migration import gate
from miragen.migration.errors import Busy
from miragen.migration.volume import Volume
from miragen.models import AgentProfile
from miragen.runs import RunStore
from miragen.schedules import ScheduleSpec, ScheduleStore

from .moves import OTHER_RUNTIME, record

PROFILE = {"name": "a", "mode": "interactive", "triggers": [{"type": "http"}],
           "approval_required": ["book"], "approval_mode": "queue", "approval_delivery": "async",
           "approval_timeout_s": 60, "spec": {"model": "test", "instructions": "x"}}


class Runtime:
    """The app with a model that answers at once, on a volume of its own."""

    def __init__(self, root: Path, client: AsyncClient) -> None:
        self.root, self.client, self.volume = root, client, Volume(root / "histories")
        self.worked, self.while_working = 0, lambda: None
        app_module._run_store = RunStore(root=root / "runs")
        app_module._schedule_store = ScheduleStore(root=root / "schedules")
        app_module._agent = Agent(FunctionModel(self._answer, stream_function=self._stream))

    def work(self) -> str:
        self.worked += 1
        self.while_working()
        return "done"

    def _answer(self, _messages, _info) -> ModelResponse:
        return ModelResponse(parts=[TextPart(self.work())])

    async def _stream(self, _messages, _info):
        yield self.work()
        await asyncio.sleep(0)
        self.while_working()
        yield "more"

    async def post(self, path: str, **body):
        return await self.client.post(path, json=body)

    async def outcome(self, way: str) -> dict:
        """All that a caller and the disk have to say about it."""
        done = await WAYS[way](self)
        await asyncio.gather(*app_module._background_tasks, return_exceptions=True)
        said = (done.status_code, done.text, done.headers.get("retry-after")) if hasattr(
            done, "status_code") else done
        runs = [(run.status, run.error) for run in app_module._run_store._iter_records()]
        files = {str(path.relative_to(self.root)): len(path.read_bytes().splitlines())
                 for path in sorted((self.root / "histories").glob("*")) if path.is_file()}
        same = re.sub(r"\d{8}-\d{6}-\w+|[0-9a-f]{8}(-[0-9a-f]{4}){3}-|[0-9a-f]{8,}|\d{4}-\d\d-\d\dT[\d:.]+Z?", "<id>",
                      repr((said, runs, files)).replace(str(self.root), "<root>"))
        return {"worked": self.worked, "told": same, "slots": app_module._active_runs,
                "busy": sorted(app_module._busy_instances)}


async def _fire(_runtime):
    return await app_module.run_agent_scheduled("hi", trigger="cron", instance="alpha")


async def _managed(_runtime):
    app_module._schedule_store.upsert(
        "nightly", schedule=ScheduleSpec(every_s=600), prompt="hi", instance="alpha")
    await app_module._run_managed_schedule("nightly")


async def _rotate(runtime):
    async def rotate(_name):
        return {"seq": runtime.work()}

    app_module._harness = SimpleNamespace(rotate=rotate)
    return await runtime.post("/instances/alpha/rotate")


async def _delete(runtime):
    async def forget(_name):
        return [runtime.work()]

    app_module._harness = SimpleNamespace(forget=forget, name="other")
    return await runtime.client.delete("/instances/alpha")


async def _approve(runtime, *, instance="alpha", run_id=None):
    if run_id is None:
        run_id = app_module._run_store.start(agent_name="a", trigger="http", prompt="asks", instance=instance).run_id

    def book() -> str:
        """Book."""
        return runtime.work()

    gateway = ToolGateway(app_module._profile, runtime_tools=[book])
    with gateway.turn(instance, run_id):
        said = await gateway.call_tool("book", {}, instance=instance)
    code = json.loads(said.content[0].text)["code"]
    [runtime.asked] = [p.request.request_id for p in get_broker().pending()
                       if approval_code(p.request.request_id) == code]
    return await runtime.post(f"/approvals/{runtime.asked}", approved=True)


WAYS = {
    "run": lambda r: r.post("/run", prompt="hi", instance="alpha"),
    "run with history": lambda r: r.post("/run", prompt="hi", instance="alpha", use_history=True),
    "run/async": lambda r: r.post("/run/async", prompt="hi", instance="alpha", use_history=True),
    "run/stream": lambda r: r.post("/run/stream", prompt="hi", instance="alpha", use_history=True),
    "runs": lambda r: r.post("/runs", prompt="hi", instance="alpha", idempotency_key="k", use_history=True),
    "turns": lambda r: r.post("/instances/alpha/turns", prompt="hi", idempotency_key="k"),
    "trigger of the profile": _fire,
    "managed schedule": _managed,
    "rotate": _rotate,
    "delete": _delete,
    "approved call": _approve,
}
# Of these, only what is in WAYS works on a conversation.
ROUTES = {
    "/run", "/run/async", "/run/stream", "/runs", "/instances/{name}/turns", "/instances/{name}/rotate",
    "/instances/{name}", "/approvals/{request_id}",
    # Nothing starts here:
    "/runs/{run_id}/abandon", "/runs/{run_id}/resume", "/runs/{run_id}/publications", "/profiles/resolve",
    "/credentials/model", "/schedules/{name}", "/inbox/ack",
}


def test_every_route_that_could_start_work_is_known_here():
    there = {route.path for route in app_module.app.routes
             if getattr(route, "methods", None) and route.methods & {"POST", "PUT", "PATCH", "DELETE"}}
    assert there == ROUTES


@pytest.fixture
async def start(tmp_path, monkeypatch):
    for name, value in (("_profile", AgentProfile.model_validate(PROFILE)), ("_agent", None), ("_harness", None),
                        ("_run_store", None), ("_schedule_store", None)):
        monkeypatch.setattr(app_module, name, value)

    transport = ASGITransport(app=app_module.app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        def start(name: str = "one", *, has_talked: bool = False) -> Runtime:
            (tmp_path / name).mkdir()
            monkeypatch.setattr(app_module, "HISTORIES_DIR", tmp_path / name / "histories")
            app_module._harness = None
            app_module._active_runs = 0
            app_module._busy_instances.clear()
            runtime = Runtime(tmp_path / name, client)
            if has_talked:  # with the version before this one: no .migration
                runtime.volume.histories.mkdir()
                (runtime.volume.histories / "alpha.json").write_text("[]")
                (runtime.volume.histories / "alpha.runs.jsonl").write_text('{"run_id": "old"}\n')
            return runtime
        yield start


# ── An instance that has never moved ──────────────────────────────────────────


def _fails(monkeypatch, code: int, where: str) -> None:
    """Whatever would change something below a directory called `where` fails with `code`.
    A file that is there already can still be opened, as on a full disk."""
    def broken(path) -> bool:
        return isinstance(path, (str, os.PathLike)) and where in Path(path).parts

    def failing(real, changes):
        def call(path, *args, **more):
            if broken(path) and changes(path, *args):
                raise OSError(code, os.strerror(code), str(path))
            return real(path, *args, **more)
        return call

    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT
    monkeypatch.setattr(os, "open", failing(os.open, lambda path, flags=0, *_: flags & writes and (
        code != errno.ENOSPC or not os.path.exists(path))))
    for module in (io, builtins):
        monkeypatch.setattr(module, "open", failing(open, lambda path, mode="r", *_: set(mode) & set("wax+")))
    monkeypatch.setattr(os, "mkdir", failing(os.mkdir, lambda *_: True))
    monkeypatch.setattr(os, "unlink", failing(os.unlink, lambda *_: code in (errno.EROFS, errno.EACCES)))


def _no_locks(monkeypatch, code: int | None) -> None:
    def flock(_fd, _how):
        if code is not None:
            raise OSError(code, os.strerror(code))
    monkeypatch.setattr(fcntl, "flock", flock)


VOLUMES = {
    "whole": lambda _: None,
    "read-only": lambda m: _fails(m, errno.EROFS, "histories"),
    "full": lambda m: _fails(m, errno.ENOSPC, "histories"),
    "of another user": lambda m: _fails(m, errno.EACCES, "histories"),
    "full, but for the conversation": lambda m: _fails(m, errno.ENOSPC, ".migration"),
    "without locks": lambda m: _no_locks(m, errno.ENOLCK),
    "whose locks do nothing": lambda m: _no_locks(m, None),
    "and no file descriptor left for the lock": lambda m: _fails(m, errno.EMFILE, ".migration"),
}


@pytest.mark.parametrize("has_talked", [False, True], ids=["new", "old volume"])
@pytest.mark.parametrize("volume", VOLUMES)
@pytest.mark.parametrize("way", WAYS)
async def test_nothing_is_different_for_an_instance_that_has_never_moved(
        way, volume, has_talked, start, monkeypatch):
    results = []
    for there in (True, False):
        with monkeypatch.context() as patched:
            if not there:
                patched.setattr(gate, "enter", lambda *_: lambda: None)
            runtime = start("with" if there else "without", has_talked=has_talked)
            VOLUMES[volume](patched)
            results.append(await runtime.outcome(way))
    assert results[0] == results[1]
    assert results[0]["worked"] == 1 and results[0]["slots"] == 0 and not results[0]["busy"]


async def test_all_that_is_new_on_the_volume_is_one_empty_file_for_the_lock(start):
    runtime = start()
    await runtime.outcome("turns")
    await runtime.outcome("run")
    await runtime.outcome("delete")
    [lock] = [path for path in runtime.volume.root.rglob("*") if path.is_file()]
    assert lock == runtime.volume.root / "locks" / "alpha.lock" and lock.stat().st_size == 0
    # A process of another user can see that there is no record.
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o755 for path in (runtime.volume.root, lock.parent))


async def test_a_run_without_an_instance_asks_nothing(start):
    runtime = start()
    assert (await runtime.post("/run", prompt="hi")).status_code == 200
    assert not runtime.volume.histories.exists()


@pytest.mark.parametrize("way", WAYS)
async def test_the_lock_is_held_while_the_work_runs_and_not_longer(way, start):
    runtime, seen = start(), []

    def try_to_move():
        with pytest.raises(Busy), runtime.volume.exclusive("alpha"):
            pass
        with runtime.volume.exclusive("beta"):  # another instance is another lock
            seen.append(way)

    runtime.while_working = try_to_move
    # Also between two pieces of a stream, and until what came of it is written down.
    finish = app_module._run_store.finish
    app_module._run_store.finish = lambda *args, **more: (try_to_move(), finish(*args, **more))[1]
    assert (await runtime.outcome(way))["worked"] == 1
    assert len(seen) == {"run/stream": 3, "rotate": 1, "delete": 1, "approved call": 1}.get(way, 2)
    with runtime.volume.exclusive("alpha"):
        pass


@pytest.mark.parametrize("way", WAYS)
async def test_the_lock_is_given_back_when_the_work_fails(way, start):
    runtime = start()
    runtime.while_working = lambda: 1 / 0
    await runtime.outcome(way)
    assert runtime.worked == 1
    with runtime.volume.exclusive("alpha"):
        pass
    assert app_module._active_runs == 0 and not app_module._busy_instances


async def test_an_approved_call_has_a_lock_of_its_own_beside_a_turn(start):
    runtime = start()
    turn_ends = app_module._acquire_run_slot("alpha")

    def end_the_turn_and_try_to_move():
        turn_ends()
        with pytest.raises(Busy), runtime.volume.exclusive("alpha"):
            pass

    runtime.while_working = end_the_turn_and_try_to_move
    done = await _approve(runtime)
    assert done.json()["outcome"]["ok"] and runtime.worked == 1


# ── One that has ──────────────────────────────────────────────────────────────


def _unclear(volume: Volume) -> None:
    """It says that the instance is somewhere else, and not where."""
    there = record("handed_over")
    volume.write(there.model_copy(update={"move": there.move.model_copy(update={"accepted": None})}))


@pytest.mark.parametrize("state", ["handed_over", "suspended", "prepared", "unclear"])
@pytest.mark.parametrize("way", WAYS)
async def test_nothing_runs_for_an_instance_that_may_not_run_here(way, state, start, caplog):
    runtime = start(has_talked=True)
    _unclear(runtime.volume) if state == "unclear" else runtime.volume.write(record(state))
    before = {path: path.read_bytes() for path in runtime.root.rglob("*") if path.is_file()}
    code = {"handed_over": "instance_moved", "unclear": "instance_unclear",
            "prepared": "instance_waiting", "suspended": "instance_suspended"}[state]

    done = await WAYS[way](runtime)
    began = [run.prompt for run in app_module._run_store._iter_records()]
    assert runtime.worked == 0 and began == (["asks"] if way == "approved call" else [])
    assert app_module._active_runs == 0 and not app_module._busy_instances
    if way == "trigger of the profile":
        assert done is app_module.SkippedRun.NOT_HERE
    elif way != "managed schedule":
        assert done.status_code == (503 if code == "instance_suspended" else 409)
        assert done.headers.get("retry-after") == ("30" if code == "instance_suspended" else None)
        detail = done.json()["detail"]
        assert detail["error"] == code and "alpha" in detail["message"]
        assert detail.get("runtime_id") == (OTHER_RUNTIME if state == "handed_over" else None)
    assert "instance 'alpha'" in caplog.text  # also for whoever reads only the log
    after = {path: path.read_bytes() for path in runtime.root.rglob("*") if path.is_file()}
    assert {path for path in after if after[path] != before.get(path)} - set(runtime.root.glob("runs/*")) <= {
        runtime.root / "schedules/nightly.json", runtime.volume.lock_path("alpha")}
    with runtime.volume.exclusive("alpha"):  # it let go of the lock
        pass


async def test_the_conversation_without_a_name_is_an_instance_too(start):
    runtime = start()
    runtime.volume.write(record("handed_over", "default"))
    for path in ("/run", "/run/async", "/run/stream", "/runs"):
        done = await runtime.post(path, prompt="hi", use_history=True, idempotency_key="k")
        assert done.status_code == 409 and done.json()["detail"]["error"] == "instance_moved"
    assert runtime.worked == 0


async def test_a_launch_that_is_known_already_is_answered_after_a_move_too(start):
    runtime = start()
    first = (await runtime.post("/instances/alpha/turns", prompt="hi", idempotency_key="k")).json()
    await asyncio.gather(*app_module._background_tasks)
    runtime.volume.write(record("handed_over"))
    again = await runtime.post("/instances/alpha/turns", prompt="hi", idempotency_key="k")
    assert again.status_code == 200 and again.json()["turn_id"] == first["turn_id"] and again.json()["duplicate"]


async def test_a_call_that_cannot_run_stays_in_the_queue_and_can_be_denied(start):
    runtime = start()
    runtime.volume.write(record("suspended"))
    assert (await _approve(runtime)).status_code == 503
    answer = await runtime.post(f"/approvals/{runtime.asked}", approved=False)
    assert answer.status_code == 200 and json.loads(answer.text)["outcome"]["approved"] is False
    assert runtime.worked == 0


async def test_a_call_of_a_run_without_history_is_one_of_the_instance_that_ran(start):
    """The harnesses name such a run after itself."""
    runtime = start()
    ran = app_module._run_store.start(agent_name="a", trigger="http", prompt="hi", instance="alpha")
    other = app_module._run_store.start(agent_name="a", trigger="http", prompt="hi", instance=None)
    runtime.volume.write(record("handed_over"))
    refused = await _approve(runtime, instance=f"run-{ran.run_id}", run_id=ran.run_id)
    assert refused.status_code == 409 and runtime.worked == 0
    assert (await _approve(runtime, instance=f"run-{other.run_id}", run_id=other.run_id)).status_code == 200
    assert runtime.worked == 1
    assert [path.name for path in (runtime.volume.root / "locks").iterdir()] == ["alpha.lock"]


@pytest.mark.parametrize("instance", ["alpha", "run-gone", "../x"])
async def test_a_call_of_a_run_that_nobody_remembers_runs_only_where_nothing_has_moved(start, instance):
    runtime = start()
    gate.enter(runtime.volume, "other")()
    assert (await _approve(runtime, instance=instance, run_id="gone")).status_code == 200 and runtime.worked == 1
    # A name that no instance can have gets no lock, and no file outside of `locks` either.
    locks = {path.name for path in runtime.root.rglob("*.lock")} - {"other.lock"}
    assert locks == (set() if instance == "../x" else {f"{instance}.lock"})

    runtime.volume.write(record("active", "beta"))
    refused = await _approve(runtime, instance=instance, run_id="gone")
    assert refused.status_code == 409 and runtime.worked == 1
    detail = refused.json()["detail"]
    assert detail["error"] == "instance_unclear" and "the record of run gone... is gone" in detail["message"]
    assert detail["run_id"] == "gone"  # whole only here: in the text it would look like a key
    assert (await runtime.post(f"/approvals/{runtime.asked}", approved=False)).status_code == 200


async def test_a_call_from_a_harness_between_two_turns_is_one_of_the_instance_that_it_names(start):
    """Codex and Grok Build. The run store never has such a run."""
    runtime = start()
    runtime.volume.write(record("handed_over", "beta"))
    assert (await _approve(runtime, run_id="maintenance-0a1b2c3d4e5f")).status_code == 200 and runtime.worked == 1
    refused = await _approve(runtime, instance="beta", run_id="maintenance-0a1b2c3d4e5f")
    assert refused.status_code == 409 and refused.json()["detail"]["error"] == "instance_moved"


async def test_an_instance_that_came_back_runs(start):
    runtime = start()
    runtime.volume.write(record("active"))
    assert (await runtime.outcome("turns"))["worked"] == 1
