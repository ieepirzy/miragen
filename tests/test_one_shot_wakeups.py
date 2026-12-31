"""A wake-up booked for one point in time whose run can't start then (the
daily budget is spent, the instance is busy) is tried again, not lost."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from functools import partial

import pytest
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

import miragen.app as app_module
from miragen.migration.volume import Volume
from miragen.models import AgentProfile, RunUsage
from miragen.runs import RunStore
from miragen.runtime_tools.scheduling import SchedulingBackend, build_scheduling_tools
from miragen.schedules import ScheduleSpec, ScheduleStore

from .migration import moves

NAME = "check"
JOB = f"managed:{NAME}"


def now() -> datetime:
    return datetime.now(timezone.utc)


def next_reset() -> datetime:
    return now().replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)


class World:
    """An agent with 100 tokens a day, its scheduler and its scheduling tools."""

    def __init__(self, tmp_path, monkeypatch):
        self.asked: list[str] = []
        self.told: list[str] = []
        self.during_run = None
        self.runs = RunStore(root=tmp_path / "runs")
        self.schedules = ScheduleStore(root=tmp_path / "schedules")
        self.scheduler = AsyncIOScheduler()
        self.set = lambda name, value: monkeypatch.setattr(app_module, name, value)
        for name, value in {
            "HISTORIES_DIR": tmp_path / "histories", "_harness": None, "_run_store": self.runs,
            "_schedule_store": self.schedules, "_scheduler": self.scheduler,
            "_agent": Agent(FunctionModel(self.answer)),
            "registered_handlers": lambda: {"phone": self.tell},
        }.items():
            self.set(name, value)
        self.set("_profile", AgentProfile.model_validate({
            "name": "a", "mode": "hybrid", "triggers": [{"type": "http"}],
            "spec": {"model": "test", "instructions": "hi"},
            "on_complete": {"notify": "phone"},
            "limits": {"tokens_per_day": 100, "on_exceeded": "notify"}}))
        backend = SchedulingBackend(self.schedules, app_module._reconcile_managed_job,
                                    app_module._drop_managed_job, app_module._next_fire_at)
        self.wakeup, self.list, self.cancel = build_scheduling_tools(
            backend, lambda: None, lambda: "chat")

    async def answer(self, messages, _info):
        self.asked.append(messages[-1].parts[-1].content)
        if self.during_run is not None:
            await self.during_run()
        return ModelResponse(parts=[TextPart("ok")])

    async def tell(self, _agent, message):
        self.told.append(message)

    async def book(self, **when) -> None:
        booked = json.loads(await self.wakeup("Check the deploy.", name=NAME, **when))
        assert booked["status"] == "accepted", booked

    async def change(self, **fields) -> None:
        """Somebody changes the booking through the API."""
        booked = self.schedules.get(NAME)
        body = {**booked.model_dump(mode="json"), "expected_version": booked.version, **fields}
        async with AsyncClient(transport=ASGITransport(app=app_module.app),
                               base_url="http://test") as c:
            assert (await c.put(f"/schedules/{NAME}", json=body)).status_code == 200

    def spend(self, tokens: int):
        run = self.runs.start(agent_name="a", trigger="http", prompt="earlier")
        self.runs.finish(run, status="succeeded",
                         usage=RunUsage(requests=1, input_tokens=tokens, output_tokens=0))
        return run

    def day_passes(self) -> None:
        """What was spent was spent yesterday."""
        for record in list(self.runs._iter_records()):
            self.runs._path_for(record).unlink()
            self.runs.save(record.model_copy(
                update={"started_at": record.started_at - timedelta(days=1)}))

    def next_fire(self) -> datetime | None:
        job = self.scheduler.get_job(JOB)
        return job.next_run_time if job is not None else None

    def earlier(self, what: str, days: int) -> None:
        put_off = self.scheduler.get_job(JOB).kwargs
        moved = put_off[what] - timedelta(days=days)
        self.scheduler.modify_job(JOB, kwargs={**put_off, what: moved})

    def waited(self, days: int) -> None:
        """It was first tried that much earlier."""
        self.earlier("first_try", days)

    def told_earlier(self, days: int) -> None:
        """Its owner was told of the hold that much earlier."""
        self.earlier("told_on", days)

    async def fired(self, *, bring_forward: bool = True) -> None:
        """The scheduler fires the wake-up, and that fire has ended."""
        ended = asyncio.get_running_loop().create_future()

        def seen(event):
            if event.job_id == JOB and not ended.done():
                ended.set_result(event.exception)

        self.scheduler.add_listener(seen, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
        if bring_forward:
            self.scheduler.modify_job(JOB, next_run_time=now())
        assert await asyncio.wait_for(ended, 10) is None
        self.scheduler.remove_listener(seen)


@pytest.fixture
async def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    w.scheduler.start()
    yield w
    w.scheduler.shutdown(wait=False)


async def test_a_wakeup_due_while_the_budget_is_spent_comes_after_the_reset(world):
    """The whole way: booked with the tool, fired by the scheduler."""
    world.spend(200)
    await world.book(in_minutes=0)
    booked = world.schedules.get(NAME)
    await world.fired(bring_forward=False)

    assert world.asked == [] and len(world.runs.list()) == 1  # skipped
    assert world.schedules.get(NAME) == booked  # it was gone
    assert next_reset() <= world.next_fire() <= next_reset() + timedelta(minutes=5)

    world.day_passes()
    await world.fired()
    assert world.asked == ["Check the deploy."]
    assert world.schedules.get(NAME) is None and world.next_fire() is None
    (run,) = [r for r in world.runs._iter_records() if r.trigger == "managed"]
    provenance = run.provenance.model_dump()
    assert provenance["scheduled_for"] == booked.schedule.at.isoformat()
    assert provenance["scheduled_for"] < provenance["fired_at"]


@pytest.mark.parametrize("damaged", [False, True])
async def test_the_wakeup_of_an_instance_that_is_being_moved_waits(world, tmp_path, damaged):
    volume, there = Volume(tmp_path / "histories"), moves.record("suspended", "chat")
    volume.write(there.model_copy(update={"move": None}) if damaged else there)
    await world.book(in_minutes=0)
    await world.fired()
    assert world.asked == [] and world.next_fire() > now()
    volume.write(moves.record("active", "chat"))
    await world.fired()
    assert world.asked == ["Check the deploy."] and world.schedules.get(NAME) is None


async def test_the_starts_after_a_reset_are_spread(world):
    world.spend(200)
    skipped = app_module.SkippedRun.OVER_BUDGET
    starts = {app_module._next_try(skipped, now()) for _ in range(20)}
    assert len(starts) == 20
    assert max(starts) - min(starts) > timedelta(seconds=30)


async def test_a_skip_right_before_the_reset_does_not_cost_the_new_day(world):
    """Nothing is spent on the day that has begun since."""
    again = app_module._next_try(app_module.SkippedRun.OVER_BUDGET, now())
    assert again < now() + timedelta(minutes=8)


async def test_a_budget_spent_again_waits_another_day(world):
    world.spend(200)
    await world.book(in_minutes=0)
    for _ in range(3):
        await world.fired()
        assert world.next_fire() >= next_reset()
    assert world.asked == [] and len(world.told) == 3  # told on each day


async def test_after_a_week_the_wakeup_is_given_up_but_not_deleted(world, caplog):
    world.spend(200)
    await world.book(in_minutes=0)
    await world.fired()
    world.waited(days=3)
    await world.fired()
    assert world.schedules.get(NAME).enabled and world.next_fire() is not None

    world.waited(days=4)
    await world.fired()
    kept = world.schedules.get(NAME)
    assert (kept.enabled, kept.version, kept.prompt) == (False, 2, "Check the deploy.")
    assert world.next_fire() is None
    assert "giving up" in caplog.text


async def test_a_wakeup_long_overdue_gets_its_week_too(world):
    """The agent was stopped when it came due."""
    world.spend(200)
    await world.book(at=(now() - timedelta(days=30)).isoformat())
    await world.fired()
    assert world.schedules.get(NAME).enabled and world.next_fire() is not None


async def test_a_restart_tries_a_put_off_wakeup_at_once(world):
    world.spend(200)
    await world.book(in_minutes=0)
    await world.fired()
    world.scheduler.remove_all_jobs()
    assert app_module._register_managed_schedules() == 1
    assert world.next_fire() < now() + timedelta(seconds=10)


@pytest.mark.parametrize("instance", ["chat", "other"])  # its own turn, the last slot
async def test_a_wakeup_that_finds_the_agent_busy_comes_soon(world, monkeypatch, instance):
    monkeypatch.setenv("MIRAGEN_MAX_CONCURRENT", "1")
    release = app_module._acquire_run_slot(instance)
    await world.book(in_minutes=0)
    await world.fired()
    assert world.asked == [] and world.schedules.get(NAME) is not None
    assert timedelta(minutes=2) < world.next_fire() - now() < timedelta(minutes=8)

    release()
    await world.fired()
    assert world.asked == ["Check the deploy."] and world.schedules.get(NAME) is None


async def test_a_wakeup_does_not_stay_in_step_with_a_recurring_run(world):
    """The instance has a run every five minutes, two minutes long. Tried at
    fixed distances, the wake-up met the same point of that run every time.
    The time between two tries is counted here, not waited for."""
    period, length = timedelta(minutes=5), timedelta(minutes=2)
    into_the_period = timedelta(minutes=1)
    await world.book(in_minutes=0)
    for _ in range(100):
        if into_the_period >= length:
            break
        run_ends = app_module._acquire_run_slot("chat")
        await world.fired()
        run_ends()
        into_the_period = (into_the_period + (world.next_fire() - now())) % period
    await world.fired()
    assert into_the_period >= length  # it met a free moment
    assert world.asked == ["Check the deploy."]


async def test_a_budget_only_reserved_by_a_run_under_way_does_not_cost_the_day(world):
    """Without tokens_per_run, a run under way reserves all that is left."""
    going = world.runs.start(agent_name="a", trigger="http", prompt="long")
    await world.book(in_minutes=0)
    for _ in range(3):
        await world.fired()
        assert world.next_fire() < now() + timedelta(minutes=8)
    assert world.asked == [] and len(world.told) == 1  # not one message per try

    world.runs.finish(going, status="succeeded",
                      usage=RunUsage(requests=1, input_tokens=5, output_tokens=0))
    await world.fired()
    assert world.asked == ["Check the deploy."]


async def test_a_day_gives_one_report_whatever_else_is_in_the_way(world):
    await world.book(in_minutes=0)
    for in_the_way, reports in [("instance", 0), ("budget", 1), ("instance", 1), ("budget", 1)]:
        if in_the_way == "instance":
            clear = app_module._acquire_run_slot("chat")
        else:
            run = world.runs.start(agent_name="a", trigger="http", prompt="long")
            clear = partial(world.runs.finish, run, status="succeeded")
        await world.fired()
        assert len(world.told) == reports
        clear()


HELD = ("[a] scheduled run skipped: the daily token budget is held for running runs "
        "(15 spent and 85 held, of 100); a later try can start once they have ended.")
SPENT = "[a] scheduled run skipped: daily token budget exceeded (115/100)."


async def test_a_skip_says_whether_the_budget_is_spent_or_held(world, caplog):
    """It said "exceeded" for both."""
    world.spend(15)
    running = world.runs.start(agent_name="a", trigger="http", prompt="long")
    assert await app_module.run_agent_scheduled("tick") is app_module.SkippedRun.BUDGET_HELD
    assert world.told == [HELD]
    assert "is held for running runs" in caplog.text and "exceeded" not in caplog.text

    world.runs.finish(running, status="succeeded",
                      usage=RunUsage(requests=1, input_tokens=100, output_tokens=0))
    assert await app_module.run_agent_scheduled("tick") is app_module.SkippedRun.OVER_BUDGET
    assert world.told == [HELD, SPENT]
    assert "daily token budget exceeded (115/100)" in caplog.text


async def test_a_budget_spent_to_the_last_token_is_spent(world):
    world.spend(100)
    await world.book(in_minutes=0)
    await world.fired()
    assert world.told == ["[a] scheduled run skipped: daily token budget exceeded (100/100)."]
    assert world.next_fire() >= next_reset()


async def test_midnight_cannot_fall_between_the_two_numbers(world, monkeypatch):
    """Summed twice, a spent budget became "0 spent and 120 held"."""
    sums = iter([120, 0])
    monkeypatch.setattr(app_module, "tokens_used_since", lambda *_args: next(sums))
    await app_module.run_agent_scheduled("tick")
    assert world.told == ["[a] scheduled run skipped: daily token budget exceeded (120/100)."]


async def test_a_wakeup_that_was_held_still_reports_that_the_budget_is_spent(world):
    """The hold is reported once; that it now waits for a new day is news."""
    world.spend(15)
    running = world.runs.start(agent_name="a", trigger="http", prompt="long")
    await world.book(in_minutes=0)
    await world.fired()
    await world.fired()
    assert world.told == [HELD]
    world.runs.finish(running, status="succeeded",
                      usage=RunUsage(requests=1, input_tokens=100, output_tokens=0))
    await world.fired()
    assert world.told == [HELD, SPENT] and world.next_fire() >= next_reset()


async def test_a_hold_is_reported_again_on_the_next_day(world, monkeypatch):
    """The day of the fire counts, not the one the next try is planned for:
    a few minutes before midnight that is tomorrow already."""
    monkeypatch.setattr(app_module, "_next_try", lambda _skipped, now: now + timedelta(days=1))
    world.spend(15)
    world.runs.start(agent_name="a", trigger="http", prompt="long")
    await world.book(in_minutes=0)
    for _ in range(3):
        await world.fired()
    assert world.told == [HELD]

    world.told_earlier(days=1)
    for _ in range(3):
        await world.fired()
    assert world.told == [HELD, HELD]


async def test_a_run_that_started_and_failed_was_the_fire(world):
    async def fail():
        raise RuntimeError("provider went away")

    world.during_run = fail
    await world.book(in_minutes=0)
    await world.fired()
    assert [r.status for r in world.runs.list()] == ["failed"]
    assert world.schedules.get(NAME) is None and world.next_fire() is None


async def test_a_wakeup_cancelled_while_its_skip_is_reported_stays_cancelled(world):
    async def tell(_agent, _message):
        await world.cancel(NAME)

    world.tell = tell
    world.spend(200)
    await world.book(in_minutes=0)
    await world.fired()
    assert world.schedules.get(NAME) is None and world.next_fire() is None


async def test_a_wakeup_disabled_while_its_skip_is_reported_is_not_tried_again(world):
    async def tell(_agent, _message):
        await world.change(enabled=False)

    world.tell = tell
    world.spend(200)
    await world.book(in_minutes=0)
    await world.fired()
    assert world.schedules.get(NAME) is not None and world.next_fire() is None


@pytest.mark.parametrize("changes", [
    [{}], [{"enabled": False}], [{"enabled": False}, {"enabled": True}],
    [{"prompt": "edited", "instance": None}],
    [{"schedule": {"at": "2026-01-01T09:00:00Z"}}],  # the same moment, now with its zone
], ids=["same", "off", "off-and-on", "edited", "zone"])
async def test_a_change_during_its_run_does_not_fire_a_wakeup_again(world, monkeypatch, changes):
    monkeypatch.setattr(app_module._profile.limits, "tokens_per_day", None)  # holds nothing back

    async def change():
        world.during_run = None
        for fields in changes:
            await world.change(**fields)
        if world.next_fire() is not None:
            await world.fired()  # the change booked the job anew, and the run still goes

    world.during_run = change
    await world.book(at="2026-01-01T09:00:00")
    await world.fired()
    async with asyncio.timeout(10):
        while world.schedules.get(NAME) is not None:
            await asyncio.sleep(0.02)
    assert world.asked == ["Check the deploy."] and world.next_fire() is None


async def test_a_wakeup_changed_to_a_recurring_schedule_during_its_run_is_kept(world):
    async def change():
        await world.change(schedule={"cron": "0 3 * * *"})

    world.during_run = change
    await world.book(in_minutes=0)
    await world.fired()
    assert world.schedules.get(NAME).schedule.cron == "0 3 * * *"
    assert world.next_fire() is not None


async def test_a_cancelled_run_does_not_leave_its_wakeup_marked_as_firing(world):
    started = asyncio.Event()

    async def wait():
        started.set()
        await asyncio.Event().wait()

    world.during_run = wait
    await world.book(in_minutes=0)
    fire = asyncio.create_task(app_module._run_managed_schedule(NAME))
    async with asyncio.timeout(10):
        await started.wait()
        assert len(app_module._firing) == 1
        fire.cancel()
        await asyncio.wait([fire])
    assert fire.cancelled() and not app_module._firing


async def test_a_wakeup_booked_again_by_its_own_run_is_kept(world):
    """The run books the next one under the same name. It comes due while
    that run is still going, and the end of the run must not delete it."""
    go_on = asyncio.Event()

    async def book_again():
        world.during_run = None
        await world.cancel(NAME)
        await world.book(in_minutes=0)
        await go_on.wait()

    world.during_run = book_again
    await world.book(in_minutes=0)
    first = asyncio.create_task(world.fired())
    async with asyncio.timeout(10):
        while world.next_fire() is None or world.next_fire() < now() + timedelta(minutes=1):
            await asyncio.sleep(0.05)  # until the second is put off: the instance is busy
    await first
    go_on.set()
    await asyncio.sleep(0.2)
    assert world.schedules.get(NAME) is not None
    await world.fired()
    assert world.asked == ["Check the deploy."] * 2
    assert world.schedules.get(NAME) is None


async def test_a_blocked_event_loop_does_not_drop_a_wakeup(world):
    await world.book(in_minutes=0)
    waiting = asyncio.create_task(world.fired(bring_forward=False))
    await asyncio.sleep(1)
    time.sleep(3)
    await waiting
    assert world.asked == ["Check the deploy."]


async def test_a_recurring_schedule_is_only_skipped(world):
    world.spend(200)
    spec = ScheduleSpec(cron="0 3 * * *")
    app_module._reconcile_managed_job(world.schedules.upsert(NAME, schedule=spec, prompt="p"))
    regular = world.next_fire()
    job, plain = world.scheduler.get_job(JOB), world.scheduler.add_job(print, "cron", hour=3)
    assert (job.misfire_grace_time, job.max_instances) == (
        plain.misfire_grace_time, plain.max_instances)  # the scheduler's own defaults
    await world.fired()
    assert world.asked == [] and world.next_fire() == regular
    assert world.schedules.get(NAME).enabled
