"""A generation of an ephemeral workload is acknowledged and reported only
once nothing of an earlier one runs. Deleting a Job does not wait for its pod:
that has half a minute to end, and on a lost node it never goes."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import httpx
import pytest

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spoke.agents import AgentClient
from miragen.daemon.spoke.loop import Spoke, workload_name
from tests.test_spoke_pull_mode import World

RUNNING = {"running": {"startedAt": "2026-10-23T10:00:00Z"}}
NEXT = {"desired_state": "running", "instance_count": 1}
STOPPED = {"desired_state": "stopped", "instance_count": 0}
DELETED = {"desired_state": "deleted", "instance_count": 0}


def _world() -> tuple[World, dict]:
    """An agent reported `running`, whose pod outlives its Job."""
    world = World()
    world.k8s.pods_linger = True
    intent = world.running()
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", "pod-uid-1")
    return world, intent


def _offer(world: World, intent: dict, generation: int, desired: dict, *, attempt: int = 1,
           **changes) -> None:
    """The hub offers it, again with the next attempt when its lease ended."""
    world.hub.intents.append(
        {**intent, "generation": generation, "attempt": attempt, **desired, **changes})
    world.spoke.tick()


def _reports(world: World, generation: int) -> list[tuple[str, str | None]]:
    return [(body["phase"], body.get("pod_uid")) for _, body in world.hub.reports
            if body["generation"] == generation]


def _acked(world: World) -> list[tuple[int, int]]:
    return [(body["generation"], body["attempt"]) for _, body in world.hub.acks]


def _name(intent: dict) -> str:
    return workload_name(UUID(intent["intent_id"]))


def _jobs_created(world: World) -> int:
    return len([w for who, w in world.timeline if who == "k8s" and w.startswith("POST")
                and w.endswith("/jobs")])


def _pod_goes(world: World, intent: dict, uid: str = "pod-uid-1") -> None:
    del world.k8s.objects["pods"][f"{_name(intent)}-{uid}"]


def _new_pod(world: World, intent: dict, **changes) -> None:
    world.k8s.add_pod(_name(intent), **{"phase": "Running", "state": RUNNING, "uid": "new",
                                        "ip": "10.0.0.8", **changes})


def _hosts(world: World) -> list[str]:
    """The pod addresses the spoke's agent calls go to, as they are made."""
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return world.agent.handler(request)

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(handler))
    return hosts


def _restart(world: World) -> None:
    old = world.spoke
    world.spoke = Spoke(config=old.config, hub=old.hub, driver=old.driver, agents=old.agents,
                        clock=old.clock, new_token=old.new_token, monotonic=old.monotonic)
    world.spoke.recover()
    world.spoke._next_resync = float("inf")


@pytest.mark.parametrize("desired,phase", [(STOPPED, "stopped"), (DELETED, "deleted")])
def test_the_end_is_confirmed_only_when_the_pod_is_gone(desired, phase):
    world, intent = _world()
    _offer(world, intent, 2, desired)
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", "pod-uid-1")
    _offer(world, intent, 2, desired, attempt=2)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1), (2, 2)], [(phase, None)])


@pytest.mark.parametrize("ended", ["Succeeded", "Failed"])
def test_a_pod_that_has_ended_is_not_waited_for(ended):
    world, intent = _world()
    world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]["status"]["phase"] = ended
    _offer(world, intent, 2, STOPPED)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1), (2, 1)], [("stopped", None)])


@pytest.mark.parametrize("phase", ["Pending", "Unknown"])
def test_a_pod_that_may_run_or_start_is_waited_for(phase):
    world, intent = _world()
    world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]["status"]["phase"] = phase
    _offer(world, intent, 2, STOPPED)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])


@pytest.mark.parametrize("desired", [NEXT, STOPPED])
def test_a_pod_that_lost_its_owner_is_waited_for(desired):
    """As when a Job is deleted by hand and its pod is left behind."""
    world, intent = _world()
    pod = world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]
    _offer(world, intent, 2, desired)
    del pod["metadata"]["ownerReferences"]
    world.spoke.tick()
    _offer(world, intent, 2, desired, attempt=2)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [("apply_failed", None)])
    assert world.spoke.driver.endpoint(intent["namespace"], _name(intent)) is None


@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_the_hub_hears_once_why_a_generation_waits_for_good(desired):
    """Not at the first offer: nearly every pod is gone by the next one."""
    world, intent = _world()
    _offer(world, intent, 2, desired)
    assert _reports(world, 2) == []
    for attempt in range(2, 6):
        _offer(world, intent, 2, desired, attempt=attempt)
        for _ in range(3):
            world.spoke.tick()
    assert _reports(world, 2) == [("apply_failed", None)]
    said = world.hub.reports[-1][1]
    assert f"{_name(intent)}-pod-uid-1" in said["reason"] and said["attempt"] == 2
    assert _acked(world) == [(1, 1)]


def test_the_hub_that_could_not_hear_why_is_told_at_the_next_offer():
    world, intent = _world()
    _offer(world, intent, 2, STOPPED)
    world.hub.fail["observations"] = 422
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _reports(world, 2) == []
    _offer(world, intent, 2, STOPPED, attempt=3)
    assert _reports(world, 2) == [("apply_failed", None)]


def test_each_generation_says_for_itself_that_it_waits():
    world, intent = _world()
    for generation, desired in ((2, STOPPED), (3, NEXT)):
        for attempt in (1, 2, 3):
            _offer(world, intent, generation, desired, attempt=attempt)
    assert (_reports(world, 2), _reports(world, 3)) == ([("apply_failed", None)],) * 2
    _pod_goes(world, intent)
    _offer(world, intent, 3, NEXT, attempt=4)
    assert _acked(world) == [(1, 1), (3, 4)]


def test_the_next_generation_is_never_reported_with_the_earlier_pod():
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    world.spoke.tick()
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    _new_pod(world, intent, phase="Pending", state={})
    world.spoke.tick()
    assert _reports(world, 2) == []
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 2) == [("pending", "new")]


def test_a_new_pod_that_runs_already_is_announced_when_the_earlier_one_goes():
    """At the next tick, not only when the hub offers the generation again."""
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent)
    world.spoke.tick()
    assert _reports(world, 2) == []
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 2) == [("running", "new")]
    _offer(world, intent, 2, NEXT, attempt=2)
    assert (_acked(world)[-1], _reports(world, 2)) == ((2, 2), [("running", "new")])
    assert _jobs_created(world) == 2


def test_a_delivery_goes_to_the_new_pod_only():
    world, intent = _world()
    hosts = _hosts(world)
    _offer(world, intent, 2, NEXT)
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    assert (hosts, world.hub.settles) == ([], [])  # the new pod is not up
    _new_pod(world, intent)
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    assert set(hosts) == {"10.0.0.8"}
    assert world.hub.settles[-1][1]["status"] == "accepted"


def test_nothing_else_waits_for_the_pod():
    world, intent = _world()
    other = world.offer()
    world.spoke.tick()
    world.k8s.add_pod(_name(other), phase="Running", state=RUNNING, uid="other")
    third = {**intent, "intent_id": str(UUID(int=3))}
    world.hub.intents.append({**intent, "generation": 2, **STOPPED})
    world.deliver(other)
    _offer(world, third, 1, NEXT)
    assert _reports(world, 2) == []
    assert _acked(world) == [(1, 1)] * 3
    assert ("running", "other") in _reports(world, 1)
    assert [body["status"] for _, body in world.hub.settles] == ["accepted"]


@pytest.mark.parametrize("desired", [NEXT, STOPPED])
def test_a_restarted_spoke_waits_too(desired):
    world, intent = _world()
    _offer(world, intent, 2, desired)
    _restart(world)
    for _ in range(3):
        world.spoke.tick()
    assert _reports(world, 2) == []
    _offer(world, intent, 2, desired, attempt=2)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    _pod_goes(world, intent)
    _offer(world, intent, 2, desired, attempt=3)
    assert _acked(world)[-1] == (2, 3)
    assert [phase for phase, _ in _reports(world, 2)] == [
        "stopped" if desired is STOPPED else "pending"]


def test_a_generation_that_ended_while_it_waited_is_not_started_again():
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent, phase="Failed", state={"terminated": {"exitCode": 1}})
    world.k8s.objects["jobs"][_name(intent)]["status"] = {"failed": 1}
    world.spoke.tick()
    assert _reports(world, 2) == []  # `failed` would say that nothing runs
    _pod_goes(world, intent)
    world.spoke.tick()
    world.spoke.tick()
    assert _reports(world, 2) == [("failed", "new")]
    _offer(world, intent, 2, NEXT, attempt=2)
    assert (_acked(world)[-1], _jobs_created(world)) == ((2, 2), 2)
    assert _reports(world, 2) == [("failed", "new")]
    assert world.k8s.objects["jobs"] == {}


@pytest.mark.parametrize("desired,phase", [(NEXT, "pending"), (STOPPED, "stopped")])
def test_a_deadline_that_passes_during_the_wait_does_not_end_it(desired, phase):
    world, intent = _world()
    _offer(world, intent, 2, desired)
    world.hub.now += timedelta(hours=2)
    _offer(world, intent, 2, desired, attempt=2)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [("apply_failed", None)])
    _pod_goes(world, intent)
    _offer(world, intent, 2, desired, attempt=3)
    assert (_acked(world)[-1], _reports(world, 2)[-1]) == ((2, 3), (phase, None))
    assert world.hub.reports[-1][1]["attempt"] == 3


def test_a_new_generation_past_its_deadline_is_still_refused():
    world, intent = _world()
    world.hub.now += timedelta(hours=2)
    _offer(world, intent, 2, NEXT)
    assert (_acked(world)[-1], _reports(world, 2)) == ((2, 1), [("refused", None)])


def test_a_second_offer_that_fails_does_not_hide_the_phase_for_good():
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent)
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 2) == [("running", "new")]
    apply = world.spoke.driver.apply

    def fails(workload):
        raise SpawnOperationFailed("injected")

    world.spoke.driver.apply = fails
    _offer(world, intent, 2, NEXT, attempt=2)
    world.spoke.driver.apply = apply
    _offer(world, intent, 2, NEXT, attempt=3)
    assert _reports(world, 2)[1:] == [("apply_failed", None), ("running", "new")]


def test_the_model_token_is_still_refreshed_after_a_second_offer():
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent)
    expires = world.hub.now + timedelta(minutes=15)
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": {
        "env": "MODEL_TOKEN", "token": "t", "expires_at": expires.isoformat()}})
    world.spoke.tick()
    _pod_goes(world, intent)
    _offer(world, intent, 2, NEXT, attempt=2)
    world.hub.now = expires - timedelta(minutes=1)
    world.spoke.tick()
    assert len(world.agent.model_tokens) == 1


def test_a_job_that_someone_else_removed_is_absent_when_its_pod_is():
    world, intent = _world()
    del world.k8s.objects["jobs"][_name(intent)]
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", "pod-uid-1")
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("absent", None)


@pytest.mark.parametrize("desired,phase", [(STOPPED, "stopped"), (DELETED, "deleted")])
def test_a_persistent_workload_is_confirmed_as_before(desired, phase):
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    _offer(world, intent, 2, desired)
    assert _acked(world)[-1] == (2, 1)
    assert [said for said, _ in _reports(world, 2)] == [phase]


@pytest.mark.parametrize("desired", [NEXT, DELETED])
def test_a_persistent_workload_is_confirmed_without_a_look_at_its_pods(desired):
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    world.k8s_fail.add("/pods")
    _offer(world, intent, 2, desired)
    assert _acked(world)[-1] == (2, 1)
