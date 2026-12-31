"""A generation of an ephemeral workload is acknowledged and reported only
once nothing of an earlier one runs. Deleting a Job does not wait for its pod:
that has half a minute to end, and on a lost node it never goes."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import httpx
import pytest

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import WORKLOAD_LABEL
from miragen.daemon.spoke.agents import AgentClient
from miragen.daemon.spoke.hub import HubUnavailable
from miragen.daemon.spoke.loop import _LATE_POD_SECONDS, Spoke, workload_name
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_pull_mode import SlowAgents, World

RUNNING = {"running": {"startedAt": "2026-10-23T10:00:00Z"}}
NEXT = {"desired_state": "running", "instance_count": 1}
STOPPED = {"desired_state": "stopped", "instance_count": 0}
DELETED = {"desired_state": "deleted", "instance_count": 0}
LEASE = 60.0


def _world() -> tuple[World, dict]:
    """An agent reported `running`, whose pod outlives its Job."""
    world = World()
    world.spoke.monotonic = lambda: 1000.0
    world.k8s.pods_linger = True
    intent = world.running()
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", "pod-uid-1")
    return world, intent


def _later(world: World, seconds: float) -> None:
    before = world.spoke.monotonic
    world.spoke.monotonic = lambda: before() + seconds


def _offer(world: World, intent: dict, generation: int, desired: dict, *, attempt: int = 1,
           **changes) -> None:
    """The hub offers it, again with the next attempt when its lease ended."""
    if attempt > 1:
        _later(world, LEASE)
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


def _new_pod_ended(world: World, intent: dict) -> None:
    _new_pod(world, intent, phase="Failed", state={"terminated": {"exitCode": 1}})
    world.k8s.objects["jobs"][_name(intent)]["status"] = {"failed": 1}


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


@pytest.mark.parametrize("marked", [True, False])
def test_a_stop_is_confirmed_only_when_the_pod_is_gone(marked):
    world, intent = _world()
    world.k8s.pods_marked = marked
    _offer(world, intent, 2, STOPPED)
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", "pod-uid-1")
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1), (2, 2)], [("stopped", None)])


@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("phase", ["Running", "Succeeded", "Failed"])
def test_a_deletion_is_confirmed_only_when_the_pod_is_gone(phase, marked):
    """One that has ended counts too: the cluster can call a pod failed
    without its node having said so."""
    world, intent = _world()
    world.k8s.pods_marked = marked
    world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]["status"]["phase"] = phase
    _offer(world, intent, 2, DELETED)
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [("deleting", None)])
    _pod_goes(world, intent)
    world.spoke.tick()
    assert (_acked(world), _reports(world, 2)[1:]) == ([(1, 1), (2, 1)], [("deleted", None)])


def _tick(world: World) -> None:
    """As `run_forever` does it: a hub that is away ends the tick, no more."""
    try:
        world.spoke.tick()
    except HubUnavailable:
        pass


@pytest.mark.parametrize("workload_class,desired,phase", [
    ("ephemeral", STOPPED, "stopped"), ("ephemeral", DELETED, "deleted"),
    ("persistent", DELETED, "deleted")])
@pytest.mark.parametrize("lost", ["observations", "ack"])
def test_an_end_reaches_a_hub_that_was_away(workload_class, desired, phase, lost):
    world = World()
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    if desired is DELETED:
        _offer(world, intent, 2, desired)
        world.k8s.objects["pods"].clear()
    else:
        world.hub.intents.append({**intent, "generation": 2, **desired})
    before = _reports(world, 2)
    assert before == ([("deleting", None)] if desired is DELETED else [])
    world.hub.fail[lost] = 503
    for _ in range(3):
        _tick(world)
    if lost == "observations":
        assert (_acked(world), _reports(world, 2)) == ([(1, 1)], before)
        _offer(world, intent, 2, desired, attempt=2)
    assert _reports(world, 2) == [*before, (phase, None)]
    assert _acked(world)[1:] == [(2, 2 if lost == "observations" else 1)]


@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_the_pod_of_a_job_that_outlasts_its_deletion_is_waited_for(desired):
    """As when a finalizer keeps the Job: its pod is still the Job's own."""
    world, intent = _world()
    jobs, delete = world.k8s.objects["jobs"], world.spoke.driver.delete
    kept = dict(jobs)

    def outlasts(*args, **kwargs):
        delete(*args, **kwargs)
        jobs.update(kept)

    world.spoke.driver.delete = outlasts
    _offer(world, intent, 2, desired)
    assert (_acked(world), _reports(world, 2)) == (
        [(1, 1)], [("deleting", None)] if desired is DELETED else [])
    _pod_goes(world, intent)
    _offer(world, intent, 2, desired, attempt=2)
    if desired is DELETED:  # that takes the Job to be gone as well
        assert _acked(world) == [(1, 1)]
        jobs.clear()
        world.spoke.tick()
        assert _acked(world)[-1] == (2, 2)
        return
    # Forgotten by now that its pod was seen, so that waits once more, not for good.
    assert _acked(world) == [(1, 1)]
    _offer(world, intent, 2, desired, attempt=3)
    assert _acked(world)[-1] == (2, 3)


@pytest.mark.parametrize("made", [False, True])
def test_a_stop_before_the_pod_was_seen_is_confirmed_at_the_next_offer(made):
    """The cluster may make the pod just after its Job was deleted."""
    world = World()
    world.k8s.pods_linger = True
    intent = world.offer()
    world.spoke.tick()
    jobs = dict(world.k8s.objects["jobs"])
    _offer(world, intent, 2, STOPPED)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    if made:
        world.k8s.objects["jobs"].update(jobs)
        _new_pod(world, intent)
        world.k8s.objects["jobs"].clear()
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _acked(world)[1:] == ([] if made else [(2, 2)])
    assert _reports(world, 2) == [("apply_failed" if made else "stopped", None)]


def _unanswered(world: World) -> None:
    """The cluster makes the next Job, and its answer is lost."""
    driver, create = world.spoke.driver, world.spoke.driver._create

    def lost(namespace, kind, body):
        uid = create(namespace, kind, body)
        if kind != "jobs":
            return uid
        driver._create = create
        raise SpawnOperationFailed("timed out")

    driver._create = lost


@pytest.mark.parametrize("made", ["at once", "late", "never"])
def test_a_stop_after_an_unanswered_start_is_not_confirmed_at_the_first_look(made):
    """The Job may be there although the spoke was not told, or come later."""
    world = World()
    world.k8s.pods_linger = True
    _unanswered(world)
    intent = world.offer()
    world.spoke.tick()
    assert (_acked(world), _reports(world, 1)) == ([], [("apply_failed", None)])
    job = dict(world.k8s.objects["jobs"])
    if made != "at once":
        world.k8s.objects["jobs"].clear()
    _offer(world, intent, 2, STOPPED)
    assert (_acked(world), _reports(world, 2), world.k8s.objects["jobs"]) == ([], [], {})
    if made == "late":
        world.k8s.objects["jobs"].update(job)
        _offer(world, intent, 2, STOPPED, attempt=2)
        assert (_acked(world), _reports(world, 2)) == ([], [("apply_failed", None)])
        assert "may still come" in world.hub.reports[-1][1]["reason"]
    _offer(world, intent, 2, STOPPED, attempt=3)
    assert _acked(world) == [(2, 3)] and _reports(world, 2)[-1] == ("stopped", None)


def test_the_pod_of_an_unanswered_start_is_waited_for():
    world = World()
    world.k8s.pods_linger = True
    _unanswered(world)
    intent = world.offer()
    world.spoke.tick()
    _offer(world, intent, 2, STOPPED)
    world.k8s.objects["jobs"][_name(intent)] = {
        "kind": "Job", "metadata": {"uid": "jobs-uid-1"},
        "spec": {"template": {"metadata": {"labels": {WORKLOAD_LABEL: _name(intent)},
                                           "annotations": {}}}}}
    _new_pod(world, intent)
    world.k8s.objects["jobs"].clear()
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _acked(world) == [] and _reports(world, 2) == [("apply_failed", None)]
    _pod_goes(world, intent, "new")
    _offer(world, intent, 2, STOPPED, attempt=3)
    assert _acked(world) == [(2, 3)] and _reports(world, 2)[-1] == ("stopped", None)


def test_an_unanswered_start_that_is_offered_again_is_confirmed_at_once():
    world = World()
    _unanswered(world)
    intent = world.offer()
    world.spoke.tick()
    _offer(world, intent, 1, NEXT, attempt=2)
    assert _acked(world) == [(1, 2)] and _reports(world, 1)[-1] == ("pending", None)
    assert _jobs_created(world) == 1


def test_a_late_job_that_outlasts_its_deletion_is_looked_for_once_more():
    world = World()
    _unanswered(world)
    intent = world.offer()
    world.spoke.tick()
    jobs, late = world.k8s.objects["jobs"], dict(world.k8s.objects["jobs"])
    jobs.clear()
    _offer(world, intent, 2, STOPPED)
    for attempt, acked in ((2, []), (3, [(2, 3)])):
        jobs.update(late)
        _offer(world, intent, 2, STOPPED, attempt=attempt)
        assert _acked(world) == acked


def test_the_look_of_an_earlier_stop_does_not_count():
    world = World()
    intent = world.offer(**STOPPED)
    world.spoke.tick()
    assert _acked(world) == [(1, 1)]  # nothing was ever there
    _unanswered(world)
    _offer(world, intent, 2, NEXT)
    world.k8s.objects["jobs"].clear()
    _offer(world, intent, 3, STOPPED)
    assert (_acked(world), _reports(world, 3)) == ([(1, 1)], [])
    _offer(world, intent, 3, STOPPED, attempt=2)
    assert (_acked(world)[-1], _reports(world, 3)) == ((3, 2), [("stopped", None)])


def test_a_pod_seen_before_an_unanswered_start_says_nothing_about_the_new_one():
    world, intent = _world()
    _pod_goes(world, intent)
    _unanswered(world)
    _offer(world, intent, 2, NEXT)
    _offer(world, intent, 3, STOPPED)
    assert (_acked(world), _reports(world, 3)) == ([(1, 1)], [])
    _offer(world, intent, 3, STOPPED, attempt=2)
    assert (_acked(world)[-1], _reports(world, 3)) == ((3, 2), [("stopped", None)])


@pytest.mark.parametrize("comes", [True, False])
def test_a_start_that_replaces_a_job_whose_pod_was_never_seen_looks_twice(comes):
    world = World()
    world.k8s.pods_linger = True
    intent = world.offer()
    world.spoke.tick()
    first = dict(world.k8s.objects["jobs"])
    _offer(world, intent, 2, NEXT)
    world.spoke.tick()
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [])
    if comes:
        second = dict(world.k8s.objects["jobs"])
        world.k8s.objects["jobs"].update(first)
        world.k8s.add_pod(_name(intent), phase="Running", state=RUNNING)
        world.k8s.objects["jobs"].update(second)
        _offer(world, intent, 2, NEXT, attempt=2)
        assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [("apply_failed", None)])
        _pod_goes(world, intent)
        world.spoke.tick()
        assert _reports(world, 2)[-1] == ("pending", None)
    _offer(world, intent, 2, NEXT, attempt=3)
    assert _acked(world)[-1] == (2, 3) and _reports(world, 2)[-1] == ("pending", None)
    assert _jobs_created(world) == 2


@pytest.mark.parametrize("second", ["failed to start", "stopped it"])
def test_a_start_still_looks_for_the_first_ones_pod_when_the_job_is_gone(second):
    """The second generation deleted it, and was not confirmed itself."""
    world = World()
    intent = world.offer()
    world.spoke.tick()
    if second == "failed to start":
        world.k8s_fail.add(f"PUT /api/v1/namespaces/{NS}/configmaps")
    _offer(world, intent, 2, NEXT if second == "failed to start" else STOPPED)
    world.k8s_fail.clear()
    assert world.k8s.objects["jobs"] == {} and _acked(world) == [(1, 1)]
    _offer(world, intent, 3, NEXT)
    world.spoke.tick()
    assert (_acked(world), _reports(world, 3)) == ([(1, 1)], [])
    _offer(world, intent, 3, NEXT, attempt=2)
    assert (_acked(world)[-1], _reports(world, 3)) == ((3, 2), [("pending", None)])


def test_a_persistent_workload_looks_only_once_after_a_start_that_failed():
    """Its controller keeps two pods from running, and it is offered once."""
    world, intent = _persistent()
    world.k8s_fail.add("/configmaps")
    _offer(world, intent, 2, NEXT)
    assert _phases(world) == ["apply_failed"]
    world.k8s_fail.clear()
    _offer(world, intent, 3, NEXT)
    assert _acked(world)[-1] == (3, 1) and _reports(world, 3) != []


def test_a_stop_that_the_cluster_refuses_says_so():
    world, intent = _world()
    world.k8s_fail.add("/jobs")
    _offer(world, intent, 2, STOPPED)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1)], [("apply_failed", None)])


@pytest.mark.parametrize("desired,phase", [(NEXT, "pending"), (STOPPED, "stopped")])
@pytest.mark.parametrize("ended", ["Succeeded", "Failed"])
def test_a_pod_that_has_ended_is_not_waited_for(ended, desired, phase):
    world, intent = _world()
    world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]["status"]["phase"] = ended
    _offer(world, intent, 2, desired)
    assert (_acked(world), _reports(world, 2)) == ([(1, 1), (2, 1)], [(phase, None)])


@pytest.mark.parametrize("desired", [NEXT, STOPPED])
@pytest.mark.parametrize("phase", ["Pending", "Unknown"])
def test_a_pod_that_may_run_or_start_is_waited_for(phase, desired):
    world, intent = _world()
    world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]["status"]["phase"] = phase
    _offer(world, intent, 2, desired)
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
    first = [("deleting", None)] if desired is DELETED else []
    assert _reports(world, 2) == first
    for attempt in range(2, 6):
        _offer(world, intent, 2, desired, attempt=attempt)
        for _ in range(3):
            world.spoke.tick()
    assert _reports(world, 2) == (first * 2 or [("apply_failed", None)])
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


def _launched(world: World, intent: dict) -> None:
    """A run whose first event the hub has, and which has finished since."""
    world.deliver(intent, kind="launch")
    world.agent.events = [{"seq": 1, "type": "turn.started"}]
    world.spoke.tick()
    world.agent.events.append({"seq": 2, "type": "turn.completed"})
    world.agent.status = "succeeded"


@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_a_job_goes_only_after_its_runs_last_events_were_relayed(desired):
    world, intent = _world()
    _launched(world, intent)
    job = world.k8s.objects["jobs"][_name(intent)]
    world.agent.raise_on = {"/events": httpx.ReadTimeout}
    _offer(world, intent, 2, desired)
    assert world.k8s.objects["jobs"].get(_name(intent)) is job  # its agent may answer yet
    world.agent.raise_on = {}
    _offer(world, intent, 2, desired, attempt=2)
    assert world.k8s.objects["jobs"].get(_name(intent)) is not job
    assert [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]] == [1, 2]
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert world.spoke.runs == {}


def test_a_generation_that_waits_keeps_its_own_runs():
    """They belong to its own pod, and it goes on."""
    world, intent = _world()
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent)
    world.deliver(intent, kind="launch")
    world.agent.events = [{"seq": 1, "type": "turn.started"}]
    world.spoke.tick()
    _offer(world, intent, 2, NEXT, attempt=2)
    assert len(world.spoke.runs) == 1


def test_agents_that_hang_hold_up_another_stop_by_one_offer_only():
    """Reading last events has one time limit for all, and two use it up."""
    world = World()
    intents, hosts = [], ["10.1.0.1", "10.1.0.2", "10.1.0.3"]
    for host in hosts:
        intents.append(world.offer())
        world.spoke.tick()
        world.k8s.add_pod(_name(intents[-1]), phase="Running", state=RUNNING, ip=host)
        world.deliver(intents[-1], kind="launch")
    world.spoke.tick()
    *hanging, healthy = intents
    SlowAgents(world, dict.fromkeys(hosts[:2], 1e9))
    for attempt in (1, 2):
        world.hub.intents += [{**intent, "generation": 2, "attempt": attempt, **NEXT}
                              for intent in hanging]
        _offer(world, healthy, 2, STOPPED, attempt=attempt)
        gone = _name(healthy) not in world.k8s.objects["jobs"]
        assert gone == (attempt == 2)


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
    _new_pod_ended(world, intent)
    world.spoke.tick()
    assert _reports(world, 2) == []  # `failed` would say that nothing runs
    _pod_goes(world, intent)
    world.spoke.tick()
    world.spoke.tick()
    assert _reports(world, 2) == [("failed", "new")]
    _offer(world, intent, 2, NEXT, attempt=2)
    assert (_acked(world)[-1], _jobs_created(world)) == ((2, 2), 2)
    assert _reports(world, 2) == [("failed", "new")]
    assert (world.k8s.objects["jobs"], world.spoke.pod_waits) == ({}, {})


@pytest.mark.parametrize("cause", ["restart", "failed read"])
def test_it_is_not_started_again_either_when_the_spoke_forgot_or_missed_the_wait(cause):
    world, intent = _world()
    if cause == "failed read":
        world.k8s_fail.add("/pods")
    _offer(world, intent, 2, NEXT)
    world.k8s_fail.clear()
    _new_pod_ended(world, intent)
    _pod_goes(world, intent)
    if cause == "restart":
        _restart(world)
    world.spoke.tick()
    world.spoke.tick()
    _offer(world, intent, 2, NEXT, attempt=2)
    assert _reports(world, 2) == [("failed", "new")]
    assert (_acked(world)[-1], _jobs_created(world)) == ((2, 2), 2)
    assert world.k8s.objects["jobs"] == {}


@pytest.mark.parametrize("missed", ["answer lost", "not looked at", "more waiting"])
def test_an_offer_that_was_missed_does_not_count_as_none(missed):
    """The hub leased the generation, or had no room for it in the claim."""
    world, intent = _world()
    now = [1000.0]
    world.spoke.monotonic = lambda: now[0]
    other = world.running()
    _offer(world, intent, 2, NEXT)
    _new_pod_ended(world, intent)
    now[0] += 60
    if missed == "answer lost":
        world.hub.fail["claim"] = 503
    elif missed == "not looked at":
        world.hub.fail["observations"] = 503
        world.hub.intents += [{**other, "generation": 2, **STOPPED},
                              {**intent, "generation": 2, "attempt": 2, **NEXT}]
        world.k8s.objects["pods"].pop(f"{_name(other)}-pod-uid-1")
    else:
        for _ in range(world.spoke.config.claim_limit):
            world.offer()
    _tick(world)
    _pod_goes(world, intent)
    now[0] += 65
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("failed", "new")
    _offer(world, intent, 2, NEXT, attempt=3)
    assert _acked(world)[-1] == (2, 3)
    created = [w for who, w in world.timeline if who == "k8s" and w.startswith("POST")
               and w.endswith("/jobs")]
    assert len(created) == 3 + (world.spoke.config.claim_limit if missed == "more waiting" else 0)


def test_a_late_acknowledgement_of_the_earlier_generation_is_not_its_own():
    world = World()
    world.k8s.pods_linger = True
    world.hub.fail["ack"] = [503, 503]
    intent = world.offer()
    _tick(world)
    world.k8s.add_pod(_name(intent), phase="Running", state=RUNNING)
    world.hub.intents.append({**intent, "generation": 2, **NEXT})
    _tick(world)
    _tick(world)
    assert _acked(world) == [(1, 1)]
    _new_pod_ended(world, intent)
    _pod_goes(world, intent)
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    world.spoke.tick()
    assert _reports(world, 2) == [("failed", "new")]
    assert len(world.k8s.objects["jobs"]) == 1


def test_after_a_restart_an_ended_job_goes_once_the_hub_would_have_offered_it():
    """Its ConfigMap does not go with the Job, so its TTL is not enough."""
    world, _ = _world()
    now = [1000.0]
    world.spoke.monotonic = lambda: now[0]
    _restart(world)
    (job,) = world.k8s.objects["jobs"].values()
    job["status"] = {"failed": 1}
    now[0] += 119
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "pod-uid-1")
    assert len(world.k8s.objects["jobs"]) == 1
    now[0] += 1
    world.spoke.tick()
    assert (world.k8s.objects["jobs"], world.k8s.objects["configmaps"]) == ({}, {})


def test_every_offer_starts_that_time_anew():
    world, intent = _world()
    now = [1000.0]
    world.spoke.monotonic = lambda: now[0]
    _restart(world)
    _offer(world, intent, 2, NEXT)
    for attempt in (2, 3):
        now[0] += 100
        _offer(world, intent, 2, NEXT, attempt=attempt)
    _new_pod_ended(world, intent)
    _pod_goes(world, intent)
    now[0] += 100
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("failed", "new")
    assert len(world.k8s.objects["jobs"]) == 1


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


def test_a_job_is_never_made_again_for_an_offer_after_its_deadline():
    """On a lost node for days: its Job ended, and the TTL removed it."""
    world, intent = _world()
    now = [1000.0]
    world.spoke.monotonic = lambda: now[0]
    _offer(world, intent, 2, NEXT)
    for attempt in range(2, 5):
        world.k8s.objects["jobs"].clear()
        world.hub.now += timedelta(days=3)
        _offer(world, intent, 2, NEXT, attempt=attempt)
    assert _jobs_created(world) == 2
    _pod_goes(world, intent)
    world.spoke.tick()
    _offer(world, intent, 2, NEXT, attempt=5)
    assert (_acked(world)[-1], _jobs_created(world)) == ((2, 5), 2)
    now[0] += 60  # nobody saw its own pod
    world.spoke.tick()
    assert _reports(world, 2) == [("apply_failed", None), ("absent", None)]
    assert world.spoke.workloads == {}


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


def _persistent() -> tuple[World, dict]:
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    world.spoke.tick()
    return world, intent


def _phases(world: World) -> list[str]:
    return [phase for phase, _ in _reports(world, 2)]


@pytest.mark.parametrize("phase", ["Running", "Failed", "Unknown"])
def test_a_persistent_workload_is_stopped_only_when_its_pod_is_gone(phase):
    """However long that takes, as on a node that does not answer."""
    world, intent = _persistent()
    pod = world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]
    pod["status"]["phase"] = phase
    pod["metadata"]["deletionTimestamp"] = "2026-10-23T10:00:00Z"
    _offer(world, intent, 2, STOPPED)
    for _ in range(30):
        world.hub.now += timedelta(days=1)
        world.spoke.tick()
    assert (_acked(world)[-1], _phases(world)) == ((2, 1), ["stopping"])
    assert f"{_name(intent)}-pod-uid-1" in world.hub.reports[-1][1]["reason"]
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _phases(world) == ["stopping", "stopped"]
    assert world.hub.reports[-1][1].get("reason") is None


def test_a_persistent_workload_is_not_stopped_before_its_controller_knows():
    """It may still make a pod, from what it knew before."""
    world, intent = _persistent()
    world.k8s.objects["pods"].clear()
    world.k8s.controller_sees = False
    _offer(world, intent, 2, STOPPED)
    world.spoke.tick()
    assert _phases(world) == ["stopping"]
    (unit,) = world.k8s.objects["statefulsets"].values()
    unit["status"] = {"observedGeneration": unit["metadata"]["generation"]}
    world.spoke.tick()
    assert _phases(world) == ["stopping", "stopped"]


@pytest.mark.parametrize("path", ["/pods", "/statefulsets"])
def test_an_api_error_leaves_a_persistent_workload_stopping(path):
    world, intent = _persistent()
    _offer(world, intent, 2, STOPPED)
    _pod_goes(world, intent)
    world.k8s_fail.add(path)
    world.spoke.tick()
    assert _phases(world) == ["stopping"]
    world.k8s_fail.clear()
    world.spoke.tick()
    assert _phases(world) == ["stopping", "stopped"]


def test_a_restarted_spoke_goes_on_with_a_persistent_workload_that_stops():
    world, intent = _persistent()
    _offer(world, intent, 2, STOPPED)
    _restart(world)
    world.spoke.tick()
    assert _phases(world) == ["stopping", "stopping"]
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _phases(world)[-1] == "stopped"


def test_a_workload_that_is_stopping_gets_no_new_model_token():
    world, intent = _persistent()
    _offer(world, intent, 2, STOPPED)
    (tracked,) = world.spoke.workloads.values()
    tracked.model_expires_at = world.hub.now
    world.spoke.tick()
    assert (world.hub.minted, world.agent.model_tokens) == ({}, [])


def test_a_persistent_workload_is_confirmed_without_a_look_at_its_pods():
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    world.k8s_fail.add("/pods")
    _offer(world, intent, 2, NEXT)
    assert _acked(world)[-1] == (2, 1)


def test_a_persistent_workload_is_still_applied_at_every_offer():
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    world.k8s.objects["statefulsets"].clear()
    _offer(world, intent, 1, NEXT, attempt=2)
    assert list(world.k8s.objects["statefulsets"]) == [_name(intent)]


def test_a_persistent_workload_that_is_gone_is_absent_at_once():
    world = World()
    world.running(workload_class="persistent", deadline_at=None)
    _restart(world)
    world.k8s.objects["statefulsets"].clear()
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("absent", None)


def test_the_agents_key_stays_the_same_when_it_is_applied_again():
    """Else the spoke could not ask the pod that still runs."""
    world, intent = _persistent()
    world.spoke.new_token = lambda: "another"
    _offer(world, intent, 2, NEXT)
    (unit,) = world.k8s.objects["statefulsets"].values()
    env = unit["spec"]["template"]["spec"]["containers"][0]["env"]
    assert "internal-1" in [item.get("value") for item in env]
