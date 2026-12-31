"""What `ack-after-pods-gone` in the heartbeat promises, word by word
(docs/design/spoke-pull-mode.md §3). The hub starts the next job on it."""

from __future__ import annotations

import pytest

from miragen.daemon.spawn.kubernetes_workloads import GENERATION_ANNOTATION
from miragen.daemon.spoke.loop import (
    _LATE_POD_SECONDS,
    _UNOFFERED_SECONDS,
    ORGANIZATION_LABEL,
)
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    NEXT,
    RUNNING,
    STOPPED,
    _acked,
    _jobs_created,
    _later,
    _name,
    _new_pod,
    _new_pod_ended,
    _offer,
    _pod_goes,
    _reports,
    _restart,
    _tick,
    _world,
)
from tests.test_spoke_pull_mode import OTHER, TENANT, World, _config

WORDS = ["stopped", "absent", "succeeded", "failed", "pending", "running"]


def _clock(world: World) -> list[float]:
    now = [1000.0]
    world.spoke.monotonic = lambda: now[0]
    return now


def _never_seen() -> tuple[World, dict, list[float]]:
    """An agent whose Job was made, and whose pod has not come yet."""
    world = World()
    now = _clock(world)
    world.k8s.pods_linger = True
    intent = world.offer()
    world.spoke.tick()
    assert _reports(world, 1) == [("pending", None)]
    return world, intent, now


def _second(world: World, intent: dict, word: str) -> None:
    """The next generation, brought to where the spoke would say `word`."""
    _offer(world, intent, 2, STOPPED if word == "stopped" else NEXT)
    if word == "absent":
        world.k8s.objects["jobs"].clear()
    elif word == "running":
        _new_pod(world, intent)
    elif word == "failed":
        _new_pod_ended(world, intent)
    elif word == "succeeded":
        _new_pod(world, intent, phase="Succeeded", state={"terminated": {"exitCode": 0}})
        world.k8s.objects["jobs"][_name(intent)]["status"] = {"succeeded": 1}


def _said(world: World, word: str) -> bool:
    return word in [phase for phase, _ in _reports(world, 2)]


@pytest.mark.parametrize("word", WORDS)
def test_none_of_them_is_said_while_an_earlier_pod_is_left(word):
    world, intent = _world()
    now = _clock(world)
    _second(world, intent, word)
    for attempt in (2, 3):
        now[0] += 10 * _LATE_POD_SECONDS
        world.spoke.tick()
        _offer(world, intent, 2, STOPPED if word == "stopped" else NEXT, attempt=attempt)
    assert _acked(world) == [(1, 1)] and _reports(world, 2) == [("apply_failed", None)]
    _pod_goes(world, intent)
    _offer(world, intent, 2, STOPPED if word == "stopped" else NEXT, attempt=4)
    now[0] += _LATE_POD_SECONDS
    world.spoke.tick()
    assert _acked(world)[-1] == (2, 4) and _reports(world, 2)[-1][0] == word


@pytest.mark.parametrize("word", WORDS)
def test_none_of_them_is_said_at_the_first_look_when_an_earlier_pod_may_still_come(word):
    world, intent, now = _never_seen()
    _second(world, intent, word)
    world.spoke.tick()
    assert _acked(world) == [(1, 1)] and _reports(world, 2) == []
    _offer(world, intent, 2, STOPPED if word == "stopped" else NEXT, attempt=2)
    now[0] += _LATE_POD_SECONDS
    world.spoke.tick()
    assert _acked(world)[-1] == (2, 2) and _reports(world, 2)[-1][0] == word


@pytest.mark.parametrize("word", ["stopped", "absent"])
def test_neither_is_said_while_its_own_pod_is_left(word):
    world, intent = _world()
    now = _clock(world)
    if word == "absent":
        world.k8s.objects["jobs"].clear()
    else:
        _offer(world, intent, 2, STOPPED)
    for _ in range(3):
        now[0] += 10 * _LATE_POD_SECONDS
        world.spoke.tick()
    assert word not in [body["phase"] for _, body in world.hub.reports]
    _pod_goes(world, intent)
    if word == "stopped":
        _offer(world, intent, 2, STOPPED, attempt=2)
    world.spoke.tick()  # its pod was seen: no second look
    assert world.hub.reports[-1][1]["phase"] == word


def test_succeeded_leaves_no_pod_of_its_own_and_none_comes():
    """Kubernetes' part of it: a Job counts a pod as succeeded when all its
    containers have ended well, and this Job never makes a second one."""
    world, intent, _ = _never_seen()
    spec = world.k8s.objects["jobs"][_name(intent)]["spec"]
    assert spec["backoffLimit"] == 0 and spec["template"]["spec"]["restartPolicy"] == "Never"
    assert not spec.keys() & {"parallelism", "completions", "completionMode", "podFailurePolicy",
                              "podReplacementPolicy", "backoffLimitPerIndex", "successPolicy"}


def test_failed_says_nothing_about_its_own_pod():
    """Why `failed` is left out: a Job counts a pod as failed as soon as it is
    to be deleted, as at the Job's deadline."""
    world, intent = _world()
    (pod,) = world.k8s.objects["pods"].values()
    pod["metadata"]["deletionTimestamp"] = "2026-10-23T10:00:00Z"
    world.k8s.objects["jobs"][_name(intent)]["status"] = {"failed": 1}
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "pod-uid-1")
    assert pod["status"]["phase"] == "Running"


@pytest.mark.parametrize("desired", [NEXT, STOPPED])
def test_refused_says_nothing_about_earlier_pods(desired):
    world, intent = _world()
    world.spoke.config = _config(namespaces={"elsewhere": {
        "classes": ["ephemeral"], "organizations": [intent["organization_id"]]}})
    _offer(world, intent, 2, desired)
    assert _reports(world, 2) == [("refused", None)] and _acked(world)[-1] == (2, 1)
    (pod,) = world.k8s.objects["pods"].values()
    assert pod["status"]["phase"] == "Running"


# -- `absent` when the pod was never seen ------------------------------------------


def test_a_job_that_is_gone_before_its_pod_was_seen_is_absent_only_later():
    world, _, now = _never_seen()
    world.k8s.objects["jobs"].clear()
    world.spoke.tick()
    now[0] += _LATE_POD_SECONDS - 1
    world.spoke.tick()
    assert _reports(world, 1) == [("pending", None)]
    now[0] += 1
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("absent", None) and world.spoke.workloads == {}


def test_a_pod_that_comes_meanwhile_is_waited_for():
    world, intent, now = _never_seen()
    jobs = world.k8s.objects["jobs"]
    job = dict(jobs)
    jobs.clear()
    world.spoke.tick()
    jobs.update(job)
    world.k8s.add_pod(_name(intent), phase="Running", state=RUNNING)
    jobs.clear()
    for _ in range(3):
        now[0] += _LATE_POD_SECONDS
        world.spoke.tick()
    assert _reports(world, 1) == [("pending", None)]
    _pod_goes(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("absent", None)


def test_the_first_generation_is_not_absent_at_once_when_the_next_ones_start_failed():
    """The failed start had deleted its Job a moment ago."""
    world, intent, now = _never_seen()
    world.k8s_fail.add(f"PUT /api/v1/namespaces/{NS}/configmaps")
    _offer(world, intent, 2, NEXT)
    world.k8s_fail.clear()
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {} and _reports(world, 1) == [("pending", None)]
    # The next offer of that start is the second look, so it needs no third.
    now[0] += _LATE_POD_SECONDS - 1
    _offer(world, intent, 2, NEXT, attempt=2)
    assert _acked(world)[-1] == (2, 2) and _reports(world, 2)[-1] == ("pending", None)


def test_a_start_after_a_job_that_vanished_unseen_looks_twice():
    world, intent, _ = _never_seen()
    world.k8s.objects["jobs"].clear()
    world.spoke.tick()
    _offer(world, intent, 2, NEXT)
    world.spoke.tick()
    assert _acked(world) == [(1, 1)] and _reports(world, 2) == []
    _offer(world, intent, 2, NEXT, attempt=2)
    assert _acked(world)[-1] == (2, 2) and _reports(world, 2) == [("pending", None)]


def test_a_start_that_failed_before_it_deleted_the_old_job_has_not_looked_yet():
    world, intent, _ = _never_seen()
    world.k8s_fail.add("DELETE /apis/batch")
    _offer(world, intent, 2, NEXT)
    world.k8s_fail.clear()
    assert _reports(world, 2) == [("apply_failed", None)]
    _offer(world, intent, 2, NEXT, attempt=2)
    assert _acked(world) == [(1, 1)] and len(world.k8s.objects["jobs"]) == 1
    _offer(world, intent, 2, NEXT, attempt=3)
    assert _acked(world)[-1] == (2, 3) and _reports(world, 2)[-1] == ("pending", None)


def test_a_job_that_is_gone_is_not_absent_while_the_hub_may_offer_it_again():
    """Else the spoke would forget it, and start it a second time."""
    world = World()
    now = _clock(world)
    world.hub.fail["ack"] = [503]
    intent = world.offer()
    _tick(world)
    assert _acked(world) == []
    _restart(world)
    world.k8s.add_pod(_name(intent), phase="Running", state=RUNNING)
    world.spoke.tick()
    assert _reports(world, 1) == [("running", "pod-uid-1")]
    _pod_goes(world, intent)
    world.k8s.objects["jobs"].clear()
    now[0] += _LATE_POD_SECONDS
    world.spoke.tick()
    assert _reports(world, 1) == [("running", "pod-uid-1")]
    _offer(world, intent, 1, NEXT, attempt=2)
    assert _reports(world, 1)[-1] == ("absent", None) and _jobs_created(world) == 1


@pytest.mark.parametrize("generation", ["1", "2"])
def test_another_job_says_nothing_about_this_generation(generation):
    """One that somebody else made, or a start that was not answered."""
    world, intent = _world()
    _clock(world)
    world.spoke.tick()
    before = _reports(world, 1)
    _pod_goes(world, intent)
    job = world.k8s.objects["jobs"][_name(intent)]
    job["metadata"].update(uid="another", annotations={
        **job["metadata"]["annotations"], "miragen.io/generation": generation})
    _new_pod_ended(world, intent)
    world.spoke.tick()
    assert _reports(world, 1) == before and world.k8s.objects["jobs"] != {}


def test_an_ended_job_is_deleted_later_when_that_failed():
    """The Job would stay for days, and its profile for good."""
    world, intent = _world()
    _pod_goes(world, intent)
    _new_pod_ended(world, intent)
    world.k8s_fail.add("DELETE /apis/batch")
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "new") and world.k8s.objects["jobs"] != {}
    world.k8s_fail.clear()
    world.spoke.tick()
    assert (world.k8s.objects["jobs"], world.k8s.objects["configmaps"]) == ({}, {})


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("ends", ["ended", "vanished"])
def test_a_profile_is_deleted_later_when_that_failed(ends, restarted):
    if restarted and ends == "vanished":
        pytest.skip("only its Job shows a new spoke that there was a workload")
    world, intent = _world()
    _pod_goes(world, intent)
    if ends == "ended":
        _new_pod_ended(world, intent)
    else:
        world.k8s.objects["jobs"].clear()
    world.k8s_fail.add("DELETE /api/v1")
    for _ in range(2):
        world.spoke.tick()
        assert world.k8s.objects["configmaps"] != {}
    if restarted:
        _restart(world)
        _later(world, _LATE_POD_SECONDS + _UNOFFERED_SECONDS)
    world.k8s_fail.clear()
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == ("failed" if ends == "ended" else "absent")
    assert (world.k8s.objects["jobs"], world.k8s.objects["configmaps"]) == ({}, {})
    assert world.spoke.workloads == {}


def test_a_job_in_the_place_of_one_that_vanished_keeps_its_profile():
    world, intent = _world()
    _pod_goes(world, intent)
    (job,) = world.k8s.objects["jobs"].values()
    world.k8s.objects["jobs"].clear()
    look = world.spoke.driver.look

    def then_replaced(*args, **kwargs):
        job["metadata"]["uid"] = "another"
        world.k8s.objects["jobs"][_name(intent)] = job
        return look(*args, **kwargs)

    world.spoke.driver.look = then_replaced
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "absent" and world.spoke.workloads == {}
    assert world.k8s.objects["jobs"] != {} and world.k8s.objects["configmaps"] != {}


def test_the_profile_of_the_next_generation_is_not_taken_for_a_leftover():
    """Its Job was asked for without an answer, and needs it."""
    world, intent = _world()
    _pod_goes(world, intent)
    world.k8s.objects["jobs"].clear()
    world.k8s_fail.add("DELETE /api/v1")
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "absent"
    world.k8s_fail = {"POST /apis/batch"}
    _offer(world, intent, 2, NEXT)
    world.spoke.tick()
    assert _reports(world, 2) == [("apply_failed", None)]
    (profile,) = world.k8s.objects["configmaps"].values()
    assert profile["metadata"]["annotations"][GENERATION_ANNOTATION] == "2"


@pytest.mark.parametrize("label,stays", [(OTHER.hex, True), ("", True), (None, False),
                                         (TENANT.hex, False)])
def test_another_organizations_profile_stays_when_a_job_has_ended(label, stays, caplog):
    world, intent = _world()
    _pod_goes(world, intent)
    _new_pod_ended(world, intent)
    (profile,) = world.k8s.objects["configmaps"].values()
    profile["metadata"]["labels"] = {} if label is None else {ORGANIZATION_LABEL: label}
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "new") and world.k8s.objects["jobs"] == {}
    assert bool(world.k8s.objects["configmaps"]) == stays
    assert ("the ConfigMap of" in caplog.text) == stays


def test_a_stop_that_failed_leaves_the_agent_as_it_was():
    """It is still watched, and still gets its deliveries."""
    world, intent = _world()
    world.k8s_fail.add("DELETE /apis/batch")
    _offer(world, intent, 2, STOPPED)
    assert _reports(world, 2) == [("apply_failed", None)]
    delivery = world.deliver(intent, "turn")
    world.spoke.tick()
    assert world.hub.settled[delivery["delivery_id"]]["status"] == "accepted"
    _pod_goes(world, intent)
    _new_pod_ended(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "new")


def test_an_ended_job_that_goes_by_itself_after_the_last_report_leaves_nothing():
    world, intent = _world()
    _pod_goes(world, intent)
    _new_pod_ended(world, intent)
    look = world.spoke.driver.look

    def then_gone(*args, **kwargs):
        world.k8s.objects["jobs"].clear()
        return look(*args, **kwargs)

    world.spoke.driver.look = then_gone
    world.spoke.tick()
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "new")
    assert world.k8s.objects["configmaps"] == {}


def test_a_job_that_comes_after_the_last_report_does_not_go_with_the_ended_one():
    world, intent = _world()
    _pod_goes(world, intent)
    _new_pod_ended(world, intent)
    look = world.spoke.driver.look
    (job,) = world.k8s.objects["jobs"].values()

    def then_replaced(*args, **kwargs):
        job["metadata"]["uid"] = "another"
        return look(*args, **kwargs)

    world.spoke.driver.look = then_replaced
    world.spoke.tick()
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("failed", "new")
    assert world.k8s.objects["jobs"] != {} and world.k8s.objects["configmaps"] != {}
