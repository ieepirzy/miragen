"""A pod that nobody has seen may still come after its Job has gone. Only time
rules it out, so here time passes: pods come late, leases run out, the API
takes long, answers get lost, the spoke restarts. Whatever happens, no pod may
contradict what the spoke has acknowledged (`ack-after-pods-gone`,
docs/design/spoke-pull-mode.md §3)."""

from __future__ import annotations

import heapq
import itertools
import random
from collections.abc import Callable
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import pytest

from miragen.daemon.spawn.kubernetes_workloads import (
    GENERATION_ANNOTATION,
    WORKLOAD_LABEL,
    KubernetesWorkloadDriver,
)
from miragen.daemon.spoke.loop import _LATE_POD_SECONDS, workload_name
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    DELETED,
    LEASE,
    NEXT,
    RUNNING,
    STOPPED,
    _acked,
    _offer,
    _reports,
    _restart,
)
from tests.test_spoke_pull_mode import World, _later

LATEST = 29.9  # seconds after its Job has gone that a pod comes at the latest
NEVER = 10_000.0  # not while its Job is there
JOBS = f"/apis/batch/v1/namespaces/{NS}/jobs"
STATEFULSETS = f"/apis/apps/v1/namespaces/{NS}/statefulsets"
OWN = {"stopped", "absent", "succeeded", "deleted"}  # say something of their own pod too
EARLIER = {"pending", "running", "failed"}


def _at_the_latest(request: httpx.Request) -> float:
    """When the API server has given up on a request that nobody waits for any
    more. A create ends at its `timeout`, or else after 15 s in the queue and 34
    at work, plus the 7 that etcd may take. For the others, any time is tried."""
    if request.method != "POST":
        return float("inf")
    return float(request.url.params.get("timeout", "49s").removesuffix("s")) + 7


class Timed:
    """One intent, a hub that leases it, and a cluster whose controller makes a
    pod for every Job: `pod_after` it was made, or `late` after it has gone if
    that was sooner. `broken` lists the pods that contradict an acknowledged
    generation."""

    def __init__(self, pod_after: Callable[[], float] = lambda: NEVER,
                 late: Callable[[], float] = lambda: LATEST,
                 ends_after: Callable[[], float | None] = lambda: None, **intent) -> None:
        self.world, self.now = World(), 1000.0
        self.looked_at_after = 0.0  # how long the rest of a claim takes first
        self.pod_after, self.late, self.ends_after = pod_after, late, ends_after
        # By a part of "METHOD path". How long a request takes until it is
        # carried out, and from then until its answer is here.
        self.slow: dict[str, tuple[float, float]] = {}
        # The next one gets no answer: when it is carried out, None for never.
        self.lose: dict[str, float | None] = {}
        self.with_pod: set[str] = set()  # the Jobs that had theirs
        self.due: list[tuple[float, int, Callable[[], None]]] = []
        self.count = itertools.count()
        self.broken: list[str] = []
        self.said: dict[int, set[str]] = {}
        self.acks: dict[int, float] = {}
        self.generation, self.attempt, self.lease_ends = 0, 0, 0.0
        self.world.k8s.pods_linger, self.world.k8s.pods_marked = True, False
        self.answer, self.route = self.world.k8s.handler, self.world.hub._route
        self.world.hub._route = self._hub
        self.world.spoke.monotonic = lambda: self.now
        self.world.spoke.driver = KubernetesWorkloadDriver(
            base_url="https://k8s.invalid", token="t", transport=httpx.MockTransport(self._k8s))
        self.intent = self.world.offer(**intent)
        self.world.hub.intents.clear()
        self.order(NEXT)

    # -- time

    def later(self, seconds: float, what: Callable[[], None]) -> None:
        heapq.heappush(self.due, (self.now + seconds, next(self.count), what))

    def wait(self, seconds: float) -> None:
        until = self.now + seconds
        while self.due and self.due[0][0] <= until:
            self.now, _, what = heapq.heappop(self.due)
            what()
        self.now = until

    # -- the cluster

    def _k8s(self, request: httpx.Request) -> httpx.Response:
        what = f"{request.method} {request.url.path}"
        before, after = next(
            (times for part, times in self.slow.items() if part in what), (0.0, 0.0))
        self.wait(before)
        lost = next((part for part in self.lose if part in what), None)
        if lost is not None:
            seconds = self.lose.pop(lost)
            if seconds is not None and seconds <= _at_the_latest(request):
                self.later(seconds, lambda: self._carry_out(request))
            self.wait(1.0)
            raise httpx.ReadTimeout("lost")
        response = self._carry_out(request)
        self.wait(after)
        return response

    def _carry_out(self, request: httpx.Request) -> httpx.Response:
        jobs = self.world.k8s.objects["jobs"]
        before = dict(jobs)
        response = self.answer(request)
        for name, job in jobs.items():
            if before.get(name) is not job:
                self.later(self.pod_after(), lambda job=job: self._pod_comes(job))
        for name, job in before.items():
            if jobs.get(name) is not job:
                self._job_went(job)
        return response

    def job_vanishes(self) -> None:
        (job,) = self.world.k8s.objects["jobs"].values()
        self.world.k8s.objects["jobs"].clear()
        self._job_went(job)

    def _job_went(self, job: dict) -> None:
        self.later(5.0, lambda: self._pod_goes(job))
        self.later(self.late(), lambda: self._pod_comes(job, late=True))

    def _is_there(self, job: dict) -> bool:
        return self.world.k8s.objects["jobs"].get(job["metadata"]["name"]) is job

    def _pod_comes(self, job: dict, *, late: bool = False) -> None:
        uid, name = job["metadata"]["uid"], job["metadata"]["name"]
        if uid in self.with_pod or self._is_there(job) == late:
            return
        self.with_pod.add(uid)
        self.world.k8s.objects["pods"][uid] = {
            "metadata": {**job["spec"]["template"]["metadata"], "name": f"pod-{uid}", "uid": uid,
                         "ownerReferences": [{"kind": "Job", "name": name, "uid": uid,
                                              "controller": True}]},
            "status": {"phase": "Running", "podIP": "10.0.0.7",
                       "containerStatuses": [{"name": "agent", "state": RUNNING}]}}
        self._check()
        if not self._is_there(job):
            self.later(5.0, lambda: self._pod_goes(job))
        elif (seconds := self.ends_after()) is not None:
            self.later(seconds, lambda: self._pod_ends(job))

    def _pod_ends(self, job: dict) -> None:
        pod = self.world.k8s.objects["pods"].get(job["metadata"]["uid"])
        if pod is not None and self._is_there(job):
            pod["status"].update(phase="Failed", containerStatuses=[
                {"name": "agent", "state": {"terminated": {"exitCode": 1}}}])
            job["status"] = {"failed": 1}

    def _pod_goes(self, job: dict) -> None:
        self.world.k8s.objects["pods"].pop(job["metadata"]["uid"], None)

    # -- the hub

    def order(self, desired: dict, **changes) -> None:
        self.generation, self.lease_ends = self.generation + 1, self.now
        self.desired = {**desired, **changes}

    def _hub(self, path: str, parts: list[str], kind: str, body: dict) -> httpx.Response:
        if kind == "ack":
            if (body["generation"], body["attempt"]) != (self.generation, self.attempt) or (
                    self.now >= self.lease_ends):
                return httpx.Response(409, json={"detail": "lease lost"})
            self.acks[self.generation] = self.now
        elif kind == "observations":
            self.said.setdefault(body["generation"], set()).add(body["phase"])
        response = self.route(path, parts, kind, body)
        self._check()
        return response

    def _check(self) -> None:
        for pod in self.world.k8s.objects["pods"].values():
            made_for = int(pod["metadata"]["annotations"]["miragen.io/generation"])
            for generation in self.acks if pod["status"]["phase"] == "Running" else ():
                # The acknowledgement alone says as much as `pending`.
                words = self.said.get(generation, set()) - {"apply_failed"} or {"pending"}
                if words & OWN and made_for <= generation or (
                        words & EARLIER and made_for < generation):
                    self.broken.append(f"a pod of {made_for} after {generation} was {words}")

    def go(self, seconds: float) -> None:
        end = self.now + seconds
        while True:
            if self.generation not in self.acks and self.now >= self.lease_ends:
                self.attempt += 1
                self.lease_ends = self.now + LEASE - self.looked_at_after
                self.world.hub.intents.append({
                    **self.intent, **self.desired, "generation": self.generation,
                    "attempt": self.attempt})
            self.world.spoke.tick()
            if self.now >= end:
                return
            self.wait(min(5.0, end - self.now))


def _refused(timed: Timed) -> dict:
    return {"deadline_at": (timed.world.hub.now - timedelta(seconds=5)).isoformat()}


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_a_slow_first_look_does_not_shorten_the_time(last):
    """The lease runs from the claim, so its next offer may come soon after."""
    timed = Timed()
    timed.go(0)
    timed.looked_at_after = 50.0
    timed.order(last)
    timed.go(0)
    timed.looked_at_after = 0.0
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
@pytest.mark.parametrize("between", ["another pod", "a restart", "a refusal"])
def test_nothing_that_happens_between_shortens_the_time(between, last):
    pods = [NEVER, 0.0]
    timed = Timed(pod_after=lambda: pods.pop(0) if pods else NEVER, ends_after=lambda: 0.0)
    timed.go(0)
    timed.order(NEXT if between == "another pod" else STOPPED)
    timed.go(1)
    if between == "a restart":
        _restart(timed.world)
    elif between == "a refusal":
        timed.order(NEXT, **_refused(timed))
        timed.go(0)
        assert timed.said[timed.generation] == {"refused"}
    else:
        timed.go(1)  # its pod is seen, and has ended
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and timed.generation in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_a_job_that_comes_right_after_the_look_starts_the_time_anew(last):
    """The one of a start that was not answered: the spoke looks, finds nothing,
    and it is there when the spoke deletes or replaces."""
    timed = Timed()
    timed.lose["POST " + JOBS] = 10.5
    timed.go(8)
    assert timed.said == {1: {"apply_failed"}}
    timed.order(last)
    timed.slow[""], timed.looked_at_after = (1.0, 0.0), 37.0
    timed.go(0)
    timed.slow.clear()
    timed.looked_at_after = 0.0
    assert timed.world.k8s.created >= 1
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_the_time_begins_when_the_job_has_gone_and_not_when_that_was_asked(last):
    pods = [NEVER, 0.0, 0.0]
    timed = Timed(pod_after=lambda: pods.pop(0), ends_after=lambda: 0.0)
    timed.go(0)
    timed.order(last)
    timed.slow["DELETE " + JOBS] = (25.0, 0.0)
    timed.go(0)
    timed.slow.clear()
    timed.go(6)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_the_time_is_as_long_as_a_pod_may_take(last):
    timed = Timed()
    timed.go(0)
    timed.order(STOPPED)
    timed.go(LATEST - 0.5)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_a_job_that_the_spoke_never_heard_of_counts_when_it_is_replaced(last):
    timed = Timed()
    timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(NEXT)
    timed.go(10)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
@pytest.mark.parametrize("fails", ["answer", "profile"])
def test_a_delete_that_failed_may_have_deleted_the_job(fails, last):
    """One that the spoke never heard of, so nothing else tells it."""
    timed = Timed()
    timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(STOPPED)
    timed.lose.update({"DELETE " + JOBS: 0.5} if fails == "answer" else {"DELETE /api/v1/": None})
    timed.go(0)
    assert timed.said[2] == {"apply_failed"}
    timed.go(10)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
@pytest.mark.parametrize("made", [2.0, 26.5, 32.0, 45.0])
def test_nothing_of_a_start_that_failed_comes_after_a_later_order_was_confirmed(
        made, workload_class, last):
    """Whenever that is ordered, as when the connection breaks at once."""
    unit = JOBS if workload_class == "ephemeral" else STATEFULSETS
    for ordered in (0.0, 10.0, 30.5, 40.0):
        timed = Timed(pod_after=lambda: 1.0, workload_class=workload_class)
        timed.lose["POST " + unit] = made
        timed.go(0)
        timed.wait(ordered)
        timed.order(last)
        timed.go(200)
        left = [item["spec"].get("replicas", 1) for kind in ("jobs", "statefulsets")
                for item in timed.world.k8s.objects[kind].values()]
        assert timed.broken == [] and 2 in timed.acks
        assert left == ([1] if last is NEXT else [0] if last is STOPPED and unit != JOBS else [])


@pytest.mark.parametrize("workload_class,desired,write", [
    ("persistent", STOPPED, "PATCH " + STATEFULSETS), ("persistent", NEXT, "PATCH " + STATEFULSETS),
    ("persistent", NEXT, "PUT /api/v1/"), ("ephemeral", NEXT, "PUT /api/v1/"),
    ("ephemeral", STOPPED, "DELETE /api/v1/")])
def test_a_write_that_is_carried_out_late_does_not_undo_a_later_start(
        workload_class, desired, write):
    timed = Timed(pod_after=lambda: 1.0, workload_class=workload_class)
    timed.go(2)
    timed.order(desired)
    timed.lose[write] = 20.0
    timed.go(5)
    assert timed.lose == {} and 2 not in timed.acks
    timed.order(NEXT)
    timed.go(200)
    assert timed.broken == [] and 3 in timed.acks
    objects = timed.world.k8s.objects
    (unit,) = objects["jobs" if workload_class == "ephemeral" else "statefulsets"].values()
    (profile,) = objects["configmaps"].values()
    assert [item["metadata"]["annotations"][GENERATION_ANNOTATION] for item in (unit, profile)] \
        == ["3", "3"] and unit["spec"].get("replicas", 1) == 1


def test_a_deletion_right_after_a_restart_waits_for_what_the_last_spoke_asked_for():
    timed = Timed(pod_after=lambda: 1.0)
    timed.go(0)
    timed.lose["POST " + JOBS] = 25.0
    timed.order(NEXT)
    timed.go(0)
    _restart(timed.world)
    timed.order(DELETED)
    timed.go(200)
    assert 3 in timed.acks and timed.world.k8s.objects["jobs"] == {}


@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
def test_what_comes_while_a_deletion_waits_for_the_list_counts(workload_class):
    """It is made after that look found none, and the answer is here after the time."""
    unit = JOBS if workload_class == "ephemeral" else STATEFULSETS
    timed = Timed(pod_after=lambda: 1.0, workload_class=workload_class)
    timed.lose["POST " + unit] = 26.5
    timed.go(0)
    timed.wait(20)
    timed.order(DELETED)
    timed.go(0)
    timed.wait(4)
    timed.slow["/pods"] = (0.0, 8.0)
    timed.go(0)
    timed.slow.clear()
    assert timed.acks.keys() == set()
    timed.go(200)
    assert 2 in timed.acks
    assert not timed.world.k8s.objects["jobs"] and not timed.world.k8s.objects["statefulsets"]


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
@pytest.mark.parametrize("job", ["watched", "unknown", "unknown, in the watched one's place"])
@pytest.mark.parametrize("order", [STOPPED, NEXT])
@pytest.mark.parametrize("seconds", [2.0, 12.0, 28.0, 45.0])
def test_a_delete_may_be_carried_out_long_after_it_failed(seconds, order, job, last):
    """An unknown Job is one whose start got no answer."""
    timed = Timed()
    if job.endswith("place"):
        timed.go(0)
        timed.order(NEXT)
    if job != "watched":
        timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(order)
    timed.lose["DELETE " + JOBS] = seconds
    timed.go(seconds + 20)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and timed.generation in timed.acks


@pytest.mark.parametrize("order", [STOPPED, NEXT, DELETED])
def test_a_job_whose_delete_failed_is_forgotten_when_it_is_deleted_later(order):
    """Otherwise it would cost some later order one more offer."""
    timed = Timed()
    timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(STOPPED)
    timed.lose["DELETE " + JOBS] = None
    timed.go(0)
    (job,) = timed.world.k8s.objects["jobs"].values()
    assert list(timed.world.spoke.going) == [job["metadata"]["uid"]]
    timed.order(order)
    timed.go(0)
    assert timed.world.spoke.going == {}
    assert job not in timed.world.k8s.objects["jobs"].values()


def test_a_start_that_finds_another_job_made_meanwhile_may_leave_a_pod():
    """The other one goes again before anybody has looked."""
    timed = Timed()
    driver = timed.world.spoke.driver
    create = driver._create

    def taken(namespace, kind, body):
        if kind == "jobs":
            driver._create = create
            create(namespace, kind, body)
            try:
                return create(namespace, kind, body)
            finally:
                timed.job_vanishes()
        return create(namespace, kind, body)

    driver._create = taken
    timed.go(5)
    assert timed.said == {1: {"apply_failed"}}
    timed.order(STOPPED)
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


def test_the_time_begins_again_when_a_later_delete_succeeds():
    timed = Timed()
    timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(STOPPED)
    timed.lose["DELETE " + JOBS] = None
    timed.go(300)
    assert timed.said[2] == {"apply_failed", "stopped"} and timed.broken == []


@pytest.mark.parametrize("word,at,takes", [("absent", 28.0, 5.0), ("stopped", 25.0, 3.0),
                                           ("pending", 28.0, 5.0)])
def test_a_pod_that_comes_while_the_answer_is_on_its_way_counts(word, at, takes):
    """The list of pods is from before it came, and here after the time."""
    timed = Timed(late=lambda: 28.5)
    timed.go(0)
    timed.job_vanishes()
    timed.go(0)
    timed.wait(at)
    if word != "absent":
        timed.order(STOPPED if word == "stopped" else NEXT)
    timed.slow["/pods"] = (0.0, takes)
    timed.go(0)
    timed.slow.clear()
    timed.go(300)
    assert timed.broken == [] and word in timed.said[timed.generation]


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_a_spoke_that_has_just_started_counts_from_before_the_look_too(last):
    """The second list of the order finds no pod yet, and is here after the time."""
    timed = Timed()
    timed.go(0)
    timed.order(STOPPED)
    timed.go(0)
    _restart(timed.world)
    timed.wait(23.5)
    timed.order(last)
    timed.slow["/pods"] = (0.0, 5.0)
    timed.go(0)
    timed.slow.clear()
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("ordered", [
    17.0,   # it comes after the first look found none
    21.5])  # and that look ends after the time
def test_a_job_that_comes_while_the_answers_are_on_their_way_counts(ordered):
    """The one of a start that was not answered, made as late as can be. It
    would run on with nobody watching it."""
    timed = Timed(pod_after=lambda: 15.0)
    timed.lose["POST " + JOBS] = 26.5
    timed.go(0)
    timed.wait(ordered)
    timed.order(STOPPED)
    timed.slow[""] = (3.0, 0.0)
    timed.go(0)
    timed.slow.clear()
    timed.go(300)
    assert timed.broken == [] and timed.world.k8s.objects["jobs"] == {}
    assert timed.world.k8s.created == 2 and 2 in timed.acks  # the profile and the Job


def test_the_pod_of_an_earlier_job_says_nothing_about_the_next_one():
    """Generation 1's pod was seen. The Job of generation 2 was made, but the
    spoke got no answer, and its pod has not come."""
    pods = [0.0, NEVER]
    timed = Timed(pod_after=lambda: pods.pop(0))
    timed.go(5)
    timed.lose["POST " + JOBS] = 0.5
    timed.order(NEXT)
    timed.go(LEASE - 15)
    timed.order(STOPPED)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks and pods == []


def test_the_time_of_each_intent_is_its_own_and_is_forgotten_in_the_end():
    timed, other = Timed(), uuid4()
    timed.go(0)
    timed.order(STOPPED)
    timed.go(0)
    spoke, intent = timed.world.spoke, UUID(timed.intent["intent_id"])
    spoke._pod_may_come(other, None)
    assert spoke._may_come(intent, 1, timed.now) and spoke._may_come(other, 1, timed.now)
    assert not spoke._may_come(uuid4(), 1, timed.now)
    timed.wait(10 * LEASE)
    spoke._pod_may_come(other, None)
    assert list(spoke.late_pods) == [(other, None)]


def test_the_time_is_over_by_the_next_offer():
    """It takes no longer than a lease, and nothing at all when a pod was seen
    and has ended, or when there never was a Job."""
    timed = Timed(pod_after=lambda: 1.0, ends_after=lambda: 1.0)
    timed.go(0)
    for desired, seconds in ((STOPPED, LEASE), (STOPPED, 0.0), (NEXT, 0.0)):
        ordered = timed.now
        timed.order(desired)
        timed.go(LEASE + 30)
        assert timed.acks[timed.generation] - ordered == seconds
    timed.go(LEASE)
    ordered = timed.now
    timed.order(STOPPED)  # of one that ended by itself
    timed.go(LEASE)
    assert timed.acks[timed.generation] == ordered and timed.broken == []


def test_a_job_that_ended_without_a_pod_in_sight_is_no_proof():
    timed = Timed()
    timed.go(0)
    (job,) = timed.world.k8s.objects["jobs"].values()
    job["status"] = {"failed": 1}
    timed.go(0)  # reported, and put away
    assert timed.said[1] >= {"failed"} and timed.world.k8s.objects["jobs"] == {}
    timed.order(STOPPED)
    timed.go(_LATE_POD_SECONDS)
    assert 2 not in timed.acks
    timed.go(LEASE)
    assert 2 in timed.acks


@pytest.mark.parametrize("up", [0.0, _LATE_POD_SECONDS])
def test_a_spoke_that_has_just_started_does_not_know_what_was_deleted_before(up):
    timed = Timed()
    _restart(timed.world)
    timed.wait(up)
    ordered = timed.now
    timed.generation = 1
    timed.order(STOPPED)
    timed.go(LEASE)
    assert timed.acks == {2: ordered + (0.0 if up else LEASE)}


@pytest.mark.parametrize("last", [STOPPED, NEXT, DELETED])
def test_what_went_while_a_new_spoke_was_still_looking_counts(last):
    """The one before it had asked for a delete, and that is carried out before
    the new one has listed the Jobs."""
    timed = Timed()
    timed.go(0)
    timed.order(STOPPED)
    timed.lose["DELETE " + JOBS] = 3.0
    timed.go(0)
    asked = timed.now
    timed.slow[""] = (5.0, 0.0)
    _restart(timed.world)
    timed.slow.clear()
    assert timed.world.spoke.workloads == {}
    timed.wait(asked + 30.5 - timed.now)
    timed.order(last)
    timed.go(300)
    assert timed.broken == [] and 3 in timed.acks


def test_a_job_that_was_found_at_the_start_counts_when_it_vanishes():
    timed = Timed()
    timed.go(0)
    _restart(timed.world)
    timed.go(45)
    timed.job_vanishes()
    timed.order(STOPPED)
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


@pytest.mark.parametrize("after", [12.0, 25.0, 29.0])
@pytest.mark.parametrize("carried_out", ["at once", 0.5, 20.0, 45.0])
@pytest.mark.parametrize("job", ["watched", "unknown"])
def test_a_pod_may_come_after_the_job_that_the_deletion_removes(after, carried_out, job):
    """Also when the delete got no answer, whenever the cluster carries it out:
    the spoke asks again meanwhile. An unknown Job is one whose start got no answer."""
    timed = Timed(late=lambda: after)
    if job == "unknown":
        timed.lose["POST " + JOBS] = 0.5
    timed.go(LEASE - 25)
    timed.order(DELETED)
    if carried_out != "at once":
        timed.lose["DELETE " + JOBS] = carried_out
    timed.go(200)
    assert timed.broken == [] and timed.lose == {} and 2 in timed.acks
    assert timed.said[2] == {"deleting", "deleted"}


def test_a_pod_may_come_after_a_job_that_was_gone_when_the_deletion_came():
    timed = Timed(late=lambda: 29.0)
    timed.go(1)
    timed.job_vanishes()
    timed.order(DELETED)
    timed.go(200)
    assert timed.broken == [] and 2 in timed.acks


@pytest.mark.parametrize("answered", [True, False])
def test_the_deletion_of_a_statefulset_takes_the_same_time(answered):
    timed = Timed(workload_class="persistent")
    timed.go(1)
    timed.order(DELETED)
    ordered = timed.now
    if not answered:
        timed.lose["DELETE " + STATEFULSETS] = 0.5
    timed.go(200)
    assert timed.lose == {}
    assert _LATE_POD_SECONDS <= timed.acks[2] - ordered <= _LATE_POD_SECONDS + 10.0


@pytest.mark.parametrize("seen", [True, False])
def test_a_statefulset_may_make_one_more_pod_after_its_deletion(seen):
    """Whether or not one was seen: it makes a new one when that has gone."""
    world = World()
    world.k8s.pods_linger = True
    intent = world.running(workload_class="persistent")
    pods = world.k8s.objects["pods"]
    if not seen:
        pods.clear()
    world.spoke.tick()
    (pod,) = pods.values() if seen else [None]
    _offer(world, intent, 2, DELETED)
    pods.clear()
    for _ in range(2):
        _later(world, 14.5)
        world.spoke.tick()
        assert _reports(world, 2) == [("deleting", None)] and _acked(world) == [(1, 1)]
    pods["another"] = {
        "metadata": {"name": "another", "uid": "another", "labels": {
            WORKLOAD_LABEL: workload_name(UUID(intent["intent_id"]))}},
        "status": {"phase": "Running"}}
    _later(world, 10)
    world.spoke.tick()
    assert _reports(world, 2) == [("deleting", None)]
    pods.clear()
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("deleted", None) and _acked(world)[-1] == (2, 1)


@pytest.mark.parametrize("gone", ["its pod was seen", "long ago", "stopped before"])
def test_a_deletion_does_not_wait_for_what_cannot_come(gone):
    timed = Timed(pod_after=lambda: 0.5 if gone == "its pod was seen" else NEVER)
    timed.go(10)
    if gone == "long ago":
        timed.job_vanishes()
        timed.go(100)
        assert timed.said[1] == {"pending", "absent"}
    elif gone == "stopped before":
        timed.order(STOPPED)
        timed.go(100)
    timed.order(DELETED)
    ordered = timed.now
    timed.go(100)
    assert timed.broken == [] and timed.acks[timed.generation] - ordered <= 10.0


def test_a_start_that_takes_the_place_of_a_deletion_waits_for_its_pod():
    timed = Timed(late=lambda: 25.0)
    timed.go(1)
    timed.order(DELETED)
    timed.go(2)
    timed.order(NEXT)
    timed.go(200)
    assert timed.broken == [] and 3 in timed.acks


@pytest.mark.parametrize("last", [STOPPED, DELETED])
@pytest.mark.parametrize("seed", range(20))
def test_no_order_of_events_breaks_the_promise(seed, last):
    """Pods come at once or late, and orders within seconds or after a lease."""
    chance = random.Random(seed)
    timed = Timed(pod_after=lambda: chance.choice([0.5, 20.0, NEVER]),
                  late=lambda: chance.choice([0.5, 20.0, LATEST]),
                  ends_after=lambda: chance.choice([None, 0.5, 0.5]))
    for _ in range(40):
        happens = chance.choice(["run", "run", "stop", "stop", "refused", "restart", "slow",
                                 "lost", "lost"])
        if happens == "restart":
            _restart(timed.world)
        elif happens == "slow":
            timed.slow[""] = chance.choice([(0.0, 0.0), (1.0, 0.0), (0.0, 3.0)])
            timed.looked_at_after = chance.choice([0.0, 50.0])
        elif happens == "lost":
            timed.lose.update(chance.choice([
                {"POST " + JOBS: 0.5}, {"POST " + JOBS: 10.0}, {"POST " + JOBS: 26.5},
                {"DELETE " + JOBS: 0.5},
                {"DELETE " + JOBS: 12.0}, {"DELETE " + JOBS: 45.0}, {"DELETE " + JOBS: None},
                {"DELETE /api/v1/": None}]))
        else:
            timed.order(STOPPED if happens == "stop" else NEXT,
                        **(_refused(timed) if happens == "refused" else {}))
        timed.go(chance.choice([0.0, 2.0, 4.0, 10.0, 35.0, LEASE]))
    timed.order(last)
    timed.slow.clear()
    timed.looked_at_after = 0.0
    timed.go(8 * LEASE)
    assert timed.broken == [] and timed.generation in timed.acks
    assert {STOPPED["desired_state"], DELETED["desired_state"]} \
        & timed.said[timed.generation] == {last["desired_state"]}
    assert timed.world.k8s.objects["jobs"] == timed.world.k8s.objects["pods"] == {}
