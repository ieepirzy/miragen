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

from miragen.daemon.spawn.kubernetes_workloads import KubernetesWorkloadDriver
from miragen.daemon.spoke.loop import _LATE_POD_SECONDS
from tests.test_spoke_earlier_pod import LEASE, NEXT, RUNNING, STOPPED, _restart
from tests.test_spoke_pull_mode import World

LATEST = 25.0  # seconds after its Job was made that a pod comes at the latest
OWN = {"stopped", "absent", "succeeded"}  # say something of their own pod too
EARLIER = {"pending", "running", "failed"}


class Timed:
    """One intent, a hub that leases it, and a cluster whose controller makes
    the pod of every Job, also when the Job has gone by then. `broken` lists the
    pods that contradict an acknowledged generation."""

    def __init__(self, pod_after: Callable[[], float] = lambda: LATEST,
                 ends_after: Callable[[], float | None] = lambda: None) -> None:
        self.world, self.now, self.api_seconds = World(), 1000.0, 0.0
        self.looked_at_after = 0.0  # how long the rest of a claim takes first
        self.pod_after, self.ends_after = pod_after, ends_after
        self.lose: list[float] = []  # answers to lose: when the request is carried out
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
        self.intent = self.world.offer()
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
        self.wait(self.api_seconds)
        if request.method == "POST" and request.url.path.endswith("/jobs") and self.lose:
            self.later(self.lose.pop(), lambda: self._carry_out(request))
            self.wait(1.0)
            raise httpx.ReadTimeout("lost")
        return self._carry_out(request)

    def _carry_out(self, request: httpx.Request) -> httpx.Response:
        jobs = self.world.k8s.objects["jobs"]
        before = dict(jobs)
        response = self.answer(request)
        for name, job in jobs.items():
            if before.get(name) is not job:
                self.later(self.pod_after(), lambda job=job: self._pod_comes(job))
        for name, job in before.items():
            if jobs.get(name) is not job:
                self.later(5.0, lambda job=job: self._pod_goes(job))
        return response

    def _is_there(self, job: dict) -> bool:
        return self.world.k8s.objects["jobs"].get(job["metadata"]["name"]) is job

    def _pod_comes(self, job: dict) -> None:
        uid, name = job["metadata"]["uid"], job["metadata"]["name"]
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
                words = self.said.get(generation, set())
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


@pytest.mark.parametrize("last", [STOPPED, NEXT])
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


@pytest.mark.parametrize("last", [STOPPED, NEXT])
@pytest.mark.parametrize("between", ["another pod", "a restart", "a refusal"])
def test_nothing_that_happens_between_shortens_the_time(between, last):
    pods = [LATEST, 0.0]
    timed = Timed(pod_after=lambda: pods.pop(0) if pods else LATEST, ends_after=lambda: 0.0)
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


@pytest.mark.parametrize("last", [STOPPED, NEXT])
def test_a_job_that_comes_right_after_the_look_starts_the_time_anew(last):
    """The one of a start that was not answered: the spoke looks, finds nothing,
    and it is there when the spoke deletes or replaces."""
    timed = Timed(pod_after=lambda: 30.0)
    timed.lose = [10.5]
    timed.go(8)
    assert timed.said == {1: {"apply_failed"}}
    timed.order(last)
    timed.api_seconds, timed.looked_at_after = 1.0, 37.0
    timed.go(0)
    timed.api_seconds = timed.looked_at_after = 0.0
    assert timed.world.k8s.created >= 1
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


def test_the_pod_of_an_earlier_job_says_nothing_about_the_next_one():
    """Generation 1's pod was seen. The Job of generation 2 was made, but the
    spoke got no answer, and its pod has not come."""
    pods = [0.0, 60.0]
    timed = Timed(pod_after=lambda: pods.pop(0))
    timed.go(5)
    timed.lose = [0.5]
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
    assert spoke._may_come(intent, 1) and spoke._may_come(other, 1)
    timed.wait(10 * LEASE)
    spoke._pod_may_come(other, None)
    assert list(spoke.late_pods) == [other]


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
    timed = Timed(pod_after=lambda: 1000.0)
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


def test_a_job_that_was_found_at_the_start_counts_when_it_vanishes():
    timed = Timed(pod_after=lambda: 60.0)
    timed.go(0)
    _restart(timed.world)
    timed.go(45)
    timed.world.k8s.objects["jobs"].clear()
    timed.order(STOPPED)
    timed.go(300)
    assert timed.broken == [] and 2 in timed.acks


@pytest.mark.parametrize("seed", range(20))
def test_no_order_of_events_breaks_the_promise(seed):
    """Pods come at once or late, and orders within seconds or after a lease.
    With these numbers 8 of the 20 seeds found the fault while the promise
    rested on a second look instead of on time."""
    chance = random.Random(seed)
    timed = Timed(pod_after=lambda: chance.choice([0.5, LATEST]),
                  ends_after=lambda: chance.choice([None, 0.5, 0.5]))
    for _ in range(40):
        happens = chance.choice(["run", "run", "stop", "stop", "refused", "restart", "slow", "lost"])
        if happens == "restart":
            _restart(timed.world)
        elif happens == "slow":
            timed.api_seconds = chance.choice([0.0, 1.0])
            timed.looked_at_after = chance.choice([0.0, 50.0])
        elif happens == "lost":
            timed.lose = [chance.choice([0.5, 10.0])]
        else:
            timed.order(STOPPED if happens == "stop" else NEXT,
                        **(_refused(timed) if happens == "refused" else {}))
        timed.go(chance.choice([0.0, 2.0, 4.0, LEASE]))
    timed.order(STOPPED)
    timed.api_seconds = timed.looked_at_after = 0.0
    timed.go(6 * LEASE)
    assert timed.broken == []
    assert timed.generation in timed.acks and "stopped" in timed.said[timed.generation]
    assert timed.world.k8s.objects["jobs"] == timed.world.k8s.objects["pods"] == {}
