"""One organization's workload, and an item of the hub that names its intent
for another one. Nothing of that reaches the agent, and what the spoke keeps of
the workload stays as it was. (Whose the objects in the cluster are:
test_spoke_ending.py.)"""

from __future__ import annotations

import logging
from datetime import timedelta
from uuid import UUID, uuid4

import pytest

from miragen.daemon.spoke.loop import ORGANIZATION_LABEL
from miragen.daemon.spoke.resolve import source_sha256
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    DELETED,
    NEXT,
    STOPPED,
    _acked,
    _offer,
    _reports,
    _restart,
    _tick,
)
from tests.test_spoke_pull_mode import OTHER, TENANT, World

CLASSES = ["ephemeral", "persistent"]
KEPT = "this spoke runs or deletes the workload for another organization"


def _world(workload_class: str = "ephemeral") -> tuple[World, dict]:
    """TENANT's agent, in a namespace that serves OTHER too."""
    world = World(namespaces={
        NS: {"classes": CLASSES, "organizations": [str(TENANT), str(OTHER)],
             "edf": {"presets": ["mirarun-default"]}}})
    world.k8s.pods_linger = True
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "running"
    return world, intent


def _at_the_agent(world: World) -> list[str]:
    return [what for who, what in world.timeline if who == "agent"]


def _reason(world: World) -> str | None:
    return world.hub.reports[-1][1].get("reason")


# -- deliveries ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["launch", "turn", "answer", "resume", "abandon", "discard"])
@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_delivery_reaches_only_its_own_organizations_agent(kind, workload_class, caplog):
    world, intent = _world(workload_class)
    with caplog.at_level(logging.WARNING):
        delivery = world.deliver(intent, kind, organization_id=str(OTHER))
        world.spoke.tick()
        world.spoke.tick()
    assert _at_the_agent(world) == [] and world.spoke.runs == {}
    settled = world.hub.settled[delivery["delivery_id"]]
    assert (settled["status"], settled["detail"]) == (
        "rejected", "no workload for this intent on this spoke")
    assert f"is for organization {OTHER}" in caplog.text
    own = world.deliver(intent, kind)
    world.spoke.tick()
    assert world.hub.settled[own["delivery_id"]]["status"] == "accepted"


def test_an_edf_is_not_resolved_under_another_organizations_namespace():
    """Without a workload of its own, the namespace is the one the hub names."""
    world, intent = _world()
    edf = {"apiVersion": "mirarun.io/v1alpha1", "kind": "Environment",
           "metadata": {"name": "analyst"},
           "spec": {"executor": {"kind": "model", "model": "claude-code:sonnet"},
                    "workspace": {"repositories": []}, "tools": {"preset": "mirarun-default"}}}
    payload = {"revision_id": str(uuid4()), "edf": edf, "source_sha256": source_sha256(edf),
               "namespace": "agents-elsewhere", "instructions": ""}
    own = world.deliver(intent, "resolve", payload=payload)
    others = world.deliver(intent, "resolve", payload=payload, organization_id=str(OTHER))
    world.spoke.tick()
    assert world.hub.settled[own["delivery_id"]]["status"] == "accepted"
    assert world.hub.settled[others["delivery_id"]]["status"] == "rejected"


# -- runs and results ------------------------------------------------------------


def _open(intent: dict, organization: UUID, run_intent: str, after: int, run: str) -> dict:
    return {"organization_id": str(organization), "run_intent_id": run_intent,
            "intent_id": intent["intent_id"], "run_id": run, "last_event_sequence": after}


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("run", ["run-7", "run-8"])
def test_a_run_goes_up_only_for_the_organization_whose_agent_had_it(run, order):
    """The other one names the same run of the agent and another position in
    it, or another run."""
    world, intent = _world()
    _restart(world)
    own, others = str(uuid4()), str(uuid4())
    world.hub.cursors.update({own: 1, others: 3})
    world.hub.open = [_open(intent, TENANT, own, 1, "run-7"),
                      _open(intent, OTHER, others, 3, run)][::order]
    world.agent.events = [{"seq": n, "type": "e"} for n in (1, 2, 3, 4)]
    world.spoke.resync_open_runs()
    world.spoke.tick()
    assert {path for path, _ in world.hub.pages} == {f"runs/{own}/events"}
    assert [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]] == [2, 3, 4]


def test_a_turns_record_is_not_asked_of_another_organizations_agent():
    world, intent = _world("persistent")
    world.deliver(intent, "turn")
    world.spoke.tick()
    assert len(world.spoke.pending_results) == 1
    world.spoke.workloads[UUID(intent["intent_id"])].organization_id = OTHER
    before = _at_the_agent(world)
    world.spoke.tick()
    assert (_at_the_agent(world), world.spoke.pending_results) == (before, {})


# -- what the agent is given -----------------------------------------------------


@pytest.mark.parametrize("workload_class", CLASSES)
def test_nothing_is_sent_to_a_unit_that_carries_another_organizations_label(workload_class):
    world, intent = _world(workload_class)
    launch = world.deliver(intent, "launch", credentials={"secret_env": {}, "model": {
        "env": "MODEL_TOKEN", "token": "t",
        "expires_at": (world.hub.now + timedelta(minutes=15)).isoformat()}})
    world.spoke.tick()
    assert world.hub.settled[launch["delivery_id"]]["status"] == "accepted"
    (unit,) = world.k8s.objects["jobs" if workload_class == "ephemeral" else "statefulsets"].values()
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    world.agent.events = [{"seq": 1, "type": "e"}]
    before = _at_the_agent(world)
    world.hub.now += timedelta(minutes=14)
    abandon = world.deliver(intent, "abandon", lease_expires_at=None)
    world.spoke.tick()
    assert _at_the_agent(world) == before and world.agent.model_tokens == []
    assert world.hub.settled[abandon["delivery_id"]]["status"] == "rejected"
    del unit["metadata"]["labels"][ORGANIZATION_LABEL]  # as for an order: nobody else's
    world.hub.now += timedelta(minutes=2)
    world.spoke.tick()
    assert len(world.agent.model_tokens) == 1


# -- orders ----------------------------------------------------------------------


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_an_order_does_not_touch_what_the_spoke_runs_for_another_organization(
        workload_class, desired):
    """Also when nothing in the cluster says so any more."""
    world, intent = _world(workload_class)
    kept = world.spoke.workloads[UUID(intent["intent_id"])]
    for store in world.k8s.objects.values():
        store.clear()
    before = len(world.timeline)
    world.hub.fail["claim"] = [503, 503]  # so that `watch` does not notice it first
    world.spoke.handle_intent(_claimed(world, intent, 2, desired))
    assert _reports(world, 2) == [("refused", None)] and _reason(world) == KEPT
    assert not [what for who, what in list(world.timeline)[before:] if who == "k8s"]
    assert world.spoke.workloads == {UUID(intent["intent_id"]): kept}


def test_an_order_does_not_end_another_organizations_deletion():
    """Its last pod is still there, which a start does not look at."""
    world, intent = _world()
    _offer(world, intent, 2, DELETED)
    assert _reports(world, 2) == [("deleting", None)]
    _offer(world, intent, 3, NEXT, organization_id=str(OTHER))
    assert _reports(world, 3) == [("refused", None)] and _reason(world) == KEPT
    assert world.k8s.objects["jobs"] == {}
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("deleted", None) and _acked(world)[-1] == (2, 1)
    assert world.spoke.deletions == {}


def test_a_start_ends_the_deletion_of_its_own_organization():
    """The deletion would go on, and take the new workload with it."""
    world, intent = _world()
    _offer(world, intent, 2, DELETED)
    _offer(world, intent, 3, NEXT)
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert world.spoke.deletions == {} and world.k8s.objects["jobs"] != {}
    assert ("deleted", None) not in _reports(world, 2)


@pytest.mark.parametrize("answers", [(503,), (503, 503)])
def test_a_refusal_acknowledges_nothing_of_the_other_organization(answers):
    """The hub answered TENANT's acknowledgement with an error, and then the
    refusal's too, or not."""
    world, intent = _world("persistent")
    world.hub.fail["ack"] = list(answers)
    kept = []
    for organization in (TENANT, OTHER):
        world.hub.intents.append({**intent, "generation": 2, **NEXT,
                                  "organization_id": str(organization)})
        if organization == OTHER:
            world.spoke.retry_acks = lambda: None  # not in this tick
        _tick(world)
        kept.append(world.spoke.workloads[UUID(intent["intent_id"])])
    assert kept[0] is kept[1] and (kept[0].generation, kept[0].acked) == (2, False)
    left = [TENANT, OTHER][:len(answers)]
    assert list(world.spoke.pending_acks) == [(item, kept[0].intent_id) for item in left]
    del world.spoke.retry_acks
    world.spoke.tick()
    assert kept[0].acked and world.spoke.pending_acks == {}
    acked = [path.split("/")[1] for path, body in world.hub.acks if body["generation"] == 2]
    assert sorted(acked) == sorted([str(TENANT), str(OTHER)])


def test_a_refusal_does_not_start_the_other_organizations_wait_anew():
    """TENANT's stop waits for its pod. The hub is told why at the next offer."""
    world, intent = _world()
    _offer(world, intent, 2, STOPPED)
    _offer(world, intent, 2, STOPPED, organization_id=str(OTHER))
    assert _reports(world, 2) == [("refused", None)]
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _reports(world, 2)[1:] == [("apply_failed", None)]


def test_a_wait_counts_only_for_its_own_organization():
    """Nothing is left of the workload, but a pod may still come. The first
    offer of each only waits, without saying why."""
    world, _ = _world()
    intent = world.offer()
    world.spoke.tick()
    _offer(world, intent, 2, STOPPED)
    _offer(world, intent, 2, STOPPED, organization_id=str(OTHER))
    assert (_acked(world)[-1][0], _reports(world, 2)) == (1, [])


def _claimed(world: World, intent: dict, generation: int, desired: dict):
    world.hub.intents.append({**intent, "generation": generation, **desired,
                              "organization_id": str(OTHER)})
    world.hub.fail.clear()
    (claimed,) = world.spoke.hub.claim_intents(1, wait_seconds=0)
    return claimed
