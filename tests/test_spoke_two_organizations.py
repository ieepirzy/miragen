"""One organization's workload, and an item of the hub that names its intent
for another one. Nothing of that reaches the agent, and what the spoke keeps of
the workload stays as it was. (Whose the objects in the cluster are:
test_spoke_ending.py.)"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import pytest

from miragen.daemon.spoke.loop import (
    _LATE_POD_SECONDS,
    ORGANIZATION_ANNOTATION,
    ORGANIZATION_LABEL,
)
from miragen.daemon.spoke.resolve import source_sha256
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    DELETED,
    NEXT,
    STOPPED,
    _acked,
    _offer,
    _reports,
    _later,
    _restart,
    _tick,
)
from tests.test_spoke_ending import ANOTHERS, _serve
from tests.test_spoke_pull_mode import OTHER, TENANT, World, _config

CLASSES = ["ephemeral", "persistent"]
KEPT = "this spoke runs or ends the workload for another organization"
KINDS = {"ephemeral": "jobs", "persistent": "statefulsets"}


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


def test_an_open_run_that_names_no_organization_is_left_out(caplog):
    world, intent = _world()
    _restart(world)
    items = [_open(intent, TENANT, str(uuid4()), 0, run) for run in ("run-7", "run-8")]
    del items[0]["organization_id"]
    world.spoke.hub._get = lambda route: httpx.Response(200, json={"runs": items})
    world.spoke.resync_open_runs()
    assert [run.agent_run_id for run in world.spoke.runs.values()] == ["run-8"]
    assert "skipping a malformed open run" in caplog.text


def test_a_turns_record_is_not_asked_of_another_organizations_agent():
    world, intent = _world("persistent")
    world.deliver(intent, "turn")
    world.spoke.tick()
    assert len(world.spoke.pending_results) == 1
    tracked = world.spoke.workloads.pop((TENANT, UUID(intent["intent_id"])))
    tracked.organization_id = OTHER
    world.spoke.workloads[OTHER, tracked.intent_id] = tracked
    before = _at_the_agent(world)
    world.spoke.tick()
    assert (_at_the_agent(world), world.spoke.pending_results) == (before, {})


def test_a_turn_that_its_agent_forgot_takes_no_other_organizations_along():
    world, intent = _world("persistent")
    world.deliver(intent, "turn")
    world.spoke.tick()
    (pending,) = world.spoke.pending_results.values()
    others = replace(pending, organization_id=OTHER)
    world.spoke.pending_results[OTHER, pending.delivery_id] = others
    world.spoke.agents.get_turn = lambda *args, **kwargs: None
    world.spoke._post_result(pending)
    assert world.spoke.pending_results == {(OTHER, pending.delivery_id): others}


# -- what the agent is given -----------------------------------------------------


@pytest.mark.parametrize("where", ["unit", "pod"])
@pytest.mark.parametrize("workload_class", CLASSES)
def test_nothing_is_sent_to_a_unit_or_pod_with_another_organizations_label(workload_class, where):
    world, intent = _world(workload_class)
    launch = world.deliver(intent, "launch", credentials={"secret_env": {}, "model": {
        "env": "MODEL_TOKEN", "token": "t",
        "expires_at": (world.hub.now + timedelta(minutes=15)).isoformat()}})
    world.spoke.tick()
    assert world.hub.settled[launch["delivery_id"]]["status"] == "accepted"
    (item,) = world.k8s.objects["pods" if where == "pod" else KINDS[workload_class]].values()
    item["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    world.agent.events = [{"seq": 1, "type": "e"}]
    before = _at_the_agent(world)
    world.hub.now += timedelta(minutes=14)
    abandon = world.deliver(intent, "abandon", lease_expires_at=None)
    world.spoke.tick()
    assert _at_the_agent(world) == before and world.agent.model_tokens == []
    assert world.hub.settled[abandon["delivery_id"]]["status"] == "rejected"
    del item["metadata"]["labels"][ORGANIZATION_LABEL]  # as for an order: nobody else's
    world.hub.now += timedelta(minutes=2)
    world.spoke.tick()
    assert len(world.agent.model_tokens) == 1


@pytest.mark.parametrize("kind", ["launch", "turn", "answer", "resume", "abandon", "discard"])
@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("where,label", [
    ("unit", ""), ("unit", "team-a"), ("unit", str(TENANT)), ("unit", OTHER.hex),
    ("pod", ""), ("pod", OTHER.hex)])
def test_a_delivery_for_a_mislabelled_unit_or_pod_is_answered_and_logged_once(
        kind, workload_class, where, label, caplog):
    world, intent = _world(workload_class)
    (name, unit), = world.k8s.objects[KINDS[workload_class]].items()
    if where == "pod":
        (unit,) = world.k8s.objects["pods"].values()
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = label
    for _ in range(3):
        delivery = world.deliver(intent, kind)
        world.spoke.tick()
        settled = world.hub.settled[delivery["delivery_id"]]
        assert (settled["status"], settled["detail"]) == (
            "rejected", "not forwarded: the workload does not carry its organization's label")
    assert _at_the_agent(world) == []
    said = (f"{NS}/{name} while its {unit.get('kind', 'pod')} has the label"
            f" {ORGANIZATION_LABEL} '{label}'")
    assert caplog.text.count(said) == caplog.text.count("nothing is sent to") == 1
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = TENANT.hex
    delivery = world.deliver(intent, kind)
    world.spoke.tick()
    assert world.hub.settled[delivery["delivery_id"]]["status"] == "accepted"
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = label  # and again
    world.deliver(intent, kind)
    world.spoke.tick()
    assert caplog.text.count(said) == 2


@pytest.mark.parametrize("kind", ["launch", "turn", "answer", "resume", "abandon", "discard"])
@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_delivery_for_a_mislabelled_unit_without_a_pod_is_answered_too(kind, workload_class):
    world, intent = _world(workload_class)
    (unit,) = world.k8s.objects[KINDS[workload_class]].values()
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    world.k8s.objects["pods"].clear()
    delivery = world.deliver(intent, kind)
    world.spoke.tick()
    settled = world.hub.settled[delivery["delivery_id"]]
    assert (settled["status"], settled["detail"]) == (
        "rejected", "not forwarded: the workload does not carry its organization's label")


@pytest.mark.parametrize("gone", ["unit", "work_pod", "pod"])
@pytest.mark.parametrize("kind", ["launch", "turn", "answer", "discard"])
@pytest.mark.parametrize("workload_class", CLASSES)
def test_what_is_gone_for_a_moment_has_no_wrong_label(workload_class, kind, gone, caplog):
    """The delivery waits for the next offer and is not rejected."""
    if (gone == "pod") != (kind == "discard") and gone != "unit":
        pytest.skip("not what this kind asks for")
    world, intent = _world(workload_class)
    look = getattr(world.spoke.driver, gone)
    setattr(world.spoke.driver, gone, lambda *args: None)
    delivery = world.deliver(intent, kind)
    world.spoke.tick()
    assert (world.hub.settled, _at_the_agent(world)) == ({}, [])
    assert "nothing is sent to" not in caplog.text
    setattr(world.spoke.driver, gone, look)
    world.hub.deliveries.append(delivery)
    world.spoke.tick()
    assert world.hub.settled[delivery["delivery_id"]]["status"] == "accepted"


@pytest.mark.parametrize("label", ["", OTHER.hex])
@pytest.mark.parametrize("where", ["statefulsets", "pods"])
@pytest.mark.parametrize("reads", ["a turn's record", "a run's events", "a model token"])
def test_nothing_is_asked_of_the_agent_of_a_mislabelled_unit_or_pod(reads, where, label, caplog):
    """What waits for it goes on when the label is right again."""
    world, intent = _world("persistent")
    if reads == "a model token":
        world.deliver(intent, "launch", credentials={"secret_env": {}, "model": {
            "env": "MODEL_TOKEN", "token": "t", "expires_at": world.hub.now.isoformat()}})
    else:
        world.deliver(intent, "turn" if reads == "a turn's record" else "launch")
    (unit,) = world.k8s.objects[where].values()
    refresh, world.spoke.refresh_model_tokens = world.spoke.refresh_model_tokens, lambda: None
    relay, world.spoke.relay = world.spoke.relay, lambda: None
    world.spoke.tick()
    if reads == "a model token":
        world.spoke.refresh_model_tokens = refresh
        world.spoke.runs.clear()
    else:
        world.spoke.relay = relay
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = label
    before = _at_the_agent(world)
    for _ in range(3):
        world.spoke.tick()
        world.hub.now += timedelta(minutes=2)
    assert _at_the_agent(world) == before and caplog.text.count("nothing is sent to") == 1
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = TENANT.hex
    world.spoke.tick()
    assert len(_at_the_agent(world)) > len(before)


@pytest.mark.parametrize("label", ["", OTHER.hex])
def test_another_organizations_statefulset_is_not_reported_as_ones_own(label, caplog):
    """A Job is known by its uid, a StatefulSet by its label."""
    world, _ = _world("persistent")
    (unit,) = world.k8s.objects["statefulsets"].values()
    (pod,) = world.k8s.objects["pods"].values()
    unit["metadata"].update(uid="another", labels={ORGANIZATION_LABEL: label})
    pod["metadata"]["uid"] = "another-pod"
    before = len(world.hub.reports)
    for phase in ("Pending", "Running"):
        pod["status"].update(phase=phase, conditions=[
            {"type": "Ready", "status": str(phase == "Running")}])
        world.spoke.tick()
        world.spoke.tick()
    assert len(world.hub.reports) == before and caplog.text.count("nothing is sent to") == 1
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = TENANT.hex
    pod["status"].update(phase="Pending", conditions=[])
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("pending", "another-pod")


# -- deliveries of one id --------------------------------------------------------


def _settles(world: World) -> list[tuple[str, str]]:
    return [(path.split("/")[1], body["status"]) for path, body in world.hub.settles]


def test_a_settle_that_waits_is_only_its_own_organizations():
    world, intent = _world("persistent")
    world.hub.fail["settle"] = 503
    delivery = world.deliver(intent, "turn")
    _tick(world)
    assert _settles(world) == [] and len(world.spoke.pending_settles) == 1
    retry, world.spoke.retry_settles = world.spoke.retry_settles, lambda: None  # not in this tick
    world.deliver(intent, "turn", organization_id=str(OTHER), delivery_id=delivery["delivery_id"])
    world.spoke.tick()
    assert _settles(world) == [(str(OTHER), "rejected")]
    world.hub.settled.clear()  # the fake hub knows a delivery by its id alone
    retry()
    assert _settles(world)[1:] == [(str(TENANT), "accepted")] and world.spoke.pending_settles == {}


def test_what_was_sent_once_is_only_its_own_organizations():
    world, intent = _world("persistent")
    delivery = world.deliver(intent, "abandon")
    world.spoke.tick()
    world.hub.settled.clear()
    world.deliver(intent, "abandon", organization_id=str(OTHER),
                  delivery_id=delivery["delivery_id"])
    world.spoke.tick()
    assert _settles(world) == [(str(TENANT), "accepted"), (str(OTHER), "rejected")]


@pytest.mark.parametrize("order", [1, -1])
def test_two_deliveries_of_one_id_are_both_handled_in_a_tick(order):
    world, intent = _world("persistent")
    delivery = world.deliver(intent, "turn")
    world.deliver(intent, "turn", organization_id=str(OTHER), delivery_id=delivery["delivery_id"])
    world.hub.deliveries = world.hub.deliveries[::order]
    settle = world.hub._settle

    def by_organization(*args):
        world.hub.settled.clear()
        return settle(*args)

    world.hub._settle = by_organization
    world.spoke.tick()
    assert sorted(_settles(world)) == sorted([(str(TENANT), "accepted"), (str(OTHER), "rejected")])
    assert list(world.spoke.pending_results) == [(TENANT, UUID(delivery["delivery_id"]))]


# -- orders ----------------------------------------------------------------------


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_an_order_does_not_touch_what_the_spoke_runs_for_another_organization(
        workload_class, desired, caplog):
    """Also when nothing in the cluster says so any more."""
    world, intent = _world(workload_class)
    kept = world.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    for store in world.k8s.objects.values():
        store.clear()
    before = len(world.timeline)
    world.hub.fail["claim"] = [503, 503]  # so that `watch` does not notice it first
    world.spoke.handle_intent(_claimed(world, intent, 2, desired))
    assert _reports(world, 2) == [("refused", None)] and _reason(world) == KEPT
    assert f"is for organization {OTHER.hex}, but this spoke runs or ends its" in caplog.text
    assert not [what for who, what in list(world.timeline)[before:] if who == "k8s"]
    assert world.spoke.workloads == {(TENANT, UUID(intent["intent_id"])): kept}


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_one_object_with_the_right_label_does_not_speak_for_one_without(workload_class, desired):
    """TENANT's unit lost its label, and OTHER's ConfigMap is there."""
    world, intent = _world(workload_class)
    (unit,) = world.k8s.objects[KINDS[workload_class]].values()
    (profile,) = world.k8s.objects["configmaps"].values()
    del unit["metadata"]["labels"][ORGANIZATION_LABEL]
    profile["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    world.k8s.objects["pods"].clear()
    before = len(world.timeline)
    world.spoke.handle_intent(_claimed(world, intent, 2, desired))
    assert _reports(world, 2) == [("refused", None)] and _reason(world) == KEPT
    assert not [what for who, what in list(world.timeline)[before:] if who == "k8s"]


@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_an_end_leaves_what_the_spoke_keeps_of_another_organizations(desired):
    """Each has the intent in a namespace of its own."""
    world, intent = _world()
    intent_id = UUID(intent["intent_id"])
    others = replace(world.spoke.workloads[TENANT, intent_id], organization_id=OTHER,
                     namespace="agents-elsewhere")
    world.spoke.workloads[OTHER, intent_id] = others
    world.spoke.handle_intent(_claimed(world, intent, 2, desired, organization=TENANT))
    assert ("refused", None) not in _reports(world, 2)
    assert world.spoke.workloads == {(OTHER, intent_id): others}


@pytest.mark.parametrize("other_class", CLASSES)
def test_a_refused_order_does_not_end_the_wait_for_a_job_whose_delete_failed(other_class):
    """The cluster deletes that Job later than the 30 seconds."""
    world, intent = _world()
    intent_id = UUID(intent["intent_id"])
    world.spoke.workloads[TENANT, intent_id].pod_seen = False
    world.k8s.objects["pods"].clear()
    world.k8s_fail.add("DELETE /apis/batch")
    _offer(world, intent, 2, STOPPED)
    world.k8s_fail.clear()
    going = dict(world.spoke.going)
    assert list(going.values()) == [(NS, "ephemeral", intent_id)]
    if other_class == "ephemeral":
        world.spoke.driver.look = lambda *args, look=world.spoke.driver.look, **kwargs: replace(
            look(*args, **kwargs), unit=None)
    world.spoke.handle_intent(replace(
        _claimed(world, intent, 1, STOPPED), workload_class=other_class))
    assert _reports(world, 1)[-1] == ("refused", None) and world.spoke.going == going


@pytest.mark.parametrize("workload_class,namespace,of", [
    ("persistent", NS, None), ("ephemeral", "agents-elsewhere", None), ("ephemeral", NS, uuid4())])
@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_an_order_says_nothing_about_a_job_that_it_did_not_look_for(
        workload_class, namespace, of, desired):
    world, intent = _world(workload_class)
    going = {"a job": (namespace, "ephemeral", of or UUID(intent["intent_id"]))}
    world.spoke.going.update(going)
    _offer(world, intent, 2, desired)
    assert _reports(world, 2) != [("refused", None)] and world.spoke.going == going


def test_two_jobs_of_one_intent_have_each_their_time():
    """Otherwise each would start the other one's anew, and none would end."""
    world, intent = _world()
    (own,) = world.spoke.workloads.values()
    own.pod_seen = False
    world.spoke.workloads[OTHER, own.intent_id] = replace(
        own, organization_id=OTHER, job_uid="another")
    for kind in ("jobs", "pods"):
        world.k8s.objects[kind].clear()
    world.spoke.tick()
    _later(world, _LATE_POD_SECONDS / 2)
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "running" and len(world.spoke.workloads) == 2
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert [phase for phase, _ in _reports(world, 1)[-2:]] == ["absent", "absent"]
    assert world.spoke.workloads == {}


@pytest.mark.parametrize("pod", ["is there", "may still come"])
def test_an_order_does_not_end_another_organizations_deletion(pod):
    world, intent = _world()
    if pod != "is there":
        world.spoke._pod_may_come(UUID(intent["intent_id"]), None)
        world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, DELETED)
    assert _reports(world, 2) == [("deleting", None)]
    _offer(world, intent, 3, NEXT, organization_id=str(OTHER))
    assert _reports(world, 3) == [("refused", None)]
    assert _reason(world) == (ANOTHERS if pod == "is there" else KEPT)
    assert world.k8s.objects["jobs"] == {}
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("deleted", None) and _acked(world)[-1] == (2, 1)
    assert world.spoke.deletions == {}


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
def test_an_empty_label_is_another_organizations(workload_class, desired):
    world, intent = _world(workload_class)
    (unit,) = world.k8s.objects[KINDS[workload_class]].values()
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = ""
    before = len(world.timeline)
    _offer(world, intent, 2, desired)
    assert _reports(world, 2) == [("refused", None)]
    assert not [what for who, what in list(world.timeline)[before:] if who == "k8s"]


def test_an_end_waits_only_for_the_runs_of_its_own_organization():
    world, intent = _world()
    world.deliver(intent, "launch")
    world.spoke.tick()
    before = _at_the_agent(world)
    assert world.spoke._drain_runs((OTHER, UUID(intent["intent_id"])))
    assert _at_the_agent(world) == before and len(world.spoke.runs) == 1


@pytest.mark.parametrize("pod", ["is there", "may still come"])
@pytest.mark.parametrize("restarted", [False, True])
def test_a_start_waits_for_a_stop_of_another_organization(pod, restarted):
    if pod != "is there" and restarted:
        pytest.skip("nothing says so any more")
    world, intent = _world()
    if pod != "is there":
        world.spoke._pod_may_come(UUID(intent["intent_id"]), None)
        world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, STOPPED)
    if restarted:
        _restart(world)
    _offer(world, intent, 2, NEXT, organization_id=str(OTHER))
    assert _reports(world, 2) == [("refused", None)]
    assert _reason(world) == (ANOTHERS if pod == "is there" else KEPT)
    assert world.k8s.objects["jobs"] == {}
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _reports(world, 2)[1:] == [("stopped", None)] and _acked(world)[-1] == (2, 2)
    _offer(world, intent, 3, NEXT, organization_id=str(OTHER))
    assert _acked(world)[-1] == (3, 1) and world.k8s.objects["jobs"] != {}


def test_an_organization_that_was_taken_off_does_not_end_what_another_one_runs_now():
    """Its own objects were there, and were deleted."""
    world, intent = _world("persistent")
    _serve(world, OTHER)
    _offer(world, intent, 2, DELETED)
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert _reports(world, 2)[-1] == ("deleted", None)
    _offer(world, intent, 3, NEXT, organization_id=str(OTHER))
    for store in world.k8s.objects.values():
        store.clear()
    _offer(world, intent, 4, DELETED)
    assert [(body["phase"], body.get("reason")) for _, body in world.hub.reports
            if body["generation"] == 4] == [("refused", KEPT)]


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_an_organization_ends_its_own_whatever_the_spoke_keeps_for_another(
        workload_class, desired):
    """TENANT's deletion is under way when OTHER's object has the name."""
    world, intent = _world(workload_class)
    _offer(world, intent, 2, DELETED)
    for store in world.k8s.objects.values():
        store.clear()
    aside, world.spoke.deletions = world.spoke.deletions, {}
    _offer(world, intent, 1, NEXT, organization_id=str(OTHER))
    world.spoke.deletions.update(aside)
    _offer(world, intent, 3, desired, organization_id=str(OTHER))
    assert ("refused", None) not in _reports(world, 3)
    for _ in range(2):
        world.spoke.tick()
        _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    left = world.k8s.objects[KINDS[workload_class]]
    if workload_class == "persistent" and desired is STOPPED:
        (unit,) = left.values()
        assert unit["spec"]["replicas"] == 0
        assert _reports(world, 2)[-1] == ("deleting", None)
    else:
        assert left == {} and _reports(world, 2)[-1] == ("deleted", None)


def test_a_restarted_spoke_keeps_one_intent_of_two_organizations_apart():
    """Each has it in a namespace of its own."""
    world, intent = _world("persistent")
    elsewhere = "agents-elsewhere"
    world.spoke.config = _config(namespaces={
        NS: {"classes": CLASSES, "organizations": [str(TENANT)]},
        elsewhere: {"classes": CLASSES, "organizations": [str(OTHER)]}})
    (own,) = world.spoke.driver.list_managed(NS)
    others = replace(own, namespace=elsewhere, annotations={
        **own.annotations, ORGANIZATION_ANNOTATION: str(OTHER)})
    world.spoke.driver.list_managed = {NS: [own], elsewhere: [others]}.__getitem__
    _restart(world)
    assert {key: tracked.namespace for key, tracked in world.spoke.workloads.items()} == {
        (TENANT, UUID(intent["intent_id"])): NS, (OTHER, UUID(intent["intent_id"])): elsewhere}
    delivery = world.deliver(intent, "turn")
    world.spoke.tick()
    assert world.hub.settled[delivery["delivery_id"]]["status"] == "accepted"
    _offer(world, intent, 2, STOPPED)
    assert _acked(world)[-1] == (2, 1) and ("refused", None) not in _reports(world, 2)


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
        kept.append(world.spoke.workloads[TENANT, UUID(intent["intent_id"])])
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


def _claimed(world: World, intent: dict, generation: int, desired: dict,
             organization: UUID = OTHER):
    world.hub.intents.append({**intent, "generation": generation, **desired,
                              "organization_id": str(organization)})
    world.hub.fail.clear()
    (claimed,) = world.spoke.hub.claim_intents(1, wait_seconds=0)
    return claimed
