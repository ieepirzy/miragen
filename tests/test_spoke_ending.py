"""Whose workload an order may touch. The labels in the cluster are looked at
for every one: an organization the namespace serves reaches nothing that
carries another one's label, and one that was taken off the list may still
stop and delete what carries its own."""

from __future__ import annotations

import logging
from uuid import UUID, uuid4

import pytest

from miragen.daemon.spawn.kubernetes_workloads import GENERATION_ANNOTATION, Found
from miragen.daemon.spoke.config import SpokeConfigInvalid
from miragen.daemon.spoke.loop import _LATE_POD_SECONDS, ORGANIZATION_LABEL, workload_name
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    DELETED,
    NEXT,
    STOPPED,
    _acked,
    _later,
    _offer,
    _reports,
    _restart,
)
from tests.test_spoke_pull_mode import OTHER, TENANT, World, _config

CLASSES = ["ephemeral", "persistent"]
NOTHING_THERE = ("this namespace does not serve the intent's organization, and nothing is"
                 " there under the workload's name to show whose it is")


ANOTHERS = "what is there under the workload's name carries another organization's label"


def _serve(world: World, *organizations: UUID) -> None:
    world.spoke.config = _config(namespaces={NS: {
        "classes": CLASSES, "organizations": [str(item) for item in organizations]}})


def _taken_off(workload_class: str) -> tuple[World, dict, str]:
    """An agent that runs, whose organization the namespace no longer serves.
    Its pod outlives its Job or StatefulSet."""
    world = World()
    world.k8s.pods_linger = True
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "running"
    _serve(world, OTHER)
    return world, intent, workload_name(UUID(intent["intent_id"]))


def _phases(world: World, generation: int) -> list[str]:
    return [phase for phase, _ in _reports(world, generation)]


def _untouched(world: World, name: str, before: int) -> bool:
    """Nothing but reads since: the spoke changed no object of it."""
    return not [what for who, what in list(world.timeline)[before:] if who == "k8s"] and any(
        name in store for store in world.k8s.objects.values())


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired,phase", [(STOPPED, "stopped"), (DELETED, "deleted")])
def test_what_belongs_to_an_organization_that_was_taken_off_is_ended(
        workload_class, desired, phase):
    world, intent, name = _taken_off(workload_class)
    _offer(world, intent, 2, desired)
    world.spoke.tick()
    assert phase not in _phases(world, 2)  # its pod is still there
    world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, desired, attempt=2)
    world.spoke.tick()
    assert _phases(world, 2)[-1] == phase and "refused" not in _phases(world, 2)
    assert _acked(world)[-1][0] == 2
    unit = world.k8s.objects["jobs" if workload_class == "ephemeral" else "statefulsets"]
    if (workload_class, phase) == ("persistent", "stopped"):
        assert unit[name]["spec"]["replicas"] == 0
    else:
        assert unit == {}
    volume = f"DELETE /api/v1/namespaces/{NS}/persistentvolumeclaims/state-{name}-0"
    assert (("k8s", volume) in world.timeline) == ((workload_class, phase) == (
        "persistent", "deleted"))


def test_a_stopped_workload_of_such_an_organization_is_deleted_too():
    """Nothing of it is left by then: what the cluster said before counts."""
    world, intent, _ = _taken_off("ephemeral")
    world.k8s.pods_linger = False
    _offer(world, intent, 2, STOPPED)
    assert _phases(world, 2) == ["stopped"]
    _offer(world, intent, 3, DELETED)
    world.spoke.tick()
    assert _phases(world, 3)[-1] == "deleted"


def test_after_a_restart_the_pod_alone_says_whose_it_is():
    world, intent, _ = _taken_off("ephemeral")
    _offer(world, intent, 2, STOPPED)
    _restart(world)
    assert world.k8s.objects["jobs"] == {} and world.k8s.objects["pods"]
    for attempt in (2, 3):
        _offer(world, intent, 2, STOPPED, attempt=attempt)
    assert "refused" not in _phases(world, 2)


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [STOPPED, DELETED])
@pytest.mark.parametrize("says", ["another organization", "nothing", "its pod nothing",
                                  "its pod another organization"])
def test_what_is_not_shown_to_be_its_own_is_not_ended(workload_class, desired, says):
    world, intent, name = _taken_off(workload_class)
    kind = "pods" if says.startswith("its pod") else (
        "jobs" if workload_class == "ephemeral" else "statefulsets")
    (thing,) = world.k8s.objects[kind].values()
    if says.endswith("another organization"):
        thing["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    else:
        del thing["metadata"]["labels"][ORGANIZATION_LABEL]
    before = len(world.timeline)
    _offer(world, intent, 2, desired)
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    assert world.hub.reports[-1][1]["reason"] == (
        "this namespace does not serve the intent's organization, and what is there"
        " under the workload's name lacks its label")


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [STOPPED, DELETED])
@pytest.mark.parametrize("phase", ["Running", "Succeeded"])
def test_every_pod_counts_also_one_that_has_ended(workload_class, desired, phase):
    world, intent, name = _taken_off(workload_class)
    world.k8s.add_pod(name, phase=phase, uid="another-pod")
    *_, thing = world.k8s.objects["pods"].values()
    thing["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    before = len(world.timeline)
    _offer(world, intent, 2, desired)
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)


def test_what_carried_another_label_is_not_remembered_as_its_own():
    """Neither when that one has gone."""
    world, intent, _ = _taken_off("persistent")
    (unit,) = world.k8s.objects["statefulsets"].values()
    unit["metadata"]["labels"][ORGANIZATION_LABEL] = OTHER.hex
    _offer(world, intent, 2, DELETED)
    for store in world.k8s.objects.values():
        store.clear()
    _offer(world, intent, 3, DELETED)
    assert _phases(world, 2) == _phases(world, 3) == ["refused"]
    assert NOTHING_THERE in [body.get("reason") for _, body in world.hub.reports]


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_an_organization_does_not_end_what_another_one_runs(workload_class, desired):
    world, intent, name = _taken_off(workload_class)
    before = len(world.timeline)
    _offer(world, intent, 2, desired, organization_id=str(uuid4()))
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    # Nor once the cluster has said whose it is, and nothing of it is left.
    world.k8s.pods_linger = False
    _offer(world, intent, 3, DELETED)
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert _phases(world, 3)[-1] == "deleted"
    _offer(world, intent, 4, desired, organization_id=str(uuid4()))
    assert _phases(world, 4) == ["refused"]


@pytest.mark.parametrize("desired", [STOPPED, DELETED])
def test_nothing_there_under_that_name_is_refused(desired):
    world = World()
    world.offer(organization_id=str(OTHER), **desired)
    world.spoke.tick()
    assert _phases(world, 1) == ["refused"]
    assert world.hub.reports[-1][1]["reason"] == NOTHING_THERE


def test_an_end_that_a_restarted_spoke_refuses_says_why():
    """It forgot whose the workload was, and nothing is left to show it."""
    world, intent, _ = _taken_off("ephemeral")
    _offer(world, intent, 2, STOPPED)
    _restart(world)
    world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, STOPPED, attempt=2)
    assert _phases(world, 2) == ["refused"]
    assert world.hub.reports[-1][1]["reason"] == NOTHING_THERE


@pytest.mark.parametrize("changes", [{"namespace": "kube-system"}, {"workload_class": "builder"}])
def test_the_cluster_is_not_asked_about_another_namespace_or_class(changes):
    world, intent, name = _taken_off("persistent")
    before, asked = len(world.timeline), []
    world.spoke.driver.look = lambda *args, **kwargs: asked.append(args)
    _offer(world, intent, 2, STOPPED, **changes)
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    assert asked == []


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("fails", ["unit", "pods", "profile"])
@pytest.mark.parametrize("desired,phase", [(STOPPED, "stopped"), (DELETED, "deleted")])
@pytest.mark.parametrize("served", [False, True])
def test_a_cluster_that_does_not_answer_is_not_a_refusal(
        workload_class, fails, desired, phase, served):
    """A refusal is acknowledged, so the hub would never offer the end again."""
    world, intent, name = _taken_off(workload_class)
    if served:
        _serve(world, TENANT)
    kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
    before = len(world.timeline)
    world.k8s_fail.add({"unit": f"/{kind}", "pods": "/pods", "profile": "/configmaps"}[fails])
    _offer(world, intent, 2, desired)
    assert _phases(world, 2) == ["apply_failed"] and _acked(world) == [(1, 1)]
    assert "failed: 500" in world.hub.reports[-1][1]["reason"]
    assert _untouched(world, name, before)
    world.k8s_fail.clear()
    _offer(world, intent, 2, desired, attempt=2)
    world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, desired, attempt=3)
    world.spoke.tick()
    assert _phases(world, 2)[-1] == phase


def test_such_an_organization_starts_nothing():
    world, intent, name = _taken_off("ephemeral")
    before = len(world.timeline)
    _offer(world, intent, 2, {"desired_state": "running", "instance_count": 1})
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)


@pytest.mark.parametrize("key", [ORGANIZATION_LABEL, "miragen.io/product", "miragen.io/other"])
def test_the_hub_cannot_be_let_write_the_spokes_own_labels(key):
    """They say whose a workload is."""
    with pytest.raises(SpokeConfigInvalid, match=f"'{key}' is the spoke's own label"):
        _config(network_label_keys=[key])


# -- an organization the namespace serves ----------------------------------------


def _objects(world: World, workload_class: str, where: str) -> dict:
    return world.k8s.objects[{"its pod": "pods", "its profile": "configmaps"}.get(
        where, "jobs" if workload_class == "ephemeral" else "statefulsets")]


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired", [NEXT, STOPPED, DELETED])
@pytest.mark.parametrize("owner_is_served", [True, False])
def test_an_order_for_a_served_organization_leaves_anothers_workload_alone(
        workload_class, desired, owner_is_served):
    world, intent, name = _taken_off(workload_class)
    if owner_is_served:
        _serve(world, OTHER, TENANT)
    before = len(world.timeline)
    _offer(world, intent, 2, desired, organization_id=str(OTHER))
    world.spoke.tick()
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    assert world.hub.reports[-1][1]["reason"] == ANOTHERS


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired,where", [(NEXT, "its profile"), (STOPPED, "its profile"),
                                           (DELETED, "its profile"), (STOPPED, "its pod"),
                                           (DELETED, "its pod")])
def test_one_object_with_anothers_label_is_enough(workload_class, desired, where):
    """The others are gone already, or carry no label."""
    world, intent, name = _taken_off(workload_class)
    for kind, store in world.k8s.objects.items():
        if store is not _objects(world, workload_class, where):
            store.clear()
    world.spoke.workloads.clear()  # else it tidies up what is left of this one
    before = len(world.timeline)
    _offer(world, intent, 2, desired, organization_id=str(OTHER))
    assert _phases(world, 2) == ["refused"]
    assert not [what for who, what in list(world.timeline)[before:] if who == "k8s"]


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("desired,phase", [(NEXT, "pending"), (STOPPED, "stopped"),
                                           (DELETED, "deleted")])
def test_what_carries_no_label_is_a_served_organizations_to_touch(workload_class, desired, phase):
    world = World()
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    for store in world.k8s.objects.values():
        for thing in store.values():
            thing["metadata"].get("labels", {}).pop(ORGANIZATION_LABEL, None)
    for attempt in (1, 2, 3):
        _offer(world, intent, 2, desired, attempt=attempt)
        world.spoke.tick()
        if desired is not NEXT:
            world.k8s.objects["pods"].clear()
    assert _acked(world)[-1][0] == 2 and "refused" not in _phases(world, 2)
    assert phase in _phases(world, 2) or desired is NEXT


@pytest.mark.parametrize("gone", [(), ("statefulsets",), ("configmaps",)])
def test_a_start_asks_for_the_pods_only_when_nothing_else_is_there(gone):
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    for kind in gone:
        world.k8s.objects[kind].clear()
    world.k8s_fail.add("/pods")
    _offer(world, intent, 2, NEXT)
    (unit,) = world.k8s.objects["statefulsets"].values()
    assert unit["metadata"]["annotations"][GENERATION_ANNOTATION] == "2"


@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_start_that_cannot_look_first_changes_nothing(workload_class):
    world = World()
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    before = len(world.timeline)
    world.k8s_fail.add("GET /api/v1/namespaces/" + NS + "/configmaps")
    _offer(world, intent, 2, NEXT)
    assert _phases(world, 2) == ["apply_failed"] and _acked(world) == [(1, 1)]
    assert _untouched(world, workload_name(UUID(intent["intent_id"])), before)


def test_the_log_names_the_object_and_the_hub_does_not_hear_of_it(caplog):
    world, intent, name = _taken_off("persistent")
    with caplog.at_level(logging.WARNING):
        _offer(world, intent, 2, STOPPED, organization_id=str(OTHER))
    assert f"statefulsets/{name} ({TENANT.hex})" in caplog.text
    assert TENANT.hex not in str(world.hub.reports[-1]) and name not in (
        world.hub.reports[-1][1]["reason"])


# -- an organization that was taken off ------------------------------------------


def test_what_was_shown_in_one_namespace_does_not_count_in_another():
    world, intent, name = _taken_off("ephemeral")
    world.spoke.config = _config(namespaces={space: {
        "classes": CLASSES, "organizations": [str(OTHER)]} for space in (NS, "agents-other")})
    look = world.spoke.driver.look
    world.spoke.driver.look = lambda namespace, *args, **kwargs: (
        look(namespace, *args, **kwargs) if namespace == NS else Found("jobs", name))
    world.k8s.pods_linger = False
    _offer(world, intent, 2, STOPPED)
    assert _phases(world, 2) == ["stopped"]
    _offer(world, intent, 3, STOPPED, namespace="agents-other")
    assert _phases(world, 3) == ["refused"]
    assert world.hub.reports[-1][1]["reason"] == NOTHING_THERE


def test_what_was_shown_of_one_workload_does_not_count_for_another():
    world, intent, _ = _taken_off("ephemeral")
    world.k8s.pods_linger = False
    _offer(world, intent, 2, STOPPED)
    assert _phases(world, 2) == ["stopped"]
    world.offer(**STOPPED)
    world.spoke.tick()
    assert world.hub.reports[-1][1]["reason"] == NOTHING_THERE


@pytest.mark.parametrize("workload_class", CLASSES)
def test_an_order_for_another_organization_does_not_join_a_deletion(workload_class):
    world, intent, _ = _taken_off(workload_class)
    _offer(world, intent, 2, DELETED)
    assert _phases(world, 2) == ["deleting"]
    _offer(world, intent, 3, DELETED, organization_id=str(OTHER))
    assert _phases(world, 3) == ["refused"]
    assert world.hub.reports[-1][1]["reason"] == ANOTHERS


@pytest.mark.parametrize("cause", ["the volume was not deleted", "a person deleted the unit"])
def test_a_deletion_that_was_half_done_is_finished_after_a_restart(cause):
    """The profile is deleted last, so it still says whose the rest is."""
    world, intent, name = _taken_off("persistent")
    volumes = world.k8s.objects["persistentvolumeclaims"]
    volumes[f"state-{name}-0"] = {"metadata": {"name": f"state-{name}-0", "uid": "volume-1"}}
    if cause == "the volume was not deleted":
        world.k8s_fail.add("DELETE /api/v1/namespaces/" + NS + "/persistentvolumeclaims")
        _offer(world, intent, 2, DELETED)
        world.k8s_fail.clear()
    else:
        world.k8s.objects["statefulsets"].clear()
    world.k8s.objects["pods"].clear()
    assert world.k8s.objects["statefulsets"] == {} and volumes
    _restart(world)
    _offer(world, intent, 2, DELETED, attempt=2)
    world.spoke.tick()
    assert _phases(world, 2)[-1] == "deleted" and _acked(world)[-1] == (2, 2)
    assert volumes == {} and world.k8s.objects["configmaps"] == {}


def test_a_stop_only_scales_down():
    """What the hub sends for an organization that is not served is not written."""
    world, intent, name = _taken_off("persistent")
    (profile,) = world.k8s.objects["configmaps"].values()
    unit = world.k8s.objects["statefulsets"][name]
    unit["metadata"]["annotations"]["example.com/note"] = "kept"
    was = (dict(profile["data"]), str(unit["spec"]["template"]))
    before = len(world.timeline)
    _offer(world, intent, 2, STOPPED, profile_yaml="name: changed\n")
    (profile,) = world.k8s.objects["configmaps"].values()
    unit = world.k8s.objects["statefulsets"][name]
    assert (dict(profile["data"]), str(unit["spec"]["template"])) == was
    assert unit["spec"]["replicas"] == 0
    assert unit["metadata"]["annotations"]["example.com/note"] == "kept"
    writes = [what for who, what in list(world.timeline)[before:] if who == "k8s"]
    assert writes == [f"PATCH /apis/apps/v1/namespaces/{NS}/statefulsets/{name}"]


def test_a_stop_after_the_delete_makes_nothing():
    world, intent, _ = _taken_off("persistent")
    world.k8s.pods_linger = False
    _offer(world, intent, 2, DELETED)
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert _phases(world, 2)[-1] == "deleted"
    _offer(world, intent, 3, STOPPED)
    assert world.k8s.objects["statefulsets"] == world.k8s.objects["configmaps"] == {}
    assert "refused" not in _phases(world, 3)


@pytest.mark.parametrize("workload_class", CLASSES)
def test_what_another_organization_made_during_the_deletion_stays(workload_class):
    world, intent, name = _taken_off(workload_class)
    _offer(world, intent, 2, DELETED)
    units = _objects(world, workload_class, "the unit")
    assert name not in units
    world.k8s.objects["pods"].clear()
    units[name] = {"metadata": {"name": name, "uid": "new", "labels": {
        ORGANIZATION_LABEL: OTHER.hex}}, "spec": {"replicas": 1, "template": {"spec": {
            "containers": [{}]}}}}
    world.spoke.tick()
    world.spoke.tick()
    _offer(world, intent, 2, DELETED, attempt=2)
    assert name in units and "deleted" not in _phases(world, 2)
    assert "lacks its label" in world.hub.reports[-1][1]["reason"]


@pytest.mark.parametrize("desired,served", [(NEXT, True), (STOPPED, True), (STOPPED, False)])
def test_an_agent_that_took_its_place_after_the_look_is_not_changed(desired, served):
    world, intent, name = _taken_off("persistent")
    if served:
        _serve(world, TENANT)
    look = world.spoke.driver.look

    def then_replaced(*args, **kwargs):
        found = look(*args, **kwargs)
        for kind in ("statefulsets", "configmaps"):
            (thing,) = world.k8s.objects[kind].values()
            thing["metadata"].update(uid="new", labels={ORGANIZATION_LABEL: OTHER.hex})
        was.append(str((world.k8s.objects["statefulsets"], world.k8s.objects["configmaps"])))
        return found

    was: list[str] = []
    world.spoke.driver.look = then_replaced
    _offer(world, intent, 2, desired, profile_yaml="name: changed\n")
    assert _phases(world, 2) == ["apply_failed"] and _acked(world)[-1][0] == 1
    assert [str((world.k8s.objects["statefulsets"], world.k8s.objects["configmaps"]))] == was


@pytest.mark.parametrize("workload_class,desired", [
    ("ephemeral", STOPPED), ("ephemeral", DELETED), ("persistent", DELETED)])
def test_what_took_its_place_between_the_look_and_the_delete_stays(workload_class, desired):
    world, intent, name = _taken_off(workload_class)
    units, look = _objects(world, workload_class, "the unit"), world.spoke.driver.look
    looks = [1, 2] if desired is DELETED else [1]  # a deletion looks for itself, too

    def then_replaced(*args, **kwargs):
        found = look(*args, **kwargs)
        looks.pop()
        if not looks:
            units[name]["metadata"].update(uid="new", labels={ORGANIZATION_LABEL: OTHER.hex})
        return found

    world.spoke.driver.look = then_replaced
    _offer(world, intent, 2, desired)
    assert units[name]["metadata"]["uid"] == "new" and world.k8s.objects["configmaps"]
    assert "409" in world.hub.reports[-1][1]["reason"]
    world.spoke.driver.look = look
    _offer(world, intent, 2, desired, attempt=2)
    assert units[name]["metadata"]["uid"] == "new"
    assert not {"stopped", "deleted"} & set(_phases(world, 2))


# -- the operator's file ---------------------------------------------------------


@pytest.mark.parametrize("body", [{}, {"organizations": None}, {"organizations": str(TENANT)}])
def test_a_namespace_must_say_whom_it_serves(body):
    with pytest.raises(SpokeConfigInvalid, match="organizations must be a list"):
        _config(namespaces={NS: {"classes": CLASSES, **body}})


def test_the_last_organization_can_be_taken_off_and_its_agent_ended(caplog):
    world, intent, name = _taken_off("persistent")
    _serve(world)
    with caplog.at_level(logging.WARNING):
        world.spoke.recover()
    assert f"{NS} serves no organization any more" in caplog.text
    assert f"{name} ({TENANT})" in caplog.text
    _offer(world, intent, 2, NEXT)
    assert _phases(world, 2) == ["refused"]
    _offer(world, intent, 3, DELETED)
    world.k8s.objects["pods"].clear()
    _later(world, _LATE_POD_SECONDS)
    world.spoke.tick()
    assert _phases(world, 3)[-1] == "deleted"


def test_a_start_says_nothing_of_the_organizations_when_all_are_served(caplog):
    world = World()
    world.running(workload_class="persistent")
    with caplog.at_level(logging.WARNING):
        _restart(world)
    assert "no longer serves" not in caplog.text and "any more" not in caplog.text
