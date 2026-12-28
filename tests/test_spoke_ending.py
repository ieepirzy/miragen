"""Who may stop or delete a workload: an organization the namespace serves,
and one that was taken off the list, for what is its own in the cluster.
Nobody may end another tenant's workload."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from miragen.daemon.spoke.loop import ORGANIZATION_LABEL, workload_name
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import DELETED, STOPPED, _acked, _offer, _reports, _restart
from tests.test_spoke_pull_mode import OTHER, TENANT, World, _config

CLASSES = ["ephemeral", "persistent"]
NOTHING_THERE = ("this namespace does not serve the intent's organization, and nothing is"
                 " there under the workload's name to show whose it is")


def _taken_off(workload_class: str) -> tuple[World, dict, str]:
    """An agent that runs, whose organization the namespace no longer serves.
    Its pod outlives its Job or StatefulSet."""
    world = World()
    world.k8s.pods_linger = True
    intent = world.running(workload_class=workload_class)
    world.spoke.tick()
    assert _reports(world, 1)[-1][0] == "running"
    world.spoke.config = _config(namespaces={NS: {"classes": CLASSES,
                                                  "organizations": [str(OTHER)]}})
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
def test_an_organization_does_not_end_what_another_one_runs(workload_class, desired):
    world, intent, name = _taken_off(workload_class)
    before = len(world.timeline)
    _offer(world, intent, 2, desired, organization_id=str(uuid4()))
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    # Nor once the cluster has said whose it is, and nothing of it is left.
    world.k8s.pods_linger = False
    _offer(world, intent, 3, DELETED)
    world.k8s.objects["pods"].clear()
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
    world.spoke.driver.labels_of = lambda *args: asked.append(args)
    _offer(world, intent, 2, STOPPED, **changes)
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)
    assert asked == []


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("fails", ["unit", "pods"])
def test_a_cluster_that_does_not_answer_is_not_a_refusal(workload_class, fails):
    """A refusal is acknowledged, so the hub would never offer the end again."""
    world, intent, name = _taken_off(workload_class)
    kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
    before = len(world.timeline)
    world.k8s_fail.add("/pods" if fails == "pods" else f"/{kind}")
    _offer(world, intent, 2, STOPPED)
    assert "refused" not in _phases(world, 2) and _acked(world) == [(1, 1)]
    assert _untouched(world, name, before)
    world.k8s_fail.clear()
    _offer(world, intent, 2, STOPPED, attempt=2)
    world.k8s.objects["pods"].clear()
    _offer(world, intent, 2, STOPPED, attempt=3)
    world.spoke.tick()
    assert _phases(world, 2)[-1] == "stopped"


def test_such_an_organization_starts_nothing():
    world, intent, name = _taken_off("ephemeral")
    before = len(world.timeline)
    _offer(world, intent, 2, {"desired_state": "running", "instance_count": 1})
    assert _phases(world, 2) == ["refused"] and _untouched(world, name, before)


def test_the_hubs_labels_do_not_say_whose_a_workload_is():
    world = World(network_label_keys=[ORGANIZATION_LABEL])
    intent = world.offer(network_labels={ORGANIZATION_LABEL: OTHER.hex})
    world.spoke.tick()
    job = world.k8s.objects["jobs"][workload_name(UUID(intent["intent_id"]))]
    for item in (job, job["spec"]["template"]):
        assert item["metadata"]["labels"][ORGANIZATION_LABEL] == TENANT.hex
