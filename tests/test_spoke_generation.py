"""Work goes only to a pod of the generation it is meant for. A StatefulSet's
old pod runs on after a new generation is applied, for as long as it takes to
shut down, and the hub may offer work before the spoke has the generation."""

from __future__ import annotations

import json

import httpx
import pytest

from miragen.daemon.spoke.agents import AgentClient
from miragen.daemon.spoke.hub import ClaimedDelivery
from miragen.daemon.spoke.loop import Spoke
from miragen.edf import resolve_edf
from tests.spoke_fakes import offered_delivery
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_earlier_pod import (
    _hosts,
    _name,
    _new_pod,
    _offer,
    _pod_goes,
    _restart,
)
from tests.test_spoke_pull_mode import TENANT, World, _config

NEXT = {"desired_state": "running", "instance_count": 1}
OLD, NEW = "10.0.0.7", "10.0.0.8"
OFFERED_AGAIN = ["launch", "turn", "answer"]
WORK = [*OFFERED_AGAIN, "resume"]


def _profile(model: str) -> str:
    return f"name: analyst\nspec:\n  model: {model}\n"


def _environment(model: str) -> dict:
    edf = {"apiVersion": "mirarun.io/v1alpha1", "kind": "Environment",
           "metadata": {"name": "analyst"},
           "spec": {"executor": {"kind": "model", "model": model},
                    "workspace": {"repositories": []}, "tools": {"preset": "mirarun-default"}}}
    return {"edf": edf, "resolved_sha256": resolve_edf(edf).sha256}


def _world(workload_class: str = "persistent", **config) -> tuple[World, dict, list[str]]:
    """An agent of generation 1 that runs, and the addresses it is called at."""
    world = World(**config)
    intent = world.running(workload_class=workload_class, deadline_at=None,
                           profile_yaml=_profile("claude-code:sonnet"))
    world.spoke.tick()
    return world, intent, _hosts(world)


def _sent(world: World) -> list[str]:
    """The kinds of work agents got, in order."""
    return [kind for kind, _ in world.agent.forwarded]


def _again(world: World, delivery: dict, **changes) -> None:
    """The lease ended: the hub offers it again, as it was."""
    world.hub.deliveries.append({**delivery, "attempt": delivery["attempt"] + 1, **changes})
    world.spoke.tick()


def _settled(world: World, delivery: dict) -> str | None:
    body = world.hub.settled.get(delivery["delivery_id"])
    return body["status"] if body else None


def _replaced(world: World, intent: dict) -> None:
    _pod_goes(world, intent)
    _new_pod(world, intent, ip=NEW)


def _waited_then_went_to_the_new_pod(world: World, intent: dict, delivery: dict,
                                     hosts: list[str], **changes) -> None:
    """Nothing lost and nothing doubled: untouched until the new pod runs,
    then sent there once."""
    assert (_sent(world), _settled(world, delivery)) == ([], None)
    _replaced(world, intent)
    hosts.clear()
    _again(world, delivery, **changes)
    assert _sent(world) == ["turn"]
    assert set(hosts) == {NEW}
    assert _settled(world, delivery) == "accepted"


# A hub from before `generation` in a delivery sends none.
@pytest.mark.parametrize("named", [{"generation": 2}, {}])
@pytest.mark.parametrize("kind", OFFERED_AGAIN)
def test_work_waits_for_the_new_pod_while_the_old_one_runs(kind, named):
    world, intent, hosts = _world()
    _offer(world, intent, 2, NEXT)
    delivery = world.deliver(intent, kind, **named)
    world.spoke.tick()
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)


@pytest.mark.parametrize("named", [{"generation": 2}, {}])
def test_a_resume_for_the_new_pod_is_rejected_unsent_while_the_old_one_runs(named):
    """It may be sent only once, so it cannot wait: the hub is told that
    nothing was sent, and it stays that way."""
    world, intent, _ = _world()
    _offer(world, intent, 2, NEXT)
    delivery = world.deliver(intent, "resume", **named)
    world.spoke.tick()
    assert (_sent(world), _settled(world, delivery)) == ([], "rejected")
    _replaced(world, intent)
    world.spoke.tick()
    assert _sent(world) == []


@pytest.mark.parametrize("kind", WORK)
def test_a_change_and_its_work_that_arrive_during_the_claims_wait(kind):
    """The spoke asked for generations before the change and for deliveries
    after it, so pod, StatefulSet and ConfigMap all agree on the old one."""
    world, intent, hosts = _world()
    delivery = offered_delivery(intent, kind=kind, generation=2)

    def change() -> None:
        world.hub.intents.append({**intent, "generation": 2, "attempt": 1})
        world.hub.deliveries.append(delivery)

    world.hub.while_waiting = change
    world.hub.waits.clear()
    world.spoke.tick()
    assert ("deliveries/claim", 25) in world.hub.waits
    if kind == "resume":
        assert (_sent(world), _settled(world, delivery)) == ([], "rejected")
        return
    assert (_sent(world), _settled(world, delivery)) == ([], None)
    world.spoke.tick()  # now it gets the generation
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)


@pytest.mark.parametrize("kind", OFFERED_AGAIN)
def test_a_profile_written_for_a_generation_that_was_not_applied(kind):
    """The ConfigMap is written first. When the StatefulSet then cannot be
    changed, the new profile is not the one that the old pod runs."""
    world, intent, hosts = _world(namespaces=_namespaces(edf={"presets": ["mirarun-default"]}))
    changed = {"profile_yaml": _profile("claude-code:opus")}
    world.k8s_fail.add(f"PATCH /apis/apps/v1/namespaces/{NS}/statefulsets/")
    _offer(world, intent, 2, NEXT, **changed)
    world.k8s_fail.clear()
    assert "opus" in world.spoke.driver.profile_yaml(NS, _name(intent))
    delivery = world.deliver(intent, kind)
    if kind == "launch":
        delivery["payload"]["environment"] = _environment("claude-code:opus")
    world.spoke.tick()
    assert (_sent(world), _settled(world, delivery)) == ([], None)
    _offer(world, intent, 2, NEXT, attempt=2, **changed)
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)


@pytest.mark.parametrize("kind", WORK)
def test_work_for_a_generation_the_spoke_refused_does_not_go_to_the_old_one(kind):
    world, intent, hosts = _world()
    _offer(world, intent, 2, NEXT, network_labels={"access.example/other": "granted"})
    assert world.hub.reports[-1][1]["phase"] == "refused"
    delivery = world.deliver(intent, kind, generation=2)
    world.spoke.tick()
    if kind == "resume":
        assert (_sent(world), _settled(world, delivery)) == ([], "rejected")
        return
    assert (_sent(world), _settled(world, delivery)) == ([], None)
    _offer(world, intent, 3, NEXT)
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts, generation=3)


def _namespaces(**changes) -> dict:
    return {NS: {"classes": ["persistent"], "organizations": [str(TENANT)], **changes}}


def test_a_launch_checked_against_the_new_model_does_not_run_on_the_old_one():
    world, intent, hosts = _world(namespaces=_namespaces(edf={"presets": ["mirarun-default"]}))
    _offer(world, intent, 2, NEXT, profile_yaml=_profile("claude-code:opus"))
    delivery = world.deliver(intent, "launch")
    environment = delivery["payload"]["environment"] = _environment("claude-code:opus")
    world.spoke.tick()
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)
    assert world.hub.settled[delivery["delivery_id"]]["result"]["snapshot_sha256"] == \
        environment["resolved_sha256"]


def test_an_old_pod_outside_the_required_runtime_class_gets_no_work():
    world, intent, hosts = _world()
    classes = {"persistent": {"image": next(iter(world.spoke.config.images)),
                              "service_account_name": "agent-sandbox", "storage_size": "10Gi",
                              "runtime_class_name": "gvisor"}}
    world.spoke.config = _config(classes=classes, namespaces=_namespaces(runtime_class="gvisor"))
    _restart(world)
    _offer(world, intent, 2, NEXT)
    delivery = world.deliver(intent, "turn")
    world.spoke.tick()
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)


@pytest.mark.parametrize("workload_class", ["persistent", "ephemeral"])
@pytest.mark.parametrize("kind", WORK)
def test_work_for_the_generation_that_runs_is_sent_once(kind, workload_class):
    world, intent, _ = _world(workload_class)
    delivery = world.deliver(intent, kind, generation=1)
    world.spoke.tick()
    world.spoke.tick()
    assert _sent(world) == ["resume" if kind == "resume" else "turn"]
    assert _settled(world, delivery) == "accepted"


@pytest.mark.parametrize("kind", OFFERED_AGAIN)
def test_an_ephemeral_agent_gets_no_work_for_a_later_generation(kind):
    world, intent, hosts = _world("ephemeral")
    delivery = world.deliver(intent, kind, generation=2)
    world.spoke.tick()
    assert (_sent(world), _settled(world, delivery)) == ([], None)
    _offer(world, intent, 2, NEXT)
    _new_pod(world, intent, ip=NEW)
    hosts.clear()
    _again(world, delivery)
    assert (_sent(world), _settled(world, delivery)) == (["turn"], "accepted")
    assert set(hosts) == {NEW}


@pytest.mark.parametrize("kind", WORK)
def test_a_pod_that_is_being_deleted_gets_no_work(kind):
    """The same generation, but its node is drained."""
    world, intent, _ = _world()
    pod = world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]
    pod["metadata"]["deletionTimestamp"] = "2026-10-23T10:00:00Z"
    delivery = world.deliver(intent, kind, generation=1)
    world.spoke.tick()
    assert _sent(world) == []
    assert _settled(world, delivery) == ("rejected" if kind == "resume" else None)


@pytest.mark.parametrize("kind", OFFERED_AGAIN)
def test_an_answer_lost_before_the_change_does_not_start_the_work_twice(kind):
    """The old pod took it, the spoke never heard so, and the new pod is
    offered it: under the same key, which it knows from the agent's volume."""
    world, intent, _ = _world()
    taken: list[str] = []

    def loses_the_answer(request: httpx.Request) -> httpx.Response:
        response = world.agent.handler(request)
        if request.url.path.endswith("/turns") and not taken:
            taken.append(json.loads(request.content)["idempotency_key"])
            raise httpx.ReadTimeout("injected", request=request)
        return response

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(loses_the_answer))
    delivery = world.deliver(intent, kind, generation=1)
    world.spoke.tick()
    assert (taken, _settled(world, delivery)) == ([delivery["idempotency_key"]], None)
    _offer(world, intent, 2, NEXT)
    _again(world, delivery, generation=2)
    assert len(world.agent.forwarded) == 1  # the old pod is not asked again
    _replaced(world, intent)
    _again(world, delivery, attempt=3, generation=2)
    assert _settled(world, delivery) == "accepted"
    assert world.agent.turns == {delivery["idempotency_key"]: "turn-1"}


def test_a_resume_kept_for_a_later_tick_does_not_outlive_its_generation():
    """It had no time left in its tick. The next one brings a new generation,
    whose StatefulSet no longer agrees with what the delivery names."""
    world, intent, _ = _world()
    offered = offered_delivery(intent, kind="resume", generation=1)
    world.hub.claimed[offered["delivery_id"]] = offered
    delivery = ClaimedDelivery.from_json(offered)
    world.spoke.waiting[delivery.organization_id, delivery.delivery_id] = delivery
    _offer(world, intent, 2, NEXT)
    assert (_sent(world), _settled(world, offered)) == ([], "rejected")


@pytest.mark.parametrize("kind", ["abandon", "discard"])
def test_what_ends_work_still_reaches_the_old_pod(kind):
    world, intent, hosts = _world()
    _offer(world, intent, 2, NEXT)
    delivery = world.deliver(intent, kind, generation=2)
    world.spoke.tick()
    assert (_sent(world), _settled(world, delivery)) == ([kind], "accepted")
    assert set(hosts) == {OLD}


def test_the_end_of_what_the_old_pod_ran_is_still_relayed():
    world, intent, hosts = _world()
    launch = world.deliver(intent, "launch", generation=1)
    turn = world.deliver(intent, "turn", generation=1)
    world.spoke.tick()
    _offer(world, intent, 2, NEXT)
    hosts.clear()
    world.agent.events = [{"seq": 1, "type": "turn.completed"}]
    world.agent.status = "succeeded"
    for turn_id in world.agent.turn_status:
        world.agent.turn_status[turn_id] = "succeeded"
    world.spoke.tick()
    assert set(hosts) == {OLD}
    assert world.hub.cursors[launch["run_intent_id"]] == 1
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert turn["delivery_id"] in world.hub.turn_results


def _reports(world: World, generation: int) -> list[tuple]:
    return [(body["phase"], body.get("reason"), body.get("pod_uid"))
            for _, body in world.hub.reports if body["generation"] == generation]


def test_a_generation_is_running_only_when_its_own_pod_is():
    world, intent, _ = _world()
    assert _reports(world, 1)[-1] == ("running", None, "pod-uid-1")
    _offer(world, intent, 2, NEXT)
    world.k8s.objects["statefulsets"][_name(intent)].setdefault("status", {})["readyReplicas"] = 1
    world.spoke.tick()
    waits = ("pending", f"waiting for pod {_name(intent)}-pod-uid-1 to go", None)
    assert _reports(world, 2) == [waits]
    _pod_goes(world, intent)
    _new_pod(world, intent, ip=NEW, phase="Pending", state={})
    world.spoke.tick()
    assert _reports(world, 2) == [waits]
    _pod_goes(world, intent, "new")
    _new_pod(world, intent, ip=NEW)
    world.spoke.tick()
    assert _reports(world, 2) == [waits, ("running", None, "new")]
    _offer(world, intent, 2, NEXT, attempt=2)  # its acknowledgement was lost
    assert _reports(world, 2)[-1] == ("running", None, "new")


def test_a_pod_that_is_being_deleted_is_not_the_one_that_runs():
    world, intent, _ = _world()
    pod = world.k8s.objects["pods"][f"{_name(intent)}-pod-uid-1"]
    pod["metadata"]["deletionTimestamp"] = "2026-10-23T10:00:00Z"
    world.spoke.tick()
    assert _reports(world, 1)[-1] == (
        "pending", f"waiting for pod {_name(intent)}-pod-uid-1 to go", None)
    _replaced(world, intent)
    world.spoke.tick()
    assert _reports(world, 1)[-1] == ("running", None, "new")


def test_a_restarted_spoke_tells_the_old_pod_from_the_new():
    world, intent, hosts = _world()
    _offer(world, intent, 2, NEXT)
    _restart(world)
    assert isinstance(world.spoke, Spoke)
    delivery = world.deliver(intent, "turn", generation=2)
    world.spoke.tick()
    assert _reports(world, 2)[-1][0] == "pending"
    _waited_then_went_to_the_new_pod(world, intent, delivery, hosts)
