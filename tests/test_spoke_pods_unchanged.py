"""An agent without an environment gets the pod it got before there were any
(MiraRun ADR-066). Everything the spoke asks of the API server for such an
agent, over its whole life, is compared with what the code before that change
asked for, byte for byte.

`contracts/spoke-requests-without-environment.json` was written by that code
(commit c0c0188): `python -m tests.test_spoke_pods_unchanged > <file>` there. A
change that is meant to alter these pods writes it anew."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from miragen.daemon.spawn.kubernetes_workloads import KubernetesWorkloadDriver
from miragen.daemon.spoke.config import parse_config
from miragen.daemon.spoke.loop import workload_name
from tests.test_kubernetes_workloads import NS
from tests.test_spoke_pull_mode import World

GOLDEN = Path(__file__).parent / "contracts" / "spoke-requests-without-environment.json"
TENANT = UUID(int=1)
INTENT = UUID(int=2)
IMAGE = "registry.invalid/miragen@sha256:" + "a" * 64
OWN_IMAGE = "registry.invalid/engineer@sha256:" + "b" * 64
_PLACE = {
    "service_account_name": "agent-workload", "runtime_class_name": "gvisor",
    "node_selector": {"pool": "sandbox"},
    "tolerations": [{"key": "pool", "operator": "Equal", "value": "sandbox",
                     "effect": "NoSchedule"}],
    "requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"cpu": "2", "memory": "4Gi"},
}
_GATEWAY = {"model_gateway_url": "http://gateway.models.svc.cluster.local:8000"}
_VOLUME = {"storage_size": "10Gi", "storage_class_name": "volumes"}
_OWN = {
    "base": "persistent", "image": OWN_IMAGE, **_PLACE, **_GATEWAY, **_VOLUME,
    "model_connection": "seat", "run_as_user": 10000, "run_as_group": 10000, "fs_group": 10000,
    "principals": [{"organization": str(TENANT), "principal": "agent.profile.engineer"}],
    "network_label_keys": ["access.mirarun.io/broker"],
    "env": {"EXTRA_CA_B64": "Q0VSVA==", "MIRADESIGN_URL": "http://design.invalid"},
}
# The classes that run, by their shape: a Job with and without a model gateway,
# a StatefulSet with a model connection, one for a named agent, and the least
# that a class may say.
SHAPES = {
    "ephemeral": ("ephemeral", {"image": IMAGE, **_PLACE, **_GATEWAY}, "agent.profile.analyst"),
    "ephemeral-no-gateway": ("ephemeral", {"image": IMAGE, **_PLACE}, "agent.profile.analyst"),
    "persistent": ("persistent", {"image": IMAGE, **_PLACE, **_GATEWAY, **_VOLUME,
                                  "model_connection": "seat"}, "agent.profile.analyst"),
    "own": ("persistent", _OWN, "agent.profile.engineer"),
    "least": ("persistent", {"image": IMAGE, "service_account_name": "agent-workload",
                             "storage_size": "1Gi"}, "agent.profile.analyst"),
}


def config(shape: str, **namespace) -> dict:
    workload_class, template, _ = SHAPES[shape]
    classes = {workload_class: template}
    if shape == "own":
        classes = {"persistent": SHAPES["persistent"][1], "engineer": template}
    return {
        "hub": {"url": "https://hub.invalid", "token_file": "/nonexistent"},
        "images": [IMAGE, OWN_IMAGE], "classes": classes,
        "namespaces": {NS: {"classes": [workload_class], "organizations": [str(TENANT)],
                            **namespace}},
        "network_label_keys": ["access.mirarun.io/memory"],
    }


def requests(raw: dict, workload_class: str, principal: str, labels: dict,
             **offered) -> list[list]:
    """What the spoke asks of the API server while the agent is started,
    changed, offered again, stopped, started, picked up by another spoke and
    deleted."""
    world = World()
    asked: list[list] = []
    handler = world.k8s.handler

    def record(request: httpx.Request) -> httpx.Response:
        asked.append([request.method, request.url.raw_path.decode(),
                      json.loads(request.content) if request.content else None])
        return handler(request)

    world.spoke.config = parse_config(raw)
    world.spoke.driver = KubernetesWorkloadDriver(
        base_url="https://k8s.invalid", token="t", transport=httpx.MockTransport(record))
    name = workload_name(INTENT)

    def give(generation: int, desired: str = "running", **changes) -> None:
        world.offer(organization_id=str(TENANT), intent_id=str(INTENT), generation=generation,
                    desired_state=desired, instance_count=int(desired == "running"),
                    workload_class=workload_class, principal=principal, network_labels=labels,
                    **{**offered, **changes})
        world.spoke.tick()

    def pod() -> None:
        world.k8s.objects["pods"].clear()
        world.k8s.add_pod(name, phase="Running", state={"running": {}})
        world.spoke.tick()

    give(1)
    pod()
    give(2, profile_yaml="name: analyst\ndescription: changed\n")
    pod()
    give(2, profile_yaml="name: analyst\ndescription: changed\n", attempt=2)
    world.k8s.objects["pods"].clear()
    give(3, "stopped")
    world.spoke.workloads.clear()
    world.spoke.recover()
    give(4)
    pod()
    world.k8s.objects["pods"].clear()
    give(5, "deleted")
    world.spoke.tick()
    assert not any(world.k8s.objects.values()), "nothing of the agent is left"
    return asked


def recorded() -> dict[str, list]:
    out = {}
    for shape, (workload_class, _, principal) in SHAPES.items():
        labels = {"access.mirarun.io/memory": "true"}
        if shape == "own":
            labels["access.mirarun.io/broker"] = "true"
        out[shape] = requests(config(shape), workload_class, principal, labels)
    return out


def _written(shapes: dict[str, list]) -> str:
    """One request a line. Not sorted: the order is part of what is sent."""
    return "{\n" + ",\n".join(
        f"{json.dumps(shape)}: [\n" + ",\n".join(json.dumps(item) for item in asked) + "\n]"
        for shape, asked in shapes.items()) + "\n}\n"


@pytest.fixture(scope="module")
def golden() -> dict[str, list]:
    return json.loads(GOLDEN.read_text())


def test_every_class_asks_for_what_it_did_before_environments():
    assert _written(recorded()) == GOLDEN.read_text()


# The hub that knows environments always sends the field, and the namespace may
# allow them: neither changes the pod of an agent that has none.
@pytest.mark.parametrize("allowed,offered", [
    (False, {"environment": None}), (True, {"environment": None}), (True, {}),
])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_switched_on_an_agent_without_one_is_written_the_same(shape, allowed, offered, golden):
    workload_class, _, principal = SHAPES[shape]
    namespace = {"environment": {
        "levels": ["closed"], "classes": ["engineer" if shape == "own" else workload_class],
    }} if allowed else {}
    labels = {"access.mirarun.io/memory": "true"}
    if shape == "own":
        labels["access.mirarun.io/broker"] = "true"
    asked = requests(config(shape, **namespace), workload_class, principal, labels, **offered)

    def writes(every: list) -> list:
        return [item for item in every if item[0] != "GET"]

    assert writes(asked) == writes(golden[shape])


if __name__ == "__main__":
    print(_written(recorded()), end="")
