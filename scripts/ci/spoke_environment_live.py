"""What the unit tests can't show about an agent's environment (MiraRun ADR-066,
slice 5): the spoke's own driver against a real API server, kubelet and
controllers, with the pods under gVisor.

Only for a cluster that is thrown away afterwards: it makes and deletes agents
in the namespace it is given. It needs kubectl as an administrator, and signs
in as the ServiceAccount whose rights are the spoke's (LIVE_TOKEN). The image
has the tests and pytest in /src.

    LIVE_API=https://127.0.0.1:6443 LIVE_CA=ca.crt LIVE_TOKEN=... \\
    LIVE_NAMESPACE=agents LIVE_IMAGE=miragen:live python scripts/ci/spoke_environment_live.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import (
    KubernetesWorkloadDriver,
    Workload,
    WorkloadTemplate,
)
from miragen.daemon.spoke.config import EnvironmentPolicy
from miragen.daemon.spoke.resolve import workload_environment
from miragen.edf_v1alpha2 import environment_sha256, validate_environment

NS = os.environ["LIVE_NAMESPACE"]
PROFILE = """name: live-check
mode: interactive
triggers:
  - type: http
spec:
  model: "claude-code:sonnet"
  instructions: "check"
  harness:
    posture: engineer
"""


def document(region: str) -> dict:
    return {"apiVersion": "mirarun.io/v1alpha2", "kind": "Environment",
            "metadata": {"name": "live"},
            "spec": {"variables": {"REPORT_REGION": region, "ODD": "a'b $(id) \"q\"\n\ttwo ä"}}}


def kubectl(*args: str, check: bool = True) -> str:
    done = subprocess.run(["kubectl", "-n", NS, *args], capture_output=True, text=True, timeout=300)
    if check and done.returncode != 0:
        raise SystemExit(f"kubectl {' '.join(args[:3])}: {done.stdout[-6000:]}{done.stderr[-3000:]}")
    return done.stdout


def until(what: str, true: Callable[[], Any], seconds: float = 240) -> Any:
    end = time.monotonic() + seconds
    while not (value := true()):
        if time.monotonic() > end:
            print(kubectl("get", "all,configmaps", "-o", "wide", check=False))
            print(kubectl("describe", "pods", check=False)[-6000:])
            raise SystemExit(f"FAILED: {what}, after {seconds:.0f} s")
        time.sleep(2)
    print(f"ok: {what}")
    return value


def expect(what: str, true: object) -> None:
    if not true:
        raise SystemExit(f"FAILED: {what}")
    print(f"ok: {what}")


class Agent:
    def __init__(self, driver: KubernetesWorkloadDriver, workload_class: str) -> None:
        self.driver, self.workload_class = driver, workload_class
        self.name = f"mw-{uuid4().hex}"
        self.template = WorkloadTemplate(
            image=os.environ["LIVE_IMAGE"], service_account_name="agent-workload",
            runtime_class_name="gvisor", requests={"cpu": "250m", "memory": "512Mi"},
            limits={"cpu": "2", "memory": "3Gi"}, storage_size="1Gi")

    def workload(self, generation: int, given: dict | None, *, running: bool = True) -> Workload:
        environment = given and workload_environment(
            {"document": given, "sha256": environment_sha256(validate_environment(given))},
            EnvironmentPolicy(frozenset({"closed"})))
        return Workload(name=self.name, namespace=NS, workload_class=self.workload_class,
                        template=self.template, profile_yaml=PROFILE, generation=generation,
                        running=running, internal_token="live", environment=environment)

    def status(self):
        return self.driver.status(NS, self.name, self.workload_class)

    def runs(self, generation: int, sha256: str | None):
        """Running, of this generation, and with this hash on the pod itself."""
        status = self.status()
        marks = status.environment
        return (status.phase == "running" and status.generation == generation
                and (marks.mounted_sha256 if marks else None) == sha256 and status)

    def delete(self) -> None:
        self.driver.delete(NS, self.name, self.workload_class,
                           self.driver.look(NS, self.name, self.workload_class), volumes=True)

    def files(self) -> list[str]:
        """The names of its environments' ConfigMaps."""
        items = json.loads(kubectl("get", "configmaps", "-l", f"miragen.io/workload={self.name}",
                                   "-o", "json"))["items"]
        return sorted(item["metadata"]["name"] for item in items
                      if item["metadata"]["name"].startswith("environment-"))

    def pod(self) -> str:
        (pod,) = self.driver.live_pods(NS, self.name)
        return pod

    def in_pod(self, given: dict) -> None:
        """The harness's own tests, on the file as it is mounted there."""
        print(kubectl("exec", self.pod(), "-c", "agent", "--", "env",
                      f"MIRAGEN_LIVE_DOCUMENT={json.dumps(given)}", "PYTHONDONTWRITEBYTECODE=1",
                      "PYTHONPATH=/src", "sh", "-c",
                      "cd /src && python -m pytest -q -p no:cacheprovider"
                      " tests/test_environment_mounted.py")[-3000:])


def sha(given: dict) -> str:
    return environment_sha256(validate_environment(given))


def persistent(driver: KubernetesWorkloadDriver) -> None:
    agent, first, second = Agent(driver, "persistent"), document("eu"), document("us")
    driver.apply(agent.workload(1, first))
    status = until("a persistent agent runs with its environment", lambda: agent.runs(1, sha(first)))
    expect("the pod carries the level", status.environment.network_level == "closed")
    kernel = kubectl("exec", agent.pod(), "-c", "agent", "--", "dmesg", check=False)
    expect("the pod runs under gVisor", "gVisor" in kernel)
    agent.in_pod(first)

    (name,) = agent.files()
    refused = subprocess.run(
        ["kubectl", "-n", NS, "patch", "configmap", name, "--type", "merge", "-p",
         json.dumps({"data": {"variables.sh": "export PLANTED='1'"}})],
        capture_output=True, text=True, timeout=60)
    expect("an administrator can't change the file either", "immutable" in refused.stderr)

    driver.apply(agent.workload(2, second))
    until("a change makes a pod with the new one", lambda: agent.runs(2, sha(second)))
    until("the earlier file goes when its pod has gone",
          lambda: driver.clear_environments(NS, agent.name) and len(agent.files()) == 1)
    agent.in_pod(second)

    driver.apply(agent.workload(3, None))
    until("taken away, the pod has none", lambda: agent.runs(3, None))
    until("and no file is left", lambda: driver.clear_environments(NS, agent.name)
          and not agent.files())
    driver.apply(agent.workload(4, first))
    until("given again", lambda: agent.runs(4, sha(first)))
    # As a spoke from before environments deletes it: that knows no such file.
    kubectl("delete", "statefulset", agent.name, "--wait=false")
    until("deleting the StatefulSet alone leaves no file", lambda: not agent.files())
    agent.delete()


def ephemeral(driver: KubernetesWorkloadDriver) -> None:
    agent, given = Agent(driver, "ephemeral"), document("eu")
    put = driver.put_environment

    def fails(*args: Any) -> None:
        raise SpawnOperationFailed("not written")

    driver.put_environment = fails  # type: ignore[method-assign]
    try:
        driver.apply(agent.workload(1, given))
    except SpawnOperationFailed:
        pass
    finally:
        driver.put_environment = put  # type: ignore[method-assign]
    until("the Job's pod is placed", lambda: "FailedMount" in kubectl(
        "get", "events", "--field-selector", "reason=FailedMount", check=False)
        and agent.status().pod_uid)
    expect("without its file nothing in it has started", agent.status().phase == "pending"
           and agent.status().started_at is None)
    waiting = agent.status().pod_uid
    driver.apply(agent.workload(1, given))
    status = until("the next offer writes it", lambda: agent.runs(1, sha(given)))
    expect("and the pod that waited is the one that starts", status.pod_uid == waiting)
    agent.in_pod(given)
    kubectl("delete", "job", agent.name, "--wait=false")
    until("deleting the Job alone leaves no file", lambda: not agent.files())
    agent.delete()


def main() -> None:
    driver = KubernetesWorkloadDriver(
        base_url=os.environ["LIVE_API"], token=os.environ["LIVE_TOKEN"],
        verify=os.environ["LIVE_CA"])
    persistent(driver)
    ephemeral(driver)
    print("ok: all")


if __name__ == "__main__":
    main()
