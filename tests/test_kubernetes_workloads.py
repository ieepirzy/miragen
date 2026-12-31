"""KubernetesWorkloadDriver against a fake API server (httpx.MockTransport),
the same pattern as test_kubernetes_spawn_driver.py: no cluster."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from typing import ClassVar
from urllib.parse import parse_qs

import httpx
import pytest

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import (
    CREATE_SECONDS,
    GENERATION_ANNOTATION,
    KubernetesWorkloadDriver,
    Workload,
    WorkloadTemplate,
    profile_configmap_name,
)
from miragen.daemon.spoke.loop import _LATE_POD_SECONDS

NS = "agents-sandbox"


def _merge(target: dict, patch: dict) -> None:
    """RFC 7386, as the API server does it: a mapping is merged, so what the
    patch leaves out stays."""
    for key, value in patch.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict):
            if not isinstance(target.get(key), dict):
                target[key] = {}
            _merge(target[key], value)
        else:
            target[key] = value


class FakeKubernetes:
    """Just enough of the API server: configmaps, jobs, statefulsets, pods,
    persistentvolumeclaims; create, get, put, merge-patch, delete, list by a
    single `key=value` label selector."""

    KINDS: ClassVar[dict[str, str]] = {
        "configmaps": "/api/v1",
        "pods": "/api/v1",
        "persistentvolumeclaims": "/api/v1",
        "jobs": "/apis/batch/v1",
        "statefulsets": "/apis/apps/v1",
    }

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, dict]] = {kind: {} for kind in self.KINDS}
        self.calls: list[tuple[str, str]] = []
        self.created = 0
        self.versions = 0
        # The pods of a deleted Job stay, as they do in a cluster until their
        # containers have ended. Otherwise they go with it. The cluster marks
        # them as going a moment after the Job is gone.
        self.pods_linger = False
        self.pods_marked = True
        # Whether the StatefulSets' controller has seen a changed spec yet.
        self.controller_sees = True

    def _write(self, store: dict[str, dict], name: str, body: dict) -> dict:
        """A write that changes nothing leaves the version as it is."""
        old = store.get(name)
        version = old and old["metadata"].get("resourceVersion")
        body["metadata"]["resourceVersion"] = version
        if old is None or body != old:
            self.versions += 1
            body["metadata"]["resourceVersion"] = str(self.versions)
        store[name] = body
        return body

    def _parse(self, path: str) -> tuple[str, str]:
        for kind, group in self.KINDS.items():
            prefix = f"{group}/namespaces/{NS}/{kind}"
            if path == prefix:
                return kind, ""
            if path.startswith(prefix + "/"):
                return kind, path[len(prefix) + 1:]
        raise AssertionError(f"unexpected path {path}")

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/version":  # the spoke's liveness probe
            return httpx.Response(200, json={"gitVersion": "v1.36.4"})
        kind, name = self._parse(request.url.path)
        self.calls.append((request.method, f"{kind}/{name}"))
        store = self.objects[kind]
        if request.method == "POST":
            body = json.loads(request.content)
            key = body["metadata"]["name"]
            if key in store:
                return httpx.Response(409, json={"reason": "AlreadyExists"})
            self.created += 1
            body["metadata"]["uid"] = f"{kind}-uid-{self.created}"
            return httpx.Response(201, json=self._write(store, key, body))
        if request.method == "GET" and not name:
            selector = parse_qs(request.url.query.decode()).get("labelSelector", [""])[0]
            label, _, value = selector.partition("=")
            items = [
                obj for obj in store.values()
                if (obj["metadata"].get("labels") or {}).get(label) == value
            ]
            return httpx.Response(200, json={"items": items})
        if request.method == "GET":
            if name not in store:
                return httpx.Response(404, json={"reason": "NotFound"})
            return httpx.Response(200, json=store[name])
        if request.method == "PUT":
            body = json.loads(request.content)
            if name not in store:
                return httpx.Response(404, json={"reason": "NotFound"})
            uid = store[name]["metadata"]["uid"]
            version = store[name]["metadata"].get("resourceVersion")
            if body["metadata"].setdefault("uid", uid) != uid or (
                    body["metadata"].setdefault("resourceVersion", version) != version):
                return httpx.Response(409, json={"reason": "Conflict"})
            return httpx.Response(200, json=self._write(store, name, body))
        if request.method == "PATCH":
            if name not in store:
                return httpx.Response(404, json={})
            patch = json.loads(request.content)
            obj = json.loads(json.dumps(store[name]))
            if request.headers["Content-Type"] == "application/json-patch+json":
                assert (patch[0]["op"], patch[0]["path"]) == ("test", "/metadata/uid")
                for op in patch:
                    *parents, last = (part.replace("~1", "/")
                                      for part in op["path"].strip("/").split("/"))
                    target = obj
                    for part in parents:
                        target = target[part]
                    if op["op"] == "add":
                        target[last] = op["value"]
                    elif last not in target or target[last] != op["value"]:
                        assert op["op"] == "test"
                        return httpx.Response(422, json={"reason": "Invalid"})
            else:
                assert request.headers["Content-Type"] == "application/merge-patch+json"
                _merge(obj, patch)
            if kind == "statefulsets":
                generation = obj["metadata"].get("generation", 1) + 1
                obj["metadata"]["generation"] = generation
                if self.controller_sees:
                    obj.setdefault("status", {})["observedGeneration"] = generation
            return httpx.Response(200, json=self._write(store, name, obj))
        if request.method == "DELETE":
            # With a body the API server reads no query parameters.
            options = json.loads(request.content)
            assert options["propagationPolicy"] == "Background"
            expected = options.get("preconditions") or {}
            assert expected.keys() <= {"uid", "resourceVersion"}
            if name in store and any(store[name]["metadata"].get(key) != value
                                     for key, value in expected.items()):
                return httpx.Response(409, json={"reason": "Conflict"})
            gone = store.pop(name, None)
            if kind == "jobs" and gone is not None:
                for pod_name, pod in list(self.objects["pods"].items()):
                    if pod["metadata"]["ownerReferences"][0]["uid"] != gone["metadata"]["uid"]:
                        continue
                    if not self.pods_linger:
                        del self.objects["pods"][pod_name]
                    elif self.pods_marked:
                        pod["metadata"]["deletionTimestamp"] = "2026-10-23T10:00:00Z"
            return httpx.Response(404 if gone is None else 200, json={})
        raise AssertionError(request.method)

    def add_pod(self, workload: str, *, phase: str, ip: str = "10.0.0.7", state: dict | None = None,
                uid: str = "pod-uid-1"):
        """A pod of the Job or StatefulSet that is there now."""
        kind = "jobs" if workload in self.objects["jobs"] else "statefulsets"
        owner = self.objects[kind][workload]
        name = f"{workload}-{uid}"
        template = owner["spec"]["template"]["metadata"]
        self.objects["pods"][name] = {
            "metadata": {"name": name, "uid": uid,
                         "labels": dict(template["labels"]),
                         # As they are now: a later change is for the next pod.
                         "annotations": dict(template["annotations"]),
                         "ownerReferences": [{"kind": owner["kind"], "name": workload,
                                              "uid": owner["metadata"]["uid"],
                                              "controller": True}]},
            "status": {
                "phase": phase,
                "podIP": ip,
                "conditions": [{"type": "Ready",
                                "status": "True" if phase == "Running" else "False"}],
                "containerStatuses": [{"name": "agent", "state": state or {}}],
            },
        }


def _driver(fake: FakeKubernetes) -> KubernetesWorkloadDriver:
    return KubernetesWorkloadDriver(
        base_url="https://k8s.invalid", token="t", transport=httpx.MockTransport(fake.handler)
    )


TEMPLATE = WorkloadTemplate(
    image="ghcr.io/example/miragen@sha256:" + "a" * 64,
    service_account_name="agent-sandbox",
    runtime_class_name="gvisor",
    node_selector={"pool": "agent"},
    tolerations=[{"key": "class", "operator": "Equal", "value": "agent", "effect": "NoSchedule"}],
    requests={"cpu": "1", "memory": "2Gi"},
    limits={"cpu": "2", "memory": "4Gi"},
    storage_size="10Gi",
)


def _workload(**changes) -> Workload:
    fields: dict = dict(  # noqa: C408 - keyword form mirrors Workload's fields
        name="mw-" + "1" * 32,
        namespace=NS,
        workload_class="ephemeral",
        template=TEMPLATE,
        profile_yaml="name: analyst\n",
        generation=1,
        running=True,
        internal_token="internal-1",
        labels={"miragen.io/intent": "1" * 32},
        env={"MIRARUN_PRODUCT": "apogee"},
        deadline_seconds=3600,
    )
    fields.update(changes)
    return Workload(**fields)


def test_ephemeral_is_a_job_with_the_spokes_template():
    fake = FakeKubernetes()
    _driver(fake).apply(_workload())
    job = fake.objects["jobs"]["mw-" + "1" * 32]
    spec = job["spec"]
    pod = spec["template"]["spec"]
    container = pod["containers"][0]
    assert spec["activeDeadlineSeconds"] == 3600
    assert spec["ttlSecondsAfterFinished"] >= 24 * 3600
    assert spec["backoffLimit"] == 0
    assert pod["restartPolicy"] == "Never"
    assert pod["automountServiceAccountToken"] is False
    assert pod["runtimeClassName"] == "gvisor"
    assert pod["nodeSelector"] == {"pool": "agent"}
    assert pod["tolerations"][0]["key"] == "class"
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    assert container["resources"]["limits"] == {"cpu": "2", "memory": "4Gi"}
    # G1: the profile is one file by subPath, never mounted over /agent.
    mounts = container["volumeMounts"]
    assert [m["mountPath"] for m in mounts] == ["/etc/miragen/profile/agent.yaml"]
    assert mounts[0]["subPath"] == "agent.yaml" and mounts[0]["readOnly"] is True
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["AGENT_PROFILE"] == "/etc/miragen/profile/agent.yaml"
    # G2: the profile ConfigMap holds the profile and nothing else.
    configmap = fake.objects["configmaps"][profile_configmap_name("mw-" + "1" * 32)]
    assert set(configmap["data"]) == {"agent.yaml"}


def test_credential_looking_env_is_refused():
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "DB_PASSWORD", "GH_SECRET"):
        with pytest.raises(SpawnOperationFailed):
            _workload(env={name: "x"})


def test_reapplying_the_same_generation_changes_nothing():
    fake = FakeKubernetes()
    driver = _driver(fake)
    driver.apply(_workload())
    before = list(fake.calls)
    driver.apply(_workload())
    writes = [c for c in fake.calls[len(before):] if c[0] in ("POST", "PUT", "PATCH", "DELETE")]
    assert writes == []


def test_a_new_generation_replaces_the_job():
    fake = FakeKubernetes()
    driver = _driver(fake)
    driver.apply(_workload())
    driver.apply(_workload(generation=2, profile_yaml="name: analyst2\n"))
    job = fake.objects["jobs"]["mw-" + "1" * 32]
    assert job["metadata"]["annotations"][GENERATION_ANNOTATION] == "2"


@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
def test_only_the_unit_that_was_looked_at_is_deleted(workload_class):
    fake = FakeKubernetes()
    driver = _driver(fake)
    workload = _workload(workload_class=workload_class)
    driver.apply(workload)
    found = driver.look(NS, workload.name, workload_class)
    units = fake.objects["jobs" if workload_class == "ephemeral" else "statefulsets"]
    (unit,) = units.values()
    unit["metadata"]["uid"] = "came since"
    with pytest.raises(SpawnOperationFailed, match="409"):
        driver.delete(NS, workload.name, workload_class, found, volumes=True)
    assert units and fake.objects["configmaps"]
    driver.delete(NS, workload.name, workload_class,
                  driver.look(NS, workload.name, workload_class), volumes=True)
    assert not units and not fake.objects["configmaps"]


def test_an_agents_volume_is_only_deleted_when_that_is_asked_for():
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class="persistent")
    driver.apply(workload)
    volumes = fake.objects["persistentvolumeclaims"]
    volumes[f"state-{workload.name}-0"] = {"metadata": {"name": f"state-{workload.name}-0"}}
    driver.delete(NS, workload.name, "persistent", driver.look(NS, workload.name, "persistent"))
    assert volumes and not fake.objects["statefulsets"]
    driver.delete(NS, workload.name, "persistent", driver.look(NS, workload.name, "persistent"),
                  volumes=True)
    assert not volumes


@pytest.mark.parametrize("there_before", [True, False])
def test_a_job_that_came_after_the_look_is_not_replaced(there_before):
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload()
    if there_before:
        driver.apply(workload)
    found = driver.look(NS, workload.name, "ephemeral")
    fake.objects["jobs"].clear()
    driver.apply(workload)
    jobs = dict(fake.objects["jobs"])
    with pytest.raises(SpawnOperationFailed, match="409"):
        driver.apply(_workload(generation=2), found)
    assert fake.objects["jobs"] == jobs


@pytest.mark.parametrize("write,kind", [
    ("stop", "statefulsets"), ("stop as it is", "statefulsets"), ("start", "statefulsets"),
    ("start", "configmaps"), ("delete", "configmaps")])
def test_what_was_written_since_the_look_is_not_undone(write, kind):
    """The spoke gave up on a request, and it is carried out after the next
    order's. The objects are the same ones, so their uids do not tell."""
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class="persistent")
    driver.apply(workload)
    found = driver.look(NS, workload.name, "persistent")
    driver.apply(_workload(workload_class="persistent", generation=3))
    if kind == "statefulsets":
        found = replace(found, profile=driver.look(NS, workload.name, "persistent").profile)
    now = json.loads(json.dumps(fake.objects[kind]))
    with pytest.raises(SpawnOperationFailed, match="422" if kind == "statefulsets" else "409"):
        if write == "stop as it is":
            driver.stop_as_it_is(NS, found, 2, {})
        elif write == "delete":
            driver.delete(NS, workload.name, "persistent", replace(found, unit=None))
        else:
            driver.apply(_workload(workload_class="persistent", generation=2,
                                   running=write == "start"), found)
    assert fake.objects[kind] == now


def test_a_statefulset_whose_generation_was_removed_can_still_be_stopped():
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class="persistent")
    driver.apply(workload)
    (unit,) = fake.objects["statefulsets"].values()
    del unit["metadata"]["annotations"]
    driver.stop_as_it_is(NS, driver.look(NS, workload.name, "persistent"), 2, {})
    (unit,) = fake.objects["statefulsets"].values()
    assert unit["spec"]["replicas"] == 0


def _taken_by_another(fake: FakeKubernetes, kind: str) -> dict:
    """Another object of the name, in place of the one that was there."""
    (thing,) = fake.objects[kind].values()
    thing["metadata"]["uid"] = "came since"
    return json.loads(json.dumps(fake.objects))


@pytest.mark.parametrize("taken", ["statefulsets", "configmaps"])
@pytest.mark.parametrize("change", ["another generation", "a stop", "a stop as it is"])
def test_only_the_statefulset_and_profile_that_were_looked_at_are_changed(change, taken):
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class="persistent")
    driver.apply(workload)
    found = driver.look(NS, workload.name, "persistent")
    others = _taken_by_another(fake, taken)
    if change == "a stop as it is" and taken == "configmaps":
        driver.stop_as_it_is(NS, found, 2, {})
        assert fake.objects["configmaps"] == others["configmaps"]
        return
    with pytest.raises(SpawnOperationFailed, match="422" if taken == "statefulsets" else "409"):
        if change == "a stop as it is":
            driver.stop_as_it_is(NS, found, 2, {})
        else:
            driver.apply(_workload(workload_class="persistent", generation=2,
                                   running=change != "a stop"), found)
    assert fake.objects[taken] == others[taken]


@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
def test_a_profile_that_came_after_the_look_is_not_overwritten(workload_class):
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class=workload_class)
    found = driver.look(NS, workload.name, workload_class)
    driver.apply(workload)
    others = json.loads(json.dumps(fake.objects))
    with pytest.raises(SpawnOperationFailed, match="409"):
        driver.apply(_workload(workload_class=workload_class, profile_yaml="name: b\n"), found)
    driver.delete(NS, workload.name, workload_class, found, volumes=True)
    assert fake.objects == others


@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
def test_the_api_server_gives_up_on_a_create_before_anyone_else_does(workload_class):
    fake, creates = FakeKubernetes(), []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            creates.append((request.url.path.rpartition("/")[2], request.url.query,
                            request.extensions["timeout"]["read"]))
        return fake.handler(request)

    KubernetesWorkloadDriver(
        base_url="https://k8s.invalid", token="t", transport=httpx.MockTransport(handler)
    ).apply(_workload(workload_class=workload_class))
    unit = "jobs" if workload_class == "ephemeral" else "statefulsets"
    assert creates == [(kind, b"timeout=20s", 30.0) for kind in ("configmaps", unit)]
    assert CREATE_SECONDS + 7 < _LATE_POD_SECONDS  # etcd's time comes on top
    with pytest.raises(ValueError, match="longer than 20 s"):
        KubernetesWorkloadDriver(base_url="https://k8s.invalid", token="t", timeout=20)


@pytest.mark.parametrize("workload_class", ["ephemeral", "persistent"])
def test_nothing_starts_without_its_profile(workload_class):
    """The ConfigMap that was looked at has gone since."""
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload(workload_class=workload_class)
    driver.apply(workload)
    found = driver.look(NS, workload.name, workload_class)
    fake.objects["configmaps"].clear()
    before = json.loads(json.dumps(fake.objects["statefulsets"]))
    with pytest.raises(SpawnOperationFailed, match="404"):
        driver.apply(_workload(workload_class=workload_class, generation=2), found)
    assert (fake.objects["jobs"], fake.objects["statefulsets"]) == ({}, before)


def test_only_the_profile_that_was_looked_at_is_deleted():
    fake = FakeKubernetes()
    driver, workload = _driver(fake), _workload()
    driver.apply(workload)
    found = driver.look(NS, workload.name, "ephemeral")
    _taken_by_another(fake, "configmaps")
    with pytest.raises(SpawnOperationFailed, match="409"):
        driver.delete(NS, workload.name, "ephemeral", found)
    assert fake.objects["configmaps"] != {}


def test_ephemeral_not_running_is_deleted():
    fake = FakeKubernetes()
    driver = _driver(fake)
    driver.apply(_workload())
    driver.apply(_workload(generation=2, running=False))
    assert fake.objects["jobs"] == {}
    assert fake.objects["configmaps"] == {}


def test_persistent_is_a_statefulset_with_a_volume_and_scales_to_zero():
    fake = FakeKubernetes()
    driver = _driver(fake)
    driver.apply(_workload(workload_class="persistent", deadline_seconds=None))
    sts = fake.objects["statefulsets"]["mw-" + "1" * 32]
    assert sts["spec"]["replicas"] == 1
    claim = sts["spec"]["volumeClaimTemplates"][0]
    assert claim["spec"]["resources"]["requests"]["storage"] == "10Gi"
    pod = sts["spec"]["template"]["spec"]
    assert pod["restartPolicy"] == "Always"
    paths = [m["mountPath"] for m in pod["containers"][0]["volumeMounts"]]
    assert paths == ["/etc/miragen/profile/agent.yaml", "/agent"]
    assert pod["initContainers"][0]["name"] == "state-dirs"
    driver.apply(_workload(workload_class="persistent", deadline_seconds=None,
                           generation=2, running=False))
    assert fake.objects["statefulsets"]["mw-" + "1" * 32]["spec"]["replicas"] == 0


def test_persistent_needs_storage():
    with pytest.raises(SpawnOperationFailed):
        _workload(
            workload_class="persistent",
            template=WorkloadTemplate(image="i", service_account_name="sa"),
        )


def test_job_status_reads_the_terminated_container():
    fake = FakeKubernetes()
    driver = _driver(fake)
    name = "mw-" + "1" * 32
    driver.apply(_workload())
    fake.objects["jobs"][name]["status"] = {"failed": 1}
    fake.add_pod(name, phase="Failed", state={"terminated": {
        "exitCode": 137, "reason": "OOMKilled",
        "startedAt": "2026-10-23T10:00:00Z", "finishedAt": "2026-10-23T10:05:00Z"}})
    status = driver.status(NS, name, "ephemeral")
    assert status.phase == "failed" and status.terminal
    assert status.exit_code == 137 and status.oom_killed is True
    assert status.generation == 1
    assert status.pod_uid == "pod-uid-1"


def test_endpoint_and_internal_token_are_read_back():
    fake = FakeKubernetes()
    driver = _driver(fake)
    name = "mw-" + "1" * 32
    driver.apply(_workload())
    assert driver.pod(NS, name) is None
    fake.add_pod(name, phase="Running", state={"running": {"startedAt": "x"}})
    assert driver.pod(NS, name)["status"]["podIP"] == "10.0.0.7"
    assert driver.token_of(driver.unit(NS, name, "ephemeral")) == "internal-1"


@pytest.mark.parametrize("earlier_first", [True, False])
def test_the_pod_of_an_earlier_job_is_not_this_ones(earlier_first):
    fake = FakeKubernetes()
    fake.pods_linger = True
    driver = _driver(fake)
    name = "mw-" + "1" * 32
    driver.apply(_workload())
    fake.add_pod(name, phase="Running", state={"running": {"startedAt": "x"}})
    driver.apply(_workload(generation=2))
    status = driver.status(NS, name, "ephemeral")
    assert (status.phase, status.pod_uid) == ("pending", None)
    assert status.earlier_pods == (f"{name}-pod-uid-1",)
    assert driver.pod(NS, name) is None
    fake.add_pod(name, phase="Running", state={"running": {"startedAt": "y"}},
                 uid="new", ip="10.0.0.8")
    if not earlier_first:
        fake.objects["pods"] = dict(reversed(fake.objects["pods"].items()))
    status = driver.status(NS, name, "ephemeral")
    assert (status.phase, status.pod_uid, status.pod_ip) == ("running", "new", "10.0.0.8")
    assert status.earlier_pods == (f"{name}-pod-uid-1",)
    assert driver.pod(NS, name)["status"]["podIP"] == "10.0.0.8"
    driver.delete(NS, name, "ephemeral", driver.look(NS, name, "ephemeral"))
    status = driver.status(NS, name, "ephemeral")
    assert status.phase == "absent"
    assert set(status.earlier_pods) == {f"{name}-pod-uid-1", f"{name}-new"}
    assert driver.pod(NS, name) is None


def test_a_persistent_agent_is_reached_at_its_pod():
    fake = FakeKubernetes()
    driver = _driver(fake)
    name = "mw-" + "1" * 32
    driver.apply(_workload(workload_class="persistent", deadline_seconds=None))
    fake.add_pod(name, phase="Running")
    assert driver.pod(NS, name)["status"]["podIP"] == "10.0.0.7"
    driver.delete(NS, name, "persistent", driver.look(NS, name, "persistent"))
    assert driver.status(NS, name, "persistent").earlier_pods == ()


def test_list_managed_finds_both_classes():
    fake = FakeKubernetes()
    driver = _driver(fake)
    driver.apply(_workload())
    driver.apply(_workload(name="mw-" + "2" * 32, workload_class="persistent",
                           deadline_seconds=None))
    found = {(w.name, w.workload_class) for w in driver.list_managed(NS)}
    assert found == {("mw-" + "1" * 32, "ephemeral"), ("mw-" + "2" * 32, "persistent")}


def test_a_gateway_class_gets_an_in_memory_token_volume_and_no_token():
    fake = FakeKubernetes()
    template = WorkloadTemplate(image="i", service_account_name="sa",
                                model_gateway_url="https://gateway.invalid",
                                model_connection="anthropic-main")
    _driver(fake).apply(_workload(template=template))
    pod = fake.objects["jobs"]["mw-" + "1" * 32]["spec"]["template"]["spec"]
    env = {e["name"]: e["value"] for e in pod["containers"][0]["env"]}
    assert env["MIRAGEN_MODEL_GATEWAY_URL"] == "https://gateway.invalid"
    assert env["MIRAGEN_MODEL_CONNECTION"] == "anthropic-main"
    assert env["MIRAGEN_MODEL_TOKEN_DIR"] == "/run/miragen/model"
    volume = next(v for v in pod["volumes"] if v["name"] == "model-token")
    assert volume["emptyDir"]["medium"] == "Memory"
    mounts = {m["name"]: m["mountPath"] for m in pod["containers"][0]["volumeMounts"]}
    assert mounts["model-token"] == "/run/miragen/model"


def test_a_class_can_set_plain_env_that_never_beats_the_spokes_own():
    fake = FakeKubernetes()
    template = WorkloadTemplate(image="i", service_account_name="sa", env={
        "MIRADESIGN_URL": "https://design.invalid", "AGENT_PROFILE": "/tmp/other",
        "MIRARUN_INTENT_ID": "forged"})
    _driver(fake).apply(_workload(template=template, env={"MIRARUN_INTENT_ID": "real"}))
    pod = fake.objects["jobs"]["mw-" + "1" * 32]["spec"]["template"]["spec"]
    env = {e["name"]: e["value"] for e in pod["containers"][0]["env"]}
    assert env["MIRADESIGN_URL"] == "https://design.invalid"
    assert env["MIRARUN_INTENT_ID"] == "real" and env["AGENT_PROFILE"] != "/tmp/other"


def test_a_credential_looking_class_env_is_refused():
    template = WorkloadTemplate(image="i", service_account_name="sa", env={"GH_TOKEN": "x"})
    with pytest.raises(SpawnOperationFailed, match="credential"):
        _workload(template=template)


@pytest.mark.parametrize("env", [{"GH_TOKEN": "x"}, {"lower": "x"}, {"PORT": 1}, ["A=b"]])
def test_the_spoke_refuses_a_bad_class_env_at_start(env):
    from miragen.daemon.spoke.config import SpokeConfigInvalid
    from tests.test_spoke_pull_mode import IMAGE, _config

    classes = {"ephemeral": {"image": IMAGE, "service_account_name": "sa", "env": env},
               "persistent": {"image": IMAGE, "service_account_name": "sa",
                              "storage_size": "1Gi", "env": {"MIRADESIGN_URL": "https://d.invalid"}}}
    with pytest.raises(SpokeConfigInvalid, match="classes.ephemeral.env"):
        _config(classes=classes)
    classes["ephemeral"].pop("env")
    assert _config(classes=classes).classes["persistent"].env == {
        "MIRADESIGN_URL": "https://d.invalid"}


PEM = (b"-----BEGIN CERTIFICATE-----\nMIIBfake+/=\n-----END CERTIFICATE-----\n")
KEY = b"-----BEGIN PRIVATE KEY-----\nMIIBfake\n-----END PRIVATE KEY-----\n"


def _persistent(**body):
    from tests.test_spoke_pull_mode import IMAGE, _config

    return _config(classes={
        "ephemeral": {"image": IMAGE, "service_account_name": "sa"},
        "persistent": {"image": IMAGE, "service_account_name": "sa", "storage_size": "1Gi",
                       **body}}).classes["persistent"]


def test_a_class_env_can_carry_a_mounted_certificate(tmp_path):
    ca = tmp_path / "ca.crt"
    ca.write_bytes(PEM + b"\n" + PEM)
    template = _persistent(env={"MIRADESIGN_URL": "https://d.invalid"},
                           env_certificate_files={"ENGINEER_EXTRA_CA_B64": str(ca)})
    assert template.env["MIRADESIGN_URL"] == "https://d.invalid"
    assert base64.b64decode(template.env["ENGINEER_EXTRA_CA_B64"], validate=True) == ca.read_bytes()


def test_without_certificate_files_a_class_is_as_before():
    assert _persistent().env == {}


@pytest.mark.parametrize("content", [
    None, b"", b"not pem", KEY, PEM + KEY, KEY + PEM, b"token\n" + PEM, PEM * 2000])
def test_the_spoke_refuses_a_file_that_is_not_only_certificates(tmp_path, content):
    from miragen.daemon.spoke.config import SpokeConfigInvalid

    ca = tmp_path / "ca.crt"
    if content is not None:
        ca.write_bytes(content)
    with pytest.raises(SpokeConfigInvalid, match="env_certificate_files") as refused:
        _persistent(env_certificate_files={"ENGINEER_EXTRA_CA_B64": str(ca)})
    assert "MIIB" not in str(refused.value)


@pytest.mark.parametrize("name, path, env, message", [
    ("GH_TOKEN", None, {}, "credential"),
    ("lower", None, {}, "not an environment variable name"),
    ("EXTRA_CA", "relative/ca.crt", {}, "absolute path"),
    ("EXTRA_CA", 1, {}, "absolute path"),
    ("EXTRA_CA", None, {"EXTRA_CA": "x"}, "also set in env"),
])
def test_the_spoke_refuses_a_bad_certificate_setting(tmp_path, name, path, env, message):
    from miragen.daemon.spoke.config import SpokeConfigInvalid

    ca = tmp_path / "ca.crt"
    ca.write_bytes(PEM)
    with pytest.raises(SpokeConfigInvalid, match=message):
        _persistent(env=env, env_certificate_files={name: path or str(ca)})


def test_certificate_files_must_be_a_mapping():
    from miragen.daemon.spoke.config import SpokeConfigInvalid

    with pytest.raises(SpokeConfigInvalid, match="must be a mapping"):
        _persistent(env_certificate_files=["/etc/ca/ca.crt"])
