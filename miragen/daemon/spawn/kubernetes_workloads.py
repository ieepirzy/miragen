"""Kubernetes workloads for a spoke: a Job per ephemeral agent, a
StatefulSet per persistent one.

The pull-mode spoke (`miragen.daemon.spoke`) renders every object here from
its own templates. The hub names a namespace, a workload class and a profile;
it never sends a pod spec, an image or an environment. What this module
fixes against the bare-Pod driver in `kubernetes.py` (the 2026-10-14
assessment's G1-G5):

- **G1, profile over /agent.** The profile is one ConfigMap key mounted
  read-only by `subPath` at `/etc/miragen/profile/agent.yaml`, and the agent
  is pointed at it with `AGENT_PROFILE`. `/agent` stays the image's own
  writable directory (a Job) or a volume (a StatefulSet).
- **G2, credentials in plaintext.** No credential is written into a
  ConfigMap, and `Workload.env` refuses credential-looking names. The one
  exception is `MIRAGEN_INTERNAL_TOKEN`: a random per-workload value that
  only guards this one agent's own API from its neighbours, set by the spoke
  and readable only by what may read the spoke's pods. Model credentials come
  from a `ModelCredentialSource` (`miragen.daemon.spoke.credentials`), which
  by default provides none.
- **G3, unschedulable pods.** nodeSelector, tolerations and the RuntimeClass
  (gVisor) come from the spoke's class template.
- **G4, bare Pods.** A Job or a StatefulSet, so the autoscaler can drain a
  node and a stopped persistent agent keeps its volume.
- **G5, toy limits.** Requests and limits come from the class template.

Agent pods never mount a ServiceAccount token, drop every capability, run
as non-root with RuntimeDefault seccomp, and cannot escalate.

An agent's environment (MiraRun ADR-066) is a second, immutable ConfigMap of its
own, owned by the Job or StatefulSet. See `put_environment`.

Not done, by design: no Namespace, NetworkPolicy, Role or Service is created.
Those belong to the cluster's GitOps (infra ADR-0025: the namespace's
admission and default-deny policies are the boundary). An agent is reached at
its pod IP, which the spoke reads from the API each time.

Built and tested against a fake API server (httpx.MockTransport), like
`kubernetes.py`. Whether a pod boots on a real cluster is not yet verified.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.serviceaccount import INCLUSTER_DIR, ServiceAccountTokenAuth
from miragen.harness.shell_env import FILE_ENV

WORKLOAD_CLASSES = ("persistent", "ephemeral")
AGENT_PORT = 8000
PROFILE_DIR = "/etc/miragen/profile"
PROFILE_KEY = "agent.yaml"
STATE_DIR = "/agent"
CONTAINER = "agent"

MANAGED_BY = "miragen.io/managed-by"
MANAGED_BY_VALUE = "miragen-spoke"
WORKLOAD_LABEL = "miragen.io/workload"
GENERATION_ANNOTATION = "miragen.io/generation"

# The three marks of a pod that has an environment (MiraRun ADR-066): the
# document's hash, the network level, and the volume from a ConfigMap whose name
# begins with the prefix. They are in the pod template and nowhere else.
ENVIRONMENT_HASH_ANNOTATION = "environment.mirarun.io/sha256"
NETWORK_LEVEL_LABEL = "environment.mirarun.io/network"
ENVIRONMENT_PREFIX = "environment-"
ENVIRONMENT_VOLUME = "environment"
ENVIRONMENT_DIR = "/etc/miragen/environment"
SHELL_FILE_KEY = "variables.sh"

_DNS1123 = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
# Names that look like a credential never reach a pod's spec (G2).
_CREDENTIAL_NAME = re.compile(r"(TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY|CREDENTIAL)")
_INTERNAL_TOKEN_ENV = "MIRAGEN_INTERNAL_TOKEN"
# The agent image's state directories (Dockerfile), recreated on an empty
# persistent volume before the agent starts.
_STATE_SUBDIRS = (
    "runs", "workspaces", "histories", "schedules", "memory",
    "grok-home", "claude-home", "codex-home", "kimi-home",
)
_INCLUSTER_DIR = INCLUSTER_DIR


class InClusterConfigUnavailable(Exception):
    """This process is not running inside a Kubernetes pod."""


@dataclass(frozen=True)
class WorkloadTemplate:
    """The spoke's own pod template for one workload class."""

    image: str
    service_account_name: str
    runtime_class_name: str | None = None
    node_selector: Mapping[str, str] = field(default_factory=dict)
    tolerations: Sequence[Mapping[str, Any]] = ()
    requests: Mapping[str, str] = field(default_factory=dict)
    limits: Mapping[str, str] = field(default_factory=dict)
    run_as_user: int = 1000
    run_as_group: int = 1000
    fs_group: int = 1000
    # A Job is deleted by the spoke once the hub has its final report; this
    # is only the backstop for a spoke that never comes back (days).
    backstop_ttl_seconds: int = 3 * 24 * 3600
    storage_size: str | None = None
    storage_class_name: str | None = None
    # The provider gateway this class's agents call models through (MiraRun
    # ADR-045 §5): its root and the default connection. The workload's model
    # token then lives on an in-memory volume at `model_token_dir`.
    model_gateway_url: str | None = None
    model_connection: str | None = None
    model_token_dir: str = "/run/miragen/model"
    # Plain settings every pod of this class starts with (e.g. MIRADESIGN_URL
    # for the engineer image). From the spoke's own configuration, never from
    # the hub; what the spoke sets itself wins; never a credential.
    env: Mapping[str, str] = field(default_factory=dict)


def env_problem(env: Mapping[str, Any]) -> str | None:
    """Why this environment may not go into a pod's spec, or None."""
    for key, value in env.items():
        if not isinstance(key, str) or not _ENV_NAME.fullmatch(key):
            return f"'{key}' is not an environment variable name"
        if _CREDENTIAL_NAME.search(key):
            return f"'{key}' looks like a credential; credentials never go into a pod spec"
        if not isinstance(value, str):
            return f"'{key}' must be a string"
    return None


@dataclass(frozen=True)
class WorkloadEnvironment:
    """An agent's environment, checked (`spoke/resolve.py`)."""

    sha256: str
    network_level: str
    # The variables, as the shell reads them. Not secret, but not for a log.
    shell_file: str = field(repr=False)

    def marks(self, name: str, generation: int) -> EnvironmentMarks:
        """As the pods of this generation carry them."""
        return EnvironmentMarks(self.sha256, self.network_level,
                                environment_configmap_name(name, generation, self.sha256))


@dataclass(frozen=True)
class EnvironmentMarks:
    """What a pod, or a template, says about its environment."""

    sha256: str | None
    network_level: str | None
    configmap: str | None

    @property
    def mounted_sha256(self) -> str | None:
        """The hash, if the volume that goes with it is there too."""
        fits = self.sha256 and (self.configmap or "").endswith("-" + self.sha256[:16])
        return self.sha256 if fits else None


@dataclass(frozen=True)
class Workload:
    name: str
    namespace: str
    workload_class: str
    template: WorkloadTemplate
    profile_yaml: str
    generation: int
    running: bool
    internal_token: str
    labels: Mapping[str, str] = field(default_factory=dict)
    annotations: Mapping[str, str] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    deadline_seconds: int | None = None
    environment: WorkloadEnvironment | None = None

    @property
    def marks(self) -> EnvironmentMarks | None:
        return self.environment and self.environment.marks(self.name, self.generation)

    def __post_init__(self) -> None:
        for value, what in ((self.name, "name"), (self.namespace, "namespace")):
            if not _DNS1123.fullmatch(value):
                raise SpawnOperationFailed(f"{what} '{value}' is not a Kubernetes name")
        if self.workload_class not in WORKLOAD_CLASSES:
            raise SpawnOperationFailed(f"unknown workload class '{self.workload_class}'")
        for env in (self.env, self.template.env):
            problem = env_problem(env)
            if problem is not None:
                raise SpawnOperationFailed(problem)
        if self.workload_class == "persistent" and not self.template.storage_size:
            raise SpawnOperationFailed("a persistent workload needs storage_size in its template")
        if self.deadline_seconds is not None and self.deadline_seconds < 1:
            raise SpawnOperationFailed("the deadline has already passed")


@dataclass(frozen=True)
class WorkloadStatus:
    """What the cluster says, as the spoke will report it (a claim)."""

    phase: str  # absent, pending, running, stopped, succeeded, failed
    generation: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    oom_killed: bool | None = None
    pod_uid: str | None = None
    pod_ip: str | None = None
    unit_uid: str | None = None  # the Job's or StatefulSet's
    reason: str | None = None
    # An ephemeral workload's pods that are not its Job's own and have not
    # ended, by name: deleting a Job does not wait for its pod.
    earlier_pods: tuple[str, ...] = ()
    # Read from the pod itself. None: it has no environment, or there is no pod.
    environment: EnvironmentMarks | None = None

    @property
    def terminal(self) -> bool:
        return self.phase in ("succeeded", "failed")


@dataclass(frozen=True)
class Found:
    """What the cluster has under a workload's name, whoever owns it. A pod
    stays in the list while it shuts down, and for as long as its node does
    not answer."""

    kind: str
    name: str
    unit: dict | None = None     # the Job or StatefulSet
    profile: dict | None = None  # the profile's ConfigMap, which is deleted last
    pods: Sequence[dict] = ()

    @property
    def uid(self) -> str | None:
        return self.unit["metadata"]["uid"] if self.unit is not None else None

    @property
    def environment(self) -> EnvironmentMarks | None:
        """The environment that the unit's pods get."""
        return _template_marks(self.unit)

    @property
    def generation(self) -> int | None:
        return _generation(self.unit)

    @property
    def left(self) -> str | None:
        """What a deletion waits for, in words, None for nothing."""
        if self.pods:
            return _waiting_for(self.pods)
        return f"waiting for {self.kind}/{self.name} to go" if self.unit is not None else None

    def label(self, key: str) -> dict[str, str | None]:
        """The label's value on each object that is there."""
        found = {f"{self.kind}/{self.name}": self.unit,
                 f"configmaps/{profile_configmap_name(self.name)}": self.profile,
                 **{f"pods/{pod['metadata']['name']}": pod for pod in self.pods}}
        return {what: (item["metadata"].get("labels") or {}).get(key)
                for what, item in found.items() if item is not None}


@dataclass(frozen=True)
class ManagedWorkload:
    name: str
    namespace: str
    workload_class: str
    labels: Mapping[str, str]
    annotations: Mapping[str, str]
    uid: str
    has_environment: bool = False


def profile_configmap_name(name: str) -> str:
    return f"{name}-profile"


def environment_configmap_name(name: str, generation: int, sha256: str) -> str:
    """One for each generation: a pod never reads what a later one was given."""
    return f"{ENVIRONMENT_PREFIX}{name}-{generation}-{sha256[:16]}"


class KubernetesWorkloadDriver:
    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        auth: httpx.Auth | None = None,
        transport: httpx.BaseTransport | None = None,
        verify: str | bool = True,
        timeout: float = 30.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if (token is None) == (auth is None):
            raise ValueError("pass exactly one of token and auth")
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={} if token is None else {"Authorization": f"Bearer {token}"},
            auth=auth,
            transport=transport,
            verify=verify if transport is None else True,
            timeout=timeout,
        )
        self._monotonic = monotonic
        self._failing_since: float | None = None

    @classmethod
    def from_incluster_config(cls, *, timeout: float = 30.0) -> KubernetesWorkloadDriver:
        import os

        try:
            auth = ServiceAccountTokenAuth(_INCLUSTER_DIR / "token")
            ca_path = _INCLUSTER_DIR / "ca.crt"
            if not ca_path.exists():
                raise FileNotFoundError(str(ca_path))
        except OSError as exc:
            raise InClusterConfigUnavailable(
                "not running inside a Kubernetes pod with a mounted ServiceAccount token"
            ) from exc
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "")
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        if not host:
            raise InClusterConfigUnavailable("KUBERNETES_SERVICE_HOST is not set")
        return cls(base_url=f"https://{host}:{port}", auth=auth, verify=str(ca_path),
                   timeout=timeout)

    # -- the API server ---------------------------------------------------------

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            self._failed()
            raise SpawnOperationFailed(str(exc)) from exc
        # Unreachable, unauthenticated or erroring: the API itself is down
        # for this spoke. Any other answer, a 404 or 409 included, is not.
        if response.status_code == 401 or response.status_code >= 500:
            self._failed()
        else:
            self._failing_since = None
        return response

    def _failed(self) -> None:
        if self._failing_since is None:
            self._failing_since = self._monotonic()

    def failing_for(self) -> float:
        """Seconds the API server has failed every call, 0 while it answers.
        Per-item errors are contained, so the spoke reads this to notice an
        outage that never reaches its loop (miragen#224)."""
        if self._failing_since is None:
            return 0.0
        return self._monotonic() - self._failing_since

    def probe(self) -> None:
        """One cheap call (`GET /version`) to learn whether the API answers
        now. The outage clock only moves when calls are made, so an idle
        spoke's last failure could be long stale: an answer clears it, a
        failure keeps it running."""
        try:
            self._request("GET", "/version")
        except SpawnOperationFailed:
            pass

    def _expect(self, response: httpx.Response, ok: tuple[int, ...], what: str) -> httpx.Response:
        if response.status_code not in ok:
            raise SpawnOperationFailed(f"{what} failed: {response.status_code} {response.text}")
        return response

    @staticmethod
    def _path(namespace: str, kind: str, name: str = "") -> str:
        group = {
            "configmaps": "/api/v1",
            "pods": "/api/v1",
            "persistentvolumeclaims": "/api/v1",
            "jobs": "/apis/batch/v1",
            "statefulsets": "/apis/apps/v1",
        }[kind]
        return f"{group}/namespaces/{namespace}/{kind}" + (f"/{name}" if name else "")

    def _get(self, namespace: str, kind: str, name: str) -> dict | None:
        response = self._request("GET", self._path(namespace, kind, name))
        if response.status_code == 404:
            return None
        return self._expect(response, (200,), f"reading {kind}/{name}").json()

    def _delete(self, namespace: str, kind: str, name: str, uid: str | None = None) -> None:
        """With a uid, only that very object: another one of the name is a 409."""
        options: dict[str, Any] = {"apiVersion": "v1", "kind": "DeleteOptions",
                                   "propagationPolicy": "Background"}
        if uid is not None:
            options["preconditions"] = {"uid": uid}
        response = self._request("DELETE", self._path(namespace, kind, name), json=options)
        self._expect(response, (200, 202, 404), f"deleting {kind}/{name}")

    def _create(self, namespace: str, kind: str, body: dict) -> str:
        """The uid of what was made."""
        response = self._request("POST", self._path(namespace, kind), json=body)
        what = f"creating {kind}/{body['metadata']['name']}"
        return self._expect(response, (200, 201), what).json()["metadata"]["uid"]

    def _list(self, namespace: str, kind: str, selector: str) -> list[dict]:
        response = self._request(
            "GET", self._path(namespace, kind), params={"labelSelector": selector}
        )
        return self._expect(response, (200,), f"listing {kind}").json().get("items") or []

    # -- rendering --------------------------------------------------------------

    @staticmethod
    def _labels(workload: Workload) -> dict[str, str]:
        return {
            **dict(workload.labels),
            MANAGED_BY: MANAGED_BY_VALUE,
            WORKLOAD_LABEL: workload.name,
        }

    @staticmethod
    def _annotations(workload: Workload) -> dict[str, str]:
        return {
            **dict(workload.annotations),
            GENERATION_ANNOTATION: str(workload.generation),
            "miragen.io/workload-class": workload.workload_class,
        }

    def _pod_metadata(self, workload: Workload) -> dict:
        labels, annotations = self._labels(workload), self._annotations(workload)
        if workload.environment is not None:
            labels[NETWORK_LEVEL_LABEL] = workload.environment.network_level
            annotations[ENVIRONMENT_HASH_ANNOTATION] = workload.environment.sha256
        return {"labels": labels, "annotations": annotations}

    def _pod_spec(self, workload: Workload, *, restart_policy: str) -> dict:
        template = workload.template
        env = {
            **dict(template.env),
            **dict(workload.env),
            "AGENT_PROFILE": f"{PROFILE_DIR}/{PROFILE_KEY}",
            _INTERNAL_TOKEN_ENV: workload.internal_token,
        }
        if template.model_gateway_url:
            env["MIRAGEN_MODEL_GATEWAY_URL"] = template.model_gateway_url
            env["MIRAGEN_MODEL_TOKEN_DIR"] = template.model_token_dir
            if template.model_connection:
                env["MIRAGEN_MODEL_CONNECTION"] = template.model_connection
        mounts = [
            {
                "name": "profile",
                "mountPath": f"{PROFILE_DIR}/{PROFILE_KEY}",
                "subPath": PROFILE_KEY,
                "readOnly": True,
            }
        ]
        if workload.workload_class == "persistent":
            mounts.append({"name": "state", "mountPath": STATE_DIR})
        if template.model_gateway_url:
            # The model token's only home: memory, never the node's disk.
            mounts.append({"name": "model-token", "mountPath": template.model_token_dir})
        if workload.environment is not None:
            env[FILE_ENV] = f"{ENVIRONMENT_DIR}/{SHELL_FILE_KEY}"
            mounts.append({"name": ENVIRONMENT_VOLUME, "mountPath": ENVIRONMENT_DIR,
                           "readOnly": True})
        container_security = {
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
            "runAsNonRoot": True,
        }
        resources: dict[str, Any] = {}
        if template.requests:
            resources["requests"] = dict(template.requests)
        if template.limits:
            resources["limits"] = dict(template.limits)
        container = {
            "name": CONTAINER,
            "image": template.image,
            "ports": [{"containerPort": AGENT_PORT}],
            "env": [{"name": key, "value": value} for key, value in sorted(env.items())],
            "resources": resources,
            "securityContext": container_security,
            "volumeMounts": mounts,
        }
        spec: dict[str, Any] = {
            "restartPolicy": restart_policy,
            "automountServiceAccountToken": False,
            "serviceAccountName": template.service_account_name,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": template.run_as_user,
                "runAsGroup": template.run_as_group,
                "fsGroup": template.fs_group,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [container],
            "volumes": [
                {
                    "name": "profile",
                    "configMap": {
                        "name": profile_configmap_name(workload.name),
                        "items": [{"key": PROFILE_KEY, "path": PROFILE_KEY}],
                    },
                }
            ],
        }
        if template.model_gateway_url:
            spec["volumes"].append({"name": "model-token",
                                    "emptyDir": {"medium": "Memory", "sizeLimit": "1Mi"}})
        if workload.environment is not None:
            # Not optional: without it the pod waits, and nothing in it starts.
            spec["volumes"].append({
                "name": ENVIRONMENT_VOLUME,
                "configMap": {
                    "name": environment_configmap_name(
                        workload.name, workload.generation, workload.environment.sha256),
                    "items": [{"key": SHELL_FILE_KEY, "path": SHELL_FILE_KEY}],
                    "defaultMode": 0o444,
                },
            })
        if template.runtime_class_name:
            spec["runtimeClassName"] = template.runtime_class_name
        if template.node_selector:
            spec["nodeSelector"] = dict(template.node_selector)
        if template.tolerations:
            spec["tolerations"] = [dict(t) for t in template.tolerations]
        if workload.workload_class == "persistent":
            # An empty volume hides the image's state directories; recreate
            # them as the agent's user before it starts.
            spec["initContainers"] = [
                {
                    "name": "state-dirs",
                    "image": template.image,
                    "command": ["mkdir", "-p", *(f"{STATE_DIR}/{d}" for d in _STATE_SUBDIRS)],
                    "securityContext": container_security,
                    "volumeMounts": [{"name": "state", "mountPath": STATE_DIR}],
                }
            ]
        return spec

    def render_configmap(self, workload: Workload) -> dict:
        return {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": profile_configmap_name(workload.name),
                "labels": self._labels(workload),
                "annotations": self._annotations(workload),
            },
            "data": {PROFILE_KEY: workload.profile_yaml},
        }

    def render_job(self, workload: Workload) -> dict:
        labels = self._labels(workload)
        spec: dict[str, Any] = {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": workload.template.backstop_ttl_seconds,
            "template": {
                "metadata": self._pod_metadata(workload),
                "spec": self._pod_spec(workload, restart_policy="Never"),
            },
        }
        if workload.deadline_seconds is not None:
            spec["activeDeadlineSeconds"] = workload.deadline_seconds
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": workload.name,
                "labels": labels,
                "annotations": self._annotations(workload),
            },
            "spec": spec,
        }

    def render_statefulset(self, workload: Workload) -> dict:
        labels = self._labels(workload)
        claim: dict[str, Any] = {
            "metadata": {"name": "state", "labels": labels},
            "spec": {
                "accessModes": ["ReadWriteOnce"],
                "resources": {"requests": {"storage": workload.template.storage_size}},
            },
        }
        if workload.template.storage_class_name:
            claim["spec"]["storageClassName"] = workload.template.storage_class_name
        return {
            "apiVersion": "apps/v1",
            "kind": "StatefulSet",
            "metadata": {
                "name": workload.name,
                "labels": labels,
                "annotations": self._annotations(workload),
            },
            "spec": {
                "replicas": 1 if workload.running else 0,
                "serviceName": workload.name,
                "selector": {"matchLabels": {WORKLOAD_LABEL: workload.name}},
                "template": {
                    "metadata": self._pod_metadata(workload),
                    "spec": self._pod_spec(workload, restart_policy="Always"),
                },
                "volumeClaimTemplates": [claim],
                "persistentVolumeClaimRetentionPolicy": {
                    "whenDeleted": "Retain",
                    "whenScaled": "Retain",
                },
            },
        }

    # -- operations -------------------------------------------------------------

    def _put_configmap(self, workload: Workload, found: Found) -> None:
        """Make it, or overwrite the one that was `found`: with a uid in it,
        the API server changes only that very object."""
        body = self.render_configmap(workload)
        if found.profile is None:
            self._create(workload.namespace, "configmaps", body)
            return
        name = body["metadata"]["name"]
        body["metadata"]["uid"] = found.profile["metadata"]["uid"]
        response = self._request("PUT", self._path(workload.namespace, "configmaps", name),
                                 json=body)
        self._expect(response, (200,), f"writing configmaps/{name}")

    def put_environment(self, namespace: str, unit: dict, workload_class: str,
                        generation: int, environment: WorkloadEnvironment) -> None:
        """The ConfigMap that the pods of `unit` mount. The unit owns it, so it
        goes when the unit goes, whoever deletes that. It can't be changed: one
        that is there is right, or this fails."""
        metadata = unit["metadata"]
        api_version, kind = (("batch/v1", "Job") if workload_class == "ephemeral"
                             else ("apps/v1", "StatefulSet"))
        name = environment_configmap_name(metadata["name"], generation, environment.sha256)
        body = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": name,
                "labels": dict(metadata.get("labels") or {}),
                "annotations": {GENERATION_ANNOTATION: str(generation),
                                ENVIRONMENT_HASH_ANNOTATION: environment.sha256},
                "ownerReferences": [{"apiVersion": api_version, "kind": kind,
                                     "name": metadata["name"], "uid": metadata["uid"]}],
            },
            "immutable": True,
            "data": {SHELL_FILE_KEY: environment.shell_file},
        }
        response = self._request("POST", self._path(namespace, "configmaps"), json=body)
        if response.status_code in (200, 201):
            return
        if response.status_code != 409:
            # Not the answer's text, which may repeat what was sent.
            raise SpawnOperationFailed(
                f"creating configmaps/{name} failed: {response.status_code}")
        there = self._get(namespace, "configmaps", name)
        if (there is None or there.get("immutable") is not True or there.get("data") != body["data"]
                or _owners(there) != [metadata["uid"]]):
            raise SpawnOperationFailed(f"configmaps/{name} is there and is not this workload's")

    def has_file(self, namespace: str, found: Found) -> bool:
        """Whether the ConfigMap that the unit's pods mount is there, its own."""
        marks = found.environment
        there = self._get(namespace, "configmaps", marks.configmap) if (
            marks is not None and marks.configmap) else None
        return there is not None and _owners(there) == [found.uid]

    def clear_environments(self, namespace: str, name: str) -> bool:
        """Delete the ConfigMaps of a StatefulSet's earlier environments that no
        pod has mounted. True when none is left to look for."""
        unit = self._get(namespace, "statefulsets", name)
        if unit is None:
            return True  # they go with it
        current = _template_marks(unit)
        earlier = [item["metadata"] for item in self._list(
                       namespace, "configmaps", f"{WORKLOAD_LABEL}={name}")
                   if item["metadata"]["name"].startswith(ENVIRONMENT_PREFIX)
                   and (current is None or item["metadata"]["name"] != current.configmap)]
        if not earlier:
            return True
        if not _seen(unit):
            return False  # its controller may still make a pod of the earlier one
        mounted = {marks.configmap for pod in self._pods(namespace, name)
                   if (marks := environment_marks(pod)) is not None}
        for metadata in earlier:
            if metadata["name"] not in mounted:
                self._delete(namespace, "configmaps", metadata["name"], metadata["uid"])
        return not any(metadata["name"] in mounted for metadata in earlier)

    def apply(self, workload: Workload, found: Found | None = None) -> str | None:
        """Make the cluster match this generation. Idempotent: applying the
        generation that is already there changes nothing, so a lease the hub
        offers again is safe to apply again. Only what was `found` is changed
        or replaced: if something came since, this fails. The uid of the Job
        that is there now, if there is one."""
        if found is None:
            found = self.look(workload.namespace, workload.name, workload.workload_class)
        if workload.workload_class == "ephemeral":
            return self._apply_job(workload, found)
        self._apply_statefulset(workload, found)
        return None

    def _apply_job(self, workload: Workload, found: Found) -> str | None:
        if not workload.running:
            self.delete(workload.namespace, workload.name, "ephemeral", found)
            return None
        existing = found.unit
        if existing is not None:
            annotations = (existing.get("metadata") or {}).get("annotations") or {}
            if (annotations.get(GENERATION_ANNOTATION) == str(workload.generation)
                    and found.environment == workload.marks):
                self._put_environment_of(workload, existing)
                return found.uid
        if workload.marks is not None:
            # Before the earlier Job goes: with another object under that name,
            # the new one's pod would wait for good.
            taken = self._get(workload.namespace, "configmaps", workload.marks.configmap)
            if taken is not None and _owners(taken) != [found.uid]:
                raise SpawnOperationFailed(
                    f"configmaps/{workload.marks.configmap} is there and is not this workload's")
        if existing is not None:
            # A Job's pod template is immutable: a new generation replaces it.
            self._delete(workload.namespace, "jobs", workload.name, found.uid)
        self._put_configmap(workload, found)
        body = self.render_job(workload)
        uid = self._create(workload.namespace, "jobs", body)
        # Only now, because the Job is its owner. Until it is there, the pod
        # waits. If this fails, the next offer of the generation does it.
        self._put_environment_of(workload, _made(body, uid))
        return uid

    def _put_environment_of(self, workload: Workload, unit: dict) -> None:
        if workload.environment is not None:
            self.put_environment(workload.namespace, unit, workload.workload_class,
                                 workload.generation, workload.environment)

    def _apply_statefulset(self, workload: Workload, found: Found) -> None:
        existing = found.unit
        if existing is not None and workload.running:
            # First: if this fails, everything is as it was.
            self._put_environment_of(workload, existing)
        self._put_configmap(workload, found)
        body = self.render_statefulset(workload)
        if existing is None:
            if workload.environment is None or not workload.running:
                self._create(workload.namespace, "statefulsets", body)
                return
            # No pod before its environment is there. A StatefulSet does not
            # replace a pod that never got ready, so one that waits for a
            # ConfigMap could be in the way of the next generation.
            waiting = {**body, "spec": {**body["spec"], "replicas": 0}}
            made = _made(waiting, self._create(workload.namespace, "statefulsets", waiting))
            self._put_environment_of(workload, made)
            self._patch_statefulset(workload.namespace, replace(found, unit=made),
                                    {"/spec/replicas": 1})
            return
        annotations = (existing.get("metadata") or {}).get("annotations") or {}
        if (
            annotations.get(GENERATION_ANNOTATION) == str(workload.generation)
            and (existing.get("spec") or {}).get("replicas") == body["spec"]["replicas"]
            and found.environment == workload.marks
        ):
            return
        # The template whole, never merged: what the new one leaves out (a pod
        # label, a node selector, the RuntimeClass) must not stay.
        self._patch_statefulset(workload.namespace, found, {
            "/metadata/labels": body["metadata"]["labels"],
            "/metadata/annotations": {**annotations, **body["metadata"]["annotations"]},
            "/spec/replicas": body["spec"]["replicas"],
            "/spec/template": body["spec"]["template"],
        })

    def _patch_statefulset(self, namespace: str, found: Found, values: dict[str, Any]) -> None:
        response = self._request(
            "PATCH",
            self._path(namespace, "statefulsets", found.name),
            # Nothing is changed if the first one does not hold. `add` on a
            # member that is there replaces it.
            json=[{"op": "test", "path": "/metadata/uid", "value": found.uid},
                  *({"op": "add", "path": path, "value": value}
                    for path, value in values.items())],
            headers={"Content-Type": "application/json-patch+json"},
        )
        self._expect(response, (200,), f"patching statefulset/{found.name}")

    def stop_as_it_is(self, namespace: str, found: Found, generation: int,
                      annotations: Mapping[str, str]) -> None:
        """Stop a persistent workload that this spoke may no longer start: no
        pod, and everything else left as it was."""
        if found.unit is None:
            return
        known = found.unit["metadata"].get("annotations") or {}
        self._patch_statefulset(namespace, found, {
            "/metadata/annotations": {
                **known, **annotations, GENERATION_ANNOTATION: str(generation)},
            "/spec/replicas": 0,
        })

    def delete(self, namespace: str, name: str, workload_class: str, found: Found, *,
               volumes: bool = False) -> None:
        """Only what was `found`: one that came since is left for the next
        look, which starts anew. But the volume goes by its name, whoever's it
        is: the spoke's role does not let it look at volumes."""
        if found.unit is not None:
            self._delete(namespace, "jobs" if workload_class == "ephemeral" else "statefulsets",
                         name, found.uid)
        if volumes and workload_class != "ephemeral":
            self._delete(namespace, "persistentvolumeclaims", f"state-{name}-0")
        if found.profile is not None:
            self._delete(namespace, "configmaps", profile_configmap_name(name),
                         found.profile["metadata"]["uid"])

    def _pods(self, namespace: str, name: str) -> list[dict]:
        return self._list(namespace, "pods", f"{WORKLOAD_LABEL}={name}")

    def look(self, namespace: str, name: str, workload_class: str, *, pods: bool = True) -> Found:
        kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
        return Found(kind, name, unit=self._get(namespace, kind, name),
                     profile=self._get(namespace, "configmaps", profile_configmap_name(name)),
                     pods=self._pods(namespace, name) if pods else ())

    def live_pods(self, namespace: str, name: str) -> tuple[str, ...]:
        """The workload's pods that have not ended, by name, whichever Job
        they belong to. A Job can outlast its deletion too."""
        return tuple(pod["metadata"]["name"] for pod in self._pods(namespace, name)
                     if not _ended(pod))

    def status(self, namespace: str, name: str, workload_class: str) -> WorkloadStatus:
        kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
        unit = self._get(namespace, kind, name)
        pods = self._pods(namespace, name)
        earlier: tuple[str, ...] = ()
        if workload_class == "ephemeral":
            pods, others = _by_job(pods, unit)
            earlier = tuple(pod["metadata"]["name"] for pod in others if not _ended(pod))
        if unit is None:
            return WorkloadStatus(phase="absent", earlier_pods=earlier)
        generation = _generation(unit)
        waits: str | None = None
        if workload_class == "persistent" and (unit.get("spec") or {}).get("replicas", 0):
            # A changed StatefulSet keeps its pod until the controller has
            # seen the change and the pod has shut down. Until then nothing
            # of this generation runs, however ready that pod is.
            own = [pod for pod in pods if _generation(pod) == generation and not _going(pod)]
            waits = _waiting_for(pods) if pods and not own else None
            pods = own
        pod = pods[0] if pods else None
        pod_uid = (pod or {}).get("metadata", {}).get("uid")
        pod_ip = (pod or {}).get("status", {}).get("podIP")
        container = _container_state(pod)
        if workload_class == "ephemeral":
            status = unit.get("status") or {}
            if status.get("succeeded"):
                phase = "succeeded"
            elif status.get("failed"):
                phase = "failed"
            elif container.get("running") is not None:
                phase = "running"
            else:
                phase = "pending"
        else:
            if (unit.get("spec") or {}).get("replicas", 0) == 0:
                waits = _stopping(unit, pods)
                phase = "stopping" if waits else "stopped"
            else:
                phase = "running" if _ready(pod) else "pending"
        terminated = container.get("terminated") or {}
        exit_code = terminated.get("exitCode")
        reason = (
            (terminated.get("reason") or _job_failure_reason(unit)) if phase == "failed"
            else waits
        )
        return WorkloadStatus(
            phase=phase,
            generation=generation,
            started_at=(container.get("running") or terminated).get("startedAt"),
            finished_at=terminated.get("finishedAt"),
            exit_code=exit_code if isinstance(exit_code, int) else None,
            oom_killed=(terminated.get("reason") == "OOMKilled") if terminated else None,
            pod_uid=pod_uid,
            pod_ip=pod_ip,
            unit_uid=unit["metadata"]["uid"],
            reason=reason,
            earlier_pods=earlier,
            environment=environment_marks(pod),
        )

    def endpoint(self, namespace: str, name: str) -> str | None:
        """Where the workload's agent answers, of whichever generation: to
        read what it did, or to end it. Work goes to `work_endpoint`."""
        return _address(self._reachable(namespace, name))

    def work_endpoint(self, namespace: str, name: str, workload_class: str,
                      generation: int | None) -> str | None:
        """Where work meant for `generation` goes; None while no pod of it
        takes any. Without a generation, the unit's own counts.

        The pod itself must say so: a StatefulSet's old pod runs on after the
        change, with the same address and token as before. The ConfigMap must
        agree, because it is written before the unit: when the unit could not
        be changed, it holds a profile that no pod was started for."""
        if generation is None:
            kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
            generation = _generation(self._get(namespace, kind, name))
        profile = self._get(namespace, "configmaps", profile_configmap_name(name))
        if generation is None or _generation(profile) != generation:
            return None
        return _address([pod for pod in self._reachable(namespace, name)
                         if _generation(pod) == generation and not _going(pod)])

    def _reachable(self, namespace: str, name: str) -> list[dict]:
        pods = self._pods(namespace, name)
        if any(_controller(pod).get("kind") != "StatefulSet" for pod in pods):
            pods, _ = _by_job(pods, self._get(namespace, "jobs", name))
        return pods

    def unit(self, namespace: str, name: str, workload_class: str) -> dict | None:
        """The Job or StatefulSet, whoever owns it."""
        return self._get(
            namespace, "jobs" if workload_class == "ephemeral" else "statefulsets", name)

    @staticmethod
    def token_of(unit: dict | None) -> str | None:
        """The agent API guard the spoke set, read back from the unit's own
        spec, so a restarted spoke can still reach agents it started."""
        if unit is None:
            return None
        spec = unit["spec"]["template"]["spec"]
        for item in spec["containers"][0].get("env") or []:
            if item.get("name") == _INTERNAL_TOKEN_ENV:
                return item.get("value")
        return None

    def runtime_class(self, namespace: str, name: str, workload_class: str) -> str | None:
        """The RuntimeClass the unit's own pod template names, or None."""
        kind = "jobs" if workload_class == "ephemeral" else "statefulsets"
        unit = self._get(namespace, kind, name)
        return unit["spec"]["template"]["spec"].get("runtimeClassName") if unit else None

    def profile_yaml(self, namespace: str, name: str) -> str | None:
        """The profile the unit's agent runs, as its ConfigMap holds it."""
        configmap = self._get(namespace, "configmaps", profile_configmap_name(name))
        value = ((configmap or {}).get("data") or {}).get(PROFILE_KEY)
        return value if isinstance(value, str) else None

    def list_managed(self, namespace: str) -> list[ManagedWorkload]:
        selector = f"{MANAGED_BY}={MANAGED_BY_VALUE}"
        found: list[ManagedWorkload] = []
        for kind, workload_class in (("jobs", "ephemeral"), ("statefulsets", "persistent")):
            for item in self._list(namespace, kind, selector):
                metadata = item.get("metadata") or {}
                found.append(
                    ManagedWorkload(
                        name=metadata.get("name", ""),
                        namespace=namespace,
                        workload_class=workload_class,
                        labels=dict(metadata.get("labels") or {}),
                        annotations=dict(metadata.get("annotations") or {}),
                        uid=metadata["uid"],
                        has_environment=_template_marks(item) is not None,
                    )
                )
        return found


def _generation(item: dict | None) -> int | None:
    """The generation an object was made for, as the spoke wrote it there. A
    pod has it from the template it was started from."""
    value = (((item or {}).get("metadata") or {}).get("annotations") or {}).get(
        GENERATION_ANNOTATION)
    return int(value) if value and value.isdigit() else None


def environment_marks(item: dict | None) -> EnvironmentMarks | None:
    """The marks of a pod or a pod template, None when it has none of them."""
    metadata = (item or {}).get("metadata") or {}
    volumes = ((item or {}).get("spec") or {}).get("volumes") or []
    names = [(volume.get("configMap") or {}).get("name") or "" for volume in volumes]
    marks = EnvironmentMarks(
        sha256=(metadata.get("annotations") or {}).get(ENVIRONMENT_HASH_ANNOTATION),
        network_level=(metadata.get("labels") or {}).get(NETWORK_LEVEL_LABEL),
        configmap=next((name for name in names if name.startswith(ENVIRONMENT_PREFIX)), None))
    return None if marks == EnvironmentMarks(None, None, None) else marks


def _template_marks(unit: dict | None) -> EnvironmentMarks | None:
    return environment_marks(((unit or {}).get("spec") or {}).get("template"))


def _owners(item: dict) -> list[str | None]:
    return [owner.get("uid") for owner in item["metadata"].get("ownerReferences") or []]


def _made(body: dict, uid: str) -> dict:
    """What was sent, with the uid it got."""
    return {**body, "metadata": {**body["metadata"], "uid": uid}}


def _seen(unit: dict) -> bool:
    """Whether the controller has seen the unit's spec as it is now."""
    seen = (unit.get("status") or {}).get("observedGeneration") or 0
    return seen >= (unit["metadata"].get("generation") or 0)


def _going(pod: dict) -> bool:
    return bool((pod.get("metadata") or {}).get("deletionTimestamp"))


def _ready(pod: dict | None) -> bool:
    conditions = ((pod or {}).get("status") or {}).get("conditions") or []
    return any(item.get("type") == "Ready" and item.get("status") == "True"
               for item in conditions)


def _address(pods: Sequence[dict]) -> str | None:
    for pod in pods:
        status = pod.get("status") or {}
        if status.get("podIP") and status.get("phase") == "Running":
            return f"http://{status['podIP']}:{AGENT_PORT}"
    return None


def _waiting_for(pods: Sequence[dict]) -> str:
    names = sorted(pod["metadata"]["name"] for pod in pods)
    more = f" and {len(names) - 1} more" if len(names) > 1 else ""
    return f"waiting for pod {names[0]}{more} to go"


def _stopping(unit: dict, pods: Sequence[dict]) -> str | None:
    """Why a StatefulSet without replicas has not stopped yet, None when it
    has. Scaling down does not wait for the pod, which stays in the list while
    it shuts down and for as long as its node does not answer. Until the
    controller has seen the new spec, it may still make one."""
    if pods:
        return _waiting_for(pods)
    if not _seen(unit):
        return "waiting for the controller to scale down"
    return None


def _controller(pod: dict) -> dict:
    """The owner that made the pod and looks after it, {} without one."""
    for owner in (pod.get("metadata") or {}).get("ownerReferences") or []:
        if owner.get("controller"):
            return owner
    return {}


def _by_job(pods: Sequence[dict], job: dict | None) -> tuple[list[dict], list[dict]]:
    """The Job's own pods, and the others. By the Job's uid: every generation
    has a Job of the same name, and a pod is marked as going only some time
    after its Job was deleted."""
    uid = ((job or {}).get("metadata") or {}).get("uid")
    own: list[dict] = []
    others: list[dict] = []
    for pod in pods:
        (own if uid and _controller(pod).get("uid") == uid else others).append(pod)
    return own, others


def _ended(pod: dict) -> bool:
    """All its containers have terminated, and none starts again."""
    return (pod.get("status") or {}).get("phase") in ("Succeeded", "Failed")


def _container_state(pod: dict | None) -> dict:
    if not pod:
        return {}
    statuses = (pod.get("status") or {}).get("containerStatuses") or []
    for item in statuses:
        if item.get("name") == CONTAINER:
            return item.get("state") or {}
    return {}


def _job_failure_reason(job: dict) -> str | None:
    for condition in (job.get("status") or {}).get("conditions") or []:
        if condition.get("type") == "Failed" and condition.get("status") == "True":
            return condition.get("reason")
    return None
