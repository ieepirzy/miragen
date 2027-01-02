"""The spoke's own configuration: where its hub is, and what it will run.

This file is mounted into the spoke by the cluster's GitOps. It is the
local allowlist of ADR-045 §4: the hub can only have a spoke run something in
a namespace, of a workload class and for a tenant this file allows, and only
with the images and templates this file names. What runs already it can stop
and delete in every namespace named here, also for a tenant that was taken
off (docs/design/spoke-pull-mode.md §3). Nothing here ever comes from the hub.

    hub:
      url: https://hub.example            # the MiraRun hub, reached outbound
      token_file: /var/run/spoke/token    # the spoke's credential, read once
    poll:
      wait_seconds: 25                    # the hub's long-poll on each claim (<= 25)
      interval_seconds: 5
      max_backoff_seconds: 60
      kube_outage_exit_seconds: 300       # exit, so the kubelet restarts us
      hub_unauthorized_exit_seconds: 300  # likewise, re-reading token_file
      claim_limit: 8
    images:                               # every image a template may use
      - registry.example/miragen@sha256:<digest>
    classes:                              # one pod template per class
      ephemeral:
        image: registry.example/miragen@sha256:<digest>
        service_account_name: agent-sandbox
        runtime_class_name: gvisor
        node_selector: {pool: agent}
        tolerations: [{key: class, operator: Equal, value: agent, effect: NoSchedule}]
        requests: {cpu: "1", memory: 2Gi}
        limits: {cpu: "2", memory: 4Gi}
      persistent:
        ...                               # the same, plus storage_size
        env: {SETTING: plain text}        # what every pod of the class starts with
        env_certificate_files:            # the same, from a mounted PEM file, as
          EXTRA_CA_B64: /etc/ca/ca.crt    #   base64: certificates only, read at start
      builder:                            # optional: a template of their own for the
        base: persistent                  #   agents named here, and for nobody else
        principals:
          - {organization: <tenant uuid>, principal: agent.profile.builder}
        network_label_keys: [access.mirarun.io/forge]  # labels only they may carry
        ...                               # the rest as in its base, nothing inherited
    namespaces:                           # what each namespace may run, and for whom
      agents-tenant-a:
        classes: [ephemeral]
        organizations: [<tenant uuid>]    # [] once it serves nobody any more
        runtime_class: gvisor             # every pod here must use this RuntimeClass
        edf:                              # what an EDF resolved here may name;
          presets: [mirarun-default]      # without this section, none resolves
          tool_servers:                   # MCP server URLs: exact, or a prefix
            - https://tools.example/mcp/  #   when the entry ends with "/"
          targets: [staging]
        environment:                      # agents here may have an environment
          levels: [closed]                #   (MiraRun ADR-066); without it, none may.
          classes: [persistent, builder]  # by the names above: those whose image
                                          #   gives the variables to the agent
    network_label_keys:                   # hub labels the spoke will set on a pod
      - access.mirarun.io/loimi
    network_label_names:                  # optional: what people read on the hub
      access.mirarun.io/forge: Source code
    heartbeat:                            # optional
      interval_seconds: 30
      address: spoke.example:8080         # shown by the hub, never dialled;
                                          # default: this pod's host name
"""

from __future__ import annotations

import base64
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import yaml

from miragen.daemon.spawn.kubernetes_workloads import (
    NETWORK_LEVEL_LABEL, WORKLOAD_CLASSES, WorkloadTemplate, env_problem,
)
from miragen.model_token import gateway_url_allowed

logger = logging.getLogger(__name__)

_DNS1123 = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_LABEL_KEY = re.compile(r"^([a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?/)?[A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?$")


# What may follow a prefix entry in a tool server URL: plain path segments. No
# `.` or `..` segment, escape, query or backslash, which a client or a server
# could read as a path outside the prefix.
_PLAIN_PATH = re.compile(r"(?!\.{1,2}(?:/|$))[A-Za-z0-9._~-]+(?:/(?!\.{1,2}(?:/|$))[A-Za-z0-9._~-]+)*/?")
# The labels the hub grants as an agent's accesses, and the longest name it
# takes for one.
ACCESS_PREFIX = "access.mirarun.io/"
MAX_ACCESS_NAME = 80
_TOP_KEYS = frozenset({"hub", "poll", "images", "classes", "namespaces", "network_label_keys",
                       "network_label_names",
                       "agent_timeout_seconds", "heartbeat"})
# A principal as the hub writes it on an intent, in full: never a pattern.
_PRINCIPAL = re.compile(r"[a-z0-9][a-z0-9-]*(\.[a-z0-9][a-z0-9-]*)+")
_NAMESPACE_KEYS = frozenset({"classes", "organizations", "edf", "runtime_class", "environment"})
_PRINCIPAL_CLASS_KEYS = ("base", "principals", "network_label_keys")
_EDF_KEYS = ("presets", "tool_servers", "targets")
# The network levels that are built (MiraRun ADR-066, decision 5).
_NETWORK_LEVELS = frozenset({"closed"})
_PLATFORM_LABELS = NETWORK_LEVEL_LABEL.partition("/")[0] + "/"


class SpokeConfigInvalid(Exception):
    """The spoke configuration is missing or unsafe."""


# Whole PEM certificates and the blank space between them, nothing else: a key
# (or any other text) in the file must never reach a pod's spec.
_CERTIFICATES = re.compile(
    rb"\s*(?:-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----\s*)+")
_MAX_CERTIFICATE_BYTES = 64 * 1024


def _certificate_env(where: str, raw: Any, env: dict[str, Any]) -> dict[str, str]:
    """`env_certificate_files`: each named file's certificates, as base64."""
    if not isinstance(raw, dict):
        raise SpokeConfigInvalid(f"{where} must be a mapping")
    values: dict[str, str] = {}
    for name, path in raw.items():
        if name in env:
            raise SpokeConfigInvalid(f"{where}: '{name}' is also set in env")
        if not isinstance(path, str) or not path.startswith("/"):
            raise SpokeConfigInvalid(f"{where}: '{name}' must name an absolute path")
        try:
            with open(path, "rb") as handle:
                pem = handle.read(_MAX_CERTIFICATE_BYTES + 1)
        except OSError as exc:
            # The pods of this class would fail one by one without it.
            raise SpokeConfigInvalid(f"{where}: cannot read '{path}': {exc.strerror}") from exc
        if len(pem) > _MAX_CERTIFICATE_BYTES or _CERTIFICATES.fullmatch(pem) is None:
            raise SpokeConfigInvalid(f"{where}: '{path}' must hold PEM certificates and nothing else")
        values[name] = base64.b64encode(pem).decode("ascii")
    return values


MAX_AGENT_TIMEOUT_SECONDS = 10.0
# More at once could not all be handled within their 60-second leases.
MAX_CLAIM_LIMIT = 8


@dataclass(frozen=True)
class EdfPolicy:
    """What an EDF resolved for a namespace may name (MiraRun ADR-050
    Decision 4). The hub cannot widen it: it comes from this file only. An
    EDF v1alpha1 names no image (the class template's image is the one
    that runs, and `images` already bounds that)."""

    presets: frozenset[str] = frozenset()
    tool_servers: tuple[str, ...] = ()
    targets: frozenset[str] = frozenset()

    def allows_tool_server(self, url: str) -> bool:
        return any(
            url == entry
            or (entry.endswith("/") and url.startswith(entry)
                and _PLAIN_PATH.fullmatch(url[len(entry):]) is not None)
            for entry in self.tool_servers
        )


@dataclass(frozen=True)
class EnvironmentPolicy:
    """What an agent's environment may ask for in a namespace (MiraRun
    ADR-066). A level is listed here once the namespace's network policies
    enforce it: the spoke only labels the pod. A class is listed here once its
    image reads the variables: an older one ignores them without a word."""

    levels: frozenset[str]
    classes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class NamespacePolicy:
    classes: frozenset[str]
    organizations: frozenset[UUID]
    # None: this namespace resolves no EDF at all (fails closed).
    edf: EdfPolicy | None = None
    # The RuntimeClass every pod rendered into this namespace must use (a
    # sandbox such as gVisor). None: not pinned here.
    runtime_class: str | None = None
    # None: no agent with an environment runs here.
    environment: EnvironmentPolicy | None = None


@dataclass(frozen=True)
class PrincipalClass:
    """A template for the agents it names and for nobody else. The hub never
    asks for one: it asks for `base`, and the spoke picks this by who the
    intent is for."""

    name: str
    base: str
    # (organization, principal): a principal is unique only within its tenant.
    principals: frozenset[tuple[UUID, str]]
    template: WorkloadTemplate
    # Labels only these agents may carry, besides the spoke's common ones.
    network_label_keys: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SpokeConfig:
    hub_url: str
    token_file: Path
    classes: dict[str, WorkloadTemplate]
    namespaces: dict[str, NamespacePolicy]
    images: frozenset[str]
    network_label_keys: frozenset[str] = frozenset()
    # For people, by label key. Never decides anything.
    network_label_names: dict[str, str] = field(default_factory=dict)
    principal_classes: tuple[PrincipalClass, ...] = ()
    interval_seconds: float = 5.0
    max_backoff_seconds: float = 60.0
    claim_limit: int = MAX_CLAIM_LIMIT
    wait_seconds: int = 25
    # How often the spoke re-reads the hub's open runs and their cursors.
    resync_seconds: float = 300.0
    # How long every Kubernetes API call may fail before the spoke exits
    # non-zero so the kubelet restarts it, instead of backing off forever.
    kube_outage_exit_seconds: float = 300.0
    # How long the hub may answer every call with 401 before the spoke exits
    # so a restart re-reads a rotated token file.
    hub_unauthorized_exit_seconds: float = 300.0
    # One agent request as a whole, its answer included. At most the 10
    # seconds one workload gets in a tick (loop.py).
    agent_timeout_seconds: float = MAX_AGENT_TIMEOUT_SECONDS
    # The heartbeat (MiraRun ADR-050 Decision 3): how often, and the address
    # it reports. None: the host name, as the spoke sees itself.
    heartbeat_seconds: float = 30.0
    heartbeat_address: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def token(self) -> str:
        try:
            value = self.token_file.read_text().strip()
        except OSError as exc:
            raise SpokeConfigInvalid(f"cannot read the spoke token file: {exc}") from exc
        if not value:
            raise SpokeConfigInvalid("the spoke token file is empty")
        return value

    def served_namespaces(self) -> list[dict[str, Any]]:
        """What the heartbeat reports: each namespace, its classes, and what
        its agents can be let through to."""
        return [
            {"namespace": name, "classes": sorted(policy.classes),
             **({"runtime_class": policy.runtime_class} if policy.runtime_class else {}),
             **({"environment": {"variables": True, "setup": False,
                                 "levels": sorted(policy.environment.levels),
                                 "classes": sorted(policy.environment.classes)}}
                if policy.environment else {}),
             "accesses": self._accesses(policy)}
            for name, policy in sorted(self.namespaces.items())
        ]

    def _accesses(self, policy: NamespacePolicy) -> list[dict[str, Any]]:
        """The grant labels a pod there may carry, as the hub offers them to
        people: the code after `ACCESS_PREFIX`, the name, and the only agents
        that can have it where a class keeps the label to its own. The hub's
        choice decides nothing: `label_keys_for` does, for every intent."""
        offered: dict[str, set[str] | None] = {key: None for key in self.network_label_keys}
        for own in self.principal_classes:
            principals = {principal for organization, principal in own.principals
                          if organization in policy.organizations}
            if own.base in policy.classes and principals:
                offered |= {key: principals for key in own.network_label_keys}
        out = []
        for key, only in sorted(offered.items()):
            code = key.removeprefix(ACCESS_PREFIX)
            if code == key or not _DNS1123.fullmatch(code):
                continue  # a label, but not one the hub has a code for
            name = self.network_label_names.get(key)
            out.append({"code": code, **({"name": name} if name else {}),
                        **({"principals": sorted(only)} if only is not None else {})})
        return out

    def takes_environments(self) -> bool:
        return any(policy.environment is not None for policy in self.namespaces.values())

    def no_environments(self, namespace: str, workload_class: str, organization_id: UUID,
                        principal: str | None) -> str | None:
        """Why this agent's pod can't be given an environment, None if it can."""
        policy = self.namespaces[namespace].environment
        if policy is None:
            return "this namespace runs no agent with an environment"
        own = self.principal_class(workload_class, organization_id, principal)
        name = own.name if own is not None else workload_class
        return None if name in policy.classes else (
            f"the image of class '{name}' is not known to take an environment")

    def principal_class(self, workload_class: str, organization_id: UUID,
                        principal: str | None) -> PrincipalClass | None:
        """The class of its own this agent has, if any."""
        for own in self.principal_classes:
            if own.base == workload_class and (organization_id, principal) in own.principals:
                return own
        return None

    def template_for(self, workload_class: str, organization_id: UUID,
                     principal: str | None) -> WorkloadTemplate | None:
        own = self.principal_class(workload_class, organization_id, principal)
        return own.template if own is not None else self.classes.get(workload_class)

    def label_keys_for(self, workload_class: str, organization_id: UUID,
                       principal: str | None) -> frozenset[str]:
        own = self.principal_class(workload_class, organization_id, principal)
        return self.network_label_keys | (own.network_label_keys if own else frozenset())

    def serves(self, namespace: str, organization_id: UUID) -> bool:
        return organization_id in self.namespaces[namespace].organizations

    def allows_ending(self, namespace: str, workload_class: str) -> str | None:
        """None when a workload may be stopped or deleted, if it is the
        intent's organization's own (`Spoke._not_theirs`): what this file no
        longer lets run must still be ended."""
        if namespace not in self.namespaces:
            return "namespace is not served by this spoke"
        if workload_class not in WORKLOAD_CLASSES:
            return f"class '{workload_class}' is not allowed in this namespace"
        return None

    def allows(self, namespace: str, workload_class: str, organization_id: UUID,
               principal: str | None = None) -> str | None:
        """None when it may run; otherwise why not, for the `refused` report."""
        reason = self.allows_ending(namespace, workload_class)
        if reason is not None:
            return reason
        if not self.serves(namespace, organization_id):
            return "this namespace does not serve the intent's organization"
        policy = self.namespaces[namespace]
        if workload_class not in policy.classes:
            return f"class '{workload_class}' is not allowed in this namespace"
        template = self.template_for(workload_class, organization_id, principal)
        if template is None:
            return f"no template for class '{workload_class}'"
        required = policy.runtime_class
        if required is not None and template.runtime_class_name != required:
            return f"class '{workload_class}' does not run under RuntimeClass '{required}'"
        return None


def load_config(path: str | Path) -> SpokeConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise SpokeConfigInvalid(f"cannot read spoke config: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpokeConfigInvalid("spoke config must be a mapping")
    return parse_config(raw)


def parse_config(raw: dict[str, Any]) -> SpokeConfig:
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        # A warning only: nothing up here narrows what may run, and a config
        # may be ahead of the image. But `heartbeats:` must not go unnoticed.
        logger.warning("spoke config: ignoring unknown keys %s",
                       sorted(str(k) for k in unknown))
    hub = _mapping(raw, "hub")
    url = str(hub.get("url") or "")
    if not url.startswith("https://") and not url.startswith("http://"):
        raise SpokeConfigInvalid("hub.url must be an http(s) URL")
    token_file = hub.get("token_file")
    if not token_file:
        raise SpokeConfigInvalid("hub.token_file is required; the token is never inline")

    images = frozenset(str(i) for i in raw.get("images") or ())
    if not images:
        raise SpokeConfigInvalid("images: at least one allowed image is required")

    classes: dict[str, WorkloadTemplate] = {}
    own_classes: list[PrincipalClass] = []
    for name, body in _mapping(raw, "classes").items():
        own: dict[str, Any] | None = None
        if name not in WORKLOAD_CLASSES:
            if not isinstance(body, dict) or not {"base", "principals"} <= set(body):
                raise SpokeConfigInvalid(
                    f"classes.{name}: unknown workload class (one of its own needs"
                    " `base` and `principals`)")
            body = dict(body)
            own = {key: body.pop(key, None) for key in _PRINCIPAL_CLASS_KEYS}
        if not isinstance(body, dict):
            raise SpokeConfigInvalid(f"classes.{name} must be a mapping")
        base = name if own is None else own["base"]
        if base not in WORKLOAD_CLASSES:
            raise SpokeConfigInvalid(f"classes.{name}.base must name a workload class")
        image = str(body.get("image") or "")
        if image not in images:
            raise SpokeConfigInvalid(f"classes.{name}.image is not in images")
        if not body.get("service_account_name"):
            raise SpokeConfigInvalid(f"classes.{name}.service_account_name is required")
        if base == "persistent" and not body.get("storage_size"):
            raise SpokeConfigInvalid(f"classes.{name}.storage_size is required")
        body = dict(body)
        certificate_files = body.pop("env_certificate_files", None)
        known = set(WorkloadTemplate.__dataclass_fields__)
        unknown = set(body) - known
        if unknown:
            raise SpokeConfigInvalid(f"classes.{name}: unknown keys {sorted(unknown)}")
        env = body.get("env", {})
        problem = env_problem(env) if isinstance(env, dict) else "must be a mapping"
        if problem is not None:
            raise SpokeConfigInvalid(f"classes.{name}.env: {problem}")
        if certificate_files is not None:
            where = f"classes.{name}.env_certificate_files"
            certificates = _certificate_env(where, certificate_files, env)
            problem = env_problem(certificates)
            if problem is not None:
                raise SpokeConfigInvalid(f"{where}: {problem}")
            body["env"] = {**env, **certificates}
        gateway = body.get("model_gateway_url")
        if gateway is not None and not gateway_url_allowed(str(gateway)):
            raise SpokeConfigInvalid(
                f"classes.{name}.model_gateway_url must be https://, or http:// to a"
                " cluster-local Service (*.svc or *.svc.cluster.local)")
        if own is None:
            classes[name] = WorkloadTemplate(**body)
        else:
            own_classes.append(PrincipalClass(
                name=name, base=base, template=WorkloadTemplate(**body),
                principals=_principals(name, own["principals"]),
                network_label_keys=_label_keys(f"classes.{name}.network_label_keys",
                                               own["network_label_keys"])))

    namespaces: dict[str, NamespacePolicy] = {}
    for name, body in _mapping(raw, "namespaces").items():
        if not _DNS1123.fullmatch(name):
            raise SpokeConfigInvalid(f"namespaces.{name}: not a Kubernetes name")
        if not isinstance(body, dict):
            raise SpokeConfigInvalid(f"namespaces.{name} must be a mapping")
        unknown = set(body) - _NAMESPACE_KEYS
        if unknown:
            # A misspelt `runtime_class` must not read as "not pinned".
            raise SpokeConfigInvalid(
                f"namespaces.{name}: unknown keys {sorted(str(k) for k in unknown)}")
        allowed = frozenset(body.get("classes") or ())
        if not allowed or not allowed <= set(WORKLOAD_CLASSES):
            raise SpokeConfigInvalid(f"namespaces.{name}.classes must name workload classes")
        listed = body.get("organizations")
        if not isinstance(listed, list):
            # An empty list says so on purpose; a missing one may be a mistake.
            raise SpokeConfigInvalid(
                f"namespaces.{name}.organizations must be a list, [] for no organization any more")
        try:
            organizations = frozenset(UUID(str(o)) for o in listed)
        except ValueError as exc:
            raise SpokeConfigInvalid(f"namespaces.{name}.organizations: {exc}") from exc
        runtime_class = body.get("runtime_class")
        if runtime_class is not None and (
                not isinstance(runtime_class, str) or not _DNS1123.fullmatch(runtime_class)):
            raise SpokeConfigInvalid(f"namespaces.{name}.runtime_class: not a RuntimeClass name")
        namespaces[name] = NamespacePolicy(
            classes=allowed, organizations=organizations, edf=_edf_policy(name, body.get("edf")),
            runtime_class=runtime_class,
            environment=_environment_policy(name, body.get("environment"), [
                *(allowed & set(classes)),
                *(own.name for own in own_classes if own.base in allowed)]),
        )
    if not namespaces:
        raise SpokeConfigInvalid("namespaces: at least one is required")
    for name, policy in namespaces.items():
        for workload_class in policy.classes & set(classes):
            if (policy.runtime_class is not None
                    and classes[workload_class].runtime_class_name != policy.runtime_class):
                raise SpokeConfigInvalid(
                    f"namespaces.{name}.runtime_class is '{policy.runtime_class}' but"
                    f" classes.{workload_class} runs under"
                    f" '{classes[workload_class].runtime_class_name}'")

    label_keys = _label_keys("network_label_keys", raw.get("network_label_keys"))
    _check_principal_classes(own_classes, namespaces, label_keys)

    heartbeat = raw.get("heartbeat") or {}
    if not isinstance(heartbeat, dict):
        raise SpokeConfigInvalid("heartbeat must be a mapping")
    address = heartbeat.get("address")
    if address is not None and (not isinstance(address, str) or not 0 < len(address) <= 255):
        raise SpokeConfigInvalid("heartbeat.address must be a string of at most 255 characters")
    agent_timeout = float(raw.get("agent_timeout_seconds", MAX_AGENT_TIMEOUT_SECONDS))
    if not 0 < agent_timeout <= MAX_AGENT_TIMEOUT_SECONDS:
        raise SpokeConfigInvalid(
            f"agent_timeout_seconds must be over 0 and at most {MAX_AGENT_TIMEOUT_SECONDS:.0f}:"
            " no agent gets longer in one pass")

    poll = raw.get("poll") or {}
    return SpokeConfig(
        hub_url=url.rstrip("/"),
        token_file=Path(token_file),
        classes=classes,
        namespaces=namespaces,
        images=images,
        network_label_keys=label_keys,
        network_label_names=_label_names(
            raw.get("network_label_names"),
            label_keys.union(*(own.network_label_keys for own in own_classes))),
        principal_classes=tuple(own_classes),
        interval_seconds=float(poll.get("interval_seconds", 5)),
        max_backoff_seconds=float(poll.get("max_backoff_seconds", 60)),
        claim_limit=max(1, min(int(poll.get("claim_limit", MAX_CLAIM_LIMIT)), MAX_CLAIM_LIMIT)),
        wait_seconds=max(0, min(int(poll.get("wait_seconds", 25)), 25)),
        resync_seconds=float(poll.get("resync_seconds", 300)),
        kube_outage_exit_seconds=float(poll.get("kube_outage_exit_seconds", 300)),
        hub_unauthorized_exit_seconds=float(poll.get("hub_unauthorized_exit_seconds", 300)),
        agent_timeout_seconds=agent_timeout,
        heartbeat_seconds=max(5.0, min(float(heartbeat.get("interval_seconds", 30)), 300.0)),
        heartbeat_address=address,
    )


def _label_names(raw: Any, keys: frozenset[str]) -> dict[str, str]:
    """A name is only shown, so a bad one is left out and never stops the
    spoke: the hub then shows the code."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning("spoke config: ignoring network_label_names, which is not a mapping")
        return {}
    names = {}
    for key, name in raw.items():
        if key not in keys:
            logger.warning("spoke config: ignoring the name of %r, which is not in any"
                           " network_label_keys", key)
        elif (not isinstance(name, str) or not 0 < len(name.strip()) <= MAX_ACCESS_NAME
              or not name.strip().isprintable()):
            logger.warning("spoke config: ignoring the name of %r: 1 to %d printable characters",
                           key, MAX_ACCESS_NAME)
        else:
            names[key] = name.strip()
    return names


def _label_keys(where: str, raw: Any) -> frozenset[str]:
    keys = frozenset(str(k) for k in raw or ())
    for key in keys:
        if not _LABEL_KEY.fullmatch(key):
            raise SpokeConfigInvalid(f"{where}: '{key}' is not a label key")
        if key.startswith("miragen.io/"):
            raise SpokeConfigInvalid(f"{where}: '{key}' is the spoke's own label")
        if key.startswith(_PLATFORM_LABELS):
            # The hub could then say that a pod has another level than it has.
            raise SpokeConfigInvalid(f"{where}: '{key}' is set by the spoke alone")
    return keys


def _principals(name: str, raw: Any) -> frozenset[tuple[UUID, str]]:
    where = f"classes.{name}.principals"
    if not isinstance(raw, list) or not raw:
        raise SpokeConfigInvalid(f"{where} must name at least one agent")
    out = set()
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) != {"organization", "principal"}:
            raise SpokeConfigInvalid(f"{where}: each entry is {{organization, principal}}")
        principal = entry["principal"]
        if not isinstance(principal, str) or not _PRINCIPAL.fullmatch(principal):
            raise SpokeConfigInvalid(f"{where}: '{principal}' is not a principal")
        try:
            out.add((UUID(str(entry["organization"])), principal))
        except ValueError as exc:
            raise SpokeConfigInvalid(f"{where}: {exc}") from exc
    return frozenset(out)


def _check_principal_classes(own_classes: list[PrincipalClass],
                             namespaces: dict[str, NamespacePolicy],
                             common_labels: frozenset[str]) -> None:
    """No agent has two classes of its own, a class's labels stay its own, and
    each class can run where its agents may."""
    agents: set[tuple[str, UUID, str]] = set()
    labels = set(common_labels)
    for own in own_classes:
        where = f"classes.{own.name}"
        for organization_id, principal in own.principals:
            if (own.base, organization_id, principal) in agents:
                raise SpokeConfigInvalid(f"{where}: '{principal}' already has a class of its own")
            agents.add((own.base, organization_id, principal))
            serving = [policy for policy in namespaces.values()
                       if own.base in policy.classes and organization_id in policy.organizations]
            if not serving:
                raise SpokeConfigInvalid(
                    f"{where}: no namespace runs {own.base} agents of organization"
                    f" {organization_id}")
            for policy in serving:
                if (policy.runtime_class is not None
                        and own.template.runtime_class_name != policy.runtime_class):
                    raise SpokeConfigInvalid(
                        f"{where} does not run under RuntimeClass '{policy.runtime_class}',"
                        " which a namespace of its agents requires")
        shared = labels & own.network_label_keys
        if shared:
            raise SpokeConfigInvalid(
                f"{where}.network_label_keys: {sorted(shared)} may be carried by others too")
        labels |= own.network_label_keys


def _environment_policy(namespace: str, raw: Any,
                        runs: Iterable[str]) -> EnvironmentPolicy | None:
    if raw is None:
        return None
    where = f"namespaces.{namespace}.environment"
    if not isinstance(raw, dict) or set(raw) != {"levels", "classes"}:
        raise SpokeConfigInvalid(
            f"{where} must be a mapping with `levels` and `classes` and nothing else")
    levels = raw["levels"]
    if (not isinstance(levels, list) or not levels
            or not all(isinstance(level, str) and level in _NETWORK_LEVELS for level in levels)):
        raise SpokeConfigInvalid(
            f"{where}.levels must list network levels that are built: {sorted(_NETWORK_LEVELS)}")
    classes = raw["classes"]
    if (not isinstance(classes, list) or not classes
            or not all(isinstance(item, str) and item in runs for item in classes)):
        raise SpokeConfigInvalid(
            f"{where}.classes must list classes that this namespace runs: {sorted(runs)}")
    return EnvironmentPolicy(levels=frozenset(levels), classes=frozenset(classes))


def _edf_policy(namespace: str, raw: Any) -> EdfPolicy | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SpokeConfigInvalid(f"namespaces.{namespace}.edf must be a mapping")
    unknown = set(raw) - set(_EDF_KEYS)
    if unknown:
        raise SpokeConfigInvalid(
            f"namespaces.{namespace}.edf: unknown keys {sorted(str(k) for k in unknown)}")
    lists: dict[str, list[str]] = {}
    for key in _EDF_KEYS:
        value = raw.get(key) or []
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise SpokeConfigInvalid(f"namespaces.{namespace}.edf.{key} must be a list of strings")
        lists[key] = value
    for url in lists["tool_servers"]:
        # A host is required: "https://" alone would be a prefix of every URL.
        try:
            parsed = urlsplit(url)
            usable = (url.startswith(("https://", "http://")) and bool(parsed.hostname)
                      and "@" not in parsed.netloc)
        except ValueError:
            usable = False
        if not usable:
            raise SpokeConfigInvalid(
                f"namespaces.{namespace}.edf.tool_servers: every entry must be an http(s) URL"
                " with a host and no user info")
    return EdfPolicy(
        presets=frozenset(lists["presets"]),
        tool_servers=tuple(lists["tool_servers"]),
        targets=frozenset(lists["targets"]),
    )


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise SpokeConfigInvalid(f"{key} must be a mapping")
    return value
