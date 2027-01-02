"""The spoke's pull loop against a strict fake hub (tests/spoke_fakes.py:
MiraRun's request models, leases and event cursors), a fake API server and
a fake agent. No cluster, no hub, no agent."""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import KubernetesWorkloadDriver
from miragen.daemon.spoke.agents import AgentClient, AgentOutcomeUnknown
from miragen.daemon.spoke.config import SpokeConfigInvalid, parse_config
from miragen.daemon.spoke.deadline import DEADLINE
from miragen.daemon.spoke.hub import (
    ClaimedDelivery,
    ClaimedIntent,
    HubClient,
    HubRefused,
    HubUnavailable,
    OpenRun,
)
from miragen.daemon.spoke.loop import _HUB_SECONDS, Spoke, workload_name
from tests.spoke_fakes import (
    NOW,
    FakeAgent,
    StrictHub,
    Timeline,
    offered_delivery,
    offered_intent,
)
from tests.test_kubernetes_workloads import NS, FakeKubernetes

TENANT = uuid4()
OTHER = uuid4()
IMAGE = "registry.invalid/miragen@sha256:" + "a" * 64


def _config(**changes):
    raw = {
        "hub": {"url": "https://hub.invalid", "token_file": "/nonexistent"},
        "images": [IMAGE],
        "classes": {
            "ephemeral": {"image": IMAGE, "service_account_name": "agent-sandbox",
                          "runtime_class_name": "gvisor"},
            "persistent": {"image": IMAGE, "service_account_name": "agent-sandbox",
                           "storage_size": "10Gi"},
        },
        "namespaces": {NS: {"classes": ["ephemeral", "persistent"],
                            "organizations": [str(TENANT)]}},
        "network_label_keys": ["access.mirarun.io/loimi"],
    }
    raw.update(changes)
    return parse_config(raw)


class World:
    def __init__(self, **config_changes) -> None:
        self.timeline = Timeline()
        self.hub = StrictHub(self.timeline)
        self.k8s = FakeKubernetes()
        self.agent = FakeAgent(self.timeline)
        original = self.k8s.handler
        self.k8s_fail: set[str] = set()

        def k8s_handler(request: httpx.Request) -> httpx.Response:
            if request.method != "GET":
                self.timeline.append(("k8s", f"{request.method} {request.url.path}"))
            for fragment in self.k8s_fail:
                if fragment in f"{request.method} {request.url.path}":
                    return httpx.Response(500, json={"message": "injected"})
            return original(request)

        self.spoke = Spoke(
            config=_config(**config_changes),
            hub=HubClient("https://hub.invalid", "mrsp_" + "x" * 43,
                          transport=httpx.MockTransport(self.hub.handler)),
            driver=KubernetesWorkloadDriver(base_url="https://k8s.invalid", token="t",
                                            transport=httpx.MockTransport(k8s_handler)),
            agents=AgentClient(transport=httpx.MockTransport(self.agent.handler)),
            clock=lambda: self.hub.now,
            new_token=lambda: "internal-1",
            monotonic=lambda: 0.0,
        )
        self.spoke._next_resync = float("inf")  # resync only where a test asks
        self.spoke._up_since = -3600.0  # it has run for a while

    def offer(self, **changes) -> dict:
        namespace = changes.pop("namespace", NS)
        intent = offered_intent(TENANT, namespace, **changes)
        self.hub.intents.append(intent)
        return intent

    def deliver(self, intent: dict, kind: str = "turn", **changes) -> dict:
        delivery = offered_delivery(intent, kind=kind, **changes)
        self.hub.deliveries.append(delivery)
        return delivery

    def running(self, **changes) -> dict:
        intent = self.offer(**changes)
        self.spoke.tick()
        name = workload_name(UUID(intent["intent_id"]))
        self.k8s.add_pod(name, phase="Running", state={"running": {"startedAt": "t0"}})
        return intent


def _agent_calls(world, suffix):
    return [w for who, w in world.timeline if who == "agent" and w.endswith(suffix)]


# -- intents ----------------------------------------------------------------

def test_an_intent_is_applied_then_acked_then_reported():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    order = [(who, what) for who, what in world.timeline
             if who == "k8s" and "/jobs" in what or who == "hub" and what in ("ack", "observations")]
    assert order[0][0] == "k8s" and "POST" in order[0][1]
    assert [what for _, what in order[1:]] == ["ack", "observations"]
    assert world.hub.reports[0][1]["phase"] == "pending"
    job = world.k8s.objects["jobs"][workload_name(UUID(intent["intent_id"]))]
    assert job["spec"]["activeDeadlineSeconds"] == 3600


def test_kubernetes_timestamps_reach_the_hub_as_datetimes_or_not_at_all():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.add_pod(name, phase="Running",
                      state={"running": {"startedAt": "2026-10-23T10:00:00Z"}})
    world.spoke.tick()
    running = [b for _, b in world.hub.reports if b["phase"] == "running"]
    assert running and running[0]["started_at"].startswith("2026-10-23T10:00:00")
    other = world.offer()
    world.spoke.tick()
    world.k8s.add_pod(workload_name(UUID(other["intent_id"])), phase="Running",
                      state={"running": {"startedAt": "not a time"}})
    world.spoke.tick()
    running = [b for _, b in world.hub.reports if b["phase"] == "running"]
    assert len(running) == 2 and "started_at" not in running[1]


def test_a_namespace_outside_the_allowlist_is_refused_and_never_applied():
    world = World()
    world.offer(namespace="kube-system")
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert world.hub.reports[0][1]["phase"] == "refused"
    assert len(world.hub.acks) == 1


def test_another_tenants_intent_is_refused():
    world = World()
    world.offer(organization_id=str(OTHER))
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert "organization" in world.hub.reports[0][1]["reason"]


def test_a_network_label_the_spoke_does_not_allow_is_refused():
    world = World()
    world.offer(network_labels={"access.mirarun.io/everything": "true"})
    world.spoke.tick()
    assert world.k8s.objects["jobs"] == {}
    assert world.hub.reports[0][1]["phase"] == "refused"


# -- a class of its own for named agents -------------------------------------

OWN_IMAGE = "registry.invalid/builder@sha256:" + "b" * 64
OWN_LABEL = "access.mirarun.io/forge"
BUILDER = "agent.profile.builder"


def _own(**changes):
    body = {"base": "persistent",
            "principals": [{"organization": str(TENANT), "principal": BUILDER}],
            "network_label_keys": [OWN_LABEL], "image": OWN_IMAGE,
            "service_account_name": "agent-sandbox", "storage_size": "20Gi",
            "run_as_user": 10000, "run_as_group": 10000, "fs_group": 10000,
            "env": {"SETTING": "own"}}
    body.update(changes)
    return {k: v for k, v in body.items() if v is not None}


def _with_own(own=None, **more):
    classes = {
        "ephemeral": {"image": IMAGE, "service_account_name": "agent-sandbox"},
        "persistent": {"image": IMAGE, "service_account_name": "agent-sandbox",
                       "storage_size": "10Gi"},
        "builder": own or _own(), **more}
    return {"images": [IMAGE, OWN_IMAGE], "classes": classes,
            "namespaces": {NS: {"classes": ["ephemeral", "persistent"],
                                "organizations": [str(TENANT), str(OTHER)]}}}


def _applied(world, intent):
    name = workload_name(UUID(intent["intent_id"]))
    kind = "jobs" if intent["workload_class"] == "ephemeral" else "statefulsets"
    unit = world.k8s.objects[kind].get(name)
    return unit and unit["spec"]["template"]


def _image(pod):
    return pod["spec"]["containers"][0]["image"]


def test_a_named_agent_gets_its_own_class():
    world = World(**_with_own())
    intent = world.offer(workload_class="persistent", principal=BUILDER,
                         network_labels={OWN_LABEL: "granted", "access.mirarun.io/loimi": "true"})
    world.spoke.tick()
    pod = _applied(world, intent)
    assert _image(pod) == OWN_IMAGE
    assert pod["spec"]["securityContext"]["runAsUser"] == 10000
    assert pod["metadata"]["labels"][OWN_LABEL] == "granted"
    assert {"name": "SETTING", "value": "own"} in pod["spec"]["containers"][0]["env"]


@pytest.mark.parametrize("who", [
    {"principal": "agent.profile.analyst"},
    {"principal": "agent.profile.builder-2"},
    {"principal": "agent.profile.builder.x"},
    {"principal": "agent.lane.builder"},
    {"principal": BUILDER, "organization_id": str(OTHER)},  # another tenant's namesake
    {"principal": BUILDER, "workload_class": "ephemeral"},
])
def test_no_other_agent_gets_the_image_settings_or_label_of_that_class(who):
    world = World(**_with_own())
    intent = world.offer(**{"workload_class": "persistent", **who})
    world.spoke.tick()
    pod = _applied(world, intent)
    assert _image(pod) == IMAGE
    assert pod["spec"]["securityContext"]["runAsUser"] == 1000
    assert "SETTING" not in str(pod)

    labelled = world.offer(**{"workload_class": "persistent", **who},
                           network_labels={OWN_LABEL: "granted"})
    world.spoke.tick()
    assert _applied(world, labelled) is None
    assert world.hub.reports[-1][1]["phase"] == "refused"
    assert OWN_LABEL in world.hub.reports[-1][1]["reason"]


@pytest.mark.parametrize("principal", ["agent.profile.analyst", BUILDER])
@pytest.mark.parametrize("asked", ["builder", "nonsense"])
def test_the_hub_cannot_ask_for_a_class_by_its_name(principal, asked):
    world = World(**_with_own())
    world.offer(workload_class=asked, principal=principal)
    world.spoke.tick()
    assert world.k8s.objects["statefulsets"] == {} and world.k8s.objects["jobs"] == {}
    assert world.hub.reports[0][1]["phase"] == "refused"


def _next(world, intent, config, **changes):
    """The hub's next generation of the intent, offered to a spoke that
    started again on another configuration."""
    world.spoke.config = config
    intent = dict(intent, generation=intent["generation"] + 1, **changes)
    world.hub.intents.append(intent)
    world.spoke.tick()
    return intent


def _labelled_builder(changes):
    world = World(**changes)
    intent = world.offer(workload_class="persistent", principal=BUILDER,
                         network_labels={OWN_LABEL: "granted"})
    world.spoke.tick()
    assert _image(_applied(world, intent)) == OWN_IMAGE
    return world, intent


def _without_own(**more):
    changes = _with_own()
    del changes["classes"]["builder"]
    changes.update(more)
    return changes


@pytest.mark.parametrize("left", [
    _without_own(),
    _without_own(classes={"ephemeral": _with_own()["classes"]["ephemeral"]}),
    _without_own(namespaces={NS: {"classes": ["ephemeral"], "organizations": [str(TENANT)]}}),
], ids=["its class is gone", "no template is left", "the namespace no longer runs any"])
@pytest.mark.parametrize("ends", ["stopped", "deleted"])
def test_an_agent_taken_out_of_its_class_can_still_be_ended(left, ends):
    world, intent = _labelled_builder(_with_own())
    name = workload_name(UUID(intent["intent_id"]))
    _next(world, intent, _config(**left), desired_state=ends, instance_count=0)
    unit = world.k8s.objects["statefulsets"].get(name)
    if ends == "deleted":
        assert unit is None
    else:
        assert unit["spec"]["replicas"] == 0
        assert unit["metadata"]["annotations"]["miragen.io/generation"] == "2"
    assert "refused" not in [body["phase"] for _, body in world.hub.reports]


def test_an_agent_that_changes_class_keeps_nothing_of_the_old_template():
    own = _own(runtime_class_name="gvisor", node_selector={"pool": "own"})
    with_own, without = _config(**_with_own(own)), _config(**_without_own())
    world = World(**_with_own(own))
    intent = world.offer(workload_class="persistent", principal=BUILDER,
                         network_labels={OWN_LABEL: "granted"})
    world.spoke.tick()
    first = _applied(world, intent)
    assert first["spec"]["nodeSelector"] == {"pool": "own"}

    intent = _next(world, intent, without, network_labels={})
    plain = _applied(world, intent)
    assert _image(plain) == IMAGE
    assert OWN_LABEL not in plain["metadata"]["labels"]
    assert "nodeSelector" not in plain["spec"] and "runtimeClassName" not in plain["spec"]

    without.classes["persistent"].node_selector["pool"] = "plain"
    intent = _next(world, intent, without)
    assert _applied(world, intent)["spec"]["nodeSelector"] == {"pool": "plain"}
    intent = _next(world, intent, with_own, network_labels={OWN_LABEL: "granted"})
    again = _applied(world, intent)
    assert again["spec"]["nodeSelector"] == {"pool": "own"} and _image(again) == OWN_IMAGE
    assert again["metadata"]["labels"][OWN_LABEL] == "granted"


def test_after_a_restart_an_agents_own_class_says_whether_it_has_a_model_token():
    changes = _with_own(_own(model_gateway_url="https://gateway.example"))
    world = World(**changes)
    own = world.offer(workload_class="persistent", principal=BUILDER)
    plain = world.offer(workload_class="persistent")
    world.spoke.tick()
    world.spoke.workloads.clear()
    world.spoke.recover()
    assert world.spoke.workloads[TENANT, UUID(own["intent_id"])].model_expires_at is not None
    assert world.spoke.workloads[TENANT, UUID(plain["intent_id"])].model_expires_at is None


@pytest.mark.parametrize("own, more, match", [
    (_own(base=None), {}, "unknown workload class"),
    (_own(principals=None), {}, "unknown workload class"),
    (_own(base="builder"), {}, "base must name"),
    (_own(principals=[]), {}, "at least one agent"),
    (_own(principals=[BUILDER]), {}, "each entry"),
    (_own(principals=[{"organization": str(TENANT), "principal": "agent.profile.*"}]), {},
     "not a principal"),
    (_own(principals=[{"organization": "x", "principal": BUILDER}]), {}, "principals"),
    (_own(principals=[{"organization": str(uuid4()), "principal": BUILDER}]), {}, "no namespace"),
    (_own(storage_size=None), {}, "builder.storage_size"),
    (_own(image="registry.invalid/other@sha256:" + "c" * 64), {}, "not in images"),
    (_own(typo=1), {}, "unknown keys"),
    (_own(network_label_keys=["access.mirarun.io/loimi"]), {}, "carried by others"),
    (_own(), {"second": _own(network_label_keys=None)}, "already has a class"),
    (_own(), {"second": _own(principals=[
        {"organization": str(TENANT), "principal": "agent.profile.other"}])}, "carried by others"),
])
def test_an_unsafe_class_of_its_own_stops_the_spoke(own, more, match):
    with pytest.raises(SpokeConfigInvalid, match=match):
        _config(**_with_own(own, **more))


# -- what the heartbeat says agents can be let through to --------------------


DOCS = {"network_label_keys": ["access.mirarun.io/docs"]}


def _accesses(**changes):
    return {place["namespace"]: place["accesses"]
            for place in _config(**DOCS | changes).served_namespaces()}


def test_the_heartbeat_says_which_accesses_agents_can_have():
    world = World(**DOCS, network_label_names={"access.mirarun.io/docs": " Notes "})
    world.spoke.tick()
    assert world.hub.heartbeats[0]["namespaces"][0]["accesses"] == [
        {"code": "docs", "name": "Notes"}]
    # A config from before names loads, and an empty list is said.
    assert _accesses() == {NS: [{"code": "docs"}]}
    assert _accesses(network_label_keys=None) == {NS: []}
    # A label without a code on the hub is still set, but not offered.
    assert _accesses(network_label_keys=["team", "access.mirarun.io/a.b"]) == {NS: []}


def test_an_access_of_named_agents_is_said_to_be_theirs_where_they_run():
    changes = _with_own() | {"network_label_names": {OWN_LABEL: "Source code"}}
    changes["namespaces"] |= {
        "jobs-only": {"classes": ["ephemeral"], "organizations": [str(TENANT)]},
        "elsewhere": {"classes": ["persistent"], "organizations": [str(OTHER)]}}
    forge = {"code": "forge", "name": "Source code", "principals": [BUILDER]}
    assert _accesses(**changes) == {
        NS: [{"code": "docs"}, forge],
        "jobs-only": [{"code": "docs"}], "elsewhere": [{"code": "docs"}]}


@pytest.mark.parametrize("names", [
    ["Notes"], {"access.mirarun.io/other": "Other"}, {"access.mirarun.io/docs": "n" * 81},
    {"access.mirarun.io/docs": " "}, {"access.mirarun.io/docs": 7}, {7: "Seven"},
    {"access.mirarun.io/docs": "No\x00tes"}, {"access.mirarun.io/docs": "No\ntes"}])
def test_a_bad_name_is_left_out_and_never_stops_the_spoke(names, caplog):
    assert _accesses(network_label_names=names) == {NS: [{"code": "docs"}]}
    assert "network_label_names" in caplog.text or "the name of" in caplog.text


def test_a_class_of_its_own_runs_under_its_namespaces_runtime_class():
    changes = _with_own()
    changes["namespaces"][NS] |= {"classes": ["persistent"], "runtime_class": "gvisor"}
    changes["classes"]["persistent"]["runtime_class_name"] = "gvisor"
    with pytest.raises(SpokeConfigInvalid, match="builder does not run under"):
        _config(**changes)
    changes["classes"]["builder"]["runtime_class_name"] = "gvisor"
    assert _config(**changes).allows(NS, "persistent", TENANT, BUILDER) is None


def test_a_reoffered_lease_is_applied_once():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    world.hub.intents.append(dict(intent, attempt=2))
    world.spoke.tick()
    creates = [w for who, w in world.timeline if who == "k8s" and w.startswith("POST")
               and "/jobs" in w]
    assert len(creates) == 1
    assert [a[1]["attempt"] for a in world.hub.acks] == [1, 2]


def test_a_lost_ack_leaves_the_workload_tracked_and_is_retried():
    world = World()
    intent = world.offer()
    world.hub.fail["ack"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert (TENANT, UUID(intent["intent_id"])) in world.spoke.workloads
    world.spoke.tick()
    assert len(world.hub.acks) == 1
    assert world.spoke.pending_acks == {}


def test_an_ended_job_is_deleted_only_after_the_hub_takes_the_final_report():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.k8s.add_pod(name, phase="Failed", state={"terminated": {"exitCode": 1}})
    world.hub.fail["observations"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert name in world.k8s.objects["jobs"]
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert name not in world.k8s.objects["jobs"]


def _launched_run(world: World) -> str:
    """An ephemeral agent with one relayed, running run; the Job's name."""
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.agent.events = [{"seq": 1, "type": "turn.started"}]
    world.spoke.tick()
    assert world.hub.pages[-1][1]["run"]["status"] == "running"
    return workload_name(UUID(intent["intent_id"]))


def test_a_run_that_finished_is_relayed_before_its_job_is_reported_ended():
    """The hub ends a run still open at the final report as `interrupted`, so
    the run's own end has to be there first."""
    world = World()
    name = _launched_run(world)
    # Between two ticks the run finishes and the Job passes its deadline; the
    # pod is still shutting down.
    world.agent.events.append({"seq": 2, "type": "turn.completed"})
    world.agent.status = "succeeded"
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.timeline.clear()
    world.spoke.tick()
    calls = [what for who, what in world.timeline if who == "hub"]
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert "events" in calls
    assert max(i for i, c in enumerate(calls) if c == "events") < calls.index("observations")
    assert name not in world.k8s.objects["jobs"]


def test_the_job_is_not_reported_ended_while_the_hub_cannot_take_its_runs_end():
    world = World()
    name = _launched_run(world)
    world.agent.events.append({"seq": 2, "type": "turn.completed"})
    world.agent.status = "succeeded"
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.hub.fail["events"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] != "failed"
    world.spoke.tick()
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert world.hub.reports[-1][1]["phase"] == "failed"


def test_a_job_whose_pod_is_gone_is_still_reported_and_deleted():
    world = World()
    name = _launched_run(world)
    world.agent.events.append({"seq": 2, "type": "turn.completed"})
    world.agent.status = "succeeded"
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.k8s.add_pod(name, phase="Failed", state={"terminated": {"exitCode": 1}})
    world.spoke.tick()
    assert world.hub.pages[-1][1]["run"]["status"] == "running"  # all it could learn
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert name not in world.k8s.objects["jobs"]


def _finished_past_its_deadline(world: World, events: int) -> str:
    """A launched run that finished with `events` events not relayed yet, on
    a Job past its deadline whose pod still answers; the Job's name."""
    name = _launched_run(world)
    world.agent.events += [{"seq": n, "type": "e"} for n in range(2, events + 2)]
    world.agent.status = "succeeded"
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    return name


def _relayed(world: World) -> list[int]:
    return [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]]


def test_a_long_backlog_is_relayed_whole_before_the_job_goes():
    world = World()
    name = _finished_past_its_deadline(world, events=2_500)  # over one tick's pages
    world.spoke.tick()
    assert _relayed(world) == list(range(1, 2_502))
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert name not in world.k8s.objects["jobs"]


def test_a_too_large_page_is_sent_smaller_before_the_job_goes():
    world = World()
    _finished_past_its_deadline(world, events=3)
    world.hub.fail["events"] = [413, 413]
    world.spoke.tick()
    assert _relayed(world) == [1, 2, 3, 4]
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"


def test_an_event_too_large_even_alone_does_not_keep_the_job():
    world = World()
    name = _finished_past_its_deadline(world, events=1)
    world.hub.fail["events"] = [413] * 50
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert name not in world.k8s.objects["jobs"]


def test_draining_a_workload_ends_at_its_time_limit():
    world = World()
    name = _finished_past_its_deadline(world, events=10_000)
    now = iter(range(100_000))
    world.spoke.monotonic = lambda: float(next(now))
    (intent_id,) = world.spoke.workloads
    passes = 1
    while not world.spoke._drain_runs(intent_id):
        world.spoke._new_turns()
        passes += 1
    assert 3 <= passes <= 6  # 10 seconds each, 30 in all, and a little per pass
    assert 1 < len(_relayed(world)) < 10_000
    assert world.spoke.runs == {}
    world.spoke.tick()
    assert name not in world.k8s.objects["jobs"]


def test_a_hub_whose_cursor_stands_still_is_not_asked_for_good():
    world = World()
    _finished_past_its_deadline(world, events=1)
    asked = []

    def stuck(run_intent_id, record, page):
        asked.append(page)
        return 1  # the event after 1 is never counted

    world.spoke.events = SimpleNamespace(push_events=stuck)
    world.spoke._drain_runs(next(iter(world.spoke.workloads)))
    assert 0 < len(asked) < 50


# -- one slow agent does not hold up the others -----------------------------

class SlowAgents:
    """Agents by pod address: each answers after its own delay, or runs into
    the deadline the spoke gave the request. Time is the spoke's own clock."""

    def __init__(self, world: World, delays: dict[str, float]) -> None:
        self.now = 0.0
        self.delays = delays
        self.answered: list[str] = []
        answer = world.agent.handler

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            allowed = request.extensions[DEADLINE] - self.now
            delay = self.delays.get(host, 0.01)
            self.now += min(delay, allowed)
            if delay > allowed:
                raise httpx.ReadTimeout("deadline", request=request)
            self.answered.append(host)
            return answer(request)

        world.spoke.monotonic = lambda: self.now
        world.spoke.agents = AgentClient(transport=httpx.MockTransport(handler),
                                          monotonic=world.spoke.monotonic)


def _fleet(count: int, *, kind: str = "launch") -> tuple[World, list[str], list[str]]:
    """`count` running agents, each with a run being relayed: the Jobs' names
    and the pods' addresses."""
    world = World()
    names, hosts = [], []
    for n in range(count):
        intent = world.offer()
        world.spoke.tick()
        name = workload_name(UUID(intent["intent_id"]))
        host = f"10.1.0.{n + 1}"
        world.k8s.add_pod(name, phase="Running", state={"running": {"startedAt": "t0"}}, ip=host)
        world.deliver(intent, kind=kind)
        names.append(name)
        hosts.append(host)
    world.spoke.tick()
    return world, names, hosts


# All limits together. The hub calls a spoke stale after 120 seconds.
_TICK_LIMIT = 65.0


def test_slow_agents_take_a_bounded_part_of_a_tick():
    world, _, hosts = _fleet(12)
    agents = SlowAgents(world, dict.fromkeys(hosts[:11], 29.0))
    for _ in range(4):
        before = agents.now
        agents.answered.clear()
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
        assert hosts[11] in agents.answered  # the prompt one is served every time


def test_many_agents_that_all_stop_answering_do_not_stop_the_spoke():
    world, _, hosts = _fleet(60)
    agents = SlowAgents(world, dict.fromkeys(hosts, 29.0))
    for _ in range(3):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
    # They answer again: all of them are served, in one tick.
    agents.delays.clear()
    agents.answered.clear()
    world.spoke.tick()
    assert set(agents.answered) == set(hosts)


def test_one_slow_agent_with_much_to_do_gets_only_its_share():
    world, _, hosts = _fleet(1)
    intent = {"organization_id": str(TENANT),
              "intent_id": str(next(iter(world.spoke.workloads))[1])}
    for _ in range(4):
        world.spoke.handle_delivery(ClaimedDelivery.from_json(
            offered_delivery(intent, kind="turn")))
    agents = SlowAgents(world, {hosts[0]: 6.0})
    before = agents.now
    world.spoke.tick()
    assert 9 < agents.now - before <= 10


def test_every_slow_agent_gets_its_turn():
    world, _, hosts = _fleet(8)
    # Slow, but within one workload's share.
    agents = SlowAgents(world, dict.fromkeys(hosts, 4.0))
    for _ in range(8):
        world.spoke.tick()
    assert set(agents.answered) == set(hosts)


def test_twenty_workloads_ending_together_keep_ticks_short():
    world, names, hosts = _fleet(20)
    agents = SlowAgents(world, dict.fromkeys(hosts, 29.0))
    for name in names:
        world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    longest = ticks = 0
    while world.k8s.objects["jobs"]:
        before = agents.now
        world.spoke.tick()
        longest = max(longest, agents.now - before)
        ticks += 1
        assert ticks < 40, "a workload was never let go"
    assert longest <= _TICK_LIMIT
    assert [b["phase"] for _, b in world.hub.reports].count("failed") == 20


def test_one_ending_workload_does_not_take_the_time_of_the_next():
    world, names, hosts = _fleet(2)
    agents = SlowAgents(world, {hosts[0]: 29.0})
    for name in names:
        world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.agent.status = "succeeded"
    world.spoke.watch()
    assert agents.now <= 11
    assert hosts[1] in agents.answered
    assert list(world.k8s.objects["jobs"]) == [names[0]]  # asked again later
    for _ in range(4):
        world.spoke.tick()
    assert not world.k8s.objects["jobs"]  # and let go in the end


def test_a_stop_with_no_time_left_waits_for_the_hubs_next_offer():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.spoke._turns.drains = 0.0
    acks = len(world.hub.acks)
    stop = ClaimedIntent.from_json(dict(intent, desired_state="deleted", generation=2))
    world.spoke.handle_intent(stop)
    assert len(world.hub.acks) == acks and world.k8s.objects["jobs"]
    world.spoke._new_turns()
    world.spoke.handle_intent(stop)
    assert not world.k8s.objects["jobs"]
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert len(world.hub.acks) == acks + 1


def test_an_at_most_once_delivery_is_sent_even_when_the_time_is_spent():
    world = World()
    intent = world.running()
    world.spoke._turns.work = 0.0
    tracked = next(iter(world.spoke.workloads.values()))
    tracked.slow = True
    for kind in ("turn", "abandon"):
        world.spoke.handle_delivery(ClaimedDelivery.from_json(
            offered_delivery(intent, kind=kind)))
    # The turn is left for the hub to offer again; an abandon has no second offer.
    assert [kind for kind, _ in world.agent.forwarded] == ["abandon"]


@pytest.mark.parametrize("delay", [0.21, 0.7, 1.4, 1.9, 2.3])
@pytest.mark.parametrize("count", [6, 20])
def test_every_healthy_run_ends_when_many_workloads_end_together(count, delay):
    """Whatever one request takes, and however that divides a tick."""
    world, names, hosts = _fleet(count)
    agents = SlowAgents(world, dict.fromkeys(hosts, delay))
    world.agent.events = [{"seq": 1, "type": "e"}]
    world.agent.status = "succeeded"
    for name in names:
        world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    for _ in range(60):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
        if not world.k8s.objects["jobs"]:
            break
    ended = {path for path, page in world.hub.pages
             if page["run"]["status"] == "succeeded" and not page["events"]["events"]}
    assert len(ended) == count
    # Each run's end arrived before its workload was reported ended.
    order = [what for who, what in world.timeline if who == "hub"]
    assert [b["phase"] for _, b in world.hub.reports].count("failed") == count
    assert order.index("events") < len(order) - 1 - order[::-1].index("observations")


@pytest.mark.parametrize("delay", [3.0, 6.0, 9.0])
def test_a_busy_agent_that_answers_once_a_tick_is_relayed(delay):
    world, _, hosts = _fleet(1)
    agents = SlowAgents(world, {hosts[0]: delay})
    world.agent.events = [{"seq": n, "type": "e"} for n in range(1, 4)]
    for _ in range(4):
        world.spoke.tick()
    assert _relayed(world) == [1, 2, 3]
    world.agent.events.append({"seq": 4, "type": "last"})
    world.agent.status = "succeeded"
    for _ in range(12):
        world.spoke.tick()
    assert _relayed(world) == [1, 2, 3, 4]
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded" and world.spoke.runs == {}
    assert agents.answered


def test_a_kept_page_is_dropped_when_the_hub_names_another_position():
    world, _, _ = _fleet(1)
    (run,) = world.spoke.runs.values()
    run.page, run.after = {"events": [{"seq": 8}]}, 7
    world.spoke._adopt_run(OpenRun(TENANT, run.run_intent_id, run.intent_id, run.agent_run_id, 3))
    assert (run.after, run.page) == (3, None)


def _with_runs(count: int, *, hosts: int = 1) -> tuple[World, list[str], list[str]]:
    """As `_fleet`, with `count` runs on the first workload."""
    world, names, addresses = _fleet(hosts)
    first = {"organization_id": str(TENANT),
             "intent_id": str(next(iter(world.spoke.workloads))[1])}
    for _ in range(count - 1):
        world.deliver(first, kind="launch")
    world.spoke.tick()
    assert len(world.spoke.runs) == count + hosts - 1
    return world, names, addresses


def _ended(world: World) -> set[str]:
    return {path for path, page in world.hub.pages
            if page["run"]["status"] == "succeeded" and not page["events"]["events"]}


@pytest.mark.parametrize("delay", [0.1, 1.0, 2.3, 3.0, 4.0])
@pytest.mark.parametrize("count", [2, 5])
def test_every_run_of_an_ending_workload_reaches_its_end(count, delay):
    world, names, hosts = _with_runs(count)
    agents = SlowAgents(world, {hosts[0]: delay})
    world.agent.events = [{"seq": 1, "type": "e"}]
    world.agent.status = "succeeded"
    world.k8s.objects["jobs"][names[0]]["status"] = {"failed": 1}
    for _ in range(40):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
        if not world.k8s.objects["jobs"]:
            break
    assert not world.k8s.objects["jobs"]
    assert len(_ended(world)) == count


def test_a_run_that_could_not_be_asked_for_lack_of_time_is_kept():
    """The time can run out between the check and the request, in a call to
    the cluster API."""
    world, _, hosts = _with_runs(1)
    agents = SlowAgents(world, {})
    endpoint = world.spoke.driver.endpoint

    def slowly(*args):
        agents.now += 11.0
        return endpoint(*args)

    world.spoke.driver.endpoint = slowly
    (intent_id,) = world.spoke.workloads
    assert not world.spoke._drain_runs(intent_id)
    assert len(world.spoke.runs) == 1


def test_a_finished_turn_is_posted_beside_agents_that_never_answer():
    world, _, hosts = _fleet(3, kind="turn")
    for _, intent_id in world.spoke.workloads:
        world.deliver({"organization_id": str(TENANT), "intent_id": str(intent_id)},
                      kind="launch")
    world.spoke.tick()
    agents = SlowAgents(world, {hosts[0]: 29.0, hosts[1]: 29.0, hosts[2]: 0.6})
    for turn_id in world.agent.turn_status:
        world.agent.turn_status[turn_id] = "succeeded"
    honest = list(world.spoke.workloads)[2][1]
    for _ in range(10):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
    assert honest not in {p.intent_id for p in world.spoke.pending_results.values()}


def test_every_run_of_one_busy_workload_is_relayed():
    world, _, hosts = _with_runs(8)
    agents = SlowAgents(world, {hosts[0]: 1.0})
    world.hub.pages.clear()
    for n in range(1, 25):
        # New events all the time, so that no run ever has nothing to say.
        world.agent.events += [{"seq": s, "type": "e"} for s in range(n * 500 - 499, n * 500 + 1)]
        world.spoke.tick()
    assert len({path for path, _ in world.hub.pages}) == 8
    assert agents.answered


def test_a_short_remainder_does_not_cost_an_item_its_place():
    world, _, hosts = _with_runs(2)
    SlowAgents(world, {hosts[0]: 1.0})
    first, second = world.spoke.runs.values()
    first.asked_at, second.asked_at = 1.0, 2.0
    world.spoke._turns.spent[TENANT, first.intent_id] = 9.5
    world.spoke.relay()
    assert (first.asked_at, second.asked_at) == (1.0, 2.0)


@pytest.mark.parametrize("ending", [False, True])
def test_the_hubs_limit_holds_inside_a_run_and_a_drain(ending):
    world, names, _ = _with_runs(1)
    agents = SlowAgents(world, {})
    world.agent.events = [{"seq": n, "type": "e"} for n in range(1, 5_001)]
    push = world.spoke.events.push_events

    def slowly(*page):
        agents.now += 9.0
        return push(*page)

    world.spoke.events = SimpleNamespace(push_events=slowly)
    if ending:
        world.agent.status = "succeeded"
        world.k8s.objects["jobs"][names[0]]["status"] = {"failed": 1}
    for _ in range(12):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= 30  # 20, and the push that was under way
    assert len(_relayed(world)) == 5_000
    assert (not world.k8s.objects["jobs"]) is ending


def test_a_page_without_an_answer_is_asked_for_in_smaller_parts_for_a_while():
    world, _, hosts = _fleet(1)
    agents = SlowAgents(world, {hosts[0]: 29.0})
    (run,) = world.spoke.runs.values()
    world.spoke.tick()
    assert run.page_limit == 100
    agents.delays.clear()
    world.agent.events = [{"seq": 1, "type": "e"}]
    world.spoke.tick()
    assert run.page_limit == 200


def test_deliveries_sent_once_to_dead_agents_are_bounded_together():
    count = 7  # and a healthy one: as many as are claimed at once
    world = World()
    intents, hosts = [], []
    for n in range(count + 1):
        intents.append(world.offer())
        world.spoke.tick()
        hosts.append(f"10.2.0.{n + 1}")
        world.k8s.add_pod(workload_name(UUID(intents[-1]["intent_id"])), phase="Running",
                          state={"running": {"startedAt": "t0"}}, ip=hosts[-1])
    agents = SlowAgents(world, dict.fromkeys(hosts[:-1], 29.0))
    sent = [world.deliver(intent, kind="abandon") for intent in intents]
    started = agents.now
    for _ in range(count):
        before = agents.now
        world.hub.now = NOW + timedelta(seconds=agents.now - started)
        world.spoke.tick()
        assert agents.now - before <= _TICK_LIMIT
        if len(world.hub.settles) == len(sent):
            break
    settled = {path.split("/")[2]: body for path, body in world.hub.settles}
    assert len(settled) == count + 1
    # The healthy one got through; the others were sent once, or not at all.
    assert settled[sent[-1]["delivery_id"]]["status"] == "accepted"
    assert {settled[d["delivery_id"]]["status"] for d in sent[:-1]} <= {"uncertain", "rejected"}


def test_an_abandon_that_waits_for_the_run_to_stop_is_not_uncertain():
    world, _, hosts = _fleet(1)
    intent = {"organization_id": str(TENANT),
              "intent_id": str(next(iter(world.spoke.workloads))[1])}
    SlowAgents(world, {hosts[0]: 5.5})  # as long as miragen waits, and a little
    world.spoke._turns.work = 0.0
    delivery = world.deliver(intent, kind="abandon")
    world.spoke.handle_delivery(ClaimedDelivery.from_json(delivery))
    assert next(iter(world.spoke.sent_once.values()))[0] == "accepted"


def test_the_hubs_time_does_not_make_an_agent_slow_and_is_limited():
    world, _, _ = _fleet(30)
    agents = SlowAgents(world, {})
    world.agent.events = [{"seq": 1, "type": "e"}]
    push = world.spoke.events.push_events

    def slowly(*page):
        agents.now += 3.0
        return push(*page)

    world.spoke.events = SimpleNamespace(push_events=slowly)
    for _ in range(8):
        before = agents.now
        world.spoke.tick()
        assert agents.now - before <= 30
        assert not any(tracked.slow for tracked in world.spoke.workloads.values())
    assert len({path for path, _ in world.hub.pages}) == 30  # every run had its turn


def test_a_tick_without_time_for_all_says_so_once(caplog):
    world, _, hosts = _fleet(12)
    SlowAgents(world, dict.fromkeys(hosts, 29.0))
    for _ in range(2):
        caplog.clear()
        world.spoke.tick()
    (message,) = [r.getMessage() for r in caplog.records if "no time left" in r.getMessage()]
    assert "10 workload(s)" in message and "mw-" in message


@pytest.mark.parametrize("seconds", [0, -1, 11, 30])
def test_an_agent_timeout_no_agent_would_get_is_refused(seconds):
    with pytest.raises(SpokeConfigInvalid, match="agent_timeout_seconds"):
        _config(agent_timeout_seconds=seconds)


def test_a_minted_token_with_no_time_to_hand_it_over_is_kept():
    world = World()
    world.running()
    tracked = next(iter(world.spoke.workloads.values()))
    tracked.model_expires_at = world.hub.now
    tracked.slow = True
    world.spoke._turns.work = 0.0
    world.spoke.refresh_model_tokens()
    assert world.agent.model_tokens == [] and tracked.model_unpushed is not None
    world.spoke._turns.work = 20.0
    world.spoke.refresh_model_tokens()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-1"]


# -- answers that are not the peer's own ------------------------------------

NOT_AN_OBJECT = pytest.mark.parametrize("content", [b"<html>ok</html>", b"[]", b"null"])


@NOT_AN_OBJECT
def test_an_agents_success_without_an_object_is_an_unknown_outcome(content):
    agents = AgentClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=content)))
    calls = [
        lambda: agents.start_turn("http://a", "t", instance="main", prompt="p",
                                  idempotency_key="k"),
        lambda: agents.control_run("http://a", "t", "r", "abandon"),
        lambda: agents.events("http://a", "t", "r", after=0),
        lambda: agents.get_turn("http://a", "t", instance="main", turn_id="t"),
        lambda: agents.run_record("http://a", "t", "r"),
    ]
    for call in calls:
        with pytest.raises(AgentOutcomeUnknown):
            call()


@NOT_AN_OBJECT
def test_a_hubs_success_without_an_object_received_nothing(content):
    hub = HubClient("https://hub.invalid", "mrsp_" + "x" * 43, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=content)))
    calls = [
        lambda: hub.claim_intents(1),
        lambda: hub.claim_deliveries(1),
        lambda: hub.open_runs(),
        lambda: hub.push_events(UUID(int=1), {}, {}),
    ]
    for call in calls:
        with pytest.raises(HubUnavailable):
            call()


@pytest.mark.parametrize("answer", [
    httpx.Response(200), httpx.Response(204), httpx.Response(200, json={}),
    httpx.Response(200, json={"last_event_sequence": "7"}),
])
def test_an_event_page_without_the_hubs_cursor_was_not_received(answer):
    hub = HubClient("https://hub.invalid", "mrsp_" + "x" * 43,
                    transport=httpx.MockTransport(lambda request: answer))
    with pytest.raises(HubUnavailable):
        hub.push_events(UUID(int=1), {}, {})


def test_events_a_proxy_swallowed_are_sent_again():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.agent.events = [{"seq": 1, "type": "e"}]
    sink = world.spoke.events
    proxied = HubClient("https://hub.invalid", "mrsp_" + "x" * 43, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"<html>")))
    world.spoke.events = proxied
    with pytest.raises(HubUnavailable):
        world.spoke.relay()
    world.spoke.events = sink
    world.spoke.monotonic = lambda: 10.0  # after the pause a failed page gets
    world.spoke.tick()
    assert _relayed(world) == [1]


def test_one_workloads_refused_report_does_not_stop_the_tick():
    world = World()
    first = world.offer()
    world.spoke.tick()
    second = world.offer()
    world.spoke.tick()
    for intent in (first, second):
        name = workload_name(UUID(intent["intent_id"]))
        world.k8s.add_pod(name, phase="Running", state={"running": {"startedAt": "t"}})
    world.hub.fail["observations"] = 404
    world.spoke.tick()
    phases = [body["phase"] for _, body in world.hub.reports]
    assert phases.count("running") == 1  # the other one was refused, the tick went on


def _ended_job(world):
    intent = world.offer()
    world.spoke.tick()
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.objects["jobs"][name]["status"] = {"failed": 1}
    world.k8s.add_pod(name, phase="Failed", state={"terminated": {"exitCode": 1}})
    return name


def test_a_status_report_the_hub_refuses_as_invalid_goes_up_bare():
    world = World()
    name = _ended_job(world)
    world.hub.fail["observations"] = 422
    world.spoke.tick()
    assert world.hub.reports[-1][1] == {"generation": 1, "attempt": 1, "phase": "failed"}
    assert name not in world.k8s.objects["jobs"]  # the hub has its ending: cleaned up


def test_a_status_report_refused_even_bare_is_tried_again_later():
    world = World()
    name = _ended_job(world)
    world.hub.fail["observations"] = [422, 413]
    before = list(world.timeline).count(("hub", "observations"))
    for _ in range(3):
        world.spoke.tick()
    assert list(world.timeline).count(("hub", "observations")) == before + 2
    # The hub has not heard the ending, so the Job stays.
    assert name in world.k8s.objects["jobs"] and world.spoke.workloads
    world.spoke.monotonic = lambda: 10.0
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "failed" and "exit_code" in world.hub.reports[-1][1]
    assert name not in world.k8s.objects["jobs"] and not world.spoke.workloads
    assert world.spoke._held == {}


@pytest.mark.parametrize("status, sent_at_once", [(404, False), (409, False), (401, True)])
def test_a_status_report_refused_otherwise_goes_up_once_in_a_tick(status, sent_at_once):
    world = World()
    _ended_job(world)
    before = list(world.timeline).count(("hub", "observations"))
    world.hub.fail["observations"] = status
    with pytest.raises(HubRefused) if sent_at_once else nullcontext():
        world.spoke.tick()
    assert list(world.timeline).count(("hub", "observations")) == before + 1
    world.spoke.tick()  # a refused token says nothing about the report
    assert list(world.timeline).count(("hub", "observations")) == before + 1 + sent_at_once


def test_a_refused_status_does_not_hold_back_the_next_phase():
    world = World()
    world.hub.fail["observations"] = [422, 422]
    name = _ended_job(world)
    assert world.hub.reports == []
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "failed"
    assert name not in world.k8s.objects["jobs"]


def test_a_refused_status_does_not_hold_back_the_next_generation():
    world = World()
    world.hub.fail["observations"] = [422, 422]
    intent = world.offer(workload_class="persistent", deadline_at=None)
    world.spoke.tick()
    world.offer(workload_class="persistent", deadline_at=None, intent_id=intent["intent_id"],
                generation=2)
    world.spoke.tick()
    assert [(r["generation"], r["phase"]) for _, r in world.hub.reports] == [(2, "pending")]


def test_a_deleted_intent_removes_everything_including_the_volume():
    world = World()
    intent = world.offer(workload_class="persistent", deadline_at=None)
    world.spoke.tick()
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.objects["persistentvolumeclaims"][f"state-{name}-0"] = {"metadata": {"name": "x"}}
    world.hub.intents.append(dict(intent, generation=2, desired_state="deleted", attempt=2))
    world.spoke.tick()
    assert world.k8s.objects["statefulsets"] == {}
    assert world.k8s.objects["persistentvolumeclaims"] == {}
    # No pod was there, but its controller may still have been making one.
    assert world.hub.reports[-1][1]["phase"] == "deleting"
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "deleted"


def _deleting(workload_class: str = "persistent") -> tuple[World, dict, dict]:
    """A running workload whose deletion was claimed, its intent as offered,
    and its pod: the cluster took the request, the pod is shutting down."""
    world = World()
    world.k8s.pods_linger = True
    changes = {"deadline_at": None} if workload_class == "persistent" else {}
    intent = world.running(workload_class=workload_class, **changes)
    (pod,) = world.k8s.objects["pods"].values()
    world.spoke.tick()
    intent = dict(intent, generation=2, desired_state="deleted", instance_count=0, attempt=2)
    world.hub.intents.append(intent)
    world.spoke.tick()
    pod["metadata"]["deletionTimestamp"] = "2026-10-23T12:00:00Z"
    return world, intent, pod


def _said(world: World) -> list[str]:
    return [body["phase"] for _, body in world.hub.reports if body["generation"] == 2]


def _reasons(world: World) -> list[str | None]:
    return [body.get("reason") for _, body in world.hub.reports if body["generation"] == 2]


def _acked(world: World) -> list[int]:
    return [body["generation"] for _, body in world.hub.acks]


@pytest.mark.parametrize("workload_class", ["persistent", "ephemeral"])
def test_a_workload_is_deleted_only_when_its_pod_is_gone(workload_class):
    world, _, _ = _deleting(workload_class)
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting"], [1])
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted"], [1, 2])
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted"]


def test_a_pod_on_a_silent_node_is_deleting_for_as_long_as_it_takes():
    world, intent, _ = _deleting()
    now = [0.0]
    world.spoke.monotonic = lambda: now[0]
    for attempt in range(3, 33):  # the hub offers it again when its lease ends
        now[0] += 86_400
        world.hub.now += timedelta(days=1)
        world.hub.intents.append(dict(intent, attempt=attempt))
        world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting"] * 2, [1])  # again with the reason
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleting", "deleted"]
    assert world.hub.acks[-1][1]["attempt"] == 32  # under the lease it holds now


def test_what_comes_back_after_the_end_is_looked_at_every_tick():
    world, intent, _ = _deleting()
    pods = world.k8s.objects["pods"]
    kept = dict(pods)
    pods.clear()
    world.hub.fail["ack"] = 409
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted"], [1])
    pods.update(kept)
    world.hub.intents.append(dict(intent, attempt=3))
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted", "deleting"]
    pods.clear()
    world.spoke.tick()  # without another offer
    assert (_said(world)[-1], _acked(world)) == ("deleted", [1, 2])


@pytest.mark.parametrize("workload_class", ["persistent", "ephemeral"])
def test_a_workload_made_again_during_its_deletion_counts_and_is_deleted_too(workload_class):
    world, intent, pod = _deleting(workload_class)
    name = workload_name(UUID(intent["intent_id"]))
    units = world.k8s.objects["jobs" if workload_class == "ephemeral" else "statefulsets"]
    pod["metadata"].update(uid="pod-uid-2", ownerReferences=[
        {"uid": "another-unit", "controller": True}])
    units[name] = {"metadata": {"name": name, "uid": "another-unit"}}
    world.spoke.tick()
    assert (units, _said(world)) == ({}, ["deleting"])
    world.spoke.tick()
    assert _said(world) == ["deleting"]  # its pod is still there
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted"]


def test_a_unit_made_again_without_a_pod_is_looked_at_once_more():
    world, intent, _ = _deleting()
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.objects["pods"].clear()
    world.k8s.objects["statefulsets"][name] = {"metadata": {"name": name, "uid": "another-unit"}}
    world.spoke.tick()
    assert (world.k8s.objects["statefulsets"], _said(world)) == ({}, ["deleting"])
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted"]


def test_a_unit_that_is_going_is_asked_only_once():
    world, intent, _ = _deleting()
    name = workload_name(UUID(intent["intent_id"]))
    asked = world.spoke.deletions[TENANT, UUID(intent["intent_id"])].unit_uid
    world.k8s.objects["statefulsets"][name] = {"metadata": {"name": name, "uid": asked}}
    deletes = [call for call in world.k8s.calls if call[0] == "DELETE"]
    world.spoke.tick()
    assert [call for call in world.k8s.calls if call[0] == "DELETE"] == deletes


@pytest.mark.parametrize("late_pod", [True, False])
def test_it_looks_twice_even_when_the_first_look_finds_nothing(late_pod):
    world = World()
    intent = world.offer(generation=2, desired_state="deleted", instance_count=0,
                         workload_class="persistent", deadline_at=None)
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting"], [])
    if late_pod:
        name = workload_name(UUID(intent["intent_id"]))
        world.k8s.objects["pods"]["late"] = {
            "metadata": {"name": "late", "labels": {"miragen.io/workload": name}},
            "status": {"phase": "Pending"}}
        world.spoke.tick()
        assert _said(world) == ["deleting"]
        world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted"], [2])


def test_deleting_says_why_only_when_it_does_not_move_on():
    world, intent, pod = _deleting()
    world.spoke.tick()
    assert _reasons(world) == [None]
    for attempt in (3, 4):
        world.hub.intents.append(dict(intent, attempt=attempt))
        world.spoke.tick()
    waiting = f"waiting for pod {pod['metadata']['name']} to go"
    assert _reasons(world) == [None, waiting]
    world.k8s_fail.add("/pods")
    world.hub.intents.append(dict(intent, attempt=5))
    world.spoke.tick()
    assert "listing pods failed: 500" in _reasons(world)[-1]
    assert set(_said(world)) == {"deleting"}


def test_an_end_that_was_reported_is_not_followed_by_deleting():
    """Its lease ran out before the ack, so the hub offers it once more."""
    world, intent, _ = _deleting()
    world.k8s.objects["pods"].clear()
    world.hub.fail["ack"] = 409
    world.spoke.tick()
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted"], [1])
    world.hub.intents.append(dict(intent, attempt=3))
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted", "deleted"], [1, 2])
    assert world.spoke.deletions == {}


def test_a_pod_its_own_controller_made_again_is_still_the_workload():
    world, _, pod = _deleting()
    pod["metadata"]["uid"] = "pod-uid-2"
    world.spoke.tick()
    assert _said(world) == ["deleting"]


def test_a_pod_that_an_earlier_generations_job_left_behind_counts():
    world = World()
    world.k8s.pods_linger = True
    intent = world.running()
    (job,) = world.k8s.objects["jobs"].values()
    world.hub.intents.append(dict(intent, generation=2, attempt=2))
    world.spoke.tick()
    (second,) = world.k8s.objects["jobs"].values()
    assert second["metadata"]["uid"] != job["metadata"]["uid"]
    world.hub.intents.append(dict(intent, generation=3, desired_state="deleted", attempt=3))
    for _ in range(3):
        world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "deleting"
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert world.hub.reports[-1][1]["phase"] == "deleted"


def test_a_unit_that_outlasts_its_deletion_is_not_deleted():
    world, intent, _ = _deleting("ephemeral")
    name = workload_name(UUID(intent["intent_id"]))
    world.k8s.objects["pods"].clear()
    world.k8s.objects["jobs"][name] = {"metadata": {"name": name, "uid": "jobs-uid-2"}}
    assert world.spoke.deletions[TENANT, UUID(intent["intent_id"])].unit_uid == "jobs-uid-2"
    world.spoke.tick()
    assert _said(world) == ["deleting"]


@pytest.mark.parametrize("path", ["/pods", "/statefulsets"])
def test_an_api_error_leaves_it_deleting(path):
    world, _, _ = _deleting()
    world.k8s.objects["pods"].clear()
    world.k8s_fail.add(path)
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting"], [1])
    world.k8s_fail.clear()
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted"]


def test_a_delete_the_api_refused_is_asked_again():
    world = World()
    intent = world.running(workload_class="persistent", deadline_at=None)
    world.k8s_fail.add("DELETE /apis/apps")
    world.hub.intents.append(dict(intent, generation=2, desired_state="deleted", attempt=2))
    world.spoke.tick()
    assert _said(world) == ["deleting"] and world.k8s.objects["statefulsets"]
    assert "failed: 500" in _reasons(world)[0]
    world.k8s_fail.clear()
    world.spoke.tick()
    assert _said(world) == ["deleting"] and not world.k8s.objects["statefulsets"]
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert _said(world) == ["deleting", "deleted"]


def test_a_restarted_spoke_does_not_take_a_missing_unit_for_a_missing_pod():
    world, intent, _ = _deleting()
    world.spoke.deletions.clear()
    world.spoke.workloads.clear()
    world.spoke.recover()
    world.hub.intents.append(dict(intent, attempt=3))
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleting"], [1])
    world.k8s.objects["pods"].clear()
    world.spoke.tick()
    assert (_said(world)[-1], _acked(world)) == ("deleted", [1, 2])


def test_a_lost_report_of_the_end_is_not_acknowledged():
    world, intent, _ = _deleting()
    world.k8s.objects["pods"].clear()
    world.hub.fail["observations"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert _acked(world) == [1]
    world.hub.intents.append(dict(intent, attempt=3))
    world.spoke.tick()
    assert (_said(world), _acked(world)) == (["deleting", "deleted"], [1, 2])


# -- deliveries -------------------------------------------------------------

def test_a_launch_is_settled_with_its_run_and_its_events_relayed_with_the_record():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent, kind="launch")
    world.agent.events = [{"seq": 1, "type": "turn.started"}, {"seq": 2, "type": "turn.done"}]
    world.spoke.tick()
    settle = world.hub.settles[0][1]
    assert settle["status"] == "accepted"
    assert settle["result"] == {"run_id": "turn-1", "status": "running", "duplicate": False}
    path, body = world.hub.pages[0]
    assert path == f"runs/{delivery['run_intent_id']}/events"
    assert [e["seq"] for e in body["events"]["events"]] == [1, 2]
    assert body["run"]["status"] == "running"
    world.agent.status = "succeeded"
    world.spoke.tick()
    assert world.spoke.runs == {}
    assert world.hub.pages[-1][1]["run"]["status"] == "succeeded"
    assert world.hub.pages[-1][1]["events"]["events"] == []


def test_a_turn_is_settled_on_dispatch_and_its_finished_record_posted_later():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent)
    world.spoke.tick()
    settle = world.hub.settles[0][1]
    assert settle["status"] == "accepted" and "result" not in settle  # dispatched, no reply
    assert world.hub.results == []  # still running
    world.agent.turn_status["turn-1"] = "succeeded"
    world.spoke.tick()
    path, body = world.hub.results[0]
    assert path == f"deliveries/{delivery['delivery_id']}/result"
    assert body["result"]["output"] == "the reply"
    assert world.spoke.pending_results == {}


def test_a_turn_result_the_hub_no_longer_knows_is_dropped():
    world = World()
    intent = world.running()
    world.deliver(intent)
    world.spoke.tick()
    world.agent.turn_status["turn-1"] = "succeeded"
    world.hub.fail["result"] = 404
    world.spoke.tick()
    assert world.spoke.pending_results == {}


def _finished_turn(world, **record):
    intent = world.running()
    delivery = world.deliver(intent)
    world.spoke.tick()
    world.agent.turn_status["turn-1"] = "succeeded"
    world.agent.turn_record = record
    return intent, delivery


def test_a_turn_result_too_large_for_the_hub_goes_up_reduced():
    world = World()
    _finished_turn(
        world,
        prompt="p" * 1000,
        error="e" * 10_000,
        usage={"requests": 2, "input_tokens": 10, "output_tokens": 5,
               "calls": [{"input_tokens": 5}, {"input_tokens": 5}]},
        tool_calls=[{"tool_name": "read", "args": "x" * 2000, "ok": True}] * 200,
        timings={"spans": []},
    )
    world.spoke.tick()
    assert [body["result"] for _, body in world.hub.results] == [{
        "run_id": "turn-1", "status": "succeeded", "output": "the reply", "error": "e" * 4_000,
        "usage": {"requests": 2, "input_tokens": 10, "output_tokens": 5},
        "truncated": True,
        "omitted": ["error", "prompt", "timings", "tool_calls", "usage.calls"]}]
    assert world.spoke.pending_results == {}


@pytest.mark.parametrize("reply", [
    "x" * 300 * 1024, "x" * 2 * 1024 * 1024,  # the hub: 422, then 413
    "\u6f22" * 50_000, "\U0001f600" * 30_000])  # few characters, six or twelve bytes each
def test_a_reply_too_large_for_the_hub_is_cut_to_fit_and_said_so(reply):
    world = World()
    _finished_turn(world, output=reply)
    world.spoke.tick()
    result = world.hub.results[0][1]["result"]
    kept = result.pop("output")
    assert result == {"run_id": "turn-1", "status": "succeeded", "truncated": True,
                      "omitted": ["output"]}
    assert reply.startswith(kept) and len(json.dumps(kept)) > 190 * 1024
    assert world.spoke.pending_results == {}


def test_a_refused_turn_result_with_nothing_to_leave_out_is_not_sent_twice():
    world = World()
    _finished_turn(world)
    world.hub.fail["result"] = 422
    world.spoke.tick()
    assert list(world.timeline).count(("hub", "result")) == 1
    assert world.hub.results == [] and len(world.spoke.pending_results) == 1


def test_a_turn_result_refused_even_reduced_is_tried_again_later(caplog):
    world = World()
    _, delivery = _finished_turn(world, prompt="p")
    world.hub.fail["result"] = [422, 422]
    world.spoke.tick()
    world.spoke.tick()
    assert list(world.timeline).count(("hub", "result")) == 2
    said = caplog.records[-1].getMessage()
    assert "turn-1" in said and delivery["delivery_id"] in said
    world.spoke.monotonic = lambda: 10.0
    world.spoke.tick()
    assert world.hub.results[0][1]["result"]["prompt"] == "p"  # in full, now that it is taken
    assert world.spoke.pending_results == {}


def test_a_refused_turn_result_does_not_hold_up_a_later_one():
    world = World()
    intent, _ = _finished_turn(world, prompt="p")
    later = world.deliver(intent)
    world.hub.fail["result"] = [422, 422]
    world.spoke.tick()
    world.agent.turn_status["turn-2"] = "succeeded"
    world.spoke.tick()
    assert [path for path, _ in world.hub.results] == [
        f"deliveries/{later['delivery_id']}/result"]


def test_the_reduced_turn_result_is_retried_when_the_hub_is_away():
    world = World()
    _finished_turn(world, prompt="p")
    world.hub.fail["result"] = [422, 503]
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert len(world.spoke.pending_results) == 1
    world.spoke.monotonic = lambda: 10.0  # after the pause a failed one gets
    world.hub.fail["result"] = 422
    world.spoke.tick()
    assert world.hub.results[0][1]["result"]["omitted"] == ["prompt"]
    assert world.spoke.pending_results == {}


def test_both_posts_of_a_refused_turn_result_are_on_the_hubs_time():
    world = World()
    _finished_turn(world, prompt="p")
    now, post = [0.0], world.spoke.hub.post_turn_result

    def slow(delivery_id, record):
        now[0] += 3.0
        post(delivery_id, record)

    world.spoke.monotonic = lambda: now[0]
    world.spoke.hub.post_turn_result = slow
    world.hub.fail["result"] = 422
    world.spoke.tick()
    assert len(world.hub.results) == 1 and world.spoke._turns.hub == _HUB_SECONDS - 6.0


def test_a_turn_whose_outcome_is_unknown_is_left_for_the_hub_to_offer_again():
    world = World()
    intent = world.running()
    world.deliver(intent)
    world.agent.raise_on["/turns"] = httpx.ReadTimeout
    world.spoke.tick()
    assert world.hub.settles == []


def test_a_resume_with_an_unknown_outcome_is_uncertain_and_never_sent_again():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent, kind="resume")
    world.agent.raise_on["/resume"] = httpx.ReadTimeout
    world.hub.fail["settle"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    world.hub.deliveries.append(delivery)  # even if it were offered again
    world.spoke.tick()
    assert len(_agent_calls(world, "/resume")) == 1
    assert world.hub.settles[-1][1]["status"] == "uncertain"


def test_every_settle_is_retried_with_its_result():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.hub.fail["settle"] = 503
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    assert world.hub.settles == []
    world.spoke.tick()
    assert world.hub.settles[0][1]["result"]["run_id"] == "turn-1"
    assert len(_agent_calls(world, "/turns")) == 1


def test_a_pending_settle_the_hub_does_not_know_is_dropped():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.hub.fail["settle"] = [503, 404]
    with pytest.raises(HubUnavailable):
        world.spoke.tick()
    world.spoke.tick()
    assert world.spoke.pending_settles == {}


def test_a_resume_that_never_left_is_rejected_not_uncertain():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="abandon")
    world.agent.raise_on["/abandon"] = httpx.ConnectError
    world.spoke.tick()
    assert world.hub.settles[0][1]["status"] == "rejected"


def test_an_at_most_once_delivery_past_its_lease_is_never_forwarded():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="resume", lease_expires_at=(NOW - timedelta(seconds=1)).isoformat())
    world.spoke.tick()
    assert _agent_calls(world, "/resume") == []
    assert world.hub.settles[0][1] == {"attempt": 1, "status": "rejected",
                                       "detail": "lease_expired"}


def test_at_most_once_deliveries_go_first_in_a_batch():
    world = World()
    intent = world.running()
    world.deliver(intent)
    world.deliver(intent, kind="abandon")
    world.spoke.tick()
    forwarded = [w for who, w in world.timeline if who == "agent" and w.startswith("POST")]
    assert forwarded[0].endswith("/abandon") and forwarded[1].endswith("/turns")


def test_a_launch_without_credentials_is_refused():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch", credentials=None)
    world.spoke.tick()
    assert _agent_calls(world, "/turns") == []
    assert world.hub.settles[0][1]["status"] == "rejected"


def test_a_launchs_minted_credentials_are_forwarded_into_the_turn():
    world = World()
    intent = world.running()
    bodies = []
    original = world.agent.handler

    def capture(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/turns"):
            bodies.append(json.loads(request.content))
        return original(request)

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(capture))
    world.deliver(intent, kind="launch",
                  credentials={"secret_env": {"MIRARUN_MCP_TOKEN": "minted"}})
    world.spoke.tick()
    assert bodies[0]["credentials"] == {"secret_env": {"MIRARUN_MCP_TOKEN": "minted"}}


def test_credentials_keyed_by_binding_name_are_refused_not_dropped():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch", credentials={"secrets": {"mirarun-mcp": "minted"}})
    world.spoke.tick()
    assert world.hub.settles[0][1]["status"] == "rejected"
    assert world.agent.forwarded == []


def test_a_delivery_for_an_intent_this_spoke_does_not_run_is_rejected():
    world = World()
    world.deliver({"organization_id": str(TENANT), "intent_id": str(uuid4())})
    world.spoke.tick()
    assert world.hub.settles[0][1]["status"] == "rejected"


def test_an_abandon_the_agent_answered_is_not_sent_again():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent, kind="abandon")
    world.spoke.tick()
    world.hub.deliveries.append(delivery)
    world.spoke.tick()
    assert len(_agent_calls(world, "/abandon")) == 1


def test_a_cluster_api_failure_in_one_delivery_does_not_stop_the_tick():
    world = World()
    intent = world.running()
    world.deliver(intent)
    world.k8s_fail.add("/pods")
    world.spoke.tick()  # contained: no exception
    world.k8s_fail.clear()
    world.hub.deliveries.extend(world.hub.claimed.values())
    world.spoke.tick()
    assert world.hub.settles[0][1]["status"] == "accepted"


# -- events -----------------------------------------------------------------

def test_events_written_just_before_the_run_stops_are_still_relayed():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    assert world.hub.pages == []
    original = world.agent.handler

    def late_events(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.startswith("/runs/") and not path.endswith("/events"):
            world.agent.events = [{"seq": 1, "type": "turn.done"}]
            world.agent.status = "succeeded"
        return original(request)

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(late_events))
    world.spoke.tick()
    world.spoke.tick()
    relayed = [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]]
    assert relayed == [1]
    assert world.spoke.runs == {}


def test_relays_resume_from_the_hubs_open_runs_and_cursor():
    world = World()
    intent = world.running()
    run_intent = str(uuid4())
    world.hub.cursors[run_intent] = 2
    world.hub.open = [{"organization_id": intent["organization_id"],
                       "run_intent_id": run_intent, "intent_id": intent["intent_id"],
                       "run_id": "run-7", "last_event_sequence": 2}]
    world.agent.events = [{"seq": n, "type": "e"} for n in (1, 2, 3, 4)]
    world.spoke.resync_open_runs()
    world.spoke.tick()
    relayed = [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]]
    assert relayed == [3, 4]  # nothing replayed: the old hub would refuse it


def test_the_cursor_follows_the_hubs_answer():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.hub.cursors[delivery["run_intent_id"]] = 0
    world.agent.events = [{"seq": 1, "type": "e"}]
    world.spoke.tick()
    run = next(iter(world.spoke.runs.values()))
    assert run.after == 1


def test_a_too_large_page_is_halved_until_it_fits():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.agent.events = [{"seq": n, "type": "e"} for n in range(1, 5)]
    world.hub.fail["events"] = [413, 413]
    world.spoke.tick()
    world.spoke.tick()
    world.spoke.tick()
    # 413, 413, then it fits, and it stays at what fits.
    assert world.agent.limits[1:4] == [200, 100, 50] and set(world.agent.limits[4:]) == {50}
    relayed = [e["seq"] for _, page in world.hub.pages for e in page["events"]["events"]]
    assert relayed == [1, 2, 3, 4]


def test_an_oversized_event_goes_up_as_its_envelope():
    world = World()
    intent = world.running()
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.agent.events = [{"seq": 1, "schema": "run-event/1", "type": "tool.output", "ts": "t",
                           "output": "x" * (300 * 1024)}]
    world.spoke.tick()
    event = world.hub.pages[0][1]["events"]["events"][0]
    # The hub's envelope needs seq, schema, type and ts; all survive.
    assert event == {"seq": 1, "schema": "run-event/1", "type": "tool.output", "ts": "t",
                     "truncated": True}


def test_a_resumed_run_is_relayed_again():
    world = World()
    intent = world.running()
    delivery = world.deliver(intent, kind="resume")
    world.agent.events = [{"seq": 1, "type": "e"}]
    world.spoke.tick()
    assert world.hub.pages[0][0] == f"runs/{delivery['run_intent_id']}/events"


def test_claims_long_poll_when_idle_and_return_at_once_while_relaying():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    assert ("intents/claim", 5) in world.hub.waits
    assert ("deliveries/claim", 25) in world.hub.waits
    world.k8s.add_pod(workload_name(UUID(intent["intent_id"])), phase="Running",
                      state={"running": {"startedAt": "t"}})
    world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.hub.waits.clear()
    world.spoke.tick()
    assert world.hub.waits == [("intents/claim", 0), ("deliveries/claim", 0)]


# -- the loop ---------------------------------------------------------------

def test_a_refusing_hub_makes_the_loop_back_off():
    world = World()
    world.hub.fail["claim"] = [401, 401]
    sleeps: list[float] = []
    stops = iter([False, False, False, True])
    world.spoke.run_forever(should_stop=lambda: next(stops), sleep=sleeps.append)
    assert len(sleeps) >= 2 and sleeps[1] > sleeps[0] > 0


def test_recover_picks_up_running_workloads_from_their_labels():
    world = World()
    intent = world.offer()
    world.spoke.tick()
    fresh = World()
    fresh.spoke.driver = world.spoke.driver
    fresh.spoke.recover()
    tracked = fresh.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    assert tracked.organization_id == TENANT and tracked.generation == 1


def test_config_refuses_an_inline_token_and_unlisted_images():
    with pytest.raises(SpokeConfigInvalid):
        _config(hub={"url": "https://hub.invalid"})
    with pytest.raises(SpokeConfigInvalid):
        _config(classes={"ephemeral": {"image": "elsewhere/img:latest",
                                       "service_account_name": "sa"}})


def _gateway_class(url):
    return {"ephemeral": {"image": IMAGE, "service_account_name": "agent-sandbox",
                          "model_gateway_url": url}}


@pytest.mark.parametrize("url", [
    "https://gateway.invalid",
    "http://luotsi.luotsi.svc.cluster.local:8080",
    "http://luotsi.luotsi.svc:8080",
    "http://luotsi.luotsi.svc.cluster.local.:8000",
    "http://luotsi.luotsi.svc.cluster.local:8000/",
])
def test_config_accepts_https_or_a_cluster_local_http_gateway(url):
    config = _config(classes=_gateway_class(url))
    assert config.classes["ephemeral"].model_gateway_url == url


@pytest.mark.parametrize("url", [
    "http://gateway.invalid",
    "http://luotsi.example.com",
    "http://evil.svc.cluster.local.example.com",
    "http://svc.cluster.local.attacker.invalid",
    "ftp://luotsi.luotsi.svc.cluster.local",
    "https://",
    "luotsi.luotsi.svc.cluster.local",
    # Node (WHATWG) reads `\\` as `/` and honours userinfo; Python's urlsplit
    # doesn't, so these looked cluster-local to the old check while Claude
    # Code would send the token to evil.com.
    "http://evil.com\\@luotsi.luotsi.svc",
    "http://evil.com\\luotsi.svc.cluster.local",
    "http://u@evil.com@luotsi.luotsi.svc",
    "http://evil.com@luotsi.luotsi.svc",
    "http://luotsi%2eluotsi.svc",
    "http://luotsi.luotsi.svc/%2e%2e",
    "http://luotsi.luotsi.svc\t",
    "http://luotsi.luotsi.svc\n",
    "http://luotsi\tevil.com.svc",
    "http://ｌｕｏｔｓｉ.luotsi.svc",
    "http://luo\u00adtsi.luotsi.svc",
    "http://luo\u200btsi.luotsi.svc",
    "http://[::1]:8000",
    "https://[fe80::1]",
    "http://.svc",
    "http://svc",
    "http://LUOTSI.luotsi.svc",
    "http://luotsi.luotsi.svc:0",
    "http://luotsi.luotsi.svc:99999",
    "http://luotsi.luotsi.svc?x=1",
    "http://luotsi.luotsi.svc#frag",
    "https://evil.com\\@gateway.invalid",
])
def test_config_refuses_plain_http_outside_the_cluster(url):
    with pytest.raises(SpokeConfigInvalid, match="model_gateway_url"):
        _config(classes=_gateway_class(url))


def test_unused_imports_are_real():
    assert HubRefused and SpawnOperationFailed


def test_with_the_published_hub_a_replay_is_skipped_and_the_cursor_followed():
    world = World()
    world.hub.replays = "skip"
    intent = world.running()
    delivery = world.deliver(intent, kind="launch")
    world.spoke.tick()
    world.hub.cursors[delivery["run_intent_id"]] = 3  # the hub already has 1..3
    world.agent.events = [{"seq": n, "type": "e"} for n in range(1, 6)]
    world.spoke.tick()
    run = next(iter(world.spoke.runs.values()))
    assert run.after == 5
    assert world.hub.cursors[delivery["run_intent_id"]] == 5


def test_a_turn_result_that_conflicts_is_dropped():
    world = World()
    intent = world.running()
    world.deliver(intent)
    world.spoke.tick()
    world.agent.turn_status["turn-1"] = "succeeded"
    world.hub.fail["result"] = 409
    world.spoke.tick()
    assert world.spoke.pending_results == {}



# -- model tokens (ADR-045 §5) ------------------------------------------------

def _model(minutes: float, token: str = "claim-token") -> dict:
    return {"env": "MODEL_TOKEN", "token": token,
            "expires_at": (NOW + timedelta(minutes=minutes)).isoformat()}


def _launch_with_model(world, minutes: float) -> dict:
    intent = world.running()
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": _model(minutes)})
    world.spoke.tick()
    return intent


def test_a_launchs_model_token_goes_into_the_turn_never_into_secret_env():
    world = World()
    intent = world.running()
    bodies = []
    original = world.agent.handler

    def capture(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/turns"):
            bodies.append(json.loads(request.content))
        return original(request)

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(capture))
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": _model(15)})
    world.spoke.tick()
    assert bodies[0]["credentials"] == {"model": _model(15)}
    tracked = world.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    assert tracked.model_expires_at == NOW + timedelta(minutes=15)


def test_a_token_far_from_expiry_is_left_alone():
    world = World()
    _launch_with_model(world, minutes=14)
    world.spoke.tick()
    assert world.hub.minted == {} and world.agent.model_tokens == []


def test_a_token_near_expiry_is_refreshed_and_handed_to_the_agent():
    world = World()
    intent = _launch_with_model(world, minutes=4)
    world.spoke.tick()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-1"]
    tracked = world.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    assert tracked.model_expires_at == NOW + timedelta(minutes=15)


def test_a_429_waits_a_minute_before_asking_again():
    world = World()
    intent = world.running()
    world.hub.minted[intent["intent_id"]] = [NOW]  # minted just now: the next one is a 429
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": _model(4)})
    world.spoke.tick()
    world.spoke.tick()
    assert len([k for who, k in world.timeline if who == "hub" and k == "token"]) == 1
    assert world.agent.model_tokens == []
    world.hub.now = NOW + timedelta(seconds=61)
    world.spoke.tick()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-2"]


def test_a_token_the_agent_did_not_take_is_pushed_again_without_minting_another():
    world = World()
    intent = world.running()
    world.agent.raise_on["/credentials/model"] = httpx.ConnectError  # the first hand-over fails
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": _model(4)})
    world.spoke.tick()
    assert world.agent.model_tokens == [] and sum(len(v) for v in world.hub.minted.values()) == 1
    world.agent.raise_on.clear()
    world.hub.now = NOW + timedelta(seconds=16)  # past the push retry, inside the mint minute
    world.spoke.tick()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-1"]
    assert sum(len(v) for v in world.hub.minted.values()) == 1


def test_an_ended_workload_gets_no_new_token():
    world = World()
    intent = _launch_with_model(world, minutes=14)
    tracked = world.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    tracked.last_phase = "succeeded"
    tracked.model_expires_at = NOW + timedelta(minutes=1)
    world.spoke.refresh_model_tokens()
    assert world.hub.minted == {}


def test_model_tokens_are_never_logged_by_the_spoke(caplog):
    caplog.set_level(logging.DEBUG)
    world = World()
    _launch_with_model(world, minutes=4)
    world.agent.raise_on["/credentials/model"] = httpx.ConnectError
    world.spoke.tick()
    assert "minted-1" not in caplog.text and "claim-token" not in caplog.text
    assert "minted-1" not in repr(world.spoke.workloads)


def test_an_agents_error_detail_is_scrubbed_before_it_is_settled_or_logged(caplog):
    caplog.set_level(logging.DEBUG)
    world = World()
    intent = world.running()
    # Token-shaped (three dotted segments) but plainly a test value.
    leaked = "test-header-segment.test-claims-segment.test-signature"
    original = world.agent.handler

    def echoing(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/turns"):
            return httpx.Response(422, json={"detail": f"bad: {{'token': '{leaked}'}}"})
        return original(request)

    world.spoke.agents = AgentClient(transport=httpx.MockTransport(echoing))
    world.deliver(intent, kind="launch", credentials={"secret_env": {}, "model": _model(15)})
    world.spoke.tick()
    settle = world.hub.settles[0][1]
    assert settle["status"] == "rejected" and leaked not in settle["detail"]
    assert "[redacted]" in settle["detail"] and leaked not in caplog.text


def test_a_stale_unpushed_token_is_replaced_not_handed_over():
    world = World()
    intent = _launch_with_model(world, minutes=14)
    tracked = world.spoke.workloads[TENANT, UUID(intent["intent_id"])]
    tracked.model_unpushed = _model(-1, token="stale")
    tracked.model_expires_at = NOW + timedelta(minutes=1)
    world.spoke.refresh_model_tokens()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-1"]


def test_after_a_restart_gateway_workloads_are_refreshed_at_once():
    world = World(classes={
        "ephemeral": {"image": IMAGE, "service_account_name": "agent-sandbox",
                      "model_gateway_url": "https://gateway.invalid"},
        "persistent": {"image": IMAGE, "service_account_name": "agent-sandbox",
                       "storage_size": "10Gi"}})
    intent = world.running()
    restarted = Spoke(config=world.spoke.config, hub=world.spoke.hub, driver=world.spoke.driver,
                      agents=world.spoke.agents, clock=lambda: world.hub.now,
                      new_token=lambda: "internal-1", monotonic=lambda: 0.0)
    restarted._next_resync = float("inf")
    restarted._open_runs_supported = False
    restarted.recover()
    tracked = restarted.workloads[TENANT, UUID(intent["intent_id"])]
    assert tracked.model_expires_at == NOW
    restarted.refresh_model_tokens()
    assert [t["token"] for t in world.agent.model_tokens] == ["minted-1"]


def test_a_stopped_run_is_relayed_until_the_agent_says_it_has_ended():
    """An abandon the agent accepts can answer `running` (asked, not yet
    stopped): the relay goes on until the record says `abandoned`."""
    world = World()
    intent = world.running()
    world.deliver(intent, kind="abandon")
    world.agent.events = [{"seq": 1, "type": "run.cancel_requested"}]
    for _ in range(3):  # nothing new to relay, but the run has not ended
        world.spoke.tick()
        assert world.spoke.runs
    assert world.hub.settles[0][1]["status"] == "accepted"
    assert {page["run"]["status"] for _, page in world.hub.pages} == {"running"}
    world.agent.events.append({"seq": 2, "type": "turn.cancelled"})
    world.agent.status = "abandoned"
    world.spoke.tick()
    world.spoke.tick()
    assert world.hub.pages[-1][1]["run"]["status"] == "abandoned" and world.spoke.runs == {}
