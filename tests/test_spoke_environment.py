"""An agent's environment on the spoke (MiraRun ADR-066, slice 5): checked here,
given whole or not at all, mounted read-only from a ConfigMap of its own, and
reported as the pod itself carries it. Off unless a namespace allows it."""

from __future__ import annotations

import copy
import json
import logging
from uuid import UUID

import httpx
import pytest

from miragen.daemon.spawn.base import SpawnOperationFailed
from miragen.daemon.spawn.kubernetes_workloads import (
    ENVIRONMENT_HASH_ANNOTATION,
    ENVIRONMENT_PREFIX,
    NETWORK_LEVEL_LABEL,
    KubernetesWorkloadDriver,
)
from miragen.daemon.spoke.config import EnvironmentPolicy, SpokeConfigInvalid
from miragen.daemon.spoke.loop import workload_name
from miragen.daemon.spoke.resolve import EdfRefused, check_environment, source_sha256
from miragen.edf_v1alpha2 import environment_sha256, validate_environment
from tests import test_spoke_pull_mode
from tests.spoke_fakes import ContractViolation
from tests.test_kubernetes_workloads import NS, FakeKubernetes
from tests.test_spoke_earlier_pod import LEASE, _later, _restart
from tests.test_spoke_pull_mode import IMAGE, OTHER, TENANT, World, _config

VALUE = "a value nobody else may repeat"
RUNNING = {"desired_state": "running", "instance_count": 1}
STOPPED = {"desired_state": "stopped", "instance_count": 0}
DELETED = {"desired_state": "deleted", "instance_count": 0}
SAYS_NOTHING = object()
CLASSES = ["persistent", "ephemeral"]


class Cluster(FakeKubernetes):
    """With what the API server does about owners and `immutable`, and pods
    that have their template's volumes."""

    def __init__(self) -> None:
        super().__init__()
        self.refuses_environments = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.path.endswith("/configmaps") and request.method == "POST":
            if self.refuses_environments and "ownerReferences" in body["metadata"]:
                # As an API server or a webhook may: it repeats what it got.
                return httpx.Response(500, json={"message": f"cannot store {body}"})
        if request.method == "PUT":
            old = self.objects["configmaps"].get(request.url.path.rsplit("/", 1)[-1])
            assert not (old or {}).get("immutable")
        response = super().handler(request)
        if request.method == "DELETE":
            self.collect()
        return response

    def collect(self) -> None:
        units = {unit["metadata"]["uid"] for kind in ("jobs", "statefulsets")
                 for unit in self.objects[kind].values()}
        for name, item in list(self.objects["configmaps"].items()):
            owners = item["metadata"].get("ownerReferences")
            if owners and not units & {owner["uid"] for owner in owners}:
                del self.objects["configmaps"][name]

    def add_pod(self, workload: str, **changes) -> None:
        super().add_pod(workload, **changes)
        kind = "jobs" if workload in self.objects["jobs"] else "statefulsets"
        pod = self.objects["pods"][f"{workload}-{changes.get('uid', 'pod-uid-1')}"]
        pod["spec"] = copy.deepcopy(self.objects[kind][workload]["spec"]["template"]["spec"])


def _document(**variables) -> dict:
    return {"apiVersion": "mirarun.io/v1alpha2", "kind": "Environment",
            "metadata": {"name": "data-work"},
            "spec": {"variables": {"REPORT_NOTE": VALUE, **variables}}}


def _given(document: dict | None = None) -> dict:
    document = document or _document()
    return {"document": document,
            "sha256": environment_sha256(validate_environment(document))}


def _namespaces(**changes) -> dict:
    return {NS: {"classes": ["ephemeral", "persistent"], "organizations": [str(TENANT)],
                 "environment": {"levels": ["closed"], "classes": CLASSES}, **changes}}


OFF = {NS: {"classes": ["ephemeral", "persistent"], "organizations": [str(TENANT)]}}


class Place(World):
    """A spoke, and one agent on it."""

    def __init__(self, workload_class: str = "persistent", namespaces: dict | None = None) -> None:
        super().__init__(namespaces=namespaces or _namespaces())
        self.claims: list[dict] = []
        route = self.hub._route

        def record(path, parts, kind, body):
            if path == "intents/claim":
                self.claims.append(body)
            return route(path, parts, kind, body)

        self.hub._route = record
        self.intent = self.offer(workload_class=workload_class, deadline_at=None)
        self.hub.intents.clear()
        self.name = workload_name(UUID(self.intent["intent_id"]))
        self.kind = "jobs" if workload_class == "ephemeral" else "statefulsets"

    def give(self, generation: int, environment, desired: dict = RUNNING, *,
             breaks_contract: bool = False, **changes) -> None:
        offered = {**self.intent, "generation": generation, **desired, **changes}
        if environment is not SAYS_NOTHING:
            offered["environment"] = environment
        if breaks_contract:
            self.hub.offer_broken_environment(offered)
        else:
            self.hub.intents.append(offered)
        self.spoke.tick()

    def pod(self, uid: str = "pod-uid-1") -> dict:
        """The controller makes a pod, which starts if what it mounts is there."""
        assert self.unit["spec"].get("replicas", 1) == 1
        mounted = _environment_volume(self.unit["spec"]["template"])
        assert mounted is None or mounted in self.environments
        self.k8s.add_pod(self.name, phase="Running", state={"running": {}}, uid=uid)
        self.spoke.tick()
        return self.k8s.objects["pods"][f"{self.name}-{uid}"]

    def pod_goes(self, uid: str = "pod-uid-1") -> None:
        del self.k8s.objects["pods"][f"{self.name}-{uid}"]

    @property
    def unit(self) -> dict | None:
        return self.k8s.objects[self.kind].get(self.name)

    @property
    def environments(self) -> dict[str, dict]:
        return {name: item for name, item in self.k8s.objects["configmaps"].items()
                if name.startswith(ENVIRONMENT_PREFIX)}

    def reports(self, generation: int) -> list[dict]:
        return [body for _, body in self.hub.reports if body["generation"] == generation]

    def written(self) -> list[str]:
        return [what for who, what in self.timeline if who == "k8s"]

    def configure(self, namespaces: dict) -> None:
        """Another configuration takes a restart."""
        self.spoke.config = _config(namespaces=namespaces)
        _restart(self)


@pytest.fixture(autouse=True)
def _cluster(monkeypatch):
    monkeypatch.setattr(test_spoke_pull_mode, "FakeKubernetes", Cluster)


def _environment_volume(pod: dict) -> str | None:
    return next((volume["configMap"]["name"] for volume in pod["spec"]["volumes"]
                 if volume["name"] == "environment"), None)


def _marks(pod: dict) -> tuple:
    return ((pod["metadata"].get("annotations") or {}).get(ENVIRONMENT_HASH_ANNOTATION),
            (pod["metadata"].get("labels") or {}).get(NETWORK_LEVEL_LABEL),
            _environment_volume(pod))


# -- given --------------------------------------------------------------------

@pytest.mark.parametrize("workload_class", CLASSES)
def test_the_pod_gets_the_file_read_only_and_the_three_marks(workload_class):
    place = Place(workload_class)
    given = _given(_document(A_QUOTE="it's"))
    place.give(1, given)
    ((name, configmap),) = place.environments.items()
    assert configmap["immutable"] is True
    assert configmap["data"] == {
        "variables.sh": f"export A_QUOTE='it'\\''s'\nexport REPORT_NOTE='{VALUE}'\n"}
    (owner,) = configmap["metadata"]["ownerReferences"]
    assert (owner["name"], owner["uid"]) == (place.name, place.unit["metadata"]["uid"])
    assert configmap["metadata"]["labels"]["miragen.io/organization"] == TENANT.hex

    pod = place.unit["spec"]["template"]
    assert _marks(pod) == (given["sha256"], "closed", name)
    assert given["sha256"][:16] in name
    container = pod["spec"]["containers"][0]
    assert {"name": "environment", "mountPath": "/etc/miragen/environment",
            "readOnly": True} in container["volumeMounts"]
    assert {"name": "MIRAGEN_SHELL_ENV_FILE",
            "value": "/etc/miragen/environment/variables.sh"} in container["env"]
    volume = next(v for v in pod["spec"]["volumes"] if v["name"] == "environment")
    assert "optional" not in volume["configMap"]
    # The variables themselves are in that file and nowhere else.
    assert VALUE not in json.dumps([place.k8s.objects["jobs"], place.k8s.objects["statefulsets"]])
    assert all(VALUE not in json.dumps(item) for item_name, item
               in place.k8s.objects["configmaps"].items() if item_name != name)


def test_a_new_statefulset_makes_no_pod_before_its_environment_is_there():
    place = Place()
    place.k8s.refuses_environments = True
    place.give(1, _given())
    assert place.unit["spec"]["replicas"] == 0
    assert place.reports(1)[-1]["phase"] == "apply_failed" and place.hub.acks == []
    place.k8s.refuses_environments = False
    place.give(1, _given(), attempt=2)
    assert place.unit["spec"]["replicas"] == 1 and len(place.environments) == 1
    assert len(place.hub.acks) == 1


@pytest.mark.parametrize("restarted", [False, True])
def test_a_job_whose_environment_could_not_be_written_gets_it_on_the_next_offer(restarted):
    """Its pod waits for the ConfigMap, so nothing has started."""
    place = Place("ephemeral")
    place.k8s.refuses_environments = True
    place.give(1, _given())
    job = place.unit["metadata"]["uid"]
    assert place.environments == {} and place.hub.acks == []
    assert _marks(place.unit["spec"]["template"])[2] is not None
    place.k8s.refuses_environments = False
    _later(place, LEASE)
    if restarted:
        _restart(place)
        place.spoke._up_since -= LEASE
    place.give(1, _given(), attempt=2)
    assert len(place.environments) == 1 and len(place.hub.acks) == 1
    assert place.unit["metadata"]["uid"] == job


@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_configmap_of_that_name_that_is_not_ours_is_not_used(workload_class):
    place = Place(workload_class)
    place.give(1, _given())
    ((name, configmap),) = place.environments.items()
    for wrong in ({"data": {"variables.sh": "export OTHER='1'\n"}}, {"immutable": False},
                  {"metadata": {**configmap["metadata"], "ownerReferences": []}}):
        place.k8s.objects["configmaps"][name] = {**configmap, **wrong}
        acks = len(place.hub.acks)
        place.give(1, _given(), attempt=2)
        assert place.reports(1)[-1]["phase"] == "apply_failed", wrong
        assert len(place.hub.acks) == acks


@pytest.mark.parametrize("workload_class", CLASSES)
def test_the_same_generation_made_without_it_is_made_again(workload_class):
    """As a spoke from before environments would have made it."""
    place = Place(workload_class)
    place.give(1, SAYS_NOTHING)
    assert _marks(place.unit["spec"]["template"]) == (None, None, None)
    _restart(place)
    given = _given()
    place.give(1, given, attempt=2)
    assert _marks(place.unit["spec"]["template"])[:2] == (given["sha256"], "closed")
    assert len(place.environments) == 1


# -- refused ------------------------------------------------------------------

def _with(**spec) -> dict:
    document = _document()
    document["spec"].update(spec)
    return document


def _nested() -> dict:
    document: dict = {}
    for _ in range(100):
        document = {"x": document}
    return document


REFUSED = {
    "setup": _with(setup={"script": "true"}),
    "listed hosts": _with(network={"level": "listed", "hosts": ["pypi.org"]}),
    "the open web": _with(network={"level": "open"}),
    "hosts with closed": _with(network={"level": "closed", "hosts": ["pypi.org"]}),
    "an unknown field": _with(packages=["x"]),
    "a launch file": {**_document(), "apiVersion": "mirarun.io/v1alpha1"},
    "a later version": {**_document(), "apiVersion": "mirarun.io/v1alpha3"},
    "a reserved name": _document(PATH=VALUE),
    "a credential": _document(REPORT_KEY="ghp_" + "a1B2" * 9),
    "too deep": _nested(),
    "no object": [VALUE],
    "nothing": None,
}
# A hub that keeps the contract sends neither.
NOT_A_DOCUMENT = ("no object", "nothing")


@pytest.mark.parametrize("why", list(REFUSED))
@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_document_that_cannot_be_given_whole_changes_nothing(workload_class, why, caplog):
    caplog.set_level(logging.DEBUG)
    place = Place(workload_class)
    good = _given()
    place.give(1, good)
    place.pod()
    before = copy.deepcopy(place.k8s.objects)
    writes = len(place.written())
    place.give(2, {"document": REFUSED[why], "sha256": good["sha256"]},
               breaks_contract=why in NOT_A_DOCUMENT)
    (report,) = place.reports(2)
    assert report["phase"] == "refused" and report["reason"].startswith("environment refused: ")
    assert place.k8s.objects == before and len(place.written()) == writes
    for text in (caplog.text, json.dumps(place.hub.reports)):
        assert VALUE not in text and "ghp_" not in text


@pytest.mark.parametrize(("offered", "breaks_contract"), [
    ({"document": _document(), "sha256": "0" * 64}, False), ({"document": _document()}, True),
    ({"sha256": "0" * 64}, True), ("environment", True), ([], True), ({}, True)])
def test_a_document_that_is_not_the_one_named_is_refused(offered, breaks_contract):
    place = Place()
    place.give(1, offered, breaks_contract=breaks_contract)
    assert [body["phase"] for body in place.reports(1)] == ["refused"]
    assert place.written() == []


def test_the_fake_hub_lets_only_a_broken_environment_through():
    """So that no other answer of it goes unchecked."""
    broken = {"document": None, "sha256": "0" * 64}
    with pytest.raises(ContractViolation):
        Place().give(1, broken)
    with pytest.raises(ContractViolation):
        Place().give(1, broken, breaks_contract=True, instance_count="one")
    with pytest.raises(AssertionError, match="keeps the contract"):
        Place().give(1, _given(), breaks_contract=True)


def test_a_document_is_measured_before_anything_else_reads_it():
    with pytest.raises(EdfRefused, match="nested more than"):
        check_environment(_nested(), EnvironmentPolicy(levels=frozenset({"closed"})))


def test_a_level_that_the_place_does_not_have_is_refused():
    with pytest.raises(EdfRefused) as refused:
        check_environment(_document(), EnvironmentPolicy(levels=frozenset()))
    assert refused.value.errors[0]["code"] == "spoke_refused"


@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_class_whose_image_is_not_listed_is_given_none(workload_class):
    """An image from before the variables would carry every mark and ignore them."""
    other = next(name for name in CLASSES if name != workload_class)
    place = Place(workload_class, _namespaces(environment={
        "levels": ["closed"], "classes": [other]}))
    place.give(1, _given())
    (report,) = place.reports(1)
    assert (report["phase"], report["reason"]) == (
        "refused", f"environment refused: the image of class '{workload_class}' is not known to"
        " take an environment")
    assert place.written() == []
    place.give(2, None)
    assert place.unit is not None


def test_an_agent_with_a_class_of_its_own_goes_by_that_class():
    place = Place()
    own = {"image": IMAGE, "service_account_name": "agent-sandbox", "storage_size": "10Gi",
           "base": "persistent", "principals": [
               {"organization": str(TENANT), "principal": place.intent["principal"]}]}
    classes = {"persistent": {key: own[key] for key in (
        "image", "service_account_name", "storage_size")}, "builder": own}

    def configured(listed: list[str]):
        return _config(classes=classes, namespaces={NS: {
            "classes": ["persistent"], "organizations": [str(TENANT)],
            "environment": {"levels": ["closed"], "classes": listed}}})

    place.spoke.config = configured(["persistent"])
    place.give(1, _given())
    assert "class 'builder'" in place.reports(1)[-1]["reason"]
    place.spoke.config = configured(["builder"])
    place.give(2, _given())
    assert len(place.environments) == 1


def test_more_than_the_document_is_ignored_and_the_log_says_so(caplog):
    place = Place()
    place.give(1, {**_given(), "later": VALUE})
    assert len(place.environments) == 1
    assert "more about the environment" in caplog.text and VALUE not in caplog.text


# -- off ----------------------------------------------------------------------

@pytest.mark.parametrize("workload_class", CLASSES)
def test_without_the_key_nothing_starts_with_one_and_everything_ends(workload_class):
    place = Place(workload_class)
    given = _given()
    place.give(1, given)
    place.pod()
    place.configure(OFF)
    place.give(2, given)
    assert place.reports(2)[-1]["phase"] == "refused"
    assert place.unit["metadata"]["annotations"]["miragen.io/generation"] == "1"
    place.give(3, given, STOPPED)
    if workload_class == "persistent":
        assert place.unit["spec"]["replicas"] == 0
        assert _marks(place.unit["spec"]["template"])[0] == given["sha256"]
    else:
        assert place.unit is None
    place.k8s.objects["pods"].clear()
    place.give(4, given, DELETED)
    place.spoke.tick()
    assert place.reports(4)[-1]["phase"] == "deleted"
    assert place.k8s.objects["configmaps"] == {}


@pytest.mark.parametrize(("document", "breaks_contract"), [
    (None, True), (REFUSED["setup"], False), ([VALUE], True)])
def test_a_stop_and_a_delete_never_look_at_the_document(document, breaks_contract):
    place = Place()
    place.give(1, _given())
    place.pod()
    place.give(2, {"document": document, "sha256": "0" * 64}, STOPPED,
               breaks_contract=breaks_contract)
    assert place.unit["spec"]["replicas"] == 0
    place.k8s.objects["pods"].clear()
    place.spoke.tick()
    assert place.reports(2)[-1]["phase"] == "stopped"
    place.give(3, {"document": document, "sha256": "0" * 64}, DELETED,
               breaks_contract=breaks_contract)
    place.spoke.tick()
    assert place.reports(3)[-1]["phase"] == "deleted" and place.environments == {}


def test_only_a_spoke_that_takes_them_says_so_in_the_claim_and_the_heartbeat():
    on, off = Place(), Place(namespaces=OFF)
    for place in (on, off):
        place.spoke.tick()
    assert on.claims[0]["capabilities"] == ["environment-v1alpha2"]
    assert "capabilities" not in off.claims[0]
    assert "environment-v1alpha2" in on.hub.heartbeats[0]["capabilities"]
    assert "environment-v1alpha2" not in off.hub.heartbeats[0]["capabilities"]
    assert on.hub.heartbeats[0]["namespaces"][0]["environment"] == {
        "variables": True, "setup": False, "levels": ["closed"], "classes": sorted(CLASSES)}
    assert "environment" not in off.hub.heartbeats[0]["namespaces"][0]


@pytest.mark.parametrize("environment", [
    {}, [], "closed", {"levels": ["closed"]}, {"classes": CLASSES},
    *({"levels": levels, "classes": CLASSES} for levels in (
        [], "closed", ["open"], ["closed", "listed"], [["closed"]])),
    *({"levels": ["closed"], "classes": classes} for classes in (
        [], "persistent", ["other"], [["persistent"]])),
    {"levels": ["closed"], "classes": CLASSES, "hosts": []}])
def test_a_place_names_levels_that_are_built_and_classes_that_it_runs(environment):
    with pytest.raises(SpokeConfigInvalid):
        _config(namespaces=_namespaces(environment=environment))


def test_the_hub_cannot_be_let_set_the_level():
    with pytest.raises(SpokeConfigInvalid):
        _config(network_label_keys=[NETWORK_LEVEL_LABEL])


@pytest.mark.parametrize(("environment", "breaks_contract"), [
    ({"document": None, "sha256": "0" * 64}, True), (_given(), False)])
def test_a_first_generation_that_is_a_stop_is_stopped_whatever_the_document(
        environment, breaks_contract):
    place = Place(namespaces=OFF)
    place.give(1, environment, STOPPED, breaks_contract=breaks_contract)
    assert place.unit["spec"]["replicas"] == 0 and place.environments == {}
    assert place.reports(1)[-1]["phase"] == "stopped"


# -- changed ------------------------------------------------------------------

@pytest.mark.parametrize("environment", [_given(_document(REPORT_REGION="eu")), None])
def test_a_change_whose_file_cannot_be_written_changes_nothing(environment):
    """With the new profile beside the old pod, that one would get no work."""
    place = Place()
    place.give(1, environment and _given())
    place.pod()
    before = copy.deepcopy(place.k8s.objects)
    place.k8s.refuses_environments = True
    changed = _given(_document(REPORT_REGION="us"))
    place.give(2, changed, profile_yaml="name: another\n")
    assert place.reports(2)[-1]["phase"] == "apply_failed"
    assert place.k8s.objects == before
    place.k8s.refuses_environments = False
    place.give(2, changed, profile_yaml="name: another\n", attempt=2)
    assert _marks(place.unit["spec"]["template"])[0] == changed["sha256"]


def test_a_job_stays_while_the_next_ones_file_has_a_name_that_is_taken():
    place = Place("ephemeral")
    place.give(1, _given())
    place.pod()
    changed = _given(_document(REPORT_REGION="eu"))
    name = f"environment-{place.name}-2-{changed['sha256'][:16]}"
    place.k8s.objects["configmaps"][name] = {"metadata": {"name": name, "uid": "theirs"}}
    before = copy.deepcopy(place.k8s.objects)
    place.give(2, changed)
    assert place.reports(2)[-1]["phase"] == "apply_failed"
    assert place.k8s.objects == before


def test_only_the_file_that_was_seen_is_cleared():
    place = Place()
    place.give(1, _given())
    ((old, item),) = place.environments.items()
    get = place.k8s.handler

    def made_again_after_the_list(request):
        if request.method == "DELETE" and request.url.path.endswith(old):
            place.k8s.objects["configmaps"][old] = {
                **item, "metadata": {**item["metadata"], "uid": "another"}}
        return get(request)

    place.spoke.driver = KubernetesWorkloadDriver(
        base_url="https://k8s.invalid", token="t",
        transport=httpx.MockTransport(made_again_after_the_list))
    place.give(2, _given(_document(REPORT_REGION="eu")))
    assert place.environments[old]["metadata"]["uid"] == "another"


# -- offered again --------------------------------------------------------------

def _refused_before(place: Place, generation: int) -> None:
    """The hub's last word, as a spoke with that fault left it."""
    place.hub.reports.append(("", {"generation": generation, "phase": "refused"}))


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("why", ["silent hub", "no section", "class not listed", "bad document"])
def test_a_generation_that_runs_is_not_refused_when_it_is_offered_again(
        workload_class, restarted, why):
    place = Place(workload_class)
    given = offered = _given()
    place.give(1, given)
    place.pod()
    if why == "silent hub":
        offered = SAYS_NOTHING
    elif why == "bad document":
        offered = {**given, "document": REFUSED["setup"]}
    else:
        section = {} if why == "no section" else {"environment": {
            "levels": ["closed"], "classes": [c for c in CLASSES if c != workload_class]}}
        place.spoke.config = _config(namespaces={NS: {**OFF[NS], **section}})
    if restarted:
        _restart(place)
        place.spoke.tick()  # it has reported already what it found
    before, acks = copy.deepcopy(place.k8s.objects), len(place.hub.acks)
    _later(place, LEASE)
    _refused_before(place, 1)
    place.give(1, offered, attempt=2)
    assert "refused" not in [body["phase"] for body in place.reports(1)[-1:]]
    report = place.reports(1)[-1]
    assert (report["phase"], report["environment_sha256"]) == ("running", given["sha256"])
    assert place.k8s.objects == before and len(place.hub.acks) == acks + 1


@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_later_tick_reports_it_when_the_cluster_did_not_answer(workload_class):
    place = Place(workload_class)
    place.give(1, _given())
    place.pod()
    _later(place, LEASE)
    _refused_before(place, 1)
    place.k8s_fail = {"GET /api/v1/namespaces/" + NS + "/pods"}
    try:
        place.give(1, SAYS_NOTHING, attempt=2)
    except SpawnOperationFailed:
        pass
    assert place.reports(1)[-1]["phase"] == "refused"
    place.k8s_fail = set()
    place.spoke.tick()
    assert place.reports(1)[-1]["phase"] == "running"


@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("lacks", ["the file", "the hash", "the generation"])
def test_what_is_not_there_as_the_hub_names_it_is_still_refused(workload_class, lacks):
    place = Place(workload_class)
    given = _given()
    place.give(1, given)
    generation = 1
    if lacks == "the file":
        for name in place.environments:
            del place.k8s.objects["configmaps"][name]
    elif lacks == "the hash":
        given = _given(_document(REPORT_REGION="eu"))
    else:
        generation = 2
    place.configure(OFF)
    place.give(generation, given, attempt=2)
    assert "refused" in [body["phase"] for body in place.reports(generation)]


@pytest.mark.parametrize("failed", ["POST /api/v1/namespaces/" + NS + "/configmaps", "PATCH "])
def test_a_statefulset_that_was_never_raised_is_still_refused(failed):
    place = Place()
    if failed == "PATCH ":
        place.k8s_fail = {failed}
    else:
        place.k8s.refuses_environments = True
    place.give(1, _given())
    assert len(place.environments) == (failed == "PATCH ")
    place.give(1, SAYS_NOTHING, attempt=2)
    assert place.unit["spec"]["replicas"] == 0
    assert "refused" in [body["phase"] for body in place.reports(1)]


def test_a_job_that_ended_and_went_is_not_refused():
    place = Place("ephemeral")
    place.give(1, _given())
    del place.k8s.objects["jobs"][place.name]
    place.k8s.collect()
    place.spoke.config = _config(namespaces=OFF)
    place.give(1, _given(), attempt=2)
    assert "refused" not in [body["phase"] for body in place.reports(1)]
    assert place.unit is None


def test_the_next_generation_of_a_job_that_ended_and_went_is_refused():
    place = Place("ephemeral")
    place.give(1, _given())
    del place.k8s.objects["jobs"][place.name]
    place.k8s.collect()
    place.spoke.config = _config(namespaces=OFF)
    place.give(2, _given())
    assert [body["phase"] for body in place.reports(2)] == ["refused"]
    assert place.unit is None


@pytest.mark.parametrize("workload_class", CLASSES)
def test_a_template_whose_hash_is_not_that_of_its_file_is_refused(workload_class):
    """Changed by hand: which environment runs there can't be told."""
    place = Place(workload_class)
    place.give(1, _given())
    template = place.unit["spec"]["template"]
    template["metadata"]["annotations"][ENVIRONMENT_HASH_ANNOTATION] = "0" * 64
    place.give(1, SAYS_NOTHING, attempt=2)
    assert (place.reports(1)[-1]["phase"], place.reports(1)[-1]["reason"]) == (
        "refused", "the hub did not say which environment")


# -- changed, step by step --------------------------------------------------------

def test_a_change_is_a_new_file_and_the_old_one_stays_while_a_pod_has_it():
    place = Place()
    place.give(1, _given())
    old_pod = place.pod()
    ((old, content),) = copy.deepcopy(place.environments).items()
    changed = _given(_document(REPORT_REGION="eu"))
    place.give(2, changed)
    place.spoke.tick()
    assert _environment_volume(old_pod) == old
    assert place.environments[old] == content, "generation 1 reads what it was given"
    new = _environment_volume(place.unit["spec"]["template"])
    assert set(place.environments) == {old, new} and new != old
    place.pod_goes()
    place.pod("new")
    assert set(place.environments) == {new}
    assert place.reports(2)[-1]["environment_sha256"] == changed["sha256"]


def test_an_earlier_file_stays_while_the_controller_may_still_use_it():
    place = Place()
    place.give(1, _given())
    place.k8s.controller_sees = False
    place.give(2, _given(_document(REPORT_REGION="eu")))
    assert len(place.environments) == 2
    place.unit["status"] = {"observedGeneration": place.unit["metadata"]["generation"]}
    place.spoke.tick()
    assert len(place.environments) == 1


def test_a_restarted_spoke_clears_what_the_one_before_it_left():
    place = Place()
    place.give(1, _given())
    place.pod()
    place.give(2, _given(_document(REPORT_REGION="eu")))
    assert len(place.environments) == 2
    _restart(place)
    place.pod_goes()
    place.pod("new")
    assert set(place.environments) == {_environment_volume(place.unit["spec"]["template"])}


def test_each_generation_has_a_file_of_its_own_even_when_nothing_changed():
    place = Place()
    place.give(1, _given())
    first = set(place.environments)
    place.give(2, _given())
    assert not first & {_environment_volume(place.unit["spec"]["template"])}


def test_a_replaced_job_leaves_no_file_behind():
    place = Place("ephemeral")
    place.give(1, _given())
    place.give(2, _given(_document(REPORT_REGION="eu")))
    assert set(place.environments) == {_environment_volume(place.unit["spec"]["template"])}


# -- a hub that was rolled back -------------------------------------------------

@pytest.mark.parametrize("workload_class", CLASSES)
@pytest.mark.parametrize("switched", ["on", "off"])
def test_silence_takes_no_environment_away(workload_class, switched):
    place = Place(workload_class)
    place.give(1, _given())
    place.pod()
    if switched == "off":
        place.configure(OFF)
    before = copy.deepcopy(place.k8s.objects)
    place.give(2, SAYS_NOTHING)
    assert (place.reports(2)[-1]["phase"], place.reports(2)[-1]["reason"]) == (
        "refused", "the hub did not say which environment")
    assert place.k8s.objects == before


def test_silence_is_noticed_after_a_stop_too():
    place = Place()
    given = _given()
    place.give(1, given)
    place.pod()
    place.give(2, SAYS_NOTHING, STOPPED)
    assert place.unit["spec"]["replicas"] == 0
    place.k8s.objects["pods"].clear()
    place.spoke.tick()
    place.give(3, SAYS_NOTHING)
    assert place.reports(3)[-1]["reason"] == "the hub did not say which environment"
    assert place.unit["spec"]["replicas"] == 0
    place.give(4, given)
    assert place.unit["spec"]["replicas"] == 1


def test_a_stop_that_names_the_environment_leaves_its_marks_for_the_start():
    place = Place()
    given = _given(_document(REPORT_REGION="eu"))
    place.give(1, None)
    place.give(2, given, STOPPED)
    assert _marks(place.unit["spec"]["template"])[0] == given["sha256"]
    place.give(3, SAYS_NOTHING)
    assert place.reports(3)[-1]["phase"] == "refused"


def test_an_empty_field_takes_it_away():
    place = Place()
    place.give(1, _given())
    place.pod()
    place.give(2, None)
    assert _marks(place.unit["spec"]["template"]) == (None, None, None)
    assert "MIRAGEN_SHELL_ENV_FILE" not in json.dumps(place.unit)
    place.pod_goes()
    place.pod("new")
    assert place.environments == {}
    assert "environment_sha256" not in place.reports(2)[-1]


# -- reported -------------------------------------------------------------------

@pytest.mark.parametrize("workload_class", CLASSES)
def test_what_is_reported_is_what_the_pod_carries(workload_class):
    place = Place(workload_class)
    given = _given()
    place.give(1, given)
    assert "environment_sha256" not in place.reports(1)[-1], "there is no pod yet"
    place.pod()
    report = place.reports(1)[-1]
    assert (report["phase"], report["pod_uid"], report["environment_sha256"],
            report["network_level"]) == ("running", "pod-uid-1", given["sha256"], "closed")


@pytest.mark.parametrize("lost,missing", [
    ("label", "network_level"), ("annotation", "environment_sha256"),
    ("volume", "environment_sha256")])
def test_a_mark_that_the_pod_lacks_is_not_reported(lost, missing):
    place = Place()
    place.give(1, _given())
    place.k8s.add_pod(place.name, phase="Running", state={"running": {}})
    pod = place.k8s.objects["pods"][f"{place.name}-pod-uid-1"]
    if lost == "label":
        del pod["metadata"]["labels"][NETWORK_LEVEL_LABEL]
    elif lost == "annotation":
        del pod["metadata"]["annotations"][ENVIRONMENT_HASH_ANNOTATION]
    else:
        pod["spec"]["volumes"] = []
    place.spoke.tick()
    report = place.reports(1)[-1]
    other = ({"network_level", "environment_sha256"} - {missing}).pop()
    assert report["phase"] == "running" and missing not in report and other in report


def test_another_pod_of_the_same_generation_is_reported_anew_and_once():
    """As when its node is replaced between two looks."""
    place = Place()
    place.give(1, _given())
    place.pod()
    reported = len(place.reports(1))
    place.spoke.tick()
    assert len(place.reports(1)) == reported
    place.pod_goes()
    place.pod("other")
    place.spoke.tick()
    assert len(place.reports(1)) == reported + 1
    assert place.reports(1)[-1]["pod_uid"] == "other"


# -- not in a log ---------------------------------------------------------------

@pytest.mark.parametrize("workload_class", CLASSES)
def test_no_value_reaches_a_log_or_the_hub(workload_class, caplog):
    caplog.set_level(logging.DEBUG)
    place = Place(workload_class)
    place.k8s.refuses_environments = True
    place.give(1, _given())
    place.k8s.refuses_environments = False
    place.give(1, _given(), attempt=2)
    place.pod()
    _restart(place)
    place.give(2, _given(_document(REPORT_REGION="eu")))
    place.k8s.objects["pods"].clear()
    place.give(3, _given(), DELETED)
    place.spoke.tick()
    said = caplog.text + json.dumps([place.hub.reports, place.hub.heartbeats, place.claims])
    assert "apply_failed" in said and VALUE not in said


def test_no_value_is_in_a_repr():
    from miragen.daemon.spoke.hub import ClaimedIntent
    from miragen.daemon.spoke.resolve import workload_environment

    place = Place()
    intent = ClaimedIntent.from_json({**place.intent, "environment": _given()})
    environment = workload_environment(_given(), EnvironmentPolicy(frozenset({"closed"})))
    assert VALUE in environment.shell_file
    assert VALUE not in repr(intent) + repr(environment)


# -- asked before it is given -----------------------------------------------------

def _resolve(place: Place, document: dict) -> dict:
    delivery = place.deliver(place.intent, "resolve", payload={
        "edf": document, "source_sha256": source_sha256(document), "namespace": NS})
    place.spoke.tick()
    return place.hub.settled[delivery["delivery_id"]]


def test_a_resolve_answers_with_the_hash_that_the_pod_will_carry():
    document = _document()
    settled = _resolve(Place(), document)
    resolved = settled["result"]["resolved"]
    assert (settled["status"], settled["result"]["resolution"]) == ("accepted", "resolved")
    assert resolved["sha256"] == _given(document)["sha256"]
    assert resolved["source_sha256"] == source_sha256(document)


def test_a_resolve_tells_a_bad_document_from_a_place_that_takes_none():
    bad = _resolve(Place(), REFUSED["setup"])["result"]
    assert bad["resolution"] == "invalid" and "code" not in bad["errors"][0]
    off = _resolve(Place(namespaces=OFF), _document())["result"]
    assert off["resolution"] == "invalid" and off["errors"][0]["code"] == "spoke_refused"


# -- asked beforehand ---------------------------------------------------------

def _question(place: Place, environment: dict, **changes) -> dict:
    """As the hub asks: what it would say of a generation that starts."""
    fields = ("generation", "product", "namespace", "workload_class", "principal",
              "instance_count", "network_labels")
    intent = {**place.intent, **RUNNING, "generation": 7, **changes}
    return {"check": "environment", "intent": {key: intent[key] for key in fields},
            "environment": environment}


def _ask(place: Place, payload: dict) -> dict:
    delivery = place.deliver(place.intent, "resolve", payload=payload)
    place.spoke.tick()
    return place.hub.settled[delivery["delivery_id"]]


TEMPLATE = {"image": IMAGE, "service_account_name": "agent-sandbox"}
KEEPS = {**TEMPLATE, "storage_size": "10Gi"}
PLACES = {
    "takes it": _namespaces(),
    "no environments": OFF,
    "another class's image": _namespaces(environment={
        "levels": ["closed"], "classes": ["ephemeral"]}),
    "not this class": _namespaces(classes=["ephemeral"], environment={
        "levels": ["closed"], "classes": ["ephemeral"]}),
}
# One that names an agent for a class of its own must run that class at all.
WHERE = [(where, own) for where in PLACES for own in (False, True)
         if not (own and where == "not this class")]


@pytest.mark.parametrize("changes", [
    {}, {"instance_count": 2}, {"network_labels": {"not.allowed/here": "yes"}},
    {"principal": "agent.profile.somebody-else"}], ids=["as it is", "two", "label", "other"])
@pytest.mark.parametrize("document", ["good", "another hash", "setup", "too deep"])
@pytest.mark.parametrize("where, own_class", WHERE)
def test_the_answer_beforehand_is_what_a_start_gets(where, document, changes, own_class):
    """One place is asked and one is given it. Both say the same, word for
    word, and only a yes is followed by a workload."""
    offered = {"good": _given(), "another hash": {**_given(), "sha256": "0" * 64},
               "setup": {"document": REFUSED["setup"], "sha256": "0" * 64},
               "too deep": {"document": _nested(), "sha256": "0" * 64}}[document]

    def place() -> Place:
        there = Place()
        classes = {"persistent": KEEPS, "ephemeral": TEMPLATE}
        if own_class:
            classes["builder"] = {**KEEPS, "base": "persistent", "principals": [
                {"organization": str(TENANT), "principal": there.intent["principal"]}]}
        there.spoke.config = _config(classes=classes, namespaces=PLACES[where])
        return there

    asked, given = place(), place()
    answer = _ask(asked, _question(asked, offered, **changes))["result"]
    assert (answer["generation"], answer["environment_sha256"]) == (7, offered["sha256"])
    given.give(7, offered, **changes)
    report = given.reports(7)[0]
    refused = report["phase"] == "refused"
    assert answer["accepted"] is not refused and (given.unit is None) is refused
    assert answer.get("reason") == (report["reason"] if refused else None)
    assert asked.written() == [] and asked.hub.reports == []


def test_both_answers_word_for_word():
    yes, no = Place(), Place(namespaces=OFF)
    same = {"check": "environment", "generation": 7, "environment_sha256": _given()["sha256"]}
    assert _ask(yes, _question(yes, _given()))["result"] == {**same, "accepted": True}
    assert _ask(no, _question(no, _given()))["result"] == {
        **same, "accepted": False,
        "reason": "environment refused: this namespace runs no agent with an environment"}


def test_an_agent_that_runs_is_left_as_it_is_when_the_spoke_is_asked():
    place = Place()
    place.give(1, None)
    place.pod()
    before, reports = copy.deepcopy(place.unit), len(place.hub.reports)
    written = len(place.written())
    assert _ask(place, _question(place, _given()))["result"]["accepted"] is True
    assert place.unit == before and len(place.hub.reports) == reports
    assert len(place.written()) == written and place.environments == {}


def test_a_question_for_an_organization_that_is_not_served_is_a_no():
    place = Place()
    delivery = place.deliver(place.intent, "resolve", payload=_question(place, _given()))
    delivery["organization_id"] = str(OTHER)
    place.spoke.tick()
    answer = place.hub.settled[delivery["delivery_id"]]["result"]
    assert answer["accepted"] is False and "does not serve" in answer["reason"]


@pytest.mark.parametrize("broken", [
    {"intent": None}, {"intent": {}}, {"environment": None}, {"environment": "x"},
    {"environment": {"document": {}}}, {"environment": {"sha256": 7, "document": {}}}])
def test_a_question_that_can_not_be_read_gets_no_answer(broken):
    place = Place()
    settled = _ask(place, {**_question(place, _given()), **broken})
    assert settled["status"] == "rejected" and "result" not in settled


def test_the_answer_repeats_no_value(caplog):
    place = Place()
    settled = _ask(place, _question(place, {"document": REFUSED["setup"], "sha256": "0" * 64}))
    assert settled["result"]["accepted"] is False
    assert VALUE not in json.dumps(settled) and VALUE not in caplog.text


def test_the_heartbeat_says_that_it_can_be_asked():
    place = Place(namespaces=OFF)
    place.spoke.tick()
    assert "environment-check" in place.hub.heartbeats[-1]["capabilities"]


def test_a_driver_error_about_the_file_names_no_content():
    place = Place()
    place.give(1, _given())
    place.k8s.refuses_environments = True
    from miragen.daemon.spoke.resolve import workload_environment

    with pytest.raises(SpawnOperationFailed) as failed:
        place.spoke.driver.put_environment(
            NS, place.unit, "persistent", 2,
            workload_environment(_given(), EnvironmentPolicy(frozenset({"closed"}))))
    assert VALUE not in str(failed.value)
