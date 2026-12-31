"""EDF resolution inside the cluster (MiraRun ADR-050 Decision 4).

The hub sends a `resolve` delivery with the source EDF. The spoke checks it
against its own allowlist for the namespace (`namespaces.<ns>.edf` in the
spoke's config, never anything from the hub), and only then resolves it
with miragen's own resolver, which produces the canonical document and its
SHA-256 exactly as for any other caller. A launch carries the EDF and that
hash again; the spoke re-resolves under its current allowlist and refuses
the launch if the EDF is no longer allowed or the hash differs.

Resolving is a pure function of the document: nothing it names is run,
fetched, imported or read from disk or the environment. What an EDF can do
is be malformed or large, so every way it can fail ends as `EdfRefused`, a
bounded answer to the hub, and never as an exception in the pull loop.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import yaml
from pydantic import ValidationError

try:  # the C loader where there is one: pinned skills make profiles long
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

from miragen.daemon.spawn.kubernetes_workloads import WorkloadEnvironment
from miragen.daemon.spoke.config import EdfPolicy, EnvironmentPolicy
from miragen.daemon.spoke.redact import scrub, scrub_names
from miragen.edf import (
    EDFTools,
    EDFValidationError,
    ResolutionContext,
    ResolvedEDF,
    canonical_json,
    preset_flags,
    resolve_edf,
    validate_edf,
)
from miragen.edf_v1alpha2 import API_VERSION as ENVIRONMENT_API_VERSION
from miragen.edf_v1alpha2 import RESOLVER_VERSION as ENVIRONMENT_RESOLVER_VERSION
from miragen.edf_v1alpha2 import (
    AgentEnvironment,
    canonical_environment,
    environment_sha256,
    validate_environment,
)
from miragen.harness.shell_env import shell_file

logger = logging.getLogger(__name__)

MAX_ERRORS = 50
_MAX_MESSAGE = 300
_MAX_LOC = 200
# How much of an error text is scrubbed before it is cut to the lengths above.
# Bounded because an error can quote the document, and the patterns are slow
# on one very long word.
_SCRUB_WINDOW = 1024
_WORD_AT_END = re.compile(r"[A-Za-z0-9_\-+/=.]+\Z")
# The hub's cap on a delivery's payload and on a settle's result, measured its
# way (compact, ASCII-escaped JSON). A result over it is never accepted, and
# one over 1 MiB would be a 413, which stops the whole spoke, not one item.
MAX_JSON_BYTES = 256 * 1024
# The shape an EDF may have, checked before anything validates it: each bad
# element costs the validator several errors of about a kilobyte, so 256 KiB
# of `{}` took more memory than the spoke has. An element is any value inside
# an object or array; the document itself is level 1. MiraRun refuses the
# same when an environment is created (its docs/contracts/spoke-api).
MAX_EDF_ELEMENTS = 20_000
MAX_EDF_DEPTH = 64
# The hub's code for "nothing judged this EDF". Only an allowlist refusal
# carries it: widening the allowlist makes the same document resolvable, and
# the hub resolves an unchanged document again only under this code.
SPOKE_REFUSED = "spoke_refused"


class EdfRefused(Exception):
    """The EDF does not validate, or names something the allowlist does not.
    Its errors go to the hub: bounded, and scrubbed of what looks like a
    credential somebody put in the document."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = [_clean(error) for error in errors[:MAX_ERRORS]]
        super().__init__("; ".join(e["message"] for e in self.errors[:3]))


def _clean(error: dict[str, Any]) -> dict[str, str]:
    out = {
        "loc": _scrubbed(str(error.get("loc") or ""), scrub_names, _MAX_LOC),
        "message": _scrubbed(str(error.get("message") or ""), scrub, _MAX_MESSAGE),
    }
    return {**out, "code": error["code"]} if "code" in error else out


def _scrubbed(text: str, clean: Callable[[str], str], limit: int) -> str:
    """Scrubbed, then cut: the other way round, a cut through a credential
    leaves a piece too short to be recognised."""
    if len(text) > _SCRUB_WINDOW:
        # The window may end inside a credential too: drop its last word.
        head = text[:_SCRUB_WINDOW]
        text = _WORD_AT_END.sub("", clean(head)) + "..."
    else:
        text = clean(text)
    return text[:limit]


def _json_size(value: Any) -> int:
    """Raises ValueError for Infinity and NaN, which are not JSON: the settle
    could not be sent."""
    return len(json.dumps(value, separators=(",", ":"), allow_nan=False))


def shape_error(document: Any) -> str | None:
    """Why the document is too deep or has too many elements, or None. Walked
    with a list, not by recursion, and stopped at the first limit."""
    elements = 0
    waiting = [(document, 1)] if isinstance(document, (dict, list)) else []
    while waiting:
        node, depth = waiting.pop()
        if depth > MAX_EDF_DEPTH:
            return f"the EDF is nested more than {MAX_EDF_DEPTH} levels deep"
        elements += len(node)
        if elements > MAX_EDF_ELEMENTS:
            return f"the EDF has more than {MAX_EDF_ELEMENTS} elements"
        for value in node.values() if isinstance(node, dict) else node:
            if isinstance(value, (dict, list)):
                waiting.append((value, depth + 1))
            elif isinstance(value, float) and not math.isfinite(value):
                return "the EDF has a number that is not finite"
    return None


def allowlist_errors(document: Any, policy: EdfPolicy | None) -> list[dict[str, Any]]:
    """What the EDF names that this namespace does not allow. A namespace
    without an `edf` section allows no EDF at all. The names themselves are
    not repeated: `loc` says which one, and a URL can carry a credential."""
    if policy is None:
        return [{"loc": "", "code": SPOKE_REFUSED,
                 "message": "this namespace resolves no EDF (no edf allowlist)"}]
    edf = validate_edf(document)
    refused: list[tuple[str, str]] = []
    preset = edf.spec.tools.preset
    if preset is not None and preset not in policy.presets:
        refused.append(("spec.tools.preset", "preset"))
    else:
        # The flags a preset stands for, written out, are the same request.
        allowed = preset_flags(policy.presets)
        refused += [(f"spec.tools.{field.alias or name}", "tool")
                    for name, field in EDFTools.model_fields.items()
                    if getattr(edf.spec.tools, name) is True and name not in allowed]
    refused += [(f"spec.tools.mcpServers.{index}.url", "tool server")
                for index, server in enumerate(edf.spec.tools.mcp_servers)
                if not policy.allows_tool_server(server.url)]
    refused += [(f"spec.targets.{index}.name", "target")
                for index, target in enumerate(edf.spec.targets)
                if target.name not in policy.targets]
    return [{"loc": loc, "code": SPOKE_REFUSED,
             "message": f"this {what} is not on the namespace's allowlist"}
            for loc, what in refused]


@contextmanager
def _refusing() -> Iterator[None]:
    """Whatever goes wrong inside is an EdfRefused, and nothing else: an
    exception let through would end the process, and the hub would offer the
    same document to the next one."""
    try:
        yield
    except EdfRefused:
        raise
    except EDFValidationError as exc:
        raise EdfRefused(list(exc.errors) or [{"loc": "", "message": str(exc)}]) from exc
    except ValidationError as exc:
        # The resolution context (instructions) itself is malformed.
        raise EdfRefused([{"loc": "instructions", "message": str(e.get("msg"))}
                          for e in exc.errors()]) from exc
    except Exception as exc:
        logger.warning("an EDF could not be resolved: %s", type(exc).__name__)
        raise EdfRefused([{"loc": "", "message": "the EDF could not be processed"
                           f" ({type(exc).__name__})"}]) from exc


def resolve_allowed(
    document: Any, policy: EdfPolicy | None, *, instructions: str | None = None
) -> ResolvedEDF:
    """Check its shape, validate, check against the allowlist, then resolve.
    Raises EdfRefused, and nothing else, whatever the document is."""
    with _refusing():
        misshapen = shape_error(document)
        if misshapen is not None:
            raise EdfRefused([{"loc": "", "message": misshapen}])
        if _json_size(document) > MAX_JSON_BYTES:
            raise EdfRefused([{"loc": "", "message": f"the EDF is over {MAX_JSON_BYTES} bytes"}])
        errors = allowlist_errors(document, policy)
        if errors:
            raise EdfRefused(errors)
        context = ResolutionContext(instructions=instructions) if instructions else None
        return resolve_edf(document, context=context)


def check_environment(document: Any, policy: EnvironmentPolicy | None) -> AgentEnvironment:
    """An agent's environment (v1alpha2, MiraRun ADR-066), checked here whatever
    the hub found, or EdfRefused and nothing else. What the format does not have
    yet, such as setup or hosts, makes it invalid."""
    with _refusing():
        if policy is None:
            raise EdfRefused([{"loc": "", "code": SPOKE_REFUSED,
                               "message": "this namespace runs no agent with an environment"}])
        misshapen = shape_error(document)
        if misshapen is not None:
            raise EdfRefused([{"loc": "", "message": misshapen}])
        environment = validate_environment(document)
        if environment.spec.network.level not in policy.levels:
            raise EdfRefused([{"loc": "spec.network.level", "code": SPOKE_REFUSED,
                               "message": "this namespace does not have this network level"}])
        return environment


def workload_environment(offered: Any, policy: EnvironmentPolicy | None) -> WorkloadEnvironment:
    """What an intent's `{sha256, document}` gives its pod, or EdfRefused."""
    document = offered.get("document") if isinstance(offered, dict) else None
    environment = check_environment(document, policy)
    with _refusing():
        sha256 = environment_sha256(environment)
        if offered.get("sha256") != sha256:
            raise EdfRefused([{"loc": "", "message": "the document is not the one the hub named"}])
        return WorkloadEnvironment(sha256=sha256, network_level=environment.spec.network.level,
                                   shell_file=shell_file(document))


def environment_result(environment: AgentEnvironment, source: str) -> dict[str, Any]:
    """The settle result for an agent's environment."""
    return {"resolution": "resolved", "resolved": {
        "resolver_version": ENVIRONMENT_RESOLVER_VERSION,
        "api_version": ENVIRONMENT_API_VERSION,
        "name": environment.metadata.name,
        "sha256": environment_sha256(environment),
        "canonical": canonical_environment(environment),
        "source_sha256": source,
    }}


def is_environment(document: Any) -> bool:
    return isinstance(document, dict) and document.get("apiVersion") == ENVIRONMENT_API_VERSION


def resolution_result(resolved: ResolvedEDF, source: str) -> dict[str, Any]:
    """The settle result for a resolved EDF, or EdfRefused when it cannot be
    sent or the hub would not take one this large: defaults and plans multiply
    a document's size."""
    with _refusing():
        result = {"resolution": "resolved",
                  "resolved": {**resolved.model_dump(mode="json"), "source_sha256": source}}
        if _json_size(result) > MAX_JSON_BYTES:
            raise EdfRefused([{"loc": "", "message": "the resolved environment is over"
                               f" {MAX_JSON_BYTES} bytes; make the EDF smaller"}])
        return result


def source_sha256(document: Any) -> str | None:
    """The hub's hash of a source EDF (`source_document_sha256`), or None for
    a document that has none."""
    try:
        return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()
    except (ValueError, RecursionError):
        return None


def profile_model(profile_yaml: str | None) -> str | None:
    """`spec.model` as an agent's profile is written, or None. Compared as
    text: a `${VAR}` would be filled in only inside the pod."""
    try:
        profile = yaml.load(profile_yaml or "", Loader=SafeLoader)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None
    spec = profile.get("spec") if isinstance(profile, dict) else None
    model = spec.get("model") if isinstance(spec, dict) else None
    return model if isinstance(model, str) else None
