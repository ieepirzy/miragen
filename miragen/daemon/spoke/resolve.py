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
from typing import Any

import yaml
from pydantic import ValidationError

try:  # the C loader where there is one: pinned skills make profiles long
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

from miragen.daemon.spoke.config import EdfPolicy
from miragen.daemon.spoke.redact import scrub, scrub_names
from miragen.edf import (
    EDFValidationError,
    ResolutionContext,
    ResolvedEDF,
    canonical_json,
    resolve_edf,
    validate_edf,
)

logger = logging.getLogger(__name__)

MAX_ERRORS = 50
_MAX_MESSAGE = 300
_MAX_LOC = 200
# The hub's cap on a delivery's payload and on a settle's result, measured its
# way (compact, ASCII-escaped JSON). A result over it is never accepted, and
# one over 1 MiB would be a 413, which stops the whole spoke, not one item.
MAX_JSON_BYTES = 256 * 1024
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
        "loc": scrub_names(str(error.get("loc") or "")[:_MAX_LOC]),
        "message": scrub(str(error.get("message") or "")[:_MAX_MESSAGE]),
    }
    return {**out, "code": error["code"]} if "code" in error else out


def _json_size(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":")))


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
    refused += [(f"spec.tools.mcpServers.{index}.url", "tool server")
                for index, server in enumerate(edf.spec.tools.mcp_servers)
                if not policy.allows_tool_server(server.url)]
    refused += [(f"spec.targets.{index}.name", "target")
                for index, target in enumerate(edf.spec.targets)
                if target.name not in policy.targets]
    return [{"loc": loc, "code": SPOKE_REFUSED,
             "message": f"this {what} is not on the namespace's allowlist"}
            for loc, what in refused]


def resolve_allowed(
    document: Any, policy: EdfPolicy | None, *, instructions: str | None = None
) -> ResolvedEDF:
    """Validate, check against the allowlist, then resolve. Raises EdfRefused,
    and nothing else, whatever the document is."""
    try:
        if _json_size(document) > MAX_JSON_BYTES:
            raise EdfRefused([{"loc": "", "message": f"the EDF is over {MAX_JSON_BYTES} bytes"}])
        errors = allowlist_errors(document, policy)
        if errors:
            raise EdfRefused(errors)
        context = ResolutionContext(instructions=instructions) if instructions else None
        return resolve_edf(document, context=context)
    except EdfRefused:
        raise
    except EDFValidationError as exc:
        raise EdfRefused(list(exc.errors) or [{"loc": "", "message": str(exc)}]) from exc
    except ValidationError as exc:
        # The resolution context (instructions) itself is malformed.
        raise EdfRefused([{"loc": "instructions", "message": str(e.get("msg"))}
                          for e in exc.errors()]) from exc
    except Exception as exc:
        # E.g. a target nested deeper than the serializer goes. Uncaught it
        # would end the process, and the hub would offer it to the next one.
        logger.warning("an EDF could not be resolved: %s", type(exc).__name__)
        raise EdfRefused([{"loc": "", "message": "the EDF could not be processed"
                           f" ({type(exc).__name__})"}]) from exc


def resolution_result(resolved: ResolvedEDF, source: str) -> dict[str, Any]:
    """The settle result for a resolved EDF, or EdfRefused when the hub would
    not take one this large: defaults and plans multiply a document's size."""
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
