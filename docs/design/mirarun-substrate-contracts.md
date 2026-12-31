# MiraRun substrate contracts: EDF resolution, idempotent launch, sequenced events

**Status:** implemented (issue #33 Phases A, B, C — the Stage-1 blockers — plus D and E)

**Update, 2026-12: the executor tier is retired.** The three contracts below
(`edf-resolve`, `run-launch/v1`, `events-cursor/v1`) are unchanged on the
wire, but only an EDF whose `spec.executor.kind` is `model` resolves now; the
executor kinds (`codex`, `claude-code`, `kimi-code`, `grok-build`, `spawn`)
still validate and hash as before but are refused at resolution and launch.
A launched run is a model-tier run. Where this document says "executor run",
read "run"; the executor-only parts (workspaces, diff harvest,
interventions, suspend/resume) no longer exist. `POST /runs/{id}/resume`,
`/publications` and `GET /runs/{id}/diff` answer 400 with a reason, so
MiraRun does not read them as a lost run. `POST /runs/{id}/abandon` answered
400 too, until `run-cancel/v1` made it stop a model-tier run (["Stopping a run"](#stopping-a-run-run-cancelv1) below).

**Design inputs:** [issue #33](https://github.com/ieepirzy/miragen/issues/33), mirarun `docs/architecture/implementation-plan.md`, mirarun `docs/contracts/edf/v1alpha1.schema.json`

miragen is the execution substrate under the planned MiraRun control plane.
This document records the three execution-side contracts added for that role,
and the decisions behind them. Everything that already existed — executor
lifecycle, durable run records, budgets/timeouts, suspend/resume/abandon,
baseline-tag diff harvesting, scheduling, MCP injection, artifact sinks — is
reused unchanged.

## 1. Vocabulary

Three artifacts stay conceptually distinct (issue #33 Phase A):

| Artifact | What it is | Where it lives |
|---|---|---|
| **EDF** | desired environment; versioned, human-editable | control plane (MiraRun) |
| **resolved profile** | executable miragen configuration (a real `AgentProfile`) | output of `resolve_edf()` |
| **run snapshot** | immutable resolved definition + hash + concrete revisions for ONE run | `runs/snapshots/<run_id>.json` |

## 2. EDF validation and resolution (`miragen/edf.py`)

`validate_edf()` strictly validates a `mirarun.io/v1alpha1` `Environment`
document — the same corpus mirarun's JSON Schema describes, plus the
semantic rules a JSON Schema cannot express (mount-path normalization and
non-overlap, unique names, dangling secret references, dead network config,
duration grammar). Unknown fields fail validation for the selected
`apiVersion`; a new `apiVersion` requires explicit conversion, not leniency.

`resolve_edf(document, context)` is **pure and deterministic** — no
filesystem, network, or clock access — and returns:

```text
resolve(edf, context) -> {
  resolver_version, api_version, name,
  sha256, canonical, preset_versions,
  resolved_profile,        # validated AgentProfile (executor tier, http trigger)
  repository_plan,         # per-repo: name/provider/connectionRef/ref/mountPath/writable/commit
  secret_bindings,         # name/providerRef/environmentVariable — identity only, never values
  workspace_plan,          # variables, network, lifecycle (recorded desired state)
  target_adapter_plan,     # recorded, not provisioned (Phase G)
  warnings,
}
```

Mapping decisions worth recording:

- **Executor kinds:** `codex` and `claude-code` resolve; `spawn` is
  deliberately unresolvable (it needs an argv template v1alpha1 cannot
  express) and unknown kinds are errors, not warnings.
- **`sandbox.mode: full-access` → `danger-full-access`** — the scary name is
  the point; the EDF's friendlier alias maps onto it explicitly.
- **`approvals.unattended: true` → `approval_policy: never`** (the unattended-
  safe default), `false` → `on-request`.
- **`network.outbound`** toggles the executor sandbox's `network_access`.
  `allowedHosts` is *recorded* in the snapshot but host-level egress
  enforcement is deployment-owned — the resolver says so in `warnings`
  rather than pretending otherwise.
- **MCP servers:** only `streamable-http` resolves (that is what executor
  config injection supports). `auth.bearerTokenSecretRef` must name a
  declared secret; it resolves to that secret's **environment-variable
  name** — the value never exists anywhere in this pipeline.
- **Instructions** are resolution context (`ResolutionContext.instructions`,
  defaulting to a neutral constant), not desired state: they do not affect
  the canonical hash.
- **Tool presets** are versioned and expanded at validation time
  (explicitly-set flags win), so the canonical document always carries
  concrete flags and the output records `preset_versions`.
- **Repository plans and lifecycle phases are validated and recorded but not
  yet executed** — multi-repository workspace preparation is Phase D, which
  touches workspace isolation and diff semantics and therefore stops for
  explicit review per the issue. `commit` fields exist and stay `null` until
  Phase D fills them.

### Canonical hash contract

```
validate → apply explicit defaults → expand presets → sort object keys
→ RFC 8785-style JSON (compact separators, UTF-8, no ASCII escaping) → SHA-256
```

Array order remains significant. Every field is present in the canonical form
(`null` where unset), so shape is stable across writers. Secret values cannot
appear (the schema has nowhere to put them); stable secret-reference identity
is hashed. `tests/test_edf.py` pins golden hash vectors — if those tests
fail, canonicalization changed, which is a **breaking contract change**
requiring a new resolver/schema version, not a test update.

## 3. HTTP surface

### `POST /profiles/resolve`

Validates and resolves without starting a run. 422 carries structured
`{loc, message}` errors. The response includes `agent_compatibility` —
informational here, enforced at launch (see below).

### `POST /runs` (Phase B)

Idempotent, provenance-carrying launch of one executor run:

```json
{
  "prompt": "completed prompt — dispatched verbatim",
  "idempotency_key": "mirarun:run-intent-001",
  "edf": { "...": "optional" },
  "context": { "instructions": "optional" },
  "expected_sha256": "optional caller-side hash to verify against",
  "provenance": { "environment_id": "...", "any_product_field": "kept verbatim" }
}
```

- **Durable-first acceptance:** the run record — provenance, executor/model,
  repository revisions, `snapshot_sha256` — and the snapshot document are
  persisted *before* the 202 is returned and before dispatch. There are no
  awaits between the idempotency lookup and the record write, so a same-key
  race cannot slip between them in the single-process app.
- **Idempotency:** a repeated `idempotency_key` returns the original run
  (200, `duplicate: true`, current status) and never launches twice.
- **Recovery (the ambiguity window):** if the process dies after acceptance
  but before/while dispatching, the startup sweep marks the record
  `interrupted`; retrying the key then surfaces that run and its true
  status, and the caller decides (new key to relaunch, or resume if a
  thread exists). Durability without a queue, exactly as the mirarun plan
  asks. The same goes for a run that is over but whose ending could not be
  written (a full disk, say): retrying the key writes `interrupted` and
  answers it, or answers 500 while it still can't be written.
- **Trust-boundary re-resolution:** when an EDF is supplied, miragen
  resolves it *again* and refuses (409) on `expected_sha256` mismatch.
- **Topology guard:** Stage 1 keeps the one-agent-per-service deployment, so
  a launch executes with the **configured** executor spec. An EDF that
  resolves to a different executor kind/model/sandbox than this service runs
  is a 409 with the concrete issues — it belongs to a different deployment.
  Making the resolved profile *drive* per-run executor construction is the
  ADR-003 topology decision and intentionally out of scope here.
- **Prompt is verbatim:** no timestamp stamping, no `header_prompt`. Prompt
  rendering is a control-plane concern; miragen persists and dispatches what
  it was given.
- Authoritativeness is unchanged: miragen owns run state; the control plane
  owns product entities. `provenance` is stored and returned verbatim
  (`extra="allow"`), never interpreted.

### `GET /runs/{id}/snapshot`

Returns the immutable snapshot (`miragen/run-snapshot/v1`): canonical
document, hash, resolved profile, repository/secret plans, warnings.
Re-resolving `snapshot.canonical` reproduces `snapshot.sha256` — that is the
acceptance test for hash reproduction.

### `GET /runs/{id}/events` (Phase C)

One durable sequenced stream, two read modes:

- **tail** (no `after`): newest `limit` events — the original polling
  contract, unchanged shape.
- **cursor** (`?after=N&limit=M`): events with `seq > N`, oldest first, plus
  `next_after` and `has_more`. Replaying any cursor is idempotent;
  `(run_id, seq)` is the deduplication key; a projector rebuilds from
  `after=0` at any time. SSE/webhooks can be layered later without changing
  this envelope.

### `GET /health`

Now advertises `version` (installed distribution) and `capabilities` — the
versioned contract surfaces this build serves (`edf-resolve/…`,
`run-launch/v1`, `run-snapshot/v1`, `events-cursor/v1`) — so clients
(miragen-mcp, MiraRun) can feature-detect instead of guessing from version
numbers.

## 4. Event envelope

Every persisted event is one flat JSONL object carrying, alongside its
payload fields:

| Field | Meaning |
|---|---|
| `seq` | per-run monotonic sequence, 1-based; continues across resume |
| `schema` | `miragen/run-event/v1` |
| `ts` | ISO-8601 UTC timestamp (pre-existing) |
| `type` | event type (pre-existing) |

The envelope is flat — new keys on the same objects — so existing tail
readers keep working. **Legacy files** (pre-envelope) are read with
line-number-derived sequences; since writers were always append-only and
single-writer per run, line order is event order, and a resumed run's writer
continues numbering after the last effective sequence. Unparsable lines
occupy a sequence slot so numbering never shifts.

The base tier now also emits lifecycle timing events around the adapter's
stream: `lifecycle.setup.started` / `lifecycle.setup.completed` (workspace
preparation, with `duration_ms`) and `lifecycle.harvest.completed`
(`duration_ms`, `diff_bytes`). Adapter-normalized events (`thread.started`,
`turn.*`, `item.*`) are unchanged.

A related hardening: diff harvest now runs inside the same failure envelope
as the turn itself, so a harvest failure produces a resumable `failed(crash)`
result instead of an unhandled exception that leaves the record `running`.

## 5. Multi-repository workspace preparation (Phase D)

A launch whose EDF declares repositories must supply an **authorized runtime
binding** for every opaque `connectionRef` via
`context.repositories[connectionRef].clone_url` — missing bindings are a 422
up front, not a mid-run clone failure. Bindings are ephemeral by contract:
consumed during preparation, never persisted (not in profiles, snapshots,
records, or events), redacted from error text (git embeds remote URLs in
stderr), and stripped from each clone's `.git/config` after checkout.

Preparation semantics:

- Each repository is fetched into its validated mount path as **its own git
  repo** (shallow explicit-ref fetch, falling back to full-ref then
  unqualified fetch for arbitrary SHAs). The workspace root stays a plain
  directory — a root git repo would record nested clones as gitlinks and
  silently swallow their diffs. `mountPath: .miragen` is reserved.
- Concrete commit SHAs are recorded in three places: the run record's
  `repositories`, the snapshot's `repository_plan`, and per-repo
  `lifecycle.repo.prepared` timing events.
- Setup failures are resumable `failed(crash)`; preparation is idempotent
  (already-prepared mounts are skipped), so resume re-runs it safely with
  binding-less checkouts rebuilt from the run record. A discarded workspace
  cannot be re-cloned on resume — bindings cannot be re-minted by miragen.
- Without a repository plan, the classic single-baseline workspace is
  byte-for-byte unchanged.

**Multi-repo artifact contract:** only *writable* repositories get the
baseline tag and are harvested. Each yields an apply-able
`.miragen/diffs/<name>.patch`; `diff_path` / `GET /runs/{id}/diff` serve a
section-marked bundle of all of them, and `?repository=<name>` serves one
repo's own patch. Non-writable mounts are reference material — changes there
are deliberately not part of the deliverable.

## 6. Telemetry (Phase E)

Formulas, all persisted on the run record:

```
wall clock   duration_s = finished_at - started_at        (includes blocked)
blocked_s    Σ (resume time - previous finished_at)       (accumulated in reopen)
active_s     null: nothing measures it                    (see below)
setup_s      Σ per-turn workspace-preparation time
resume_count number of reopen transitions
```

`timing` on the run record holds the measurements that compare across
harnesses (model request time summed and as a union, provider-reported API
time, tool, approval and queue waits). It is additive and null on older records;
see [run-timing.md](run-timing.md).

`active_s` stays in the record and is null in every run that ends from now on.
It was `duration_s - blocked_s`, so for almost every run the elapsed time, with
the waits inside a turn and however long the run hung.
A consumer that wants to know how long a run worked reads
`timing.model_active_ms` and `timing.tool_active_ms`. They overlap, so they are
not to be added up, and null means not measured. Older records keep the number
they were written with.

`RunUsage` gains `cached_input_tokens` (normalized flat key or OpenAI-style
`input_tokens_details.cached_tokens`), summed across turns like the other
token fields.

Token convention (every adapter, both tiers): `input_tokens` is ALL prompt
tokens, INCLUDING cache reads and cache writes (OpenAI style). Adapters whose
provider reports the uncached part separately (Anthropic Messages / Claude
Code, Grok Build headless, Kimi Code) add the cache buckets back in. Cache
fields are subsets of `input_tokens`:

| field | meaning |
| --- | --- |
| `cached_input_tokens` | cache reads |
| `cache_write_tokens` | cache writes; null = not reported |
| `cache_write_1h_tokens` | the part of the writes at the 1-hour TTL (the rest are 5-minute); null = split unknown |
| `calls` | one `CallUsage` per model request, in order, when the adapter sees all of them; null otherwise |
| `calls_truncated` | `calls` was capped at 1000 entries; the totals are still the whole run |

`CallUsage` = `at` (UTC), `model`, `input_tokens` (inclusive),
`cached_input_tokens`, `cache_write_tokens`, `cache_write_1h_tokens`,
`output_tokens`, `speed`, `inference_geo`. Every field is set only when
the provider reported it. Summing turns concatenates `calls`. If one side has
no breakdown, the result has none: an incomplete breakdown counts as no
breakdown.

Which adapters fill `calls`: the pydantic-ai model tier (one entry per
`ModelResponse` of the run) and the Claude Code harness (one per streamed
API message and per helper's last answer, kept only when they add up to the
turn's totals; its per-call `output_tokens` is null because the stream's figure
is provisional). The executor tier and the Codex/Grok harnesses report totals
only.

With Claude Code the totals are every request of the turn: the main agent's,
its helpers' (subagents) and those that compact the conversation. See
[harnesses.md](harnesses.md), "Usage".

Tool-call summaries (`tool_call_count` / `tool_call_failures`)
come from normalized `item.completed` events: an adapter that emits no item
events reports **null** (cannot report), while a run whose item stream simply
contained no tool work reports **0** — nullability is preserved everywhere; a
metric an executor can't report is never coerced to zero. Pricing tables and
product analytics stay out of miragen.

## 7. What this deliberately does not do

Per the issue's phasing and stop-for-review rules:

- **Phase D remainder** — lifecycle phase *execution* (`workspaceSetup` etc.
  are validated and recorded, not run).
- **Phase F** — managed schedule reconciliation.
- **Phase G** — structured intervention events and target provenance.
- No product entities, pricing, or analytics in miragen; no executor
  `cancel()`; `/approvals` is not stretched into an executor intervention
  model.

## Stopping a run (`run-cancel/v1`)

`POST /runs/{run_id}/abandon`, no body, same `X-Miragen-Token` as the other
run routes. `discard_workspace` is accepted and has no effect (there is no
run workspace). An agent without the capability in `/health` answers 400.

| Answer | Meaning |
|---|---|
| `200`, record `status: abandoned`, `exit_reason: cancelled` | It has stopped: the turn, its child process and its tool calls are over. Repeating the request gives this same record. |
| `200`, record `status: running`, `cancel_requested_at` set | It was asked to stop and had not within 5 s. Follow `GET /runs/{id}` or the events. Repeating the request waits again; it never interrupts the winding down. |
| `409` | It had already ended by itself (or did before the stop took hold): `detail` names the status, and the record keeps that ending. |
| `404` | No such run here. |
| `401`, `503` | As for every run route. |

- **Exactly one ending.** A turn that completes before the stop takes hold
  ends `succeeded`, and its record still carries `cancel_requested_at`. If
  the agent's process dies while stopping, the restart sweep says
  `interrupted`.
- **What is kept:** `output` (the text so far), `tool_calls` and `usage`. Usage covers the
  model requests that were answered. A request cut mid-answer is missing from
  it, except on a pydantic-ai run that streams, where it counts as far as the
  provider had reported it. It can be `null`, and so can the tool-call counts,
  when the harness does not say. `error` is `the run was stopped on request`.
- **A tool call in progress is cut, not awaited and not undone.** It is
  recorded with `ok: false`, `outcome: "unknown"`: it may have taken effect.
  A call still waiting for approval has `outcome: "not_run"`, its question
  leaves `/approvals`, and so do the run's queued async approvals.
  (On any run, stopped or not, `not_run` with a `reason` is a call whose
  approval failed: the handler crashed or the webhook was down. The run may
  still end `succeeded`, as after a refusal. And on any run of a CLI harness,
  `unknown` is also a call that its MCP server took, but never answered: the
  connection broke, or an HTTP error came instead.)
- **Events:** `run.cancel_requested` when asked; at the end one
  `item.completed` per tool call (with `outcome` when cut), the partial reply
  as an `agent_message` with `partial: true`, then `turn.cancelled` with
  `usage`. No `turn.completed` or `turn.failed` follows.
- **The conversation** (a named instance) goes on: a pydantic-ai instance
  keeps its history from before the stopped turn; the CLI harnesses keep
  their own session and start a new process for the next turn.
- **Callers waiting on the run:** `POST /run` answers `409`; `/run/stream`
  ends with `event: cancelled` and no `[DONE]`; `on_complete` does not fire.

**A failed run is recorded the same way:** `output`, `tool_calls`, `usage` and
a last event `turn.failed` with `error` and `usage`. Its `exit_reason` is
`usage_limit`, `timeout`, or `error` for anything else.

**Why `abandoned` and not a new status.** It has always been in the record's
vocabulary as a final state, so clients from before this capability read it
as one. A word they don't know could read as still running. No model-tier run
ends `abandoned` any other way, and `exit_reason` says why.

**`abandoned` is written last.** The run keeps its slot and reads `running`
until its model request, its tool calls and every process miragen can
identify as its CLI's have ended. That includes commands in a session of
their own and detached ones: the CLI is started as a child subreaper, so what
it leaves behind stays in its process tree for as long as it lives. A stop
that arrives when the turn has its result, and only its process is being
ended, leaves the run the ending it has.

**A stop also withdraws what the run queued.** Every call to this route takes
the run's waiting async approvals back, the one that answers 409 included.
A call a person approved *before* the stop is that person's own decision: it
carries on, possibly after the run reads `abandoned`.

**How long it takes**, by harness. "At worst" is a CLI that ignores
everything, measured with scripted CLIs, not the real ones. If the harness's own client
hangs as well, the code gives up on it after 16 s in all.

| Harness | What a stop does | At worst |
|---|---|---|
| pydantic-ai | Drops the model request or async tool, and waits for the tool to tidy up. | at once, see below |
| Grok | `session/cancel` and up to 5 s to save the session, then a kill. | about 6 s |
| Codex | `turn/interrupt` (up to 5 s), end of input (3 s), then a kill. | about 9 s |
| Claude Code | Interrupt (up to 5 s, for the final usage), end of input (5 s), then a kill. | about 11 s |

Three things have no bound of their own, and the run reads `running` for as
long as they take, since they cannot be interrupted: a synchronous tool, or
one that uses `asyncio.to_thread`; an MCP or gateway tool's own tidying up; and git while it
prepares an engineer's workspace (at most 10 minutes per git command).

A process that SIGKILL does not end (it runs as another user, or is stuck in
the kernel) is named in the record's `still_alive`, as `"<pid> <name>"`. A
run that was stopped reads `running` for as long as there is one. A run with
an ending of its own waits 15 s for it, then ends with `still_alive` set.
When the agent shuts down, runs being stopped get 10 s; what is not over by
then reads `interrupted` after the next start, with `cancel_requested_at`.

What stays out of reach, so that `abandoned` can be written while it works: a
command that detached itself *and* cleared the environment it was given, once
its CLI is gone (a CLI that crashed, or that did this in the last tenth of a
second before it ended, by itself or because it was asked to stop); work a
tool handed to another service (a peer agent's run, say), and threads or
processes a custom tool manages by itself.
Such a call is recorded as `unknown`.

**A `/run/stream` client that goes away** ends its run too: `interrupted`,
`exit_reason: client_disconnected`, or `abandoned` if it was also stopped.

A spoke forwards an `abandon` delivery to this route at most once and then
relays the run until its record says it has ended. A 409 settles the delivery
`rejected`. miragend proxies the route but doesn't advertise the
capability: its agents may run different builds, so ask the agent's own
`/health`.
