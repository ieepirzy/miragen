# Run timing: comparable measurements across harnesses

**Status:** implemented for pydantic-ai and Grok Build (issue #270). Claude Code
reports a turn's elapsed time and effort. Codex reports wall time. What a
harness does not report is left unknown.

`RunRecord.timing` (`RunTiming`, `miragen/models.py`) says how a run's time was
spent, in terms that mean the same under every harness. `GET /runs/{id}` serves
it. `RunRecord.timings`, beside it, is the last turn's waterfall for a person
reading one run.

## Rules

- **Null is not zero.** `null` means not measured. `0` means the harness sees
  that kind of time and there was none.
- **`partial`** lists the metrics that are lower bounds: a turn of the run went
  unmeasured, a call was still running when the turn was reported, or some of
  that kind is out of the harness's sight.
- **Metrics overlap.** They do not add up to the elapsed time, and none is
  derived by subtracting others from it.
- **A provider's figure is kept apart.** `provider_api_ms` is on the provider's
  or its CLI's own clock and definition; `model_request_ms` is latency measured
  here. Neither measures GPU compute, and neither fills in for the other.
- **One clock per union.** A turn's intervals are all on one process's
  monotonic clock. `started_at` is wall-clock time, for display only.
- **A turn counts once.** `turn_id` identifies a turn's measurement; the same
  turn recorded again (a replay, a repeated finish) replaces it. A request tried
  again within a turn is two requests, because both took time.
- **Totals are computed from every interval**, not from the capped
  `timings.spans` or `usage.calls`.

## Fields

All integers, in milliseconds unless noted; all nullable.

| Field | Meaning |
| --- | --- |
| `model_request_count` | model requests timed here, failed ones included (a count) |
| `model_request_ms` | their summed duration |
| `model_active_ms` | the union of their intervals |
| `provider_api_ms` | API time the provider or its CLI reported |
| `tool_ms`, `tool_active_ms` | tool executions, summed and as a union, without approval waits |
| `approval_wait_ms` | union of waits on an approval decision within a turn |
| `queue_wait_ms` | union of waits in the harness behind another turn, another instance's process start, or session maintenance |
| `partial` | names of the metrics above that are lower bounds (a list, never null) |
| `wall_ms` | acceptance to finish, idle time included (`duration_s`) |
| `dispatch_ms` | acceptance to the first harness turn: queueing plus history and memory setup |
| `idle_ms` | suspended between turns (`blocked_s`) |
| `turns` | one `TurnTiming` per harness turn |

A `TurnTiming` has the metrics down to `partial`, for that turn, and
`turn_id`, `started_at` (UTC), `turn_ms` (elapsed), `clock_id`,
`clock_start_ms`, `harness`, `harness_revision`, `model` (as reported) and
`effort`. For Claude Code, `effort` is the level it was started with
(`MIRAGEN_CLAUDE_EFFORT` or the profile's `Thinking`), and null when neither
names one: Claude Code's own default is not reported.

A measured request runs from sending it to the end of the response. Network
time, provider queueing and the provider client's own retries are inside; for a
streamed response so is the time the reader took to consume it.

## Parallel runs

Unions of parallel runs do not add up. To join them, take each run's
`model_request` spans from `timings.spans`, place them at
`clock_start_ms + start_ms`, and union only runs whose `clock_id` is equal.
`timings` holds the finishing turn's spans; its `turn_id` names the turn in
`timing.turns`. With `spans_truncated` set, or with a different `clock_id`, the
union is unknown.

`clock_id` is a hash of the kernel's boot id and time namespace, so containers
on one Linux host can share it. Elsewhere it is unique to the process.

## What each harness sees

| | pydantic-ai | Grok Build | Claude Code, Codex |
| --- | --- | --- | --- |
| Model requests | each one | null | null |
| `provider_api_ms` | null | grok's `apiDurationMs`; partial when a refused try was retried | null |
| Tools | each execution | calls through the gateway; partial with grok's web built-ins on | null |
| Approval waits | yes | yes | null |
| Queue waits | null | instance lock, waiting to start a process, session maintenance and replacement | null |

A model request made inside a tool (a sub-agent) is that tool's time. An
approval decided after its turn ended (`approval_delivery: async`) delays no
turn and is not in `approval_wait_ms`.
