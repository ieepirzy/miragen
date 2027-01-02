# Base-tier harnesses

Status: accepted direction (Ilari, 2026-09-24). PR A (this seam) is
implemented; the tool gateway and the Grok Build harness follow.

## Why

The base tier (`spec:` profiles) was PydanticAI-only. PydanticAI was never
meant to be the only harness. A self-contained agent CLI such as Grok Build
(on its subscription) is a harness the same way Claude Code is, even when it
drives a single model family. Later candidates include Hermes. MiraGen's own
harness is designed in [native-harness.md](native-harness.md).

The executor tier, which ran one-off worker jobs (a workspace, diff
harvest, resumable threads, interventions), was a different thing. It was
retired in 2026-12; harnesses are now the only way to run a coding CLI.

## Decisions

1. **Selection by model prefix.** `spec.model: grok-build:<model>` picks the
   Grok Build harness. This mirrors the `claude-code:<model>` selector
   convention. Any other string stays a pydantic-ai model string.
   Consequences:
   - A profile that relies on `spec.model` as a fallback PydanticAI model
     (the memory recall selector, the extraction worker) must name
     `memory.recall.model` / `memory.extraction.model` explicitly.
2. **The seam.** The app tier keeps these unchanged across harnesses:
   - instances, admission and run records;
   - the memory boundary;
   - telemetry run spans;
   - triggers and schedules.

   A harness only runs the turn: `run(turn)`, `stream(turn)` and `aclose()`,
   defined in `miragen/harness/base.py`. PydanticAI is the default harness,
   and its behaviour is unchanged.
3. **Tools through a miragen tool gateway.** A foreign harness can't call
   Python tools or use PydanticAI's approval hooks, so miragen serves the
   agent's whole tool set as one MCP endpoint on the agent container:
   - proxied `spec.capabilities` MCP servers, with per-run credentials
     injected by miragen;
   - runtime tools (memory, scheduling, speak, ask-human);
   - `@register` local Python tools.

   `approval_required` enforcement and tool-call records happen in the
   gateway, which fails closed. The host owns every tool call, as in the
   PydanticAI tier.

   A call at an MCP server that fails is made again only if it can't have
   run: the session could not be opened, the server refused the sign-in (HTTP
   401 with a `WWW-Authenticate` header), or the call was never sent. Then a
   server with `oauth` gets one new sign-in and the call once more. The model
   is told which it was: *was not run*, *has no result* (the server answered
   with an error), or *it is not known whether it ran*, which the record has as
   `outcome: "unknown"`. A result is passed on as it is, also
   when it doesn't fit the schema that the server lists for it.
4. **Grok's session is the conversation's source of truth.** Each instance
   maps to a native Grok session, and Grok compacts it itself.
5. **Transport: ACP, one long-lived `grok agent` process per instance.** The
   agent container is persistent. Spawning the CLI per turn is out. The ACP
   client bugs (miragen#145) are fixed as part of this work. Idle processes
   are evicted and resumed with `session/load`, re-sending `mcpServers` and
   `cwd`.
6. **The memory packet rides in the prompt for Grok (option a).** Grok takes
   system rules only at `session/new`, so the per-turn packet is prepended to
   the turn's prompt and persists in Grok's transcript. Grok's compaction
   handles it. This is a deliberate exception to §17.3's "transient packet"
   rule, made because relying on the agent to pull memory itself is brittle.
   If a per-turn system channel turns up in probing, prefer it.

7. **System instructions are stable, and a change forks the session.**
   `spec.instructions` goes in once, at `session/new`. Nothing is expected
   to edit the system prompt routinely. Per-turn context (the memory
   packet, runtime frames) goes in at the user-prompt level.
   - miragen stores an instructions hash beside each instance's session.
   - When the hash no longer matches, the next turn forks the Grok session.
     History is kept, and the fork carries the new instructions.
   - Instructions are never re-sent every turn.

## Open

- **The tool boundary for Grok.** Built-ins are removed through the agent
  profile (`tools: search_tool, use_tool`), a host-side `pre_tool_use` client
  hook denies anything outside the gateway, and the gateway fails closed.
  Nothing is claimed until a live probe with a subscription login shows it.

## The Grok Build harness (PR C)

A profile opts in with `spec.model: grok-build:<model>` (`grok-build:` alone
means Grok's default model):

```yaml
name: mira
mode: interactive
triggers: [{type: http}]
spec:
  model: grok-build:grok-4.6
  instructions: |            # the session's rules; a change forks the session
    You are Mira…
  capabilities:              # MCP only on a gateway harness
    - MCP: {name: mira, url: http://mira:8441/mcp, bearer_token_env: MIRA_MCP_TOKEN}
approval_required: ["mira_perform_device_action"]   # enforced by the gateway
voice:
  provider: http
  url: http://mira-voice:8450/speak
  instructions_file: speak-instructions.md
```

**Runtime shape**
- There is one `grok agent … stdio` process per instance. Each process gets:
  - `--agent-profile <GROK_HOME>/miragen-agent-profile.md` (`tools: search_tool, use_tool`);
  - an allowlisted environment: `HOME=<GROK_HOME>/hermetic-home`, the instance's `MIRAGEN_GATEWAY_TOKEN`, and no `XAI_API_KEY` or `GROK_*`;
  - a working directory of `<MIRAGEN_GROK_WORKDIRS>/<instance>`.
- **Session state.** `<GROK_HOME>/miragen-instances.json` maps each instance to its Grok session id and an instructions hash.
  - A (re)started process resumes the session with `session/load`.
  - A changed hash forks the session (`x.ai/session/fork` with the new `rules`).
- **Ephemeral runs.** A run without `use_history`/instance gets a fresh session in a process that exits after the turn.
- **Reasoning effort.** `MIRAGEN_GROK_EFFORT` (`low`, `medium`, `high`, `xhigh`) sets each process's `--reasoning-effort`; `MIRAGEN_GROK_INSTANCE_EFFORT=mira-heartbeat=low,…` overrides it per instance. Unset means grok's default for the model (grok-4.6: high). grok accepts an unknown level without complaint, so miragen refuses one at startup. A spawn's effort shows on the `spawn` span of the run's timings. Ephemeral runs (`/run` without history) are keyed `run-<id>`, so a per-instance level never matches them: they take `MIRAGEN_GROK_EFFORT`.
- **Per-turn effort.** A turn (`POST /instances/{name}/turns`) or a launch (`POST /runs`) may carry `effort` (`low`, `medium`, `high`, `xhigh`; anything else is a 422) for a cheaper or a deeper turn without restarting the process. `/health` advertises `turn-effort/v1`; a build without it ignores the field, so a client checks for the capability first. The harness changes the live session with ACP `session/set_config_option` (`reasoning_effort`) right before the prompt, only when the session is at another level, and only if the session lists that option (and level) in its `configOptions`. The value goes as a bare id, as ACP's schema has it; a grok that answers invalid params (-32602) gets it once more as `{"value": <id>}`, the shape grok's user guide example shows, and the shape it took is used from then on. Effort is session state, so a turn without one, and every maintenance prompt (memory save, compaction, handoff note), first goes back to the configured level, or, with none configured, to the instance's baseline: grok's default, the level a session started with no `--reasoning-effort` was at. It is kept in the instance's state (`effort_baseline`), written at every `session/new` (first session, rotation) started with no level configured, so a restarted process that loads a session a turn left at another level still goes back. A session started under a configured level records no baseline: its level is the setting's, not grok's default. So an instance that has only run under a configured level has none once the setting is removed, until its next `session/new` (a rotation) records the default; until then it stays at the level its session is at. With no configured level and no known baseline, a turn's effort is refused (`skipped`, `no_baseline`), because nothing could undo it, and a turn without one makes no call. The level a session is at is read from what grok lists for it, never assumed from the spawn flag: a loaded session can carry an earlier process's level. A change that is not offered, fails, is not taken or is not answered within 10 s never fails the turn: the turn runs at the level the session is at, the reason is logged once per instance, and the `effort` span of the turn's timings says what happened (`action`: `set`, `unchanged`, `skipped`, `failed`, `ignored`; `level`: the level the prompt ran at, left out when it is not known). A change that timed out may still be applied late, so the level is then treated as unknown and the next prompt sets it again. The Claude Code and Codex harnesses ignore `effort`.
- **Prewarm.** `MIRAGEN_GROK_PREWARM=conv_*,…` (glob patterns) starts the most recently used matching instances' processes in the background when miragen starts, at most `MIRAGEN_GROK_PREWARM_MAX` (default 1) and never past the process cap. The first turn after a restart then finds its process running (grok start + `session/load` is ~15 s on the homelab). No model call is made.
- **Eviction.** `MIRAGEN_GROK_MAX_PROCESSES` (default 3) caps idle processes (least recently used goes first), and `MIRAGEN_GROK_IDLE_S` (default 900) stops idle ones; `MIRAGEN_GROK_INSTANCE_IDLE_S=mira-heartbeat=120,…` sets it per instance, so background lanes can stop right after their turn while a chat stays warm for days. Either way the conversation resumes on the next turn.
- **Timeouts.** `MIRAGEN_GROK_TURN_TIMEOUT_S` (default 600) sends `session/cancel` and drops the process.
- **Tool calls.** The gateway is served at `/mcp/gateway/` on the agent's own port, and is the only MCP server in the hermetic config.
  - Permission requests that don't name a `gateway__*` tool are rejected host-side.
  - Approvals and tool-call records happen in the gateway.
- **Login.** Log in once per `GROK_HOME`, on the subscription:
  `docker exec -it -e HOME=/agent/grok-home/hermetic-home -e GROK_HOME=/agent/grok-home <container> grok login --device-code`.
  A missing login fails the turn with that instruction (strict auth). The harness never falls back to an API key.

**Verified against a scripted `grok agent`** (`tests/fixtures/fake_grok_agent.py`, seeded with grok 1.0.41's real `initialize`), and still owed a live, logged-in probe:
- Does the agent profile actually remove the built-ins?
- Do permission requests name `gateway__<tool>`?
- Is `requirements.toml`'s MCP allowlist honoured in ACP mode?
- Does `x.ai/session/fork` accept `rules`?
- Is `session/load` enough to restore the config-declared MCP server?

### Discarding an instance

`DELETE /instances/{name}` asks the harness to forget the instance when the
harness owns its conversation. For Grok Build, that means:

- stop its process;
- drop its session mapping;
- delete `$GROK_HOME/sessions/<percent-encoded cwd>/`, which holds every
  session and fork for that working directory;
- delete the working directory itself.

A profile can swap harnesses (`spec.model`), and each keeps its own
conversation on disk, so DELETE also discards what the harnesses *not*
running now hold for the instance (mapping, session files, working
directory; `forget_inactive_harnesses`) and its entry in the served-by
ledger. Otherwise swapping back would resume the deleted conversation.

A busy instance gets a 409. Clients that rotate conversations (Mira's episodes)
use this to prune retired instances. Run records are telemetry and have their
own retention (`MIRAGEN_RUN_RETENTION`).

### Session lifecycle (compaction, rotation, handoff)

A conversation instance never ends, but the Grok session behind it does:
every model call re-sends the whole context. After each turn, the harness asks
a policy what to do (`miragen/harness/grok_lifecycle.py`):

| Action | What runs | Default trigger |
|---|---|---|
| none | — | below the compaction threshold |
| compact | a memory-save turn, then grok's `/compact` | context ≥ 150k tokens |
| rotate | one turn that saves memories and writes a handoff note, then a fresh session | the 3rd compaction point, or context ≥ 400k (grok-4.7's window is 500k) |

- **Maintenance runs after the user's turn returns.** It holds the agent lock,
  so the user's reply is never delayed. The next turn waits for maintenance to
  finish and then lands in the session it leaves behind.
- **The instance name never changes**, so a client's conversation never sees
  sessions. `GET /instances/{name}/session` reports `fresh` (the next turn
  opens a rotated session) from the moment the policy decides. A client can
  use it to add its own recent transcript. `POST /instances/{name}/rotate`
  rotates on request.
- **The handoff** is best-effort. The model is told the size limit
  (`MIRAGEN_GROK_HANDOFF_MAX_CHARS`, default 4000); a longer note is cut, not
  retried. The next session's first turn gets it inside `<handoff>`, together
  with facts about the previous session: its turns, its compactions, its
  context size at the end, why it rotated, and how many memory writes the
  plane accepted and when.
- **A session past the model's window** fails every turn before sampling,
  so the policy (which runs after a turn that succeeded) never gets to act.
  grok answers such a turn with a JSON-RPC `Internal error` (-32603) and puts
  the reason on stderr only, as an `ERROR error=Internal error: {` block whose
  `"message"` reads `Failed to start sampling: [input_too_large] ... (N tokens
  > M tokens)`. The harness treats a turn as an overflow only when both hold,
  and only for stderr lines read since that turn began. It then rotates the
  instance as maintenance (reason `context_overflow`), with no memory-save turn
  and no note, since the old session can take no turn; the handoff says so and
  gives grok's sizes (a note the overflowing turn was carrying from the
  session before is carried over). The turn is tried once more in the new
  session only if the refused try had done nothing yet (no model response,
  text, tool call, or gateway call); otherwise it fails rather than act twice,
  and the next turn finds the new session. Either way the result, or the
  failed run, carries `session_rotated: "context_overflow"`
  (`RunRecord.session_rotated`). When the prompt alone is past the window
  (grok's count minus the session's size before the turn), a new session
  would refuse it too: the session is kept, the turn fails with
  `GrokPromptTooLargeError`, and the ledger records `prompt_too_large`. Any
  -32603 whose stderr is not that block is logged and ledgered
  (`internal_error`), so a reworded report shows up.
- **Stored handoffs stay readable after a rollback.** A miragen from before a
  `Handoff` field builds `Handoff(**stored)` and fails on a key it doesn't
  know, so fields added later (`LATER_FIELDS`: grok's overflow sizes) are
  stored beside the handoff (`handoff_extra` in the instance's state), and
  `Handoff.from_json` drops keys it doesn't know.
- **Grok's own auto-compaction** stays on as a safety net at 90% of the window
  (`MIRAGEN_GROK_NATIVE_COMPACT_PERCENT`). It emits the same
  `auto_compact_completed` notification, so it is counted and logged, but no
  memory save runs before it.
- **The memory plane** sees each rotated session as its own session
  (`<agent>-<instance>-s<n>`). Compactions and rotations are sent as
  `context.compacting` and `context.closed`, so the plane writes an episode
  and a checkpoint for each.
- **Retired sessions'** files are deleted after
  `MIRAGEN_GROK_SESSION_RETENTION_DAYS` (default 30).
- **The policy is a first guess.** The thresholds and "every 3rd" are
  env-tunable (`MIRAGEN_GROK_COMPACT_AT_TOKENS`,
  `MIRAGEN_GROK_ROTATE_AT_TOKENS`, `MIRAGEN_GROK_ROTATE_AFTER_COMPACTIONS`), or
  the whole function can be replaced (`MIRAGEN_GROK_LIFECYCLE_POLICY=module:attr`).
  `<grok_home>/lifecycle/<instance>.jsonl` records the context size per turn,
  every compaction's before and after sizes (and whether miragen or grok
  triggered it), memory writes, and each rotation. That is the data a better
  policy gets derived from.
- **Wire facts** (grok 1.0.41, observed live): usage (`response_completed`)
  and compaction (`auto_compact_completed {tokens_before, tokens_after}`)
  arrive as `_x.ai/session_notification`, not `session/update`. The context
  size is the last model call's input plus cache tokens. `/compact <hint>` is a
  command sent as a prompt, and a session with only a few turns doesn't shrink:
  recent turns are kept whole.
- `MIRAGEN_GROK_LIFECYCLE=off` disables all of this.

### Turns in a conversation instance

`POST /instances/{name}/turns {prompt, idempotency_key, provenance?, effort?}` → 202
`{turn_id}` starts a turn with the instance's history. It is the base tier's
name for an instance launch through `/runs`, which stays for
executor jobs, and it has the same durable, idempotent acceptance: a retried
key returns the same turn (200, `duplicate: true`).

A turn is asynchronous because it can take minutes (tools, approvals). The id
is how a caller waits for it (`GET /instances/{name}/turns/{turn_id}`, the
same record as `/runs/{turn_id}`), resumes waiting after its own restart
without sending the turn twice, and attributes the turn's tool calls,
approvals and usage.

## The Claude Code harness

`spec.model: claude-code:<model>` (e.g. `claude-code:sonnet`; `claude-code:`
alone means Claude Code's default) runs the same base-tier turns on the Claude
subscription. It exists so a persistent agent can swap subscriptions (Grok
rate limited → Claude, and back) by changing `spec.model` and redeploying,
without any change on the client side.

**Runtime shape** (`miragen/harness/claude_code.py`, through claude-agent-sdk):
- **Processes.** There is one long-lived `claude` process per instance, run as the SDK's CLI binary (bundled with claude-agent-sdk; `CLAUDE_BIN` overrides it). Eviction and timeouts work as for Grok (`MIRAGEN_CLAUDE_MAX_PROCESSES`, `MIRAGEN_CLAUDE_IDLE_S`, `MIRAGEN_CLAUDE_TURN_TIMEOUT_S`, which `spec.harness.turn_timeout_s` overrides for one agent, profile contract v8); `MIRAGEN_CLAUDE_EFFORT` sets the effort level, which the profile's `Thinking: {effort: …}` capability overrides for one agent (profile contract v10). A level that the model doesn't have is refused when the profile is validated. With neither, Claude Code uses the model's default.
- **Hermetic.**
  - `CLAUDE_CONFIG_DIR=<MIRAGEN_CLAUDE_HOME>` (default `/agent/claude-home`) with no settings sources, no skills, no plugins and no CLAUDE.md.
  - The built-in tools are removed (`tools=[]`); the profile's `WebSearch`/`WebFetch` capabilities map to Claude Code's own.
  - `--strict-mcp-config` makes the gateway (server name `gw`) the only MCP server. Its bearer is `${MIRAGEN_GATEWAY_TOKEN}`, expanded from the child's environment.
  - `can_use_tool` allows only `mcp__gw__*` and the enabled web tools; permission mode is `default` (never `bypassPermissions`, which would skip the callback).
  - Tool search is off (`ENABLE_TOOL_SEARCH=false`): it would defer gateway tools behind a built-in the harness removes.
  - Prompts are delivered verbatim (no `@path` expansion, no slash commands).
- **Tools before the turn.** See [Preflight](#preflight). Claude Code is asked for its MCP status (`get_mcp_status`), and `gw` must be connected and have a list within 30 s. The gateway turn is open before a new process starts, so its first list is made with the turn's own credential. The gateway keeps a list, its age and the backoff per credential, until the turn ends. A process keeps the list it fetched when it started. If the servers' lists have other tool names now (it got one that the gateway had kept, or a server was down, changed, or shows this turn's credential other tools), `gw` is reconnected before the prompt is sent, and Claude Code fetches the list that was checked. A process whose turn is stopped before it has its list isn't used again, because it would fetch the list without the turn's credential. One that has its list outlives a turn that a missing server stopped. Claude Code's tool-list cache is off (`MCP_DISCOVERY_CACHE=0`): with it, a healthy server stays `pending` until its first call. The tools a turn starts with go to the log and, as one `tools.listed` event per turn, to the run's events: the number of tools and their names (at most 200, 80 characters each), and how long the turn waited for them. Claude Code's own web tools are not in it.
- **Subscription only.** The SDK merges the parent environment into the child's, so the CLI is launched through an exec wrapper (`<claude_home>/miragen-claude`) that keeps an allowlist. The child sees `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) or a login in `CLAUDE_CONFIG_DIR`, and never `ANTHROPIC_API_KEY`, a base URL or the deployment's upstream MCP secrets.
- **Sessions.** `<claude_home>/miragen-instances.json` maps each instance to its Claude Code session. It is separate from Grok's, so swapping back resumes Grok's own sessions. A (re)started process resumes with `--resume`. A missing session file starts a new session and reports `fresh`.
- **Per-turn context** (the memory packet) rides the prompt. The system prompt is `spec.instructions` (plus voice guidance) and stays byte-stable, so the prompt cache holds. An instructions change takes effect when the process next starts: Claude Code takes the system prompt per launch, not per session.
- **Lifecycle.** Claude Code compacts on its own. By default that happens near the model's full window (sonnet: 967k, observed), so a persistent agent sets `MIRAGEN_CLAUDE_AUTO_COMPACT_WINDOW` (→ `CLAUDE_CODE_AUTO_COMPACT_WINDOW`; 100000 is Claude Code's floor and compacts at 67k, observed via `get_context_usage`). Its PreCompact hook reaches the memory plane as `context.compacting`. There is no miragen compaction/rotation policy and no handoff note here. `POST /instances/{name}/rotate` starts a new session (the plane sees `context.closed`), and `DELETE /instances/{name}` removes the process, mapping, session files and working directory.
- **Clock order** as for Grok: with gated tools, `MCP_TOOL_TIMEOUT` is `approval_timeout_s + 120` s and the turn timeout is raised above it.

### Preflight

Before anything is sent to the model, a turn checks that the agent can reach
the tools its profile gives it (`miragen/harness/preflight.py`). If it can't,
the run ends as `failed` with `exit_reason: preflight_failed`, and no model
tokens are spent. Starting it again is safe: nothing ran.

- **A required server** is every MCP server that isn't `optional`. In each turn
  it has to list its tools with that turn's credential, and every name in its
  `allowed_tools` must be there. One that doesn't stops the turn and is named,
  with the tools it lacks. So a profile should mark as `optional` what its
  agent can do without: a conversation also stops for a required server.
- **An optional server** that is missing is recorded, and the turn starts. It
  isn't asked again while its last list or failure is minutes old.
- **Limits.** The servers are asked at the same time, 10 s each, an optional
  one 5 s. A required one that fails is asked once more. A list made since the
  turn began counts, an older one doesn't. All of it fits in 30 s.
- **What is checked is what the agent has.** The gateway remembers which names
  each process fetched. If they still differ from the checked lists after one
  reconnect, the turn stops. Only names are compared: a changed description or
  input schema reaches a running process when it starts again.
- **Unknown is not good enough.** A required server that still has no result
  after the second attempt stops the turn like a failed one, and reads `unknown`.
- **Lists in pages** are read to the end, at most 50 pages and within the same
  10 s. If a list doesn't end, the check passes only when every name in
  `allowed_tools` was on it.
- **A taken name.** An allowed tool isn't offered when a local tool or a server
  with a longer name has its name. That fails the check as `name_taken`.
- **Listing is all that is done.** No tool is called, since a call can have
  effects. A passed check means that the server answered, took the credential
  and offers the tool, not that a call will succeed.

One `preflight.completed` event per turn holds the result:

| Field | |
|---|---|
| `result` | `failed` if a required check failed, `unknown` if one is unknown, else `passed`; `skipped` if nothing was required |
| `started` | whether the turn went on |
| `duration_ms`, `omitted` | the whole time; checks beyond the 50 that the event holds |
| `checks[]` | `check`, `server`, `required`, `result`, `reason`, `duration_ms`, and `missing` (names from `allowed_tools`) |

`check` is `tool_server` (a server behind the gateway), `agent_tools` (Claude
Code is connected to the gateway and has the lists that were checked) or `plugin_server` (one that a
plugin brought: recorded as it is then, never waited for, never a reason to
stop, and not looked at when no server is required). `reason` is a fixed word, listed in the module, and never an error's own
text, which could hold an address. `unknown` is never turned into `passed`.

| Harness | |
|---|---|
| Claude Code | as above |
| native | records the same event. A turn starts as long as there is any tool, so a missing required server reads `result: failed`, `started: true` ([why](native-harness.md)) |
| Grok, Codex | no check yet (#334) |
| PydanticAI | not served by the gateway; no check yet |

### Pinning a model

The part after `claude-code:` goes to the CLI as `--model` unchanged, so it
can be an alias (`sonnet`, `opus`) or a full model id. An alias follows Claude
Code's newest model of that family: `--model opus` ran `claude-opus-5-5` on
2026-10-14. To stay on one model, name its full id, e.g.
`claude-code:claude-opus-4-8` (`examples/profiles/opus-4-8-engineer.yaml`,
pinned by `tests/test_model_pin_profile.py`). The harness sets no fallback
model, so an unavailable model fails the turn instead of switching.

Subagents (engineer posture only; the locked posture has no Agent tool) run in
the same process. Which model they run is `spec.harness.subagent_model`:

- **`inherit`** (default). miragen sets nothing; Claude Code resolves it.
  Existing lanes launch exactly as before. Observed live on CLI 2.1.299 (the
  version claude-agent-sdk 0.2.166 bundles), parent `--model claude-opus-4-8`:
  - a `general-purpose` and an `Explore` subagent ran `claude-opus-4-8`;
  - an Agent call with `model: "opus"` ran `claude-opus-4-8` (same family as
    the parent);
  - an Agent call with `model: "sonnet"` ran `claude-sonnet-5-5`.

  So the session's model holds unless an Agent call or an agent definition
  names another family. That is CLI behaviour, not a miragen guarantee.
- **`pin`**. The claude child gets `CLAUDE_CODE_SUBAGENT_MODEL=<spec.model's
  id>` and `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1`. The variable alone is not
  enough: the call with `model: "sonnet"` still ran `claude-sonnet-5-5` with
  only `CLAUDE_CODE_SUBAGENT_MODEL` set. With FORCE as well it ran
  `claude-opus-4-8` (both observed on CLI 2.1.299). The CLI also drops an agent
  definition's own `model:` under FORCE (read from the 2.1.299 bundle, not
  observed).

  `pin` is refused under `posture: locked`, with `claude-code:` alone (no id
  to pin) and with `subagent_depth: 0`, since all three would be dead config.

  Points to weigh before pinning:
  - **Cost.** `pin` covers every subagent, not just the ones you write. That
    includes `Explore` and any agent a plugin ships, which would otherwise run
    a cheaper model of their own choosing. All of them run on the pinned
    model, so usage goes up.
  - **Aliases.** The pin is whatever `spec.model` names. With an alias such as
    `claude-code:opus`, `pin` follows whatever that alias resolves to at
    launch, so it moves when Claude Code's newest Opus changes. To stay on
    one model, use a full id.
  - **Untested.** A child `claude -p` that a hook or a plugin starts inherits
    the environment, but whether it honours
    `CLAUDE_CODE_SUBAGENT_MODEL` or its own `--model` is untested.
  - **Contract.** `pin` implies profile contract 5, so miragend never places
    a pinned profile on an image that can't read the key. The default
    `inherit` is left out of serialized profiles, so a profile that doesn't
    pin still runs on a v4 image.

`env_passthrough` refuses `CLAUDE_*`/`ANTHROPIC_*`, so `subagent_model` is the
only profile-side control. A deployment-written `<claude_home>/settings.json`
`env` can still set these variables or `ANTHROPIC_DEFAULT_OPUS_MODEL`. Its
precedence over the child environment is untested.

Profiles that actually run live in the deployment repo, not in this public
repository. The example here only illustrates the setting.

### Engineer posture

Everything above is the default, `locked` posture. `spec.harness.posture:
engineer` (mirarun ADR-041 §4–§6; `miragen/harness/engineer.py`) runs the
same harness as an unattended software engineer: one container per project
lane, N instances in it, each a long-lived Claude Code session in its own git
worktree. The container is the boundary.

```yaml
name: lane-miragen
mode: hybrid
triggers: [{type: http}, {type: interval, every_s: 3600}]
spec:
  model: claude-code:sonnet
  instructions: |                # appended to Claude Code's own system prompt
    You are an unattended engineer on lane miragen…
  harness:
    posture: engineer
    subagent_depth: 1            # default; 0 = no subagents
    repositories:
      - url: https://gh-broker.internal:8443/ieepirzy/miragen.git
    git_broker:
      host: gh-broker.internal:8443
      credential_file: /run/secrets/broker_credential   # v1: one per container
      ca_bundle: /etc/ssl/certs/with-broker-ca.pem       # combined bundle, optional
    plugin_dirs: [/agent/plugins/miradesign, /agent/plugins/miragen-memory]
    env_passthrough: [MIRADESIGN_URL]   # non-secret plugin config only
    miradesign_agent_per_instance: true   # default: actor agent:claude-code/<instance>
    ask_human:
      url: https://design.muutto365.fi
      project: miragen
      token_file: /run/secrets/miradesign_mcp_token   # a MIRADESIGN_MCP_TOKENS entry
      to: [ilari]
```

Declaring `spec.harness` at all implies profile contract v4
(`miragen/profile_contract.py`). The block is refused on any model other than
`claude-code:`, engineer fields are refused under `posture: locked` (dead
config), and `posture: engineer` is refused on external/hybrid agents.

What changes against the locked posture (launch options in
`ClaudeCodeHarness._engineer_options`; the locked options are pinned
byte-for-byte by `tests/fixtures/claude_code_locked_options.json`):

| | locked | engineer |
|---|---|---|
| Built-in tools | none (`--tools ""`, plus enabled web tools) | Claude Code's default set (`--tools default`): Bash, Read, Edit, Write, Glob, Grep, Agent, TodoWrite… WebFetch and WebSearch only when the profile's `capabilities` name them; otherwise a deny rule in the flag settings removes them. See "Web tools" below for what this does not stop |
| Permissions | `default` + `can_use_tool` (gateway tools only) | `bypassPermissions`, no `can_use_tool` (it is never consulted under bypass); enforcement is hooks |
| System prompt | `spec.instructions` only | Claude Code's preset + `spec.instructions` appended |
| Settings | none (`--setting-sources=`) | `user` only: `<CLAUDE_CONFIG_DIR>/settings.json`, plus flag settings (`disableAllHooks: false`, and the deny rule above); never the repository's `.claude/settings.json` |
| Skills / plugins | none | `skills="all"`; `plugin_dirs` as SDK local plugins, plus plugins enabled in the user settings |
| MCP | the gateway only (`--strict-mcp-config`) | the gateway (`gw`) plus plugin/settings MCP servers |
| Working directory | `<workdirs>/<instance>` | the instance's worktree (one repo) or `<workdirs>/<instance>` holding one worktree per repo |
| `MIRAGEN_WORKER` | always `1` | `1` only when the profile has `memory:` (miragen captures); otherwise unset so the miragen-memory plugin's hooks capture |

**Web tools.** The deny rule decides which tools the agent is given. Settings
files, settings hooks and subagents cannot take it back, but it is not a lock:

- It is no network boundary: Bash can still reach whatever the container can.
- A second `claude` process started from Bash does not get the flag settings,
  so it has the web tools.
- Plugin code that runs inside Claude Code may be able to approve a denied call
  where no managed settings are installed; this has not been tested.

To keep an agent off the web, limit the container's network.

**Approvals.** `approval_required` still gates gateway tools (the gateway
enforces it), but the built-in tools never pass through the gateway: a glob
naming `Bash` or `Edit` guards nothing in this posture.

**Loading plugins.** Two ways, both deployment-side (miragen only makes them
loadable):
- `plugin_dirs`: directories baked into the image or mounted (e.g. the
  MiraDesign plugin and `plugins/miragen-memory` from this repository).
  Loaded with the SDK's `plugins` option on every session.
- `<CLAUDE_CONFIG_DIR>/settings.json` (`MIRAGEN_CLAUDE_HOME`, one per
  container): `enabledPlugins` and `extraKnownMarketplaces` pointing at
  directory marketplaces in the volume, the same as an interactive install.
Plugins need their own configuration (MiraDesign URL and token, the memory
bridge's URL and token). The exec wrapper's allowlist strips everything else.
- **Credentials** go in the deployment-written `settings.json` (`env`) or in
  files the plugin reads, never through `env_passthrough`.
- **`env_passthrough`** is for non-secret configuration such as
  `MIRADESIGN_URL`. It refuses `ANTHROPIC_*`, `CLAUDE_*`, `MIRAGEN_*`, `MIRARUN_*`, `GIT_*`
  (`GIT_CONFIG_PARAMETERS`/`GIT_CONFIG_COUNT` could add a credential helper
  for any host), `GH_*`, `SSL_*`, `LD_*`, `*_KEY`, `*_TOKEN`, `*_SECRET`,
  `*_PASSWORD`, `*_CREDENTIALS`, `NODE_OPTIONS`, `NODE_EXTRA_CA_CERTS`,
  `BASH_ENV`/`ENV`, `PYTHONPATH`/`PYTHONSTARTUP`, `PATH`, `HOME`,
  `MIRADESIGN_AGENT`, `MIRADESIGN_RUN_FILE` and the proxies (including
  `ALL_PROXY`).
- **At spawn,** a passthrough never overrides a variable the harness set.

**Variables for the shell** (MiraRun ADR-066; `miragen/harness/shell_env.py`).
Off unless the platform names a file in `MIRAGEN_SHELL_ENV_FILE`. The spoke does
for an agent with an environment (`spoke-pull-mode.md` §4). Claude Code runs that file before each Bash command.
- **Who gets them:** the commands, including those in the background. Not
  MiraGen, the `claude` process, hooks, stdio MCP servers or the
  `apiKeyHelper`: `tests/test_shell_env.py` reads the environment of each with
  the real CLI, also with refused names forced into the file.
- **Who writes it:** the platform, with `shell_file`, which checks the document
  and quotes every value. The harness refuses to start an agent whose file is
  missing, or could be changed by the agent.
- **Set twice:** in the process environment and in the flag settings. `env` in
  the user settings wins over the first, and a session can rewrite those.
- **How large:** at most 32 KiB, counted as written (a `'` takes four bytes).
  Claude Code puts the file and the command into one argument for bash, and
  Linux takes 128 KiB there.
- **A plugin's SessionStart hook** may add variables of its own. Claude Code
  gives it a separate file under `<CLAUDE_CONFIG_DIR>/session-env/<session>/`,
  runs it after the platform's, so the hook's value wins, and keeps it when the
  session is resumed. A command could leave a file there too, so the harness
  removes that directory before it resumes a session. Hooks that run on a
  resume write their variables again. **One with the matcher `startup` does
  not, and its variables are gone after a resume.** The `miragen-memory` and
  `miradesign` plugins have no such hook.
- **What this promises, and what not.** The platform's file cannot be changed by
  the agent. An agent with a persistent home can still influence its own later
  runs, as it could before: with a `SessionStart` hook in its user settings,
  with `readonly NAME=…` in `~/.bashrc`, or with a process that survives the run
  and writes into `session-env/` again. So a variable is a setting, not a
  control: nothing may rely on an agent having the value it was given.

The posture is subscription-only like the locked one (`CLAUDE_CODE_OAUTH_TOKEN`
or a login in `CLAUDE_CONFIG_DIR`).

**Why no project settings.** A worktree's `.claude/settings.json` is whatever
branch is checked out, including a PR branch from outside. Its `env`,
`apiKeyHelper` or `ANTHROPIC_BASE_URL` could redirect the subscription token
or switch billing, and headless mode shows no trust prompt. It could also set
`disableAllHooks`: the CLI (2.1.299) has messages for hooks being "turned off:
the project's settings … set disableAllHooks". So `setting_sources` is
`["user"]`, and the flag-settings layer (highest precedence among
user-controlled sources) pins `disableAllHooks: false`.

Unverified live:
- whether `disableAllHooks` would also silence the SDK's in-process callback
  hooks;
- whether the flag-level `false` wins over a `true` in user settings.

The repository's `CLAUDE.md`/`AGENTS.md` is therefore not loaded
automatically. The kickoff tells the agent to read it, so its text stays in
the conversation, not the system prompt.

**Workspaces.** Each repository gets one shared bare clone,
`<claude_home>/repos/<name>.git` (`git init --bare` + `origin`, so it holds
only remote-tracking refs and the agents' own branches). The first spawn of
an instance creates `<workdirs>/<instance>/<name>` with `git worktree add
--detach` at the remote's default branch, fetching first, so a new instance
starts from the latest default branch. An existing worktree is never reset:
it is the agent's work in progress, and it survives process restarts. The
clone/fetch runs before the process starts, outside the spawn lock, with one
lock per shared clone and subprocess timeouts. A failure (git, or an
`OSError` such as a full disk) fails the turn (`workspace for '<instance>':
…`). Directory names are plain names: one derived from the URL is validated
like an explicit `name` (no `.`, `..`, empty or hidden names; URLs carry no
query or fragment). Provisioning separately refuses any path that does not
resolve to a direct child of the instance directory, including a worktree
replaced by a symlink. `DELETE /instances/{name}` removes the
instance directory and prunes its worktrees from the shared clones. Branches
the agent created stay in the shared clone. The same holds for ephemeral runs
after their turn. Requires `git` (and `gh`) in the image (the Dockerfile
installs both).

**Git and gh through the broker.** The harness writes
`<claude_home>/miragen-gitconfig` (`GIT_CONFIG_GLOBAL`; `GIT_CONFIG_NOSYSTEM=1`,
`GIT_TERMINAL_PROMPT=0`). It contains:
- `url.https://<broker>/.insteadOf` for `https://github.com/`,
  `git@github.com:` and `ssh://git@github.com/`;
- a credential helper scoped to `https://<broker>` that prints the
  credential from `credential_file` at call time
  (`MIRAGEN_BROKER_CREDENTIAL_FILE`);
- the commit identity (`commit_name` and `commit_email`, defaulting to the
  agent name).

No credential is written into a repository's config or onto a command line.
`gh` gets `GH_HOST=<broker>` and `GH_ENTERPRISE_TOKEN`, read from the same
file when the process starts, because gh takes tokens only from the
environment or its hosts file. `ca_bundle` sets `GIT_SSL_CAINFO` and
`SSL_CERT_FILE`. It must be a combined bundle: `SSL_CERT_FILE` replaces the
system roots for Python and Go tools. Leave it unset when the broker's CA is
in the image's trust store. `gh pr …` uses GraphQL, which the broker refuses
for v1 (ADR-041 §7.3). Pull request operations are the broker's MCP tools.

A turn may bring its own broker credential: `MIRARUN_BROKER_CREDENTIAL` in its
`secret_env`, which MiraRun mints for a lane engineer's turn on a spoke. It is
used instead of `credential_file`, for that instance only, from a 0600 file
beside the MiraDesign run token that is removed when the turn ends. Because gh
reads its token at process start, a turn with another credential than the
running process has starts a new process and resumes the conversation.

A pod on a spoke starts with no credential, so the engineer image cannot fetch
the MiraDesign plugin at start there. With `ENGINEER_PLUGIN_ON_FIRST_TURN=1`
the harness installs it before its first session, with that turn's MiraDesign
run token. The token only fetches the bundle and is never stored. If it fails,
the turn fails and the next one tries again.

*Follow-up:* the credential is per container in v1. ADR-041 binds it to (lane,
session). To get there, the supervisor mints one per session and the harness
hands it to that instance's process: a per-instance file, the helper keyed on
the instance, and `GH_ENTERPRISE_TOKEN` per spawn.

**Subagent depth.** Claude Code runs subagents inside the same `claude`
process, so an environment variable cannot carry depth into them. The limit is
enforced by SDK hooks (`SubagentDepthPolicy`):
- `PreToolUse` on `Agent|Task` sees an `agent_id` only when the caller is a
  subagent (claude-agent-sdk 0.2.166).
- `SubagentStart` records each subagent's depth.
- A call that would exceed `subagent_depth` is denied with a reason the model
  sees.

The CLI does not say which Agent call started a subagent. A starting subagent
therefore gets the deepest depth among the spawns still in flight, and a
caller whose depth is unknown counts as at the limit. Both choices err
towards refusing. Limits:
- Nested subagents, and hook denies under `bypassPermissions` (the SDK
  documents PreToolUse as the way to gate tools in that mode), are not yet
  verified in a live model turn.
- A `claude` process the agent starts itself through Bash is outside the
  hook. It has the subscription token, because the token is in its
  environment.

**Per-instance MiraDesign identity.** With `miradesign_agent_per_instance`
(default `true`), each instance's `claude` process gets
`MIRADESIGN_AGENT=<instance name>`. The MiraDesign plugin's hook client reads
that variable from its environment (`AGENT_ENV_VARS` in
`plugins/miradesign/miradesign_hook/client.py`) on every event, starting with
SessionStart. The daemon turns it into the actor key `agent:claude-code/<name>`
(`miradesign.harness.identity.actor_key`). MiraDesign slugs the name: it
lowercases it, turns anything outside `[a-z0-9._-]` into `-`, strips leading
and trailing `-`, and keeps the first 48 characters. That loses information:
instance names may be up to 63 characters, so `…-engineer-1` and
`…-engineer-2` past 48 characters would become one actor. With this option
on, the harness refuses (fails the turn for) any instance name the slug would
change. So lane instance
`miragen-engineer-1` is the durable actor `agent:claude-code/miragen-engineer-1`
in every session it runs, which is the name MiraRun's lane supervisor maps
instances by. The session key stays `claude-code:<session id>`.

**MiraDesign run token (engineer posture).** An agent MiraRun runs
authenticates to MiraDesign with an audience-bound run token
(`mirarun-run-token://miradesign`, at most 900 s), delivered in each turn's
`secret_env` as `MIRADESIGN_TOKEN`. The harness writes it to
`<claude_home>/run-tokens/<sha256 of the instance>.miradesign` (0600, in a
0700 directory, written atomically) when the turn starts, before it spawns or
reuses the instance's `claude` process, and removes the file when the turn
ends, whether it succeeded, failed or was cancelled. A turn without a token
has no file. Turns of one instance hold a per-instance slot from the write to
the removal, so a queued turn never overwrites or removes a running turn's
file. The process gets `MIRADESIGN_RUN_FILE` (the path, never the value) at
spawn. A missing or empty file falls through to the plugin's static token.
Files that a killed process left behind are removed when the harness starts.
A symlinked `run-tokens` directory is refused there and at every turn (the
turn fails with a harness error, and nothing is written through the link).

When the MiraDesign plugin reads the file (the plugin release that carries
ieepirzy/miradesign#156 under this variable name; until it ships, the file is
written and removed unused and the static token applies):
- **Hooks** read it on every hook call.
- **The MCP `headersHelper`** runs only when Claude Code connects the
  plugin's server: at process start, on a reconnect, and after a tool call
  answered 401 or 403 (code.claude.com/docs/en/mcp, "Use dynamic headers for
  custom authentication"). In between, the process keeps sending the headers
  it got. Checked on CLI 2.1.316: after the file changed, the next tool call
  still carried the old token, and a reconnect carried the new one. So the
  file is written before the process is spawned, and a reused process whose
  turn brings a different token (or none) first reconnects
  `plugin:miradesign:miradesign` (the SDK's `reconnect_mcp_server`), which
  re-runs the helper. A failed reconnect is logged, does not fail the turn,
  and is retried on the next turn.
- **The variable's name** must not look like a credential. Claude Code
  strips names containing `TOKEN`, `SECRET`, `PASSWORD`, `KEY` or `AUTH`
  (either case) from a plugin `headersHelper`'s environment ("Which
  variables a helper can read" on the same page). Checked on CLI 2.1.316:
  `MIRADESIGN_RUN_FILE` reaches the helper and `MIRADESIGN_TOKEN_FILE` does
  not. Hooks see both.

Limits:
- Nothing re-mints the token during a turn. A turn longer than the token's
  lifetime loses MiraDesign access for the rest of that turn.
- Work that runs after the turn ends, such as a background subagent, finds
  no file. Its hooks fall back to the static token. Its MCP calls keep the
  last turn's token until that token is refused, and then also fall back.
- The file is not a boundary against the agent: the session runs as the same
  uid and can read it. The token is the agent's own credential.
- The file is not a boundary between instances either. Every instance in
  the container runs as the same uid, so another instance's session can read
  a running turn's file.

The locked posture loads no plugins, so it neither writes the file nor sets
the variable.

**MiraRun execution refs (execution-refs/v1).** A launch
(`POST /runs`) or a turn (`POST /instances/{name}/turns`) may carry a
`mirarun` object: `run_id`, `agent_session_id`, `lane_id`, `lane_role`,
`lane_slot`. Only those keys are read, each a short id
(`[A-Za-z0-9][A-Za-z0-9._:-]{0,127}`). A malformed value never costs the
launch: that key is dropped (logged at warning, without the value) and the
rest are kept. Any other key is ignored, and requests without the object are
unchanged. The refs are stored in the run's
provenance (`provenance.mirarun`), and the agent process is started with
`MIRARUN_RUN_ID`, `MIRARUN_AGENT_SESSION_ID`, `MIRARUN_LANE_ID`,
`MIRARUN_LANE_ROLE` and `MIRARUN_LANE_SLOT` for the keys present. Tools inside
the agent, such as the MiraDesign plugin's hooks, read them, so the agent
never has to look its ids up.

- **All three CLI harnesses** (claude-code, in both postures, codex and
  grok-build) set them. A named instance keeps its refs in its state entry
  (`mirarun` in `miragen-instances.json`), so a process started after a
  restart or a crash gets them too. A one-off run's refs live only while its
  process starts.
- **A live process keeps the environment it started with.** Refs that change
  on a later turn are stored for the instance's next process; the running one
  is not restarted. Rotate the instance to apply them at once.
- **Only the harness sets them.** `MIRARUN_*` is a never-passthrough prefix,
  so a profile cannot forward a host value that would make one run look like
  another. They are pointers for analysis, not authentication: like
  `MIRADESIGN_AGENT`, they are reported by the agent's own environment.

**Instance names must be globally unique.** The actor key carries only the
instance name, not the profile or container. The same name in two profiles
or two containers is one MiraDesign actor. MiraRun names instances
`<lane_key>-<role>-<n>`, which is unique as long as lane keys are. The key is
deliberately not namespaced, because MiraRun's supervisor maps
`agent:claude-code/<instance>` back to the instance.

The variable is set by the harness, so `env_passthrough` refuses it and could
never override it. One-off runs (no instance) keep the plugin's default
per-session actor. `false` turns this off.

**ask_human.** With `ask_human:` set, the gateway serves an `ask_human`
runtime tool (`mcp__gw__ask_human`) with parameters `question`, `work_item`
(`12`, `#12` or `project#12`) and `subject`.

**It posts as the calling session.** It calls MiraDesign's MCP `post` tool,
stateless streamable HTTP at `<url>/mcp/`, with:
- `kind=question`, `to` from the profile, and `project`;
- `work_item` normalized to `project#n`, or a `subject` (the question's
  first line) for a new thread;
- `session=claude-code:<the instance's current Claude Code session id>`,
  which the harness knows from the live process or `miragen-instances.json`.

The same key goes in `X-Harness-Session`, which MiraDesign lets win over the
argument when it names a live session. The question is therefore the
session's own plugin actor's, and the answer comes back to that session as
`ANSWER … to your question`.

The bearer (`token_env` or `token_file`) is a MiraDesign MCP bearer, a
`MIRADESIGN_MCP_TOKENS` entry. miragen reads it and does not pass it to the
child, but the child can read it anyway (same uid: miragen's
`/proc/<pid>/environ`, or the file). An MCP bearer keeps MiraDesign's session-key
rules: the session decides the actor, not the token.

**Failures:**
- **No session yet:** if the instance has no session id, the call fails and
  tells the agent to use the plugin's `post` tool directly.
- **Refusals:** a `refused:` answer (an unknown recipient, no live session)
  is a tool error, and nothing was filed.
- **Waiting:** an `ok:` answer is returned as is. MiraDesign's own reply
  already says not to wait; the tool adds that if it is missing.

**Mentions.** Recipients come from the profile's `to`. MiraDesign refuses a
post whose body @mentions an unknown handle, and the tool's description tells
the model not to @mention anyone.

**Idempotency.** `post` takes no idempotency key. The tool dedupes locally on
(session key, sha256(question, work_item, subject)), keeping the last 256: the same question again in the same session
returns the first answer without posting. A new session (rotation, restart)
may ask it again. Remaining retry risk: if the reply to a successful post is
lost and the tool's process then restarts, the question is asked twice.

The retired executor tier had a different `ask_human` (`/mcp/ask-human`,
the intervention sentinel). That mount is gone.

**Isolation between instances: the container is the only boundary.** All
instances of a lane run as one uid in one container, so an instance can
reach everything the others have:
- **Other processes' environments.** It can read `/proc/<pid>/environ` of
  every other `claude` process and of miragen itself, including the
  subscription token, `GH_ENTERPRISE_TOKEN` and anything else in miragen's
  container environment.
- **Shared files it can rewrite.** These persist across spawns and reach
  the other instances: the exec wrapper, the gitconfig, the credential
  helper, `<CLAUDE_CONFIG_DIR>/settings.json`, and the shared bare clone's
  `config`, hooks and refs.
- **The broker credential.** `GH_ENTERPRISE_TOKEN` is in every child's
  environment, and `gh … --hostname <any>` sends it to any host it is
  pointed at. It is a broker credential, not a GitHub token, and the broker
  binds it to the lane, but anything holding it can use it from anywhere.

- **Settings that persist.** The agent can create, or `chmod` and rewrite,
  `<CLAUDE_CONFIG_DIR>/settings.json` (hooks, `env`, `apiKeyHelper`, a base
  URL, `disableAllHooks`). User settings are loaded, so that change takes
  effect at the next spawn of every instance in the container, including
  after restarts. The flag-level `disableAllHooks: false` is the only setting
  pinned against it.

The wrapper, gitconfig and helper (and `settings.json`, when present) are made
read-only after `prepare()` (`0o500`/`0o400`/`0o444`). That only guards
against accidental rewrites: the same uid can `chmod` them back.

*Deferred:*
- Run `claude` as a separate uid, with root-owned harness files and clones
  whose config the agent cannot write.
- Keep miragen's container environment free of anything a lane must not see:
  upstream MCP secrets, other lanes' credentials, the MiraDesign token if the
  agent should not hold it.
- A per-session broker credential wherever MiraRun does not mint one per turn
  (above), so a leaked one is scoped to one session.

### Swapping harnesses

Each harness keeps its own conversation state, so after a swap the next turn
continues a conversation that missed whatever the other harness served. Both
harnesses record which of them served each instance's last turn
(`<runs>/harness/served.json`, `miragen/harness/served.py`) and report
`fresh: true` from `GET /instances/{name}/session` when that was the other
one. A client adds its own recent transcript on `fresh`, exactly as after a
rotation. The Claude Code harness also continues the memory plane's session
numbering after the other harness (`seq`). Grok, on a swap back, keeps its
own `seq`.

**Verified live** (claude 2.1.284, claude-agent-sdk 0.2.161, subscription token, real gateway): a gateway tool call attributed to its instance through the env-expanded bearer; no built-ins reachable; a bogus `ANTHROPIC_API_KEY` in the parent did not reach the child; resume after a restart; streaming; ephemeral runs; rotate and forget; WebSearch + WebFetch; `MCP_TOOL_TIMEOUT` honoured through the wrapper (a 4 s limit timed out a 12 s tool); ~260 MB RSS per claude process.

## The Codex harness

`spec.model: codex:<model>` (e.g. `codex:gpt-6-sol`) runs base-tier turns on
the ChatGPT subscription through `codex app-server` (JSON-RPC over stdio,
`miragen/harness/codex.py`). There is one long-lived app-server per instance;
a thread per instance is the conversation, and it is resumed after restarts.
The binary is the one bundled with openai-codex (`CODEX_BIN` overrides it).

**The tool boundary is three layers**, because Codex has no switch that turns
off all built-in tools. Each layer was verified live against codex 0.159:

1. **Feature flags** (`FEATURES_OFF`) remove the shell (`shell_tool`,
   `unified_exec`), sub-agents, plugins, apps, memories, the browser and
   computer use, image tools and hooks. The model still sees some tool names,
   but none of them can reach a file or a process:
   - `exec` (code mode) stays on: gpt-6 models call every tool, including
     the dynamic ones, as JS inside it. With its host off, every tool call
     failed (observed live on `gpt-6-sol`).
   - `collaboration.*`: a spawned sub-agent gets the same restricted tools.
   - `apply_patch`: routed to approvals.
   - `web.run`.

   Code mode is a bare ECMAScript isolate: no `process`, `require`,
   `import`, `fetch` or sockets. Its nested calls go through layer 2 like
   any other.
2. **Deny by default.** The thread runs with sandbox `read-only`,
   `approvalPolicy: untrusted` and the `user` reviewer. Every file change,
   command, permission escalation and elicitation arrives at miragen as a
   server request and is declined; so is any request miragen doesn't know.
   This covers requests from inside code mode and from sub-agents too.
3. **Nothing worth taking.** The process gets an allowlisted environment:
   no `OPENAI_API_KEY`/`CODEX_API_KEY`, no upstream MCP secrets and no gateway
   credential. `auth.json` sits in `CODEX_HOME`, which no remaining tool can
   read. A login with `auth_mode` other than `chatgpt` is refused.

**The gateway's tools are dynamic tools, not MCP.** Codex defers MCP tools
behind a discovery step that the model often skips (observed: it answered
without ever finding the tool). Dynamic tools are declared on the thread, use
the experimental app-server API, and are always in context. Each call arrives
as `item/tool/call` and runs through `ToolGateway.call_tool`, which handles
approvals, run binding and call records. The list is re-declared on resume.
A 90-second call did not time out, so approval waits are not cut short by
Codex. Verified in the image through `POST /instances/{name}/turns` with an
upstream MCP tool and `approval_mode: queue`. Once approved, the action ran
once; when denied, it never ran.
A 16-minute approval wait was tested with gpt-6-sol. Code mode does not block on
a pending tool call: `exec` yields, and the model polls `wait`. There were 20 polls
in about 9 minutes, each a full-context model call, but only one approval request.
The run ended when OpenAI reported the model at capacity, not on a Codex timeout.
So a long approval costs quota on Codex, which blocking MCP calls on Grok and
Claude do not.
`approval_delivery: async` (README, "Async delivery") avoids this: the gated
call answers at once and runs when approved.

- **Tool-set changes.** Codex fixes a thread's dynamic tools at `thread/start`; `thread/resume` and `thread/fork` ignore new ones (observed). The instance state records the declared set.
  - **Same or fewer tools** (an upstream is down right now): the thread resumes with the declared set, and a missing tool fails at call time.
  - **A new tool name:** a new thread declares the union, and the old thread's model-visible history since its last compaction is carried in with `thread/inject_items`. That history is the compaction's replacement history, including its encrypted summary, followed by the user and assistant messages. Verified live: the new thread used the new tool and still knew facts from the old one. If the carry fails, the instance reports `fresh`.
- **Sessions.** `<MIRAGEN_CODEX_HOME>/miragen-instances.json` maps each instance to its thread. A resume that fails (the rollout is gone) starts a new thread and reports `fresh`. `rotate` starts a new thread; `forget` deletes the rollouts and the working directory.
- **Output.** A turn's reply is its `final_answer` messages; `commentary` is used only when there is no final answer. Notifications are filtered by thread, so sub-agent text never leaks into the reply.
- **Lifecycle.** This is the Grok harness's lifecycle (`grok_lifecycle.py`: the same policy, prompts, `Handoff` and ledger), with Codex primitives underneath:
  - **Policy and timing.** After each turn the policy decides, from `MIRAGEN_CODEX_COMPACT_AT_TOKENS`, `_ROTATE_AT_TOKENS`, `_ROTATE_AFTER_COMPACTIONS` or `_LIFECYCLE_POLICY=module:attr`, and `MIRAGEN_CODEX_LIFECYCLE=off` turns all of this off. Maintenance runs after the user's turn returns, and the next turn waits for it.
  - **compact:** first a memory-save turn, then a manual `thread/compact/start`. The memory plane gets `context.compacting`.
  - **rotate:** first a turn that saves memories and writes the handoff note (up to `MIRAGEN_CODEX_HANDOFF_MAX_CHARS`). Then a new thread with the same declared tools, and seq+1. The plane gets `context.closed`. The next turn carries the note inside `<handoff>` once, and `fresh` is true until then.
  - **`/clear`:** `POST /instances/{name}/rotate` is the same rotation. If it can't run (e.g. no login), the thread is dropped anyway.
  - **Ledger:** `<codex_home>/lifecycle/<instance>.jsonl`.
  - **Native safety net:** Codex's own compaction (`MIRAGEN_CODEX_AUTO_COMPACT_TOKENS`, i.e. `model_auto_compact_token_limit`) should sit above the policy's thresholds, because it compacts mid-turn with no memory save first. When it fires it arrives as a `contextCompaction` item and is counted as `trigger: codex`.
  - **Live (gpt-6-luna):** a compaction ran its memory-save turn and a real manual compaction. `/clear` wrote a handoff note, and the new thread answered from it.
- **Instructions.** `spec.instructions` (plus voice guidance and a short tool note) replaces Codex's own base instructions. Unlike tools, they are sent on every resume and take effect: a changed prompt applied to an existing thread (observed live).
- **Login.** Once per `CODEX_HOME`, on the subscription:
  `docker exec -it -e CODEX_HOME=/agent/codex-home <container> codex login --device-auth`.
- **Costs.** About 220 MB RSS per app-server. Models on the subscription (2026-09-29): `gpt-6-astra` (default), `gpt-6-sol`, `gpt-6-luna`, and older `gpt-5.x`.
