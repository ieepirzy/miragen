# Run activity: live events, action classes and phases

**Status:** proposed (2026-12-16). Not built.
**Scope:** miragen — the run event writers (`miragen/events.py`, `miragen/app.py`,
`miragen/harness/gateway.py`), the event envelope, and a shared classifier module.
**Consumer:** a local console: its own process beside `miragend`, loopback
only, that shows what agents are doing (location not decided). Anything else
that reads `GET /runs/{id}/events` gets the same data.

## 1. Goal

Show what an agent is doing *while it does it*, as classified steps grouped
into phases, the same for every harness:

- **live:** a step appears when it happens, not when the turn ends;
- **classified:** each step carries an action class (Read, Shell, Edit, Test, …);
- **phased:** steps group into phases (Explore, Change, Verify, Blocked, …);
- **no model:** deterministic rules only, the same answer every time, offline,
  no cost per event (decided 2026-12-16; see §7).

## 2. What exists today

Facts read from the code at `18c178d`:

- **One event stream per run.** `<run_id>.events.jsonl` under the run store
  root, append-only, with a flat envelope: `seq` (per-run monotonic, 1-based),
  `schema` (`miragen/run-event/v1`), `ts`, `type` (`miragen/events.py`).
  `GET /runs/{id}/events?after=N` reads it by cursor.
- **Every harness writes its events after the turn.** `app.py` calls
  `_write_model_run_events` once the turn has finished, and
  `write_model_turn_events` writes `item.completed` per tool call (from the
  run's `tool_calls`), one `agent_message` item, then `turn.completed` or
  `turn.failed`. This holds for Claude Code, Codex and Grok as much as for
  PydanticAI. The live writer belonged to the executor tier, which is
  retired; comments that still say "the executor tier appends live" describe
  code that no longer runs. **Nothing writes events during a turn today.**
- **Harness tool calls already pass one point during the turn.** Claude
  Code, Codex and Grok get their tools only from the miragen tool gateway
  (`harness/gateway.py`), which records each call in the turn's `TurnLog`
  (`_record`) as it completes. Claude Code's built-ins are removed
  (`tools=[]`) except `WebSearch`/`WebFetch` when a profile enables them
  (`NATIVE_CAPABILITIES` in `harness/claude_code.py`); those two do not pass
  the gateway.
- **PydanticAI tools run in-process**, and the approval gate already hooks
  their calls through pydantic-ai `Hooks` (`build_approval_hooks` in
  `miragen/approval.py`).
- **External sessions** (Claude Code, Codex, Grok started outside miragen)
  report lifecycle events to `miragend` through hooks. The daemon reads no
  transcripts (`docs/external-sessions.md`, "What is deliberately not there yet").
- **Miragen's own Claude Code agents have no plan or todo tool**, because the
  built-ins are removed. A phase cannot be read from a harness plan for them.

## 3. Live events during the turn

### 3.1 Gateway harnesses (Claude Code, Codex, Grok)

The gateway's `_record` also appends the call to the run's event stream as
it happens:

```json
{"type": "item.completed", "item": {"id": "c3", "type": "tool_call",
  "name": "mcp__miragen__shell", "args": "{…}", "status": "completed"},
  "class": "test"}
```

**Call ids.** `_record` gives each call an id, unique within the turn (a
per-`TurnLog` counter is enough), and stores it on the `ToolCallRecord` as
well as on the event. Name and args cannot identify a call: an agent can make
the same call twice, and args are cut to `_ARGS_MAX`. The same id pairs
`item.started` with `item.completed` if §8 Q1 is taken up.

**The end-of-turn write.** It writes, per tool call, only the records whose id
was *not* streamed, then the `agent_message` item and `turn.completed` /
`turn.failed`. The decision is per call, not per turn: the writer keeps the
set of ids it has appended, and an append that raised leaves its id out of
the set. So:

- no live writer (an older image): no ids streamed, every call is written
  post-hoc, as today;
- the live writer fails partway: the calls streamed before the failure are
  not written again, and the rest are written at the end;
- the writer streamed everything: only the message and the turn event remain.

The gateway stops recording for a turn once the end-of-turn write starts, so
no call can land between the two.

**One writer per turn.** `EventWriter` scans the file for the last `seq` when
it opens. Two writers open on the same file at once would both number from
the same point and produce duplicate `seq` values. The turn therefore opens
one `EventWriter`, the gateway and the end-of-turn write both use it, and it
closes when the turn ends. `append_event` (which opens its own writer) stays
for writes outside a turn.

**Finding the writer.** The gateway is one process serving every instance
and every concurrent run of a profile, so the writer must never live at
gateway scope. It hangs off the turn's `TurnLog`, which the gateway already
resolves per call from the `(run_id, instance)` context (`_CURRENT`) set when
the turn starts, and which carries `run_id`. A call made outside any turn
(the read-only watch path sets the context to `(None, None)`) has no
`TurnLog` and writes no event. Two runs at once therefore write to two
files through two writers, each with its own `seq`.

**Not covered:** native `WebSearch`/`WebFetch` under Claude Code. Those still
appear only in the post-hoc write unless the harness's message stream exposes
them during the turn (open question, §8).

### 3.2 PydanticAI

A pydantic-ai `Hooks` capability (`tool_execute`), installed for every
PydanticAI run, writes the same events through the turn's writer when each
tool call completes, with the same call ids. It is separate from the
approval hooks: `build_approval_hooks` returns nothing when a profile has
no `approval_required`, which is most profiles. It wraps outside the
approval gate, so it also sees denied calls and the approval events of §3.3.
Agent text arrives at the end, as today.

### 3.3 Approval events

Nothing in the event stream says a turn is waiting on an approval today, so
the `ask` class and the `blocked` phase (§4, §5) would have nothing to read.
Wherever the approval gate runs for a turn (for gateway harnesses and in the
PydanticAI hook), it writes two events through the turn's writer:

```json
{"type": "approval.requested", "approval_id": "…", "item_id": "c4",
  "tool": "mcp__github__merge_pr", "class": "ask"}
{"type": "approval.decided", "approval_id": "…", "decision": "approved"}
```

`decision` is `approved`, `denied` or `timed_out`. Under `strict`, the
decision follows at once. A request decided by the async delivery path after
the turn has ended writes `approval.decided` with `append_event` under the
asking turn's run id, as §3.1 allows for writes outside a turn. The events
carry no `tool_args`: those can hold secrets, and the console reads them
from `/approvals` when it needs them.


## 4. Action classes (rules)

### 4.1 On the event

Every `item.*` event gains one flat key, `class`. It is additive in the same
way `seq` and `schema` were: the schema name stays `miragen/run-event/v1`,
and readers that do not know the key ignore it. The classifier's rules
version goes with it as `class_v`, so a reader can recompute an old event's
class from `name` and `args` when the rules have moved on. The file stays
append-only; nothing is rewritten.

### 4.2 Vocabulary

| `class` | From |
|---|---|
| `read` | file reads (`Read`, `read_file`, `cat`/`head`/`sed -n` in a shell call) |
| `search` | `rg`, `grep`, `find`, `Glob`, `Grep`, `web_search`, `WebSearch` |
| `edit` | `Edit`, `Write`, `apply_patch`, `write_file`, `edit_file` |
| `test` | a shell call whose command starts with a known test runner (`pytest`, `npm test`, `go test`, `cargo test`, …) |
| `shell` | any other shell call |
| `coordinate` | MiraDesign, GitHub and other coordination MCP tools (`miradesign.*`, `gh pr …`) |
| `ask` | `approval.requested` (§3.3) |
| `message` | `agent_message` items |
| `prompt` | the user's or trigger's prompt |
| `turn_end` | `turn.completed`, `turn.failed` |
| `tool` | everything else (the fallback; never an error) |

Gateway names arrive namespaced (`mcp__<server>__<tool>`); the classifier
strips the prefix first. An unknown tool is `tool`, never a failure: a
classifier bug must not cost an event.

### 4.3 One module, two callers

`miragen/activity.py` (name open): a pure, table-driven
`classify(name, args) -> str`, with tests per rule. miragen calls it at write
time. The console imports the same function for external-session transcripts
(§6), so both paths classify alike.

## 5. Phases (rules, computed by the reader)

Phases are **not stored**. They are derived from the classified stream when
it is read, so a rules change applies to old runs too and the event log keeps
only facts. `phases(events) -> list[Phase]` lives in the same module.

| Phase | Evidence |
|---|---|
| `explore` | `read`, `search` |
| `change` | `edit` |
| `verify` | `test` |
| `coordinate` | `coordinate` |
| `blocked` | `ask`, until the matching `approval.decided` (or `intervention.answered` / `intervention.superseded`) |
| `done` | `turn_end` |

**Sticky.** A phase holds until the evidence clearly says otherwise. One
`read` in the middle of a run of edits stays in `change`; it takes two
consecutive steps of another phase's evidence to switch (`blocked` and `done`
switch at once). `shell`, `tool`, `message` and `prompt` carry no phase
evidence and join the current phase.

**The switch takes its first step along.** When the second consecutive step
confirms a switch, the first one moves out of the phase it ended and into the
new one. Otherwise the edit that starts a change would be drawn under
`explore`, and the first test run under `change`. A phase left with no steps
by this is dropped.

**The first evidence sets the first phase at once.** Steps with no evidence
before it (an opening shell command, a message) wait and then join that
phase, so a run never opens with an unnamed group.

**An answer resumes.** The answer that ends `blocked` closes it, and the
phase before it (the last one that is neither `blocked` nor `done`) carries
on: the steps after an approval belong to the work it unblocked, not to a
new phase. If the first step after the answer already argues for another
phase, it counts as the first step of a possible switch, as above.

A wrong phase costs little (it only changes how the steps are grouped
on screen), so the rules stay simple. The last three rules came from the
first console (#263) showing real-shaped runs: an edit left under `explore`,
and the steps after an approval pulled into `done`. The rules are in
`miragen/activity.py` with their tests, and can be tuned further the same way.

### 5.1 Self-reported phase (optional, later)

An agent knows its own intent better than any rule. A runtime-library tool
(`miragen/runtime_tools/`, next to `schedule_wakeup`), say
`report_phase(phase, note)`, would write `{"type": "phase.reported", …}` into
the stream. The reader shows it marked as self-reported and lets it override
the inferred phase while it is recent. An agent is the least trusted process
in the system, so this is display only and nothing acts on it. The tool
rejects a `phase` outside the vocabulary above and caps `note` (500
characters). Mirroring it into a MiraDesign work item's thread is out of
scope here.

### 5.2 Showing agent-written text

The console shows text an agent controls: `report_phase` notes, tool-call
`args`, agent messages, and transcripts from §6. It shows them on the same
loopback page as the Approve/Deny buttons and the token that its mutating
routes need. All of that text is rendered as escaped text, never as HTML or
Markdown that can carry markup or links that act, and is cut to a fixed
length with the full value behind an explicit expand. Otherwise a
prompt-injected agent could put script on the console's origin and approve
its own pending call. The same holds for `class` and `phase` values read
from an event: the reader maps unknown values to `tool` and to no phase, and
never uses them as markup or CSS class names unchecked.


## 6. External sessions

The console tails each harness's own transcript file and maps it to the same
event shape, then runs the same classifier and phase rules. This lives in the
console, not `miragend`, so the daemon stays as it is. One parser per harness
format. The formats are not specified here and need reading per harness and
version before building. For phases, an external session's plan or todo
entries in its transcript are a self-report like §5.1, where the harness
writes them.

Raw transcripts never leave the machine. If anything goes upward, it is the
derived classes and phases.

## 7. Not doing

- **No model calls** (decided 2026-12-16): no prose summaries of runs, no
  model-based classification or phase labelling. If that is wanted later, it
  is a separate optional worker (the `miragen memory-worker` pattern) that
  writes derived annotations to its own file, never into `events.jsonl`, and
  never runs inside `miragend`.
- **No server-side classification.** Classification runs where the events
  are written (miragen) or read (the console), so it works without a server
  connection.

## 8. Open questions

1. Emit `item.started` as well as `item.completed`, so a five-minute test run
   shows as running rather than appearing only when it ends? It doubles the
   event count for tool calls; readers would pair the two by an item id.
2. Can Claude Code's native `WebSearch`/`WebFetch` be seen during the turn
   from the harness's message stream, or do they stay post-hoc?
3. Should mirarun's projector read `class`, or keep its own classification?
   The spoke relays events unchanged, so the key reaches it either way.
4. ~~Where does the console's code live?~~ Settled by #263: in this repo,
   `miragen/console/` (the process) and `console/` (the UI), with
   `miragen/activity.py` beside them.

## 9. Slices

Each is an app-code PR; none needs deploy config.

1. `activity.py` with `classify` and its tests; `class` + `class_v` on the
   post-hoc events. Useful on its own: the console can group steps today.
   `activity.py` and `classify` landed in #263; writing `class` + `class_v`
   on events is what is left.
2. Live writes from the gateway: call ids, one writer per turn hung off the
   `TurnLog`, and the end-of-turn write skipping streamed ids.
3. The PydanticAI hook.
4. `approval.requested` / `approval.decided` (§3.3); `ask` and `blocked`
   depend on it.
5. `phases()` and its tests. Done in #263, together with reader-side
   classification: the console classifies events as it reads them, so it
   works before slice 1 adds `class` to written events.
6. `report_phase` in the runtime tool library (optional).
