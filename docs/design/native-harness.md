# The native harness

Status: proposed (2026-12-26). This note is the design; the code follows in its
own pull requests. Part of #175 and #178, and a first step for #250.

## What it is

One more base-tier harness, next to PydanticAI, Grok Build, Claude Code and
Codex ([harnesses.md](harnesses.md)). MiraGen owns its loop. A profile chooses
it with `spec.model: native:<provider>:<model>`; nothing changes for a profile
that does not.

It is for our own long-running and domain agents, for models that have no
first-party harness, and as the reference where we control every step. It does
not replace Claude Code for development work.

Three ideas shape it.

**Decide little.** *Freehand* ([arXiv 2612.02442][freehand]) gives the model a
shell, its own memory and a meter, and leaves the rest to it. With frontier
models it beat each vendor's own harness in all 11 settings, by 5.1 points on
average at 45% lower cost per task. With lower-tier models on one benchmark the
result reversed: the vendor harnesses led by 5.1 to 6.7 points. Most of the
saving comes from the short prompt and the single tool: putting one vendor's
prompt and tools back raised cost by 52% and 67%. Letting the model edit its
context adds less (see [the view](#the-conversation-a-complete-log-and-an-editable-view)).
These are the authors' own numbers and nobody has repeated them yet.

**Make every part replaceable.** [Hermes Agent][hermes] (Nous Research, MIT)
hands each plugin one context object with `register_*` methods, and its rule is
that plugins never touch the core.

**Let people hook in.** [Claude Code's hooks][cchooks] show that a clear list
of events, and decisions as data, let anyone shape an agent with a script. Ours
add what those leave to the script: safe failure, a fixed order, and state.

They fit together. Every preset costs a strong model tokens and freedom, so the
default is thin. A weaker model or a special domain needs more, so more can be
plugged in. **A plugin that is not enabled costs no tokens and no bytes of
prompt.**

## The core

The core is the loop, the log, the limits and the plugin host. Everything else
is a plugin, also what we ship.

```
input.received
until the model replies without a tool call and turn.finishing agrees:
    stop at a hard limit: cancelled, budget, steps, time
    ask the model, with the current view of the conversation
    record the reply
    for each tool call, in order:
        tool.starting            hooks may deny it or change its arguments
        record that it is about to run
        run it through the tool gateway (approval, credentials, run record)
        tool.finished            hooks may change what the model sees of it
        record the result
    step.finished                hooks may add a note or stop the turn
    take over an edit of the view, if there is one
```

Calls run one after the other. There is no planner, no sub-agent and no
automatic summary.

## Plugins

A plugin can register six kinds of thing.

| Part | How many | Gets | Returns |
|---|---|---|---|
| `model` | exactly one | system text, messages, tools | text, calls, usage |
| `runner` | at most one | a command, a clean environment, where to write | exit code |
| `tool` | any | the call's arguments | the result |
| `prompt` | any | facts about the session | text for the system prompt, once per session |
| `view` | any | the entries of the conversation | an edited list of them |
| `hook` | any | its state and an event | its new state and an answer |

What we ship is built from the same six:

| Plugin | Parts | On by default | What it does |
|---|---|---|---|
| `pydantic-ai` | model | yes | any provider PydanticAI supports, or a compatible endpoint |
| `basics` | prompt | yes | a few sentences on how the loop works |
| `memory-packet` | hook | yes | MiraGen's per-run memory packet |
| `output-cap` | hook | yes | cuts long results in the middle, keeps the rest in a file |
| `meter` | hook | yes | one line on tokens, budget and time |
| `stall-guard` | hook | yes | warns, then stops, when nothing new comes in |
| `local-runner` | runner | with a shell | bash in the agent's container |
| `shell` | tool | with a shell | `shell(command, timeout_s)` |
| `trim` | view | yes | replaces old results when the context is nearly full |
| `transcript` | view, prompt | no, needs a shell | the model edits its own context |
| `command-hooks` | hook | no | hooks as scripts, without a package |
| `tasks` | tool, hook | no | a task list outside the conversation |
| `guided` | prompt | no | a short working method, for weaker models |

They register through the same call as a third-party plugin and import nothing
from the harness but its public module, `miragen.harness.native.api`. A test
checks both. If a built-in needs a private back door, the API is wrong.

### Writing one

```python
class Settings(BaseModel, extra="forbid"):
    samples: int = 20

def register(r):
    def measure(state, sample: str):
        """Measure one sample."""
        state = {"used": (state or {}).get("used", 0) + 1}
        return Answer(state=state, text=f"{sample}: 4.2")

    def budget(state, event):
        if (state or {}).get("used", 0) >= r.settings.samples:
            return Answer(deny="the sample budget is used up; report what you have")

    r.tool(measure, scope="session")
    r.hook("tool.starting", budget, match="measure", decides=True, scope="session")

plugin = Plugin(name="lab-bench", api=1, settings=Settings, register=register)
```

```toml
[project.entry-points."miragen.native"]
lab-bench = "miragen_lab_bench:plugin"
```

```yaml
spec:
  model: native:openai-chat:example-model
  instructions: …
  native:
    plugins:
      lab-bench: {samples: 12}    # on, with settings
      stall-guard: {steps: 40}    # a default, with other settings
      meter: false                # a default, switched off
```

### Trust

A plugin is code in the agent's process. Loading one is as serious as
installing a package, so it takes two separate acts: someone **installs** it in
the image, and the profile **names** it. A profile cannot download, install or
point at a package, and an installed plugin that no profile names is not
imported.

Everything is checked when the profile loads, and any problem refuses the
profile with the plugin's name in the message:

- not installed, or two packages that claim one name, or the name of a built-in;
- another plugin API version than this build supports;
- settings that do not fit its schema;
- something it needs is missing: a permission the profile does not give
  (`run_code`), or a part no enabled plugin provides (`shell` needs a `runner`);
- two plugins for a part that exists once, or two tools with one name;
- an unknown event, or an error or timeout while it registers.

Hermes warns and goes on in several of these cases. An unattended agent has
nobody to read the warning.

The daemon loads profiles for agents whose image it does not have. It checks
the built-ins and leaves other names to the agent, which refuses to start if
one is wrong.

The API has one number, `api = 1`. It changes only when a working plugin would
break; new optional fields and events do not change it. What we promise is
behaviour, so the test for it is a plugin written once and never edited, loaded
through real discovery (an idea from Hermes).

### When a plugin fails

A plugin that raises, does not answer in time or returns the wrong type never
takes the harness with it. What happens depends on what was lost:

| Part | Then |
|---|---|
| `model` | the turn fails: `model_error` |
| `runner` | the command failed; its processes are killed; the model is told |
| `tool` | a failed call, in the run record and to the model |
| `prompt` | the turn fails before the first request: an agent must not run with half its instructions |
| `view` | the previous view stays |
| `hook` | see the next section |

After a timeout the plugin is not called again in that turn. A plugin that
blocks a thread for ever keeps that thread: containment in one process ends
there. Running plugins in their own process is the answer to that, and it is
left to #250.

### Safety is not a plugin

These wrap the plugins and cannot be switched off or replaced:

- **the approval gate**, which comes after the hooks and judges the arguments
  as the hooks left them;
- **the shell rule**: only `posture: engineer` grants `run_code`, and only the
  core starts processes for a plugin and kills them;
- **the ceilings**: budget, steps, turn time, time per call, size of a result,
  of a saved output and of a state. A setting can be lower than its ceiling,
  not higher;
- **the log**: a plugin gets copies. It has no handle on the log.

So a plugin can stop a turn, refuse a call, shorten a result, or add a tool
that still needs approval. It cannot approve, extend or erase. This holds for a
plugin that uses the API. One that means harm is code in the process and could
do anything, which is why installing it is an operator's decision.

## Hooks with state

A hook is a function:

```
(state, event) → (new state, answer)
```

It keeps nothing itself. The core hands it its state, and writes the new state
and the answer as **one line in the log, before the answer takes effect**. So a
hook's memory survives a restart, travels with the session, can be replayed,
cannot race with another hook, and cannot be lost between deciding and saving.

### Events

The names extend the vocabulary MiraGen already uses for Claude Code, Codex and
Grok Build sessions ([external-sessions.md](external-sessions.md)): `-ing` is
before and can still change, `-ed` has happened.

| Event | When | A hook may | A deciding hook may also | Same moment in Claude Code |
|---|---|---|---|---|
| `input.received` | a message arrives | add a note before it | | `UserPromptSubmit` |
| `tool.starting` *new* | before a call | | deny it, change its arguments | `PreToolUse` |
| `tool.finished` | after a call | add a note | change what the model sees | `PostToolUse`, `PostToolUseFailure` |
| `step.finished` *new* | all calls of one reply are done | add a note | stop the turn | `PostToolBatch` |
| `turn.finishing` *new* | the model wants to end | | send it back to work, with a reason | `Stop` |
| `task.completing` *new* | a task is about to be marked done | | keep it open, with a reason | `TaskCompleted` |

Each has something that uses it now. The other names in the vocabulary (session
start and end, compaction, sub-agents) have no use here yet, so they are not
offered.

### Deciding and observing

A hook says at registration whether it decides.

- **An observing hook can never block.** If it fails, it is skipped and the log
  says so. If it returns a decision, that is a failure too.
- **A deciding hook fails closed.** If it crashes, times out or returns
  nonsense: the call does not run; the result is withheld from the model; the
  turn stops; the turn does not end as a success; the task stays open. A hook
  can choose `on_failure: open` where that is the smaller harm. The output cap
  does, because the core's own ceiling still holds.

By default a failing hook in Claude Code lets the action through unless
`onFailure: "block"` is set, and the hooks for one event run in parallel, each
keeping its state in files of its own (its documentation, 2026-12-26). A guard
that someone wrote should not stop guarding because it crashed, so our default
is the other way round.

**Order.** Hooks for one event run one after the other: by `order` (a number, 0
if not given), then built-ins first, then as the profile lists them. Each sees
what the one before it changed. The first refusal ends the row. `output-cap`
and `meter` have a high number and so run last: the cap saves a result as the
other hooks left it.

**State.** JSON, at most 32 KB, in one of three scopes: `turn` (empty at each
new message), `session`, or `instance` (survives a session rotation). A
plugin's hooks and tools that name the same scope share one state. It carries
the plugin's `state_version`; an older state goes through the plugin's
`migrate`, and a newer one refuses the turn. A state that contains one of the
run's secret values is a failed hook.

**Changing things without breaking the cache.** A hook may change a call's
arguments before it runs and a result before it is first seen, never anything
already sent. The model's own reply stays as it wrote it. When arguments were
changed, the result says so, and the log has both versions. The same input must
give the same bytes; the conformance tests run every hook twice.

**Removing something from a result.** When a hook changes a result, the core
keeps the original beside it, so the record stays complete. That is wrong for a
hook that removes a secret, so a deciding hook can add `discard: true`: then
the original is not stored anywhere, and the log says which hook removed
something and how long the original was. If a deciding hook fails, the original
is not stored either, because nobody knows what the hook would have removed.

A redacting hook that sets `discard` can promise that what it removes does not
reach the model, the provider, the log, the saved outputs or the run record.
It cannot promise more. The arguments of the call are logged as the model wrote
them, a hook that runs before it has seen the original, and the command itself
may have written the secret to a file.

**Sending back** has a limit: after five refusals in one turn, the turn ends as
`not_accepted`.

### A hook without a package

```yaml
native:
  plugins:
    command-hooks:
      hooks:
        - on: tool.starting
          match: shell
          run: [python3, hooks/no_force_push.py]
          decides: true
          scope: session
```

The script gets `{"api": 1, "state": …, "event": {…}}` on stdin and prints the
answer: `{"state": …, "deny": "…"}`. The fields are the same as in Python.
Printing nothing means nothing to say. A non-zero exit, other output or a
timeout is a failure, with the rules above.

A profile that names a command makes the container run it, so this plugin needs
`run_code`, like the shell. The files a hook names are read at load and
compared before each run: the agent has a shell in the same container, and a
guard it has edited is a failed hook, not a guard.

### The stall guard, the meter and the output cap are hooks

They are the test that the contract is strong enough, and they use nothing that
a script could not.

- **`output-cap`** (`tool.finished`): a result over 8,000 characters (about
  2,000 tokens) is cut in the middle, and the answer asks the core to keep the
  full text in a file that the result names. A cap of this size cut cost by 14%
  and 26% with two models and moved success by no detectable amount, even
  though there the cut text was lost ([arXiv 2612.05657][tax]). Without a shell
  the model cannot open the file, so the cap is 40,000 there.
- **`meter`** (`step.finished`): one line. `spent` counts what
  `limits.tokens_per_run` counts. The limit itself is in the core.
  ```
  [meter] step 12 | context 48.2k of 200k | spent 310k of 2.0M (+21k) | cached 88% | 6m of 60m
  ```
- **`stall-guard`** (`step.finished`): counts steps in a row that brought
  nothing new. A step is new if a result has lines this turn has not seen (at
  least 64 characters and 10% of the text), or if a call not tried before
  finished without output, as a write does. The thresholds are from
  [arXiv 2612.29384][livelock], whose guard stopped all 48 scripted loops and
  spared all 48 controls. The same paper shows the risk: in one setting its
  guard stopped all ten real runs, while six of ten separate unguarded runs of
  the same tasks succeeded. So ours warns at half the limit and then stops with
  `stalled`. The conversation is kept, and the next message continues it.

## Tasks

The useful half of a task list is not the list. It is that state survives when
the conversation is pruned, and that "done" can be checked.

**State.** A task has an id, a subject, a status (`open`, `doing`, `done`,
`dropped`), an owner, `blocked_by` and evidence. The list is the plugin's
`session` state. So it is in the log and not in the transcript the model edits;
it survives a restart; it moves with the instance; and people see it in the
instance's session info.

**One tool**, `tasks(changes)`, instead of four. It applies the changes
together or not at all, and returns the list. It refuses a dependency cycle, an
unknown id, and completing a task that is still blocked or has no evidence.

**`task.completing`** asks the deciding hooks before a task becomes `done`.
"Not done until the check passes" is one script that runs the tests.

**Off by default.** Claude Code now leaves its task tools out for newer models,
because they keep track of long work without a list and the definitions and
reminders take up context; it still gives them to every model in background and
cloud sessions ([its documentation][cctools], 2026-12-26). So this is a choice
per profile: on for weaker models, or where a person wants to watch.

It is local to one session. A shared board between agents is a job for the
system that coordinates them.

## Calling tools from a tool

A tool can call other enabled tools:

```python
async def survey(call: Call, samples: list[str]) -> str:
    results = await asyncio.gather(*(call.dispatch("measure", {"sample": s}) for s in samples))
```

An inner call takes the same path as one the model makes: hooks, gate, run
record, output cap, log. The log names its parent call. Nothing is approved
because its parent was. Cancelling the outer call cancels the inner ones, and
nothing can be dispatched after it has ended.

- An approval that a person gives while the call waits works: that inner call
  waits, the others go on.
- With `approval_delivery: async` the answer comes after the turn. An inner
  call cannot wait for that, so it is refused with a reason, and the model can
  make the call directly.
- A tool that was itself dispatched cannot dispatch. One level is enough and
  cannot run away.

This is the seam for a graph of tool calls that the model submits in one piece
and gets one filtered result for. The engine for that is a package of its own.
It becomes a tool plugin here, and other harnesses can reach it over MCP.

## The shell

With `spec.harness.posture: engineer` the model gets one tool, `shell`. In the
default `locked` posture it gets only what the profile grants. There are no
file, search or edit tools: a shell already does those, and unused tool
definitions are paid for on every call ([arXiv 2612.05657][tax]).

**Time belongs to the model, under a ceiling.** `timeout_s` defaults to 120 s
and may be raised for a long build. A fixed 30 s limit made one harness poll a
training job 334 times ([Freehand][freehand]). The core lowers the value to the
ceiling and to what is left of the turn, and says so.

**A command owns what it starts.** When it returns, times out or is cancelled,
its whole process tree is killed, also what detached itself. A server has to be
started and used within one command. This costs some freedom and buys a simple
promise: a stopped run has nothing left running.

## The conversation: a complete log and an editable view

This is where Freehand and MiraGen disagree. Freehand lets the model rewrite
the one transcript there is. MiraGen promises a record of what happened. We
keep two things.

**The log** is append-only, one JSON line per event: each message, reply,
intended call, result, hook answer, edit, failure and stop. Every line has a
number that never changes. A reply is stored as the provider returned it.

**The view** is a list of those numbers: what the next request contains. New
entries join it at the end.

The split is in the core from the start, because resuming, snapshots and `trim`
need it. Letting the *model* edit the view is a plugin, `transcript`, and off
by default. The evidence for it is thinner than for the rest: when *Freehand*
replaced it with a summary at 90% of the window, accuracy did not change on
either benchmark, and cost rose by 18% on one and by about 5% on the other,
where the difference was not significant ([section 5.2][freehand]). It pays on
very long runs. With `transcript` on, the view is also a file, one entry per
line, and the model may edit it with the shell:

| The model can | How |
|---|---|
| drop an entry | delete its line; a call goes together with its results |
| shorten a result or a reply | change `text` |
| leave itself a summary | add `{"role": "note", "text": "…"}` |
| get the original back | write `{"id": N}` |

A changed entry is a new line in the log that names the one it replaces, and
the new list of numbers is logged too. Every request can therefore be rebuilt
from the log, and an auditor sees both what happened and what the model was
looking at.

The core checks an edit as a whole, whoever made it. It must use known entries,
keep each call next to its results, and leave the user's words alone: they can
be dropped, not rewritten, and the current task cannot be dropped. A note is
sent as a note, so text from a web page cannot come back later as something the
user said. **An edit that fails is refused with the reason, and the previous
view stays.** If the provider refuses the first request after an edit, the edit
is undone and the model is told.

The log belongs to the same operating-system user as the shell, so a hostile
command could write to it. The harness notices a log that changed under it and
fails the turn. That is detection, not protection.

### Prompt caching

Providers bill a repeated prefix at a fraction of the price, as long as it is
byte for byte the same. In one production trace 59% of cache-write spend came
from prefixes that were still warm but were not read, and the harness had
broken many of them itself ([arXiv 2612.25352][frames]). So:

- The set of plugins, the system text and the tool list are fixed for a session
  and written to its log. They are reused as they are until the profile or an
  installed plugin changes; then the log says so, and the cache is rebuilt
  once. Tools are sorted by name. A tool server that is briefly away does not
  change the list.
- What changes (notes, the memory packet) goes at the end, and once sent it
  stays as it was.
- With no edit, each request is the previous one plus new entries. A test
  compares the bytes on the wire.
- An edit breaks the cache from the edited entry on. That is worth it when it
  removes a lot, and not one line at a time. The prompt of `transcript` says
  so, and the meter shows the cached share.

### After a crash, and on another machine

The next turn reads the log and goes on. A call that was about to run and has
no result is **never run again**. The model is told that the outcome is unknown
and should look before repeating it. For a tool that called others, it is told
which of those had finished.

Everything a session needs is in one directory, for #177: the log (which holds
all plugin and hook state), the view, the saved outputs and the workspace.
Files are named relative to it. Nothing lives only in the process between
turns. The harness never writes a secret of its own; settings hold the names of
environment variables.

**That does not make the directory free of secrets.** The log and the saved
outputs hold whatever a command printed or a tool returned, so a snapshot of a
session can carry a secret that way. Treat it like the workspace itself.

### As an instance snapshot

Side questions (#267), prefix exports (#273) and moving a session (#177) share
one type, the instance snapshot (proposed in #285): a conversation cut at a
complete step, as PydanticAI's stored messages. A native session gives one with
a pure function of its log: read the lines up to the cut, take the view as it
was there, write it as messages.

- **A message per entry.** A reply is the provider's own when the `pydantic-ai`
  plugin made it (that is how it is stored), else its text and calls. Results
  and notes become the parts of one request, with the system text as its
  `instructions`. Every message carries the time from the log and the id of its
  run, so no turn has to be guessed from times.
- **The same rule for a complete step**: every call has its result. Step 0 of a
  run is what its first request held; step *n* is what the request after *n*
  complete steps held. A call that a crash left open is not complete. It gets a
  result ("the outcome is not known") when the next message arrives, and from
  then on it is.
- **The view as it was, not as it is.** After an edit, the start of today's
  view is not what the model saw then. So the cut is made in the log and not in
  the finished list of messages, and the number of the step comes from the log
  too: counting it in the messages would miss steps that were edited out. A
  reader who wants what happened, and not what was sent, gets every original
  entry instead.
- **Runs that failed or were stopped are there**, unlike in PydanticAI's
  history, because the log keeps them.

A snapshot is for reading and for asking from. It does not hold the tool
definitions, the hook and task state or the saved outputs. So a side question
that wants the cached prefix takes the tools from the log's `setup` line, and
moving a session moves its directory, not a snapshot.

## How a turn ends

| Reason | When | Run record |
|---|---|---|
| answer | a reply without a tool call that no hook sends back | `succeeded` |
| `budget`, `max_steps`, `turn_timeout` | a hard limit | `failed`, with the reason as `exit_reason` |
| `stalled`, or a hook's own word | a hook's stop | the same |
| `not_accepted`, `hook_failed`, `plugin_failed`, `model_error`, `no_answer` | see above; empty replies in a row | the same |
| cancelled | run-cancel/v1 | `abandoned`, `cancelled` |

A stopped turn keeps its usage and tool calls in the run record, so what it
spent counts against the daily budget.

## Where safety lives

Outside the loop. A prompt rule is a request, not a limit.

- **The container is the boundary**, as for the other code-running posture.
  `posture: engineer` is the one switch for a shell and for command hooks. It
  is explicit, it is refused at profile load for `external` and `hybrid`
  agents, and it is the field control planes already use to place such agents.
- **Approvals fail closed.** The gate runs before the call. If it crashes,
  times out or answers nonsense, the call does not run and is recorded as
  failed. In a test of eight products, all four that run their hooks as a
  subprocess let the write through when the hook crashed, 60 times out of 60
  ([arXiv 2612.16477][gate]).
- **A gate only answers.** It writes no files and changes nothing: a guard that
  acts while it says "deny" is a hole of its own ([arXiv 2612.22175][guard]).
- **Commands get a clean environment**: a short allowlist plus the names in
  `env_passthrough`, which already refuses secrets. This stops accidents. It
  does not stop a hostile command, which runs as the same user as MiraGen and
  can read what MiraGen can read. Give such an agent only credentials it may
  hold.

## Any provider

An OpenAI- or Anthropic-compatible endpoint is a setting of the `pydantic-ai`
plugin:

```yaml
native:
  plugins:
    pydantic-ai:
      base_url: https://models.example.com/v1
      api_key_env: EXAMPLE_API_KEY      # the variable's name, never the key
```

The key named here is the only one sent there. Without `api_key_env` the
endpoint gets a placeholder, never the default provider's key.

**On the PydanticAI harness, today, without new code.** Its client libraries
read the endpoint from the environment. Set `OPENAI_BASE_URL` and
`OPENAI_API_KEY` for `spec.model: openai-chat:<model>`, or `ANTHROPIC_BASE_URL`
and `ANTHROPIC_API_KEY` for `anthropic:<model>`. This applies to the whole
container. Both were checked against a local test server on 2026-12-26: the
requests arrived at that address with that key and model name. No real
third-party endpoint has been tried.

The native harness is for `internal` agents only for now. The provider and host
allowlists for public-facing agents do not cover it, so load refuses the
combination.

## Adding domain capability without a fork

These are the supported places (#178). A gap here is a bug report.

| Need | Where |
|---|---|
| domain tools | an MCP server in `spec.capabilities`, `@register` tools named in `tools:`, or a plugin's `tool` |
| how to work in the domain | `spec.instructions`, or a plugin's `prompt` |
| facts for this run | the memory packet, or a hook on `input.received` |
| what stays in context | a plugin's `view` |
| when the work is done | a hook on `turn.finishing` or `task.completing` |
| a rule for actions | a deciding hook on `tool.starting`; a person's approval with `approval_required` |
| another model, or a provider PydanticAI lacks | `spec.model`; a plugin's `model` |
| what happened | the run record, its events, and the log |

Not supported: patching the loop, writing to the log, importing anything but
`miragen.harness.native.api`. The log carries a format version and may be read.

**Help for weaker models** is a choice of plugins, made per profile: `guided`,
`tasks`, an earlier `trim`, a lower `output-cap`, more tools. In one study compacting
earlier made runs 1.47 to 1.70 times as expensive and lowered success by 13% to
24%, though not every one of those differences was statistically detectable
([arXiv 2612.05657][tax]). So `trim` acts late, at 80% of the window, and calls
no model. Which models need what is a question for measurement, not for this
note.

## One model for two levels

#250 asks for pluggable *harnesses*. This is the same thing one level up, so
both share the `Plugin` declaration, entry points, settings check, API number,
trust rule and errors (`miragen/plugins.py`):

| | Harness (#250) | Part of the native harness (here) |
|---|---|---|
| entry-point group | `miragen.harnesses` | `miragen.native` |
| chosen by | `spec.model` prefix | `spec.native.plugins` |
| provides | how to build it, and how to delete an instance's files | the six parts above |

This work only makes the factory's harness table data, with `native` as its
first entry. Still open in #250: reading the `miragen.harnesses` group,
negotiating capabilities, moving the other four over, running plugins out of
process, and harnesses that are not a conversation.

## What we considered and left out

| | Why not now |
|---|---|
| a hook that approves | approval is the gate's, and a person's |
| hooks on the request to the model | they break the prompt cache unseen |
| hooks that call a URL or a model | a script can do both |
| replacing a built-in tool | switch it off and add your own under another name |
| a memory part | a hook on `input.received` and some tools are one; ours works that way |
| sub-agents | in one harness they multiplied cost by 3 and by 14 with no detectable gain ([arXiv 2612.05657][tax]); a separate job splits work |
| secret sources, approval screens, commands, stream observers | nothing here needs them. Hermes, with some 40 `register_*` methods, is also a product with a user interface |

Against #175's own list:

| #175 | Here |
|---|---|
| small, boring loop; provider-neutral model interface; tools, schemas, approvals, cancellation | kept, through the existing gateway |
| capability system | kept, as the plugins above; no resolver with degradation levels: a missing part refuses the profile |
| lifecycle hooks | kept, with state |
| event-native runtime, replayable | the log; no separate event bus |
| compaction boundary, context strategies | **changed**: the log is never compacted, and a strategy is a `view` plugin |
| checkpoints | **changed**: the log is the state. Resume reads it and repeats nothing |
| native file and git tools | **left out**: the shell has them |
| delegation, sub-agents | **left out**, see above |
| structured handoff | **left out**: the run record carries the outcome; session rotation is #272 |
| filesystem and network scopes | **left out of the loop**: the container's job |

Also not built: parallel calls by the model (a tool can dispatch in parallel),
token streaming (a stream delivers the answer in one piece), images in the
view, `spec.skills`, and a way to edit the view without a shell. The last one
is the likeliest next plugin.

## Order of work

By how good the evidence is and how much depends on it:

1. the core, the plugin host, hooks with state, and the built-ins `shell`,
   `output-cap`, `meter`, `stall-guard`, `trim` and `command-hooks`;
2. `tasks`;
3. an example plugin as a package of its own, and the conformance tests for
   plugin authors;
4. `transcript`, in its own pull request: the most code and the most risk for
   the smaller gain.

## How we will judge it

Fixed before any measurement:

- **Comparison.** The same model, tasks, budget and container, native against
  the harness that would otherwise run: PydanticAI for API models, the vendor's
  CLI where there is one. At least 30 tasks from our own work with a check that
  needs no human, three runs each.
- **Condition.** The lower bound of the 95% paired-bootstrap interval of the
  pass-rate difference (native minus baseline) is above −5 points. Otherwise
  cost is not compared.
- **Measure.** Cost per accepted task: everything spent, failed and stopped
  runs included, divided by accepted tasks. Native wins if the 95% interval of
  the ratio lies below 1.
- **By tier.** Frontier and lower-tier models are reported apart, each with and
  without `guided` and `tasks`. `transcript` is judged by itself, on long runs.
- **Also reported.** Stall stops, and how many of those tasks succeed when run
  again without the guard.

If native is not cheaper on a tier, that tier keeps its current harness, and
native stays what it is for: domain agents and models without a harness of
their own. No comparison has been run yet.

## Open questions

- Hiding the log from the shell needs a second user in the container, which is
  a change to the image. Is detection enough?
- Logs and full outputs are kept until the instance is deleted. How long should
  those of one-off runs live?

[freehand]: https://arxiv.org/abs/2612.02442
[hermes]: https://github.com/NousResearch/hermes-agent
[cchooks]: https://code.claude.com/docs/en/hooks
[cctools]: https://code.claude.com/docs/en/tools-reference
[tax]: https://arxiv.org/abs/2612.05657
[livelock]: https://arxiv.org/abs/2612.29384
[frames]: https://arxiv.org/abs/2612.25352
[gate]: https://arxiv.org/abs/2612.16477
[guard]: https://arxiv.org/abs/2612.22175
