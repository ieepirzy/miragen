# The native harness

Status: proposed (2026-12-27, after two rounds of review). This note is the
design; the code follows in its own pull requests. Part of #175 and #178, and a
first step for #250.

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
context adds less (see [the
view](#the-conversation-a-complete-log-and-an-editable-view)). These are the
authors' own numbers and nobody has repeated them yet.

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
take the session's lock; close what the last turn left open, and tell the hooks
input.received
until the model replies without a tool call and turn.finishing agrees:
    stop at a hard limit: cancelled, budget, steps, time
    ask the model, with the current view of the conversation
    record the reply
    for each tool call, in order:
        read its arguments the way the tool does; record that it was asked for
        tool.starting            hooks may change its arguments, or deny it
        the tool gateway         approval, credentials, run record
        record that it starts, and run it
        tool.finished            hooks may change what is seen of it
        record the result
    step.finished                hooks may add a note or stop the turn
    take over an edit of the view, if there is one
close what is still open; turn.finished
```

Calls run one after the other. There is no planner, no sub-agent and no
automatic summary.

## Plugins

A plugin can register five kinds of thing.

| Part | How many | Gets | Returns |
|---|---|---|---|
| `model` | exactly one | system text, messages, tools | text, calls, usage |
| `tool` | any | the call's arguments | the result |
| `prompt` | any | facts about the agent | text for the system prompt, made once when the profile loads |
| `view` | any | the entries of the conversation | an edited list of them |
| `hook` | any | its state and an event | its new state and an answer |

What we ship is built from the same five:

| Plugin | Parts | On by default | What it does |
|---|---|---|---|
| `pydantic-ai` | model | yes | any provider PydanticAI supports, or a compatible endpoint |
| `basics` | prompt | yes | a few sentences on how the loop works |
| `memory-packet` | hook | yes | MiraGen's per-run memory packet |
| `output-cap` | hook, order 100 | yes | cuts long results in the middle, keeps the rest in a file |
| `stall-guard` | hook, order 0 | yes | warns when nothing new comes in |
| `meter` | hook, order 100 | yes | one line on tokens, budget and time |
| `shell` | tool | with a shell | `shell(command, timeout_s)` |
| `trim` | view, order 0 | yes | replaces old results when the context is nearly full |
| `command-hooks` | hook | no | hooks as scripts, without a package |
| `tasks` | tool, hook | no | a task list outside the conversation |

Planned, each in a pull request of its own: `transcript` (the model edits its own
context, off by default) and `guided` (a short working method for weaker models).

They register through the same call as a third-party plugin and import nothing
from the harness but its public module, `miragen.harness.native.api`. A test
checks both. If a built-in needs a private back door, the API is wrong.

### The API

**The contract is one file**,
[`miragen/harness/native/api.py`](../../miragen/harness/native/api.py) (it comes
with the first code): every type, field and method a plugin can rely on, with
its rules. What is not there, a plugin cannot rely on. This is the overview.

**At load**, `register(r)` gets the plugin's own typed settings, some facts
about the agent, and `r.model`, `r.tool`, `r.prompt`, `r.view`, `r.hook`,
`r.event`, `r.on_close` and `r.run`.

**During a call**, a tool that asks for a `Call` gets its ids, the plugin's own
folder in the session, and

| | |
|---|---|
| `update` | change the plugin's state in one step |
| `dispatch`, `dispatches_left`, `time_left`, `tools` | call another enabled tool; see [below](#calling-tools-from-a-tool) |
| `ask` | ask the deciding hooks about an event of its own |
| `command` | run a command; needs the permission `run_code` |

**Events**, and what a hook may answer. Any kind of hook may answer with a new
`state`.

| Event | About | Any kind | `change` | `decide` |
|---|---|---|---|---|
| `input.received` | the message, and MiraGen's memory packet | `note` | | |
| `tool.starting` | the call, and the `defaults` of what it leaves out | | `args` | `deny` |
| `tool.finished` | the call, its outcome, text and structured content | `note` | `text`, `structured`, `keep`, `discard` | |
| `step.finished` | the calls of the step, context, tokens, time | `note` | | `stop` |
| `turn.finishing` | the answer the model wants to give | | | `deny` |
| `turn.finished` | how the turn ended | | | |
| `<plugin>.<name>` | what the plugin says | | | `deny` |

An `outcome` is `ok`, `failed`, `denied` (it never ran: a hook or the gate refused
it, a hook's change made its arguments unfit, or they [changed](#changing-and-removing) after
they had been judged), `cancelled` (called off before it ran) or `unknown` (called
off while it ran, or its result was lost on the way).

### Writing one

```python
class Settings(BaseModel, extra="forbid"):
    samples: int = 20

def register(r):
    async def measure(sample: str) -> str:
        """Measure one sample."""
        return f"{sample}: {await instrument.read(sample)}"

    def reserve(state, event):
        used = (state or {}).get("used", [])
        if len(used) >= r.settings.samples:
            return Answer(deny="the sample budget is used up; report what you have")
        return Answer(state={"used": [*used, event.call_id]})

    def give_back(state, event):
        if event.outcome in ("denied", "cancelled"):      # it never ran
            used = (state or {}).get("used", [])
            return Answer(state={"used": [c for c in used if c != event.call_id]})

    r.tool(measure)
    r.hook("tool.starting", reserve, kind="decide", match="measure", scope="session")
    r.hook("tool.finished", give_back, match="measure", scope="session")

plugin = Plugin(name="lab-bench", api=1, settings=Settings, register=register)
```

The place is taken before the call and not counted after it. So a hundred calls
at once get exactly as many samples as there are, and one that a person refuses
gives its place back. It keeps the ids of the calls and not their number, for a
[reason](#reserving).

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
      redact-ids: {order: 5}      # `order` moves all its hooks and views
      meter: false                # a default, switched off
```

### Trust

A plugin is code in the agent's process. Loading one is as serious as
installing a package, so it takes two separate acts: someone **installs** it in
the image, and the profile **names** it. A profile cannot download, install or
point at a package, and an installed plugin that no profile names is not
imported.

**What naming one allows.** You trust the package, and everything it depends on, as
much as MiraGen itself. Its code can read the provider's key and every other secret
in the agent's environment, the sessions of all instances and the credentials of a
turn. It can act without asking anyone, and it can change what a person is shown.
The rules in this note keep a plugin that makes mistakes in its place, not one that
means harm.

**What installing one allows.** MiraGen does not import it unless a profile names
it, but installing alone can already run code: a build script, or a `.pth` file,
which Python reads at every start. It can also replace files of other packages. So
the image should have no plugin that no profile needs.

Everything is checked when the profile loads, and any problem refuses the
profile with the plugin's name in the message:

- not installed, or two packages that claim one name, or the name of a built-in;
- another plugin API version than this build supports;
- settings that do not fit its schema;
- it needs a permission the profile does not give (`run_code`);
- two plugins for a part that exists once, or two tools with one name;
- a name that is not small letters, digits, `-` and `_`: it becomes part of paths;
- an event that neither the core nor an enabled plugin raises, or an answer
  its kind of hook cannot give;
- a hook on `tool.starting` or `turn.finishing` that does not say its kind: a guard
  whose author forgot `kind="decide"` would only watch;
- an error or a timeout while it registers.

Hermes warns and goes on in several of these cases. An unattended agent has
nobody to read the warning.

The daemon loads profiles for agents whose image it does not have. It checks
the built-ins and leaves other names to the agent, which refuses to start if
one is wrong.

**What is written down of a plugin**: its package with its version, and its settings
as the profile has them. One that the profile takes from the environment stays
`${LAB_API_KEY}` there, and the log names it as such. Its value is not recorded, nor
a hash of it: next to its salt, a weak secret could be guessed from that. So the log
cannot tell whether such a value has changed.

`register` can be called more than once in a process, for example when a profile is
only checked. Each time, the plugin's `on_close` functions are called when what it
registered is no longer needed, also when a later plugin fails to load.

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
| `tool` | a failed call, in the run record and to the model |
| `prompt` | the profile does not load: an agent must not run with half its instructions |
| `view` | the previous view stays |
| `hook` | see [the next section](#hooks-with-state) |

**A hook or view that did not answer in time is not called again in that turn,
and counts as failed every time.** So a guard that hangs once blocks, and does
not disappear. The other hooks of its plugin go on. A *tool* or *command* that
reaches its own time limit is an ordinary result, and the next call is made as
usual.

**Of what a plugin raises, only the type and the line it came from are written
down**, never the text: a hook that is to remove a secret may fail over just that
secret, and quote it. Three kinds are for saying something, and their text stays:
`PluginError` while the plugin loads, `ModelError` of the model part, and what a
tool raises, which is the call's result and goes through the hooks like any
other.

**`SystemExit`, a panic in a compiled library and a cancellation nobody asked for are
failures like any other.** A tool that wraps a command-line parser calls `sys.exit()`
when the model gives it a wrong argument, and that must not end the process with
every other instance in it.

**Nothing a plugin provides holds a turn against its time limit or a person who stops
it.** Each of its functions runs apart from the turn: an async one in a task of its
own, a plain one in a thread of its own, which is none of a pool that others need.
When its time is over it is told to stop. A plain function cannot be told, and an
async one can catch the cancellation and go on. So:

- a tool has 5 seconds to end. Then it is **left behind**: the turn goes on to its own
  end, the call's outcome is `unknown`, and the log and the run record say that it may
  still be running.
  These seconds are not cut short by a second stop, because in them the tool can
  still say how it ended. The model and the hooks read the same when it did not;
- a hook, a view and the model part are left at once: nothing they could still say is
  used;
- an answer that comes after the time is up counts as none.

What was left behind has no way back into the session: the turn it belonged to is
over, so it cannot change a state or call a tool. But it is still there, and may do
what it does outside. That is what containment in one process can give. Running
plugins in their own process is the answer to the rest, and it is left to #250.

**The profile's own tools are not a plugin's.** They run in the tool gateway, as under
every harness of MiraGen. One that catches the stop and returns cannot make the turn
go on. One that catches it and never ends does hold the turn, and so does an approval
handler that does that.

**One thing no limit can stop is an async function that blocks**, with `time.sleep` or a
long calculation. It holds up every other instance in the process, and also whoever
wants to stop it. Such work belongs in a plain function, or in `asyncio.to_thread`.

### Limits

| | Default | At most |
|---|---|---|
| a turn | 600 s, or `spec.harness.turn_timeout_s` | |
| a hook, from when it runs | 5 s | 30 s; 600 s for `turn.finishing` and a plugin's own events, where a hook may run the tests |
| a view | 5 s | 5 s |
| importing and registering a plugin | 10 s each | |
| a command | 120 s | the `timeout_max_s` of `shell` (3,600 s), and what is left of the turn |
| any other tool | what is left of the turn | |
| ending, for a tool that is told to stop | 5 s, then it is [left behind](#when-a-plugin-fails) | |
| all hooks after a turn has ended | 15 s together | |
| a result, for the model | 8,000 or 40,000 characters (`output-cap`) | 100,000 |
| a result, for the tool that dispatched it | | 1,000,000 characters |
| dispatched calls | | 200 in a step, 8 at once |
| notes that come together / a state / a saved text | | 20,000 characters / 32 KB / 8 MB |
| calls in one reply | 64; the others are answered "not run" | `MIRAGEN_NATIVE_MAX_CALLS_PER_REPLY` |
| the log of a session | 64 MB; then turns end as `log_full` until it is rotated | `MIRAGEN_NATIVE_LOG_MAX_BYTES` |
| the saved texts of a session | 256 MB; then they are cut and say so | `MIRAGEN_NATIVE_FILES_MAX_BYTES` |
| the arguments of a call | | 100 levels of nesting; deeper ones are no usable JSON |

**Waiting for a person does not count** against the turn, up to
`approval_timeout_s` for each approval, and up to an hour for all of them
(`MIRAGEN_NATIVE_MAX_APPROVAL_WAIT_S`). What is longer counts again, so neither an
approval handler that hangs nor a reply with hundreds of gated calls can hold a
turn for ever.

**A budget needs a model part that says what it spent.** With `tokens_per_run` or
`tokens_per_day` set, a reply without usage ends the turn as `no_usage`.

### Safety is not a plugin

These wrap the plugins and cannot be switched off or replaced:

- **the approval gate**, which comes after the hooks and judges the arguments
  as the hooks left them;
- **the shell rule**: only `posture: engineer` grants `run_code`, and only the
  core starts processes for a plugin and kills them;
- **the ceilings** in the table above, the budget and the steps. A setting can
  be lower than its ceiling, not higher;
- **the log**: a plugin gets copies. It has no handle on the log.

So a plugin can stop a turn, refuse a call, shorten a result or add a tool. It
cannot approve, extend or erase. This holds for a plugin that uses the API. One
that means harm is code in the process and could do anything, which is why
installing it is an operator's decision.

**A plugin's tool needs approval only if a rule matches its name.** A profile
that gates `send_email` does not gate the `mail_send` of a plugin added later.
So load reports every plugin tool that none of the profile's approval rules
matches.

## Hooks with state

A hook is a function:

```
(state, event) → (new state, answer)
```

It keeps nothing itself. The core hands it its state, and writes the new state
and the answer as **one line in the log, before the answer takes effect**. So a
hook's memory survives a restart, travels with the session, and cannot be lost
between deciding and saving.

### Events

The names extend the vocabulary MiraGen already uses for Claude Code, Codex and
Grok Build sessions ([external-sessions.md](external-sessions.md)): `-ing` is
before and can still change, `-ed` has happened.

| Event | When | Same moment in Claude Code | Used by |
|---|---|---|---|
| `input.received` | a message arrives | `UserPromptSubmit` | `memory-packet` |
| `tool.starting` *new* | before a call | `PreToolUse` | rules people write |
| `tool.finished` | a call that reached `tool.starting` has ended, whatever way | `PostToolUse`, `PostToolUseFailure` | `output-cap` |
| `step.finished` *new* | all calls of one reply are done | `PostToolBatch` | `stall-guard`, `meter` |
| `turn.finishing` *new* | the model wants to end | `Stop` | rules people write |
| `turn.finished` | the turn has ended, whatever way | `Stop`, `StopFailure` | a memory backend that saves |
| `<plugin>.<name>` | a plugin asks | `TaskCompleted` | `tasks.completing` |

What we ship uses `tool.starting` and `turn.finishing` only through
`command-hooks`. They are here because a rule for actions and a check at the
end are what people write hooks for. The other names in the vocabulary (session
start and end, compaction, sub-agents) have no use yet, so they are not offered.

### Three kinds

A hook says at registration what it does, and the kinds run in this order:

1. **`change`** hooks alter a call's arguments or a result.
2. **`decide`** hooks allow or refuse. They see what the first kind left, so
   nothing changes behind a guard's back. The first refusal ends the row.
3. **`observe`** hooks keep state and add notes.

- **An observing hook can never block.** If it fails, it is skipped and the log
  says so. If it returns more than its kind may, that is a failure too.
- **The other two fail closed.** If one crashes, times out or returns nonsense:
  the call does not run; the result is withheld from the model; the turn stops;
  the turn does not end as a success; the plugin's own event is refused. A hook
  can choose `on_failure: open` where that is the smaller harm. The output cap
  does, because the core's own ceiling still holds.

By default a failing hook in Claude Code lets the action through unless
`onFailure: "block"` is set, and the hooks for one event run in parallel, each
keeping its state in files of its own (its documentation, 2026-12-26). A guard
that someone wrote should not stop guarding because it crashed, so our default
is the other way round.

**Order** within a kind is a number, 0 if not given, and the profile can set
it. Equal numbers go by the plugin's name. The order in which a profile lists
its plugins means nothing: stores and hashes of profiles do not keep it.
`output-cap` and `meter` have 100 and so run late: the cap saves a result as
the other hooks left it.

### State

**Scopes.** `turn` is empty at each new message and lives in memory. `session`
lasts as long as the conversation and is in the log. `instance`, for what should
survive a session rotation, is a reserved name: no plugin needs it yet.

**One at a time.** Each state has a lock of its own, held while one hook has the
state or one `update` changes it, never while a tool runs or a person is asked.
So a slow hook holds up only the calls that need its answer. A tool does not
return state, because by then others may have changed it: it calls `update`,
which applies a function to the state as it is now. A plugin has one state for
each scope, which its hooks and tools share, and can have more by name.

**Limits.** JSON, at most 32 KB, written only when it changed. A plugin that
has to remember more keeps files in its `dir`. A state that contains one of the
run's secret values is a failed hook.

**Versions.** A state carries the plugin's `state_version`. One of another version
is not guessed at: if the plugin only observes, it starts empty and the log says
so; if it decides or changes things, the turn is refused. An operator then has
two ways out: install the other version again, or rotate the session, which starts
a new conversation with empty states and keeps the old log. Because the number is
in the log, a way to carry old states over can be added when a plugin needs one.

**Never run twice.** An answer is stored once and never computed again. A hook
may therefore ask a service or run the tests: the next request holds the stored
answer, not a new one, so the prompt cache holds. Reading a log back runs no
hook.

### Reserving

`tool.starting` is the place to take something that is limited, and
`tool.finished` the place to give it back. [The example](#writing-one) does
this. The core promises:

- **`tool.finished` is sent at least once, to every hook that matches, for every
  call that got as far as `tool.starting`**: also when a hook or a person refuses
  the call, when it or the turn is called off, and after a crash.
- A hook that crashed or did not answer hears it once more when the next turn
  begins. So does one that had no time left after a turn was stopped.
- A hook can hear the end of a call whose start it never saw, because another
  hook refused it first, and it can hear an end twice. **So keep call ids, never
  a counter.** An id is used once in a session, also with a provider that numbers
  its calls anew in every reply.
- An event that comes late carries the `run_id` of its call, not of the turn
  that sends it. A reservation needs `session` scope to be there still.

`turn.finished` is promised in the same way. For a turn whose process died, the
next turn sends it, with the reason `interrupted`.

### Changing and removing

A hook may change a call's arguments before it runs and a result before it is
first seen, never anything already sent. The model's own reply stays as it wrote
it. When arguments were changed, the result says so, and the log has both
versions.

**One form of the arguments.** A model may write a list as a string, and the tool
gets the list. A guard that sees the string would let through what it refuses in
the list. So the core reads the arguments first, exactly as the tool will. The
hooks, the approval gate, the log and the tool all get that form, and it is read
once more after each hook that has changed it, before the next one is asked. What
does not fit is refused before anybody is asked. An argument the model left out is
not in it, so a rule can tell "left out" from "given". What the tool will use for it
is in the event's `defaults`, so a guard on `delete(path, recursive=True)` sees that
`recursive` is on, and so does the person who approves. **What was judged is what the
tool gets**: a default such as a new id or the time is made once, when the call is
read, and not again when a person approves it an hour later. **So a
default that is made anew for each call, a generated password for example, is shown,
logged and given to the hooks like any other**; give it the type `SecretStr` to have
it masked. A tool with a default that cannot be shown, such as bytes that are not
text or an iterator, is refused when the agent starts.

**The tool gets a copy of the data that was judged**: of lists, deques, dicts, sets,
plain and named tuples, models and dataclasses, with their attributes, so that nobody
can change them while a person thinks. All else, such as a device that a validator
found by its name, is the same object. **A tool that is to change something shared
must look it up itself.** If it changes what a default or a validator gave it, only
its copy changes, and the call still reports success.

**What was shown is worked out once more right before the tool starts.** If it is not
the same, the call does not run: something the tool shares has changed since then. Its
outcome is `denied`, the text names the arguments, and the run record has it as
`not_run` with the reason. Nothing else gets a turn on the event loop between this and
the tool's start. It covers what was shown and no more: an object with no form in JSON
is shown as its type only, and a private attribute not at all. And it does not see what
changes while the tool runs, which a plain function of a plugin does in a thread,
beside everything else.

**A value that is worked out anew each time somebody looks at it**, such as a computed
field that reads the clock, cannot be held to what a person saw. If two looks at once
differ, the call is refused before any hook or person is asked, and a tool with such a
default when the agent starts. **One that changes more slowly is found only by the last
look, after a person has said yes**: a time in whole seconds nearly always, today's date
at midnight. So make such a value once, with a `default_factory` or as a
`cached_property`.

For a tool of an MCP server the core cannot do any of this: only the server knows how
it reads what it is sent.

**Structured content goes the same way as text.** A tool can give both, and a hook
that cleans only the text would leave a secret in the other. So the event
carries both, and structured content is dropped unless every `change` hook that
is asked about the call gives it back. Only a tool that
[dispatched the call](#calling-tools-from-a-tool) ever gets it, so for a call of
the model itself the field is empty.

When a hook changes a result, the core keeps the original beside it, so the
record stays complete. That is wrong for a hook that removes a secret, so a
`change` hook can add `discard: true`: then the original is not stored anywhere,
and the log says which hook removed something and how long the original was. If
a `change` hook fails, the original is not stored either, because nobody knows
what the hook would have removed.

A redacting hook that sets `discard` can promise that what it removes does not
reach the model, the provider, the log, the saved outputs, the run record or a
tool that dispatched the call. What a hook before it answered is in the log only
as a length, for the same reason. If it fails, its error does not repeat what it
was working on ([above](#when-a-plugin-fails)). It cannot promise more. The arguments of the call
are logged as the model wrote them, a hook that runs before it has seen the
original, and the command itself may have written the secret to a file.

### Notes

A note is text a plugin adds to the conversation. Chat interfaces have no role
for it, so it travels as part of the tool result before it, or, where there is
none, as a user message. It is wrapped, and `basics` tells the model what the
wrapper means:

```
<miragen-note from="stall-guard">
Nothing new in 6 steps. Try something else, or say what is missing and stop.
</miragen-note>
```

The core writes the wrapper with the plugin's real name, and defuses the same
mark in notes, in tool results, in the user's messages and in what a server says of
its tools, so none of them can fake or close one. That is a
label, not a wall: a model can still believe what a note says. A hook that puts
the output of a test or a page into a note lifts it to a place the model trusts
more, and should quote as little as it can.

### Sending back

Eight refusals in a row by `turn.finishing` end the turn as `not_accepted`; a
tool call in between starts the count again. That is Claude Code's rule for the
same event. The refused answer is kept as the turn's last text.

### A hook without a package

```yaml
native:
  plugins:
    command-hooks:
      hooks:
        - on: tool.starting
          match: shell
          run: [python3, -I, hooks/no_force_push.py]
          kind: decide
          scope: session
```

The script gets `{"api": 1, "state": …, "event": {…}}` on stdin and prints the
answer: `{"state": …, "deny": "…"}`. The fields are the same as in Python. Each
hook has a state of its own. Two that name the same `state:` share one, which a
pair that reserves and gives back needs. Printing nothing means nothing to say.
A non-zero exit, other output or a timeout is a failure, with the rules above.

A profile that names a command makes the container run it, so this plugin needs
`run_code`, like the shell.

**Guarding the guard is best effort.** The agent has a shell in the same
container, as the same user. The files a hook names are read at load and
compared before each run, and one that was edited is a failed hook. A Python
script must be run with `-I`, or load refuses it: otherwise a `json.py` that the
agent drops beside it changes what the script does. A guard that has to hold
against a hostile command belongs outside the container.

### The stall guard, the meter and the output cap are hooks

They are the test that the contract is strong enough, and they use nothing that
a script could not.

- **`output-cap`** (`tool.finished`, change): a result over 8,000 characters
  (about 2,000 tokens) is cut in the middle, and the answer asks the core to
  keep the full text in a file that the result names. A cap of this size cut
  cost by 14% and 26% with two models and moved success by no detectable
  amount, even though there the cut text was lost ([arXiv 2612.05657][tax]).
  Without a shell the model cannot open the file, so the cap is 40,000 there.
  It is not asked about dispatched calls: the tool that asked needs all of it.
- **`meter`** (`step.finished`, observe): one line. `spent` counts what
  `limits.tokens_per_run` counts (`budget_tokens`). The limit itself is in the
  core.
  ```
  step 12 | context 48.2k of 200k | spent 310k of 2.0M (+21k) | cached 88% | 6m of 60m
  ```
- **`stall-guard`** (`step.finished`, observe): counts steps in a row that
  brought nothing new, and leaves a note after 6. **It only warns.** A call that
  was not tried before in this turn is new, whatever it prints; so is a repeated
  one whose result has lines this turn has not seen (at least 64 characters and
  10% of the text). It remembers the last 1,000 lines and calls as short hashes.

  The idea and the two thresholds are from [arXiv 2612.29384][livelock], where
  the guard stops the run. The paper also shows the risk. In one setting it
  stopped all ten real runs, while six of ten separate unguarded runs of the
  same tasks succeeded. Our own first rule, which did not look at the call,
  would have stopped 20 measurements in a row at the twelfth. Budget, steps and
  time are hard limits in the core. A guard that stops comes when we have
  measured one.

## Tasks

The useful half of a task list is not the list. It is that state survives when
the conversation is pruned, and that "done" can be checked.

**State.** A task has an id, a subject, a status (`open`, `doing`, `done`,
`dropped`), an owner, `blocked_by` and evidence. The list is the plugin's
`session` state. So it is in the log and not in the transcript the model edits;
it survives a restart; and it moves with the session. People see it in the
instance's session info, which shows the session state of every plugin.

**One tool**, `tasks(changes)`, instead of four. It applies the changes
together or not at all, and returns the list. It refuses a dependency cycle, an
unknown id, and completing a task that is still blocked or has no evidence.

**`tasks.completing`** is the plugin's own event: it asks the deciding hooks
before a task becomes `done`. "Not done until the check passes" is one script
that runs the tests.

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
    return summary([r.structured or r.text for r in results if r.ok])
```

**An inner call is gated like any other**: hooks, approval, run record, log. The
log names its parent call. Nothing is approved because its parent was. **A call
that needs a person's approval does not run**: it comes back as `not_run`, with
"needs approval, call it directly". The model can then make it itself, and a
person sees one call with its reason, not a row of them out of a graph.

**Its result is for the tool, not for the model.** `dispatch` returns a `Result`
with a `status` (`ok`, `failed`, or `not_run` with the reason), the full `text`,
and `structured` when the tool gave structured content. There is no output cap,
no time stamp and no note in it, so JSON stays JSON. Beyond 1,000,000 characters
the text is cut, and `cut` says so. The log keeps a long inner result as a file.
Notes that hooks add to inner calls go to the model, after the result of the
outer call. Whatever is wrong with a call (no such tool, arguments that do not
fit, one call too many) is a result and not an exception.

**Limits.** 200 inner calls in a step, 8 at once. A tool that was itself
dispatched cannot dispatch. `dispatches_left` and `time_left` tell an engine when
to return what it has. An inner call can be called off alone, for a node with a
time limit of its own: its hooks hear `unknown` if it had started, else
`cancelled`, before the tool that dispatched it goes on. Calling off the outer
call ends the inner ones, and nothing can be dispatched after it has ended.

**Which tools only read.** An engine wants to know what it may run side by side.
A tool can say at registration that it changes nothing; the default is that it
may. That is a claim. The profile overrules it (`read_only_tools`, a glob to true
or false, and false wins), and what an MCP server says about its own tools does
not count until the profile repeats it. The flag comes with the schemas in
`call.tools()`. It never decides whether a call is allowed.

This is the seam for a graph of tool calls that the model submits in one piece
and gets one filtered result for. `call.tools()` gives the engine the schemas to
check a graph against before it starts. The engine itself is a package of its
own (#291). It becomes a tool plugin here, and other harnesses can reach it over
MCP.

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
everything it started is killed. A small launcher stays alive as its parent and
adopts what detaches itself, so a new session or an empty environment does not
hide a process from it. (Linux only.) A server has to be started and used within
one command; there is no background work in this version.

**Another place to run commands**, such as a remote sandbox, is a tool of a
plugin: switch `shell` off and enable that one. How `shell` starts a command is
a seam inside the harness, and becomes public with the second runner.

## The conversation: a complete log and an editable view

This is where Freehand and MiraGen disagree. Freehand lets the model rewrite
the one transcript there is. MiraGen promises a record of what happened. We
keep two things.

**The log** is append-only, one JSON line per event: each message, reply, call,
result, hook answer, edit, failure and stop. Every line has a number that never
changes. A reply is stored twice: as plain text and calls, which any model can
continue from, and as the provider returned it with the name of the plugin that
can read that, so that the same provider gets its own words back.

**The view** is a list of those numbers: what the next request contains. New
entries join it at the end.

The split is in the core from the start, because resuming, snapshots and `trim`
need it. Letting the *model* edit the view is a [planned plugin](#plugins),
`transcript`, off by default. The evidence for it is thinner than for the rest:
when *Freehand* replaced it with a summary at 90% of the window, accuracy did
not change on either benchmark, and cost rose by 18% on one and by about 5% on
the other, where the difference was not significant ([section 5.2][freehand]).
It pays on very long runs.

A `view` plugin can drop an entry, shorten a result or a reply, add a note, and
bring the original back.

A changed entry is a new line in the log that names the one it replaces, and
the new list of numbers is logged too. Every request can therefore be rebuilt
from the log, and an auditor sees both what happened and what the model was
looking at. A changed reply is sent without the provider's own form of it: that
still says what the edit took out. Signed reasoning goes with it.

The core checks an edit as a whole, whoever made it. It must use known entries,
keep each call next to its results, and leave a person's words alone, the user's and
an approver's: they can be dropped, not rewritten, and the current task cannot be
dropped. A summary is
sent [as a note](#notes), so it is labelled as one and not as the user's words.
**An edit that fails is refused with the reason, and the previous view stays.**
If the provider refuses the first request after an edit, the edit is undone and
the model is told.

### Prompt caching

Providers bill a repeated prefix at a fraction of the price, as long as it is
byte for byte the same. In one production trace 59% of cache-write spend came
from prefixes that were still warm but were not read, and the harness had
broken many of them itself ([arXiv 2612.25352][frames]). So:

- The set of plugins, the system text and the tool list are fixed for a turn
  and written to the log. At the start of the next turn they are compared: only
  if the profile, a plugin or a tool server's answer is different does the log
  say so, and the cache is rebuilt once. Tools are sorted by name. The tools of
  a server that does not answer stay as they were, for the same credential.
- What changes (notes, the memory packet) goes at the end, and once sent it
  stays as it was. For the memory packet this is an exception to its rule of
  being there for one run only: taking it out again would break the prefix at
  every message. Old packets stay until the view is trimmed.
- With no edit, each request is the previous one plus new entries. A test
  compares the bytes on the wire.
- An edit breaks the cache from the edited entry on. That is worth it when it
  removes a lot, and not one line at a time. The meter shows the cached share.

### When the context is full

`trim` replaces old results at 80% of the window. It can still be too late: a
profile can switch it off, one message can be larger than what is left, and
another model can have a smaller window. When the provider says that a request
is too long, the core asks the views once more with `must_fit` set and tries
again. If that does not help, the turn ends as `context_full`. The ways out are
a session rotation, which starts a new conversation and keeps the old log, or a
larger window.

### Stops and crashes

A provider needs a result for every call, and a hook that reserved something
needs to hear how it ended. So the log has a line at each stage of a call:

| Line | Written |
|---|---|
| `asked` | before any hook sees it; with the arguments as the tool will read them |
| `started` | after the gate said yes, right before it runs; with the arguments as they are then. Synced to disk |
| `left` | when it did not end after it was told to; the turn goes on without it |
| `ended` | with its outcome, before the `tool.finished` hooks |
| a hook's answer, or its failure | after each hook that said something |
| the result | after them |

Whenever a turn ends, and again when the next one starts, the core closes what
is open. It runs nothing again:

| The log has | The model reads | `outcome` |
|---|---|---|
| no line for the call | not run: the turn ended first | (no event) |
| `asked` | not run: it was called off before it was allowed | `cancelled` |
| `started` | it was running; whether it took effect is not known. Look before repeating it. For a tool that dispatched others: how each of those ended | `unknown` |
| `ended` | how it ended, and that its result is lost | the same again, for the hooks without a line of their own for this call |

Then it tells the hooks what they have missed ([the promise](#reserving)). A rotation
does the same before it starts the new log: a reservation in a conversation that
nobody goes on with would never be given back. It takes 15 seconds at most, and a log
that cannot be read or worked on is rotated without it. **Hooks that hang can use
those seconds up, and one that comes after them is then never told.** So a hook that
gives something back should come early: `order` in the profile says when. A message
that comes meanwhile waits, and is the first of the new session.

**Once a call has started, no outcome says that it did not run**, whatever goes wrong
after it. If its result is lost on the way, also between an MCP server and the
gateway, its outcome is `unknown`, and a hook does not give a reservation back. When
the gateway knows that an MCP server never had the call, because it could not be
reached or refused the sign-in, the model reads that it was not run. The outcome is
`failed` then, and the reservation stays too.

A process that dies while it writes can leave half a line at the end. That line
is dropped: nothing it says has taken effect. A line that cannot be written, on a
full disk for example, is taken back at once. The turn ends as `log_unwritable`,
and the next one works again when there is room. Other lines are written but not
synced one by one, so a power failure can cost the last few. A killed process
loses none.

### One writer at a time

A session directory must have one owner, also during a rolling restart and
after a move (#177).

- **A lock.** The file `lock` in the directory is locked (`flock`) for the whole
  of a turn, a rotation or an export. A second process gets "in use" and
  changes nothing. This works between processes on one machine; a network file
  system may not support it.
- **An owner line.** A process gets a start number from a counter in the runs
  folder when it starts. The first time it works on a session it writes
  `{"k": "owner", "generation": N + 1, "start": <its number>}`. A process whose
  number is lower than the owner's refuses the turn (`taken_over`), **also when it
  has never touched the session before**. So the process that started last wins,
  and an old one that is still finishing its work never takes a session back. A
  rotation carries both numbers on.
- **A closing line**, `closed`, is reserved for moving a session (#177). Nothing
  writes it yet; a process that finds one refuses turns and rotations.

**When the log was changed by something else**, the turn ends as `log_changed`,
and the session refuses turns from then on, also after a restart: a file
`log-0001.changed` beside it says so. A rotation is the way out; it keeps the old
log for a look. The harness compares the file's size and place at each line and
its hash between turns, as long as it runs. That finds accidents.

**A log that was emptied or deleted was changed too**: a guard that counts for the
session would start at zero, and nobody would be told. Only when the whole directory
is gone has somebody deleted the session, and the next message starts a new one; a
turn that is running then ends as `log_changed` with the next line it writes. All
this holds as long as the process runs: after a restart, an empty log cannot be told
from a session whose first process died before it wrote a line. **It does not
protect against a hostile command**: that runs as the same user, and could
rewrite the log, hook state included, and make the process restart. The answer
to that is a second user in the container. For this version, finding accidents is
enough.

### On another machine

Everything a session needs is in one directory: the log (which holds the view
and all session state), the plugins' folders, the saved outputs and the
workspace. Files are named relative to it. Nothing lives only in the process
between turns. The harness never writes a secret of its own: a plugin's settings
are logged as the profile has them, so a `${LAB_API_KEY}` in one stays a name.

**That does not make the directory free of secrets.** The log and the saved
outputs hold whatever a command printed or a tool returned, so a snapshot of a
session can carry a secret that way. Treat it like the workspace itself.

**What a move needs** (#293) is there or planned:

| It asks a harness for | Here |
|---|---|
| the name of its format | the log's format number |
| its own files | the session's directory; `work/` and `home/` are the agent's and follow the rules for those |
| problems to solve before a move | a log marked as changed, or of another format; a state newer than its plugin, or a plugin that is missing (the log names plugins and versions); a call without a result |
| `close` and `reopen` | with #177. The line `closed` is reserved |

Every new profile field is under `spec`, which that design compares as a whole.
The generation here counts owners on one machine and is not its epoch.

### As an instance snapshot

Side questions (#267), prefix exports (#273) and moving a session (#177) share
one type, the instance snapshot (#285): a conversation cut at a complete step. A
native session gives one with a pure function of its log. One rule belongs here:
**the cut is made in the log**, because after an edit the start of today's view
is not what the model saw then. Read the lines up to the cut, take the view as it
was there, and write it as messages, each with MiraGen's own id of its run.

### How long it is kept

A session's directory goes with its instance. What a one-off run leaves (its log
and saved outputs) goes with its run record: the next one-off run deletes what
belongs to no record any more. If #289 is merged first, its retention setting
takes the place of this rule.

## How a turn ends

The run record has a few words that all harnesses share. The session's log
has the exact one, and the error message on the run record starts with it.

| Reason in the log | When | Run record |
|---|---|---|
| `answer` | a complete reply without a tool call that no hook sends back | `succeeded` |
| `budget`, `max_steps` | a hard limit | `failed`, `usage_limit` |
| `turn_timeout` | the turn took too long | `failed`, `timeout` |
| a hook's own word | a hook's stop | `failed`, `error` |
| `not_accepted`, `hook_failed`, `plugin_failed` | see above | the same |
| `refused` | the provider or the model declined to answer | the same |
| `cut_off`, `no_answer` | the reply hit the output limit, or was empty, three times in a row | the same |
| `context_full`, `model_error` | the provider did not take the request, or failed | the same |
| `in_use`, `taken_over`, `closed`, `log_changed` | see [one writer](#one-writer-at-a-time) | the same |
| `log_format`, `log_unwritable`, `log_full` | another version of MiraGen wrote the log; the disk is full; the log has reached its [limit](#limits) | the same |
| `no_tools` | the profile has tools, and none of them is there; the model is not asked, and the message is not in the log | the same |
| `no_usage` | there is a budget, and the model part does not say what it spent | the same |
| `cancelled` | run-cancel/v1 | `abandoned`, `cancelled` |

A hook that stops a turn gives a word of its own, like `out_of_samples`. The words
of the harness are reserved: a hook that says `budget` has failed, so nobody
reading the log takes its decision for the harness's.

**A turn starts only when the agent has its tools.** A model without them answers all
the same, and that would pass for a success. The servers are asked at the same time,
and each has 10 seconds to list its tools, an `optional` one 5. When there are none,
the servers that failed are asked once more.

**When only some are missing, the turn runs, and says so**: a note tells the model
which servers it is without, so that it does not report "nothing new in your mail";
and the run's `tools.listed` event names them, beside the tools the turn has. In its
`preflight.completed` event ([Preflight](harnesses.md#preflight)) each is a failed check,
with `started: true`. A server
that does not answer keeps the tools it showed before, and its calls fail and say why.
But only those that it showed the same credential: a turn with fewer rights is not
shown what another one may do. They are kept in memory, so not over a restart, and not
once the server has answered 401 or 403.

**An answer stays an answer.** Once it is accepted, a cancellation comes too late:
the turn ends as a success, and the hooks hear so.

**A cut-off or refused reply is never a success**, although it has no tool call
either. The model part has to say why a reply ended. A call that was being
written when the reply was cut off is not run.

**Who tries again.** The provider's client library repeats a failed connection,
a 429 or a 5xx twice, within seconds. If the model part then raises
`Unavailable`, the core waits 2, 8, 30 and 60 seconds between further tries,
inside the turn's time. After that the turn ends as `model_error`, and the next
message continues the conversation.

A stopped turn hands its usage, tool calls and last text back with the error, and
they are on the record of the failed run. So a run that was stopped for `budget`
counts against `tokens_per_day` with what it spent. A request whose model the model
part does not name is weighed as the profile's.

Every call that has an `asked` line is on the run record exactly once, wherever the
turn is cut off: the gateway records the calls it knows the end of, and the core
adds the others.

## Where safety lives

Outside the loop. A prompt rule is a request, not a limit.

- **The container is the boundary**, as for the other code-running posture.
  `posture: engineer` is the one switch for a shell and for command hooks. It is
  explicit, and it is refused at profile load for `external` and `hybrid` agents.
- **An approval rule needs someone to answer it.** Today `approval_mode`
  defaults to `open`: with no webhook and no handler, a call that matches a rule
  runs. The native harness refuses such a profile at load. Write `strict` or
  `queue`, or name a webhook.
- **The gate fails closed.** It runs before the call. If it crashes, times out
  or answers nonsense, the call does not run, and the session's log says so. In
  a test of eight products, all four that run their hooks as a subprocess let
  the write through when the hook crashed, 60 times out of 60
  ([arXiv 2612.16477][gate]).
- **A gate only answers.** It writes no files and changes nothing: a guard that
  acts while it says "deny" is a hole of its own ([arXiv 2612.22175][guard]).
- **A refusal is on the record.** A call that a hook denied never reaches the
  gateway, so the core puts it on the run record itself, as `not_run`.
- **It has no web tools of its own.** An agent reaches the web through a server or a
  plugin that its profile names. An agent whose profile names `WebSearch` or
  `WebFetch` does not start.
- **Commands get a clean environment**: a short allowlist plus the names in
  `env_passthrough`. That field refuses names that look like a secret
  (`…_TOKEN`), and cannot know the others: `DATABASE_URL` passes. This stops
  accidents. It does not stop a hostile command, which runs as the same user as
  MiraGen and can read what MiraGen can read. Give such an agent only
  credentials it may hold.

## In the profile

```yaml
spec:
  model: native:<provider>:<model>
  max_steps: 200
  harness: {posture: engineer, env_passthrough: [CI], turn_timeout_s: 3600}
  native:
    plugins: {}
    read_only_tools: {"crm_get_*": true}
    context_window_tokens: 200000
    effort: high
```

- **A new contract level.** `native:` or `spec.native` implies the next free
  profile contract, so that a daemon does not start such a profile on an image
  that cannot run it.
- **Keys.** The credential plan reads `native:<provider>:<model>` as
  `<provider>:<model>`, so the agent gets the same key. With a `base_url` it gets
  only the key that the plugin's settings name.
- **`spec.harness`.** Only the three fields shown apply. The others configure
  Claude Code, and a native profile that sets one does not load.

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
| when the work is done | a hook on `turn.finishing` or `tasks.completing` |
| a rule for actions | a deciding hook on `tool.starting`; a person's approval with `approval_required` |
| another model, or a provider PydanticAI lacks | `spec.model`; a plugin's `model` |
| what happened | the run record, its events, and the log |

Not supported: patching the loop, writing to the log, importing anything but
`miragen.harness.native.api`. The log carries a format version and may be read.

**Help for weaker models** is a choice of plugins, made per profile: `tasks`,
`guided` when it is there, an earlier `trim`, a lower `output-cap`, more tools.
In one study compacting earlier made runs 1.47 to 1.70 times as expensive and
lowered success by 13% to 24%, though not every one of those differences was
statistically detectable ([arXiv 2612.05657][tax]). So `trim` acts late, at 80%
of the window, and calls no model. Which models need what is a question for
measurement, not for this note.

## One model for two levels

#250 asks for pluggable *harnesses*. This is the same thing one level up, so
both share the `Plugin` declaration, entry points, settings check, API number,
trust rule and errors (`miragen/plugins.py`):

| | Harness (#250) | Part of the native harness (here) |
|---|---|---|
| entry-point group | `miragen.harnesses` | `miragen.native` |
| chosen by | `spec.model` prefix | `spec.native.plugins` |
| provides | how to build it, and how to delete an instance's files | the five parts above |

This work only makes the factory's harness table data, with `native` as its
first entry. Still open in #250: reading the `miragen.harnesses` group,
negotiating capabilities, moving the other four over, running plugins out of
process, and harnesses that are not a conversation.

## What we considered and left out

| | Why not now |
|---|---|
| a hook that approves | approval is the gate's, and a person's |
| hooks on the request to the model | they break the prompt cache unseen |
| hooks as a URL or a prompt | a hook can call a URL itself. A call to a model that counts against the budget is missing; it comes with the first plugin that needs one |
| background commands | a command ends with its call. Work that outlives a turn needs rules for its end and its cost first |
| a person's approval inside a dispatched call | the model makes the call itself; see [above](#calling-tools-from-a-tool) |
| a stall guard that stops | it would have stopped healthy work; see [above](#the-stall-guard-the-meter-and-the-output-cap-are-hooks) |
| a public `runner` part | there is one runner |
| state that survives a rotation | the name `instance` is reserved |
| replacing a built-in tool | switch it off and add your own under another name |
| a memory part | hooks on `input.received` and `turn.finished`, some tools and `on_close` are one |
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

1. a whole turn without a shell, in four pull requests: the plugin host with
   `basics` and `memory-packet`, and the profile; the core, the log and hooks
   with state; the model plugin `pydantic-ai`; and tools that call tools;
2. commands (`run_code`, `Call.command`, `r.run`) and the built-ins `shell`,
   `output-cap`, `meter`, `stall-guard`, `trim` and `command-hooks`;
3. `tasks`;
4. an example plugin as a package of its own, and the conformance tests for
   plugin authors;
5. `transcript` and `guided`. The first is the most code and the most risk for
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
- **Also reported.** Stall warnings, and what became of the runs that got one.

If native is not cheaper on a tier, that tier keeps its current harness, and
native stays what it is for: domain agents and models without a harness of
their own. No comparison has been run yet.

[freehand]: https://arxiv.org/abs/2612.02442
[hermes]: https://github.com/NousResearch/hermes-agent
[cchooks]: https://code.claude.com/docs/en/hooks
[cctools]: https://code.claude.com/docs/en/tools-reference
[tax]: https://arxiv.org/abs/2612.05657
[livelock]: https://arxiv.org/abs/2612.29384
[frames]: https://arxiv.org/abs/2612.25352
[gate]: https://arxiv.org/abs/2612.16477
[guard]: https://arxiv.org/abs/2612.22175
