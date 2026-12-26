# Running a graph of tool calls

Status: proposed. The engine is `packages/graph-exec` (#291).

## What it is

An agent usually spends a whole model request on each tool call, also when it
already knows the next three: search, read what was found, look at the log. Each
request sends the whole conversation again, and each result stays in it.

Here the model sends the calls together, with what depends on what. The engine
runs them and returns one short text. There is one engine and two front ends:

- **a plugin for the [native harness](native-harness.md)**, where every tool of
  the profile can be a node;
- **an MCP server** for harnesses that cannot do this themselves (Claude Code,
  Codex, Grok Build). It has its own small set of read-only tools.

## A graph, not a script

The other way to do this is to let the model write a program that calls tools.
It is the better known one, and it works: MiniMax Code reports 23% fewer tokens
and 28% fewer requests on 150 coding tasks, with the score unchanged within the
error of the measurement ([arXiv 2612.13801][minimax]). It can also be safe: there,
every call from a script passes the same validation, hooks and approvals as a
call by the model.

| | Declared graph | Script |
|---|---|---|
| Known before it starts | every call, its order, the largest number of calls | nothing |
| A mistake in it | is found before anything has run | is found half way, after some calls |
| What a person or a rule sees | the plan | code |
| To run it, one needs | a scheduler | a sandbox with limits on time, memory and output |
| Loops, conditions, arithmetic | only what is built in | everything |
| Writing it | a format the model must be told | a language it knows |

We take the graph for the first four rows. The agents that need this most have
no shell and no sandbox, and an unattended agent should not find out in the
middle that its plan was wrong. An agent that has a shell already has scripts.

The last two rows are real costs. LLMCompiler, a well-known declared format, did
badly when others tried it with their models: 357 of 384 runs failed, 342 of
them because the model did not keep to the format ([arXiv 2612.04925][shadow]).
From that follows:

- **The format is small**: nine fields for a node, two of them required, no
  expressions. A value from another node is `{{id}}` or `{{id.path[0]}}`. (`$1`
  and `${id}` already mean something in a shell command.)
- **All mistakes come back at once, each with what to write instead**, before
  anything has run: a wrong field, tool or argument with the nearest right name,
  a value the tool's schema refuses, a cycle, a limit.
- **It is offered, not required.** Single calls stay as they are.

How often real models get it right the first time has **not been measured**. That
is the first thing to measure once the plugin exists.

**One loop is worth having**: the same call for each item of a list (`each`),
because "read every file the search found" is the most common reason for a script.
It is bounded: 16 calls. A read-only node runs the first 16 and says how many
were left out. A node that changes something refuses, because half a change is
not what was asked for. **One condition is worth having**: run when something
failed, or always (`when`). Everything else is for the next turn.

## Order

The rule is: **the outcome is the one the same calls would have, one at a time,
in the order written.**

- A node that may change something runs alone. Nothing passes it: what is written
  before it is done, and what is written after it waits.
- Read-only nodes between two such nodes run side by side, 8 at once.
- `needs` and references can move a node back, never past a change.

Whether a tool only reads comes from the host's registry. The model cannot claim
it, and a tool the registry says nothing about counts as changing. Nothing runs
ahead on a guess, and nothing is retried.

## What the model gets back

```
failed: tests (exit 1)
skipped: deploy (tests failed)
ok: files (3 lines hidden), log

== log
58368d7 Local console
ac09acc Send the token as Bearer

== tests
FAILED tests/test_run.py::test_stop
```

- **Every node has a status**, before any output, so that an output which imitates
  a status line cannot pass for one.
- **Only what is needed is shown.** An output that another node uses is hidden
  unless `show` is set. What a failed call said is always shown. Filters (`grep`,
  `head`, `tail`, `json`, `count`) run before that, and none of them runs code.
- **About 2,000 tokens for everything.** Long outputs share the room, each keeps
  its start and its end, and the whole of it is in a file whose path is in the
  text. A cap of this size made runs 14% and 26% cheaper with two models, with no
  loss that could be shown ([arXiv 2612.05657][tax]). That cap threw the middle
  away for good. We keep it.
- **The same results give the same bytes**, whichever call finished first. Times,
  ids and digests of the arguments are in a record for the host. A change early
  in a prompt means paying for all that follows ([arXiv 2612.25352][frames]).

## When something goes wrong

- Only a clear `ok` counts. The nodes that need a call which failed, was refused,
  ran out of time or waits for approval are skipped, with the reason. The others
  go on, or nothing more starts if the graph says `stop_on_error`. What there is,
  is always returned.
- **An empty value is not filled in.** `rm -r build/{{dir}}` with an empty `dir`
  must not run. The node is skipped. An output of which a part is missing is not
  passed on either.
- There is a time limit for a node and for the graph. Cancelling stops the calls
  that run, waits until they have ended, and starts nothing more. A changing call
  that was cut off is reported as "it may have taken effect".
- A call that does not stop when it is told to ends the graph: nothing may run
  next to it.

## Safety

**A graph is never a way around a permission.** The engine knows no permissions.
It gives each call to the host when it is about to run, with every reference
filled in, and the host does what it does for a single call: hooks, gate, audit.
Checking the graph when it arrives is a help for the model. It approves nothing.

- **A refusal is an answer.** `when: failed` does not react to it, so a graph
  cannot hold a plan for getting past a "no".
- **An approval in the middle** holds back that node and what may not pass it.
  The clocks stand still. A host that gives the answer only after the turn
  reports the call as pending, which is not a success.
- **A broken gate means no.** Some harnesses let a write through when their
  permission hook crashed ([arXiv 2612.16477][gate]). An error in the host's
  dispatcher is a failed call here.
- **Text from one call can end up in the arguments of the next.** That is the
  point of a graph, and also the way for an injected instruction to travel. The
  gate sees the final text. For arguments that are run as code (a shell command,
  SQL) the registry can forbid references altogether.

### The MCP server

Here the host sees **one** call, whatever is in it. Its permission rules, hooks
and log do not see the calls inside. A rule such as "never read `.env`" does not
apply to them. So the server is careful by itself:

- by default it only reads: files, folders, a search, and git commands that read,
  each with a list of allowed flags. It writes nothing but its own spill files;
- paths are confined to the folders it was started for, with symbolic links
  resolved, and names that often hold secrets are refused;
- it runs a command only if the operator has put that command, and the arguments
  it may get, in the server's own configuration, which may not lie inside those
  folders;
- the tool's annotations say whether it can change anything, and the README says
  all of this.

Someone who relies on their harness's own rules to keep files from the agent
should repeat those rules in the server's configuration, or not use it.

## What the native plugin needs from the harness

Checked against [the harness's API](native-harness.md) as reviewed (#284).

| The engine needs | The API has |
|---|---|
| to know the tools and their arguments | `call.tools()` with the JSON schemas: checked before anything runs |
| one gated call | `call.dispatch(tool, args)`, several at once |
| the whole output, and values with their types | `Result.text`, `structured` and `cut` |
| to tell a refusal from a failure | `status`: `not_run` or `failed`, with the reason as text |
| no call left behind | cancelling the graph cancels its calls; each ends in the log with an outcome |
| a place for long outputs | `call.dir`, which moves with the session |

The bridge is about 15 lines and loses nothing. A test in the package runs the
engine behind a copy of that API. The graph tool cannot be a node of a graph: the
harness allows one level, and the engine says so before anything runs.

Two things are missing in the API. Neither stops the plugin.

1. **Which tools only read.** Without it every node runs alone, in order: correct,
   but not faster. Until the API has it, the plugin takes a list of read-only
   tools in its settings, so that the operator says it. Better would be a fact
   given with the tool: `r.tool(fn, read_only=True)`. What an MCP server says about
   its own tools (`readOnlyHint`) is a claim by that server. It should count only
   if the profile says that this server is trusted.
2. **When a dispatched call waits for a person.** The clock of the turn stands
   still then, but the plugin is not told, so a limit for one node would run out
   during the wait. The plugin therefore switches the engine's clocks off and
   leaves the time to the turn; `timeout_s` is not offered. A `timeout_s` for
   `dispatch`, kept by the core, would bring it back.

## Left out

- **Scripts**, for the reasons above. An agent with a sandbox can have both.
- **Running ahead** and undoing it later: a tool call cannot be undone.
- **Joining identical calls**: rare within one graph, and then the log would not
  show one line for each call.
- **Retrying**: the host knows whether that is safe.
- **Graphs in graphs.**

## How we will judge it

With the same tasks, model and tools, with and without the graph tool: solved
tasks first, then requests, tokens and time; how often the first graph was
accepted; and how often the model reads a spilled file again, which would mean
that the cap is too low. If the tool does not pay for its own description, it
stays off by default.

[minimax]: https://arxiv.org/abs/2612.13801
[shadow]: https://arxiv.org/abs/2612.04925
[tax]: https://arxiv.org/abs/2612.05657
[frames]: https://arxiv.org/abs/2612.25352
[gate]: https://arxiv.org/abs/2612.16477
