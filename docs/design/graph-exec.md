# Running a graph of tool calls

Status: proposed. The engine is `packages/graph-exec` (#291), the MCP server is
part of the same package (#311). The plugin for the native harness is not written.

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
It is the better known one, and it works. The authors of one harness report 23%
fewer tokens and 28% fewer requests on their 150 coding tasks; the score went from
49.1 to 51.1 (95% interval of the change: −0.2 to +4.7). On a second benchmark
they saved more, 44% and 36%, but the score moved by −1.7 (−4.6 to +0.7), and they
do not claim that as a gain ([arXiv 2612.13801][scripts]). It can also be gated:
every call from a script passes the same validation, hooks and approvals there as
a call by the model.

| | Declared graph | Script |
|---|---|---|
| Known before it starts | the tools, the order, the largest number of calls, and every argument that does not come from another call | nothing |
| A wrong name, argument or order | is found before anything has run | is found half way, after some calls |
| What the gate sees | each call, when it is about to run | the same |
| To run it, one needs | a scheduler | a sandbox with limits on time, memory and output |
| Loops, conditions, arithmetic | only what is built in | everything |
| Writing it | a format the model must be told | a language it knows |

We take the graph for the first two rows and the fourth. The agents that need this
most have no shell and no sandbox, and an unattended agent should not find out in
the middle that its plan was wrong. An agent that has a shell already has scripts.

The last two rows are real costs. LLMCompiler, a well-known declared format, did
badly when others tried it: 357 of 384 runs failed, 342 of them because the model
did not keep to the format ([arXiv 2612.04925][shadow]). That was one open model,
in a paper that proposes something else, so it shows that this can happen and not
how often it does. From that follows:

- **The format is small**: nine fields for a node, two of them required, no
  expressions. A value from another node is `{{id}}` or `{{id.path[0]}}`. (`$1`
  and `${id}` already mean something in a shell command.)
- **All mistakes come back at once, each with what to write instead**, before
  anything has run: a wrong field, tool or argument with the nearest right name,
  a value the tool's schema refuses, a wrong pattern, a cycle, a limit.
- **It is offered, not required.** Single calls stay as they are.

How often real models get it right the first time has **not been measured**. That
is the first thing to measure once the plugin exists.

**One loop is worth having**: the same call for each item of a list (`each`),
because "read every file the search found" is the most common reason for a script.
It is bounded: 16 calls. A longer list is refused and nothing of it is run, also
if the calls only read: a deployment that needs "check every file" must not
follow a check of the first 16. The refusal says how to ask for the first ones,
if those are meant. **One condition is worth having**: run when something
failed, or always (`when`). Everything else is for the next turn.

## What the model writes

| Field | |
|---|---|
| `id`, `tool`, `args` | the call. A reference is all of a node's output, or a value in it if the output is JSON. `\{{` is a literal `{{` |
| `needs` | nodes that must be over first. Nodes referred to are needed anyway |
| `each` | a list or a node: one call for each item, with `{{item}}` in `args` |
| `when` | `ok` (default), `failed` or `always` |
| `filter` | `grep`, `head`, `tail`, `json`, in order, on the output of **each call** that succeeded, before outputs are put together. The first three take lines, or after `json` the items of its list |
| `show` | whether the output is in the result. Default: yes, unless another node uses it |
| `timeout_s` | for the whole node, from its first call, up to the host's limit |

The tool's description names every one of these. It is 261 tokens and the
schema about 120 (`o200k_base`), without the list of tools that the MCP server
adds.

## Order

The rule is: **the outcome is the one the same calls would have, one at a time,
in order.** The order is the one they are written in, except that what a node needs
comes before it, wherever it is written.

- A node that may change something runs alone. What comes before it is over when it
  starts, and what comes after it waits.
- Read-only nodes between two such nodes run side by side, 8 at once.
- A node that needs a later one moves back to after it, also past a change that is
  written between the two. A read that has to see the state before a change is
  written before it and needs nothing after it.

Whether a tool only reads comes from the host's registry. The model cannot claim
it, and a tool the registry says nothing about counts as changing. Nothing runs
ahead on a guess, and nothing is retried.

## Three rules for outputs

They came out of the review, where most mistakes were a case of one of them.

1. **A reference gives all of an output or nothing.** If a part is missing (it was
   longer than a million characters, an item failed or was not run, a call was cut
   off, a filter did not fit, structured content did not arrive), the node that
   refers to it does not run, and the result says why. What a single failed call
   said can be used, with `when`: it is whole, and often the reason to go on. An
   empty output or value is not filled in either, and neither are `null`, `[]` and
   `{}`: `rm -r build/{{dir}}` must not run without a `dir`. And `each` does not
   take what was filtered by lines for a list: a JSON list on one line passes
   `grep` whole, and a node that deletes would then go over all of it. The lines
   of a JSON output can be looked at, but are not passed on. Only where JSON is
   one line among others does a path (`files[*]`), or a `json` filter after the
   `grep`, read that whole line, and the `grep` has to stand after the `json`.
2. **A node's status is what its call said.** If a filter does not fit the output
   of a successful call, the call stays successful, the output is shown as it was,
   and the reason stands with it. Otherwise `when: failed` would repeat a change
   that was made.
3. **Filters run only on calls that succeeded.** What a failed call said is shown
   as it is, because the filter was written for another text.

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

- **Every node has a status**, before any output. A line of an output that looks
  like the start of another one is moved in by a space, so that an output cannot
  pass for a different one.
- **Only what is needed is shown.** An output that another node uses is hidden
  unless `show` is set. What a failed call said is always shown.
- **8,000 characters, about 2,000 tokens, for the whole graph.** Long outputs share
  the room, each keeps its start and its end, and the rest is in a file whose path
  is in the text.

  This number is a guess. The evidence for a cap is about something else: one of
  2,000 tokens for **each** output made runs 26% (95% interval 12 to 36) and 14%
  (6 to 21) cheaper with two models on 30 tasks. Success moved by −1.1 points (−7.8
  to +5.6) and −5.6 points (−14.4 to +2.2), so a loss is neither shown nor ruled
  out ([arXiv 2612.05657][tax]). That cap threw the middle away for good. We keep
  it, but whether a model goes back for it has to be seen.
- **An agent that cannot open the file gets more**: 40,000 characters, as with the
  native harness's own cap. The host sets it, because it knows which one it has.
- **The same results give the same bytes**, whichever call finished first. Times,
  ids and digests of the arguments are in a record for the host. A change early
  in a prompt means paying for all that follows ([arXiv 2612.25352][frames]).

## When something goes wrong

- Only a clear `ok` counts. The nodes that need a call which failed, was refused
  or ran out of time are skipped, with the reason. The others go on. What there
  is, is always returned.
- There is a time limit for a node and one for the graph. If the host's own time
  runs out first, the graph stops shortly before that, so that its result still
  arrives. If a node needs more calls than the host has left, none of them is made
  and nothing more starts. What runs may finish, within the same limits.
- Cancelling stops the calls that run, waits until they have ended, and starts
  nothing more. A changing call that was cut off is reported as "it may have
  taken effect".
- A call that does not stop when it is told to ends the graph: nothing may run
  next to it.

## Safety

**A graph is never a way around a permission.** The engine knows no permissions.
It gives each call to the host when it is about to run, with every reference
filled in, and the host does what it does for a single call: hooks, gate, audit.
Checking the graph when it arrives is a help for the model. It approves nothing.

- **A refusal is not a failure.** `when: failed` does not react to it. A model can
  still write a second call that needs nothing or runs `always`. That is no way
  past the gate, because that call is gated by itself like any other. A gate has
  to refuse what it must not let through, not only the first attempt at it.
- **A call that needs a person's approval does not run in a graph.** It ends as
  denied, "needs approval, call it directly", and the result names it with its
  final arguments. The model then makes that call by itself, and the person sees
  one call with its reason.
- **A broken gate means no.** Some harnesses let a write through when their
  permission hook crashed ([arXiv 2612.16477][gate]). Here the host has to answer
  `denied` then, as for any other refusal. An error that it lets through to the
  engine is a failed call: it never counts as done, but `when: failed` reacts to
  it.
- **Text from one call can end up in the arguments of the next.** That is the
  point of a graph, and also the way for an injected instruction to travel. The
  gate sees the final text. For arguments that are run as code (a shell command,
  SQL) the registry can forbid references altogether.

### The MCP server

Here the host sees **one** call, whatever is in it. Its permission rules, hooks
and log do not see the calls inside. A rule such as "never read `.env`" does not
apply to them. So the server is careful by itself:

- by default it only reads: files, folders and a search. Git comes later, in a way
  that never uses the repository's own settings, because those can name programs
  to run. The server writes nothing but its own spill files and the operator's log;
- paths are confined to the folders it was started for, with symbolic links
  resolved, and names that often hold secrets are refused;
- it runs a command only if the operator has put that command, and the arguments
  it may get, in the server's own configuration, which may not lie inside those
  folders;
- the tool's annotations say whether it can change anything, and the README says
  all of this.

Someone who relies on their harness's own rules to keep files from the agent
should repeat those rules in the server's configuration, or not use it.

The server's time limit has to be below what the harness gives an MCP call.
Otherwise the harness gives up first, and what the graph had is lost.

## What the native plugin needs from the harness

Checked against [the harness's design](native-harness.md) as it stands in #284
(783f8c6a). Its first code (#307) cannot dispatch yet, so this is a comparison
with the text. A test in the package runs the engine behind a copy of that API.

| The engine needs | The design has |
|---|---|
| to know the tools and their arguments | `call.tools()` with the JSON schemas: checked before anything runs |
| to know which tools only read | a flag with each schema, which the profile can overrule |
| one gated call | `call.dispatch(tool, args)`, 8 at once |
| the whole output, and values with their types | `Result.text`, `structured` and `cut` |
| to tell a refusal from a failure | `status`: `not_run` or `failed`, with the reason |
| to know, when it starts, what is left of the turn | `time_left` and `dispatches_left` |
| no call left behind, also for a node with its own limit | one call can be called off alone; each ends in the log with an outcome |
| a place for long outputs | the plugin's folder in the session, which moves with it |

The bridge is about 20 lines. The graph tool cannot be a node of a graph: the
harness allows one level, and the engine says so before anything runs.

**One thing is missing**: `call.tools()` should also say which tools give
structured content. A hook that changes a text makes the harness drop the
structured content that went with it. The engine then has to know that something
is missing, or it would read the changed text as the value.

## Left out

- **Scripts**, for the reasons above. An agent with a sandbox can have both.
- **Running ahead** and undoing it later: a tool call cannot be undone.
- **Joining identical calls**: rare within one graph, and then the log would not
  show one line for each call.
- **Retrying**: the host knows whether that is safe.
- **Stopping at the first failure**: `needs` says it for the nodes it is true for.
- **Waiting for a person** in the middle of a graph, with stopped clocks.
- **Graphs in graphs.**

## How we will judge it

With the same tasks, model and tools, with and without the graph tool: solved
tasks first, then requests, tokens and time; how often the first graph was
accepted; and how often the model reads a spilled file again, which would mean
that the cap is too low. The comparison has to be with a model that already sends
independent calls side by side. In a scripted example, with no model, a graph
saves one request of three against that, and nine of eleven against one call at
a time (numbers in #311). If the tool does not pay for its own
description, it stays off by default.

[scripts]: https://arxiv.org/abs/2612.13801
[shadow]: https://arxiv.org/abs/2612.04925
[tax]: https://arxiv.org/abs/2612.05657
[frames]: https://arxiv.org/abs/2612.25352
[gate]: https://arxiv.org/abs/2612.16477
