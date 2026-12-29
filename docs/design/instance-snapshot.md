# Instance snapshot

**Status:** the type and how one is taken (`miragen/snapshot.py`). Nothing
serves it over HTTP yet.

A snapshot is **an instance's conversation up to a complete step, plus the
profile revision it ran with**. Side questions and forks (#267), moving a session
(#177) and run exports (#273) all need it, so they share this one.

It has no policy. It redacts nothing and judges nothing: it holds whatever the
history holds. Whoever may take one must be allowed to read the run, and whoever
hands one on decides what may leave.

It is exact or it refuses. What cannot be told is null in the snapshot, or the cut
is refused with `NoSuchCut`; nothing is guessed from times.

## Taking one

```python
messages = read_history(histories / "default.json")     # first: a save writes its line
saves = read_saves(histories / "default.runs.jsonl")    # and then the messages, so every
runs = run_store.of_instance("default")                 # message read has its line

take_snapshot(messages, runs, saves, instance="default")                            # now: the last complete step
take_snapshot(messages, runs, saves, instance="default", cut=Cut(run_id=r))         # run r's input, unanswered
take_snapshot(messages, runs, saves, instance="default", cut=Cut(run_id=r, step=2)) # two steps later
take_snapshot(messages, runs, saves, instance="default", cut=Cut(run_id=r, at=t))   # its last step known complete at t
```

A step that is not there raises `NoSuchCut`. It never cuts somewhere else
instead. `at` names a moment, not a step, so it goes back to the last step that is
known to have been complete by then; the snapshot's own `at` says when that was.
The end of a run is `at=run.finished_at`.

A caller that has already cut, such as a harness that keeps its own log, uses
`snapshot_of(messages, instance=…, run=…, step=…, …)` and says what it knows in the
other arguments; what it leaves out stays unknown. It refuses messages that end
inside a step (`IncompleteStep`) and takes the profile only from the run record.
`take_snapshot` goes through it too.

## A complete step

`boundaries()` lists the places a conversation may be cut. A place counts when:

- every tool call before it has its result. A refusal and a request to retry are
  results. Calls made together are complete together.
- the message before it was received whole.

It follows that:

- **A call waiting for approval** has no result, so it is in flight, and the cut
  falls before the message that asked for it.
- **A call that the provider runs itself** (web search) is in flight until its
  result comes, or until the model is asked again: after that it cannot come.
- **A message is never split.** Words that a tool added to its result are kept or
  cut with it.
- **A kind of message part this version does not know** is refused
  (`HistoryUnreadable`). It may be a call that waits for its result. A test compares
  the known kinds with pydantic-ai's, so an upgrade that adds one shows.

An answer that was interrupted and then followed by a new input stays in the
conversation; the place right after it is not a complete step, later ones are.

Step 0 of a run is its input with nothing after it. Each later complete step
counts one.

## Which run a cut belongs to

pydantic-ai marks the messages of a turn with a `run_id` of its own. The line that
each save adds to `<instance>.runs.jsonl` links that id to the run
(`messages_run_id`, see [run-records-and-approvals.md](run-records-and-approvals.md)).
Messages that carry miragen's own run id, as a harness may write them, need no link.

Without either, the run is unknown. A history saved before the link was written
down can therefore be cut only where it ends now, and that snapshot names no run and
no profile. Times are not compared: two runs can overlap, and clocks step.

pydantic-ai joins two requests in a row into one that carries no id. `read_history`
gives each part back to its turn:

- **Between two turns** it holds the end of a streamed turn ("Tool not executed") and
  the next input. The two are taken apart again. So the first run keeps its tool
  result and does not get the next person's words.
- **In the middle of a turn** it holds a tool's result and words the tool queued. It
  stays one message and belongs to that turn.
- **Anything else**, such as two inputs in one, stays as it is, and cuts that depend on
  whose words those are get refused.

Taken apart or not, a model is sent the same: pydantic-ai joins them again.

### Runs that are not in the history

The history holds a turn only once it succeeds. These are not in it: a run that is
going, failed or was stopped; every run of a harness that keeps its own session
(Claude Code, Codex, Grok Build); and a turn dropped or overwritten since.

Such a run can be cut at step 0 only. The snapshot then holds the turns the run
continued from, as its record says (`loaded_history`), and the prompt from its
record. `input_from` says so, and says when the record had cut the prompt short. The
rebuilt message carries `metadata.miragen_input_from`, so that it is not taken for a
stored one later.

`history_max_messages` counts messages, not turns, so it can drop the first part of
a turn. The steps of such a turn cannot be counted any more, and it is treated as one
that is not in the history. A turn has its start when its first message is the prompt
in the run's record. Words that a tool queued look just like a prompt, so a turn whose
record is gone, or says something else, is treated the same way.

## What is missing

Four fields say how far the messages are the whole story. `complete` and
`as_sent: true` are said only when a record shows it. Without one the answer is null.

- `held`: whether the conversation that led to the cut is here. That is the turns its
  run continued from, and the turns those continued from.
  - `complete`: all of them, or there were none.
  - `partial`: some are not here, or not whole.
  - `not_held`: there were some and none is here.
  - null: it cannot be told.
- `missing_runs`: the runs of that conversation whose turns are not here, or not whole,
  oldest first, as far back as the records go. A turn of which that cannot be told is
  not listed.
- `other_runs`: `[{run_id, status}]`, the instance's other runs that had started by
  then (`at`; without it, before the run of the cut). They are not known to be part of
  the conversation: they failed, were stopped, are still going, ran at the same time as
  one that is, or belong to a conversation that was deleted or whose file could not be
  read, so that the next run began again. A run that was saved before the link was
  written down is here too, since nothing says where its turn is. Only runs with a
  record are listed.
- `as_sent`: whether this is what the model was given at that point, apart from what
  an operator's own capability may change on the way. True for the last turn saved,
  even if older messages were dropped for it, and for earlier turns while nothing has
  been dropped. The number of messages before the turn must fit what its run was given.
  False when the input is rebuilt from the run record. Else null.

Each save holds what its run was given and that run's own messages, so messages can only
be missing at the front. The record of the first turn that is here says how many messages
that run was given (`loaded_history`): none means that the conversation begins there. So:

- When that record is pruned, `held` goes from `complete` to null. A long conversation
  gets there. Pruning never changes one answer into another.
- A run that failed or overlapped makes no difference to `held`, and neither does the
  pruning of its record.
- A history that came here without its `.runs.jsonl`, or lost a line of it, is not taken
  for complete.

**A harness that keeps its own session** (Claude Code, Codex, Grok Build) leaves no
messages here. Once a run of it has succeeded, the snapshot is empty with `not_held`,
and with null when the records are gone too; so an empty snapshot is not by itself an
empty conversation. After `DELETE /instances/{name}` it still says `not_held` until the
records are pruned: they remain, and nothing notes the deletion.

`left_out` counts the messages after the cut that had begun by then, or may have: the
start of a step that was not complete. Providers stamp an answer when it begins. It is
known to be complete at the next request, or at its run's `finished_at`.

Times decide only this, `at`, and which other runs had started by then.

## The format, `miragen/instance-snapshot/v1`

| Field | Meaning |
| --- | --- |
| `format` | the version |
| `pydantic_ai_version` | the pydantic-ai of the miragen that took it |
| `instance` | null for a run without a conversation |
| `run_id`, `step` | where the cut is. `run_id` is null when the run is not known or its record is gone; `step` is null when the start of that turn is not here or cannot be told, which only a snapshot of now can have |
| `at` | the last message kept was complete by then; null when that is not known |
| `input_from` | `history`, `run_record`, or `run_record_truncated` |
| `messages` | pydantic-ai's stored messages, except that joined requests are taken apart and an input from the run record is rebuilt (above) |
| `turns` | `[{run_id, start, trigger, requested_by}]`: which run each part of `messages` belongs to, what started that run, and for whom, as its caller said. Null where it is not known. The last one is the run of the cut |
| `held`, `missing_runs`, `other_runs`, `as_sent`, `left_out` | above |
| `profile` | `agent`, `model`, `effort`, `harness`, `harness_revision`, `profile_canonical_sha256`, `environment_revision`, `snapshot_sha256`; null for what was not recorded. `model` is the profile's, not the one a provider reported back |
| `workspace` | `{"captured": false}`: room for the files, which v1 never carries |

Every field must be there, those inside `turns`, `other_runs`, `profile` and `workspace`
too; what is not known is null. A reader refuses a field it does not know, `turns` that do
not divide the messages, and messages that do not end at a complete step.

It also refuses a message with a field that its pydantic-ai does not know, at any depth.
pydantic-ai would drop the field without a word when it sends the message. Two things
lead there: a message that another version wrote, and a tool result that looks like one
of pydantic-ai's own types, such as `{"kind": "document-url", …}` with a field more.

### Reading one, and later versions

`read_snapshot(document)` looks at `format` first. A version it does not read raises
`UnknownFormat`, whatever else the document holds; anything else that is wrong raises
`SnapshotDamaged`. Neither error holds the document's content, not even in a field of the
error, though it may name a field. (An error of `InstanceSnapshot.model_validate` does
hold it, in `errors()`.)

- **Every new field needs a new `format`, and so does a new value of a field**, such as
  another `held`. A reader refuses both.
- **A new reader keeps reading the old formats.** `READABLE_FORMATS` lists what it reads.
- So the reader is upgraded before the writer. Whoever moves a conversation asks the
  target what it reads before the source is stopped (#293).

`messages` stay plain JSON. Loading them into pydantic-ai's types gives a part
that has no timestamp the current time, which would turn "unknown" into a fact.
Load them with `ModelMessagesTypeAdapter.validate_python` to send them.

`profile` is only what the run's record says. It is never filled in from the
profile the agent has now. Unknown today:

- which profile exactly, and the model it names: a record has
  them only once #313 writes them down when a run starts. Only a run launched with an
  environment definition has `snapshot_sha256`, and no turn on a named instance has
  that;
- which tools the model had, and their versions.

## What a snapshot does hold that is easy to miss

Each request's `instructions` is the full system prompt of that turn, **with the
memory packet the run was given**. Whoever redacts a snapshot must treat
`instructions` as content like any other, not only the `parts`.

## What it does not hold

- The workspace, running commands and open connections.
- Approvals that are waiting, and scheduled work.
- Memory records themselves. The conversation quotes them; nothing is looked up.
- Another harness's own session files.
- Any claim to be the only live copy. Whoever resumes one elsewhere must stop the
  original first (#177).

## Side question, fork, rotation, move

These are the designs of #267, #272 and #177, not what exists. Today there is
the snapshot above, and a rotation for the subscription harnesses only (Codex and
Grok Build with a handoff note, Claude Code without). #293 explains "epoch",
"grant" and "bundle".

| | Side question (#267) | Fork (#267) | Rotation (#272) | Move (#177) |
|---|---|---|---|---|
| What it is | ask about a copy | a second conversation | the same instance, new context | the same instance, another runtime |
| Original goes on | yes | yes | no, its context is closed | no |
| Identity | none, thrown away | new uid, epoch 1, "forked from" | the same | the same, next epoch |
| Gets | the snapshot | the snapshot, and files if wanted | a bounded handoff, **not** the messages | the stored files as they are, and everything else here |
| Tools | none | as the profile says | as before | as before |
| Budget and records | charged to the instance | starts its own; the original's are not copied | go on; a rotation resets nothing | go with it |
| Needs the original to stop | no | no | yes, between turns | yes, for good |
| Needs a grant | no | no | no | yes |

All but a rotation read the same stored conversation. The first two through the shared
snapshot, so that they agree on where a conversation can be cut. A move cuts
nothing.

If two copies of a conversation go on, one of them is a fork. A bundle says
`move`, and nothing but its grant can start it.
