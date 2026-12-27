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
messages = read_history(histories / "default.json")     # in this order: each is
saves = read_saves(histories / "default.runs.jsonl")    # written after the one before
runs = run_store.of_instance("default")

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
that is not in the history.

## What is missing

Three fields say how far the messages are the whole story:

- `held`: whether the turns before the cut are here.
  - `complete`: all of them.
  - `partial`: some are not, or not whole.
  - `not_held`: there were some and none is here. A harness that keeps its own
    session looks like this, never like an empty conversation.
  - null: it cannot be told.
- `missing_runs`: the earlier runs of the instance whose turns are not here, or not
  whole. It does not say why. A turn that was dropped and one that was overwritten
  by an overlapping run look the same, and after `DELETE /instances/{name}` the runs
  of the deleted conversation are listed too, as their records remain.
- `as_sent`: whether this is what the model was given at that point, apart from what
  an operator's own capability may change on the way. True for the last turn saved,
  even if older messages were dropped for it, and for earlier turns while nothing has
  been dropped. False when the input is rebuilt from the run record. Else null.

Without a cut, "before" means up to now, so a run that is still going is missing.

`left_out` counts messages after the cut that may belong before it: the start of a
step that is not complete, or an answer that may have been complete at `Cut.at`.
Providers stamp an answer when it begins. It is known to be complete at the next
request, or at its run's `finished_at`.

## The format, `miragen/instance-snapshot/v1`

| Field | Meaning |
| --- | --- |
| `format` | the version |
| `instance` | null for a run without a conversation |
| `run_id`, `step` | where the cut is. `run_id` is null when the run is not known or its record is gone; `step` is null when the start of that turn is not here, which only a snapshot of now can have |
| `at` | the last message kept was complete by then; null when that is not known |
| `input_from` | `history`, `run_record`, or `run_record_truncated` |
| `messages` | pydantic-ai's stored messages, except that joined requests are taken apart and an input from the run record is rebuilt (above) |
| `turns` | `[{run_id, start}]`: which run each part of `messages` belongs to; `run_id` null when unknown |
| `held`, `missing_runs`, `as_sent`, `left_out` | above |
| `profile` | `agent`, `model`, `effort`, `harness`, `harness_revision`, `environment_revision`, `snapshot_sha256`; null for what was not recorded |
| `workspace` | `{"captured": false}`: room for the files, which v1 never carries |

Every field must be there, and a reader refuses a field or a version it does not
know, as well as messages that do not end at a complete step. So **every new field
needs a new `format`**.

`messages` stay plain JSON. Loading them into pydantic-ai's types gives a part
that has no timestamp the current time, which would turn "unknown" into a fact.
Load them with `ModelMessagesTypeAdapter.validate_python` to send them.

`profile` is only what the run's record says. It is never filled in from the
profile the agent has now. Unknown today:

- the model of a run that has not finished, unless it was launched with one;
- the exact profile of a run launched without an environment definition, which has
  no `snapshot_sha256`. No turn on a named instance has one;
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
