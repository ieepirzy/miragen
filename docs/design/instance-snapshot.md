# Instance snapshot

**Status:** the type and how one is taken (`miragen/snapshot.py`). Nothing
serves it over HTTP yet.

A snapshot is **an instance's conversation up to a complete step, plus the
profile revision it ran with**. Side questions and forks (#267), moving a session
(#177) and run exports (#273) all need it, so they share this one.

It has no policy. It redacts nothing and judges nothing: it holds whatever the
history holds. Whoever may take one must be allowed to read the run, and whoever
hands one on decides what may leave.

## Taking one

```python
messages = read_history(histories / "default.json")
runs = run_store.of_instance("default")

take_snapshot(messages, runs, instance="default")                            # the last complete step
take_snapshot(messages, runs, instance="default", cut=Cut(run_id=r))         # run r's input, unanswered
take_snapshot(messages, runs, instance="default", cut=Cut(run_id=r, step=2)) # two steps later
take_snapshot(messages, runs, instance="default", cut=Cut(run_id=r, at=t))   # its last complete step by t
```

A step that is not there raises `NoSuchCut`. It never cuts somewhere else
instead. `at` names a moment, not a step, so it goes back to the last complete
step before it; the snapshot's own `at` says where that was.

## A complete step

`boundaries()` lists the places a conversation may be cut. A place counts when:

- every tool call before it has its result. A refusal and a request to retry are
  results. Calls made together are complete together.
- no answer before it is half received.

It follows that:

- **A call waiting for approval** has no result, so it is in flight, and the cut
  falls before the message that asked for it.
- **A message is never split.** Words a person sent that arrived together with
  tool results are kept or cut with them.

Step 0 of a run is its input with nothing after it. Each later complete step
counts one.

## Which run a cut belongs to

An instance runs one turn at a time, so a turn belongs to the run that was going
when its input arrived. The counts in `<instance>.runs.jsonl` are not used: they
stop matching when `history_max_messages` drops old messages.

The history holds a turn only once it succeeds. A run that is still going, failed
or was stopped is not in it, nor is any run of a harness that keeps its own
session (Claude Code, Codex, Grok Build). Such a run can be cut at step 0 only: what the history held
before it, then the prompt from its record. `input_from` says so, and says when
the record had cut the prompt short.

## The format, `miragen/instance-snapshot/v1`

| Field | Meaning |
| --- | --- |
| `format` | the version; a reader refuses one it does not know |
| `instance` | null for a run without a conversation |
| `run_id`, `step` | where the cut is; `run_id` is null when that run's record is gone |
| `at` | when the last message kept became available; null when the history does not say |
| `input_from` | `history`, `run_record`, or `run_record_truncated` |
| `messages` | pydantic-ai's stored messages, unchanged |
| `profile` | `agent`, `model`, `effort`, `harness`, `harness_revision`, `snapshot_sha256`; null for what was not recorded |
| `workspace` | `{"captured": false}`: room for the files, which v1 never carries |

`messages` stay plain JSON. Loading them into pydantic-ai's types gives a part
that has no timestamp the current time, which would turn "unknown" into a fact.
Load them with `ModelMessagesTypeAdapter.validate_python` to send them.

`profile` is only what the run's record says. It is never filled in from the
profile the agent has now. A run launched without an environment definition has no
`snapshot_sha256`, so its exact profile revision is unknown today.

A version that carries files gets a new `format`, so that a reader that only
knows v1 refuses it instead of dropping them.

## What a snapshot does not hold

- The workspace, running commands and open connections.
- Approvals that are waiting, and scheduled work.
- Memory. The history can quote memory records; the snapshot does not resolve them.
- Another harness's own session files.
- Any claim to be the only live copy. Whoever resumes one elsewhere must stop the
  original first (#177).
