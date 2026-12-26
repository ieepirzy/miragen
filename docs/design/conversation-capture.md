# Conversation capture

When a deployment fails or a defect is traced to a change, the conversations of
the agents that wrote and reviewed the change say why it went wrong. Claude
Code's session file is deleted when a one-off run ends, and the rest go with
their container, long before a failure is known. So the conversation is kept as
the run ends, and the failure case is put together later, by linking.

**Off by default.** Setting a retention turns it on. It covers runs that MiraRun
started (`mirarun.run_id` on the launch) on the Claude Code harness. A person's
own session (`agent_session_id`, or no MiraRun reference) is never captured.

## Path

1. The run ends as always. Before the harness removes the session file it hands
   it over (`HarnessTurn.on_transcript`), and a private copy is made. For a named
   instance the file stays, so it is copied once it has stopped growing.
2. The run's ending is written. Nothing below can fail or delay the run.
3. A separate low-priority process with a deadline redacts the copy
   (`miragen/conversation_redaction.py`). The raw copy is deleted.
4. The result waits as `<runs>/conversations/<run_id>.jsonl`. The run record's
   `conversation` and the event `conversation.captured` carry its sha256.
5. The spoke fetches it (`GET /runs/{id}/conversation`), checks the hash and
   sends it to the hub, which stores it under the hash in private object
   storage. The agent holds no storage credential and cannot overwrite what is
   stored. An outcome (`POST /runs/{id}/conversation/outcome`) becomes the event
   `conversation.stored` or `conversation.failed`, and the local copy is deleted.

The run has already ended for the hub at step 5, and the copying has its own
thread, so it holds up no other run.

## Format: `miragen/conversation/v1`

JSON lines, UTF-8. The first line is a header: schema, run id, MiraRun's
references, agent, harness, model, status, times, retention, the redaction
version, how many values of each type were redacted, and the files.
Each following line is `{"file": <index>, "record": <the session's record>}`, in
order, subagents' sessions included. The sha256 is of the whole file, so
`sha256sum` checks it.

## Redaction

- Secrets the run held: its own credentials, the container's credential-named
  environment and secret files; also URL-encoded, in base64, or cut short.
- Known credential formats, credential-named fields and assignments.
- Email addresses, phone numbers, IBANs, payment cards, Finnish identity codes,
  numbered street addresses, user names in home paths.
- Left out rather than scanned: images, documents, long opaque text, and
  thinking signatures.

**It fails closed.** A finished line is looked at again; a leftover credential, a
line that is not JSON, a timeout or a size over the limit stores nothing.

**What it does not find:** names, and other personal data in free text without a
recognisable format; secrets that belong to neither the container nor a known
format and have no telling name. In an instance that serves several runs, the
file holds earlier turns too, whose run credentials are recognised only by
format. The result is confidential, and only named readers get it.

An agent in the engineer posture runs as the same user as MiraGen, so it can
change its own session file before the run ends. The hash proves that nothing
changed after capture, not that the agent left the file alone.

## Settings

| Variable | Meaning |
|---|---|
| `MIRAGEN_CONVERSATION_RETENTION_DAYS` | Unset: off. Written into the header; the store deletes by its own setting, which should be the same |
| `MIRAGEN_CONVERSATION_MAX_BYTES` | Default 32 MiB, also the most the spoke and the hub take |

## Outcomes

`conversation.status` on the record: `pending`, `ready`, `stored`, `failed`
(never captured) or `not_stored` (captured, but not kept). The last two carry a
`reason`, always a fixed word:

`invalid_setting`, `harness_not_supported`, `no_transcript`, `empty_transcript`,
`unreadable_transcript`, `not_a_file`, `copy_failed`, `too_large`,
`redaction_failed`, `redaction_incomplete`, `redaction_timed_out`,
`interrupted`, `capture_failed`, `not_collected` (after 24 hours),
`hash_mismatch`, `hub_refused_<status>`, `agent_refused_<status>`, `timed_out`,
`workload_removed`.

Each is also a log warning and a span, `conversation capture`, with
`miragen.conversation.status` and `.reason`.

**One gap:** a spoke that restarts between a run's end and the store does not
pick the conversation up again. The hub then shows `conversation.captured`
without a `stored` or `failed` after it.

## Not here

- Runs that MiraRun starts by calling an agent directly (the agents host): the
  conversation is captured and then reported `not_collected`.
- MiraRun's lane sessions (`agent_session_id` with a `lane_id`): not captured,
  and nothing says so. They are sessions, not runs, so neither the run events
  that carry the hash nor the hub's route apply to them. They need the same on
  MiraRun's session turns.
- Codex and Grok Build runs: reported `harness_not_supported`.
- `miragen/instance-snapshot/v1` (#267, #273) is another thing: a cut of the
  history MiraGen itself holds, for replay. Claude Code keeps its own session, so
  that history does not contain it. An export of those snapshots should use this
  redaction.
