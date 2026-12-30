# Conversation capture

When a deployment fails or a defect is traced to a change, the conversations of
the agents that wrote and reviewed the change say why it went wrong. Claude
Code's session file is deleted when a one-off run ends, and the rest go with
their container, long before a failure is known. So a redacted copy
is taken as the run ends, and the failure case is put together later, by linking.

**What is guaranteed, and from when.** Until the hub has stored the bytes, the
only copy is in the agent's container and goes with it, and an agent in the
engineer posture, which runs as MiraGen's user, can change its own session file.
Nothing here promises that a conversation is kept or true. From the moment the
hub has stored it, the hash shows every change. How long it is kept, who may
read it, and holding or erasing one are the hub's alone; the days set here are
only written into the header.

**Off by default.** Setting a retention turns it on. It covers runs that MiraRun
started (`mirarun.run_id` on the launch) on the Claude Code harness. A person's
own session (`agent_session_id`, or no MiraRun reference) is never captured.

## Path

1. The run ends as always. Before the harness removes the session file it hands
   it over (`HarnessTurn.on_transcript`), and a private copy is made. For a named
   instance the file stays, so it is copied once it has stopped growing.
2. The run's ending is written. Nothing below can fail or delay the run.
3. A separate low-priority process with a deadline redacts the copy
   (`miragen/conversation_redaction.py`) and looks at the result again by other
   means (`miragen/conversation_check.py`). The raw copy is deleted.
4. The result waits as `<runs>/conversations/<run_id>.jsonl`. The run record's
   `conversation` and the event `conversation.captured` carry its sha256.
5. The spoke fetches it (`GET /runs/{id}/conversation`), checks the hash and
   sends it to the hub, which stores it under the hash in private object
   storage. The agent holds no storage credential and cannot overwrite what is
   stored. An outcome (`POST /runs/{id}/conversation/outcome`) becomes the event
   `conversation.stored` or `conversation.failed`, and the local copy is deleted.

The run has already ended for the hub at step 5, and the copying has its own
thread, so it holds up no other run.

When an ephemeral workload ends, its runs' last events and its end are reported
first and wait for no conversation. A copy already under way then keeps the
ended Job for up to five minutes. A conversation that is not ready by then is
given up (`workload_removed`).

## Format: `miragen/conversation/v1`

JSON lines, UTF-8. The first line is a header: schema, run id, MiraRun's
references, agent, harness, model, status, times, retention, the redaction
version, how many values of each type were redacted, and the files.
Each following line is `{"file": <index>, "record": <the session's record>}`, in
order, subagents' sessions included. The sha256 is of the whole file, so
`sha256sum` checks it.

## Only the run's own conversation

A named instance can serve runs and people in one session, and the session file
holds all of it. MiraGen notes, before a turn writes anything, whether a session
has served runs only (`runs_only` in the harness state). One that has served
any turn without a run id, or whose past is not known, is never captured
(`shared_session`). This is asked before and after the copy, so a person who
comes in between is noticed. The note counts only while every write to the
instance's state was made by a version that knows it (`runs_only_at`): after a
rollback and a new roll-forward such a session counts as shared. What is not
seen is a turn on an older version that failed before it wrote any state.

## Redaction

Each string is read as it stands and as what it encodes, with colour codes,
invisible characters and JSON, shell, HTML and URL escapes undone layer by
layer. Every detector looks at every reading, what they find is mapped back to
the original, and only then is all of it replaced at once, so that no
replacement hides a value from another detector. Found are:

- **Secrets the run held:** its own credentials, the container's variables with
  a credential's name, passwords inside its URLs, values that look random, and
  secret files. Also in base64 or hex, wrapped or doubly encoded, and any ten
  letters and digits in a row of one, so also a value that is cut or split.
- **Credentials by format:** key blocks, also without their beginning or end and
  with line numbers, a file name or a diff sign before each line, vendor tokens, JWTs, credentials and signatures in URLs.
- **Credentials by name:** assignments, fields with all that is in them,
  options, headers, `curl -u`, `mysql -p` and its like, SQL passwords, netrc,
  Kubernetes `name`/`value` pairs, YAML blocks.
- **Personal data with a recognisable format:** email addresses, phone numbers,
  IBANs, payment cards, Finnish identity codes, numbered street addresses, user
  names in home paths.
- **Left out rather than scanned:** images, documents, long opaque text, and
  thinking signatures.

**It fails closed.** A leftover, a line that is not JSON, a timeout or a size over
the limit stores nothing.

### The second look

It shares no pattern and no code with the first and works the other way round:
the first encodes the secrets and searches the text, the second decodes the text
and searches it. It takes each finished line as a whole, undoes escapes with the
standard library, decodes what base64 and hex it holds, and looks for known
values, the marks of well-known credentials, and credential words followed by
something random. A mistake has to be made twice, in two ways, to pass.

**Why not an established scanner** (gitleaks, TruffleHog, detect-secrets)?

- The strongest check is against the values this run held. A scanner does not
  know them, and does not look for them encoded, cut or split.
- This check refuses the whole conversation on one hit. Scanners are built to
  be triaged by a person: their generic and entropy rules hit hashes, ids and
  ordinary code, and most agent sessions are full of those.
- None of them looks for personal data.
- Each adds a binary or a dependency to the image agents run in, and some check
  what they find by calling the service, which must not happen here.

Their vendor formats are better kept than ours, though. Worth doing next: run
gitleaks over stored conversations at the hub's side of a trial, count what it
finds that this did not, and add a third check from its rules if that is
anything.

### What it cannot catch

- **Names**, and other personal data in free text without a recognisable format.
- A secret that was **never in this container's environment or secret files**,
  has no known format and no telling name beside it: a password an agent reads
  in a document ("log in with sunflower"), or one in a column of a table.
- **Fewer than ten letters and digits** of a known value, if it is cut there. A
  known value shorter than ten is found only as a word of its own.
- Known values that were **changed otherwise**: compressed, encrypted, reversed,
  spelled out, in base32 or another alphabet, or split by other text every few
  characters (the text column of a hex dump).
- Credentials of **earlier runs in the same session** are found by format and
  name only, as their values are no longer known.
- An unquoted lower-case assignment to **something that reads like code**, such
  as `password=abc.def`, is taken for code.
- A **number of three digits or fewer** under a credential's name.
- More than 20,000 characters into a **list or object** under a credential's
  name, where it does not end before.
- The lines of a key with **anything else before them** than a number or a file
  name (`git blame`), if the known values do not hold it.
- What an agent **hides on purpose**. This is protection against accidents.

The result is confidential, and only named readers get it.

## Settings

| Variable | Meaning |
|---|---|
| `MIRAGEN_CONVERSATION_RETENTION_DAYS` | Unset: off. Only a note in the header: the hub decides how long a conversation is kept |
| `MIRAGEN_CONVERSATION_MAX_BYTES` | Default 32 MiB, also the most the spoke and the hub take |

## Outcomes

`conversation.status` on the record: `pending`, `ready`, `stored`, `failed`
(never captured) or `not_stored` (captured, but not kept). The last two carry a
`reason`, always a fixed word:

`invalid_setting`, `harness_not_supported`, `shared_session`, `no_transcript`, `empty_transcript`,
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
