# Moving an agent instance between runtimes

**Status:** design for #177, tier 1 (one instance, between two miragen
runtimes), with the findings of a small tier 2 test. The model tier is built in
the pull requests stacked on this one, behind a switch that is off by default.
Nothing here moves a Claude Code, Codex or Grok Build session yet.

One instance's conversation and files move from one runtime to another, for
example from a cloud container to a desktop. The instance stays the same
instance. Its siblings stay where they are.

Three rules shape everything below:

1. **At most one runtime may run the instance.** A crash at any point leaves
   zero or one, never two, and says which side can go on.
2. **Nothing is lost silently.** What cannot move makes the move refuse, or is
   listed by name in the bundle.
3. **The environment does not change.** A move is not a way to get another
   model, other tools or a looser approval rule.

## What state an instance has today

How each answer is known: **C** read in this repository's code, **D** the
vendor's documentation, **T** tried locally with a fake model API and no
credentials (2026-12-26), **?** not known.

### Model tier (pydantic-ai): miragen owns the state

| State | Where | Can it leave? | Can another runtime go on from it? |
|---|---|---|---|
| Conversation | `/agent/histories/<instance>.json`; written only after a turn succeeds | yes (C, T) | yes, the file is all there is (C, T) |
| Message count per run | `/agent/histories/<instance>.runs.jsonl` | yes (C) | yes; `GET /history?run_id=` needs it (C) |
| Run records: usage, idempotency keys, provenance | `/agent/runs/*.json`, the newest 200 of the whole agent | the instance's own, yes (C) | yes. The daily budget and launch deduplication read them (C) |
| Resolved environment of a launch | `/agent/runs/snapshots/<run>.json` | yes, it holds secret names only (C) | kept as a record (C) |
| Run events, spoken audio | `/agent/runs/<run>.events.jsonl`, `/agent/runs/<run>/audio/` | possible (C) | not needed to go on: left behind and listed |
| Files | none of miragen's own. This design names a place: `/agent/workspaces/<instance>` | yes (T) | yes (T) |
| A tool call waiting for approval | memory of the running turn | no (C) | no: the turn has to end first |
| Schedules bound to the instance | `/agent/schedules/<name>.json` | not in v1 (C) | no: a moved copy could fire twice |
| Working memory, `loimi` | the store, found through `/agent/memory/contexts.json` | not in v1 (C) | losing the id loses the working state (C) |
| Working memory, `ephemeral` | the process | no (C) | no |
| Working memory, `bridge` | the session plane, by agent and instance name | nothing to move (C) | only if the target reaches the same plane; not tried (?) |
| Turn credentials, model token | memory, or a file in memory | never | each launch or the control plane supplies them again (C) |

### Harnesses that keep their own session

| | Claude Code | Codex | Grok Build |
|---|---|---|---|
| miragen's mapping | `<home>/miragen-instances.json`: session id, sequence, compactions (C) | the same file: thread id, tools, handoff (C) | the same file: session id, instructions hash, handoff (C) |
| Conversation | `<home>/projects/<working directory>/<session>.jsonl` and a directory beside it (C, D) | `<home>/sessions/**/rollout-*-<thread>.jsonl`; SQLite indexes beside it (C, T) | `<home>/sessions/<working directory>/<session>` (C) |
| Files | `<home>/workspaces/<instance>` (C); engineer posture: worktrees whose repository is outside that directory (C) | `<home>/workspaces/<instance>` (C) | `/agent/workspaces/<instance>` (C) |
| **Credentials in the same home** | `.credentials.json`, `settings.json` (C) | `auth.json` (C) | `auth.json` (C) |
| Can the session file leave? | yes, one file (T) | yes, one file (T) | not tried, no binary here (?) |
| Does another home go on from it? | yes. The CLI resumed the copied file in another home and another directory, and sent the whole conversation. The directory's name must be made again from the new path (T, 2.1.316) | yes. The same with the copied rollout file and no index files (T, 0.159.0) | the path contains the absolute working directory, so at least that must match (C). The rest is unknown (?) |
| What breaks it | the CLI refuses when the file is absent (T). miragen then starts an empty session and marks it `lost` (C) | the same (T, C). Compacted history can hold content encrypted by the provider (C); if another account can read it is unknown (?). The tools are fixed when the thread starts (C) | miragen starts a new session (C) |
| Background commands, subagents, open MCP connections | gone (D) | gone (?) | gone (?) |
| Live in a move today | **no** | **no** | **no** |

"Resumed" above means that the CLI accepted the file and sent the earlier
messages to a fake API. It does not prove that the real provider accepts them,
that signed or encrypted reasoning survives a change of account, or that
miragen's own bookkeeping around the session works. So these harnesses answer
`unsupported` with their reason, and never fall back to a new session.

The native harness (`docs/design/native-harness.md`, in a pull request of its
own) keeps a session in one directory with relative paths, locks it while it is
open, and can close it for good. That is what a move needs; see "What a harness
has to offer".

## The bundle

`miragen/instance-bundle/v1`. A plain tar file, so a person can look inside:

```
manifest.json              what is in it, by sha256
conversation/history.json  the stored conversation, byte for byte
conversation/runs.jsonl    which run saved what, byte for byte
runs.json                  the instance's run records and their environments
files.json                 every path in the workspace: kind, mode, sha256, link target
blobs/<sha256>             file contents, each once
```

**The conversation is not converted.** The files that miragen stored are what
travels, so nothing can be lost on the way, and a key that a newer version adds to
them goes along. There is no conversation format of the bundle's own.

The shared snapshot (`miragen/instance-snapshot/v1`, #267, #273) is a *view* of
these same files: the conversation cut at a complete step. Whoever needs one takes
it from the files, before or after the move, with the same result. The bundle does
not hold one, because a conversation cannot be rebuilt from it: a snapshot leaves
an unfinished step out, and may have only a run record to go by.

**A bundle holds private text.** Besides the messages, each stored request has the
whole system prompt and the memory that was given to that run.

The export reads the files only when the instance is suspended and its lock is
free, since writing the history is not atomic today.

The **bundle's id is the sha256 of `manifest.json`**, which names every other
part by its sha256. The same state always gives the same parts. Paths, links
and modes are only in the JSON listing. The tar has nothing but plain files
whose names follow from the manifest, and the reader computes each expected
header and compares bytes. There is no compression, so there is nothing to
expand.

The manifest holds:

| Field | |
|---|---|
| `purpose`, `tier` | `move` and `instance-state`. A fork would be another purpose |
| `migration_id`, `created_at` | |
| `instance` | name, `uid`, the epoch offered, and every earlier holder |
| `source`, `source_runtime_id` | miragen, pydantic-ai and Python versions, OS and architecture |
| `grant_key` | the public key that the grant must be signed with (below) |
| `requirements` | harness, format of the conversation, and what the target must have (below) |
| `environment` | the environment ids and hash that the last launched run recorded, copied |
| `usage` | runs and tokens in the carried records. For people to read; the records are what counts |
| `pending_interventions` | always empty in v1: a pending one blocks the move |
| `left_out`, `left_behind` | every path, and every kind of state, that stays, and why |
| `accepted_findings` | what the secret check found and an operator accepted |
| `parts` | name, sha256 and size of each part |

### Where it is, who can read it, and when it is deleted

| | Where | Who can read it | Deleted |
|---|---|---|---|
| Source | `.migration/outgoing/` beside the histories, one file, mode 0600 | the agent's user, who can read the conversation itself; over HTTP whoever has the internal token | at release and at rollback; at the next start if no suspended instance needs it |
| On the way | in memory of the one who carries it. `miragen migrate` writes no file | that caller, and what ends TLS between the two | with the request |
| Target | `.migration/incoming/`, mode 0600, while it is checked | the agent's user | when the import ends, well or not; at the next start |
| Instance set aside for a move back | `.migration/aside/` | the agent's user | at activation |

After release the source still has the conversation and the files of the moved
instance. Nothing deletes them by itself: if the target is lost before it starts,
they are all that is left. An operator does, with the call that also frees the
name.

**Encryption.** On the way: TLS, as for every call to an agent. miragen does not
add TLS itself, so a bundle must not be fetched over a plain connection between
machines. On disk: **none of miragen's own.** The bundle rests on the volume that
holds the conversation in plain files, for a shorter time, and is worth the same.

So the rule for v1: **a bundle goes from one runtime to the other and nowhere
else.** It may not be kept in a control plane, an artifact store or a bucket.
Before that is allowed it has to be encrypted for its target: the target's check
returns a public key made for this one import, the export encrypts for it, and only
the target can open the result. That is not built.

### Redaction

A run's captured conversation (#289) leaves the runtime to be read by people, so
it is redacted first, and secrets and personal data are replaced. A bundle is not
that. It goes to a runtime that takes the first one's place, and an agent that
goes on from a redacted conversation goes on from another one. So **a move changes
nothing and refuses instead** when a credential is in the way (see "Secrets").
Personal data travels, as it must, and is one more reason for the rule above.

## Can the target run it?

The requirements come from the source's profile **as written**, before
`${VARIABLES}` are filled in, so they hold names and never values. Each part of
the profile is compared by its hash:

| Compared | A difference means |
|---|---|
| `spec` (model, instructions, capabilities, settings), `tools`, `runtime_tools`, `memory`, `agent_type`, `approval_*`, `limits`, `history_max_messages`, `timezone`, `inject_timestamp`, `voice`, `watch`, `credentials` | refused, naming the field |
| triggers that name this instance | refused: a schedule would be lost or added |
| source code of the registered tools the profile names | refused, naming the tool |
| credentials the profile names and the source has | refused when the target lacks one, by name |
| conversation format | refused when the target's version would change or drop anything in it. Tested by loading it, not by comparing version numbers |
| agent `name`, `mode`, other triggers, `on_complete`, `api_version` | noted |
| versions, OS and architecture | noted |

Every field of the profile has to be in one of these groups. A test fails when a
new field is in none.

Not checked, and said so in the answer: the network and sandbox rules around the
container, helper modules a tool imports, installed programs, and whether a
credential of the same name has the same rights.

## One owner at a time

Each runtime keeps one record per instance, next to the conversation it guards
(`/agent/histories/.migration/`). If that volume is lost, the conversation is
gone too, so a lost record cannot bring a moved instance back to life.

- **uid**: the instance's identity. It is made at the first move and never
  changes.
- **epoch**: a number that only goes up. The holder of the highest epoch is the
  owner.
- **state**: see below. No record means "active here, never moved".

Every way to start a turn goes through one function in `miragen/app.py`. It reads
the record and refuses with 409 unless the state is `active`. **This check does
not depend on the feature switch**: switching the feature off must not wake an
instance that has moved away.

With the feature on, a turn also holds a lock file of its instance. Suspending
needs the same lock. The runtime's own list of busy instances does not see a
second process, and during a rolling restart there are two on one volume.

### Handing over

```
source                                    target
------                                    ------
suspend: no new turn, epoch 2 reserved
export:  bundle with a new public key
                                          check: requirements
                                          import: files and history in place,
                                                  still locked; "prepared"
                                          → acceptance (runtime, import id, bundle)
release: ONE write: "handed over" + a
         grant signed for that acceptance;
         the private key is gone
         → grant
                                          activate: verifies the grant,
                                                    ONE write: "active", epoch 2
```

The grant is the fencing token. The target cannot make one, because the private
key never leaves the source. The source signs exactly one: the write that stores
the grant also removes the key and locks the source for good. The grant names the
target's runtime and that one import, so a second copy of the bundle on another
machine cannot use it.

Asking for the grant again returns the same grant, to the same target only. So a
lost answer, or a crash between the two writes, is finished by repeating the
step.

### States

The issue's states, as the two records show them:

| State in #177 | Source | Target | Who may run it | Way on |
|---|---|---|---|---|
| requested, preparing | no change | nothing | source | |
| suspended | `suspended` | nothing | nobody | roll back, or go on |
| exporting, transferring | `suspended` | nothing | nobody | the same; export can be repeated |
| importing, restoring | `suspended` | `importing` | nobody | a restart undoes a half import |
| (ready) | `suspended` | `prepared` | nobody | release, or discard and roll back |
| cutting_over | `handed_over` | `prepared` | nobody | only forward: activate |
| completed | `handed_over` | `active` | target | |
| failed_pre_cutover | `suspended` | nothing or `prepared` | nobody | roll back |
| failed_post_cutover | `handed_over` | `prepared` or unreachable | nobody | activate when it is back |
| rolled_back | `active` | nothing or a dead `prepared` | source | discard the dead copy |

- **Suspend** refuses while a turn runs. It waits for nothing and kills nothing.
- **Rollback** works until release. It deletes the key, so a prepared copy can
  never start. After release it is refused.
- **After release there is no way back except a new move from the target.** If the
  target is destroyed before it activates, the source still has the data, and it
  can only become a *new* instance (a fork). A command that takes the instance
  back would be exactly the way to run it twice.
- **Moving back** to a runtime that had it works. The old copy there is set aside
  during the import and deleted at activation.
- **Freeing the name.** A handed-over instance keeps its name locked, so that a
  client that still points at the old runtime gets a refusal and not an empty
  conversation under the same name. An operator can delete the old copy, which
  frees the name for a new instance.

### What protects each harness

A copy stays at the source, so what stops it matters:

| | miragen's own turns | Anything else |
|---|---|---|
| Model tier | refused by the record, and the lock covers every process on the volume | nothing else can go on with the stored conversation. **Protected** |
| Claude Code, Codex, Grok Build | refused by the record | **not protected**: a person or a script can resume the session file by hand. One reason why they do not move yet |
| Native harness | refused by the record | its own lock, owner line and closing line: a closed session takes no turn from anyone. Protected on one machine, once it is joined up |

### What this cannot prevent

- **Copied volumes.** Two runtimes started from one disk image have the same id
  and the same records. Restoring an old backup of the source brings back a
  record from before the move. Neither can be seen from inside. Whoever restores
  a backup has to check, or an outside authority has to keep the epochs.
- **A dead source.** Without its answer nobody can release. This is on purpose:
  "dead" and "not reachable from here" look the same. Automatic takeover needs a
  lease that ends by itself, held by a third party.
- **Reverting miragen on the source.** A version without the check runs whatever
  history it finds. Before going back to one, delete the copies of handed-over
  instances.
- **Effects outside.** A tool that started something in the outside world, or a
  background process a tool left running, does not know about epochs.

## Files

The model tier has no directory per instance today. This design names one,
`MIRAGEN_INSTANCE_WORKSPACES`, `/agent/workspaces` unless set, and in it one
directory per instance. No directory means that there is nothing to carry.

**What is carried.** Everything in it: changes that are not committed, files git
does not track, empty directories, permission bits (not the setuid, setgid or
sticky bit). Times and owners are not kept.

**What is left out, and listed:**

- Files git ignores, by git's own rules for the repository they are in. They are
  mostly build output. If one matters, add it to git or copy it.
- Files whose name says that they hold credentials: `.env`, `auth.json`,
  `.netrc`, private keys and so on, and directories like `.ssh` and `.aws`. The
  list is in the code.
- Git hooks. In a repository's `config`, only settings that cannot start a
  program or hold a password are kept.

**What stops the export,** with the path in the answer:

- A link that points outside the directory, directly or through other links.
- Sockets, pipes and devices. A file with a second name outside the directory.
- Names that are not UTF-8. More bytes or files than the limits.
- Worktrees, submodules and repositories that borrow objects from elsewhere:
  their real data is outside the directory.
- A file that changes while it is read.

**At the target the bundle is treated as hostile**, whoever sent it. All the
rules above are checked again on the listing. Files are made in a new directory,
without following links, and links are made last. Each file is checked against its
sha256. When all is in place the target captures the directory again, and the
result must be the same listing.

## Secrets

**What is promised: the bundle adds no credentials of the agent's own.** The
manifest has the *names* of what the target must have. The values are bound again
at the target.

**What is not promised: that the bundle is free of secrets.** A conversation or a
file can contain anything that a command printed or a person pasted. **Protect a
bundle like the workspace and the conversation themselves**, and delete it when
the move is done. miragen deletes its own copy at release or rollback.

There are three checks against accidents:

1. **By name**, as above. If git *tracks* such a file, leaving it out would look
   like a deletion, so it is a finding.
2. **Live values.** Every value in the agent's environment whose name says that it
   is a secret is searched for in every part, also inside git's compressed
   objects. A hit stops the export. It cannot be accepted; take the value out, or
   change the credential.
3. **Known shapes**: private keys and the usual provider and GitHub tokens, from
   the list that already cleans error reports (`miragen/observability.py`). #289
   brings a longer list. The two should become one, and this check then uses it.
   It takes only the shapes that hardly ever mean anything else: a repository is
   full of examples of the others, and a person who has to accept fifty findings
   accepts them all.

A finding stops the export and says where it is and what kind, never the value.
Test data can look like a key, so an operator may accept one by its id. That is
recorded in the manifest.

A secret that has no known shape and is not in the agent's environment is not
found. Neither is one that is encoded or split.

## Budget and repeated launches

The instance's run records move with it, so the target counts what it spent today
and recognises a launch it already had. The source keeps its records, so moving
does not give the source its budget back either. Both runtimes count that usage
until the day ends: strict, never loose.

## Who may do what

| | Token | Why |
|---|---|---|
| status, events, check, suspend, export, roll back | the agent's internal token | it can already read the conversation, start turns and delete the instance |
| release, import, activate, discard, accept a finding | also the operator token | they decide where an instance lives, or bring in foreign state |

The internal token is shared by everything that talks to the agent, so it cannot
mean "operator". The operator token is a second one,
`MIRAGEN_MIGRATION_OPERATOR_TOKEN`. With the switch on and either token missing,
the routes answer 503. There is no open mode.

## Events

One line per step in `/agent/histories/.migration/events.jsonl` on each side, with
the names from #177: `migration.suspend.completed`, `.export.started`,
`.export.completed`, `.import.started`, `.restore.completed`, `.cutover.started`,
`.completed`, `.failed`, `.rolled_back`, and `.discarded`. Each line has the time,
migration id, instance, uid, epoch, both runtime ids and the tier. It never has
content. The records decide; an event can be missing after a crash.

`migration.requested` and `.transfer.started` belong to whoever drives the move.

## What a harness has to offer

So that the next harness is a small change, the move asks one object for
everything that depends on the harness (`miragen/migration/state.py`):

| | |
|---|---|
| `format` | names the stored form. The target must have the same |
| `files` | the conversation's own files, by name; copied byte for byte |
| `directory` | the instance's directory; for a harness that keeps its session in one place, that |
| `problems` | why this version could not go on from these files without losing something. Asked on both sides |
| `close` | from now on *no* process takes a turn in this copy. For the native harness: its closing line. For a CLI: stop its processes and move the session file where the CLI does not look |
| `reopen` | the instance is active here (again), at a rollback or on arrival |

`close` and `reopen` can be repeated, and are repeated after a restart. For the
model tier both do nothing: nothing runs between turns. `can_migrate` answers
with the reason for a harness that has no such object.

## Side question, fork, rotation, move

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

All four read the same stored conversation. The first two through the shared
snapshot, so that they agree on where a conversation can be cut. A move cuts
nothing.

If two copies of a conversation go on, one of them is a fork. A bundle says
`move`, and nothing but its grant can start it.

## What MiraRun asks for, what miragen decides

| MiraRun, or another control plane | miragen |
|---|---|
| which instance moves where, when, and who may ask | whether it can, with the reason |
| starts the target with the same environment revision | compares the target with what the instance needs |
| carries the bundle and the messages between the two | what is in it, and what never is |
| repeats a step, rolls back, tells people | the order of the steps, and that only one side runs |
| sends new turns to the new place | refuses turns at the old one |
| records both runtimes, the epoch and the outcome | reports them |

The runtimes do not have to reach each other. A desktop behind a home router can
take part, as long as whoever drives the move reaches both.

MiraRun keeps the placement. miragen's record is what stops a second copy when
that placement is out of date. If MiraRun also stores the highest epoch it has
seen for each uid, it can notice a restored backup.

## Tier 2: a process tree with everything in it (#249)

Tried on one Linux machine (6.18, x86-64, root) with CRIU 4.3 and runc 1.5.3. No
Docker daemon was involved.

**Proven there:**

- `criu check` passes. `criu check --all` reports no dirty-page tracking, so each
  checkpoint writes all memory; there are no cheap repeated ones.
- A process with an open file and a running child went on at the next number after
  a restore. The same worked for a container made by runc.
- A live Claude Code process, its driver and a background job (against a fake API)
  went on after a restore and answered the next message in the same session. The
  images were 100 MB.
- **The images held the API key and a value that existed only in memory, in plain
  text.** No check on the bundle's level can find or remove these.
- A connected TCP socket stops the dump, and the process goes on. With
  `--tcp-established` it works on the same machine with the same peer. With
  `--tcp-close` the program sees a broken connection.
- A terminal whose other end is outside the tree stops the dump. With the terminal
  broker *inside* the tree, both come back.
- If a program or library is missing at the same path, the restore fails. If an
  open file grew meanwhile, the restore succeeds and says nothing.
- CRIU does not stop a second restore. While the original runs, only the taken
  process ids are in the way, and in a new container they are free. **Only the
  epoch rule above makes it safe.**

**Known only from documentation or not at all:** a restore on another kernel or
CPU (needs the same instruction set features, or masking), macOS and Windows (CRIU
is for Linux only), GPU state, `io_uring`, running it without root.

**What #249 needs a real workstation for:** two different machines and kernels, a
desktop session, a harness with its real account and open provider connections, a
terminal that a person is using, and a stop in the middle of a real tool call.

**What this suggests for #249:** run the harness and its terminals under one broker
from the start, keep provider connections restartable, and treat a checkpoint as a
secret. It has to be encrypted for the target and deleted after use. Use the
handover above unchanged. When a restore is not possible, offer tier 1 and say so.

## Not in v1

- Claude Code, Codex and Grok Build sessions, and the native harness.
- Schedules, `loimi` and `bridge` memory, run events and audio.
- Forks, and a new name at the target.
- A lease that ends by itself, or an outside authority for the epoch.
- Encrypting the bundle for its target, and so also: keeping one anywhere but in
  the two runtimes.

## Questions for the owner

1. **A credential in the conversation itself.** Today a live value stops the move
   for good. Should there be a way to redact it? Then the moved conversation is no
   longer the same one, and says so.
2. **May the CPU architecture differ?** It is only noted, because a cloud machine
   and a laptop often differ. Files that were compiled would then not run.
3. **Is there an authority for the epoch?** With MiraRun as the keeper, a restored
   backup and a dead source can be handled. Without it, a move works between any
   two runtimes. Both can be true, but which one is the rule?
4. **May a bundle be kept outside the two runtimes,** for example for a move to a
   desktop that is switched off now? Then encryption for the target comes first,
   and somebody has to say how long it is kept.
5. **Which harness comes next?** Claude Code and Codex look possible after the test
   above. Their files sit next to their credentials, so only named files may be
   copied, never the home.
