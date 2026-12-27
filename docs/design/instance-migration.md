# Moving an agent instance between runtimes

**Status:** design for #177, tier 1 (one instance, between two miragen
runtimes), with the findings of a small tier 2 test. Second version, after a
review. The model tier is built in the pull requests stacked on this one, behind
a switch that is off by default. Nothing here moves a Claude Code, Codex or Grok
Build session yet.

One instance's conversation moves from one runtime to another, for example from a
cloud container to a desktop, and its files too where the harness has them. The
instance stays the same instance. Its siblings stay where they are.

Three rules shape everything below:

1. **At most one runtime may run the instance.** A crash at any point leaves
   zero or one, never two, and says which side can go on.
2. **Nothing is lost silently.** What cannot move makes the move refuse, or is
   listed by name in the bundle.
3. **The environment does not change.** A move is not a way to get another
   model, other tools or a looser approval rule.

The first rule is also a program: `tests/migration/handover_model.py` tries every
order of the steps, with crashes, lost and repeated messages (see "The model").

## What state an instance has today

How each answer is known: **C** read in this repository's code, **D** the
vendor's documentation, **T** tried locally with a fake model API and no
credentials (2026-12-26), **?** not known.

### Model tier (pydantic-ai): miragen owns the state

In a move, each kind of state **moves**, or is **listed** in the bundle as left
behind, or makes the move **refuse**. There is no fourth answer.

| State | Where | In a move | Why |
|---|---|---|---|
| Conversation | `/agent/histories/<instance>.json`; written only after a turn succeeds | moves | the file is all there is to go on from (C, T) |
| Message count per run | `/agent/histories/<instance>.runs.jsonl` | moves | `GET /history?run_id=` needs it (C) |
| The instance's run records: usage, idempotency keys, provenance | `/agent/runs/*.json` | moves, as a copy | the daily budget and launch deduplication read them (C) |
| Resolved environment of a launch | `/agent/runs/snapshots/<run>.json` | moves, as a copy | it holds secret names only (C) |
| Run events, spoken audio | `/agent/runs/<run>.events.jsonl`, `/agent/runs/<run>/audio/` | listed | not needed to go on. They stay readable at the source (C) |
| A running turn, also one that waits for an approval | memory of the process | refuses | the turn has to end first (C) |
| An approved call that has not run yet | memory of the process | refuses | it would act for an instance that has left (C) |
| A trigger of the profile that names the instance | the profile | refuses | the target would fire it before the instance arrives, and make a new conversation under the same name (C) |
| A schedule bound to the instance | `/agent/schedules/<name>.json` | refuses | it would be lost, or fire on both sides (C) |
| Working memory, `loimi` | the store, found through `/agent/memory/contexts.json` | refuses while the instance has an entry there | without the id the working state is lost (C) |
| Working memory, `bridge` | the session plane, by agent and instance name | refuses | it may work when the target reaches the same plane. Not tried (?) |
| Working memory, `ephemeral` | the process | listed | a restart loses it as well (C) |
| Which harness served the instance last | `/agent/runs/harness/served.json` | listed | the target starts its own entry (C) |
| Sessions that another harness keeps under the same name, from before a change of `spec.model` | that harness's home | listed | the running harness does not read them (C) |
| Files that the agent's own tools wrote | anywhere on the volume | listed, as a kind | miragen does not know which they are (C) |
| Credentials of a turn, the model token | memory, or a file in memory | listed, by name | each launch or the control plane supplies them again (C) |

The model tier has no directory of its own per instance today, so it has no files
to move.

### Harnesses that keep their own session

| | Claude Code | Codex | Grok Build |
|---|---|---|---|
| miragen's mapping | one entry in `<home>/miragen-instances.json`, which all instances share: session id, sequence, compactions; and one in `served.json` (C) | an entry in the same file: thread id, tools, handoff (C) | an entry in the same file: session id, instructions hash, handoff (C) |
| Conversation | `<home>/projects/<working directory>/<session>.jsonl` and a directory beside it (C, D) | `<home>/sessions/**/rollout-*-<thread>.jsonl`; SQLite indexes beside it (C, T) | `<home>/sessions/<working directory>/<session>` (C) |
| Files | `<home>/workspaces/<instance>` (C); engineer posture: worktrees whose repository is outside that directory, so they refuse (C) | `<home>/workspaces/<instance>` (C) | `/agent/workspaces/<instance>` (C) |
| **Credentials in the same home** | `.credentials.json`, `settings.json` (C) | `auth.json` (C) | `auth.json` (C) |
| Can the session file leave? | yes, one file (T) | yes, one file (T) | not tried, no binary here (?) |
| Does another home go on from it? | yes. The CLI resumed the copied file in another home and another directory, and sent the whole conversation. The directory's name must be made again from the new path (T, 2.1.316) | yes. The same with the copied rollout file and no index files (T, 0.159.0) | the path contains the absolute working directory, so at least that must match (C). The rest is unknown (?) |
| What breaks it | the CLI refuses when the file is absent (T). miragen then starts an empty session and marks it `lost` (C) | the same (T, C). Compacted history can hold content encrypted by the provider (C); if another account can read it is unknown (?). The tools are fixed when the thread starts (C) | miragen starts a new session (C) |
| Background commands, subagents, open MCP connections | gone (D) | gone (?) | gone (?) |
| Can they move today? | **refuses** | **refuses** | **refuses** |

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

`miragen/instance-bundle/v1`. Opened, it is a plain tar file:

```
manifest.json              what is in it, by sha256
conversation/history.json  the stored conversation, byte for byte
conversation/runs.jsonl    which run saved what, byte for byte
runs.json                  the instance's run records and their environments
harness/state.json         a small document of the harness's own (below)
files.json                 every path in the workspace: kind, mode, sha256, link target
blobs/<sha256>             file contents, each once
```

The model tier has the first four. `harness/state.json` is for a harness whose
instance is an entry in a file that all instances share. The last two are for one
that has a workspace.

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

The **bundle's id is the sha256 of `manifest.json`**, which names every other part
by its sha256. One suspend gives one bundle: exporting again gives the same id. Only
if something under it has changed, say because the agent was restarted with another
profile, is there a new id. An import of the old one is then not accepted any more.
Paths, links and modes are only in the JSON listing. The tar has nothing but plain
files whose names follow from the manifest, and the reader computes each expected
header and compares bytes. There is no compression, so there is nothing to expand.

The manifest holds:

| Field | |
|---|---|
| `purpose`, `tier` | `move` and `instance-state`. A fork would be another purpose |
| `migration_id`, `created_at` | both from the suspend |
| `instance` | name, `uid`, the epoch offered, and every earlier holder |
| `source`, `source_runtime_id` | miragen, pydantic-ai and Python versions, OS and architecture |
| `grant_key` | the public key that the grant must be signed with (below) |
| `requirements` | harness, format of the conversation, and what the target must have (below) |
| `environment` | the environment ids and hash that the last launched run recorded, copied |
| `left_out`, `left_behind` | every path, and every kind of state, that stays, and why |
| `accepted` | the hash of the list of findings that an operator accepted, and their kinds |
| `parts` | name, sha256 and size of each part |

A record or field that the target's version does not know is refused, at every
level, unless its value is null.

### Always encrypted for its target

Every address that miragen's drivers hand out for an agent is `http://`. miragen
adds no TLS of its own. So **the export encrypts the bundle for the one import it
is meant for, and there is no way to get it unencrypted.**

1. The target's **check** makes an import id and a key pair, and answers with the
   id and the public key. The private key stays in that process's memory. It is
   deleted when the import claims it, when a new check for the same instance comes,
   after an hour, or with the process.
2. The **export** takes that answer and encrypts for the key.
3. Only that process can open the result, and only once. After a restart, or for
   another target, the driver checks and exports again. The bundle inside is the
   same one, with the same id.

The construction is HPKE (RFC 9180) as the `cryptography` package has it since
version 47: X25519, HKDF-SHA256 and ChaCha20-Poly1305, one message. Nothing in it
is our own. Its `info` input names the bundle, the move, the import and both
runtimes, so a result meant for one import does not open as another.

HPKE's one message is held in memory as a whole. An agent's container often has
512 MB, so v1 stops at 64 MiB, which is plenty for conversations. Workspaces need
more. How to split them is decided in the pull request for files.

What this does and does not give:

- Someone who listens, or finds the file, learns the size and nothing else.
- **Whoever carries the key could swap it** for one of their own and read the
  bundle. Nothing in the check's answer proves which machine it came from. That is
  why the export needs the operator token: the person or service that hands over
  the key vouches for it. Both sides log the key's fingerprint, for comparing.
- **It does not protect the tokens.** Over a plain connection a listener can read
  the operator token itself. Drive a move from the same machine, through a tunnel,
  or over TLS that something in front of the agent provides.
- The target cannot tell who made a bundle: the grant's key is inside it. Here too
  the operator token is what stands for "this one is meant".

### Where it is, who can read it, and when it is deleted

| | Where | Who can read it | Deleted |
|---|---|---|---|
| Source | memory, while it is built and sent. The conversation rests where it always was | whoever could read the conversation | with the request |
| On the way | with the one who carries it. `miragen migrate` writes no file | nobody but the target | with the request |
| Target | opened: `.migration/incoming/<instance>/`, mode 0600 | the agent's user, and so the agent's tools | moves into place at activation; at a discard; at the next start if the import was not finished |
| Old copy at the source | `.migration/kept/<instance>/` | the same | when an operator deletes it (below), or when the instance has moved back and is active |

**A bundle goes from one runtime to the other and nowhere else** in v1. It may not
wait in a control plane, an artifact store or a bucket, although it could be
stored now without being read: its key lives in one process of a target that is
running. Moving to a machine that is switched off needs a longer-lived key, and
somebody who says how long the bundle is kept. That is a question for the owner.

**`.migration` stays on its volume.** It holds conversations of instances that have
left, and signing keys. miragend's `export_agent` packs an agent's whole directory
except `runs`, and its file API reads and writes in it. Both leave `.migration`
out: the archive lists it under `skipped`, with the reason, because the
conversation of an instance that has moved away is then not in the archive either.
The file API answers that the path is not available. Without this, an archive
would be a second copy of the records, and importing it a twin of the runtime.

### Redaction

A run's captured conversation (#289) leaves the runtime to be read by people, so
it is redacted first, and secrets and personal data are replaced. A bundle is not
that. It goes to a runtime that takes the first one's place, and an agent that
goes on from a redacted conversation goes on from another one. So **a move changes
nothing and refuses instead** when a credential is in the way (see "Secrets").
Personal data travels, as it must, and is one more reason to encrypt.

## Can the target run it?

Each side describes the profile that **its process started from**, not the file
that is on the disk now: the agent's own tools can write that file. Each part is
compared by its hash. Most parts are taken as written, before `${VARIABLES}` are
filled in, so the description holds names and never values.

| Compared | A difference means |
|---|---|
| `spec` (model, instructions, capabilities, settings), `tools`, `runtime_tools`, `memory`, `agent_type`, `approval_*`, `limits`, `history_max_messages`, `timezone`, `inject_timestamp`, `voice`, `watch`, `credentials` | refused, naming the field |
| the model once its variables are filled in | refused, with both names |
| whether an approval handler is registered, and its source code. A handler decides before the webhook and the mode do, so without this the same profile could approve everything | refused |
| source code of the registered tools the profile names | refused, naming the tool |
| credentials the profile names and the source has | refused when the target lacks one, by name |
| conversation format | refused when the target's version would change or drop anything in it. Tested by loading it, not by comparing version numbers |
| triggers that name this instance | refused on either side |
| agent `name`, `mode`, other triggers, `on_complete`, `api_version` | noted |
| versions, OS and architecture | noted |

Every field of the profile has to be in one of these groups. A test fails when a
new field is in none.

The target compares three times: at the check, at the import, and **again at
activate**, because it may have been restarted with another profile in between. If
it no longer fits, the instance stays `prepared`: start the target as it was, or
discard the import and take the instance back.

Not compared, and said so in the answer:

- the other variables the profile fills in, by name, and with the field when it is one
  of the approval settings;
- the network and sandbox rules around the container, helper modules a tool
  imports, installed programs;
- whether a credential of the same name has the same rights;
- what answers at the addresses the profile uses. `http://researcher:8000` can be
  another agent there.

**This finds mistakes, not lies.** A target that wants to deceive can describe
itself as it likes. Only the operator token protects against a wrong target.

## One owner at a time

Each runtime keeps one record per instance, next to the conversation it guards
(`/agent/histories/.migration/`):

- **uid**: the instance's identity. It is made at the first move and never
  changes.
- **epoch**: a number that only goes up. The holder of the highest epoch is the
  owner.
- **state**: see below. No record means "active here, never moved".

Every way to start work for an instance goes through one function in
`miragen/app.py`: turns, launches, schedules, `POST /instances/{name}/rotate`, and
an approved call that runs after its turn. (`POST /runs` with a history and no
instance belongs to `default`; #296 makes it say so.) The function

1. takes the instance's lock, a lock file that every process on the volume shares;
2. **then** reads the record, and refuses unless the state is `active`;
3. keeps the lock until the work is done.

**None of this depends on the feature switch.** Switching the feature off must not
wake an instance that has moved away, nor leave one suspended for ever.

**Every change of a record happens under the same lock, and the record is read
again inside it.** An import holds the lock from its first write until `prepared`.
A process that starts repairs only what it can lock, so it leaves an import alone
that another process is still doing.

Two versions of miragen that both have the lock may overlap on one volume, as in a
rolling restart. **The first rollout must not overlap with a version that has no
lock:** stop the old process, then start the new one. The lock also needs a file
system where `flock` works between all processes that use the volume. Some network
file systems do not have that, and miragen cannot notice.

### A conversation out of sight

A conversation lies where miragen looks for it only on the side that may run it:

- At release the source moves it to `.migration/kept/`, **before** it writes that it
  has handed over.
- At the target it stays in `.migration/incoming/` until the grant is there.

So a lost record, an older miragen without this check, or a reverted one finds no
conversation to go on with. When there is a conversation in `.migration/` and no
record for it, the name is refused until an operator has looked.

The order is always **files first, then the record**, also when an import is undone
or an old copy deleted. After a crash in between, the record says where the
conversation belongs, and whoever takes the lock next puts it there first.

### Handing over

```
source                                    target
------                                    ------
suspend: no new turn, epoch 2 reserved
                                          check: requirements; a new import id
                                          ← id, public key
export:  encrypted for that import;
         holds a new key for the grant
                                          import: opened, compared, "prepared",
                                                  still out of sight
                                          → acceptance (runtime, import, bundle,
                                                        a key for receipts)
release: conversation out of sight, then
         ONE write: "handed over" + a
         grant signed for that import;
         the private key is gone
         → grant
                                          activate: verifies the grant, compares
                                                    again, conversation in place,
                                                    ONE write: "active", epoch 2
                                          → receipt "import X is active"
```

The grant is the fencing token. The target cannot make one, because the private
key never leaves the source. The source signs exactly one: the write that stores
the grant also removes the key and locks the source for good. The grant names the
target's runtime and that one import, so a second copy of the bundle on another
machine cannot use it. An import id is used once, also when the import failed.

Every step can be repeated after a lost answer. It then gives the same answer:
the same bundle id, the same acceptance, the same grant, the same receipt. Suspend and rollback carry
the migration id, so a late copy of a request cannot stop another move.

### States

The issue's states, as the two records show them:

| State in #177 | Source | Target | Who may run it | Way on |
|---|---|---|---|---|
| requested, preparing | no change | nothing | source | |
| suspended | `suspended` | nothing | nobody | roll back, or go on |
| exporting, transferring | `suspended` | nothing | nobody | the same; export can be repeated |
| importing, restoring | `suspended` | `importing` | nobody | a restart undoes a half import |
| (ready) | `suspended` | `prepared` | nobody | release, or discard and roll back |
| cutting_over | `handed_over` | `prepared` | nobody | activate; or discard, and take back |
| completed | `handed_over` | `active` | target | delete the old copy |
| failed_pre_cutover | `suspended` | nothing or `prepared` | nobody | roll back |
| failed_post_cutover | `handed_over` | `prepared` or unreachable | nobody | activate when it is back; or discard, and take back |
| rolled_back | `active` | nothing, or a `prepared` that no grant will ever fit | source | discard the dead copy |

- **Suspend** refuses while a turn runs. It waits for nothing and kills nothing.
- **A suspend ends by itself** after 30 minutes (`MIRAGEN_MIGRATION_SUSPEND_MINUTES`).
  There is no timer: the next turn or request that comes after it, and finds the
  instance not released yet, rolls back first, under the lock. A driver that has
  died so blocks an instance for half an hour and not for ever.
- **Rollback** works until release. It deletes the key, so a prepared copy can
  never start. After release it is refused.
- **Discard** at the target first sets the record back to `importing`, from which
  nothing can activate it. Then the files go, and the target signs "import X is
  dead". It keeps that and shows it again when asked.
- **Taking back** after release needs that receipt. With it the source knows that its
  grant can never be used, and is `active` again under a *new* epoch.
- **If the target is lost for good** before it activates, there is no receipt, and
  nobody runs the instance. The source still has the conversation. In v1 a person
  has to copy it out by hand, and what goes on from it is a fork, not this instance.
- **Deleting the old copy** needs the target's receipt "import X is active", since
  until then the source may have the only complete copy. It also frees the name.
  Deleting without the receipt is a call of its own, `--force`, that says what is
  lost.
- **Moving back** to a runtime that had it works. The old copy there is deleted at
  activation.

The receipts are signed with a key that the target makes for the import and names in
its acceptance. It signs one of the two, never both.

### What a caller is told

| State | Answer to a turn | |
|---|---|---|
| `suspended`, `importing`, `prepared` | 503 with `Retry-After`, code `instance_suspended` | nothing ran; try again |
| `handed_over` | 409, code `instance_moved`, with the new runtime's id | final |

The difference matters to the spoke, which settles a 4xx as rejected for good. It
leaves a turn that got a 5xx open, and the hub offers it again. (Only a kind that
may be sent once at most is settled `uncertain` after a 5xx. No such kind reaches
an instance's turns.) A launch whose idempotency key is known already is answered
with its first run in every state, since nothing runs.

### What protects each harness

A copy stays at the source, so what stops it matters:

| | miragen's own turns | Anything else |
|---|---|---|
| Model tier | refused by the record, and the lock covers every process on the volume | the conversation is out of sight, and nothing but miragen goes on with it. **Protected** |
| Claude Code, Codex, Grok Build | refused by the record | **not protected**: a person or a script can resume the session file by hand. One reason why they do not move yet |
| Native harness | refused by the record | its own lock, owner line and closing line: a closed session takes no turn from anyone. Protected on one machine, once it is joined up |

### The runtime that stays behind

An old copy is not the only reason to leave the source running for a while. A run's
events do not move, and the caller of a run may not have read yet how it ended.
Since #304 such a record is kept for an hour after the end. A move does not wait for
that, and does not shorten it: release and deletion of the old copy leave run
records and events alone, and both stay readable at the source. The answer of
release says **until when the source should stay up**: one hour after the end of the
last run that was launched from outside. Whoever then stops the runtime has to look
at that time.

### The model

`tests/migration/handover_model.py` is a model of all this: two or three hosts, one
or two processes on each, turns, crashes, lost records, and messages that arrive
late, twice or never. It visits every state these can lead to and asks:

- **S1**: can two hosts run the instance at once?
- **S2**: is there a state from which no host can ever run it again?
- **S3**: can a finished turn be missing where the instance goes on?
- **S4**: is an epoch given out twice?

As written here, all four are "no". (With lost records the second is not claimed: a
grant that is lost with its record is gone for good.) Each rule is a field of `Rules` in that file.
The test turns one off at a time and expects the answer to change:

| Rule | Field | Without it |
|---|---|---|
| every change of a record is under the lock | `every_change_locked` | S1: rollback and release at once |
| a turn locks first, then reads the record | `lock_before_read` | S1 |
| no overlap with a version without the lock | `lockless` | S1 |
| an import holds the lock until `prepared` | `import_holds_lock` | S1: another process's start undoes it |
| files before the record, and the "dead" receipt after the files | `files_first` | S1: a dead import wakes when its record goes |
| the source's conversation goes out of sight at release | `aside_at_release` | S1 when the record is lost |
| the target's stays out of sight until the grant | `staged_until_active` | S1 when the record is lost |
| one grant for each suspend | `one_grant` | S1: two targets |
| the grant names one import | `grant_names_import` | S1 |
| an import id is used once | `import_id_once` | S1: a dead import comes back |
| a discard first sets the record back to `importing` | `discard_marks_first` | S2: the grant arrives in the middle, and activates an empty instance |
| a dead import leaves a receipt | `dead_receipt` | S2 |
| the old copy goes only after the "active" receipt | `active_receipt` | S2 |
| taking back gives a new epoch | `new_epoch_on_return` | S4 |

It is a model of the rules, not of the code. That the code follows them is for the
tests of the code, with a crash at each step.

### What this cannot prevent

- **Copied volumes.** Two runtimes started from one disk image have the same id
  and the same records. Restoring an old backup of the source brings back a
  record from before the move. Neither can be seen from inside. Whoever restores
  a backup has to check, or an outside authority has to keep the epochs.
- **A dead source.** Without its answer nobody can release. This is on purpose:
  "dead" and "not reachable from here" look the same. Automatic takeover needs a
  lease that ends by itself, held by a third party.
- **An older miragen while an instance is suspended.** Its conversation is still in
  place then, for the rollback. Before going back to a version without the check,
  finish or roll back every move.
- **The agent itself.** Its tools run as the same user as miragen. One with a shell
  can read what is in `.migration`, change a record, or copy its own conversation.
- **Effects outside.** A tool that started something in the outside world, or a
  background process a tool left running, does not know about epochs.

## Files

This part is for the first harness that has a workspace. The model tier has none, so
nothing here runs for it. It has a pull request of its own.

`MIRAGEN_INSTANCE_WORKSPACES`, `/agent/workspaces` unless set, has one directory per
instance. No directory means that there is nothing to carry.

**What is carried.** Everything in it: changes that are not committed, files git
does not track, empty directories, permission bits (not the setuid, setgid or
sticky bit). Not kept, and said so in the answer: times, owners, extended
attributes, the mode of the top directory, comments in git's `config`, and that two
files were hard links to each other (both arrive, as two files).

**What is left out, and listed:**

- Files git ignores, by git's own rules for the repository they are in. They are
  mostly build output. If one matters, add it to git or copy it.
- Files whose name says that they hold credentials: `.env`, `auth.json`,
  `.netrc`, private keys and so on, and directories like `.ssh` and `.aws`. The
  list is in the code. If git's history has such a file as well, the entry says
  "still in the history", because the file has not stayed behind then.
- Anything in `.git` that is not in the table below, hooks for example.

**Inside `.git` a table names what may travel**, not what may not:

| | |
|---|---|
| state | `HEAD` and the other `*_HEAD` files, `MERGE_MSG`, `MERGE_MODE`, `index`, `packed-refs`, `shallow`, `refs/`, `logs/`, `info/exclude`, `info/attributes`, `info/sparse-checkout`, the state of a merge or rebase in progress |
| objects | only names that git itself gives: `<xx>/<hex>`, `pack/pack-<hex>` with a known ending, the known files in `info/` |
| `config` | rewritten: only settings that cannot start a program and hold no password. A setting that is dropped is listed, without the part of its name that could be an address |

**What stops the export,** with the path in the answer:

- A link that points outside the directory, directly or through other links.
- Sockets, pipes and devices, looked for before git runs. A file with a second name
  outside the directory.
- Names that are not UTF-8. More bytes or files than the limits. More time than the
  limit, for all of git's work together.
- Worktrees, submodules, repositories that borrow objects from elsewhere, and a pack
  without its index: their real data is outside the directory, or cannot be searched.
- A directory that is a git directory without being called `.git`, the workspace
  itself included. Git would read its settings.
- **A rebase in progress whose list has `exec` lines.** They are commands, and
  `git rebase --continue` would run them at the target. Finish or abort the rebase
  first.
- Two names inside `.git` that differ only in case or in how an accent is written.
  In the rest of the workspace that is refused when the target's file system does
  not tell them apart.

What is copied is what was searched: git and the search for secrets both read the
private copy, not the directory, so a file that changes meanwhile cannot slip by.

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
file can contain anything that a command printed or a person pasted. Encryption
covers the way. **At both ends, protect what was in a bundle like the workspace and
the conversation themselves.**

There are three checks against accidents:

1. **By name**, as above. If git *tracks* such a file, leaving it out would look
   like a deletion, so it is a finding. A credential file **in the history** is a
   finding too, with its path and one commit that has it, whatever is in the
   directory now.
2. **Live values.** The values that the agent has now, in variables whose name says
   that they are secrets, are searched for in every part, also inside git's
   compressed objects, in names and in link targets. An address with a password in
   it counts with that password. A variable that ends in `_FILE` counts with what
   the file holds. The list of names is in the code, and the answer names every
   variable that was searched for.
   - Values under 12 characters, and plain words, are **not** searched for:
     `postgres` is in half of all repositories. The answer names these variables too.
   - Not searched for either: credentials that a turn brought along, and the model
     token. They are gone from the environment by then.
   - A hit stops the export, and nobody can accept it. **The way on is to change that
     credential**, and the answer says which variable it is. The old value is then
     no longer live.
3. **Known shapes**: private keys and the usual provider and GitHub tokens, from
   the list that already cleans error reports (`miragen/observability.py`). #289
   brings a longer list. The two should become one, and this check then uses it.
   It takes only the shapes that hardly ever mean anything else, because a
   repository is full of examples of the others.

A finding stops the export and says where it is and what kind, never the value.
Test data can look like a key. So the answer has the whole list and its hash, and the
operator can repeat the export with that hash: the list is accepted as it stands or
not at all, and a list that has changed needs a new look. The manifest records it.

A secret that has no known shape and is not in the agent's environment is not
found. Neither is one that is encoded or split.

## Budget and repeated launches

The daily budget belongs to the **agent**, not to the instance. The moved instance's
run records go with it, so what it spent today counts at the target as well. What
its siblings spent stays behind. **So a move can give an instance of an agent whose
budget is used up a new one.** An operator decides that, by moving it.

At the target the carried records lie apart from the target's own, with the instance:

- They never push one of the target's own records out of the 200 it keeps.
- Their idempotency keys count only for launches of this instance. A sibling with the
  same key is not affected.
- They go with the instance when it moves on or is deleted.

The source keeps its records, so moving does not give the source its budget back.

## Who may do what

| | Token | Why |
|---|---|---|
| status, check, suspend, roll back before release | the agent's internal token | it can already read the conversation, start turns and delete the instance |
| export, release, import, activate, discard, take back, delete the old copy | also the operator token | they take the whole state out, bring foreign state in, or decide where an instance lives |

The internal token is shared by everything that talks to the agent, and unless
miragend is set up to isolate its agents, they all have the same one. So it cannot
mean "operator", and it must not be enough to take another agent's state away. For
the same reason `DELETE /instances/{name}`, which needs only the internal token, is
refused in every state but `active`: 503 or 409, as for a turn.

**The agent's environment has only the sha256 of the operator token**,
`MIRAGEN_MIGRATION_OPERATOR_SHA256`. The agent's own tools can read their
environment, and so learn nothing they could use. The token must be random and long
(`openssl rand -hex 32`), or its hash gives it away. The name has none of the words
that the spoke refuses in a pod's environment.

With the switch on and either of the two missing, the routes answer 503. There is no
open mode.

## Events

Each step writes one line to miragen's log, on the side where it happens, with the
names from #177: `migration.suspend.completed`, `.export.completed`,
`.import.started`, `.restore.completed`, `.cutover.started`, `.completed`, `.failed`,
`.rolled_back`, and `.discarded`, `.taken_back`. Each has the migration id, instance,
uid, epoch, both runtime ids and the tier, and never any content. The records
decide; a line can be missing after a crash.

`migration.requested` and `.transfer.started` belong to whoever drives the move.

## What a harness has to offer

So that the next harness is a small change, the move asks one object for
everything that depends on the harness (`miragen/migration/state.py`):

| | |
|---|---|
| `format` | names the stored form. The target must have the same |
| `files` | the conversation's own files, by name; copied byte for byte |
| `directory` | the instance's directory; for a harness that keeps its session in one place, that |
| `export_state`, `import_state` | a small JSON document, for a harness whose instance is one entry in a file that all instances share. Out: only this instance's entry. In: written into the target's file, with paths made again for this runtime. `harness/state.json` in the bundle; none for the model tier |
| `problems` | why this version could not go on from these files without losing something. Asked on both sides |
| `close` | from now on *no* process takes a turn in this copy. Model tier: the conversation goes to `.migration/kept/`. Native harness: its closing line. A CLI: stop its processes, and move the session and its entry where the CLI does not look |
| `reopen` | the instance is active here (again): after a rollback, a take-back, or on arrival. Puts everything where the harness looks |

`close` and `reopen` can be repeated, and are repeated after a crash. `can_migrate`
answers with the reason for a harness that has no such object.

Which harness gets one first is open (see the questions). What each still needs:

| | Claude Code | Native harness |
|---|---|---|
| Session | the transcript, and the directory beside it | one directory with relative paths |
| Shared files | an entry in `miragen-instances.json` and in `served.json` | none |
| Credentials beside it | yes, so only named files are ever copied | no |
| Workspace | `locked` posture: one directory, so the files part applies. `engineer`: worktrees, so it refuses | one directory |
| Second copy | `close` moves the transcript away. Someone who made a copy before can still resume it | the closing line |
| Not known | whether the real provider accepts a moved session | whether it is on `main` in time |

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
- If a program or library is missing at the same path, the restore fails. If an open
  file grew meanwhile, it depends on how the file was opened. Opened only for
  appending, the restore succeeds and says nothing. Otherwise it fails with "has bad
  size".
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
- Schedules and triggers of the instance, `loimi` and `bridge` memory, run events and
  audio.
- Forks, and a new name at the target.
- A lease that ends by itself, or an outside authority for the epoch.
- A bundle that waits for a target that is switched off.

## Questions for the owner

1. **Which harness moves first?** Claude Code in its `locked` posture is closest: its
   copied transcript was resumed in the test above, and it is in use today. The native
   harness is easier to move and better protected, but not on `main` yet.
2. **May a bundle wait** outside the two runtimes, for example for a desktop that is
   switched off now? Then the target needs a key that outlives its process, and
   somebody has to say how long a bundle is kept. The same goes for a hub that never
   connects into a cluster (`docs/design/spoke-pull-mode.md`): whatever passes
   through it rests there between two polls.
3. **Is there an authority for the epoch?** With MiraRun as the keeper, a restored
   backup and a dead source can be handled. Without it, a move works between any
   two runtimes. Both can be true, but which one is the rule?
4. **A credential in the conversation itself.** Today it has to be changed before the
   move. Should there also be a way to redact it? Then the moved conversation is no
   longer the same one, and says so.
5. **May the CPU architecture differ?** It is only noted, because a cloud machine
   and a laptop often differ. Files that were compiled would then not run.
