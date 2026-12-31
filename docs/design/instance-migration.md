# Moving an agent instance between runtimes

**Status:** design for #177, tier 1: one instance, between two miragen runtimes.
Third version, after two reviews. The model tier is built in the pull requests
stacked on this one, behind a switch that is off by default. Nothing here moves a
Claude Code, Codex or Grok Build session yet. Files have a document of their own,
`instance-files.md`, in the pull request that carries them.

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
| The instance's run records: usage, idempotency keys, provenance, what a failed turn had before it | `/agent/runs/*.json` | moves, as a copy | the daily budget and launch deduplication read them (C) |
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
| **Credentials in the same home** | `.credentials.json`, `settings.json`; during a turn also `run-tokens/`, with the run token and broker credential it brought (C) | `auth.json` (C) | `auth.json` (C) |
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

The native harness (`docs/design/native-harness.md`) keeps a session in one
directory with relative paths, locks it while it is open, and can close it for
good. That is what a move needs; see "What a harness has to offer".

## The bundle

`miragen/instance-bundle/v1`. Opened, it is a plain tar file:

```
manifest.json              what is in it, by sha256
conversation/history.json  the stored conversation, byte for byte
conversation/runs.jsonl    which run saved what, byte for byte
runs.json                  the instance's run records and their environments
```

A harness with a workspace or a state of its own adds parts (`instance-files.md`).
**A target refuses a bundle with a part it does not know.** So a new kind of part
needs no new format, and is never left behind in silence.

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
The tar has nothing but plain files whose names follow from the manifest, and the
reader computes each expected header and compares bytes. There is no compression, so
there is nothing to expand.

The manifest holds:

| Field | |
|---|---|
| `purpose`, `tier` | `move` and `instance-state`. A fork would be another purpose |
| `migration_id`, `created_at` | both from the suspend |
| `instance` | name, `uid`, the epoch offered, and every earlier holder |
| `source`, `source_runtime_id` | miragen, pydantic-ai and Python versions, OS and architecture |
| `grant_key` | the public key that the grant must be signed with (below) |
| `requirements` | harness, format of the conversation, and what the target must have (below) |
| `environment` | the environment ids and hash that the last launched run recorded, copied. They say what was asked for. What the agent runs is in `requirements` |
| `left_behind` | every kind of state that stays, and why |
| `to_look_at` | what a person has to look at before the move (see Secrets), at most 1,000 names. Empty until the change that exports an instance fills it |
| `parts` | name, sha256 and size of each part |

A record or field that the target's version does not know is refused, at every
level, unless its value is null.

An environment's hash cannot stand in for `requirements`. An agent runs the profile
it was started with, and when a launch names an environment, miragen and the spoke
compare the two on a few fields only: the spoke on the model
(`spoke-pull-mode.md`). So the target compares profiles.

### Always encrypted for its target

Every address that miragen's drivers hand out for an agent is `http://`. miragen
adds no TLS of its own. So **the export encrypts the bundle for the one import it
is meant for, and there is no way to get it unencrypted.**

1. The target's **check** makes an import id and a key pair, and answers with the
   id and the public key. The private key stays in that process's memory. It is
   deleted when the import claims it, when a new check for the same instance comes,
   after an hour, or with the process.
2. The **export** takes that answer and encrypts for the key. The import id travels
   beside the encrypted part, in the clear.
3. Only that process can open the result, and only once. After a restart, or for
   another target, the driver checks and exports again. The bundle inside is the
   same one, with the same id.

**An import that is sent again is recognised by its import id**, since the key is
gone by then. The target answers with the acceptance it gave, and opens nothing.

**While an import is `importing` or `prepared`, a check for that instance is
refused**, with the import id in the answer. A check needs only the internal token,
and nobody with only that should be able to disturb an import that has begun. Before
that they still can: a new check deletes the key that the last one made, and the
bundle on its way then opens nowhere. That costs another export and nothing else.

The construction is HPKE (RFC 9180) as the `cryptography` package has it since
version 47: X25519, HKDF-SHA256 and ChaCha20-Poly1305, one message. Nothing in it
is our own. Its `info` input names the bundle, the move, the import and both
runtimes, so a result meant for one import does not open as another. miragen gets
`cryptography` only through `pyjwt[crypto]` today, in whatever version that brings.
The pull request that encrypts declares `cryptography>=47` itself.

HPKE's one message is held in memory as a whole. An agent's container often has
512 MB, so v1 stops at 64 MiB for all parts together, looked at before anything is
built. That is plenty for conversations. A workspace needs more, in pieces; that is
decided with the first harness that has one.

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
| Target | opened: `.migration/incoming/<instance>/`, readable like every conversation | the agent's user, and so the agent's tools | moves into place at activation; at a discard; at the next start if the import was not finished; 24 hours after it was prepared |
| Old copy at the source | `.migration/kept/<instance>/` | the same | when an operator deletes it (below), or when the instance has moved back and is active |

**A bundle goes from one runtime to the other and nowhere else** in v1. It may not
wait in a control plane, an artifact store or a bucket. Its key lives in one process
of a target that is running, so nobody could open it later anyway. Later it may
wait, encrypted, for at most 24 hours, for a machine that is switched off or a hub
that never connects into a cluster. That needs a key that outlives the process.

**`.migration` stays on its volume.** It holds conversations of instances that have
left, and signing keys. miragend's file API neither reads nor writes in it. Its
`export_agent` packs an agent's whole directory, and a copy must not run what the
original may not run:

- **Moved away:** the record goes along, and the copy refuses the instance as well. There
  is no key in such a record. The kept conversation does not go along, and the archive
  lists `.migration` under `skipped`, with the reason. All these records together may have
  16 MiB, since the agent can write as many as it likes.
- **In the middle of a move, or unclear:** there is no export. The answer (409,
  `instance_moving`) names the instances, five at most, and what each waits for.
- **Runs here:** no record goes along. In the copy it is another instance, which has never
  moved.

The daemon looks for links before it reads what an agent can write to, and exports nothing
if there is one. That includes `histories/` itself, also of an agent that has never moved.
Before, such an archive was made without any conversation, and nothing said so. It is the
same when miragend may not look into `histories/`.

The agent can swap a directory for a link between two looks. So miragend reads all of this
through `safe_fs`, which opens one directory after the other and follows no link.

**miragend and the agent can be two users.** The records that an export needs can be read
by everybody. Those with a key in them cannot, and there is no export then anyway.

An archive gets its name when all of this has been checked a second time, after it was
written. If miragend is killed before that, a hidden file `.<agent>-<id>.unchecked` stays
in `exports/`. No import takes it, and **nothing ever removes it**: it has the agent's
files in it, so delete it when no export is running.

`import_agent` takes records of the first kind. It leaves out those of instances that ran
where the archive was made, and what only says something about the original: its runtime
id, receipts, carried run records, locks. It refuses an archive with a conversation in
`.migration`, or with an instance in the middle of a move. An older miragend packs all of
`.migration` and takes any of it, so **miragend is updated before the agents**.

### Redaction

A run's captured conversation (#289) leaves the runtime to be read by people, so
it is redacted first, and secrets and personal data are replaced. A bundle is not
that. It goes to a runtime that takes the first one's place, and an agent that
goes on from a redacted conversation goes on from another one. So **a move changes
nothing, and refuses when a credential that is in use is in the way** (see
"Secrets"). Personal data travels, as it must, and is one more reason to encrypt.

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
new field is in none. The answer names each field that differs. One hash of the
whole profile (`profile_canonical_sha256`, #313) ties a run to a profile and does not
say what is different, so it is not used here.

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

**A record with a private key in it** (`suspended`, `importing`, `prepared`) **is for the
agent's user alone. `active` and `handed_over` can be read by everybody**, like the
conversations beside them: miragend can be another user, and has to see that an instance
has moved. A record that loses its key is written as a new file and renamed into place, so
no file with a key in it is readable for others at any moment.

Every way to start work for an instance goes through one function, `enter` in
`miragen/migration/gate.py`: turns, launches, schedules, rotating and deleting an
instance, and an approved call that runs after its turn. (`POST /runs` with a history
and no instance belongs to `default`.) The function

1. takes the instance's lock, a lock file that every process on the volume shares: any
   number of turns together, but none beside a step of a move;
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
lock:** stop the old process, then start the new one.

The lock also needs a file system where `flock` works between all processes that use
the volume, in one container or in several. Every local Linux file system has that, and
NFS from version 4 on. On some other network file systems each machine has locks of its
own, and miragen cannot notice. Where `flock` fails or does nothing, no move begins.

**Whoever takes a lock looks afterwards if the file is still the one at its path**, and
if not, takes the one that is there now. A lock on a deleted file is one that nobody else
sees, and only the side that takes it can notice: a deletion can come after it has opened
the file and before it has the lock, whatever the side that deletes looks at. Nothing
deletes a lock file yet. So there is one empty file for every name that was ever used,
also after `DELETE`, and a name of its own for every launch makes one each. They cost
nothing but their names. A later version may delete them, with the exclusive lock held,
once no version without this check can still run on the volume.

**The lock keeps work and a step of a move apart, not work and work.** Two processes on
one volume can run the same instance at once, as they always could. And work that found
no lock is known to its own process alone. That can be for a moment only, when a process
has no file descriptor left. Then a second process on the volume, as in a rolling
restart, can begin a move beside it, and the turn is not in what moves. So a step of a
move also has to compare the conversation with what was exported, as the release does.

**The other harnesses also work between turns.** Codex and Grok Build compact a session,
Codex runs whole turns when it rotates, Grok Build can start a session ahead of its turn,
and Claude Code keeps its process, with what runs in it, for a while after a turn. None of
that goes through the function. They do not move yet; what makes them movable has to close
this.

### An instance that has never moved

It has no record, and nothing is different for it or its caller. What is new on its
volume is one empty file, `.migration/locks/<instance>.lock`, from its first turn on.

**No volume, a full one, one that is read-only or belongs to another user, and one
without locks stop nothing that ran before.** The work goes on without the lock, as it
did before there was one. The log says so once, and no move can begin there. The
function waits for the disk, not for the lock. If `histories/` is a volume of its own
that hangs, a run without history now hangs as well, and before it did not.

The other side of that: **when a volume is gone, or nobody can look into it, so is the
record on it.** An instance that had moved away then looks like a new one and starts
with an empty conversation.

### When the function refuses

The answer has the reason (see "What a caller is told"), and so has the log, also for a
schedule, which has no caller. The ways out:

| The answer says | Why | What a person does |
|---|---|---|
| is being moved | `suspended`, or a step is running | wait, or roll the move back. If a step never ends, the answer has the path of the lock: look which process holds it |
| has arrived here and may not run yet | `importing`, `prepared` | activate it with the source's grant, or discard it |
| has moved to runtime X | `handed_over` | use it there. If X is lost for good, copy the conversation out under a new name; the answer has the path. That is a fork, with an identity of its own |
| the record is damaged | it is, or a newer version wrote it | run that version again. If it is not that, find out where the instance is, and only if it is nowhere else, move the file away: then it runs here |
| the record is gone, and it has moved before | somebody deleted it, or restored half a backup | find out where it is. **If another runtime has it, or may have it, leave everything as it is**: what lies in `.migration/` is all that still stops it here. If no runtime has it, do what the answer says next. It names each place where a conversation of it lies now, and the person looks which is the right one: it also has the earlier turns. The newest can be a short one that an older version began, and an import writes the file anew, so dates can mislead. The right one goes to its place, with what its runs saved (`runs.jsonl`), and everything else out of `histories/`. Nothing is deleted. The answer is made from what is there, so it stays right when it is read again after each step |
| its record says that it runs here, and something is in `incoming/` or `kept/` that the record does not speak of | half a backup: a record from before a move, beside what the move left. Or somebody moved files | the same, for these two places |
| an older version began another conversation | miragen was rolled back in between | look at it, and say so: then it goes to `.migration/seen/` (until there is a route for it, move it out of `stray/`) |
| miragen cannot see if it may | the disk, or files of another user after a restore | repair that and delete nothing. An instance that never moved runs meanwhile. Only if `.migration/` itself cannot be looked into does nothing here run, since nobody can tell which ones those are |
| a link or a file is where `.migration/` or one of its directories belongs, `locks/` and `carried/` too | it is not from miragen | nothing here runs, since nobody can tell what has moved. Find out what it is. If an instance here has ever moved, the directory has to come back. If not, move it away |
| the record of the run is gone (an approved call) | the store keeps only so many runs (200, if nothing else is set), and only the record says for sure which instance asked. What Codex and Grok Build do between two turns has no record and names the instance itself | deny it and start the run again. Where nothing has ever moved, the call runs as before. While it waits or runs, no instance can be suspended, since it could be for any of them |
| its lock cannot be taken | it has moved before, and the volume is read-only, full or without locks now | repair the volume. If the answer is a 503, try again: the lock file is deleted at every try, or there is no free file descriptor |

**A record counts only if all of it is there and fits**: each state has all of its own
parts and none of another, the acceptance and the grant are about this instance, this
move and this bundle, and the grant's signature is right. A receipt beside `handed_over`,
with which the old copy is deleted, is the target's "active" for this very import. Anything
else is damaged. So is a file that is a link, a pipe or larger than 1 MiB.

### Going back to a version without this

It ignores `.migration/`, so it runs every instance under its name:

| Record | What the older version does |
|---|---|
| none, or `active` | the same as before |
| `suspended` | goes on with the conversation, which is in place. The move is lost, not the turns |
| `handed_over`, `importing`, `prepared` | starts an **empty** conversation under the name, beside the one in `.migration/`. For `handed_over` that is a second agent while the first one runs elsewhere |

So finish or roll back every move first, and take the triggers of instances that have
moved away out of the profile. Afterwards the newer version still has the records and
refuses as before.

A version that has the function but does not know a field in a newer record takes that
record for damaged. So it refuses the instance, also an `active` one, until the newer
version is back. A new field needs this sentence in its release notes.

### A conversation out of sight

A conversation lies where miragen looks for it only on the side that may run it:

- At release the source moves it to `.migration/kept/`, **before** it writes that it
  has handed over.
- At the target it stays in `.migration/incoming/` until the grant is there.

So a lost record does not wake a second copy. When there is a conversation in
`.migration/` and no record for it, the name is refused until an operator has looked.

**Files first, then the record**, also when an import is undone or an old copy
deleted. After a crash in between, the record says where the conversation belongs,
and whoever takes the lock next puts it there first.

When an instance comes back, the old copy in `kept/` is out of date, and goes after the
record has been written. Until then the record has the sha256 of what may go
(`replaced`). Without that a copy in `kept/` beside an `active` record is something that
nobody can account for, and the instance does not run.

**A kept copy is never overwritten, by anything.** An older miragen, or a reverted
one, does not know these rules. Where it finds no conversation it starts an empty one
under the same name. The record has the sha256 of the instance's own conversation, so
the next start of the new version sees that this is another one. It moves it to
`.migration/stray/<instance>/<time>/`, and refuses every step for the instance until
an operator has looked. `status` says what is there. Only the operator deletes it.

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

**Whatever a side signs or answers leaves only after the state it rests on is safely
on the disk** (`fsync`, of each file and its directory). That goes for all of them:

- the acceptance, after `prepared`: lost, nobody could ever run the instance;
- the grant, after `handed_over`: lost, both sides could run it;
- the receipt "dead", after the discard: lost, the target could still activate after
  the source has taken the instance back;
- the receipt "active", after `active`: lost, the source's copy could be deleted while
  the target has forgotten that it started.

A process can die after it has written a record and before that is safe. So a step that is
asked for again first makes sure of everything that the last one can have changed, and so
does `status` before it shows what was signed.

**When a target accepts an import.** Only if the name is unused there: no record, no
conversation, nothing in `kept/`, `incoming/` or `stray/`. Or if its record is
`handed_over`, with the same uid and a lower epoch: the instance comes back. Anything
else under that name is another instance, whose only copy may be the one kept here. A
receipt of an earlier import is no obstacle: after a discard the same target can be
tried again, with a new import id.

**When a source accepts an acceptance.** Only if it names this suspend and the last
bundle that was exported, **and the conversation still has the sha256 that it had in
that bundle**. An older miragen may have added a turn in between, which would
otherwise be lost without a word. Then the source refuses, and the driver exports
again.

**Every step can be repeated after a lost answer, and gives the same answer.** For
that, each side keeps what it has signed, and `status` shows it again: the target its
acceptance while the import is prepared, the source its grant for as long as its
record says `handed_over`, and the target its receipts in
`.migration/receipts/<instance>/<import id>.json`. A receipt outlives the record of
its import. Without that, a receipt lost on the way would leave the source waiting for
ever. Suspend and rollback carry the migration id, so a late copy of a request cannot
stop another move.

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

- **Suspend** refuses while a turn runs, and while an approval that is not tied to a turn
  (`approval_delivery: async`) waits for an answer or its call runs. It waits for nothing
  and kills nothing.
- **A suspend ends by itself** after 30 minutes (`MIRAGEN_MIGRATION_SUSPEND_MINUTES`).
  There is no timer: the next turn or request that comes after it, and finds the
  instance not released yet, rolls back first, under the lock. A driver that has
  died so blocks an instance for half an hour and not for ever. Only a conversation that an
  older version began comes first: until an operator has looked, nothing changes.
- **Rollback** works until release. It deletes the key, so a prepared copy can
  never start. After release it is refused.
- **Discard** at the target first sets the record back to `importing`, from which
  nothing can activate it. Then the files go, the target signs "import X is dead",
  and the record goes last. For an instance that was coming back it does not go: the
  `handed_over` record from before the import returns, and the kept copy is still there.
- **A prepared import that nobody uses is discarded** after 24 hours
  (`MIRAGEN_MIGRATION_PREPARED_HOURS`). It holds private text and blocks the name.
  Discarding is safe at any moment. miragen looks when it starts, and every hour.
- **Taking back** after release needs that receipt. With it the source knows that its
  grant can never be used, and is `active` again under a *new* epoch.
- **If the target is lost for good** before it activates, there is no receipt, and
  nobody runs the instance. The source still has the conversation. In v1 a person
  has to copy it out by hand, and what goes on from it is a fork, not this instance.
- **Deleting the old copy** needs the target's receipt "import X is active", since
  until then the source may have the only complete copy. The conversation goes. The
  small record stays, so a late caller is still told "moved", and not given an empty
  conversation. The name stays taken for everything but this instance coming back.
- **Moving back** to a runtime that had it works. The old copy there is deleted at
  activation.

The receipts are signed with a key that the target makes for the import and names in
its acceptance. It signs one of the two, never both.

### What a caller is told

| State | Answer to a turn | |
|---|---|---|
| `suspended`, a step that is running, or a process without a free file descriptor | 503 with `Retry-After`, code `instance_suspended` | nothing ran; try again |
| `importing`, `prepared` | 409, code `instance_waiting` | nothing ran. It needs the source's grant, and nobody sends turns here before that |
| `handed_over` | 409, code `instance_moved`, with the new runtime's id | final |
| any, while an operator has to look: a stray conversation, a record that is gone, damaged or cannot be read, a lock that cannot be taken, a move past its time | 409, code `instance_unclear`, with the reason | nothing ran. A person has to look, and then send it again |

`GET /history` answers the same way, except while the instance is only suspended: then all
of the conversation is still here, and can be read. `GET /instances` has a `migration`
field for every instance that has ever moved, also for one that has left: its state, its
epoch, and the answer that a turn would get.

The difference matters to the spoke, which settles a 4xx as rejected for good. It
leaves a turn that got a 5xx open, and the hub offers it again. (Only a kind that
may be sent once at most is settled `uncertain` after a 5xx. No such kind reaches
an instance's turns.) So what waits for a person must not be a 503, or the hub would
offer the turn for ever. A launch whose idempotency key is known already is answered
with its first run in every state, since nothing runs. The spoke passes the agent's
message on, up to 900 characters, so the hub also has where the instance went. It takes
long names and paths for keys and blanks them. So the message has the first 12 characters
of an id and `<name>` in a path; the whole id is beside it in the agent's answer.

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
or two processes on each, turns, crashes, lost records, an older miragen in between,
and messages that arrive late, twice or never. It visits every state these can lead to
and asks:

- **S1**: can two hosts run the instance at once?
- **S2**: is there a state from which no host can ever run it again?
- **S3**: can a finished turn be missing where the instance goes on, or a conversation
  be gone that nobody has looked at?
- **S4**: is an epoch given out twice?

As written here, all four are "no". **When a record is lost, only S1 and S3 are
claimed.** A grant that is lost with its record is gone for good (S2), and a side that
has forgotten its record starts counting again (S4).

Each rule is a field of `Rules` in that file. The test turns one off at a time and
expects the answer to change:

| Rule | Field | Without it |
|---|---|---|
| every change of a record is under the lock | `every_change_locked` | S1: rollback and release at once |
| a turn locks first, then reads the record | `lock_before_read` | S1 |
| no overlap with a version without the lock | `lockless` | S1 |
| an import holds the lock until `prepared` | `import_holds_lock` | S1: another process's start undoes it |
| the source's conversation goes out of sight at release | `aside_at_release` | S1 when the record is lost |
| the target's stays out of sight until the grant | `staged_until_active` | S1 when the record is lost |
| a conversation in `.migration/` without a record: refused | `unknown_refused` | S1 when the record is lost and an older version ran |
| a kept copy is never overwritten | `kept_never_overwritten` | S3 when an older version ran |
| an acceptance of an earlier suspend is refused | `acceptance_names_suspend` | S4: a turn between the two suspends is lost, too |
| an acceptance of a bundle that is out of date is refused | `acceptance_names_bundle` | S3 when an older version ran |
| `handed_over` is written before the grant leaves | `record_before_grant` | S1 |
| one grant for each suspend | `one_grant` | S1: two targets |
| the grant names one import | `grant_names_import` | S1 |
| an import id is used once | `import_id_once` | S1: a dead import comes back |
| a discard first sets the record back to `importing` | `discard_marks_first` | S2: the grant arrives in the middle, and activates an empty instance |
| the files of a dead import go before its record | `files_before_record` | S1: it wakes when its record goes |
| a dead import leaves a receipt | `dead_receipt` | S2 |
| the receipt is signed before the record goes | `dead_before_record_goes` | S2: a crash in between |
| receipts are kept | `receipts_kept` | S2 when messages are lost for good |
| each side shows again what it holds | `shown_again` | S2 when messages are lost for good |
| the old copy goes only after the "active" receipt | `active_receipt` | S2 |
| taking back gives a new epoch | `new_epoch_on_return` | S4 |

What it does not show:

- It is a model of the rules, not of the code. `test_handover_every_order.py` compares the
  two: it runs the real steps in every order on two volumes, with one process on each, and
  lets it die before and after every write. Every state that comes out has to be one of the
  model's, and S1 to S4 are asked of the code as well. That covers a move with one and with
  two imports, and one with an older version in between. With lost records only S1 and S3
  are asked. There, taken back, there again and home is one way and not every order: at each
  station every request, also a late one, with a crash before and after every write, and then
  a start. A second process has tests of its own.
- It knows one instance. That another one with the same name is refused is for those
  tests as well.
- It takes every write as durable at once. What a power cut can undo is for the rule
  above, that nothing leaves before its state is on the disk.
- Three rules can be switched off in it and no question notices: that the small record
  stays after the old copy is deleted, that an import is refused when something unknown
  lies in `kept/` or `incoming/`, and that the receipt "active" is kept. Neither does one
  notice when a discard drops the earlier `handed_over` record. The tests of the code
  check these four.
- Nothing in it needs the comparison of epochs at an import: the single grant is what
  keeps two sides from running. The comparison stays, for an observer outside.

### What this cannot prevent

- **Copied volumes.** Two runtimes started from one disk image have the same id
  and the same records. Restoring an old backup of the source brings back a
  record from before the move. Neither can be seen from inside. Whoever restores
  a backup has to check. MiraRun can notice it (below).
- **A dead source.** Without its answer nobody can release. This is on purpose:
  "dead" and "not reachable from here" look the same. The spoke's `deleted` is no
  proof either: a pod that was removed by force counts as gone although its machine
  may still run it (`spoke-pull-mode.md`). Automatic takeover needs a lease that ends
  by itself, held by a third party.
- **An older miragen in the middle of a move.** While an instance is suspended, its
  conversation is in place, for the rollback, and an older version goes on with it.
  Such a turn is not lost: the next export has it, and an acceptance from before does
  not count. In the middle of an activation or a take-back the conversation is in
  place as well, before the record says so. **Before going back to a version without
  the check, finish or roll back every move.**
- **The agent itself.** Its tools run as the same user as miragen. One with a shell
  can read what is in `.migration`, change a record, or copy its own conversation.
- **Effects outside.** A tool that started something in the outside world, or a
  background process a tool left running, does not know about epochs.

## Files

The model tier has no workspace. For a harness that has one, `instance-files.md` says
what travels, what stays behind and is listed, and what stops an export. That document
comes with the code (#318).

## Secrets

**What is promised: the bundle adds no credentials of the agent's own.** The
manifest has the *names* of what the target must have. The values are bound again
at the target.

**What is not promised: that the bundle is free of secrets.** A conversation or a
file can contain anything that a command printed or a person pasted. Encryption
covers the way. **At both ends, protect what was in a bundle like the workspace and
the conversation themselves.**

**Live values stop an export.** The values that the agent has now, in variables whose
name says that they are secrets, are searched for in every part. "Searched" means the
whole value and each secret in it: the entries of a list, strings in JSON, a password
in an address, the lines of a private key. A variable that ends in `_FILE` counts with
what the file holds. The rules are in `miragen/migration/secret_parts.py` (#316).
**This check finds secrets by their names. A key under a name that does not say so is
not found.**

- **The whole value stops an export, and so does a part whose own name says secret**
  (`client_secret`, `password`, `client-key-data`) or that has no name of its own. Nobody can
  accept such a hit. **The way on is to change that credential**, and the answer says
  which variable it is. The old value is then no longer live. The conversation is not
  changed for it.
- **A part with another name next to a secret does not stop it.** It can be anything: a
  tenant's id, which nobody can change, or one more key. A hit is listed in the answer,
  by variable and name (`X_KEYS: 'laptop'`), never the value. It belongs in the manifest
  as well (`to_look_at`). The person looks whether it is a secret, and changes it if so.
- **The address of a webhook** stops an export when it has something long in it. A short
  one is listed: it can have its key in a short piece or in the host, or be public. Only
  one on this machine (`localhost`, `127.*`, `[::1]`) is left out.
- Some values are not searched for: under 12 characters, plain words, a list written in
  a way that the search does not know. The answer names every such variable, with the
  name inside the value where it has one: `SITE_COOKIE: 'consent'`.
- Some parts next to a secret are not worth a line and are neither searched for nor
  named: the project, the region, the user (a short list in the code, `_HARMLESS`), and
  an address without a user, a query or anything long, unless its name says webhook. So
  a key in the host of such an address, or in a short piece of it, is not found.
- In an address the password is searched for. The part before it, the user, is only
  searched for when there is no password, or one of the known stand-ins (`x`,
  `x-oauth-basic`). A token there in front of another short password is not found; the
  answer names the variable.
- In a variable with an ordinary name, only what opens an address and what a name inside
  the value calls a secret is found (`AccountKey=...`, an `Authorization` header). Any
  other secret there is not found and not named. Neither is one that is encoded or split,
  and neither are credentials that a turn brought along or the model token, which are
  gone from the environment by then.

**What only looks like a credential is listed, and the export goes on.** Private keys,
the usual provider and GitHub tokens, files with a credential's name: the answer says
where and what kind, never the text. The bundle is encrypted for one known target, and
test data can look like a key. The list of shapes is the one that already cleans error
reports (`miragen/observability.py`). #289 brings a longer one. The two should become
one, and this check then uses it.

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
| export, release, import, activate, discard, take back, delete the old copy, say that a stray conversation was looked at | also the operator token | they take the whole state out, bring foreign state in, or decide where an instance lives |

The internal token is shared by everything that talks to the agent, and unless
miragend is set up to isolate its agents, they all have the same one. So it cannot
mean "operator", and it must not be enough to take another agent's state away. For
the same reason `DELETE /instances/{name}`, which needs only the internal token, is
refused wherever a turn is: 503 or 409, with the same codes.

**The agent's environment has only the sha256 of the operator token**,
`MIRAGEN_MIGRATION_OPERATOR_SHA256`. The agent's own tools can read their
environment, and so learn nothing they could use. The token must be random and long
(`openssl rand -hex 32`), or its hash gives it away. The name has none of the words
that the spoke refuses in a pod's environment, so an agent on a spoke can get it from
the `env` of its pod template. A template can be for one named agent alone
(`spoke-pull-mode.md`), so this need not be the same for all.

With the switch on and either of the two missing, the routes answer 503. There is no
open mode.

## Events

Each step writes one line to miragen's log, on the side where it happens, with the
names from #177: `migration.suspend.completed`, `.export.completed`,
`.import.started`, `.restore.completed`, `.cutover.started`, `.completed`, `.failed`,
`.rolled_back`, and `.discarded`, `.taken_back`, `.stray_found`. Each has the
migration id, instance, uid, epoch, both runtime ids and the tier, and never any
content. The records decide; a line can be missing after a crash.

`migration.requested` and `.transfer.started` belong to whoever drives the move.

## What a harness has to offer

So that the next harness is a small change, the steps of a move ask one object for what
depends on the harness (`Keeps` in `miragen/migration/state.py`):

| | |
|---|---|
| `parts` | the names that the parts have in a bundle. The conversation itself is the first: it goes out of sight first and comes back last |
| `slots` | for each part of an instance, a `Slot`: the place where the harness looks for it |

A `Slot` can do three things:

| | |
|---|---|
| `sha256` | of what is there now, or nothing. By this the steps tell if it is what a record speaks of |
| `hide` | takes it out of the harness's sight, to a place in `.migration/` |
| `put` | brings it back from there |

`hide` and `put` never write over something. If the process dies in the middle, the part
is in one of the two places, and the next step does the rest. For the model tier each part
is a file, and `hide` and `put` rename it.

A harness that keeps an instance as one entry in a file that all instances share has a slot
for this entry: `hide` writes the shared file without it, `put` writes it into the file
again, with the paths made for this runtime. In the bundle that is `harness/state.json`.

Three more things depend on the harness and come with the first one that has sessions of
its own: the name of the stored form, which the target must have too; why this version
could not go on from these parts without losing something, asked on both sides (`suspend`,
`import` and `activate` already take such a list of problems); and the end of the
instance's processes at `suspend`. The native harness has a closing line besides.

`can_migrate` answers with the reason for a harness that has no such object.

Which harness gets one first is open (see the question at the end). What each still
needs:

| | Claude Code | Native harness |
|---|---|---|
| Session | the transcript, and the directory beside it | one directory with relative paths |
| Shared files | an entry in `miragen-instances.json` and in `served.json` | none |
| Credentials beside it | yes, so only named files are ever copied | no |
| Workspace | `locked` posture: one directory, so the files part applies. `engineer`: worktrees, so it refuses | one directory |
| Second copy | `hide` moves the transcript away. Someone who made a copy before can still resume it | the closing line |
| Not known | whether the real provider accepts a moved session | whether it is on `main` in time |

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

**The runtimes' records are the rule for who owns an instance.** MiraRun keeps the
placement, and miragen's record is what stops a second copy when that placement is out
of date. MiraRun may store the highest epoch it has seen for each uid, only to notice a
restored backup.

An agent on a spoke cannot take part in v1. The spoke makes the pod's internal token
and keeps it, the hub never connects into the cluster, and the spoke passes on turns
and not migration steps. It takes the waiting bundle above, and a kind of delivery
for each step.

If two copies of a conversation go on, one of them is a fork. A bundle says `move`, and
nothing but its grant can start it. How a side question, a fork, a rotation and a move
differ belongs in the document of the shared snapshot (#285).

## Tier 2: a process tree with everything in it

CRIU could stop a live Claude Code process with a background job and start it again on
the same machine. Its images hold every secret in plain text, and nothing in CRIU stops
a second restore, so it needs the handover above as well. What was tried, and what needs
two real machines, is on
[#249](https://github.com/ieepirzy/miragen/issues/249#issuecomment-8168023977).

## Not in v1

- Claude Code, Codex and Grok Build sessions, and the native harness.
- Agents on a spoke.
- Schedules and triggers of the instance, `loimi` and `bridge` memory, run events and
  audio.
- Forks, and a new name at the target.
- A lease that ends by itself, or an outside authority for the epoch.
- A bundle that waits for a target that is switched off. Later: encrypted, at most 24
  hours.
- Deleting the only copy without the target's receipt.
- Redacting a conversation. A credential in it is changed instead.

The CPU architecture may differ: it is noted, and nothing in v1 is compiled.

## Question for the owner

**Which harness moves after the model tier?** Claude Code in its `locked` posture is
recommended: its copied transcript was resumed in the test above, and it is in use
today. The native harness is easier to move and better protected, but not on `main` yet.
