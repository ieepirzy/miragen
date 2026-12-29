# Moving an instance: its files

Status: proposed. Part of #177. [Moving an instance between runtimes](instance-migration.md)
has everything else: who owns the instance, the steps, the encryption, the secrets.

The model tier has no workspace, so nothing here runs for it. This is for the first
harness that has one.

`MIRAGEN_INSTANCE_WORKSPACES`, `/agent/workspaces` unless set, has one directory per
instance. No directory means that there is nothing to carry.

## In the bundle

```
harness/state.json         a small document of the harness's own, up to 1 MiB
files.json                 every path in the workspace: kind, mode, sha256, link target;
                           and every path that stays behind, and why
blobs/<sha256>             file contents, each once
```

`harness/state.json` is for a harness whose instance is an entry in a file that all
instances share. miragen does not look into it. A target that does not know one of these
parts refuses the bundle.

Paths, links and modes are only in `files.json`. The tar has nothing but plain files
whose names follow from it.

## What is carried

Everything in the directory: changes that are not committed, files git does not track,
empty directories, permission bits (not the setuid, setgid or sticky bit).

Not kept: times, owners, extended attributes, the mode of the top directory, comments in
git's `config`, and that two files were hard links to each other (both arrive, as two
files).

**Left out, and listed:**

- Files git ignores, by the rules in the repository they are in. A user's or a system's
  own ignore file does not count, because the target may have another one. Mostly this is
  build output. If one matters, add it to git or copy it.
- Files whose name says that they hold credentials: `.env`, `auth.json`, `.netrc`,
  private keys and so on, and directories like `.ssh` and `.aws`. The list is in
  `miragen/migration/secrets.py`.
- Anything in `.git` that is not in the table below, hooks for example. That includes the
  store of git LFS: its files arrive as they are in the workspace, and git takes them for
  changed until LFS is set up at the target.

If git's history has a file of that name, the entry says so (`still_in_history`): then an
older version of it has not stayed behind. `dump.sql` can be ignored today and have been
committed last year.

**Listed, and carried all the same:**

- A credential file that git tracks. Left out, it would look deleted.
- A credential file in the history, with one commit that has it.
- Content that looks like a key, and an address with a password in git's log. A
  `git pull` from such an address writes it there.
- A value that stands next to a secret in the agent's environment, and whose own name
  does not say secret ([Secrets](instance-migration.md#secrets)).

The bundle is encrypted for one known target, so these do not stop an export. **Only a
credential that the agent has now, in its environment and under a name that says so, does.** It
is searched for in files, in names and link targets, and in everything git has, also inside its
compressed objects.

## Inside `.git`

A table names what may travel, not what may not. It is in
`miragen/migration/repository.py`, and each row has a test.

| | |
|---|---|
| state | `HEAD` and the other `*_HEAD` files, `MERGE_MSG`, `MERGE_MODE`, `index`, `packed-refs`, `shallow`, `refs/`, `logs/`, `info/exclude`, `info/attributes`, `info/sparse-checkout`. So a merge goes on at the target, and a single cherry-pick or revert |
| objects | `<xx>/<hex>` and `pack/pack-<hex>` with a known ending |
| `config` | rewritten: only settings that cannot start a program and hold no password. A setting that is dropped is listed by the ends of its name, as in `url.<...>.insteadof`: what is in the middle can be an address with a password |

The files in `objects/info/` stay behind. git makes them again when it wants them.

**git never runs on the agent's own `.git`.** What the table lets through is copied to a
private directory first, with the rewritten `config`. git and the search read that copy,
and the bundle is made from it. So there is no hook and no setting that could start
something. To switch off
the dangerous settings one by one would not do: there are too many, and a later version
of git can have a new one. The copy needs as much room as the repository, until the
bundle is written.

**That copy holds the whole history, so whoever starts an export deletes it in every
case**, also after a refusal or at the deadline. After a crash nobody can, so miragen
deletes what is left of earlier exports when it starts, before it takes a new one.
Nothing starts an export yet. This is a rule for the change that does.

git still reads a few files from the workspace itself: `.gitignore`, and `HEAD` and
`commondir` of a repository inside this one, to see that it is one. They are looked at
first, because git would wait for ever for a pipe, and reads a file of any size as a
whole. A `.git` that is a file or a link leads git to another place. It stops the export,
unless git ignores the directory it is in. Then it stays behind, and the place it leads to
is looked at in the same way. git starts nothing from there.

**git ends with the export.** At the deadline, and when anything goes wrong, it is killed
with whatever it started. On Linux the system kills it as well when miragen itself is
killed (with `setpriv` from util-linux, which Debian always has). Without that, on a Mac
for example, it would go on then, and could wait for ever for a pipe that somebody made
after the look.

## One state, or none

A copy that never existed is worse than none. git writes objects first and then the
branch that names them. A commit in the middle of an export, which reads one file after
the other, would arrive as a branch without its commit.

So the export notes the name, kind, inode, size and times of everything in the workspace
before it reads the first file, and compares after the last one. That includes what stays
behind. **If anything has changed, it stops and names it.** The instance is at rest then,
so only something that was left running can cause this.

- The bundle is written later. git's data comes from the private copy then. Other files
  are read again, and one with another sha256 stops the export.
- git itself then has to find every object that `HEAD`, a branch, a log, the index or a
  commit names, in the private copy (`git fsck --connectivity-only`). A repository that
  was broken before stops the export as well, and the answer says that. One thing that
  git calls an error is fine: `origin/HEAD` for a branch that is gone at origin.
- Not seen: a program that has a file mapped into memory and writes there. The system
  notes the time of that late. Nor, on a file system that keeps times only to a second or
  two (FAT, HFS+, some network ones), a second write of the same size within that time.

## What stops an export

With the path in the answer:

- A link that points outside the directory, directly or through other links.
- Sockets, pipes and devices. A file with a second name outside the directory (git's own
  objects may have one: a local clone shares them).
- Names that are not UTF-8.
- Worktrees, submodules, repositories that borrow objects from elsewhere, and a pack
  without its index: their data is outside the directory, or cannot be searched. When the
  last submodule is removed, git keeps `.git/modules`. Delete it then.
- A directory that is a git directory without being called `.git`, the workspace itself
  included. git would read its settings. Also a name that some system takes for `.git`.
- **A rebase, a `git am` or a series of cherry-picks or reverts in progress.** Its files
  hold commands and names of programs (`exec` lines, a merge strategy), and git would run
  them at the target when it goes on. Finish or abort it first.
- Something that changed meanwhile, and a repository with missing or broken objects.
  Partial clones are among those.
- Two names inside `.git` that differ only in case or in how an accent is written. In the
  rest of the workspace the target refuses that, when its file system does not tell them
  apart.
- Something over a limit.

The limits are for one capture. A megabyte on the disk can be a gigabyte in memory: a
file of zeros, a file in git that is stored as a difference to another, names in an index
that are stored by what is different from the one before. So whatever git or the search
has in memory as a whole has a limit of its own.

| | |
|---|---|
| Time | 10 minutes for everything |
| What travels | 1 GiB, 100,000 files and directories, 100 levels |
| What is looked at | 1,000,000 files and directories, with those that stay behind; 100,000 names in the list of those |
| git's objects | 1,000,000; 16 GiB unpacked; 16 MiB for one commit or directory |
| A file in the history that is stored as a difference, and the file it is a difference to | 128 MiB. The answer says how to store them as a whole |
| Paths in the history | 2,000,000 to look at, 100 levels, 1,024 bytes; 128 MiB for the directories |
| `config`, each file in `info/`, a `.gitignore` | 1 MiB |
| Any other file in `.git` that is no object: an index, a log | 16 MiB |
| Names in the index | 64 MiB |
| Findings in one history | 100,000 |
| Memory of git, for whatever these do not cover | 1 GiB (Linux) |

When git reaches the limit for its memory, the export always stops. Only `git fsck` gives
that as the reason. After any other command the answer is that git failed, or cannot read
its objects.

## At the target

The listing is treated as hostile, whoever sent it. All the rules above are checked
again. Files are made in a new directory, without following links, and links are made
last. Each file is checked against its sha256, and `config` is read again. When all is in
place the target captures the directory itself, and the result must be the same listing.
