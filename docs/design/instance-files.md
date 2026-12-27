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
  `miragen/migration/secrets.py`. If git's history has such a file as well, the entry
  says so, because the file has not stayed behind then.
- Anything in `.git` that is not in the table below, hooks for example. That includes the
  store of git LFS: its files arrive as they are in the workspace, and git takes them for
  changed until LFS is set up at the target.

**Listed, and carried all the same:**

- A credential file that git tracks. Left out, it would look deleted.
- A credential file in the history, with one commit that has it.
- Content that looks like a key, and an address with a password in git's log. A
  `git pull` from such an address writes it there.

The bundle is encrypted for one known target, so these do not stop an export. **Only a
value that the agent has now, in its environment, does.** It is searched for in files, in
names and link targets, and in everything git has, also inside its compressed objects.

## Inside `.git`

A table names what may travel, not what may not. It is in
`miragen/migration/repository.py`, and each row has a test.

| | |
|---|---|
| state | `HEAD` and the other `*_HEAD` files, `MERGE_MSG`, `MERGE_MODE`, `index`, `packed-refs`, `shallow`, `refs/`, `logs/`, `info/exclude`, `info/attributes`, `info/sparse-checkout`, the state of a merge, rebase or cherry-pick in progress |
| objects | `<xx>/<hex>` and `pack/pack-<hex>` with a known ending |
| `config` | rewritten: only settings that cannot start a program and hold no password. A setting that is dropped is listed, without the part of its name that could be an address |

The files in `objects/info/` stay behind. git makes them again when it wants them.

**git never runs on the agent's own `.git`.** What the table lets through is copied to a
private directory first, with the rewritten `config`. git and the search read that copy,
and the bundle is made from it. So there is no hook and no setting that could start
something, and nobody can change an object between the search and the copy. To switch off
the dangerous settings one by one would not do: there are too many, and a later version
of git can have a new one. The copy needs as much room as the repository, until the
bundle is written.

git still reads three kinds of files from the workspace itself: `.gitignore`, and `HEAD`
and `commondir` of a repository inside this one, to see that it is one. They are checked
first, because git would wait for ever for a pipe. It starts nothing from there.

Files outside `.git` are searched and hashed in one reading. When the bundle is written
they are read again, and one that has changed since stops the export.

## What stops an export

With the path in the answer:

- A link that points outside the directory, directly or through other links.
- Sockets, pipes and devices. A file with a second name outside the directory (git's own
  objects may have one: a local clone shares them).
- Names that are not UTF-8.
- Worktrees, submodules, repositories that borrow objects from elsewhere, and a pack
  without its index: their data is outside the directory, or cannot be searched.
- A directory that is a git directory without being called `.git`, the workspace itself
  included. git would read its settings. Also a name that some system takes for `.git`.
- **A rebase in progress whose list has `exec` lines.** They are commands, and
  `git rebase --continue` would run them at the target. Finish or abort the rebase first.
- Two names inside `.git` that differ only in case or in how an accent is written. In the
  rest of the workspace the target refuses that, when its file system does not tell them
  apart.
- More than 1 GiB, 100,000 files and directories, 100 levels, or 5 minutes of git's work.
  More than a million git objects, 16 GiB of them unpacked, a commit or directory object
  over 16 MiB, or more than 1 MiB of settings.

## At the target

The listing is treated as hostile, whoever sent it. All the rules above are checked
again. Files are made in a new directory, without following links, and links are made
last. Each file is checked against its sha256. `config` and the list of a rebase are read
again. When all is in place the target captures the directory itself, and the result must
be the same listing.
