# graph-exec

Run a graph of tool calls in one model turn and return one short result.

An agent usually spends a whole model request on each tool call. When the next
calls are already known (search, then read what was found, then look at the
log), the model can send them together: `graph-exec` checks the graph, runs what
can run side by side, waits where something depends on something else, and
returns one filtered text.

The package has no dependencies and knows no particular agent. The host gives it
a `Dispatcher` that runs one call. An [MCP server](#mcp-server) is included for
harnesses that cannot be a host. Why it is built this way:
[docs/design/graph-exec.md](https://github.com/ieepirzy/miragen/blob/main/docs/design/graph-exec.md).

## A graph

```json
{"nodes": [
  {"id": "files", "tool": "search", "args": {"pattern": "def main", "files": true}},
  {"id": "read", "tool": "read", "each": "files", "args": {"path": "{{item}}"},
   "filter": [{"head": 40}]},
  {"id": "notes", "tool": "read", "args": {"path": "README.md", "limit": 40}}
]}
```

| Field | |
|---|---|
| `id`, `tool`, `args` | the call. `{{id}}` in an argument is all of that node's output, `{{id.a[0].b}}` a value in its JSON output. A string that is only a reference keeps the value's type. `\{{` is a literal `{{` |
| `needs` | nodes that must be over first. Nodes referred to are needed anyway |
| `each` | a list, or a node id (`files`, `files.items`): one call for each item or line, with `{{item}}` in `args`. At most 16: a longer list is refused, and nothing of it is run |
| `when` | `ok` (default): every needed node succeeded. `failed`: one of them failed, timed out or was cut off; a denial is none of these. `always` |
| `filter` | in order, on the output of each call that succeeded: `{"grep": "regex"}`, `{"head": n}`, `{"tail": n}`, `{"json": "a[*].b"}`. The first three take lines, or after `json` the items of its list. The lines of a JSON output can be looked at, but are not passed on: put `json` first. A path with several `[*]` gives one list |
| `show` | whether the output is in the result. Default: yes, unless another node uses it. What a call that went wrong said is always shown |
| `timeout_s` | for the whole node, from its first call, up to the host's limit |

A graph is held against the tools' own JSON schemas (names, simple types and
choices) before anything runs. The problems come back together, each with what
to write instead.

## What it promises

- **Same outcome as one call at a time.** A node that may change something runs
  alone, in the order written. Read-only nodes run side by side, but never
  across such a node. The host's tool registry says which tools are read-only;
  a tool it says nothing about counts as changing.
- **Every call is the host's.** The dispatcher gets each call with its final
  arguments, when it is about to run. That is the place for hooks, permission
  rules and the audit. The engine retries nothing and runs nothing ahead.
- **Only a clear success counts as one.** After a failure, a denial or a timeout, the
  nodes that need the call are skipped, with the reason. The others go on. What
  there is, is always returned, also when the host's time runs out: the graph
  stops shortly before that.
- **A node's status is what its call said.** A filter that does not fit leaves a
  successful call successful, so `when: failed` never repeats a change that was
  made. The result then shows the output as it was, and why the filter did not
  fit. What a failed call said is not filtered.
- **A reference gives all of an output or nothing.** If a part is missing (it was
  too long, an item failed or was not run, a call was cut off, a filter did not
  fit), the node that refers to it does not run, and the result says why. The
  output of a single call that failed can be used, with `when`. An output that
  holds nothing (empty, `null`, `[]`, `{}`) is not put into an argument.
- **An output is read as lines or as a list, not first one and then the other.** A
  list on one line passes a line filter whole, so `each` would go over all of it.
  It is refused, and the result says what to write. Where JSON is one line among
  others, a path (`files[*]`) or a `json` after the filter reads all of that line,
  whatever a `grep` before it was looking for: put the `grep` after the `json`.
- **An output cannot hold up the host.** What goes through an output (filters,
  `each`, references, the result text) does so in a thread, one at a time for each
  graph, and on a budget that is counted: about 5 seconds of work, twice what
  three filters over 48 logs of a megabyte need. When it is used up, a node that
  takes something from an output fails before its call is made. If the call was made
  and its filter could not run, the text says "done, output not read" (`unread` in
  `to_dict()`), so that nobody makes a change a second time, and `when: failed` does
  not react to it. One output can have a million characters, and so can its
  structured content; all of a graph together eight times that. Past it a call keeps
  the start and the end of its output, and no other node gets it.
- **A change that was made is named when something failed**, because a model may send
  the whole graph again: the result starts with "do not run again, already done: ...",
  and with "may have been done: ..." for one that was cut off while it ran. If a change
  with `when: failed` or `always` ran after them, it may be there to undo them. Then the
  line is "already done: deploy, rollback; rollback may have undone some of it: look
  before you run any again".
  A node that could not use the output of such a change says so as well, before it
  says what to write instead. Of an `each` that was only partly made, the calls that
  were are named (`s[0]`), not the node: the others are still to be done. What a change
  said is shown, after the other outputs, if the node that was to use it made no call,
  unless `show` is false.
- **Nothing is evaluated.** No expressions, no code. A pattern with special
  characters is compiled and matched in a child process with an empty
  environment, 5 seconds and 256 MB. Where the system cannot limit a process's
  memory (macOS), only the time counts. Four children can run at once in the whole
  process: when four graphs wait for slow patterns, other graphs wait with them.
- **Nothing is left out in silence.** The text has 8,000 characters for all
  outputs, about 2,000 tokens. What does not fit is kept in a file, and the text
  says where, and whether the file has all of it. If the model cannot open files,
  give it more: `Limits(result_chars=40_000)`.
- **An output cannot pass for another one.** The statuses come first, and every
  output stands under a line `== id`. A line of an output that starts with `== ` or
  `[... ` gets a space in front. A file with one output has it unchanged; a file
  with several has the same lines and the same spaces.
- **Same results, same bytes.** The text holds no times or run ids, so it does
  not disturb a prompt cache. One exception: when the outputs of a graph are over
  eight million characters together, the order they end in decides which are cut.
  `to_dict()` has the times, the digest of each call's arguments and what became of
  it: `ok`, `failed`, `denied`, `cancelled` (it never ran) or `unknown` (cut off
  while it ran). Nothing in it comes from an output.

## Use

```python
from graph_exec import DirSpill, GraphError, ToolCall, ToolResult, ToolTraits, run_graph


class MyTools:
    def traits(self, tool: str) -> ToolTraits | None:
        return {"read": ToolTraits(read_only=True, parameters=READ_SCHEMA),
                "write": ToolTraits(parameters=WRITE_SCHEMA)}.get(tool)

    async def call(self, call: ToolCall) -> ToolResult:
        if not await my_gate(call.tool, call.args, parent=call.graph_id):
            return ToolResult("denied", reason="not allowed by the profile")
        return ToolResult("ok", await my_tools[call.tool](**call.args))


try:
    result = await run_graph(what_the_model_sent, MyTools(), spill=DirSpill("/var/lib/agent/spill"))
    print(result.text)
except GraphError as error:
    print(error)  # nothing has run; every problem, and what to write instead
```

What only the host can get right:

- An exception from the gate itself must become `denied` or raise. Never `ok`.
- A call that a person has to approve becomes `denied`, with a reason such as
  "needs approval, call it directly". The result names it with its final
  arguments, so the model can make that call by itself.
- If the turn has limits of its own, pass what is left of them when the graph
  starts: `left=Left(seconds=..., calls=...)`. That is read once. If your turn can
  get shorter while a graph runs, use `GraphRun` and call its `cancel()`: it ends
  the graph and keeps what there is. Cancelling `run_graph` loses it.
- A node has 120 seconds from its first call on, and a graph 600 (`node_timeout_s`,
  `graph_timeout_s`; a node can ask for up to `max_node_timeout_s`). Patterns that
  take nearly their 5 seconds each can keep a thread and a core busy for all of that
  time. Set less if your host cannot have that.
- `Limits(output_chars=...)` above the default needs more memory for patterns
  too: raise `filters.GREP_MEMORY` with it. One call into C goes over at most one
  output, so this is also what the event loop can have to wait for: about a tenth of
  a second for a million characters. Below the default, more outputs are cut. The
  first lines of a cut one that starts with `[` or `{` (`[INFO] ...` does) can be
  shown, but not passed on, because it may be the start of a long JSON text.
- `spill` is called from a thread. With `GraphRun`, end with `await render(run)`.
- `ToolTraits(structured=True)` for a tool that gives structured content. If it is
  missing once (a hook changed the output), the text is not parsed in its place:
  a node that needs a value from it does not run.
- When `call()` is cancelled, end what it started before returning. A call that
  goes on is given up after five seconds or so: the result says so, and the logger
  `graph_exec` names it.

`help_text(limits)` and `input_schema(tools)` give the description and the JSON
schema for the tool the model sees. `GraphRun` has `cancel()`, for a host that
wants to stop a graph and keep what there is.

## MCP server

For a harness that cannot run a graph itself (Claude Code, Codex, Grok Build, ...)
there is an MCP server with one tool, `run_graph`. It cannot call the harness's
own tools. It brings its own, and they only read: `read`, `list`, `search` (needs
ripgrep) and `git` (`log`, `show`, `diff`, `blame`, `status`, `ls-files` and
`branch`, with a fixed list of flags). Commands are off until you allow them one by
one.

```bash
pip install "graph-exec[mcp] @ git+https://github.com/ieepirzy/miragen#subdirectory=packages/graph-exec"
```

```json
{"mcpServers": {"graph-exec": {"command": "graph-exec-mcp", "args": ["--root", "/path/to/project"]}}}
```

"In the folders" below always means those the server reads. If the agent can write
elsewhere too, above `--root` for example, that is for you to know.

Before you switch it on:

- **Install it outside the folders**: an agent that can change the server's own files,
  or its Python, decides what the next start does. It does not start from there. A
  root that has the installation in it, such as `~`, does not work: `pipx`, `uv tool`
  and `pip install --user` all install below it.
- Start it as `graph-exec-mcp`, not with `python -m` in the project, and keep the
  project out of `PYTHONPATH`. It refuses to start if Python looks for modules in the
  folders, but do not count on that: a file that was put there under the name of one of
  its modules runs before the check, at every start, and can switch it off.
- **Copy your harness's read rules into `refuse`** (see below). Secrets are recognised
  by the names of files and folders only.
- Set `time_limit_s` below what your harness gives an MCP call. A graph may take 600
  seconds otherwise, and a node 120, or up to 600 if the model asks for it
  (`timeout_s`). If the harness gives up first, or its HTTP connection drops, nobody
  gets the result, and the programs may run on until that limit. Patterns that take
  nearly their 5 seconds each can keep a thread and a core busy for as long.
- What was too long for a result is kept, of what commands print as well as of files:
  for seven days or longer, or until there is too much of it. Every server with the
  same folders and refused names can read it (see "What it writes").

**The harness sees one call.** Its permission rules, its hooks and its log see
`run_graph` and the graph as text, never the calls inside. A rule like "do not
read `secrets/`" does not reach them. What is allowed is decided here:

- Only files below the given folders, links followed first. Files and folders
  that usually hold secrets (`.env`, `*.pem`, `id_rsa*`, `.aws`, `.git`, ...) are
  refused by name; `REFUSED` in `graph_exec/local/paths.py` is the whole list. No
  such list is complete, and what is in a file is not looked at. Upper and lower case
  are the same, and so are the two ways to store an `ä`. `git show` and `git diff`
  leave these files out too, and say which.
- git never sees the repository's own settings, nor yours: they can name programs
  that it then starts (filters, gpg, a file-system monitor, hooks). It works in a
  private folder with settings of ours and copies of what says where the branches
  are, so nothing is written or locked in the repository. A `.git`, or objects, that
  lead out of the folders are refused. The one exception is a linked worktree, whose
  main repository names it.
- **On Linux 5.13 or later, Landlock keeps git to the repository**: beside the system's
  libraries, the kernel lets it open only the folder with the files, the objects and its
  private folder, whatever is in the repository or happens to it meanwhile. That is a
  second line of defence, not a cage for any program: the loader, which every program
  needs, could still start one that may be read, and cutting a file to a length is not
  covered by the first version of Landlock, the one used here.
- On a system without Landlock, the server says so when it starts, and git runs without
  it. What is known to lead git out is refused then as well, but see "Known limits". With
  `git_needs_landlock = true` there is no git then. If git does not start behind Landlock
  for any other reason, there is no git either, and the server says why: a `git` that is
  a script, or that has its libraries in a folder of its own, does not, nor does any in a
  container that forbids the `landlock_*` calls.
- A command runs only if you put it in the configuration file. That file, the log
  and the cache (see below) cannot be in the folders, nor lead through one by a
  link: the server does not start then.
- `log` gets a line when a call starts (the tool, its arguments) and one when it
  ends (how, and how long it took). While it cannot be written, nothing is run.

```toml
# graph-exec-mcp --config ~/.config/graph-exec.toml
roots = ["/path/to/project"]
refuse = ["*.sqlite", "customers"]     # names, on top of the built-in ones; * and ?
log = "/path/to/graph-exec.jsonl"
time_limit_s = 50                      # below what your harness gives an MCP call
git_needs_landlock = true              # no git where the kernel cannot keep it in (default: false)
result_chars = 8000

[commands.tests]                       # now the tool may change things, and says so
argv = ["pytest", "-q"]
args = ["tests/[\\w/]+\\.py"]          # what may follow: each one has to match, whole
flags = ["-x", "--maxfail=\\d+"]       # the same for what starts with "-"
```

Before you allow a command:

- It runs what the repository says: `pytest` runs its `conftest.py`. So whoever can
  write in the repository can then run code here, as the user the server runs as.
  That code can read what this user can, refused files and the server's token
  included.
- Its program is looked up once, when the server starts. If the `PATH` does not find
  it, or finds it in the folders, the server does not start: the agent could put its
  own program there. A project's `.venv/bin/pytest` is such a program: write that
  path out if you mean it. What a command starts by itself is still found on the
  server's `PATH`.
- The model gets the whole `argv` in the tool's description. Put no secrets there.
- An argument with `..` as a folder, or longer than 200 characters, is always
  refused. Anything else your patterns let through is passed on, absolute paths too.
  `\d` and `\w` also take digits and letters of other scripts: `[0-9]` does not.
- `read_only = true` lets a command run beside others, and keeps the tool marked as
  one that only reads. That is your word, nothing checks it: say it only of a command
  that changes nothing. The others run one at a time, whichever graph they come from.
- A model can send a graph again after a failure. The result says first which changes
  were made, but nothing stops a second one. Do not allow a command that must never
  run twice.

`--http 127.0.0.1:8765` serves streamable HTTP at `/mcp` instead of stdio, for one
user. It needs a token of 24 characters or more in `GRAPH_EXEC_TOKEN`
(`Authorization: Bearer ...`), and has no TLS.

What it writes: the log, if you want one, and the outputs that were too long for a
result, so that the model can read the rest. Those are in `~/.cache/graph-exec` (or
`$XDG_CACHE_HOME`), a folder for each set of roots and refused names, for this user
only. Every server with the same set can read them, what a command printed included.
At most 256 MB and 500 files in each, the oldest go first; files older than seven days
are deleted when a server starts or writes there, so they stay for longer if none does.
With `--root ~` the cache has to be somewhere else: set `XDG_CACHE_HOME`. While git runs
there is its private folder, `graph-exec-git-...` in the temporary folder; it is gone
after the call, unless the server itself was killed.

Known limits:

- ripgrep opens files by itself. If a file is replaced by a link at the moment it
  searches, the result can hold text from outside the folders. `read` and `list`
  cannot be led out like that.
- Without Landlock (macOS, an older Linux, some containers) git can be led out too: if
  a file or a folder is swapped for a link at any time while it runs, the answer can
  come from another repository, and a submodule's `.git` file can point to one outside.
- With Landlock too: if a file is swapped for a link to a refused one in the same
  repository while `git diff` runs, the answer can hold what is in that one. The kernel
  knows folders here, not refused names.
- `status` and `diff` do not look for changed files inside a submodule: git would have to
  go by the submodule's settings. They name the submodules this is true of, and can be
  asked again with that folder as `cwd`.
- Of a refused file only the contents are held back. Its name comes back in `ls-files`,
  `log --name-only` and `status`, also if it is in a refused folder that `list` does
  not show.
- A second name for a refused file (a hard link) is not recognised.
- A path is not followed if it is longer than 4,096 characters, also after its links were
  followed, if it leads through more than 40 links, or if what these say has more than
  4,096 characters together.
- Because git does not run filters here, a file that Git LFS or another filter keeps
  in another form can appear as changed. Your own list of ignored files
  (`core.excludesFile`) does not count either. A named pipe called `.gitignore`,
  `.gitattributes` or `.mailmap` holds git up until the time limit.
- Each git gets 1 GB of memory (not on macOS, which cannot limit it), and up to eight run
  at the same time.
- A repository is refused, with the reason, if there is more in it than this: an index of
  100 MB (500,000 files take about 70), 10,000 submodules, 100,000 branches and tags,
  500,000 loose objects, 1 MB of `config` (more than 5,000 followed branches), or 32 MB of
  `packed-refs`, `FETCH_HEAD`, `info/exclude` or a log (about 200,000 entries).
- A branch or tag is left out if its name has more than 1,000 characters, or if it is
  damaged. `branch`, `log` and `status` say how many there are.
- git's own error messages are not passed on, because they can quote any file: the model
  gets a short reason, sometimes only the exit code.
- `search` leaves out what `.gitignore` and `.ignore` name, binary files, and names with
  a line break. `list` shows them. For `search`, a `?` in `refuse` is up to six
  characters: `id?.txt` also hides `id123.txt` from it.
- The Turkish `ı` is not the same letter as `I`: `kılıç*` in `refuse` does not hold back
  `KILIÇ.csv`. Write both.
- At most four graphs run at the same time, and eight searches and commands for all
  of them together. The others wait, and their harness's time runs.
- When the server is stopped or a call is cancelled, it ends what it started. It
  does not find a program that left both its process group and its environment
  behind (`env -i setsid ...`), nor, on a system without `/proc`, one that left its
  group. If the server itself is killed (`kill -9`), a command can go on, and so can a
  git that waits for a named pipe. A client that only drops its HTTP connection does not
  cancel its graph; the time limit does.

### What it costs and saves

The definition of `run_graph` is 542 tokens (571 with title and annotations; one more
line for each command). Counted with `o200k_base` on compact JSON; another
provider's tokenizer gives other numbers.

`benchmarks/orient.py` counts one scripted task, getting to know a repository:
a listing, the start of two files, the log, the status, a search, and the start of
the four files it found. Run on this repository:

| | requests | definitions | written by the model | results | input sent, all requests |
|---|---|---|---|---|---|
| one call at a time | 11 | 300 | 184 | 2,493 | 17,470 |
| side by side, then the reads | 3 | 300 | 184 | 2,493 | 4,926 |
| one graph, nothing cut | 2 | 542 | 170 | 2,428 | 3,682 |
| one graph, as shipped | 2 | 542 | 170 | 2,114 | 3,368 |

No model took part. The numbers say what a graph saves **if** the model writes
it, and correctly at the first attempt; how often models do was not measured.
Input that a provider has cached costs less than these totals suggest. Compared
with a model that already sends independent calls side by side, a graph saves
one request here, not nine.

## Tests

```bash
pip install -e "./packages/graph-exec[mcp]" pytest pytest-asyncio
pytest packages/graph-exec/tests
```

## License

MIT, see [LICENSE](LICENSE).
