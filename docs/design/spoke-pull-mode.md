# Spoke pull mode: miragend as a cluster's provisioner

**Status:** built and tested against fakes. It has not run on a cluster.
It implements item 3 of the first slice in MiraRun ADR-045, "Agent workloads
on Kubernetes clusters: MiraRun holds desired state, each cluster's spoke
pulls it".

## 1. What it is

A control plane (the *hub*) holds desired state for agent workloads in many
clusters. It never connects into a cluster. Each cluster instead runs one
miragend in **pull mode**, the *spoke*. The spoke dials out to the hub,
claims what is addressed to it, makes its cluster match, and reports back.

`miragend-spoke` (`miragen/daemon/spoke/`) is that process. It is off unless
`MIRAGEND_SPOKE_CONFIG` names its config file.

The push-mode daemon (`miragend`, `POST /agents`) is unchanged, and so is
its bare-Pod driver (`spawn/kubernetes.py`). That driver keeps the gaps
listed in §6, which the spoke's own driver does not have.

## 2. One tick

0. **Heartbeat.** At start and then every `heartbeat.interval_seconds`
   (default 30), `POST /api/spoke/v1/heartbeat` says what this spoke is:
   its version and build commit, the address it reports (configured, or
   its host name), the namespaces it serves with their classes, the
   capabilities it has beyond the base contract, and when it started. The
   hub shows the address and never connects to it. A hub without the route
   answers 404 and is asked again every five minutes, so one upgraded later
   learns the capabilities without a spoke restart; any other failure is
   retried at the next interval. Neither stops the tick, and a heartbeat
   waits at most ten seconds.
1. **Intents.** `POST /api/spoke/v1/intents/claim` returns intents under a
   lease. For each one:
   - **Check it against the local allowlist.** That covers the namespace
     served, the workload classes allowed there, the organizations it
     serves, and the hub-requested network labels allowed. A refused
     intent is reported `refused` and acknowledged, so it is not offered
     again, and it is never applied.
   - **Look at whose the workload is.** The spoke writes the organization's
     label on everything it makes. Before every order, a start included, it
     reads what is there under the workload's name: the Job or StatefulSet and
     the profile's ConfigMap, and the pods too before a stop or a delete. If
     one of them carries another organization's label, the order is refused and
     nothing is changed. If nothing there carries the intent's own label, the
     spoke also looks at what it keeps itself: an order is refused while the
     spoke runs or deletes the intent's workload for another organization, and a
     start also while another one's stop waits for its pod. If the cluster does
     not answer, the order is not acknowledged but reported with the reason (as
     `apply_failed`, or as `deleting` once a deletion has begun), and the next
     offer looks again.
     This guards against a mistake of the hub. It does not guard against a hub
     that someone else has taken over: that one can name the right
     organization.
   - **Change only what was looked at.** A Job, StatefulSet or ConfigMap is
     replaced, changed or deleted by its uid, and made only if there was none.
     If something else has its name by then, the API server refuses, and the
     next offer looks again.
   - **The volume is the exception.** It is deleted by its name, and the spoke
     does not look whose it is: its role may delete volumes but not read them
     (§4).
   - **What the allowlist no longer lets run can still be ended.** A stop or a
     delete needs a namespace that is served. If the namespace no longer serves
     the intent's organization, everything found under the workload's name must
     carry that organization's label, not merely no other one. Otherwise it is
     refused, and so it is when nothing is there under that name. (Once the
     labels have said so, they need not be there again: the objects go one by
     one, the ConfigMap last. A spoke that restarts after that one has gone
     does not know this, and refuses.) Such a stop only scales down what is
     there: no profile and no template is written, and nothing is created.
   - **Render it from the spoke's own class template and apply it.** The
     hub sends no pod spec, no image and no process environment. It may send an
     *agent environment*, which the spoke checks itself (see §4).
   - **Acknowledge** the generation under the lease.
   - **Report** what the cluster says.

   Applying the same generation twice changes nothing, so a lease offered
   again is safe.

   **`deleted` means that nothing is left in the API.** Kubernetes answers a
   delete before the pods have ended. The spoke reports `deleting`, looks again
   on every tick, and reports `deleted` when the Job or StatefulSet and every
   pod of the workload are gone. It always looks again after it asked, even if
   there was nothing to delete.
   - Everything with the workload's name or label counts, whoever owns it. A
     deleted name never comes back, so a Job or StatefulSet that someone makes
     again under it is deleted too. But if anything there then carries another
     organization's label, nothing more is deleted. The generation stays
     `deleting`, with that as the reason, for as long as it is there. (After a
     restart of the spoke it is an order like any other, and refused.)
   - There is no time limit. A pod on a node that does not answer stays in the
     API, and an API error says nothing about the pod: both stay `deleting`.
     If it is still there when the hub offers the generation again, `deleting`
     is reported with a reason: which pod, or what the API answered. A delete
     that the API refuses has its reason at once.
   - **Limit:** the spoke knows only what the API lists. A pod that was deleted
     by force, or removed because its Node object was, counts as gone, although
     the machine may still run it. Do either only once the machine is known to
     be off.
   - The generation is acknowledged after `deleted`. Until then the hub offers
     it again when the lease runs out, so a restart of the spoke loses nothing.

   **An ephemeral generation waits for the pods of the earlier ones.** The hub
   takes `stopped` and a later generation's reports as proof that
   nothing of an earlier one runs, and deleting a Job does not wait for its
   pod. While such a pod is left, the generation is neither acknowledged nor
   reported, and the hub offers it again when the lease runs out.
   - A pod is the Job's own when the Job's uid is its controller's. Status,
     `pod_uid` and the agent's address come from that pod only. A pod in phase
     `Succeeded` or `Failed` has ended and is not waited for.
   - A new generation's Job is created at once. Its agent gets its deliveries,
     and it is reported on the first tick after the earlier pod has gone.
   - For `stopped` every pod that has not ended counts, the Job's own
     included.
   - **A pod that nobody has seen may still come** after its Job has gone: the
     Job's controller works from what it knew before. So the spoke remembers,
     for each intent, until when that may be: 30 seconds from when a Job whose
     pod it has not seen was deleted, replaced or found gone, or from when a
     start failed. Until then the generation waits as if the pod were there, and
     `absent` is not reported. Only time ends this. An acknowledgement, a
     refusal or a later generation's pod does not. What counts is when the spoke
     asked the cluster what is there, not when the answer came.
   - The cluster may still delete a Job after the spoke's request has failed. So
     the spoke remembers the Job's uid, and the 30 seconds begin when it first
     finds that Job gone.
   - At its start the spoke lists what is there. For the first 30 seconds after
     that it treats every generation above 1 like that, because it does not know
     what was deleted just before. It decides about a stop only when that is
     offered, about once a minute. So after a restart it needs an offer that
     comes later than those 30 seconds, and a spoke that restarts every 36, 40
     or 60 seconds may never get one. Once nothing of the workload is left, 90
     seconds without a restart are enough.
   - The 30 seconds are an assumption about the cluster, not a proof. A pod
     that comes later than that is not waited for.
   - After a start that failed, the 30 seconds must also be enough for the
     cluster to make the Job all the same. A Job that a later order finds is
     deleted or replaced like any other. One that is made only after a stop was
     confirmed runs on after `stopped`. By default the API server works on a
     request for up to 34 seconds, after up to 15 in its queue, and the spoke
     gives up on one after 30. So the 30 seconds are enough after a request that
     timed out. They may not be after a connection that broke at once.
   - A generation that is refused is acknowledged at once. `refused` says
     nothing about the pods of the earlier ones: they run on.
   - If the pod is still there when the generation is offered again, one
     `apply_failed` report names it (once more after a restart of the spoke).
   - On a lost node the pod stays until the node is back. An ordinary delete
     does nothing, because the pod is already being deleted. It takes a forced
     one (`kubectl delete pod --grace-period=0 --force`), and only once the node
     is known to be off: the spoke then reports that nothing runs.
   - A generation is started once, however often it is offered. If it ended
     during the wait, or its Job is gone, it is not started again. (A spoke that
     restarts after the Job has gone cannot know this. It starts the generation
     again, unless its deadline has passed.) A deadline that passes meanwhile
     does not end the wait, and a stop is never refused for its deadline.
   - No other workload waits for the pod.

   **Before an ephemeral workload is stopped or replaced**, its runs' last
   events are relayed, like those of a Job that has ended (see below). Agents
   that hang use up the time for this in a tick, so the claimed intents of slow
   agents are handled last. Another workload may then wait for one more offer.

   **A persistent workload that is stopped** is scaled to zero, which does not
   wait for its pod either. The spoke reports `stopping` with the pod as the
   reason, and `stopped` once the StatefulSet's controller has seen the change
   and no pod is left. There is no time limit, and an API error leaves it at
   `stopping`. The generation is acknowledged at once: the StatefulSet stays,
   so a spoke that restarts finds it and goes on.

   **The end is reported before it is acknowledged:** `stopped` of an ephemeral
   workload, and any `deleted`. If the report is lost, the generation stays
   unacknowledged and is offered again.
2. **Watch.** The spoke reports a tracked workload's phase when it changes.
   - A persistent workload is `running` once a pod of its own generation is
     ready. Until then it is `pending`, with the old pod as the reason while
     that one is still there.
   - An ephemeral Job that has ended is deleted only after the hub took its
     final report, with a 204 answer. Its runs' events are relayed before
     that report, because on it the hub ends every run still open there as
     `interrupted`. The relay goes on until nothing is left, for at most 30
     seconds per run. With many workloads or runs ending at once, some wait for
     a later tick, and the workload is reported ended then. If the pod is already gone, what it had not relayed is
     lost, and a run that had finished stays `interrupted` too.
     The Job's `ttlSecondsAfterFinished` is a backstop of days, for a spoke
     that dies in between.
   - It is deleted only if its generation was acknowledged. After a restart
     the spoke does not know that, so it waits for two leases (120 seconds)
     without an offer. They start again after a claim that failed, was cut
     short or was full, because an offer may have been missed. The TTL alone
     would leave the profile's ConfigMap.
   - An agent is a server, so its Job does not end on its own. It ends
     when the hub sets the intent to `stopped` or `deleted`, or at its
     deadline (`activeDeadlineSeconds`).
3. **Deliveries.** `POST /api/spoke/v1/deliveries/claim`. Each delivery is
   forwarded to its agent in-cluster (pod IP, `X-Miragen-Token`) and then
   settled. It counts only for a workload of its own organization. If there is
   none, it is `rejected` (`resolve` needs no agent).

   **Nothing is sent to an agent whose Job or StatefulSet has another label**
   than its organization's. An empty label is another one, a missing one is not.
   A delivery is then `rejected` with that reason. The events of its runs, the
   results of its turns and its model token wait until the label is right. The
   spoke's log names the object once, and again if it happens again.

   | Kind | Agent call | On an unknown outcome |
   |---|---|---|
   | `launch`, `turn`, `answer` | `POST /instances/{instance}/turns` with the delivery's `idempotency_key` | left unsettled. The hub offers it again; the agent deduplicates by key |
   | `discard` | `DELETE /instances/{instance}` (idempotent) | left unsettled |
   | `resume` | `POST /runs/{run_id}/resume` (no key) | settled `uncertain`, never sent again |
   | `abandon` | `POST /runs/{run_id}/abandon` (no key) | settled `uncertain`, never sent again |

   **Work goes only to a pod of the generation it is meant for.** The hub names
   the workload's current generation in each delivery. A `launch`, `turn`,
   `answer` or `resume` is forwarded only if the pod was started for that
   generation, is not being deleted, and the profile's ConfigMap is of the same
   generation. A StatefulSet's old pod runs on after a change until it has shut
   down, and a claim that waits can return work for a generation that the spoke
   has not been given yet.

   - Otherwise nothing is sent. The delivery is left for its next offer, and an
     at-most-once one is settled `rejected`.
   - If the hub names no generation, the Job's or StatefulSet's own counts. That
     does not cover a change the spoke has not been given yet.
   - `discard` and `abandon`, and reading events and results, still reach the
     old pod: they end or read what runs there.

   If the connection never opened, nothing was delivered. An at-most-once
   delivery is then settled `rejected`. An agent's 4xx is settled
   `rejected` with its reason.

   The spoke keeps a bounded memory of the at-most-once deliveries it has
   sent, so one is never sent twice even if it were offered again. It also
   keeps settles it could not deliver to the hub, and retries only the
   settle.
4. **Events.** Each turn or resume with a `run_intent_id` is tracked. Its
   event pages are read from the agent by cursor
   (`GET /runs/{id}/events?after=N`) and pushed unchanged to the hub at
   `RUN_EVENTS_ROUTE` as `{"run": <GET /runs/{id}>, "events": <page>}`.
   `(run_id, seq)` deduplicates them, so pushing a page twice is harmless.
   Tracking ends when the run is no longer running and a read made after
   seeing it stopped is empty. Its stopped record then goes up once more
   with an empty page, so the hub sees the terminal status.

   An accepted `launch` is settled with `result: {run_id, status,
   duplicate}`: the agent's turn id is the run the hub's queued launch maps
   to.

A turn's result or a workload's status that the hub refuses as invalid or too
large (422, 413) goes up again at once, reduced:

- a turn's result keeps its status, times and usage, and as much of the error and
  the reply as fits. It says `truncated: true` and names every field it left out
  or cut in `omitted`. A status keeps its phase;
- if that is refused too, both are tried again, less and less often (below). A Job
  whose ending the hub refuses stays until the hub takes it, or its TTL ends.

A hub that is unreachable means exponential backoff with jitter, capped at
`poll.max_backoff_seconds`. Claims long-poll (`wait_seconds`, at most 25):

- the delivery claim waits `poll.wait_seconds`, and the intent claim a
  fifth of that;
- while runs are being relayed, both return at once and the loop paces
  itself at `poll.interval_seconds`;
- a claim that returns work means the spoke polls again at once.

**Agents' time in a tick is limited**, because one tick handles its workloads
one after another, and an agent runs code the spoke does not trust. Without
limits, one that answers slowly holds up every other agent, the hub's
60-second leases and the model tokens.

| Limit | Seconds |
|---|---|
| One request, answer included (`agent_timeout_seconds`, 10 at most) | 10, and never more than what is left below |
| One workload in one tick | 10 |
| All workloads in one tick | 20 |
| Together for workloads that answered promptly last time, once those 20 are spent | 10, at most 1 each |
| Last events of one workload that is about to go | 10 in a tick; 30 in all for each run |
| The same, for all such workloads in one tick | 20 |
| One delivery that may be sent only once | 7 |
| All such deliveries in one tick | 14 |
| The hub, while events and results are relayed | 20 |

- The heartbeat and resolving an EDF count against none of these limits. The
  heartbeat goes first in a tick and waits at most 10 seconds for an answer.
  `resolve` deliveries go after the agents' deliveries; what one may cost is
  bounded by the size and shape an EDF may have.
- A workload that took over half a second goes last in the next tick, the one
  that has waited longest first. The hub's time does not count.
- Events and turn results are relayed in one pass over the workloads. Within a
  workload, the run or result that has waited longest goes first, so none waits
  for good behind another.
- The hub's 20 seconds are checked after every request, inside a run too. One
  request to the hub that has already started is finished. The last events of
  a workload that is about to go use the same 20 seconds.
- What finds no time is left for a later tick: a relay, a result and a token
  are kept, and a delivery is offered again by the hub. A delivery that may be
  sent only once waits in the spoke; if its lease ends first, it is settled
  `rejected`, because it was never sent.
- The last events of a workload are read only with a whole share. With less,
  the workload waits, so that a healthy run is never cut off.
- What was read from an agent is kept until it is used. An agent that answers
  only one request per tick is relayed all the same.
- A tick that had no time for everyone says so once in the log.

**An agent's answer concerns that agent alone.** The spoke passes on what
agents write, and an agent can write anything.

- What JSON cannot carry is replaced before it is sent, and counted in the
  log: half of a surrogate pair with U+FFFD, a number that is not finite with
  null.
- An answer over 16 MiB, or over a million values, is not taken. An event page
  is then read in smaller parts. One event too large by itself goes up as
  `event.unread`, without its content, and the run goes on after it.
- Compressed answers are not taken: their real size is unknown.
- An item that fails in a way nobody foresaw is logged as an error with its
  traceback. If the spoke itself tries it again (a run, a result, a settle, a
  workload, a deletion), it is left alone for 5 seconds first, doubled each
  time up to 5 minutes, until it goes well. So is a run or a result that the
  hub refuses or answers with a 5xx, so that the others go first next time, and
  a status that it refuses. An intent or a delivery is offered again by the hub
  when its lease ends.
- Events read but not yet sent are kept for the next tick, up to about 64 MiB
  of memory for all runs together. Past that a page is dropped and read again
  in smaller parts.
- A tick that fails like that as a whole is retried with backoff. Ten in a row
  end the process, so that its restarts raise an alert.

## 3. Configuration

Annotated in the module docstring of `miragen/daemon/spoke/config.py`:

- **`hub.url`** and **`hub.token_file`**: the token is read from a file,
  never inline and never from the environment, and never logged.
- **`images`**: the only images a template may use.
- **`classes.ephemeral`** and **`classes.persistent`**, each with:
  - `image`, `service_account_name`, `runtime_class_name`;
  - `node_selector`, `tolerations`;
  - `requests`, `limits`;
  - `run_as_user`/`run_as_group`/`fs_group`;
  - `backstop_ttl_seconds`;
  - for persistent only, `storage_size` and `storage_class_name`.
- **`classes.<any other name>`** (optional): a template for the agents it names
  and nobody else. It has the keys above, inherits nothing, and adds:
  - `base`: `persistent` or `ephemeral`, what the hub asks for;
  - `principals`: the agents, each `{organization, principal}` in full, as the
    hub writes them on an intent. A principal is unique only within its tenant;
  - `network_label_keys` (optional): labels only these agents may carry.

  The spoke picks it by who the intent is for. The hub cannot ask for it by
  name, and an intent of any other agent that carries one of its labels is
  refused. Every other agent keeps its base class's template. A class that
  names no agent, an agent with two such classes, or a label that others may
  carry too stops the spoke at start.

  A change of class takes effect with the agent's next generation, and then
  whole: nothing of the old pod template stays. `storage_size` and
  `storage_class_name` count only when its volume is first made. An agent
  whose class, label or template is gone can still be stopped and deleted, and
  so can one whose organization is (§2).
- **`namespaces.<name>`**: `classes` and `organizations`. Both must be there.

  **To take an organization off**, remove it from `organizations`, and from
  the `principals` of every class of its own; `organizations: []` serves nobody
  any more. Nothing new starts for it then. But nothing stops by itself
  either: a persistent agent that runs goes on, and still gets its turns and
  the model tokens for them. The hub can still stop it, and delete it with its
  volume (§2). So keep the namespace in the file until its workloads are gone:
  in a namespace that is not named here, the spoke touches nothing, and every
  stop and delete is refused. At start the spoke logs a warning that names the
  workloads whose organization is not on the list.
- **`network_label_keys`**. None may begin with `miragen.io/`: those are the
  spoke's own.
- **`network_label_names`** (optional): a name for people by label key, at most
  80 characters, for a key in any `network_label_keys`. It is only shown, so a
  bad one is logged and left out.

  The heartbeat says in each namespace's `accesses` which
  `access.mirarun.io/<code>` labels its agents can have: `{code, name,
  principals}`. `name` is left out when there is none, and `principals` names
  the only agents that can have it, for a label of a class of its own. An older
  hub ignores the field. What the hub offers from it decides nothing: every
  intent's labels are checked here as before.
- **`poll`**: `interval_seconds`, `max_backoff_seconds`, `claim_limit`.
- **`heartbeat`** (optional): `interval_seconds` (5 to 300, default 30) and
  `address` (default: the host name).
- **`namespaces.<name>.edf`** (optional): what an EDF resolved for that
  namespace may name: `presets`, `tool_servers` (an MCP server URL, exact,
  or a prefix when the entry ends with `/`) and `targets`. A namespace
  without it resolves no EDF. A tool flag (`git`, `shell`, `webSearch`...) is
  allowed when an allowed preset turns it on, whether or not the EDF names
  the preset. An EDF names no image; the class template's
  image is what runs. What follows a prefix must be plain path segments: no
  `..`, escape or query.
- **`namespaces.<name>.runtime_class`** (optional): the RuntimeClass every
  pod there must run under. A config whose class template names another (or
  none) stops the spoke at start, an intent is refused, and an agent started
  before the pin gets no launch, turn, answer or resume until it is applied
  again. There is no fallback to the default runtime.

- **`namespaces.<name>.environment`** (optional): agents there may have an
  environment (§4). It has two keys, both required, and anything else stops the
  spoke at start:
  - `levels`: the network levels that the namespace's own network policies
    enforce. Only `closed` is built.
  - `classes`: the classes, by their names in `classes` (one of an agent's own
    included), whose image gives the variables to the agent: built from
    miragen#376 or later.

  Without the section, an agent with an environment is refused there, and can
  still be stopped and deleted.

An unknown key in a namespace or its `edf` stops the spoke at start: a
misspelt pin must not read as none. Ship the image that knows a key before
the config that uses it. An unknown key at the top of the file is only logged
as a warning.

Agents already running outside a namespace's `runtime_class` are listed in a
warning when the spoke starts.

### EDF resolution in the cluster

A `resolve` delivery carries a source EDF and the hub's hash of it. The
spoke checks the hash, validates the EDF, checks it against the namespace's
`edf` allowlist, and only then resolves it with miragen's own resolver, so
the canonical document and its SHA-256 are the same as anywhere else. No
agent needs to run. It settles the delivery:

- `accepted` with `{resolution: resolved, resolved: <the resolver's
  output, with source_sha256>}`;
- `accepted` with `{resolution: invalid, errors: [...]}`. An error from the
  allowlist has the code `spoke_refused`, under which the hub resolves the
  same document again on request, once the allowlist is wider. The
  resolver's own verdict has no code and is final;
- `rejected` when the delivery itself is unusable: a namespace the spoke
  does not serve for that tenant, or an EDF that is not the one hashed.

Resolving is a pure function of the document. Nothing it names is run,
fetched or read, and it needs no credential. An EDF, and its resolved form,
may be at most 256 KiB, the hub's own limit. An EDF may be nested at most 64
levels deep and have at most 20,000 elements, checked before anything
validates it; the hub refuses the same when an environment is created. Whatever else goes wrong with
one is an `invalid`, never an exception in the loop. Errors are cut to 50 of
300 characters and scrubbed of what looks like a credential. Resolves are
handled after the other deliveries of a claim.

A `launch` whose payload carries `environment: {edf, resolved_sha256}` is
re-resolved under the allowlist as it is now, and refused if the EDF is no
longer allowed, the hash differs, or the agent's own profile names another
model. The resolved hash goes back as the launch's `snapshot_sha256`.

**What the hash does not say.** The pod runs the profile pinned on the
workload intent, not the profile the EDF resolves to. The spoke compares the
two on the model only, as run-launch does; the profile's tools are bounded by
the pod's network policy and by what the hub checks before it mints a
credential, not by the `edf` allowlist. A launch without `environment` (an
older hub), and a `turn`, are not checked against an EDF at all.

The heartbeat advertises the `resolve` capability, and the hub offers
`resolve` only to a spoke that does.

It advertises `ack-after-pods-gone` too. That promises, of the generations of
an ephemeral workload that the spoke has acknowledged:

- "When I report a generation as `stopped`, `absent` or `succeeded`, no pod of
  it or of an earlier generation is left, and none can still come."
- "When I report it as `pending`, `running` or `failed`, that is so of the
  earlier generations." A pod of the `failed` one itself may still be shutting
  down: Kubernetes counts a Job's pod as failed as soon as it is to be deleted,
  as at the Job's deadline or when its node is drained.
- "`refused` says nothing about earlier pods."

"Left" is what the API lists, with the limit named in §2. "None can still come"
means one of two things. Either the spoke has seen the pod of each Job that has
gone. That a Job here makes only one is an assumption: Kubernetes says that it
may sometimes start the same program twice. Or 30 seconds have passed since
then, which is the assumption named in §2.

The promise needs **one spoke at a time** for a hub credential: a spoke does not
know what another one has just deleted. So run it as a **StatefulSet with one
replica**, which starts a new pod only when the old one is gone. A Deployment
with `strategy: Recreate` waits for the old pod only in a rollout. When the pod
is deleted, or evicted as when its node is drained, a Deployment starts the next
one at once, while the old one is still ending. On a lost node, a StatefulSet
starts no new pod until the node is back or its Node object is deleted. Do not
delete the old pod by force before the node is known to be off: that can leave
two spokes running.

The file is mounted by the cluster's GitOps. Nothing in it comes from the
hub.

## 4. What the driver renders (`spawn/kubernetes_workloads.py`)

- **`ephemeral` is a Job:**
  - `backoffLimit: 0`, with `activeDeadlineSeconds` from the intent's
    deadline;
  - `ttlSecondsAfterFinished` as the backstop only;
  - `restartPolicy: Never`.
- **`persistent` is a StatefulSet:**
  - `replicas` 0 or 1, so stopped is scale to zero and the volume stays;
  - a `volumeClaimTemplate` mounted at `/agent`, with an init container
    that recreates the image's state directories on an empty volume;
  - a `Retain` PVC policy. Deleting an intent deletes the claim
    explicitly.
- **Both:**
  - the profile is one ConfigMap key, mounted read-only by `subPath` at
    `/etc/miragen/profile/agent.yaml`, with `AGENT_PROFILE` pointing at it;
  - `automountServiceAccountToken: false`;
  - non-root, RuntimeDefault seccomp, every capability dropped, no
    privilege escalation;
  - nodeSelector, tolerations, RuntimeClass and resources from the
    template.
- **Not created:** no Namespace, NetworkPolicy, Role or Service. The
  namespace's admission and default-deny policies are the cluster's GitOps,
  and they are the boundary. The spoke's RBAC needs:
  - `jobs`, `statefulsets` and `configmaps`: create, get, list, update,
    patch, delete;
  - `pods`: get, list;
  - `persistentvolumeclaims`: delete.

  All of it is scoped to the namespaces it serves.

### An agent's environment (MiraRun ADR-066)

**Off until a namespace has `environment`.** An agent without one gets exactly
the pod it got before: `tests/test_spoke_pods_unchanged.py` compares every
request to the API server, for every shape of class, with what the code before
this wrote.

A generation may name an environment: a v1alpha2 document, which so far holds
variables and the level `closed`.

- **Checked here**, whatever the hub checked, against this spoke's configuration
  as it is now. A document that is invalid, that has a part which is not built
  (setup, hosts, another level), whose hash is not the one named, or that this
  namespace does not allow is **refused**. Nothing is written, and what runs goes
  on. The reason names the field, never a value.
- **The agent's image must know them.** The images in `classes` are pinned apart
  from the spoke's own. One built before `MIRAGEN_SHELL_ENV_FILE` (miragen#376)
  would carry all the marks and never show the agent a variable. So `environment`
  names the classes whose image takes environments, and for any other class the
  document is refused with that reason. The spoke can't check the image itself:
  the list is the word of whoever pins it. The hub still has to say when an agent
  has no shell.
- **A generation that is there already is not refused.** Offered again (its
  acknowledgement was lost, say) by a hub that was rolled back, or to a spoke that
  no longer takes the document, it is confirmed as it is and reported again, if
  its pods get the environment that the hub names, or if the hub does not mention
  one. The hub gives no work to a generation whose last report is `refused`.
- **The file.** The variables become one file for the agent's shell
  (`miragen/harness/shell_env.py`), in a ConfigMap of its own, mounted read-only
  at `/etc/miragen/environment`. They are nowhere else in the cluster: not in the
  pod's `env`, a log, a report or an error. (The answer to a `resolve` sends them
  back to the hub.)
  - **They are not secrets.** Whoever may read ConfigMaps in the namespace sees
    the values, `kubectl describe configmap` included. A credential never goes
    here.
  - One ConfigMap for each generation, `immutable`, with the generation and the
    start of the hash in its name. A pod never reads what a later one was given.
  - Its owner is the Job or StatefulSet, so Kubernetes removes it with that,
    also when a spoke from before environments deletes the workload. Those of a
    StatefulSet's earlier generations go once no pod has them mounted.
  - **No pod starts without it.** A new StatefulSet is made with no replica, and
    gets one when the ConfigMap is there. A Job's pod waits for the mount. If the
    ConfigMap can't be written, the generation is `apply_failed` and the next
    offer goes on from there.
  - **A change that fails.** For a persistent agent the file comes first, so if it
    can't be written, nothing has changed. For an ephemeral one the document and
    the ConfigMap's name are checked before the earlier Job is deleted, but the
    file comes after it: its owner is the new Job, which must have the same name.
    If only that write fails, the earlier Job is gone and the new one's pod waits,
    visibly, for the next offer.
  - If the spoke ends between making a StatefulSet and giving it a replica, the
    next one reports `stopped` until the hub offers the generation again, at most
    a lease later. From the cluster alone it can't tell that it was to run.
  - `deleted` does not wait for the ConfigMap, which Kubernetes may remove a
    moment later. Nothing runs from it, and its name is never used again.
- **Three marks on the pod:** the annotation `environment.mirarun.io/sha256`, the
  label `environment.mirarun.io/network` with the level, and the volume. Only the
  spoke sets them: the label can't be in `network_label_keys`. **The label
  enforces nothing by itself.** What the pod can reach is what the namespace's
  network policies give, today as before.
- **Reported as the pod carries it:** `environment_sha256` (only if the volume is
  there too) and `network_level`, with the `pod_uid`. Another pod of the same
  generation is reported anew.
- **Stopping and deleting always pass**, without a look at the document, also when
  the section is gone.
- **Silence is not "none".** A hub that knows environments always sends the
  field, `null` for none, and that takes one away. If the field is missing and
  the Job or StatefulSet has an environment, a generation that is to run is
  refused: "the hub did not say which environment". One that stops leaves the
  marks, so a start after it is caught too. A Job has gone after its stop, so
  there only the hub can notice.
- **Rolling back the spoke's image:** take `environment` out of the configuration
  in the same change, because an older image does not start with a key it does not
  know. Its claims do not list the capability, so the hub gives it no such
  agent to start. Pods that run go on. If it stops a persistent agent, it writes
  the pod template anew without the marks; the hub then has to give the
  environment again.
- **A `resolve` of a v1alpha2 document** answers whether this namespace takes it,
  and with which hash. It does not know which agent it is for.
- **The check before the giving.** A `resolve` whose payload says `check:
  environment` asks for one agent: would this spoke start it with this
  document? The answer comes from the code that starts one, so it covers the
  namespace, the class (one of the agent's own included), the labels and the
  document, and a no has the words of a `refused` report. It repeats the
  generation and the hash of the question. Nothing is kept or changed, and the
  agent need not run. What only the cluster can say shows at the start. The
  heartbeat advertises `environment-check`; an older spoke finds no `edf` in
  such a payload and settles it `rejected`.

## 5. Credentials

- **The pod spec never holds a model or provider credential.** `Workload`
  refuses any environment name that looks like one.
- **One exception, `MIRAGEN_INTERNAL_TOKEN`.** It is a random value per
  workload that guards only that agent's own API from its neighbours. The
  spoke reads it back from the unit's spec after a restart.
- **Model access is the workload's model token, through the provider
  gateway, and nothing else** (`miragen/model_token.py`).
  - The hub mints a 15-minute token per workload and hands it over at claim
    as `credentials.model` `{env, token, expires_at}`. The spoke forwards it
    on the turn (`credentials.model`, never `secret_env`, which is a run's).
  - About 5 minutes before it expires, the spoke refreshes it
    (`POST /api/spoke/v1/workloads/{org}/{intent}/token`) and hands it to
    the agent (`PUT /credentials/model`). Only live workloads are refreshed.
    The hub's once-a-minute 429 is waited out. A token the agent did not
    take is pushed again, never minted again.
  - The agent keeps it in memory and in one 0600 file on an in-memory
    volume (`emptyDir` `medium: Memory`, at `MIRAGEN_MODEL_TOKEN_DIR`). The
    file sits in a `private/` directory the runtime creates and keeps at
    0700, because the volume root is the kubelet's and 0777. It is cleared
    at shutdown. It is never persisted, logged or put in a repr,
    and never appears in the pod spec, the workspace or a run record.
  - Claude Code reads it through an `apiKeyHelper` set in flag settings,
    which outrank every settings file, with
    `CLAUDE_CODE_API_KEY_HELPER_TTL_MS=60000`. `ANTHROPIC_BASE_URL` and the
    TTL also sit in the flag settings' `env`, which beats the process env and
    any `settings.json`, so a session cannot point the token at another
    host. Its `ANTHROPIC_BASE_URL` is
    `<MIRAGEN_MODEL_GATEWAY_URL>/anthropic/<connection>`; the connection
    comes from the class's `model_connection`. Both come from configuration,
    never from the hub. A per-profile connection would be a profile-contract
    change (v7, with the image label), so it is left for its own PR.
  - **No fallback.** No subscription token or API key reaches Claude Code,
    and a saved login refuses the harness. With no token, or an expired one,
    the helper fails and so does every model call. This follows
    code.claude.com/docs/en/llm-gateway-connect ("Rotate credentials with
    apiKeyHelper") and /authentication ("Authentication precedence").
  - **Nothing echoes it.** Every 422 drops `input` and `ctx` (an app-wide
    handler). The turns route takes `credentials` off the body before
    validating the rest. The spoke scrubs anything token-shaped from a
    peer's error detail before logging it or settling with it.
  - **Egress is the cluster's.** The spoke creates no NetworkPolicy, and
    its RBAC has none. The boundary is the sandbox namespaces'
    default-deny `CiliumNetworkPolicy` from the deployment's infra
    (ADR-0025). It allows DNS and an FQDN allowlist, and denies the
    metadata service and cluster internals. The provider gateway's and the
    broker's hostnames must be on that allowlist before any agent can
    reach a model.
  - **After a spoke restart**, the expiry of the token each agent holds is
    unknown, so gateway workloads are refreshed on the first tick. A minted
    token that expired before the agent took it is replaced, never handed
    over.
  - Spoke class config: `model_gateway_url` (https, or http only to a cluster-local Service such as `*.svc.cluster.local`),
    `model_connection`, and `model_token_dir`.
  - `env` in a class: plain settings every pod of the class starts with, for
    example `MIRADESIGN_URL` and `ENGINEER_PLUGIN_ON_FIRST_TURN: "1"` for the
    engineer image. Credential-looking names are refused, and anything the
    spoke sets itself wins.
  - `env_certificate_files` in a class: the same, with the value read from a
    file mounted into the spoke and passed on as base64, for a CA made in the
    cluster (`ENGINEER_EXTRA_CA_B64: /etc/ca/ca.crt`). The file may hold PEM
    certificates only. It is read once, when the spoke starts; a file that is
    missing or holds anything else stops the spoke.
  - The engineer image is for a class of its own (§ configuration), so no other
    agent starts from it. It runs as uid and gid 10000 and owns its `/run/engineer`,
    so its class also needs `run_as_user`, `run_as_group` and `fs_group` 10000
    (the default is 1000).
  - The gateway URL is checked as a whole string, on the spoke and again in
    the pod: lowercase DNS labels, an optional trailing dot, an optional port
    and a plain path. No userinfo, backslash, percent-escapes, whitespace, non-ASCII
    or IP literals, because Claude Code (Node) parses those differently from
    Python. A `.svc` name doesn't guarantee the traffic stays in the cluster:
    an ExternalName Service or hand-written Endpoints can point a `.svc` name
    outside. The real control is the exact URL pinned in the cluster's spoke
    config plus the sandbox egress policy.

## 6. Not done

- **Of environments:**
  - a setup script and every network level but `closed`;
  - **a pod without its marks is not stopped.** MiraRun ADR-066 wants the spoke to
    scale such a pod to zero, or delete its Job. Here it runs on and is reported
    without the hash or the level. That comes with slice 7, where the marks begin
    to enforce something.

- **Event cursors live in memory.** After a spoke restart, relay for a run
  resumes only when the hub delivers to that run again. Persisting cursors,
  for example as an annotation on the unit, is a follow-up.
- **Harness and runtime share one UID** (`agentuser`, Dockerfile). The
  run record miragen writes is therefore only as strong as the agent's
  inability to edit it (ADR-045 §7, tier 2). Separating them needs an image
  change: a second user for the harness and a spool the harness cannot
  write.
- **The token file is readable by the harness's UID**, which is also the
  runtime's (see the UID item above). A separate harness user would make it
  readable by the harness only.
- **A managed-settings lock.** An image-level `managed-settings.json` with
  `allowedProviders: ["customEndpoint"]` and the gateway in its `env` would
  make Claude Code itself refuse any other provider. That is an image (deploy)
  change, so it belongs in its own PR.
- **Liveness and readiness probes for the spoke itself.** Nothing serves
  HTTP. An exec probe on a heartbeat file is the likely shape.
- **The push-mode bare-Pod driver** (`spawn/kubernetes.py`) still has G1-G5:
  - it mounts the profile over `/agent`;
  - it writes credentials into its ConfigMap and the pod env;
  - it sets no scheduling or RuntimeClass;
  - it creates bare Pods;
  - it uses toy limits.

  The spoke does not use it.

## 7. Notes on the hub contract

- **The contract is MiraRun's published spec.** That is
  `docs/contracts/spoke-api/openapi.json`; this repository keeps a copy in
  `tests/contracts/`.
  - The unit tests' fake hub (`tests/spoke_fakes.py`) validates every
    request and response against it, and enforces the hub's leases,
    write-once turn results and event cursors.
  - `tests/test_hub_contract.py` (marker `hub_contract`, skipped unless
    mirarun is importable; `MIRARUN_SRC` adds a checkout) runs the spoke's
    `HubClient` against MiraRun's real `spoke_router`.
  - That test uses the hub's own run-record and event-page parsers, and its
    turn-record checks, fed by miragen's own `RunStore` and event writer.
  - Last run against feat/workload-deliveries-wiring `42d015d`: 5 passed.
- **Environments are in the published spec.** All of it is optional, and a hub
  that does not know it ignores it:
  - in the claim of intents: `capabilities: ["environment-v1alpha2"]`, only when a
    namespace takes environments;
  - in a claimed intent: `environment`, `null` or `{sha256, document}`. The hub
    leaves it out only when a generation stops or deletes an agent whose
    environment it lost: the marks on what is left then stay;
  - in an observation: `environment_sha256` and `network_level`.

  Not in the spec yet: the heartbeat lists the capability too, and says
  `environment: {variables, setup, levels, classes}` for the namespace.
- **Settle means dispatched.** A `turn`'s or `answer`'s reply goes to
  `POST deliveries/{id}/result` once the turn has finished. A settle that
  carries one is refused.
- **Resuming after a restart.** `GET runs/open` returns the spoke's
  unfinished runs and the hub's cursor for each, and pushed pages are
  idempotent. A restarted spoke resumes relaying from the hub's position, and
  only from the agent of the organization that the hub names with the run.

- **Credentials minted at claim are forwarded into the turn.** A claimed
  `launch` may carry the run's credentials. The spoke forwards them as the
  turn's `credentials` (`POST /instances/{i}/turns`, base tier only). The
  agent holds them for that turn in memory and drops them at its end:
  - a pydantic-ai profile resolves them in-process;
  - a CLI harness's tool gateway uses them for the matching upstream.

  Two contract points:
  - the base tier finds them by the environment variable a capability names
    (`bearer_token_env`), so the hub must send `secret_env` keyed by that
    name. Values keyed by EDF binding name (`secrets`) are refused, never
    dropped silently;
  - repository bindings are refused, because the base tier prepares no
    checkout.
- **The event route is newer than the rest.** It sits behind `EventSink`
  and one constant (`RUN_EVENTS_ROUTE`).
- **Delivery payloads are read as:**
  - `instance`, `prompt`, `provenance` and `mirarun` for turn kinds;
  - `instance` for `discard`;
  - `run_id` plus `prompt`/`answer` for `resume`;
  - `run_id` plus `discard_workspace` for `abandon`.

  A turn without `instance` uses `r-<run_intent_id prefix>`. The hub has
  to fill these consistently.
- **Key length.** A turn's idempotency key is capped at 200 characters by
  the agent, and the hub allows 255. A longer key is settled `rejected`.
