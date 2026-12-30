# The local console

A small web UI for what your miragen agents are doing: what needs you, what is running
now, and each run's steps as a classified rail grouped into phases. It is its own process,
`miragen-console`, beside `miragend`, never inside it, and it listens on loopback only.

```bash
# once: build the UI (Node 20+)
cd console && npm ci && npm run build && cd ..

# with no miragend: invented example data, labelled as such on screen
miragen-console --demo

# against your local miragend (http://127.0.0.1:8420 by default)
MIRAGEND_TOKEN_FILE=~/.miragen/token miragen-console
```

Then open <http://127.0.0.1:8430/>.

## As a container

`ghcr.io/ieepirzy/miragen-console` has the UI built in. It needs the host's network,
because the console binds loopback only, and it starts again with Docker:

```yaml
services:
  miragen-console:
    image: ghcr.io/ieepirzy/miragen-console:latest
    restart: unless-stopped
    network_mode: host
    environment:
      MIRAGEND_URL: http://127.0.0.1:8420
      MIRAGEND_TOKEN_FILE: /run/secrets/miragend_token
    volumes:
      - ./miragend_token:/run/secrets/miragend_token:ro   # readable by uid 1000
```

## Where its data comes from

| Source | What the console reads | Can it act? |
|---|---|---|
| miragend | `/health`, `/agents`, `/sessions/v1/sessions` | no lifecycle actions yet |
| Local agents | miragend's `/agents/{name}/runs`, `…/runs/{id}/events`, `…/approvals` (agent-runs/v1) | answers queued approvals |
| Remote agents | miragend's `/remote-agents/*` (remote-agents/v1) | read-only |
| External sessions | miragend's sessions plane | read-only |

Every row says which source it came from. Approvals that another control plane owns (a
MiraRun intervention) are answered there, so they keep their audit trail.

The console needs one address and one credential: miragend's, with `MIRAGEND_TOKEN`.
miragend already knows each local agent's internal address and holds its
`X-Miragen-Token`, so it forwards the console's reads and approval answers
(agent-runs/v1, `miragen/daemon/agent_runs.py`). That also works on Compose, where the
agents' addresses are container names the host cannot resolve. Each answer is written
to miragend's audit log as `agent.approval.answer`. A daemon run with isolated agents
serves none of this: it shares no network with them, and the control plane that drives
them owns their decisions.

Against a miragend from before agent-runs/v1, the console asks each agent directly at
the `endpoint` miragend advertises. `--agent-url` (`MIRAGEN_CONSOLE_AGENT_URL`, `{name}`
is replaced with the agent's name) forces that direct route with an address of your
choosing. Either way the console then needs the agents' token too (`MIRAGEN_INTERNAL_TOKEN`
or `MIRAGEN_INTERNAL_TOKEN_FILE`).

## Classes and phases

`miragen/activity.py` names what each step did (read, search, edit, test, shell,
coordinate, ask, message, turn end, tool) and groups the steps into phases (explore,
change, verify, coordinate, blocked, done) by fixed rules: no model, the same answer every
time, offline. The console process runs them when it reads a run; the event writers can
stamp the same `class` later (docs/design/run-activity.md).

Today every harness writes its events when the turn ends, so a model-tier run's steps
appear at the end of its turn. Live steps need the gateway's live writes (run-activity
design, slice 2).

## Keeping a loopback page safe

A loopback port is reachable from any page your browser opens, so the process:

- answers only to its own Host (`127.0.0.1`, `localhost` or `[::1]` at its port), which
  stops DNS rebinding, and refuses `Sec-Fetch-Site: cross-site`;
- accepts a change only from its own Origin, as JSON, with a per-process token that only its
  own pages can read (it sends no CORS headers);
- sends a strict Content-Security-Policy and may not be framed;
- shows everything an agent wrote as text, cut to length, never as HTML.

## Developing the UI

```bash
miragen-console --demo --dev-origin http://localhost:5173 &
cd console && npm run dev
```

Vite proxies `/api` to the console process. The look follows the Avora hub's design
language (glass over a landscape, concentric radii, Inter, a natural palette): the overview
is a calm shell, Tail and Fleet are dense tool surfaces. The two wallpapers are generated
scenes in `console/public/wallpapers/`.
