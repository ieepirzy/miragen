# miragen

[![PyPI version](https://img.shields.io/pypi/v/miragen)](https://pypi.org/project/miragen/)
[![Python versions](https://img.shields.io/pypi/pyversions/miragen)](https://pypi.org/project/miragen/)
[![License](https://img.shields.io/github/license/ieepirzy/miragen)](https://github.com/ieepirzy/miragen/blob/main/LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/ieepirzy/miragen/test.yml?label=tests)](https://github.com/ieepirzy/miragen/actions)

**YAML-defined agent orchestration framework powered by [PydanticAI](https://ai.pydantic.dev).**

Define agents as YAML profiles. Run them as isolated Docker containers. Wire them together into a swarm.

```yaml
name: morning-briefing
mode: autonomous
triggers:
  - type: cron
    schedule: "0 9 * * mon-fri"   # UTC
    default_prompt: |
      Produce the morning briefing.
      Include: weather, calendar events, top headlines.
spec:
  model: anthropic:claude-sonnet-4-6
  instructions: |
    You are a concise morning briefing agent.
    Always end with a one-line summary of the day ahead.
  capabilities:
    - WebSearch
    - Thinking:
        effort: low
```

```bash
miragen run
```

That's it.

---

## Installation

```bash
pip install miragen
```

Requires Python 3.12+.

---

## Concepts

### Agent profiles

Each agent is defined by a YAML profile with two layers:

- **Swarm layer** — miragen-owned fields: name, mode, triggers, tools, approval flow, on-complete behaviour
- **Spec layer** — PydanticAI-owned fields nested under `spec:`: model, instructions, capabilities, model settings

Claude Code agents have `WebSearch` or `WebFetch` only when `capabilities` names them. This includes agents with `harness.posture: engineer`, which used to have both by default.

### Agent modes

| Mode | Behaviour |
|---|---|
| `autonomous` | Cron-triggered, fire-and-forget, return-type void |
| `interactive` | Request-response via `POST /run`, supports streaming |
| `hybrid` | Long autonomous run with a live HTTP query endpoint mid-run |

### One container, one profile — many instances

Each agent **profile** runs in its own Docker container: the container is the environment, permissions and definitions (profile, tools, credentials, resource limits). Containers communicate over a Docker internal network — no host port exposure required for inter-agent calls.

```http
http://researcher-agent:8000/run
```

Within a container, an **instance** is a named conversation/state scope — arbitrarily many can exist, bounded by resources rather than container count. Pass `instance` on `/run` to converse with a named instance (each keeps its own history at `/agent/histories/<instance>.json`); omit it and history-using runs converse with `default` while stateless runs stay ephemeral. At most one turn runs per instance at a time, and `limits.max_concurrent_runs` (default 4, env `MIRAGEN_MAX_CONCURRENT`) caps concurrent turns per container — overflow answers `429 Retry-After`. Cron/interval/startup triggers and managed schedule bindings fire ephemerally by default and opt into persistent state by naming an `instance:`. Design record: [docs/design/instance-model.md](docs/design/instance-model.md).

---

## Quick start

**1. Install miragen**

```bash
pip install miragen
```

**2. Write your tools** (optional)

```python
# tools.py
from miragen import register

@register
async def get_weather(ctx, city: str) -> str:
    ...

@register("speak")
async def tts(ctx, text: str) -> None:
    ...
```

**3. Write an agent profile**

```yaml
# agents/assistant.yaml
name: assistant
mode: interactive
triggers:
  - type: http
spec:
  model: anthropic:claude-sonnet-4-6
  instructions: |
    You are a helpful assistant.
  capabilities:
    - WebSearch
  max_steps: 20
```

**4. Run**

```bash
AGENT_PROFILE=agents/assistant.yaml miragen run
```

Or with Docker:

```bash
docker build -t my-swarm .
docker run -e AGENT_PROFILE=agents/assistant.yaml -p 8000:8000 my-swarm
```

---

## Example project structure

**Per-agent workspace** (recommended — each agent has its own directory):

```fs
my-swarm/
├── agents/
│   ├── morning-briefing/
│   │   ├── agent.yaml
│   │   └── tools.py
│   └── assistant/
│       ├── agent.yaml
│       └── tools.py
├── compose.yml
└── secrets/
    └── anthropic_key.txt
```

**Monorepo** (simpler for small swarms with shared tooling):

```fs
my-swarm/
├── agents/
│   ├── morning-briefing.yaml
│   └── assistant.yaml
├── tools.py              # shared @register decorated functions
├── Dockerfile
├── compose.yml
└── secrets/
    └── anthropic_key.txt
```

## Security

>[!WARNING]
>miragen imposes no security requirements as mandatory, however some good practices are built into this guide.

miragen runs agents inside _docker containers_ by default, although other containerized environments may be supported in the future.
miragen is built with docker-based usage in mind, and recommends _docker secrets_, as well as _non-priviledged users_ within the container to run the application/agent.

Why? [So that this won't be you for real lmao](https://x.com/gilpinskyy/status/2054254470595330363)

>[!CAUTION]
>take care when running agents with shell capabilities or coding tools; agents are vulnerable to [prompt injection](https://en.wikipedia.org/wiki/Prompt_injection) attacks.

miragen uses `Pydantic AI`'s built in hooks to suspend execution for tools defined in the yaml schema as `approval_required` and sends the request notification to the user-defined endpoint.

---

## Docker & Compose

### Pre-built base image (recommended)

A pre-built image is published at `ghcr.io/ieepirzy/miragen:latest`. Use it with volume mounts — no Dockerfile per agent needed.

Each agent workspace is mounted to `WORKDIR /agent` inside the container. `AGENT_PROFILE` defaults to `agent.yaml`, which is the profile filename at the root of that workspace.

```yaml
# compose.yml
secrets:
  anthropic_key:
    file: ./secrets/anthropic_key.txt

x-agent-base: &agent-base
  image: ghcr.io/ieepirzy/miragen:latest
  restart: unless-stopped

services:
  morning-briefing:
    <<: *agent-base
    container_name: morning-briefing
    secrets: [anthropic_key]
    environment:
      ANTHROPIC_API_KEY_FILE: /run/secrets/anthropic_key
      AGENT_PROFILE: agent.yaml
    volumes:
      - ./agents/morning-briefing:/agent

  assistant:
    <<: *agent-base
    container_name: assistant
    secrets: [anthropic_key]
    environment:
      ANTHROPIC_API_KEY_FILE: /run/secrets/anthropic_key
      AGENT_PROFILE: agent.yaml
    volumes:
      - ./agents/assistant:/agent

networks:
  default:
    internal: true
```

### Custom image (monorepo / extra dependencies)

Build your own image when you need shared tooling baked in or extra pip packages:

```dockerfile
FROM ghcr.io/ieepirzy/miragen:latest
COPY tools.py ./
COPY agents/ ./agents/
```

Or from scratch:

```dockerfile
FROM python:3.12-slim
WORKDIR /agent
RUN pip install --no-cache-dir miragen your-extra-dep \
    && adduser --disabled-password --gecos "" agentuser \
    && chown agentuser /agent
USER agentuser
EXPOSE 8000
CMD ["miragen", "run"]
```

### miragend — the swarm lifecycle daemon

Hand-writing a compose service per agent works for a static swarm, but it makes
membership invisible to machines: nothing can enumerate the swarm, and nothing
can create an agent without editing YAML on the host. **miragend** is the
answer — the one process that holds the Docker socket and owns the swarm
workspace (`agents/`, `compose.yml`), exposing agent lifecycle over HTTP so
control planes ([miragen-mcp](https://github.com/ieepirzy/miragen-mcp) for AI
clients, [mirarun](https://github.com/ieepirzy/mirarun) for orchestration) can
create, inspect, and manage agents without ever touching Docker themselves.

This split is deliberate: agents are the *least trusted* processes in the
system (prompt injection, fetched payloads), so they can neither announce
themselves into a registry nor discover peers — swarm membership is derived
exclusively from state the daemon itself maintains, which a compromised agent
cannot forge. The daemon is also a policy choke point: clients ask for "an
agent from this profile", never for "a container with these mounts", so no
client of miragend can request the docker socket, a host bind mount, or an
arbitrary image.

```console
pip install miragen[daemon]
miragend                       # serves on :8000
```

The published image is `ghcr.io/ieepirzy/miragend:latest`
(`Dockerfile.miragend`); it detects the docker socket's GID at runtime, so no
`DOCKER_GID` build argument is needed. Configuration:

| Env var | Meaning |
| --- | --- |
| `MIRAGEN_WORKSPACE` | Swarm workspace root (default `/opt/miragen`) |
| `MIRAGEN_BASE_IMAGE` | Image for created agents (default `ghcr.io/ieepirzy/miragen:latest`) |
| `MIRAGEN_INTERNAL_TOKEN` | Forwarded to created agents to arm their `/run*` guard; also what daemon clients use as `X-Miragen-Token` toward agents |
| `MIRAGEND_TOKEN` | Bearer token guarding the daemon's own API. Empty = unguarded, relying on Docker network isolation (logged loudly) |
| `MIRAGEND_HOST` / `MIRAGEND_PORT` | Bind address (default `0.0.0.0:8000`) |

Surface (all JSON; `Authorization: Bearer $MIRAGEND_TOKEN`; `GET /health` is
never guarded and advertises `capabilities` for version-skew detection):

- **Registry** — `GET /agents` (name, container status, mode, model, and the
  agent's `endpoint` on `miragen-net`), `GET /agents/{name}`
- **Lifecycle** — `POST /agents` (create from a validated profile),
  `PUT /agents/{name}/config`, `POST /agents/{name}/start|stop|restart`,
  `DELETE /agents/{name}`, `GET /agents/{name}/logs`
- **Runs and approvals** (agent-runs/v1) — `GET /agents/{name}/runs`,
  `GET /agents/{name}/runs/{run_id}`, `GET /agents/{name}/runs/{run_id}/events?after=`,
  `GET /agents/{name}/approvals`, `POST /agents/{name}/approvals/{request_id}`
  (forwarded to the agent with its `X-Miragen-Token`; answers are audited; not
  served when agents are isolated)
- **Tools** — `GET/POST /agents/{name}/tools`,
  `GET/PATCH/DELETE /agents/{name}/tools/{tool}`
- **Files** — `GET/PUT/PATCH /agents/{name}/files`
- **Transfer** — `POST /agents/{name}/export`, `POST /agents/import` (not while
  one of the agent's instances is being moved to another runtime). If miragend is
  killed during an export, a hidden `exports/.<agent>-….unchecked` with the agent's
  files stays behind; nothing removes it
- **Validation** — `POST /validate` (in-process `load_profile`, the same code
  path `miragen validate` runs)
- **Schedules** — `POST/GET /schedules`, `DELETE /schedules/{job_id}`
  (one-shot prompt retriggers, persisted in the workspace across restarts)

---

## Agent profile reference

```yaml
# ── Swarm layer ───────────────────────────────────────────────
name: my-agent                    # unique ID, used as container name
                                  # (lowercase letters, digits, - and _; max 63 chars)
mode: autonomous                  # autonomous | interactive | hybrid
agent_type: internal              # optional — internal (default) | external | hybrid;
                                  # who the agent serves, see "Agent type" below

triggers:
  - type: cron
    schedule: "0 9 * * mon-fri"  # 5-field cron, UTC; use weekday names (numeric 0 = Monday)
    default_prompt: |             # optional — injected if no prompt at runtime
      Run the morning briefing.

  - type: http                    # exposes POST /run on the container
    header_prompt: |              # optional — prepended to every /run request
      You are operating in strict mode.

  - type: interval                # fires every N seconds
    every_s: 900                  # >= 10, guards against accidental hot loops
    default_prompt: |              # optional — injected if no prompt at runtime
      Poll the feed.

  - type: startup                 # fires once when the container boots
    delay_s: 5                    # optional, default 0 — wait after boot before firing
    default_prompt: |
      Announce you are online.

approval_required:                # optional — glob patterns for human-in-the-loop
  - "delete_*"
  - "execute_*"
  - "register_*"                  # recommended if agent has code-execution tools

tools:                            # optional — whitelisted @register tool names
  - get_weather
  - speak

on_complete:                      # optional — autonomous run side effects
  log_to: miradb
  notify: telegram
  post_to: https://my-service.com/webhook

limits:                           # optional — spend guardrails, see "Budgets" below
  tokens_per_run: 200000
  tokens_per_day: 2000000
  on_exceeded: skip                # skip | notify

history_max_messages: 200         # optional — cap on /agent/history.json;
                                  # only the newest N messages are kept on load.
                                  # unset = unbounded (today's behaviour).

# ── PydanticAI spec layer ─────────────────────────────────────
spec:
  model: anthropic:claude-sonnet-4-6

  instructions: |
    You are my agent. Be concise.

  model_settings:
    max_tokens: 4096
    temperature: 0.3

  capabilities:
    - WebSearch
    - WebFetch
    - Thinking:
        effort: low               # low | medium | high
    - MCP:
        url: https://my-mcp-server.com/mcp
        name: my-server

  max_steps: 30
```

Profiles are validated **strictly**: unknown keys are rejected with an error naming the offending field, so typos like `aproval_required:` fail at `miragen validate` time instead of silently disabling the feature.

### Agent type: internal, external, hybrid

`agent_type` declares who the agent serves. It is independent of `mode`, which is about how the agent is activated.

| Value | Serves |
|---|---|
| `internal` (default) | The deployment's own people and systems. No extra rules. |
| `external` | The public, e.g. a customer-facing chat without account backing. |
| `hybrid` | Both. Held to the same rules as `external`. |

An `external` or `hybrid` profile is refused at load (`miragen run`, `miragen validate`, miragend's `/validate`, create, config update and import) unless it meets all of the rules below.

**Providers.** The deployment sets `MIRAGEN_EXTERNAL_ALLOWED_PROVIDERS`, a comma-separated list of pydantic-ai provider names such as `anthropic`. **Unset or empty refuses every external/hybrid profile** (fail closed). The shipped [compose.yaml](compose.yaml) sets it to `anthropic` when the operator's env leaves it out (an explicitly empty value is kept and refuses): customer chats may use only providers a transfer analysis covers, which today is Anthropic alone (mirarun ADR-036). Keep it in step with mirarun's `MIRARUN_CUSTOMER_FACING_PROVIDERS`.
- `spec.model` is a pydantic-ai `provider:model` string whose provider (the text before the first `:`) is in the list. The list entries are trimmed and lowercased; the profile's provider is compared exactly as written, so `ANTHROPIC:…` or ` anthropic :…` is refused.
- Provider families need one entry each: `openai` does not admit `openai-chat` or `openai-responses`, and `google-gla` is not `google-vertex`. List every one you allow.
- Listing a router or gateway provider (for example `openrouter` or `litellm`), or pointing a provider at a custom base URL through its environment, admits whatever upstream model that router or URL serves. The allowlist only sees the provider name.
- Subscription harness models (`claude-code:`, `codex:`, `grok-build:`) are refused even if listed: they run on a personal login.
- Every other model the profile names uses an allowed provider too: the `ImageGeneration` capability's `fallback_model`, and a cloud `voice.provider` (e.g. `openai`, checked by name).
- **Inference location.** An `anthropic:` model on an external/hybrid profile is sent with the Messages API's `inference_geo` set to `us`, on every request (streaming included). The value is fixed in code and has no environment variable: no deployment setting can widen it, and changing it needs a transfer analysis for the new geography first. It is applied to the agent's model requests when the agent is built. The parameter exists on the Claude 4.6 generation and later; Anthropic's API returns a 400 error for it on older models (Claude Opus 4.5, Sonnet 4.5, Haiku 4.5 and earlier), so such a profile fails on its first request rather than running without the pin. It covers the `anthropic` provider only: Bedrock and Vertex place inference by their own region settings, outside this check. Internal profiles are unaffected.

**Hosts.** Every outbound URL must have its host in `MIRAGEN_EXTERNAL_ALLOWED_HOSTS`: each MCP capability's `url`, an `http` voice provider's `url`, `approval_webhook` (it receives every gated tool call with its arguments, i.e. the public user's details) and `on_complete.post_to` (every run's output). Hostnames are comma-separated and matched exactly (no wildcards, so `mcp.example.com` does not admit `sub.mcp.example.com`). Unset or empty refuses a profile that has any of these URLs; a profile with none needs no host list.

**Tier, capabilities and code.**
- Base tier (`spec:`) only. (A profile with an `executor:` block is refused for every agent now: that tier is retired.)
- Capabilities are an allowlist: `Thinking`, `ImageGeneration`, `MCP` (host-checked), and `WebFetch` with `local: false` (the provider's native fetch). Refused: `WebSearch` (it falls back to a local DuckDuckGo search when the model has no native search, and the profile cannot turn that off), `WebFetch` with its local fetcher (it would request any URL from inside the deployment), `Peer` (it forwards the public user's text to an agent that is not held to these rules), and every custom `register_capability` entry.
- No local `tools:` and no custom code. miragend refuses, for these agents, a `tools_source` at create, live tool injection (`register_tool`/`edit_tool`), `write_file`/`edit_file` on any code file (`.py`, `.pyc`, `.so`, `.pyd`) or on `agent.yaml` (profile changes go through the validated config update), an import whose archive carries code, and a config update that makes an agent with tools external/hybrid. A code-free `tools.py` (the placeholder a new agent gets) is fine. `miragen run` checks this before it imports `tools.py`.

**Interpolation.** No model, MCP `url`, voice `provider`, voice `url`, `approval_webhook` or `on_complete.post_to` may use `${VAR}` interpolation: the value cannot be checked until it is resolved. `agent_type` itself may never be interpolated, on any profile.

**Memory.** No `memory:` block: a present, non-null `memory` key is refused, whatever it contains (`memory: {}` included; `memory: null` is the same as leaving it out). A public-facing agent keeps no long-term memory of the people it talks to. Per-instance conversation history, which a chat needs, is not long-term memory, but it is still what the public typed: bound it with `history_max_messages` and discard the instance (its `/agent/histories/<instance>.json`) when the conversation ends.

```yaml
name: support-chat
mode: interactive
agent_type: external
history_max_messages: 40
triggers:
  - type: http
spec:
  model: anthropic:claude-sonnet-4-6     # "anthropic" must be in MIRAGEN_EXTERNAL_ALLOWED_PROVIDERS
  instructions: You answer questions about our public documentation.
  capabilities:
    - MCP:
        url: https://docs-mcp.example.com/mcp   # host must be in MIRAGEN_EXTERNAL_ALLOWED_HOSTS
        name: docs
```

`miragen validate --allowed-providers … --allowed-hosts …` checks a profile against lists other than the current environment, and prints the profile's `agent_type`.

miragend reads both lists from its own environment and forwards them into every agent it creates, so its `/validate` and the spawned container apply the same lists. **Narrowing a list does not reach agents that already exist** until they are re-checked: miragend checks against its current lists on create, config update and import, and a container keeps the lists it was created with until its service is regenerated (delete and re-create, import, or a config update that recreates the container). A plain restart re-checks the profile only against the container's own, older lists. After narrowing, re-create or re-import your external/hybrid agents.

Declaring `agent_type` at all implies profile contract v3 ([miragen/profile_contract.py](miragen/profile_contract.py)): a control plane can tell a runtime enforces it when `/health` → `profile_contracts`, the image label `io.miragen.profile-contracts`, or `miragen contract` include `3`, and miragend refuses to spawn such a profile onto an older image. Serialized profiles (`model_dump`, an EDF's `resolved_profile`) omit `agent_type: internal`, so a profile that never declared a public type dumps back to its original contract. Declaring `spec.harness` (the Claude Code harness posture, [docs/design/harnesses.md](docs/design/harnesses.md#engineer-posture)) implies contract v4 the same way. `spec.harness.subagent_model: pin` implies v5; the default `inherit` is omitted from serialized profiles, so it never raises a profile above v4. Declaring `credentials` (per-profile credential grants, [docs/credential-grants.md](docs/credential-grants.md)) implies v6; an empty list is omitted from serialized profiles. Declaring `spec.skills` (catalog skills pinned into the profile) implies v7. Setting `spec.harness.turn_timeout_s` (a per-agent Claude Code turn timeout) implies v8; unset, it is omitted from serialized profiles. A `native:` model, or `spec.native` (miragen's own harness, [docs/design/native-harness.md](docs/design/native-harness.md)), implies v9.

### Environment interpolation

Any string value in the profile can reference an environment variable, so the same YAML works unchanged across deployments instead of hardcoding webhook URLs, MCP server URLs, or channel IDs:

```yaml
on_complete:
  post_to: ${WEBHOOK_URL}                       # fails miragen validate if unset

spec:
  capabilities:
    - MCP:
        url: ${MCP_URL:-http://mcp:9000}        # falls back if unset
```

- `${VAR}` — substituted with the environment variable's value; validation fails with the variable name and its YAML path (e.g. `spec.capabilities[0].MCP.url`) if it's unset.
- `${VAR:-default}` — falls back to `default` when `VAR` is unset. An empty-string env value still counts as set.
- `$${VAR}` — escape hatch, renders the literal text `${VAR}`.
- Interpolation runs on every string value, including inside multi-line `instructions` blocks, but never on dict keys or non-string values (ints, bools stay untouched).

Agent containers managed by miragend get the `*_API_KEY` env vars their profile is entitled to ([docs/credential-grants.md](docs/credential-grants.md)), and a `${FOO_API_KEY}` reference itself entitles the profile to that key. File-based `*_FILE` secrets are resolved into the environment before the profile loads, so secrets are interpolatable out of the box. Be careful interpolating secrets into `instructions`, though: that puts them in the model's context window.

### Budgets

Autonomous + cron + LLM = unbounded spend. `max_steps` caps round-trips per run, but nothing caps tokens on its own — `limits` does:

```yaml
limits:
  tokens_per_run: 200000     # optional, >= 1 — per-run cap in budget tokens
  tokens_per_day: 2000000    # optional, >= 1 — rolling UTC-day cap, enforced by miragen
  on_exceeded: skip          # skip (default) | notify — what a blocked scheduled run does
```

At least one of `tokens_per_run` / `tokens_per_day` must be set — an empty `limits: {}` block fails `miragen validate` as dead config.

- **`tokens_per_run`** caps a run's [budget tokens](#what-a-budget-token-is), checked by the in-flight reserve; the model tier also wires it into PydanticAI's `UsageLimits(total_tokens_limit=...)`, whose total counts cache reads in full. Exceeding it ends the run with PydanticAI's own usage-limit error; the [run record](#run-records) is written with `status: failed`, `exit_reason: usage_limit` and that error as `error`.
- **`tokens_per_day`** is a rolling UTC-day sum of budget tokens across this agent's run records, failed and stopped runs included (a run with no recorded usage — e.g. one that failed before the model responded — counts as 0, not unbounded). Checked before every run starts:
  - A cron/interval/startup run over budget is **skipped**, with a log line. If `on_exceeded: notify`, the `on_complete.notify` handler fires with a message that says whether the budget is spent or only held for running runs (not `log_to` or `post_to` — there's no run output to log).
  - `POST /run`, `/run/async`, `/run/stream`, `/runs` and `/instances/{name}/turns` return `429` with the used/limit counts and the UTC reset time in the message.
  - A running run holds `tokens_per_run` of the day's budget until it ends, and without `tokens_per_run` all that is left. So what is left of the day divided by `tokens_per_run`, rounded up, is how many runs can go at once. A `429` for that reason says how many tokens are held: a retry can work once those runs have ended.
  - The budget resets at UTC midnight — yesterday's records never count against today.

#### What a budget token is

**Without a rates source** (the default), uncached input, cache writes and output count one budget token per token, and cache reads are left out.

**With a rates source configured** (below), uncached input and output still count one budget token per token, and cache reads and writes are weighted by the model's own rates relative to its fresh-input rate:

| Tokens | Weight |
|---|---|
| uncached input, output | 1 |
| cache reads | `cached_input / input` |
| cache writes, 5-minute TTL | `cache_write / input` (1 when the source gives no write rate, logged once per model) |
| cache writes, 1-hour TTL | `cache_write_1h / input` (when absent, the dearest known write weight: the 5-minute weight or 1, whichever is higher; the dearer of the two TTL weights when the run doesn't report the split) |

When a run reports per-request usage (`usage.calls`), each request is weighted by the model it reports; usage the requests don't account for is weighted by the run's model: the model its run record names, which is the profile's (`spec.model`) when the run started. So a new model in the profile does not weigh the earlier runs of the day again. A record from before every run named its model is weighted by the profile's current one. Rates are always the source's current table, so today's spend follows today's rates. Each request rounds up, so the result is always a whole number.

A reported model is matched to a rates entry by, in order: the exact string (or without a provider snapshot date such as `-20260901`); the run's model when the reported id is its id without the `provider:` prefix (`anthropic:claude-x` ↔ `claude-x`); the reported id under the run model's provider prefix; then any entry whose id without the prefix is the reported id (a harness reports the API model behind its selector). When several entries match, each weight is the highest among them.

**With a source, budgets never undercount.** For a model the source doesn't list, or one rated at zero (flat-rate subscription harnesses, whose ratios mean nothing), cache reads and writes count in full. Each such model is logged once.

**After a change of model**, the day's earlier runs keep the weight of the model they ran on, so an agent that is over `tokens_per_day` can stay blocked until midnight UTC. That includes earlier runs that count in full because their model was mistyped, is rated at zero, or has just been taken out of the rates. Raising `tokens_per_day` frees the agent sooner; so does listing the earlier model in the rates, when it is missing there.

**Upgrading.** Nothing changes until you configure a source: with none, budgets count exactly as before (cache reads left out), and the agent logs one line at startup saying so. Once a source is configured, cache reads start counting (at the model's ratio, or in full for models it can't weight), so cache-heavy agents spend their budgets faster. Check `tokens_per_run` / `tokens_per_day` on those agents, and make sure the source lists every model they use, harness models included.

MiraGen keeps no rates of its own (`tests/test_telemetry.py` guards against a rate table in the code). It reads them from one configured source:

| Variable | Meaning |
|---|---|
| `MIRAGEN_MODEL_RATES_URL` | An http(s) endpoint serving the rates document, typically a control plane's model catalogue. Fetched at startup and on every refresh; the last good copy is kept under the runs directory (`model-rates/rates.json`), so a restart without network still has rates. A failed fetch keeps the last good rates. |
| `MIRAGEN_MODEL_RATES_TOKEN` | Optional bearer token for the URL (`MIRAGEN_MODEL_RATES_TOKEN_FILE` works like every `*_FILE` secret inside the agent container; miragend forwards only the plain `_TOKEN`). |
| `MIRAGEN_MODEL_RATES_REFRESH_S` | Refresh interval in seconds; default 900, minimum 30. Each fetch has 10 s of wall clock in total. With no copy on disk, startup waits up to 5 s for a first fetch. |
| `MIRAGEN_MODEL_RATES_PATH` | A local rates document instead of a URL, for self-hosting. Re-read when it changes. The URL wins when both are set. (Not `_FILE`: that suffix means a secret file, which startup reads into the variable without the suffix.) |

miragend forwards `MIRAGEN_MODEL_RATES_URL`, `_TOKEN` and `_REFRESH_S` from its own environment to every managed agent.

The rates document, per million tokens, decimals as strings. Only the ratios matter, so the currency is irrelevant. Unknown fields are ignored, and a malformed entry is skipped with a log line:

```json
{"models": {
  "anthropic:claude-x": {"input": "2.00", "cached_input": "0.10",
                         "cache_write": "2.50", "cache_write_1h": "4.00", "output": "10.00"},
  "deepseek:deepseek-x": {"input": "0.15", "cached_input": "0.003", "output": "0.60"}
}}
```

`cache_write` and `cache_write_1h` are optional. Other sources plug in through the `RatesSource` protocol in `miragen/model_rates.py`.

Currency conversion and cross-agent (swarm-wide) budgets are out of scope: this is a token-count circuit breaker, not a billing system.

---

## Capabilities

Built-in capabilities map directly to PydanticAI:

| Name | Config | Notes |
|---|---|---|
| `WebSearch` | — | Uses native model search where available |
| `WebFetch` | `local: bool` | Fetches URLs |
| `Thinking` | `effort: low\|medium\|high` | Extended reasoning. With a `claude-code:` model it is the effort Claude Code runs at: `low`, `medium`, `high`, `xhigh` or `max`, as far as the model has it |
| `ImageGeneration` | `fallback_model: str` | Image generation |
| `MCP` | `url: str`, `name: str` | Attach an MCP server |
| `Peer` | `agents: list[str]`, `timeout_s: int` (default 120) | Injects `call_agent(agent, prompt)` — swarm-to-swarm calls, restricted to an explicit allowlist |

### Swarm calls

`Peer` injects one tool, `call_agent`, that POSTs to another agent's `/run` over the Docker internal network:

```yaml
spec:
  capabilities:
    - Peer:
        agents: [researcher, writer]
        timeout_s: 120
```

Calls to agents outside the allowlist are rejected before any network request is made — `call_agent` returns an `ERROR: ...` string (never raises) naming the allowlist, so the model can self-correct. Connection failures and timeouts also come back as explanatory strings rather than exceptions.

Since the injected tool is named `call_agent`, gate it like any other tool with `approval_required: ["call_agent"]` if you want a human in the loop before an agent calls a peer.

Register custom capabilities from user code:

```python
from miragen import register_capability
from pydantic_ai.capabilities import AbstractCapability

class MyMemoryCapability(AbstractCapability):
    ...

@register_capability("Memory")
def _(cfg):
    return MyMemoryCapability(size=cfg.get("size", 1000))
```

Then use in YAML:

```yaml
capabilities:
  - Memory:
      size: 5000
```

> **Note:** MCP tools are injected automatically via the `MCP` capability. They do not need to appear in the `tools` whitelist — that is only for locally registered Python functions.

---

## Memory

A `memory:` block binds the agent to the central memory service (Loimi's `/memory/v1`; design record: [docs/miragen-memory-agent-architecture-pass.md](docs/miragen-memory-agent-architecture-pass.md)). Loimi owns persistence enforcement; miragen owns the lifecycle: at every run boundary the instance's **working state** is restored by identity (no search) and injected together with the versioned memory-use guide as per-run system-prompt data — transient by construction, never saved into conversation history — and the run outcome is captured as an idempotent durable event. Manifests record exactly which revisions were injected.

```yaml
memory:
  backend: loimi
  endpoint_env: LOIMI_MEMORY_URL        # env var NAMES; the minted principal
  credential_env: LOIMI_MEMORY_TOKEN    # token itself never enters the profile
  scopes:
    read: [profile:my-agent, group:project-a]
    propose: [profile:my-agent]
    default_write: profile:my-agent
  hooks:
    mode: boundary_only                 # native_required refuses to boot on
                                        # (reserved)
```

**External sessions** (Claude Code / Codex / Grok Build launched from a shell or by mirarun, not by MiraGen) join the same substrate through `miragend`'s session plane and the stdlib-only `miragen-hook` adapter; the local `miragend` writes the Codex and Grok Build hooks, Codex hook trust and the bridge MCP entry itself (`harness_setup`) — see [docs/external-sessions.md](docs/external-sessions.md).

**The local console** (`miragen-console`) is a small loopback web UI beside `miragend`: what needs you, what is running, and each run's steps classified and grouped into phases, across local agents, remote agents and external sessions — see [docs/console.md](docs/console.md).

Agents get `memory_checkpoint` / `memory_remember` / `memory_read` tools; the same surface is also served as the `/mcp/memory` MCP mount. **Native harness hooks**: `miragen memory-hook <harness>` is a hook bridge for harnesses that run shell hooks (nothing in miragen installs it any more: the retired codex executor wrote it into `CODEX_HOME/hooks.json`, and the codex harness keeps that file out). It reads one hook event on stdin, captures it idempotently, answers session starts with the guidance + working-state packet as `additionalContext`, and fails open — a broken memory service never blocks the agent. (`hooks.mode: native_required` is still accepted, but nothing enforces it since the executor tier, its only consumer, was retired.) A write counts as saved only when the tool answers `accepted` — outages degrade **explicitly** (`persistence_unavailable`, a degraded line in the injected guide, counters on `/health`), never as "no relevant memories". Deliver both env vars into managed containers via `MIRAGEND_AGENT_ENV_PASSTHROUGH`.

The wire contract is the miragen-owned **[memory backend protocol](docs/memory-backend-protocol.md)** — Loimi is the blessed implementation, `backend: ephemeral` is the built-in in-process one (full lifecycle, zero durability, zero external services — dev/demo), and anything that passes `miragen memory-conformance <url>` (12 behavioral checks; `--ephemeral` self-tests the built-in) is a conforming backend.

**Recall** (`memory.recall`, on by default when a model is resolvable): at each boundary the optional lane runs a bounded hybrid search over the profile's read scopes, a **zero-or-more relevance selection** (one model call on cache misses; selecting nothing is normal), then canonically re-renders the chosen records under a budget — selector failure injects *nothing* rather than stuffing neighbors, and the packet says so. The extraction worker (`miragen memory-worker`, requires `memory.extraction.enabled`) consolidates captured events into proposed memories behind three demote-only gates, and with `--embed-url` also backfills dense-channel embeddings, with the space identity pinned by whatever endpoint actually embedded the text.

---

## Runtime tool library

Default tools every agent gets across harnesses (`runtime_tools:` block; capability `runtime-tools/v1`). First member: **scheduling** — `schedule_wakeup(prompt, in_minutes|at|cron|every_minutes)` books a future run of the agent itself as a managed schedule binding (one-shots fire once then delete themselves, and one whose run can't start then, because the day's budget is spent or the instance is busy, [is tried again later](docs/design/managed-schedules.md#5-firing-semantics); fires land on the same instance with full provenance/budget/admission), plus `list_schedules` and `cancel_schedule` (an agent can only cancel schedules it created). The agent gets them as tools. Interactive-mode agents never get them — a self-scheduled fire is self-activation.

---

## Voice

A `voice:` block gives an agent a mouth ([docs/design/voice.md](docs/design/voice.md)). miragen owns the speak contract: the `http` provider POSTs `{"text", "voice", "agent"}` (optional bearer auth via `api_key_env`) to any endpoint implementing it — the endpoint owns synthesis *and* playback, answering `202/204` (it played the audio) or an `audio/*` body, which miragen stores under the run (`/agent/runs/<run_id>/audio/`, referenced as `audio_artifacts` on the record). Cloud providers (`openai`) synthesize to bytes; the artifact is the deliverable.

```yaml
voice:
  provider: http                  # http | openai
  url: http://tts.lan:8880/speak  # http provider: your endpoint
  # provider: openai              # cloud: api_key_env defaults to OPENAI_API_KEY
  # model: gpt-4o-mini-tts        # cloud model override
  voice: alloy                    # default voice id, provider-defined
```

The block grants three surfaces: a `speak(text, voice?)` tool on the agent, the same tool served as the `/mcp/voice` MCP mount, and `on_complete.speak: true` to voice a scheduled run's output. Credentials ride the daemon's `*_API_KEY` forwarding: the voice's `api_key_env` (default `OPENAI_API_KEY` for `openai`) is an implied grant ([docs/credential-grants.md](docs/credential-grants.md)).

---

## HTTP API

Every agent container exposes:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check; includes `last_run`, `pending_approvals`, live `concurrency` state |
| `/run` | POST | Trigger a run and wait for the result (all modes); optional `instance` |
| `/run/async` | POST | Trigger a run, return immediately with a `run_id`; optional `instance` |
| `/instances` | GET | Known instances: history sizes, running state, latest run |
| `/instances/{name}` | DELETE | Discard an instance's conversation state (history + sidecar) |
| `/run/stream` | POST | Streaming run (interactive / hybrid); the response carries an `X-Miragen-Run-Id` header for correlating with `GET /runs/{id}` |
| `/runs` | GET | List recent run records, newest first |
| `/runs/{run_id}` | GET | Full record for one run (accepts a unique id prefix) |
| `/history` | GET | Read-only slice of persisted conversation history (`?limit=` or `?run_id=`) |
| `/approvals` | GET | List pending `approval_mode: queue` requests |
| `/approvals/{request_id}` | POST | Resolve a pending approval request |
| `/approvals/{request_id}/outcome` | GET | A resolved async approval's outcome (`approval_delivery: async`) |
| `/profiles/resolve` | POST | Validate + resolve an EDF (canonical doc, SHA-256, executable profile) without starting a run |
| `/runs` | POST | Idempotent, provenance-carrying run launch from a resolved EDF (durable before ack) |
| `/runs/{run_id}/snapshot` | GET | Immutable resolved-EDF snapshot persisted at launch |
| `/runs/{run_id}/events` | GET | Run event stream: tail read, or cursor replay with `?after=&limit=` |
| `/runs/{run_id}/abandon` | POST | Stop a running run ([contract](docs/design/mirarun-substrate-contracts.md#stopping-a-run-run-cancelv1)). `200` with the record: `abandoned` once it has stopped, or still `running` with `cancel_requested_at` if it could not stop within 5 s; `409` if it had already ended |
| `/runs/{run_id}/resume`, `/publications` (POST), `/diff` (GET) | | Run control of the retired executor tier. Kept so MiraRun's calls get a reasoned `400` (a model-tier run has no workspace, diff or intervention) rather than a `404`, which MiraRun reads as "the backend lost the run" |
| `/schedules` | GET | List managed schedule bindings with versions and next fire times |
| `/schedules/{name}` | PUT | Create/update a managed binding (compare-and-swap via `expected_version`) |
| `/schedules/{name}` | DELETE | Remove a binding and unregister its job (optional `?expected_version=`) |

**Request**
```json
{ "prompt": "What is the weather in Helsinki?" }
```

**Response**
```json
{ "output": "Currently 14°C and overcast in Helsinki.", "run_id": "3f2a1b9c..." }
```

### Run records

Every run — cron, `/run`, or `/run/async` — is persisted as a JSON file under `/agent/runs/` with its status, timing, token usage, and a tool-call trace. This is what `docker logs` could never give you: "what did this agent do last night, and what did it cost?"

```
GET /runs?limit=20&status=succeeded
→ {"count": 3, "runs": [{"run_id": "...", "status": "succeeded", "trigger": "cron",
                          "prompt_preview": "...", "duration_s": 4.2, "usage": {...}}, ...]}

GET /runs/3f2a1b9c
→ {"run_id": "3f2a1b9c...", "status": "succeeded", "output": "...", "tool_calls": [...], ...}
```

A run that fails keeps what is known of it: the text so far as `output`, the tool calls, the usage, and `exit_reason` (`usage_limit` for `tokens_per_run` or `max_steps`, `timeout`, or `error` for anything else). What the harness could not say is `null`, not 0. A request that was cut in the middle of its answer may be missing from the usage, so a failed run's total can be too low. A call that was in progress has `ok: false` and `outcome: "unknown"`: it may have taken effect.

`/run/async` is the non-blocking counterpart to `/run` — useful when a caller (notably miragen-mcp, with its own timeout) can't hold a connection open for a long-running agent:

```
POST /run/async {"prompt": "..."} → 202 {"run_id": "...", "status": "running"}
```

If the container is killed mid-run, the interrupted record is marked `interrupted` (not left `running` forever) the next time it starts. Retention defaults to the newest 200 runs; override with `MIRAGEN_RUN_RETENTION`.

### History

`GET /history` is a read-only view of one instance's conversation history, persisted at `/agent/histories/<instance>.json` (`?instance=` selects it; default `default` — a pre-instance `/agent/history.json` is adopted as `default` on first boot). Messages are flattened to plain `{"role", "content"}` pairs.

```
GET /history?limit=20
→ {"message_count": 12, "messages": [{"role": "user", "content": "..."}, ...], "run_id": null, "from_start": null}

GET /history?run_id=3f2a1b9c&instance=support
→ {"message_count": 8, "messages": [...], "run_id": "3f2a1b9c...", "from_start": true}
```

Without `run_id`, returns the newest `limit` messages (default 20, max 200). With `run_id`, returns the history up to that run's last message, and nothing of a later run, correlated via the instance's `<instance>.runs.jsonl` sidecar. That is what the run saved, less what is gone since: older messages that `history_max_messages` dropped, and a last tool result that is now stored in one message with the next prompt. `from_start` says whether the messages go back to the start of the conversation: `false` when older ones were dropped, `null` when it can't be told, as when the first run's record has been pruned. Without `run_id` it is always `null`. An unknown or non-history-saving `run_id` returns `404`, and so does a run whose messages are not in the history (any more). A run saved by a version that did not yet write `messages_run_id` to the sidecar is cut by its number of messages, so its answer can hold later turns, and its `from_start` is always `null`: `true` or `false` means that nothing of a later run is in the answer. If the instance has no history yet, returns an empty list rather than erroring.

---

## CLI

```bash
miragen run                              # start the agent server
miragen run --tools my_tools             # custom tools module
miragen run --port 9000                  # custom port
miragen validate agents/morning.yaml    # validate a profile without starting
miragen validate agents/*.yaml           # validate several; exit 1 if any is invalid
```

Environment variables: `AGENT_PROFILE`, `TOOLS`, `HOST`, `PORT`.

### Validating profiles in CI

`miragen validate` runs the same loader as `miragen run` (schema, strict keys, `agent_type` rules, `${VAR}` interpolation) without starting a server or reaching any upstream. Pin the miragen version you deploy so CI checks against the schema that will run:

```yaml
# .github/workflows/profiles.yml
name: Validate agent profiles
on: [pull_request]
jobs:
  validate:
    runs-on: ubuntu-latest
    env:
      MIRAGEN_VERSION: "0.2.0"   # the version your image runs
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install "miragen==${{ env.MIRAGEN_VERSION }}"
      - run: miragen validate agents/*/agent.yaml
        env:
          # A profile's ${VAR} must be defined, as at runtime. Placeholders
          # are enough for validation; no real credentials are needed.
          WEBHOOK_URL: https://example.invalid/hook
```

One `--tools` module (default `./tools.py`) is imported for the whole run. Profiles that register capabilities from their own directory's `tools.py` need one `miragen validate` per directory, run from that directory.

Capabilities are printed by name only (`MCP(github)`), never with their interpolated URLs or headers, and errors name a malformed capability's keys, not its values.

---

## Approval flow

When an agent tries to call a tool whose name matches a glob in `approval_required`, execution suspends until a human approves or denies it. miragen does not hardcode any notification channel — you wire in your own.

### How globs work

```yaml
approval_required:
  - "delete_*"     # matches delete_file, delete_user, …
  - "execute_*"    # matches execute_shell, execute_code, …
  - "fs_write"     # exact match
```

Standard `fnmatch` glob syntax. Patterns are checked against the tool name at call time.

### register_approval_handler

```python
# tools.py
from miragen import register_approval_handler, ApprovalRequest, ApprovalResponse

@register_approval_handler
async def _(request: ApprovalRequest) -> ApprovalResponse:
    # request.agent_name, .tool_name, .tool_args, .request_id, .tool_defaults
    msg = f"Approve {request.tool_name}({request.tool_args})?"
    approved = await send_telegram_and_wait(msg)
    return ApprovalResponse(approved=approved)
```

The handler must be `async`. It is a single slot — only one handler per container. If no handler is registered and no webhook is configured, what happens next is governed by `approval_mode` (below) — by default, miragen logs a warning and **auto-approves** (fail open). This is intentional: unconfigured approval gates should not silently break agents during development.

### approval_webhook

For a no-code alternative, set `approval_webhook` in the agent profile. miragen will `POST` an `ApprovalRequest` JSON body to that URL and expect an `ApprovalResponse` back:

```yaml
approval_webhook: https://my-approval-service.com/review
```

```json
// POST body (ApprovalRequest)
{
  "agent_name": "researcher",
  "tool_name": "delete_file",
  "tool_args": {"path": "/data/report.csv"},
  "request_id": "550e8400-e29b-41d4-a716-446655440000"
}

// Expected response (ApprovalResponse)
{ "approved": true }
{ "approved": false, "prompt": "That file is read-only, try another path." }
```

On the native harness, a call that leaves out arguments with a default also has `tool_defaults`: what the tool will use for them (`{"recursive": true}`). Show it to whoever approves. In all other cases the field is not there.

If `prompt` is set in the response, it is folded back into the agent's context before execution resumes (approved) or is included in the denial message (denied). A registered handler always takes precedence over `approval_webhook`.

If the handler or the webhook fails instead of answering (it raises, cannot be reached, answers an HTTP error or something that is not an `ApprovalResponse`), the call does not run. The model is told that no approval was received and what kind of failure it was, never the failure's own text, which can hold a secret; the details of a handler that crashed are in the agent's log. The run goes on, as after a refusal, and can end `succeeded`: its record and events show the call with `outcome: "not_run"` and the same `reason`. If the model keeps trying until its retries run out, the run fails and its `error` ends with that reason.

### approval_mode: what happens with no handler or webhook

```yaml
approval_mode: open        # open | strict | queue   (default: open)
approval_timeout_s: 300    # queue mode only — how long a request may wait
```

Precedence is always: registered handler > `approval_webhook` > `approval_mode`. `approval_mode` only matters once neither of those is configured for a gated call:

| Mode | Behaviour |
|---|---|
| `open` (default) | Auto-approve with a warning — today's behaviour, unchanged. |
| `strict` | Deny immediately with an explanatory message. The denial is a `ModelRetry` (the model gets a chance to try something else), not a crash. |
| `queue` | Park the request; a caller resolves it over HTTP (below). Denied after `approval_timeout_s` if nobody responds. |

`miragen validate` rejects `approval_mode`/`approval_timeout_s` set without `approval_required` — that combination is dead config, almost always a typo.

### Queue mode: resolving over HTTP

With `approval_mode: queue`, a gated call parks in an in-memory queue instead of blocking on a handler or webhook — this is what turns miragen-mcp (and a human driving Claude) into an approval channel with zero custom webhook code.

```
GET /approvals
→ {"count": 1, "approvals": [{"request": {"agent_name": "researcher",
     "tool_name": "delete_file", "tool_args": {"path": "/data/report.csv"},
     "request_id": "..."}, "created_at": "...", "expires_at": "..."}]}

POST /approvals/{request_id}
{ "approved": true }
{ "approved": false, "prompt": "That file is read-only, try another path." }
→ {"resolved": true}
```

### Async delivery: the turn doesn't wait

```yaml
approval_mode: queue
approval_delivery: async   # blocking (default) | async
```

With `blocking`, a gated call waits inside the turn until someone answers it. With `async` the gated call answers at once, and the turn goes on:

```json
{"status": "approval_pending", "code": "ab12cd",
 "message": "Approval requested (code ab12cd). 'book' has NOT run yet. …"}
```

The request is queued as usual (`GET /approvals` shows `"delivery": "async"`).

- **Approve.** `POST /approvals/{id}` with `approved: true` runs the call itself, then returns its outcome:
  - It uses the arguments frozen at request time and the same upstream, credential and `allowed_tools`.
  - It runs under the asking turn's run id and instance.

  ```json
  {"resolved": true, "outcome": {"approved": true, "executed": true, "ok": true, "outcome": null,
    "result_text": "…", "truncated": false, "tool_name": "book", "tool_args": {…},
    "run_id": "…", "instance": "chat", "approver_note": null}}
  ```

  The client delivers the outcome as a later message; Mira's relay pushes it into the chat.

  If the tool's server could not be reached or refused the sign-in, the outcome says `executed: false`. If the server took the call and then hung up, or answered with an HTTP error, it is `executed: true, ok: false, outcome: "unknown"`: it isn't known whether the call ran, and `result_text` says so. It is not made again.

  **Not covered yet:** if the server's answer breaks off before its end, or it answers with a 202 or something that isn't JSON, the POST doesn't return and there is no outcome (#360).
- **Deny or expire.** A denied or expired request never runs. The outcome says `executed: false`, plus `reason` or `expired`.
- **Answering twice is a 404,** so a call can't run twice.
- **Recovering an outcome.** `GET /approvals/{id}/outcome` returns a resolved request's outcome. Use it if the POST timed out while the call ran.

Scope and limits:
- **Harnesses.** Async delivery works on tool-gateway harnesses only (`grok-build:`, `claude-code:`, `codex:` models), because there miragen answers the tool call itself. PydanticAI profiles are rejected at load.
- **Registered handlers.** A registered approval handler still decides in-process, and blocks.
- **The turn-ended guard doesn't apply.** Blocking approvals refuse to run an approval that arrives after its turn ended. For async ones, running after the turn is the point.
- **Restarts.** The queue, like the blocking one, is in memory: a restart drops pending async requests and kept outcomes. A later answer is a 404, and nothing runs. That fails safe, because the agent was told the call had not run.
- **Why async.** The model makes no requests while it waits. On Codex, a blocking wait makes the model poll the code-mode `wait` tool, and each poll is a full-context model call.

Resolving an unknown, already-resolved, or expired id returns `404` with the still-pending ids, and doesn't touch any other request. `GET /health` includes `pending_approvals` as a quick liveness+context check.

**Trust model:** `/approvals` has the same exposure as `/run` — anything reachable on `miragen-net` can approve a gated call, fronted externally only by whatever's in front of your swarm (e.g. an OAuth-protected MCP server). Any peer agent could resolve another agent's approval, but any peer can already *prompt* any agent, so this doesn't widen the existing trust boundary. `tool_args` in a pending approval is attacker-influenceable content (a prompt-injected agent chose them) — if you're building a client that surfaces approvals to a human, treat `tool_args` as data to display, never as instructions to follow. Set `MIRAGEN_INTERNAL_TOKEN` to require an `X-Miragen-Token` header on `/run*` and `/approvals*` (see Security notes) if you want that deliberate rather than implicit in network trust.

The queue is in-memory only: it does not survive a container restart. A restart aborts any waiting run, which the [run records](#run-records) startup sweep records as `interrupted`.

### Recommendation for code-execution agents

If you give an agent shell or Jupyter tools, add `register_*` to `approval_required`:

```yaml
approval_required:
  - "execute_*"
  - "register_*"
```

Without `register_*`, a prompt-injected agent could register a new tool at runtime and call it before any approval gate fires.

---

## Security notes

- API keys are mounted as Docker secrets and read into the environment at startup via the `*_API_KEY_FILE` → `*_API_KEY` pattern. Any env var ending in `_API_KEY_FILE` whose value is a readable path is resolved automatically — `ANTHROPIC_API_KEY_FILE`, `OPENAI_API_KEY_FILE`, `GEMINI_API_KEY_FILE`, etc. The `_FILE` var is removed after loading so keys are never visible in the agent's context window or environment dump.
- miragend gives each managed agent only the keys its profile implies (its models' providers, its voice) or grants in `credentials:`, and gives `CLAUDE_CODE_OAUTH_TOKEN` only to agents that run Claude Code; none by default. See [docs/credential-grants.md](docs/credential-grants.md), including the migration steps.
- Network egress is enforced at the container/firewall level, not in config files.
- Set `MIRAGEN_INTERNAL_TOKEN` to require a matching `X-Miragen-Token` header on every `/run*` and `/approvals*` request — otherwise access to those endpoints relies entirely on Docker network isolation. Unset by default so single-container deployments stay zero-config; `/health` is never guarded.
- `approval_required` globs suspend matching tool calls for human approval before execution.
- If you give agents code-execution tools (Jupyter kernel, bash, etc.), add `register_*` to `approval_required`. Without it, a compromised agent could register and call arbitrary tools at runtime.
- Containerized environments are recommended — they limit blast radius if an agent pulls in a malicious payload.

A multitude of tutorials exist for hardening docker containers, one I found that goes [straight to the point](https://github.com/ieepirzy/container-hardening/blob/main/README.md). I recommend checking it out.

---

## Control-plane contracts (EDF, idempotent launch, event replay)

For an external control plane (MiraRun), miragen speaks three
substrate contracts (design record:
[docs/design/mirarun-substrate-contracts.md](docs/design/mirarun-substrate-contracts.md)):

- **`POST /profiles/resolve`** — strictly validates a `mirarun.io/v1alpha1`
  Environment Definition File, expands defaults/presets deterministically, and
  returns the canonical document, its SHA-256, the executable profile, and
  repository/secret binding plans — without starting a run.
- **`POST /runs`** — launches one run with a caller
  `idempotency_key` and product `provenance`, persisted durably *before* the
  launch is acknowledged. A repeated key returns the original run instead of
  launching twice; if the process dies mid-dispatch, the swept `interrupted`
  record is what the retried key surfaces. When an EDF is supplied, the
  immutable resolved snapshot is persisted per run (`GET /runs/{id}/snapshot`).
- **`GET /runs/{id}/events?after=N`** — cursor-based replay over the same
  durable event stream: every event carries a per-run monotonic `seq` and a
  schema version, so a projector can page, deduplicate by `(run_id, seq)`, and
  rebuild from `after=0` at any time. Plain tail reads work unchanged.

`GET /health` advertises the installed version and the served contract
capabilities for client feature detection.

---

## Roadmap

- **Interactive conversation history** _(in progress)_ — `use_history: bool` on `/run`. Persists conversation turns to `/agent/history.json` using PydanticAI's `ModelMessagesTypeAdapter`. Stateless by default, opt-in continuity. `history_max_messages` caps unbounded growth (newest N kept); `GET /history` exposes it read-only. Semantic retrieval (RAG) is still open.
- **Autonomous vs interactive history split** — The agent's autonomous working memory (tool calls, cron run observations) and the `/run` interactive conversation history are kept as separate stores. Interactive history is not injected into autonomous context by default — the agent stays focused. It can access interactive history explicitly via a tool call when needed.
- **Hybrid mode interrupt handler** — When `/run` hits a hybrid agent mid-autonomous-run, the interrupt handler selectively decides what context from the interactive history to inject before resuming.
- **RAG over history** — Instead of injecting full conversation history into context, the agent retrieves only relevant parts via semantic search. Keeps token usage low for long-running agents.
- **Session key isolation** — Per-caller conversation history for multi-user deployments. Currently deferred — one global history per agent.
- **Scaffold/init command default model** — `deepseek-chat` was deprecated July 24 2026. There's no scaffold/init CLI command yet, but when one is added, it should default to `deepseek:deepseek-v4-flash` rather than the deprecated model.

---

## License

MIT

### Connecting independently hosted agents

Set `MIRAGEND_REMOTES_CONFIG` to a YAML file on the daemon host and set
`MIRAGEND_TOKEN` for the daemon API. A desktop can use `MIRAGEND_LIFECYCLE=off`
without Docker or a session configuration. Each alias points directly at an
agent API accessible from this host. Example with LAN and Tailscale addresses:

```yaml
home:
  url: https://agent.home.arpa:8000
  token_file: home.token
cloud:
  url: https://agent.example.ts.net
  token_file: cloud.token
```

Store each agent's MIRAGEN_INTERNAL_TOKEN in its own protected file relative
to the YAML file or at an absolute path. Tokens are reread per request.
Restart the daemon after editing the YAML. Plain HTTP sends tokens and
conversation data in cleartext, so use HTTPS on unencrypted networks.

When /health advertises remote-agents/v1, use the daemon bearer to fetch
GET /remote-agents. Combine its agents array with the managed list when
registry/v1 is present, keying by source and name. Each remote has a stable
name (alias), status (online, offline or credential_error) and, when online,
the reported agent name. Online means /health answered, which does not
verify the token. Lifecycle actions apply only to managed entries.

Under /remote-agents/{alias}, the following paths use agent response formats:

- GET /instances and GET /history?instance=default&limit=20
- POST /instances/{instance}/turns with JSON prompt and idempotency_key.
  Use the returned turn_id as run_id for polling. Reuse the same key on retry after a timeout.
- GET /runs?limit=20 and GET /runs/{run_id}
- GET /runs/{run_id}/events?after=0, polling with next_after for subsequent pages

A missing credential returns 503, connection or authentication failures 502,
and timeouts 504. Other agent 4xx responses retain their status.
