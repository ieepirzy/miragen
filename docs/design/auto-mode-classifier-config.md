# Auto-mode classifier and MiraDesign pairing: making pairing not depend on the model

Status: proposal for the claude.ai organization admin. Nothing here is applied.

## Problem

In an auto-mode cloud session the classifier denied `mcp__muutto365-agentic-pm-sys__start_session`
("Destructive or Unwanted Actions"), although organization instructions require
every agent to pair with MiraDesign at session start. The likely built-in rules
are the soft-deny rules `External System Writes` and
`Unrequested Commit in a Connected App`; the call registers a session record on
an external-looking MCP server and nothing in the environment says the server
is trusted. This is an inference: the classifier gave only the category.

## What can change it (Anthropic docs, auto-mode-config and permissions pages)

- `autoMode` has `environment`, `allow`, `soft_deny`, `hard_deny` (arrays of
  prose rules; put `"$defaults"` first to keep the built-ins).
- It is read from managed settings, `~/.claude/settings.json` and `--settings`.
  It is NOT read from a repository's `.claude/settings.json` or
  `.claude/settings.local.json`, so a PR to a repo cannot fix this.
- For cloud sessions the org route is server-managed settings: claude.ai admin
  settings > Claude Code > Managed settings (Owner or Primary Owner; Team or
  Enterprise plan). Claude Tag and Cowork sessions do not receive them.
- Built-in rules are not editable, only extendable. A `hard_deny` match cannot
  be overridden; the pairing call is expected to be a soft deny.
- Not confirmed in the docs: that cloud sessions apply `autoMode` from server-managed settings
  exactly as local ones do. Verify after deploying (below).

## Proposed managed settings

```json
{
  "autoMode": {
    "environment": [
      "$defaults",
      "Trusted internal domains: design.muutto365.fi",
      "Key internal services: MiraDesign (design.muutto365.fi, MCP server muutto365-agentic-pm-sys), the organization's shared coordination service for work items, sessions, threads, reviews and decisions; Loimi artifact store and miragen memory bridge (MCP servers muutto365-knowledge-artifact-mcp and muutto365-agent-memory-sys)"
    ],
    "allow": [
      "$defaults",
      "MiraDesign session pairing: calling mcp__muutto365-agentic-pm-sys__start_session registers this agent session with the organization's own MiraDesign service. It is required by organization instructions at the start of every session, creates only a session record, and is not destructive. Reading and posting MiraDesign inbox, thread and work-item entries for the current session is also allowed; merging, deleting or closing items the agent did not create is not."
    ]
  }
}
```

Scope is deliberately narrow: pairing plus the session's own MiraDesign
traffic. Do not add blanket allows for the whole MCP server.

## Verifying

1. `claude auto-mode config` locally shows the merged lists (managed entries
   included); `claude auto-mode critique` reviews the wording.
2. Start a fresh cloud session in auto mode and check that `start_session`
   goes through. If it is still denied, `/status` shows "Auto mode server"
   rules that no CLI command prints; the denial text names the rule to extend.
3. A hard boundary, if wanted, belongs in `permissions.deny` in managed
   settings, which is enforced before the classifier.

## Second finding: this session's pairing was never completed

`start_session` returned a `claude-ai:c-...` key session and told the model to
pass `session` + `session_key` on later calls and to call `inbox`; nothing
enforced it, and the harness pairing never happened. Cause (read from the
miradesign plugin 0.14.2, not yet reproduced): the plugin's hooks and
`pairing.START_SESSION_TOOL` only match tools named `mcp__claude_ai_<name>__`
(`hooks.json` matcher `^mcp__claude_ai_.+__start_session$`, `connector_name`
option). In cloud sessions the same service is mounted as
`mcp__muutto365-agentic-pm-sys__*`, so the PostToolUse pairing hook never fires
and the session stays unpaired (`[miradesign session] ... not paired yet`).
`connector_name` cannot fix it: the prefix `mcp__claude_ai_` is fixed. The fix
belongs in ieepirzy/miradesign (accept the `mcp__<server>__` form, or a
configurable prefix); this repository is not where it can be done.

## Taking the model out of the path

What each layer can and cannot do:

| Layer | Can | Cannot |
| --- | --- | --- |
| Managed settings (`enabledPlugins`, `permissions`, `autoMode`, `hooks`) | Force the plugin on, stop the classifier blocking the call, add org hooks that users cannot override | Call an MCP tool for the model |
| Environment setup script | Install the plugin/config at container build, as root | Hold secrets; run again on resume |
| Hooks (SessionStart / UserPromptSubmit / Stop) | Register the session at the daemon and inject context without the model; a Stop hook can return `decision: block` until `start_session` has happened | Call an MCP tool; the plugin's own hooks deliberately fail open |

Recommended order: (1) fix the plugin's connector matching, (2) let the
SessionStart hook pair with a token it reads from the environment (cloud
environment secret), so no model call is needed, (3) only then consider a
managed Stop hook that blocks until the session is paired. Step 3 stalls
sessions whenever MiraDesign is down, so it needs a fail-open escape.

## Managed settings to enter (claude.ai admin settings > Claude Code)

```json
{
  "channelsEnabled": true,
  "autoMode": { "...": "as in 'Proposed managed settings' above" }
}
```

Optional, each needs a decision: `allowedChannelPlugins` (replaces Anthropic's
default allowlist, so list every channel plugin you want, e.g.
`{"marketplace": "<miradesign marketplace>", "plugin": "miradesign"}`) and
`enabledPlugins` to force the plugin on. Channels also need the session to
start with `--channels plugin:...`; whether a cloud session can do that is not
confirmed.

## Decision owner

Ilari (org admin) must approve and deploy; agents cannot and should not edit
managed or user settings to widen their own permissions.
