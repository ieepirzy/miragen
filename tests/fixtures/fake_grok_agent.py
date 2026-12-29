#!/usr/bin/env python3
"""A stand-in for `grok agent stdio` (ACP over JSON-RPC lines), stdlib only.

Seeded with the `initialize` answer captured from grok 1.0.41 on 2026-09-24
(auth method `grok.com`, `x.ai/hooks`, session list/resume/close). It keeps
sessions under $GROK_HOME/sessions/<quoted cwd>/<id>/ (grok's layout), requires $GROK_HOME/auth.json to
authenticate, logs its argv/env to $GROK_HOME/fake-agent.log.jsonl, and
reaches MCP tools the way grok does: through the server declared in
$GROK_HOME/config.toml, with `${VAR}` header expansion.

Prompt directives (one per line) script the "model":
  CALL <tool> <json-args>   ask permission for gateway__<tool>, then call it
  SILENTCALL <tool> <json>  call gateway <tool> with no update on the ACP stream
  BUILTIN                   ask permission for run_terminal_cmd
  SLEEP                     block until session/cancel
  QUIT                      exit on session/cancel
  DIE                       exit at once, with status 4
  SLOWSAVE                  with SLEEP: the session file is mid-write (empty)
                            until the turn has ended, which takes half a
                            second after session/cancel; a kill before then
                            leaves it empty
  SPAWN <pid file>          start a command in a session of its own and one that
                            is detached altogether, and one detached with an
                            empty environment; write the pids there
  HISTORY                   answer with the session's turn count and rules
  OVERFLOWIF                refuse the turn's next model request if the context is
                            now past fake-window.txt (an overflow mid-turn)
  STDERR <text>             write <text> to stderr (a literal \\n breaks the line)
  FAIL                      answer the prompt with a bare "Internal error"
  REFUSE                    end the turn as refused by the model
anything else is echoed back.

Reasoning effort: session/new and session/load list a `reasoning_effort`
option (configOptions) at the level the session is at (a new session at
`--reasoning-effort`, else "high"; a loaded one at the level it was saved
with), and session/set_config_option changes it (value: the bare id, as
ACP's schema has it, or `{"value": <id>}`, as grok's user guide example has
it; $GROK_HOME/fake-effort-shape.txt, "bare" or "wrapped", accepts only that
one and answers the other with invalid params, -32602). Each prompt logs the
level it ran at. $GROK_HOME/fake-no-effort.txt: list no such option.
$GROK_HOME/fake-effort-no-current.txt: list it without its currentValue.
$GROK_HOME/fake-effort-fails.txt: refuse every change.
$GROK_HOME/fake-effort-ignored.txt: accept a change and keep the level (what
grok does for a model without reasoning effort).
$GROK_HOME/fake-effort-late.txt: the next change is applied, and answered,
only once the session's next prompt has been answered (the file is then
removed), so it lands after a client that stopped waiting sent that prompt.

$GROK_HOME/fake-window.txt (a token count): a prompt that would take the
session past it is refused the way grok 1.0.41 does (an "Internal error"
answer, the input_too_large detail on stderr only). $GROK_HOME/fake-crash.txt:
print it to stderr and exit before answering anything.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote

HOME = Path(os.environ["GROK_HOME"])
# grok's real layout (1.0.41): sessions/<percent-encoded cwd>/<session id>/
SESSIONS = HOME / "sessions"
SESSIONS.mkdir(parents=True, exist_ok=True)
LOG = HOME / "fake-agent.log.jsonl"

INIT = {
    "protocolVersion": 1,
    "agentCapabilities": {
        "loadSession": True,
        "promptCapabilities": {"image": False, "audio": False, "embeddedContext": True},
        "mcpCapabilities": {"http": True, "sse": True},
        "sessionCapabilities": {"list": {}, "resume": {}, "close": {}},
        "auth": {},
        "_meta": {"x.ai/hooks": {"blockingEvents": ["pre_tool_use", "stop", "subagent_stop"],
                                 "decisions": ["deny", "block"]}},
    },
    "authMethods": [{"id": "grok.com", "name": "Grok", "description": "Sign in with Grok"}],
}

_out_lock = threading.Lock()
_pending: dict[str, dict] = {}
_pending_ev: dict[str, threading.Event] = {}
_cancelled: dict[str, threading.Event] = {}
_authed = False
EFFORT_LEVELS = ["low", "medium", "high", "xhigh"]


def spawn_effort() -> str:
    argv = sys.argv[1:]
    return argv[argv.index("--reasoning-effort") + 1] if "--reasoning-effort" in argv else "high"


def config_options(level: str) -> list[dict]:
    if (HOME / "fake-no-effort.txt").exists():
        return [{"id": "model", "name": "Model", "category": "model", "type": "select",
                 "currentValue": "grok-4.6", "options": [{"value": "grok-4.6", "name": "grok-4.6"}]}]
    option = {"id": "reasoning_effort", "name": "Reasoning effort", "category": "thought_level",
              "type": "select", "currentValue": level,
              "options": [{"value": v, "name": v} for v in EFFORT_LEVELS]}
    if (HOME / "fake-effort-no-current.txt").exists():
        del option["currentValue"]
    return [option]


def effort_value(params: dict) -> str | None:
    """The level a set_config_option asks for, if its value has a shape this
    fake accepts (fake-effort-shape.txt; both by default)."""
    raw = params.get("value")
    shape_file = HOME / "fake-effort-shape.txt"
    shape = shape_file.read_text().strip() if shape_file.exists() else None
    if isinstance(raw, str) and shape in (None, "bare"):
        return raw
    if isinstance(raw, dict) and shape in (None, "wrapped"):
        return raw.get("value")
    return None


# Prompts answered so far, by session (fake-effort-late.txt waits on it).
_prompts_done: dict[str, int] = {}
_prompts_cond = threading.Condition()


def run_prompt(rid, params) -> None:
    try:
        handle_prompt(rid, params)
    finally:
        with _prompts_cond:
            sid = params.get("sessionId")
            _prompts_done[sid] = _prompts_done.get(sid, 0) + 1
            _prompts_cond.notify_all()


def set_effort(rid, sid: str, value: str, after_prompt: int | None = None) -> None:
    if after_prompt is not None:
        # Late: once the session's next prompt has been answered (its file
        # saved), so the two never write the session file at once.
        with _prompts_cond:
            _prompts_cond.wait_for(lambda: _prompts_done.get(sid, 0) > after_prompt)
    data = load(sid)
    if not (HOME / "fake-effort-ignored.txt").exists():
        data["effort"] = value
        save(sid, data)
    if after_prompt is not None:
        log({"late_effort": value, "session": sid})
    options = config_options(data.get("effort") or spawn_effort())
    # grok mirrors every change as a notification too.
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": sid, "update": {"sessionUpdate": "config_option_update",
                                     "configOptions": options}}})
    send({"jsonrpc": "2.0", "id": rid, "result": {"configOptions": options}})


def send(msg: dict) -> None:
    with _out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def log(entry: dict) -> None:
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def session_path(sid: str) -> Path:
    found = list(SESSIONS.glob(f"*/{sid}/session.json"))
    return found[0] if found else SESSIONS / "_missing" / sid / "session.json"


def load(sid: str) -> dict:
    return json.loads(session_path(sid).read_text())


def save(sid: str, data: dict) -> None:
    path = session_path(sid)
    if not path.exists():
        path = SESSIONS / quote(data.get("cwd") or "", safe="") / sid / "session.json"
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def gateway() -> tuple[str, str]:
    cfg = (HOME / "config.toml").read_text()
    block = cfg.split("[mcp_servers.gateway]", 1)[1]
    url = re.search(r'url = "([^"]+)"', block).group(1)
    header = re.search(r'Authorization = "([^"]+)"', block).group(1)
    header = re.sub(r"\$\{([A-Z_]+)\}", lambda m: os.environ.get(m.group(1), ""), header)
    return url, header


def ask(sid: str, tool: str, raw: dict) -> str | None:
    rid = f"perm-{uuid.uuid4().hex[:8]}"
    ev = threading.Event()
    _pending_ev[rid] = ev
    send({"jsonrpc": "2.0", "id": rid, "method": "session/request_permission", "params": {
        "sessionId": sid,
        "toolCall": {"toolCallId": rid, "title": tool, "kind": "other", "rawInput": raw},
        "options": [{"optionId": "yes-once", "name": "Allow", "kind": "allow_once"},
                    {"optionId": "no-once", "name": "Reject", "kind": "reject_once"}]}})
    ev.wait(30)
    outcome = (_pending.pop(rid, {}) or {}).get("outcome") or {}
    return outcome.get("optionId") if outcome.get("outcome") == "selected" else None


def refuse(rid, needed: int, window: int) -> None:
    """grok's answer to a model request past the window (grok 1.0.41, seen
    live): "Internal error" over ACP, the input_too_large detail on stderr."""
    sys.stderr.write(
        "ERROR error=Internal error: {\n"
        '  "message": "API error (status 400 Bad Request): invalid-argument: Failed to start '
        "sampling: [input_too_large] The prompt is too long for this model's context window "
        f'({needed} tokens > {window} tokens)",\n'
        '  "http_status": 400\n}\n')
    sys.stderr.flush()
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "Internal error"}})


def call_gateway(tool: str, args: dict) -> str:
    url, header = gateway()
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": tool, "arguments": args}}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": header, "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
    except Exception as exc:  # noqa: BLE001
        return f"gateway-error:{exc}"
    result = data.get("result") or {}
    text = "".join(c.get("text", "") for c in result.get("content") or [])
    return ("ERROR " if result.get("isError") else "") + text


def chunk(sid: str, text: str) -> None:
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk",
                                     "content": {"type": "text", "text": text}}}})


def update(sid: str, payload: dict) -> None:
    # grok 1.0.41 (observed live): usage, compaction and turn bookkeeping
    # arrive as _x.ai/session_notification, not session/update.
    method = "_x.ai/session_notification" if payload.get("sessionUpdate") in (
        "response_completed", "auto_compact_completed", "turn_completed") else "session/update"
    send({"jsonrpc": "2.0", "method": method,
          "params": {"sessionId": sid, "update": payload}})


def compact(sid: str, data: dict) -> None:
    """grok's compaction (1.0.41 wire shape): the context shrinks, and an
    auto_compact_completed update reports before/after."""
    before = data.get("context", 0)
    data["context"] = max(1000, before // 6)
    data["compactions"] = data.get("compactions", 0) + 1
    data.setdefault("compacted_after_turns", []).append(len(data.get("turns", [])))
    update(sid, {"sessionUpdate": "auto_compact_completed", "tokens_before": before,
                 "tokens_after": data["context"], "summary_preview": None})


def handle_prompt(rid, params):
    sid = params["sessionId"]
    text = "".join(b.get("text", "") for b in params.get("prompt") or [])
    data = load(sid)
    if text.startswith("/compact"):
        # A command, not a model turn: no usage, no turn recorded.
        log({"prompt_effort": data.get("effort"), "session": sid, "text": text[:80]})
        data.setdefault("compact_hints", []).append(text[len("/compact"):].strip())
        compact(sid, data)
        save(sid, data)
        update(sid, {"sessionUpdate": "turn_completed", "stop_reason": "end_turn"})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return
    window = HOME / "fake-window.txt"
    needed = data.get("context", 0) + len(text) // 4 + 10
    if window.exists() and needed > int(window.read_text()):
        # Refused before sampling: nothing is recorded (observed live, 2026-10-05).
        refuse(rid, needed, int(window.read_text()))
        return
    data["turns"].append(text)
    log({"prompt_effort": data.get("effort"), "session": sid, "text": text[:80]})
    # Context grows with what is sent; GROW <n> adds n tokens (a big tool result).
    data["context"] = needed
    if "<session-maintenance" in text:
        # Maintenance turns follow a script the test writes (same directives).
        script = HOME / "fake-maintenance.txt"
        text = script.read_text() if script.exists() else "SAY maintenance done"
        if "handoff" in "".join(b.get("text", "") for b in params.get("prompt") or []).lower():
            hl = HOME / "fake-handoff.txt"
            text += "\nSAY " + (hl.read_text() if hl.exists() else "handoff: nothing open")
    save(sid, data)
    stop = "end_turn"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("SAY "):
            chunk(sid, line[4:])  # no trailing newline: the next segment must be kept apart
        elif line.startswith("CALL "):
            _, tool, raw = line.split(" ", 2)
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {
                "sessionUpdate": "tool_call", "toolCallId": tool, "title": f"gateway__{tool}",
                "kind": "other", "status": "pending"}}})
            decision = ask(sid, f"gateway__{tool}", json.loads(raw))
            if decision == "yes-once":
                chunk(sid, f"tool[{tool}]={call_gateway(tool, json.loads(raw))}\n")
            else:
                chunk(sid, f"tool[{tool}]=denied\n")
        elif line.startswith("SILENTCALL "):
            # A tool call that leaves nothing on the ACP stream (no
            # tool_call update, no text): only the gateway sees it.
            _, tool, raw = line.split(" ", 2)
            call_gateway(tool, json.loads(raw))
        elif line == "BUILTIN":
            decision = ask(sid, "run_terminal_cmd", {"command": "hostname"})
            chunk(sid, "builtin=" + ("ran" if decision == "yes-once" else "refused") + "\n")
        elif line == "SLEEP":
            ev = _cancelled.setdefault(sid, threading.Event())
            ev.clear()
            slow = "SLOWSAVE" in text.splitlines()
            if slow:
                session_path(sid).write_text("")
            cancelled = ev.wait(30)
            if slow:
                time.sleep(0.5)
                session_path(sid).write_text(json.dumps(data))
            if cancelled:
                stop = "cancelled"
                break
        elif line == "QUIT":
            _cancelled.setdefault(sid, threading.Event()).wait(600)
            os._exit(0)
        elif line == "DIE":
            os._exit(4)
        elif line == "SLOWSAVE":
            pass
        elif line == "ROUND":  # one more model request mid-turn (e.g. before a tool call)
            update(sid, {"sessionUpdate": "response_completed", "usage": {
                "input_tokens": data["context"] - 100, "output_tokens": 5,
                "cache_read_input_tokens": 100, "cache_creation_input_tokens": 0}})
        elif line.startswith("SPAWN "):
            child = subprocess.Popen(["sleep", "600"], start_new_session=True)
            detached = subprocess.run(["sh", "-c", "sleep 600 >/dev/null 2>&1 & echo $!"],
                                      start_new_session=True, capture_output=True, text=True).stdout
            # Detached, and with none of the environment it was given.
            bare = subprocess.run(["sh", "-c", "env -i setsid sleep 600 >/dev/null 2>&1 & echo $!"],
                                  capture_output=True, text=True).stdout
            Path(line.split()[1]).write_text(
                json.dumps([os.getpid(), child.pid, int(detached), int(bare)]))
        elif line == "HISTORY":
            chunk(sid, f"turns={len(data['turns'])} rules={data.get('rules')!r}\n")
        elif line.startswith("GROW "):
            data["context"] += int(line.split()[1])
        elif line == "OVERFLOWIF":
            # The turn's next model request (after a big tool result, say)
            # no longer fits: refused like a first one, mid-turn.
            if window.exists() and data["context"] > int(window.read_text()):
                refuse(rid, data["context"], int(window.read_text()))
                return
        elif line.startswith("STDERR "):
            sys.stderr.write(line[len("STDERR "):].replace("\\n", "\n") + "\n")
            sys.stderr.flush()
        elif line == "REFUSE":
            stop = "refusal"
            break
        elif line == "FAIL":  # any other "Internal error" answer
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "Internal error"}})
            return
        elif line == "NATIVECOMPACT":
            compact(sid, data)  # grok compacting on its own, mid-turn
        elif line == "LASTTURN":
            chunk(sid, "last=" + (data["turns"][-2][:300] if len(data["turns"]) > 1 else "") + "\n")
        elif line:
            chunk(sid, "echo: ")
            chunk(sid, line[-80:] + "\n")
    save(sid, {**load(sid), "context": data["context"], "compactions": data.get("compactions", 0)})
    # One model call: its input is the whole context at that point.
    update(sid, {"sessionUpdate": "response_completed", "usage": {
        "input_tokens": data["context"] - 100, "output_tokens": 5,
        "cache_read_input_tokens": 100, "cache_creation_input_tokens": 0}})
    # A test can hand the end usage grok reports (fake-end-usage.json).
    end_usage = HOME / "fake-end-usage.json"
    usage = json.loads(end_usage.read_text()) if end_usage.exists() else {
        "inputTokens": 10, "outputTokens": 5}
    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": stop, "_meta": {"usage": usage}}})


def main():
    global _authed
    crash = HOME / "fake-crash.txt"
    if crash.exists():
        sys.stderr.write(crash.read_text())
        sys.stderr.flush()
        sys.exit(3)
    log({"argv": sys.argv[1:], "env": sorted(os.environ), "home": os.environ.get("HOME"),
         "cwd": os.getcwd(), "has_gateway_token": bool(os.environ.get("MIRAGEN_GATEWAY_TOKEN"))})
    for raw in sys.stdin:
        msg = json.loads(raw)
        method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method is None and rid in _pending_ev:  # a reply to our request
            _pending[rid] = msg.get("result") or {}
            _pending_ev.pop(rid).set()
            continue
        if method == "initialize":
            log({"initialize": params})
            send({"jsonrpc": "2.0", "id": rid, "result": INIT})
        elif method == "authenticate":
            if (HOME / "auth.json").exists() and params.get("methodId") == "grok.com":
                _authed = True
                send({"jsonrpc": "2.0", "id": rid, "result": {}})
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "Authentication required"}})
        elif method in ("session/new", "session/load", "_x.ai/session/fork", "session/prompt") and not _authed:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "Authentication required"}})
        elif method == "session/new":
            sid = str(uuid.uuid4())
            save(sid, {"rules": (params.get("_meta") or {}).get("rules"), "cwd": params.get("cwd"),
                       "turns": [], "effort": spawn_effort()})
            log({"session_new": sid, "meta": params.get("_meta"), "mcpServers": params.get("mcpServers")})
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "sessionId": sid, "configOptions": config_options(spawn_effort())}})
        elif method == "session/load":
            sid = params["sessionId"]
            log({"session_load": sid, "cwd": params.get("cwd"), "mcpServers": params.get("mcpServers")})
            if session_path(sid).exists():
                level = load(sid).get("effort") or spawn_effort()
                send({"jsonrpc": "2.0", "id": rid, "result": {"configOptions": config_options(level)}})
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "session not found"}})
        elif method == "_x.ai/session/fork":
            # grok 1.0.41's contract (probed live): sourceSessionId,
            # sourceCwd, newCwd required; the fork copies the conversation
            # AND the original rules (new _meta.rules are ignored).
            missing = [k for k in ("sourceSessionId", "sourceCwd", "newCwd") if k not in params]
            if missing:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Invalid params",
                      "data": f"invalid params: missing field `{missing[0]}`"}})
                continue
            old = load(params["sourceSessionId"])
            sid = str(uuid.uuid4())
            save(sid, {**old, "cwd": params["newCwd"]})
            log({"fork": params["sourceSessionId"], "to": sid})
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "newSessionId": sid, "parentSessionId": params["sourceSessionId"],
                "chatMessagesCopied": len(old["turns"]), "newCwd": params["newCwd"]}})
        elif method == "session/set_config_option":
            log({"set_config_option": params})
            value = effort_value(params)
            sid = params.get("sessionId")
            late = HOME / "fake-effort-late.txt"
            if (HOME / "fake-effort-fails.txt").exists():
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": "Internal error"}})
            elif params.get("configId") != "reasoning_effort" or value not in EFFORT_LEVELS \
                    or not session_path(sid).exists():
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Invalid params"}})
            elif late.exists():
                late.unlink()
                with _prompts_cond:
                    done = _prompts_done.get(sid, 0)
                threading.Thread(target=set_effort, args=(rid, sid, value, done),
                                 daemon=True).start()
            else:
                set_effort(rid, sid, value)
        elif method == "session/prompt":
            threading.Thread(target=run_prompt, args=(rid, params), daemon=True).start()
        elif method == "session/cancel":
            _cancelled.setdefault(params["sessionId"], threading.Event()).set()
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown {method}"}})


if __name__ == "__main__":
    main()
