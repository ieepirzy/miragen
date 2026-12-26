"""The runtime tool library — default tools miragen ships across
harnesses (requested 2026-09-13, modeled on Claude Code's built-ins).

Every library tool serves two surfaces: injected as a plain tool on the
agent (`build_agent(extra_tools=…)`) and mounted as MCP (built for the
retired executor tier) — the same dual pattern voice and memory use. Profiles gate the library through the `runtime_tools:` block.

First member: scheduling (`miragen/runtime_tools/scheduling.py`) —
self-wakeups and recurring schedules over the managed-schedules machinery.
"""
