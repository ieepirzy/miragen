FROM python:3.12-slim

# Profile contract levels this runtime executes (#75). miragend reads this
# label off the image it will spawn and refuses profiles the runtime cannot
# run. Kept in lockstep with miragen/profile_contract.py by
# tests/test_profile_contract.py::test_dockerfile_label_matches_source.
LABEL io.miragen.profile-contracts="1 2 3 4 5 6 7 8 9 10"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /agent

COPY . /build/
# Executor extras + Grok Build CLI are baked into the published image so agent
# containers can run self-harnessed backends without a custom Dockerfile.
# publish.yml builds this on main + v* tags → ghcr.io/.../miragen.
#
# kimi-code is intentionally NOT baked in here: pydantic-ai-slim's "openai"
# extra (needed for openai-responses:* model support) requires openai>=2.29,
# while kimi-code's kosong dependency hard-pins openai<2.15 -- the two can't
# coexist in one environment (see issue #48). No subscription flow exists
# for kimi-code yet (API-key only), so it's excluded from the default image
# for now; still installable standalone via `pip install miragen[kimi-code]`
# in a custom Dockerfile for anyone who needs it and doesn't need OpenAI
# model support in the same container.
#
# Split into separate RUN layers (issue #45) so a failure in any one step
# (apt/curl, Grok CLI install, either pip install, or user setup) is
# attributable to that specific step instead of one opaque mega-layer.
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# git + gh for the Claude Code harness's engineer posture (per-instance
# worktrees, broker-wired git/gh; docs/design/harnesses.md). Own layer, so a
# GitHub CLI repository failure is attributable to it.
RUN set -o pipefail \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
       -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
       > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends git gh \
    && rm -rf /var/lib/apt/lists/* \
    && git --version && gh --version

# The installer links /usr/local/bin/grok (and `agent`) into /root/.grok/,
# which agentuser can't traverse ("grok CLI not found on PATH" at runtime):
# the real binary goes into /usr/local/bin, world-executable.
RUN set -o pipefail \
    && curl -fsSL https://x.ai/cli/install.sh -o /tmp/grok-install.sh \
    && GROK_BIN_DIR=/usr/local/bin bash /tmp/grok-install.sh \
    && rm -f /tmp/grok-install.sh \
    && command -v grok \
    && real="$(readlink -f /usr/local/bin/grok)" \
    && cp --remove-destination "$real" /usr/local/bin/grok \
    && chmod 0755 /usr/local/bin/grok \
    && ln -sf /usr/local/bin/grok /usr/local/bin/agent

RUN pip install --no-cache-dir \
    /build/packages/grok-build-client

RUN pip install --no-cache-dir \
    "/build[codex,claude-code]"
# `codex` (e.g. `codex login --device-auth` for the codex harness) is the
# binary bundled with openai-codex, the same one the harness runs.
RUN ln -sf "$(python -c 'import codex_cli_bin; print(codex_cli_bin.bundled_codex_path())')" \
    /usr/local/bin/codex

# State directories are created here, owned by agentuser: a named volume
# mounted on a path that doesn't exist in the image comes up root-owned and
# unwritable for agentuser (runs, histories, grok/codex homes all failed).
# Docker copies the image directory's ownership into a fresh named volume.
RUN adduser --disabled-password --gecos "" agentuser \
    && mkdir -p /agent/runs /agent/workspaces /agent/histories /agent/schedules \
       /agent/memory /agent/grok-home /agent/claude-home /agent/codex-home /agent/kimi-home \
    && chown -R agentuser /agent

USER agentuser

# The user that runs miragen must be able to run grok (checked at build time).
RUN grok --version
# ...and the Claude Code CLI bundled with claude-agent-sdk (the claude-code harness).
RUN python -c "import subprocess; from miragen.harness.claude_code import bundled_cli; subprocess.run([bundled_cli(), '--version'], check=True)"
# ...and the codex binary bundled with openai-codex (the codex harness).
RUN codex --version

# Workspace (agent.yaml + tools.py) is mounted at runtime — nothing baked in.
# Set AGENT_PROFILE to a path relative to /agent, e.g. agent.yaml (default).
ENV AGENT_PROFILE=agent.yaml \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["miragen", "run"]
