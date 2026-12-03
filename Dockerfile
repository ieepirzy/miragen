# ── build: Python packages and the Grok Build CLI ────────────────────────────
# Everything that needs curl or the source tree happens here; the runtime
# stage below copies in only the installed packages, the verified grok
# binary and the GitHub CLI apt keyring.
FROM python:3.12-slim-trixie AS build

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# GitHub CLI apt repository keyring (apt verifies the gh package with it in
# the runtime stage). Own layer, so a GitHub CLI repository failure is
# attributable to it.
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
       -o /githubcli-archive-keyring.gpg

# Grok Build CLI: the release binary at a pinned version, checked against the
# sha256 of that release (no installer script). Bump all three together.
# The binary is static, so it runs unchanged in the runtime stage.
ARG GROK_VERSION=1.0.100
ARG GROK_SHA256_AMD64=0d124621fd4e6fa9267fb9983779c037d9df0a4b47b0acc23724c9cae5924cba
ARG GROK_SHA256_ARM64=a23eaf7042b7858cecd01435e08e8bf5ffcfffc2e05325e68e2c9bfa10a111bd
RUN set -eu \
    && case "$(dpkg --print-architecture)" in \
         amd64) platform=linux-x86_64; sha="$GROK_SHA256_AMD64" ;; \
         arm64) platform=linux-aarch64; sha="$GROK_SHA256_ARM64" ;; \
         *) echo "unsupported architecture for grok" >&2; exit 1 ;; \
       esac \
    && curl -fsSL "https://x.ai/cli/grok-${GROK_VERSION}-${platform}" -o /grok \
    && echo "${sha}  /grok" | sha256sum -c - \
    && chmod 0755 /grok

# Only what the wheels need: the packages, their metadata and the readme.
COPY pyproject.toml README.md /src/
COPY miragen /src/miragen
COPY miragen_hook /src/miragen_hook
COPY packages/grok-build-client /src/packages/grok-build-client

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
# Split into separate RUN layers (issue #45) so a failure in either pip
# install is attributable to that specific step. Installed under /install
# with the /usr/local layout, so the runtime stage's paths are unchanged.
RUN pip install --no-cache-dir --prefix=/install \
    /src/packages/grok-build-client

RUN pip install --no-cache-dir --prefix=/install \
    "/src[codex,claude-code]"

# ── runtime ──────────────────────────────────────────────────────────────────
FROM python:3.12-slim-trixie

# Profile contract levels this runtime executes (#75). miragend reads this
# label off the image it will spawn and refuses profiles the runtime cannot
# run. Kept in lockstep with miragen/profile_contract.py by
# tests/test_profile_contract.py::test_dockerfile_label_matches_source.
LABEL io.miragen.profile-contracts="1 2 3 4 5 6 7"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /agent

# git + gh for the Claude Code harness's engineer posture (per-instance
# worktrees, broker-wired git/gh; docs/design/harnesses.md). Runtime tools,
# not build tools. The keyring comes from the build stage (no curl here).
COPY --from=build /githubcli-archive-keyring.gpg /usr/share/keyrings/githubcli-archive-keyring.gpg
RUN echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
       > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends git gh \
    && rm -rf /var/lib/apt/lists/* \
    && git --version && gh --version

# The grok binary goes into /usr/local/bin, world-executable, so agentuser
# can run it; `agent` is the name the installer also linked.
COPY --from=build /grok /usr/local/bin/grok
RUN ln -sf /usr/local/bin/grok /usr/local/bin/agent

COPY --from=build /install /usr/local

# `codex` (e.g. `codex login --device-auth` for the codex harness) is the
# binary bundled with openai-codex, the same one the harness runs.
RUN ln -sf "$(python -c 'import codex_cli_bin; print(codex_cli_bin.bundled_codex_path())')" \
    /usr/local/bin/codex

# State directories are created here, owned by agentuser: a named volume
# mounted on a path that doesn't exist in the image comes up root-owned and
# unwritable for agentuser (runs, histories, grok/codex homes all failed).
# Docker copies the image directory's ownership into a fresh named volume.
# agentuser is uid/gid 10001: host uid 1000 is a login user (sudo, docker
# group), and an agent's files on the host must not look like that user's.
RUN groupadd --gid 10001 agentuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash agentuser \
    && mkdir -p /agent/runs /agent/workspaces /agent/histories /agent/schedules \
       /agent/memory /agent/grok-home /agent/claude-home /agent/codex-home /agent/kimi-home \
    && chown -R 10001:10001 /agent

USER 10001:10001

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
