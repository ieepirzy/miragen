#!/bin/sh
set -e

# Runs as miragend's unprivileged user (uid/gid 10001) from the start: no
# root, no privilege drop. What the root entrypoint used to do at start is now
# the deployment's job, and this script only checks it, so a misconfigured
# host fails here with the fix instead of later with a permission error:
#   - the workspace bind mount (identical path on the host) is owned by
#     10001: `sudo install -d -o 10001 -g 10001 /opt/miragen`;
#   - the docker socket's group is granted with compose `group_add`
#     (DOCKER_GID=$(stat -c %g /var/run/docker.sock), compose.yaml) or
#     `docker run --group-add`. The socket's GID differs per host, so it is
#     a runtime setting, not baked into the image.
# A state volume (MIRAGEND_STATE_DIR) mounted on /var/lib/miragend comes up
# 10001-owned from the image; a volume or path elsewhere must be too.

lifecycle_on=1
case "$(printf '%s' "${MIRAGEND_LIFECYCLE:-on}" | tr '[:upper:]' '[:lower:]')" in
    off|0|false|no) lifecycle_on=0 ;;  # session plane only: no Docker by design
esac

if [ "${lifecycle_on}" = 1 ]; then
    WORKSPACE="${MIRAGEN_WORKSPACE:-/opt/miragen}"
    if ! mkdir -p "${WORKSPACE}/agents" 2>/dev/null || [ ! -w "${WORKSPACE}" ] || [ ! -w "${WORKSPACE}/agents" ]; then
        echo "ERROR: ${WORKSPACE} is not writable by uid $(id -u). On the host:" >&2
        echo "  sudo chown -R $(id -u):$(id -g) ${WORKSPACE}" >&2
        exit 1
    fi
fi

if [ -n "${MIRAGEND_STATE_DIR:-}" ]; then
    if ! mkdir -p "${MIRAGEND_STATE_DIR}" 2>/dev/null || [ ! -w "${MIRAGEND_STATE_DIR}" ]; then
        echo "ERROR: MIRAGEND_STATE_DIR ${MIRAGEND_STATE_DIR} is not writable by uid $(id -u); chown it to $(id -u):$(id -g)." >&2
        exit 1
    fi
fi

SOCK=/var/run/docker.sock
if [ -S "${SOCK}" ]; then
    if [ ! -r "${SOCK}" ] || [ ! -w "${SOCK}" ]; then
        echo "ERROR: ${SOCK} (gid $(stat -c %g "${SOCK}")) is not accessible to uid $(id -u) (groups: $(id -G))." >&2
        echo "  Grant the socket's group: compose group_add: [\"\${DOCKER_GID}\"] with DOCKER_GID=$(stat -c %g "${SOCK}"), or docker run --group-add $(stat -c %g "${SOCK}")." >&2
        if [ "${lifecycle_on}" = 1 ]; then
            exit 1
        fi
    fi
elif [ "${lifecycle_on}" = 1 ]; then
    echo "WARNING: ${SOCK} is not mounted — miragend cannot manage containers" >&2
fi

# A command (the compose `command:`) runs instead of the daemon, as the same
# unprivileged user — the extraction worker reuses this image that way:
#   command: ["miragen", "memory-worker", ...]
if [ "$#" -gt 0 ]; then
    exec "$@"
fi
exec miragend
