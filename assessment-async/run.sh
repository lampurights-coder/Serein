#!/bin/bash
# Scope old assessment commands to this service in the root project.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUN_UID=$(id -u) RUN_GID=$(id -g)
mkdir -p "$HOME/.local/share/serein-async"
action=${1:-ps}
if (( $# )); then shift; fi
case "$action" in
    up|down|start|stop|restart|ps|logs|config)
        exec docker compose -f docker-compose.yml "$action" "$@" assessment ;;
    exec|run)
        exec docker compose -f docker-compose.yml "$action" "$@" ;;
    *) echo "Run docker compose with the assessment service from the project root." >&2; exit 2 ;;
esac
