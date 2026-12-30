#!/usr/bin/env bash
# Manage the inference pair in the root Serein Compose project.
set -euo pipefail
cd "$(dirname "$0")"
export SEREIN_HOME="${SEREIN_HOME:-$(realpath ..)}"
export SEREIN_STATE="${SEREIN_STATE:-$HOME/.local/share/serein-triton}"
export SEREIN_LISTEN="${SEREIN_LISTEN:-127.0.0.1:18765}"
if [[ "$(realpath -m "$SEREIN_STATE")" == "$(realpath -m "$SEREIN_HOME/data")" ]]; then
    echo "Use a separate candidate data directory." >&2
    exit 2
fi
dc(){ docker compose -f ../docker-compose.yml "$@"; }
ready(){
    curl -fsS --noproxy '*' --max-time 5 -D - -o /dev/null "http://$SEREIN_LISTEN/health" |
        grep -i '^x-serein-runtime: rust-triton-grpc' >/dev/null
}
case "${1:-ps}" in
    build)
        bash build.sh
        for base in python:3.10 nvcr.io/nvidia/tritonserver:26.11-py3; do
            docker image inspect "$base" >/dev/null
        done
        dc build triton api
        ;;
    up)
        mkdir -pm 700 "$SEREIN_STATE"
        dc up -d --no-build --pull never api
        for i in {1..65}; do
            if ready 2>/dev/null; then
                echo "Serein is ready at http://$SEREIN_LISTEN/serein/compare"
                exit 0
            fi
            sleep 1
        done
        dc ps -a triton api
        echo "Readiness failed. Check bash run.sh logs" >&2
        exit 1
        ;;
    down) dc down api triton ;;
    ps|status) dc ps -a api triton ;;
    logs) dc logs --tail 60 api triton ;;
    metrics)
        curl -fsS --noproxy '*' --max-time 8 "http://$SEREIN_LISTEN/metrics" |
            grep -E '^serein_(cuda_resize_|extra_graphs_|triton_|inference_|dual_stream_)'
        ;;
    kernels|graphs)
        photos=$(realpath "${2:?Provide the directory of 12 test JPEGs}")
        [[ -d "$photos" ]]
        script=kernelbench
        if [[ "$1" == graphs ]]; then script=graphbench; fi
        dc run --no-deps --rm --pull never -T --entrypoint python3 \
           -v "$PWD/checks/$script.py:/check.py:ro" -v "$photos:/photos:ro" triton /check.py </dev/null
        ;;
    *) echo "Use build, up, ps, logs, metrics, down, kernels DIR or graphs DIR." >&2; exit 2 ;;
esac
