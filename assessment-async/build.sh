#!/bin/bash
set -eu
cd "$(dirname "$0")"
cache=$HOME/arshia/assessment-build
export RUSTUP_HOME=$cache/rustup CARGO_HOME=$cache/cargo PATH="$cache/cargo/bin:$PATH" CARGO_TARGET_DIR="$cache/target"
cargo build -j4 --locked
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp Dockerfile settings.py bridge.py "$CARGO_TARGET_DIR/debug/assessment" /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf "$context"
cp ../assment-damage-persentage/{assess.py,diagnostics.py,assessment_config.json,prompt.txt} "$context"
mkdir -p "$cache/wheels"
if ! ls "$cache"/wheels/numpy*.whl >/dev/null 2>&1; then
docker run --rm --network host -u "$(id -u):$(id -g)" -v "$cache/wheels:/wheels" python:3.10 python -m pip download --only-binary=:all: --no-cache-dir -d /wheels numpy scipy pillow minio python-dotenv filelock httpx
fi
cp -al "$cache/wheels" "$context/" || cp -r "$cache/wheels" "$context/"
docker build -t serein-assessment-async:1.0.0 "$context"
