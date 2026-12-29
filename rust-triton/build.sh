#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYO3_PYTHON=/conda/custom/env/sam/bin/python
root=${SEREIN_HOME:-$(realpath ..)}
# The server already has this Rust toolchain and offline crate cache.
if [[ -z "${CARGO_HOME:-}" && -x "$HOME/arshia/assessment-build/cargo/bin/cargo" ]]; then
    export CARGO_HOME="$HOME/arshia/assessment-build/cargo"
    export RUSTUP_HOME="$HOME/arshia/assessment-build/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$HOME/arshia/triton-build/target"}
cargo test --offline --release --locked
cargo build --offline --release --locked
mkdir -p bin
install -m 755 "$CARGO_TARGET_DIR/release/serein-api" bin/serein-api
build=$PWD
cd "$root"
export PYTHONPATH="$build:$root/src:/home/talie/.local/lib/python3.12/site-packages"
export PYTHONHOME=/conda/custom/env/sam PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/conda/custom/env/sam/lib:${LD_LIBRARY_PATH:-}
"$build/bin/serein-api" --verify
