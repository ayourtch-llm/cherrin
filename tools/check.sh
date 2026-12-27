#!/bin/sh
# Every check, for before a commit. Needs the model file and a GPU, and takes about 7 minutes.
# The GPU tests can't overlap. `tools/check.sh golden` only replays the recordings (2 minutes).
set -e
cd "$(dirname "$0")/.."
gpu() { cargo test --release "$@" -- --ignored --test-threads=1 --skip save_taps --skip draft_accuracy; }
if [ "$1" = golden ]; then
    gpu --test golden
    exit
fi
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
gpu --test golden
gpu --lib
gpu --test gpu
gpu --test adapter
gpu --test engram
gpu --test lua
