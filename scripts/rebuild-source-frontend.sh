#!/usr/bin/env bash
# Pin the toolchain separately from the locked Cargo dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-work/cross-frontend}
builder=$(python3 -c 'import json; print(json.load(open("sources.lock.json"))["dev_source_build"]["frontend_builder"])')
[[ $builder =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "Invalid frontend builder image ID: $builder" >&2; exit 1; }
python3 scripts/source_tree.py --verify vendor/engine
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
out=$(realpath "$out")
mkdir "$out/cargo" "$out/target"
src=$(realpath vendor/engine/ds41f-4xgx10-switchless/frontend)
args=(--rm --pull never --user "$(id -u):$(id -g)" --cap-drop ALL
    --security-opt no-new-privileges --entrypoint /usr/local/cargo/bin/cargo
    --env CARGO_HOME=/cargo --env CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse
    --workdir /src -v "$src:/src:ro" -v "$out/cargo:/cargo")
docker run "${args[@]}" "$builder" fetch --locked --target aarch64-unknown-linux-gnu
docker run "${args[@]}" --network none -v "$out/target:/out" "$builder" \
    build --offline --locked --release --target aarch64-unknown-linux-gnu --target-dir /out -j 4
