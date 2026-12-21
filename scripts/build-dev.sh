#!/usr/bin/env bash
# Reproduce the unqualified ARM64 source artifacts on x86-64 dev, not on Sparks.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd)
[[ $(uname -m) == x86_64 ]] || { echo 'This recipe requires x86-64 dev.' >&2; exit 1; }
engine_builder=$(python3 -c 'import json; print(json.load(open("sources.lock.json"))["dev_source_build"]["engine_builder"])')
frontend_builder=$(python3 -c 'import json; print(json.load(open("sources.lock.json"))["dev_source_build"]["frontend_builder"])')
for image in "$engine_builder" "$frontend_builder"; do
    [[ $image =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "Invalid builder image ID: $image" >&2; exit 1; }
    docker image inspect "$image" >/dev/null || { echo "Required dev toolchain image not local: $image" >&2; exit 1; }
done
mkdir -p work
mkdir work/dev-build
build=$root/work/dev-build
bash scripts/provision-spark-sysroot.sh "$build/sysroot"
CROSS_BUILDER="$engine_builder" ARM_SYSROOT="$build/sysroot" \
    TOOLCHAIN_FILE="$root/cmake/spark-cuda13-aarch64.cmake" BUILD_OUTPUT="$build/engine" \
    bash scripts/rebuild-publication-engine.sh
bash scripts/rebuild-source-frontend.sh "$build/frontend"
python3 - "$build" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
pins = json.loads(Path('sources.lock.json').read_text())['dev_source_build']
outputs = {
    'engine_binary_sha256': root / 'engine/server/dsgb10_rank',
    'frontend_binary_sha256': root / 'frontend/target/aarch64-unknown-linux-gnu/release/dsfront',
}
ok = True
for key, path in outputs.items():
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    match = actual == pins[key]
    print(f'{actual}  {path} ({"match" if match else "MISMATCH"}; expected {pins[key]})')
    ok &= match
sys.exit(0 if ok else 1)
PY
