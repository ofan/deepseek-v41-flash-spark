#!/usr/bin/env bash
set -euo pipefail
compiler=$1
shift
for arg in "$@"; do
    if [[ $arg == /src/*.cu ]]; then
        # The source path is fixed by the build container mount. Give each
        # translation unit its own seed and avoid PID-bearing tmpxft filenames.
        seed=$(printf '%s' "$arg" | sha256sum)
        exec "$compiler" --objdir-as-tempdir "--frandom-seed=0x${seed:0:16}" "$@"
    fi
done
echo "CUDA reproducibility launcher expected a vendored /src/*.cu translation unit" >&2
exit 1
