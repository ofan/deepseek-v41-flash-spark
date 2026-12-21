#!/usr/bin/env bash
# Local off-serving cross build. No network, GPU, image push or serving action.
set -euo pipefail
cd "$(dirname "$0")/.."
SOURCE_CHECKOUT=${SOURCE_CHECKOUT:-vendor/engine}
: "${CROSS_BUILDER:?Set the locally available cross-builder by sha256 image ID}"
: "${ARM_SYSROOT:?Set the reviewed ARM64 CUDA13/RDMA sysroot}"
: "${TOOLCHAIN_FILE:?Set the reviewed CMake cross-toolchain file}"
: "${BUILD_OUTPUT:?Set a new build output directory}"
[[ "$CROSS_BUILDER" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
checkout=$(realpath -- "$SOURCE_CHECKOUT")
output=$(realpath -m -- "$BUILD_OUTPUT")
output_parent=$(realpath -m -- "$(dirname -- "$BUILD_OUTPUT")")
if [[ "$output" == "$checkout" || "$output" == "$checkout/"* ||
      "$output_parent" == "$checkout" || "$output_parent" == "$checkout/"* ]]; then
    echo 'Build output and staging must be outside the source tree' >&2
    exit 1
fi
mkdir -m755 -- "$BUILD_OUTPUT"
stage=$(mktemp -d -- "$(dirname -- "$BUILD_OUTPUT")/.engine-source.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
python3 scripts/source_tree.py --stage-engine "$SOURCE_CHECKOUT" "$stage/source"
root_launcher=$(realpath cmake/nvcc-repro.sh)
source_root=$(realpath "$stage/source/ds41f-4xgx10-switchless")
docker run --rm --pull never --user "$(id -u):$(id -g)" --network none --cap-drop ALL \
 --security-opt no-new-privileges --entrypoint /bin/bash \
 -v "$root_launcher:/nvcc-repro.sh:ro" -v "$source_root:/src:ro" -v "$(realpath "$ARM_SYSROOT"):/sysroot:ro" \
 -v "$(realpath "$TOOLCHAIN_FILE"):/toolchain.cmake:ro" \
 -v "$(realpath "$BUILD_OUTPUT"):/build" "$CROSS_BUILDER" -lc \
 'cmake -S /src/engine -B /build -DCMAKE_TOOLCHAIN_FILE=/toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER_LAUNCHER=/nvcc-repro.sh -DCUDAToolkit_ROOT=/sysroot/cuda -DCUDA_CUDART=/sysroot/cuda/lib64/libcudart.so && cmake --build /build --target dsgb10_rank glp_test glp_math_test sample_rng_test -j4'
echo 'Rebuilt from generic paths. New binary hash requires a new profile and GPU acceptance.'
