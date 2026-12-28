#!/usr/bin/env bash
# Offline only: requires a C++17 compiler and locally installed Z3 headers/library.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build="$root/.tmp/cone-math-build"
mkdir -p "$build"
export TMPDIR="$root/.tmp"
engine="$root/vendor/wave5/ds41f-4xgx10-switchless/engine"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$engine" \
  "$root/tests/cone_math.cpp" -lz3 -o "$build/cone_math"
"$build/cone_math"
