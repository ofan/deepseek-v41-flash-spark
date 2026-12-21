#!/usr/bin/env bash
# Extract pinned vendor packages without privileges or package maintainer scripts.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-work/arm64-sysroot}
[[ ! -e $out && ! -L $out ]] || { echo "Refusing existing sysroot: $out" >&2; exit 1; }
mkdir -p -- "$(dirname "$out")"
stage=$(mktemp -d -- "$(dirname "$out")/.spark-sysroot.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/root"
while read -r sha url; do
    curl --disable --fail --silent --show-error --location --connect-timeout 15 --max-time 180 --proto '=https' --proto-redir '=https' \
        "$url" --output "$stage/pkg.deb"
    printf '%s  %s\n' "$sha" "$stage/pkg.deb" | sha256sum --check --status || {
        echo "Sysroot package SHA-256 mismatch: $url" >&2
        exit 1
    }
    dpkg-deb --extract "$stage/pkg.deb" "$stage/root"
done < cmake/spark-sysroot-packages.lock
root=$stage/root
cuda=usr/local/cuda-13.0/targets/sbsa-linux
ln -s "$cuda" "$root/cuda"
ln -s lib "$root/cuda/lib64"
for input in "$cuda/include/cuda.h" "$cuda/lib/stubs/libcuda.so" \
    "$cuda/lib/libcudadevrt.a" "$cuda/lib/libcudart_static.a" "$cuda/lib/libcudart.so" \
    usr/include/infiniband/verbs.h usr/lib/aarch64-linux-gnu/libibverbs.so; do
    test -s "$root/$input" || { echo "Missing sysroot input: $input" >&2; exit 1; }
done
mv -T --no-clobber -- "$root" "$out"
test ! -e "$root" || { echo "Refusing existing sysroot: $out" >&2; exit 1; }
