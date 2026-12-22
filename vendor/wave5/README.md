# Wave 5 trial source

This is a separate source tree for the ARM64 trial engine and frontend. It
is not selected by the production build. See `NOTICE` and
`LICENSE-BONELLI-MITNC` before copying or distributing it.

Configure CMake with `ds41f-4xgx10-switchless/engine` as the source and
use the repository's ARM64 toolchain and CUDA 13/RDMA sysroot. Build target
`dsgb10_rank`. Build `dsfront` from `ds41f-4xgx10-switchless/frontend`
with Cargo and its lockfile. Supply a site-specific fleet using the rank
binary's `--fleet` option. No fleet configuration or model pack is bundled.

For the retained Pico native-vision sidecar, see [the guarded runtime overlay](vision-runtime/README.md).
