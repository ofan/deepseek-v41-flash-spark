# Wave 5 vision sidecar overlay

The `dsfront serve --cold-vision-kv` option starts image requests in fresh model
KV sessions and reports actual cached prompt tokens. It does not disable the
encoder's image-input cache or change text-only KV reuse. Without the option,
the frontend keeps the normal image-safe prefix matching policy.

This overlay applies to the retained Pico native-vision runtime, not the older
encoder in `vendor/engine` or the standalone package entrypoint. Supply an
encoder from a locally pinned runtime, verify its SHA-256 is
`bb6e1cdf484e71f790391e6d85d5e131c06668b06e5508d77d9fe14b3df0f2c5`, and
apply `cpu-first-encoder.patch` to a private staging copy with no fuzz. Verify
the resulting SHA-256 is
`010d0a45bf41272b990462f704722c6a8932948e4a0a836b63bd961f8fd8fbee`.
The patch keeps strict state-dict loading and parameter dtypes, but loads the
modules on CPU before transferring them. It logs timings and binds without
serving until preload completes.

Mount that result read-only at `/opt/pico/vision-tools/vision_encoder.py` in
its compatible runtime. Run `vision-guard.py --sha256 <patched-sha256> --`
followed by the encoder arguments, with `VISION_PRELOAD=1` on the rank-0
sidecar and the encoder listener on loopback. Use the checkpoint-specific
vision pack, reference modules, sidecar runtime, and site-specific profile;
no assets are bundled here. Keep separate admission isolation and host-memory
monitoring: the CUDA guard checks a 4 GiB floor at stage boundaries, not a
reservation and not a proof of workload headroom.

Preserve the base encoder's upstream Andy Shu / Picom MIT notices and the
DeepSeek reference module license. See `../NOTICE` and `../LICENSE-BONELLI-MITNC`
for terms of distributing the combined Wave 5 material and derivatives.
