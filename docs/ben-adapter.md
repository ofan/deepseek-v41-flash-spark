# Wave 5: isolated BF16 attention adapter

This is a pinned adapter path in `vendor/wave5`, not an option in the legacy package launcher.
Use only [spellbreak/DeepSeek-V4.1-Flash-1214-uncensored](https://huggingface.co/spellbreak/DeepSeek-V4.1-Flash-1214-uncensored/tree/afcf905916fad4c5d1562438c862ba06a68af461)
(formerly benthecarman) on stock 1214 TP4 packs. Obtain the pinned revision's
`lora/adapter_model.safetensors` and `LICENSE` separately. No weights are bundled.

```
python3 scripts/pack-ben-adapter.py lora/adapter_model.safetensors LICENSE /path/to/new-private-dir
```

Keep the supplied MIT notice with each shard. Set `DSGB10_BEN_ADAPTER` on **each**
rank to the absolute path of its own `rank<R>.safetensors` (use TP rank, not host
number). Unset `WEIGHTLESS_STEER_PATH`, `WEIGHTLESS_STEER_ALPHA`,
`WEIGHTLESS_STEER_LAYERS`, `DSGB10_LOOP_ADAPTER`, and `DSGB10_AWQ_DUMP`.
Use a private socket and isolated store, with `--disk-tag ben-afcf9059 --disk-gib 0
--keep-gib 0`. The tag is reserved; the candidate cannot load or overwrite retained
stock sessions. Do not connect the production frontend to the trial. Leave the
normal 4 GiB availability floor in force. A restart requires an independently
verified drain. Do not use this trial configuration as a production SSD profile.

For live serving use a fresh private directory per rank and the distinct
`--disk-tag ben-afcf9059-prod --disk-gib 234 --keep-gib 0` profile. This permits
SSD spill in the current generation only. Do not share the directory with stock
or the trial. Require matched D5 ranks and frontend, private D5 state on rank 0,
peer RAM disabled, and all four adapter digests before admitting requests.
Replay client history; never import retained KV from different weights.

The rank loader validates each shard, adds the rank-32 FP32 factors at scale 1 to
the dequantized weights, rounds to BF16 and verifies the complete local L2 digest
before accepting the model. Order per layer: `wkv`, `wq_a`, `wo_b`, `wq_b`.
The first, second and fourth split output rows, the third splits input columns.
The projection weights occupy 1,861,222,400 additional bytes per rank before
workspace and savings from omitted copies. TP attention replaces DP prefill;
FP4 and FP8 attention shortcuts cannot substitute the original four projections.
This does **not** make every kernel in the model BF16 or qualify GPU outputs.

Host checks from the Wave 5 engine directory (`$OUT` is a private scratch directory):

```
c++ -std=c++20 -O3 -ffp-contract=off -fno-fast-math -I. model/ben_adapter.cpp \
  model/tests/ben_adapter_test.cpp -o "$OUT/ben_adapter_test"
"$OUT/ben_adapter_test"
```

For a full offline weight check, pass the shard path and rank as arguments and
stream the 160 local L1 weight and natural scale pairs on stdin, in the order above.
Verify the process exits successfully before using any stdout. Untile the returned
L2 data (row width in bytes = 2K), join the TP slices, and compare each resulting
SHA-256 with `sha256_merged` in the pinned `MANIFEST.json`. The optional final
argument `layer0` limits the fixture to the first layer and tests incomplete-bind
rejection; it does not validate the whole-model digest.
