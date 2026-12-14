# GLP-39 runtime steering (ON by default)

GLP-39 is Flash Spark’s *uncensored* preset. It aims to reduce refusals at runtime
without rewriting or duplicating the model weights. A response can still be a
refusal. You can use native vision with either setting.

| Launch on all four Sparks | Behavior |
|---|---|
| `./scripts/spark.py run` | GLP-39 on, alpha 0.75, layers 1–39. This is the setting used for the [decode benchmarks](benchmarks.md). |
| `./scripts/spark.py run --steering off` | Stock model, same weights, no steering vector required. |

Use the same choice on every rank. The [first-install helper](setup-spark.md#pull-and-run-on-a-prepared-ring)
passes the mode explicitly because the published image predates the new default.

The vector was published for **1017**. The [1214 reference run](benchmarks.md#flash-1214-startup)
loaded it at the same strength. That confirms startup, not the effect on refusals
or answer quality with 1214.

## How it works

[Engine implementation](../vendor/engine/) · [GLP-39 patch](../patches/0002-glp-steering.patch)

msuiche's GLP-39 is a **spec-v1** projective direction file for the `residual_stream_post_layer` hook. At selected layer boundaries, the engine folds the layer write into the four residual streams using a rounded multiply followed by four FP32 FMAs, rounds to BF16, and projects each stream independently:

```text
h <- h - alpha * dot(h, direction[layer]) * direction[layer]
```

The implementation preserves the reference's 320-thread × 16-column projection/reduction order. Decode, verification and prefill use the corresponding post-layer boundary. The file selects **zero-based layers 1 through 39 inclusive**, leaving layer 0 alone; the tested **alpha is 0.75**. This is GLP-39 only, not the different GLP-27/spec-v3 pre-Engram method.

## Enable / disable

The bundled-image supervisor has an explicit runtime flag on **every rank**:

```sh
# Default ON (explicit on every rank, including the pinned published image):
python3 /opt/recipe/entrypoint.py --rank RANK --fleet /etc/pico/fleet.conf --steering glp39
# Explicit opt-out on every rank:
python3 /opt/recipe/entrypoint.py --rank RANK --fleet /etc/pico/fleet.conf --steering off
```

Direct engine users instead set `WEIGHTLESS_STEER_PATH` before launch. The file supplies alpha and layers; `WEIGHTLESS_STEER_ALPHA=0.75` is the tested override. Leaving `WEIGHTLESS_STEER_PATH` **unset** disables the hook. Alpha zero preserves the unsteered path while still validating the file. The supervisor clears all steering variables in OFF mode, so an inherited environment cannot silently enable it.

Malformed metadata, unsupported hooks/specs or invalid directions must fail startup, never silently fall back. Do not synthesize a replacement vector or infer equivalence from the filename.

## Artifact and license

Author: **msuiche**. Public source: [GLP-39 model repository](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-39-L1-39-a0.75). Published filename:

`glp.deepseek-v41-flash-1017-GLP-39-L1-39-a0.75.gguf`

The tested full-file SHA256 is `9c66d47701e0ceb42c33906f2d3789c0f1f16b21e7d97185f20f7f3f09fbf5cf` (homeinfra `docs/operations/evidence/pico-glp-upstream-prepare-20261107/README.md`). Verify that exact digest before bundling as `bundle/vectors/glp39.gguf`. The publisher's public model-card metadata declares **MIT**; the base model is also MIT. The vector is required for the default ON launch but optional with explicit `--steering off`; it is **not downloaded or included in this Git repository**. Missing or hash-invalid vectors fail startup in ON mode, never silently fall back to OFF. Retain author/license notices when obtaining it; any hosting access terms must also be respected.

## Recorded validation, not fresh recipe validation

`docs/operations/evidence/pico-glp-upstream-prepare-20261107/README.md` records **0 reference-arithmetic differences** over 798,720 folded values and 156 dot rows. The 1017 vision qualification at homeinfra `cf6e8b67c`, `docs/operations/evidence/pico-image-support-20261111/retrial-spark-only/REPORT.md`, records **9/9 OFF + 9/9 alpha-zero** bit-identical identity (including the 1M needle) and **88/88 image QA with steering OFF + 88/88 with GLP-39**. Native image support and steering are independent switches. The current in-repo launcher enables vision and GLP-39 steering by default. Image-bearing histories are intentionally uncached; changing the steering configuration is not an image-prefix cache feature.

The immutable published distribution candidate predates this default change: its
embedded supervisor defaults to OFF if the flag is omitted. It contains the authentic
vector, and the quick-start explicitly passes `--steering glp39` on every rank to
activate it. New source builds use the updated ON-by-default launcher. No image is
rebuilt or relabeled by this recipe change. The candidate still needs its own GPU
acceptance; see [build gaps](build.md#residual-gaps).
