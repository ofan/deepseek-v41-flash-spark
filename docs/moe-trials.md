# Isolated Wave 5 MoE trials

Both switches are off by default. Configure the **vendored Wave 5 engine** in separate clean CMake directories. Do not mix binaries, profiles, cache or spill state across trials. Verify identical binary SHA-256 and launch profiles on all four ranks **before** starting: E1 changes the collective sequence and there is no startup negotiation. Never mix a trial rank into a running ring. The Wave 5 MITNC-1.0 terms, including Section 2, apply; see `vendor/wave5/NOTICE` and `vendor/wave5/LICENSE-BONELLI-MITNC`.

* E1: `-DDSGB10_TRIAL_E1=ON` on the exact profile. Requires DP attention, replicated shared experts and split all-gather. Disable FP4, BF16 wire/reduction, approximate routing and index pruning. Gather native activations and scales before the router, then gather routes. Match all runtime flags, including the combine policy, to the unmodified exact control.
* Q1: `-DDSGB10_TRIAL_Q1_MASK=0x80000` is an example single-layer probe (L19), not a recommended quality setting. The mask selects encoder layers 0 through 19 on the Fast profile. Only eligible nonfused MoE paths change: native activations, FP8 shared weights, ordered combine and FP32 wire. Attention precision, decode and steering are separate variables. Keep the native shared buffers on selected layers because the normal conversion releases them. Use a development split to choose the mask, then freeze it before evaluation.

## Offline receipt contract

Run **one cold request at a time**, no padding/batching or graph capture. On candidate builds enable `DSGB10_TRIAL_TRACE=1` for qualification only. Collect the `moe-trial` lines from each rank, preserving per-rank order, between that request's boundaries. Exclude warmup and other traffic. These lines prove host dispatch only; require a separately completed, graded output. Never use the traced run for speed. Default chunk policy only: a 2,520-row chunk is fused, 2,521 is not. A long prompt entirely split into small chunks is not a positive control.

Use one JSON object per line in each file. Plan rows require unique `id` and `prompt_sha256`, `family` (`mmlu`, `gpqa`, `code`, `tools`, `needle`), `split` (`heldout`), `dataset_sha256`, `grader_sha256`, `model`, `shards`, `tokenizer` (Flash 1214 revision, shard manifest and tokenizer digests from `sources.lock.json`), `input_tokens` (actual formatted tokens), `max_tokens`, `sampling` (`greedy`), `thinking` (`off` or `on`) and `glp` (`off` or `0.75:1-39`). Use independent items and include short negative controls. Require long reference successes in each family. Do not reuse a question with different padding as independent evidence.

Both result files repeat the plan fields and add `mode`, `build_sha256`, `config_sha256` (runtime policy excluding trace and local paths), `output_sha256` (canonical generated token sequence), `cached_tokens` (0), `status` (`complete` only after successful transport and grading without truncation) and boolean `passed`. Candidate rows additionally carry integer `mask` (0 for E1) and `trace` (array of raw dispatch lines without log prefixes). Hash inputs and grading must come from a trusted collector; this scorer does not authenticate receipts.

```
python3 scripts/moe_gate.py E1 plan.jsonl exact.jsonl candidate-e1.jsonl
python3 scripts/moe_gate.py Q1 plan.jsonl original.jsonl candidate-q1.jsonl --mask 0x80000 --target 99
```

E1 compares `exact` to `E1` with identical runtime policy; any output hash or grading difference fails. This is generated-token parity, not logit equality. Q1 compares `official` to `Q1` with steering off. For a separate steering-on run use `matched-native`, not an official claim. Report unmodified Fast on the same tasks separately to attribute improvements. Q1 scores retained reference successes, not net score; the one-sided 95% exact binomial lower bound on **long inputs only** must reach the selected target. Report family counts and losses separately; the pooled bound is not a guarantee per family. Exit 0 passes, 1 fails the quality threshold, 2 rejects malformed or incomplete inputs. No performance claim follows from a quality pass.
