# Isolated Wave 5 MoE trials

All trial switches are off by default. Configure the **vendored Wave 5 engine** in separate clean CMake directories. Do not mix binaries, profiles, cache or spill state across trials. Verify identical binary SHA-256 and launch profiles on all four ranks **before** starting: E1 changes the collective sequence and there is no startup negotiation. Never mix a trial rank into a running ring. The Wave 5 MITNC-1.0 terms, including Section 2, apply; see `vendor/wave5/NOTICE` and `vendor/wave5/LICENSE-BONELLI-MITNC`.

* E1: `-DDSGB10_TRIAL_E1=ON` on the exact profile. Requires DP attention, replicated shared experts and split all-gather. Disable FP4, BF16 wire/reduction, approximate routing and index pruning. Gather native activations and scales before the router, then gather routes. Match all runtime flags, including the combine policy, to the unmodified exact control.
* E2: `-DDSGB10_TRIAL_E2=ON` on the exact profile, with E1 and Q1 off. Rebuild **all** objects in a fresh directory: E2 adds a field to `MoePCfg`. Only nonfused, single-slice encoder W1/W3 is eligible; decode, small fused chunks and Fast use their existing paths.
* Q1: `-DDSGB10_TRIAL_Q1_MASK=0x80000` is an example single-layer probe (L19), not a recommended quality setting. The mask selects encoder layers 0 through 19 on the Fast profile. Only eligible nonfused MoE paths change: native activations, FP8 shared weights, ordered combine and FP32 wire. Attention precision, decode and steering are separate variables. Keep the native shared buffers on selected layers because the normal conversion releases them. Use a development split to choose the mask, then freeze it before evaluation.
* E3/F3: `-DDSGB10_TRIAL_E3=ON` is one W2 build, tested independently against Exact (E3) and Fast (F3). Do not combine it with another trial. Recompile every consumer of `MoePCfg` and the strip launcher.

## E2: isolate activation reuse before measuring throughput

The design reference is [ds41-fast v0.18.0, P24D](https://github.com/knapcio/ds41-fast/blob/45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8/include/ds41_prefill_w1w3_tiled.cuh), not a kernel dependency. Its medium-batch tile is 96×192×128. E2 keeps Wave 5's 64-row buckets, native E4M3 input, packed E2M1 weights and per-output K order. Three four-warp groups share the same 128-wide activation chunk. For 576 columns this changes nine independent activation gathers to three, **not** a threefold reduction in measured DRAM traffic. The tradeoff is more synchronization per K chain and less weight lookahead. Weight traffic, W2 and collective order are not optimized by this change.

1. Require **both** E2 checks. Run `kernels/test_e2_dispatch` first: it uses the actual tuning setter, combine decision and model configuration of `MoePCfg.wide_up`. It must report 152,064 checks and 720 selections, including forced separate/fused, both L2 settings, grouped and ungrouped thresholds, short tails and disabled configurations. The separate projection fixture forces the kernel for numerical isolation; passing it alone does not demonstrate eligibility. On an isolated, authorized SM121a GPU run `kernels/test_e2_up` under Compute Sanitizer `memcheck`, `racecheck` and `synccheck`. No packs or transport are needed. It clones one bucket permutation **before** running either projection, compares the entire resulting workspace, and requires nontrivial reference writes. Require zero errors and zero unequal bytes in all 12 cases (2,521 / 4,097 / 8,192 rows × raw / mixed coded scales × L2 hints off / on). This tests projection bytes, not full-model equality.
2. For TP4 qualification use a separate default build from the same revision. Lock the stock packs, steering, precision, routing and index policy externally; a dispatch trace is not a precision attestation. Disable approximations, set `DSGB10_PF_MOE_FP4`, `DSGB10_PF_DENSE_FP4`, `DSGB10_PF_MOE_BF16RS` and `DSGB10_PF_MOE_AT_BF16` to 0, and `DSGB10_PF_AG_SLICES=1`. Use auto combine for the primary comparison. Test overrides separately, frozen before workspace sizing and unchanged throughout each run. First use `DSGB10_PF_MOE_AT=0` on both builds for ordered combine. Do not infer logit parity from matching text or compare atomic W2 runs to an ordered reference.
3. After parity, compare default / E2 / default at cold 64K, trace off, equal chunking, zero cache hits. Record actual prompt tokens and separate routed-up time from end-to-end prefill. If testing atomic strips, repeat the whole comparison with matching strips and report control variability separately. Reject dispatch misses, numerical regressions, or gains indistinguishable from control drift. No change to serving defaults follows from these trials.

## E3/F3: bound cache pressure before changing global policy

The design reference is [ds41-fast P24A](https://github.com/knapcio/ds41-fast/blob/45a2f1b4c082b6e1d262fb5b69d78c45d9068dd8/include/ds41_prefill_w2_l2reuse_plan.hpp), not a measured result on this engine. At 8,192 rows, six picks × 576 activations per row occupy 27 MiB native or 13.5 MiB packed, before scales, strips, weights or other L2 users. Wave 5 already manages a persisting cache region. Do not add a second reservation. Change only per-load eviction priority for W2 activation data. Retain whole tiles within the first half of physical bucket rows, capped at 8 MiB; stream the rest. This is a hint, not a guarantee of residency. No changes to routing, scales, weights, accumulation order or transport are intended.

Only encoder nonfused chunks with effective `l2=7` qualify. F3 additionally requires active FP4 MoE, BF16 strip and wire, register W2 and at least 1,024 rows. Unsupported model settings use the base kernel and cannot count as a positive result. `test_e3_w2` compares ordered, grouped, native strip and Fast register paths at 2,521 and 8,192 rows with raw/mixed coded scales (16 cases). On atomic paths only one of six picks contributes to isolate bytes from summation order. Require real six-pick tests separately; never waive differing hashes because atomics are present. Check W2 time, DRAM reads and L2 hit rate against control in a separate profiler pass; reject displacement costs elsewhere.

## One authorized window, separate binaries

Build on a non-serving CUDA host from the same clean commit, toolchain and dependencies. Use a new ignored directory per build. This example uses the vendored source, not the legacy production build helper:

```bash
set -euo pipefail
src=vendor/wave5/ds41f-4xgx10-switchless/engine
out="$PWD/.tmp/moe-$(git rev-parse HEAD)"
mkdir -p "$PWD/.tmp"; mkdir "$out"
for arm in base E1 E2 Q1 E3; do
  opts=(); extra=()
  case "$arm" in
    E1) opts=(-DDSGB10_TRIAL_E1=ON);;
    E2) opts=(-DDSGB10_TRIAL_E2=ON); extra=(test_e2_dispatch test_e2_up);;
    Q1) opts=(-DDSGB10_TRIAL_Q1_MASK=0x80000);;
    E3) opts=(-DDSGB10_TRIAL_E3=ON); extra=(test_e3_w2);;
  esac
  cmake -S "$src" -B "$out/$arm" -DCMAKE_BUILD_TYPE=Release "${opts[@]}"
  cmake --build "$out/$arm" --target dsgb10_rank "${extra[@]}" -j 4
  sha256sum "$out/$arm/server/dsgb10_rank"
done
sha256sum "$out"/{E2/kernels/test_e2_{dispatch,up},E3/kernels/test_e3_w2}
```

1. Require explicit GPU-window authorization, isolated ingress and verified zero in-flight/queued work. If using serving hardware, require a separate approved stop, session snapshot, tested restore and pinned previous image/config. Otherwise use a separate rig. Verify stock 1214 source and rank pack hashes, tokenizer, AWQ identity, topology (rank order spark1, spark2, spark4, spark3), device/GID symmetry, transport, clocks, queues and memory reserve. Use a separate state root per arm and leg. Abort on drift, insufficient reserve, rank mismatch or any other traffic.
2. Set `out` to the staged, hash-verified artifact root on the isolated host. Before TP4, with `set -euo pipefail`, run:

   ```bash
   "$out/E2/kernels/test_e2_dispatch"
   export DSGB10_PF_DOWN_REG=1
   for fixture in "$out/E2/kernels/test_e2_up" "$out/E3/kernels/test_e3_w2"; do
     for tool in memcheck racecheck synccheck; do
       compute-sanitizer --tool "$tool" --error-exitcode 86 "$fixture"
     done
   done
   ```

3. Start all four ranks together per leg. Exact A: `DSGB10_PF_DP=1`, `DSGB10_PF_SH=1`, `DSGB10_PF_AG_SPLIT=1`, `DSGB10_PF_AG_SLICES=1`, `DSGB10_PF_MOE_AT=0`, `DSGB10_PF_IDX_PRUNE=0`, four precision flags above zeroed, no index schedule, approximation, replay thinning or attention quantization. Fast B: freeze a separate matched Fast profile including `DSGB10_PF_MOE_FP4=1`, `DSGB10_PF_MOE_AT=10`, `DSGB10_PF_MOE_AT_AUTO=1`, `DSGB10_PF_MOE_AT_BF16=1`, `DSGB10_PF_MOE_BF16RS=1`, `DSGB10_PF_DOWN_REG=1`, `DSGB10_PF_MOE_DET=0`, no `DSGB10_PF_FP8_LAYERS`. Log effective startup settings; no mutable tune file. Verify controls twice for reproducibility. Qualify GLP off separately from alpha 0.75 layers 1–39. First test short, boundary, mixed-tail and long dispatch with tracing. Require zero parity differences, finite logits and no tool, JSON, thinking or retrieval regression. Record teacher-forced KL and token agreement against matched references when available; text hashes do not establish 0 ULP.
4. Only after correctness, compare **A / E1 / A / E2 / A** then **B / Q1 / B**. Optional W2 extensions: **A / E3 / A** and **B / F3 / B**. Never change more than one variable. Each leg: same warmup outside the sample, then at least three serial 65,536-token cold requests with tracing and profiling off. Use identical formatted token hashes per paired sample, fresh sessions, no prefix hits, no padding. Reject any cache hit, partial result, transport error or overlapping request. Report every prefill sample (actual prompt tokens / measured prefill seconds), median and both bracketing control medians. Require gain over both controls exceeding their absolute drift and repeat a winning bracket independently. Keep client TTFT, solo decode and c=16 separate. Only finalists run cold 256K, 512K and near-1M with output headroom. Restore the original environment and verify interrupted sessions and client semantics before releasing the fence. No trial promotes itself.

## Offline receipt contract

Run **one cold request at a time**, no padding/batching or graph capture. On candidate builds enable `DSGB10_TRIAL_TRACE=1` for qualification only. Collect the `moe-trial` lines from each rank, preserving per-rank order, between that request's boundaries. Exclude warmup and other traffic. These lines prove host dispatch only; require a separately completed, graded output. Never use the traced run for speed. Example: `moe-trial rank=0 rows=2520 layer=0 path=E2 down=1 fused=0`. `down` is the effective `PrefillTuning.down`: 0 auto, 1 separate, 2 fused. `DSGB10_PF_TUNE=down=...` changes `down_m` (W2 grouping), **not fusion**. Auto fuses when `rows × 6 × (256 + 576) ≤ 12 MiB`. The gate checks reported fusion against the frozen mode, per chunk, layer and rank. Under forced separate, 2,520 rows can exercise E2; under forced fused even 8,192 cannot. A long request with no active path fails. The separate quality stratum remains ≥2,521 input tokens regardless of tuning. Historical traces are available only for in-process analysis (`runtime_verified=false`); the CLI rejects them.

Use one JSON object per line in each file. Plan rows require unique `id` and `prompt_sha256`, `family` (`mmlu`, `gpqa`, `code`, `tools`, `needle`), `split` (`heldout`), `dataset_sha256`, `grader_sha256`, `model`, `shards`, `tokenizer` (Flash 1214 revision, shard manifest and tokenizer digests from `sources.lock.json`), `input_tokens` (actual formatted tokens), `max_tokens`, `sampling` (`greedy`), `thinking` (`off` or `on`) and `glp` (`off` or `0.75:1-39`). Include `"dispatch":{"down":0,"chunks":[8192,256]}` for an 8,448-token example. Freeze the ordered chunk lengths for each candidate request and one combine policy for the suite. Repeat the plan metadata on both sides; it describes the candidate protocol, not the internals of an official reference. Use independent items and include short controls. Require long reference successes in each family. Do not reuse a question with different padding as independent evidence.

Both result files repeat the plan fields and add `mode`, `build_sha256`, `config_sha256` (runtime policy excluding trace and local paths), `output_sha256` (canonical generated token sequence), `cached_tokens` (0), `status` (`complete` only after successful transport and grading without truncation) and boolean `passed`. Candidate rows additionally carry integer `mask` (0 for parity arms) and `trace` (array of raw dispatch lines without log prefixes). Hash inputs and grading must come from a trusted collector; this scorer does not authenticate receipts.

```
python3 scripts/moe_gate.py E1 plan.jsonl exact.jsonl candidate-e1.jsonl
python3 scripts/moe_gate.py E2 plan.jsonl exact.jsonl candidate-e2.jsonl
python3 scripts/moe_gate.py E3 plan.jsonl exact.jsonl candidate-e3.jsonl
python3 scripts/moe_gate.py F3 plan.jsonl fast.jsonl candidate-f3.jsonl
python3 scripts/moe_gate.py Q1 plan.jsonl original.jsonl candidate-q1.jsonl --mask 0x80000 --target 99
```

E1, E2 and E3 compare against `exact`; F3 compares against `fast`. Require identical runtime policy within each pair; any output hash or grading difference fails. This is generated-token parity, not logit equality. Q1 compares `official` to `Q1` with steering off. For a separate steering-on run use `matched-native`, not an official claim. Report unmodified Fast on the same tasks separately to attribute improvements. Q1 scores retained reference successes, not net score; the one-sided 95% exact binomial lower bound on **long inputs only** must reach the selected target. With zero losses this needs at least 149 independent long reference successes for 98%, or 299 for 99%. Report family counts and losses separately; the pooled bound is not a guarantee per family. Exit 0 passes, 1 fails the quality threshold, 2 rejects malformed or incomplete inputs. No performance claim follows from a quality pass.

## Native FP8 MoE: isolate flat decoder replay

This experiment changes **how many positions the decoder sees**, not the MoE
kernel. The full-forward control uses `--mode serve --exact`; the candidate
uses `--mode serve` without `--exact`. Explicitly set `--prefill-rows 8192
--small-rows 8` on **both** (the implicit chunk sizes differ). Keep the same
stock 1214 packs, tokenizer, frontend, native ordered MoE and all other policy.
`--exact` alone does not disable Fast quantization. `--ced` is not the serve
switch. Use `NATIVE` in `scripts/native_replay_gate.py` for required effective
values and omit every `UNSET` key, including OEA. These are constraints, not a
launcher. Disable loop adapters, dynamic tuning, prefix reuse across requests,
packed batching and graph capture. Never mix state, clients or trials.

For cold inputs of at least 128 positions the encoder runs over the prefix,
including layer 20's projection. Instead of a full decoder pass, layers 20–39
replay a 128-position window ending at the sampling boundary. Earlier decoder
states are not computed as in full forward. This is **not** a lossless claim.
A text prompt of 65,536 positions checkpoints at 65,534: seven 8,192-row
chunks and one 8,190-row chunk, replay `[65406,65534)`, then two ordinary step
rows. An image span suppresses this checkpoint. A 127-position cold prompt
must not replay. A 128-position prompt replays the entire input, so it is not
useful evidence of quality on a shortened decoder history.

### Offline checks

```sh
python3 scripts/native_replay_gate.py plan.json
python3 scripts/native_replay_gate.py plan.json exact-a.json replay.json exact-b.json
```

These commands only read local files. Plan-only validation is **not** a pass.
The scorer compares the same build in three fresh TP4 invocations, never a
Fast or official-model baseline. Run separately for GLP off and `0.75:1-39`.
Inputs are single JSON objects. Use `fingerprint` in the script for SHA-256 of
canonical JSON (sorted keys, compact separators, ASCII escapes); see
`tests/test_native_replay.py` for synthetic examples, not model evidence.

* Freeze `model`, `shards`, `tokenizer` as for `moe_gate.py`, `glp`,
  `sampling: greedy`, integer `target` (98 or 99), `build_sha256` of the traced
  executable, `config_sha256` and ordered `tasks` before collecting results.
  Each task needs `id`, `family`, `split`, `thinking` (`on`/`off`),
  `input_tokens`, `max_tokens`, `dataset_sha256`, `grader_sha256`,
  `item_sha256` (unpadded independent source item), `prompt_sha256` (formatted
  token IDs plus any media digests). Use held-out MMLU, GPQA, code, tools and
  needle items, each ≥2,521 tokens, both thinking modes across held-out items,
  and at least one ≥64,000-token needle. Use `split: control` for vision, JSON
  and `probe` cases at 127/128/129/130/8195. Include distinct red and blue
  images and a nontrivial code task; do not count padded replicas as new items.
* In each leg record `plan_sha256`, `build_sha256`, `config_sha256`, four
  distinct rank `invocation_ids` in rank order, `mode` (`exact`, `replay128`,
  `exact` respectively), `profile` and ordered `rows`. Use a trusted collector
  to verify matching builds and effective policy on every rank. `profile` is
  the complete normalized runtime policy including `glp`, numeric values for
  `NATIVE`, and boolean `exact`; fingerprint that object **excluding only
  `exact`** for `config_sha256`. Normalize host-local paths to artifact digests.
* Each row: `id`, `task_sha256`, observed `prompt_sha256` and `input_tokens`,
  `cached_tokens: 0`, `completion_tokens`, `finish` (`stop` or `tool_calls`),
  `status: complete` only after transport, generation and grading complete,
  boolean `passed`, `output_sha256` of generated token IDs including reasoning
  and tool output, and `trace`. Probes also need the finite chosen-token
  `logprobs` array. The collector must verify semantic answers, thinking mode,
  tool arguments, JSON validity, no truncation and no cache hits independently.
* **Future authorized isolated collection only:** configure one clean build
  with `-DDSGB10_TRIAL_REPLAY_TRACE=ON` and E1/E2/E3/Q1 disabled. For each
  serial request capture only its raw `native-replay` lines from all ranks,
  preserving rank-local order. No padding, warm starts or unrelated requests.
  Trace records host dispatch after the replay call, not CUDA completion or
  evidence of all launch flags. Never time a trace build. No production defaults
  are changed. Do not manufacture traces for historical performance samples.

The gate rejects unstable exact repeats, missing evidence and profile drift
(exit 2). It reports observed output and probe differences separately from
retention. Only independent long reference successes count toward the pooled
one-sided 95% bound (149/299 with no losses for 98/99% respectively). Strict
qualification also requires no changed output hashes, grades or probe
logprobs, and both sides must pass controls, tools and needles. Exit 1 means
insufficient confidence or failed equivalence; 0 means this finite screen
passed, **not** full-logit equality, KL, per-family confidence, warm KV parity,
or authorization to deploy.

### Private multiple-choice inputs for native replay

`scripts/prepare_native_mcq.py` is an offline source adapter, not a runner.
Use Python 3.10+ with `pyarrow` and a private, ignored source directory. Supply
these publisher files (all SHA-256 pins are enforced before parsing):

* [CAIS MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all)
  (MIT): `all/{split}-00000-of-00001.parquet` for test, dev, validation and
  auxiliary_train. Name them `mmlu.parquet`, `dev.parquet`, `validation.parquet`
  and `auxiliary_train.parquet`, respectively. Only test items are eligible.
* [GPQA by Irving David Rein](https://github.com/idavidrein/gpqa/tree/56686c06f5e19865c153de0fdb11be3890014df7)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): `dataset.zip`,
  `README.md` as `pinned-author.md` and `prompts/chain_of_thought_examples.json`
  as `chain_of_thought_examples.json`. The adapter uses the authors' published
  archive instructions and Diamond CSV only. Keep examples and keys private;
  never commit, publish, train on or send them to external inference services.

Supply a reviewed JSON array of SHA-256 hex digests of previously exposed
question stems (`stem` uses UTF-8 after NFKC, case folding and whitespace
collapse). Never silently replace a missing exclusion list with an empty one.

```sh
umask 077
python3 scripts/prepare_native_mcq.py .tmp/sources .tmp/exposed.json .tmp/mcq-v1
```

The fixed seed ranks normalized stems, not answers. Both copies of repeated
stems are dropped, as are training, dev, validation and author few-shot matches,
blank or duplicate choices, and ambiguous GPQA option references. Keep all 50
items per family. MMLU preserves choice order; GPQA distractors are permuted
and correct positions balanced within alternating thinking strata. `manifest.json`
binds source revisions, exclusions, counts and file digests. The two family
JSONL files include source row offsets and keys. Only `requests.jsonl` contains
request bodies; keep `keys.jsonl` separate. Send only the `request` object in
an authorized isolated collection. Compare the trimmed final answer to the exact
uppercase key after validating completion, thinking, cache and finish metadata.

These are **long-context adaptations**, not standard benchmark scores. The
ledger is context, not an independent question. Use the pinned frontend to
measure formatted token counts and hash the IDs before adding tasks to a frozen
plan. Review contamination and independence separately: normalized-stem checks
cannot establish training non-exposure or rule out paraphrases. Do not replace
misses, pool GLP arms, or count generated template variants as independent
without justification. This step neither runs nor relaxes the A/R/A gate.

### Cold decoder dependency-cone trial (v2)

This is a separate **regression** experiment, not a change to the flat-128
protocol or a serving preset. Flat replay keeps the global pool but discards
local history at every decoder layer. A 128-row window at one layer does not
bound 20 layers of dependencies. Even identical grades do not imply identical
reasoning, tool tokens or final token sequences.

For an isolated `DSGB10_TRIAL_CONE=ON` build, `--exact` still computes all
layers. Without `--exact`, take the last sampled prefill boundary `P` (the
text checkpoint before its short tail, or the full image span prompt). Keep
`1 + 20 * 127 = 2541` or more decoder rows. Round the start **down** to a
multiple of 8192 so suffix chunk shapes remain those of full forward. A zero
start means full forward, independent of task, GLP and thinking mode. At
65,536 text tokens, P=65,534 and the decoder processes 8,190 prefill rows
plus the two ordinary step rows, not just the last 128.

The prefix still computes the encoder and L20 global compressor at every
position. L24/28/32/36 select from that same pool. The first suffix chunk
projects L20 once, then starts the decoder's **local** windows empty; later
chunks use ordinary ring continuation. The extent also covers the L39
snapshot's input rows (`19 * 127 + 128`). No snapshots near the cut are
exposed. Both trial arms disable reuse and packed prefill; never use this
binary to serve traffic. This argument covers dependencies, **not** floating
point identity, top-k ties or device state. Changing speculative, looping,
cache, chunking or model policies requires a separate validation.

1. Under `umask 077`, run `python3 scripts/prepare_cone_pool.py OLD_DIR
   PARENT_POOL_FILE_SHA256 NEW_DIR` in private ignored storage. The source
   directory contains `pool.json`, `keys.jsonl` and `requests.jsonl`. This
   preserves order, grade keys, schemas and thinking-off caps, sets **all**
   thinking-on `max_tokens` to 16384, and binds the new body and asset hashes
   to the parent. Re-encode with the pinned frontend and check all prompt IDs
   and media digests before freezing. This is headroom, not permission to
   truncate, splice, force a final answer or retry selectively.
2. Build a single traced rank with `-DDSGB10_TRIAL_CONE=ON
   -DDSGB10_TRIAL_REPLAY_TRACE=ON` and all other trials off. Use the native
   profile above with `--mode serve --no-spec --no-graphs --disk-gib 0
   --keep-gib 0 --max-ctx 1048576 --prefill-rows 8192 --small-rows 8` and frontend
   `--thinking-reserve 0` with a sufficient `--max-tokens` cap. Record
   `trial: native-cone-v2`, normalized `rank_args` (without `--exact`) and
   `front_args` in the effective profile. Add the new pool file digest as
   `pool_sha256` to each new plan. Do not recycle v1 build or profile pins.
3. In an authorized isolated window collect fresh, serial, zero-cache
   `exact`, `cone`, `exact` legs per GLP arm. Follow the native receipt
   contract above, adding observed `request_sha256` from the submitted body
   to each row and collecting raw `native-cone` lines for all four ranks.
   Check transition edges separately: 2540/2541/2542 rows after a chunk,
   a second suffix chunk with a tiny remainder, and a long-input continuation.
   Compare checkpoint logits and ring state before considering warm reuse.
4. `python3 scripts/native_cone_gate.py NEW_DIR/pool.json PLAN [A C A2]`
   validates the plan alone or scores all three legs. Incomplete runs,
   `finish=length`, noncold rows and missing or misplaced resets are invalid
   (exit 2). A complete regression can still fail (exit 1): the original
   grade, output, probe, functional and pooled retention requirements stand.
   Report `cut_active_only` separately: full-forward fallbacks do **not**
   provide evidence for skipped work. `regression_passed` is the pooled
   check only. Exit 0 (`gate_passed`) additionally requires the same lower
   confidence bound on cut-active held-out items alone (at least 299 reference
   successes with no losses at 99%). Previously inspected items are not a
   fresh held-out sample. Never infer a retention guarantee from this screen.
   Only time a separate untraced build after correctness checks.

### Active long-input panel (private, offline)

The original 407-task cone regression has only four cut-active tasks. Append
**all** 320 MMLU and 80 GPQA Diamond items selected after excluding the prior
100 MCQs, the reviewed stem list (including the generated tasks), source split
matches and duplicates. Use the same pinned sources, preparation seed, rights
and exclusions described above. Do not reuse the prior review as approval for
the new items. Keep the data, keys, traces and receipts outside version control.

Build the text-only formatting adapter on a development host with cached
Cargo dependencies. `V2` is the frozen 407-task v2 directory, `SOURCES` the
original MCQ input directory, `PREVIOUS` the first 50+50 normalization with
its manifest, `EXCLUSIONS` the prior JSON stem list, `TOKENIZER` the pinned
1214 tokenizer, and `NEW` a nonexistent private directory. Use a fresh scratch
copy, never edit vendored source.

```sh
umask 077
mkdir -p .tmp/cone-format
cp -R vendor/wave5/ds41f-4xgx10-switchless/frontend .tmp/cone-format/
front=.tmp/cone-format/frontend
mkdir -p "$front/examples"
cp scripts/cone_encode.rs "$front/examples/"
cargo build --offline --locked --manifest-path "$front/Cargo.toml" --example cone_encode
python3 scripts/prepare_cone_active.py "$V2" "$SOURCES" "$PREVIOUS" "$EXCLUSIONS" \
  "$front/target/debug/examples/cone_encode" "$TOKENIZER" "$NEW"
```

Each question appears once, **after** an irrelevant ledger with deterministic
tags. These test interference and cut dispatch, not retrieval from a skipped
prefix. Each length has 32 MMLU and 8 GPQA items **per thinking mode**:
10,735 (first active text input), 16,387 (two-row final chunk), 18,926 and
18,927 (cut moves from 8,192 to 16,384), and 65,536 (cut at 57,344).
Re-encode and verify formatted IDs, asset hashes and pinned grader locally;
freeze the printed raw pool digest independently before collection. The logical
tasks and asset hashes are also pinned in code, apart from compiler-dependent
encoder metadata. A different selection or tokenizer is a different experiment.

In a separately authorized isolated window collect **807** complete rows per
leg under the v2 contract, with a trusted collector verifying outputs against
keys; the gate consumes grades, not raw answers, and cannot authenticate them.
Use the new pool and fresh profile/build pins. Score each GLP arm separately:

```sh
python3 scripts/native_active_gate.py "$V2/pool.json" "$NEW/pool.json" \
  "$FROZEN_POOL_SHA256" PLAN EXACT CONE EXACT_REPEAT
```

The full unmodified cone gate must pass. Additionally, the new 400 alone
must retain at least 299 reference-correct answers with zero losses and a
one-sided 95% lower bound of at least 99%. Do not subset, top up after seeing
results, count old needles, pool arms, or infer independent retention without
review of contamination and representativeness. Offline coverage is not parity.

### Cold cone qualification tools (offline and isolated only)

The following checks address different claims. None enables serving. Do not use
private benchmark questions to debug tracing. Keep input, logs, hashes, plans
and receipts private and outside tracked paths. Never time the differential build.

1. **Reachability (no GPU).** With C++17 and Z3 development headers/library,
   run `scripts/check_cone_math.sh`. This checks the aligned cut, all symbolic
   predecessor paths through 20 layers, the observable 128 of 256 physical ring
   slots and the actual compiled checkpoint/planner bounds. The proof assumes
   an identical encoder/global pool and row-local operations except for the
   128-wide attention edge. It does not establish those implementation contracts,
   GPU scheduling, rounding or numerical equivalence.
2. **Diagnostic build (separate isolated GPU window).** Build `dsgb10_rank`
   with `-DDSGB10_TRIAL_CONE=ON -DDSGB10_TRIAL_REPLAY_TRACE=ON
   -DDSGB10_TRIAL_CONE_DIFF=ON`. Use the native profile above on all four ranks,
   Engram enabled, `--slice 0`, `DSGB10_REUSE_EXACT=1` and
   `DSGB10_PF_AG_SLICES=1`. The first variable preserves checkpoint and small
   remainder dispatch; `choose()` still disables actual reuse. The DIFF guard
   refuses concurrent starts, loop and prediction requests. Configuring 16
   slots does not qualify concurrent use. Keep the listener isolated and submit
   one request at a time. The ordinary trial exclusions (graphs, speculation,
   disk/keep tiers, packed prefill) still apply.
3. **Active probe comparison.** Freeze an identical greedy request and effective
   profile, including weights, frontend, image input if any, and build hash.
   For each GLP setting separately collect fresh exact/cone/exact legs, only
   toggling `--exact`. Include active text at 10735, 16387 (two-row suffix
   remainder), 18926, 18927 and 65536 tokens, a vision span at 10733, and a
   long continuation. Use the ordinary dispatch check for inactive controls
   such as text 10734; they cannot qualify skipped work. For each active probe:

   ```sh
   python3 scripts/cone_diff.py EXACT.json CONE.json REPEAT.json
   ```

   Each private JSON object contains `mode` (`exact` or `cone`), `family`
   (`text` or `vision`), `glp` (`off` or `0.75`), `input_tokens`, four fresh
   `invocation_ids` in rank order, `build_sha256`, `config_sha256` (effective
   profile excluding the exact toggle), `request_sha256`, `prompt_sha256`,
   `cached_tokens` (0), `status` (`complete`), `finish`, `completion_tokens`,
   `output_sha256` (ordered generated token IDs) and `trace`. Capture all raw
   `native-cone`, `cone-arm-v1` and `cone-diff-v1` records for this request as
   strings without logging prefixes; preserve rank-local order. Do not mix
   requests. The collector is trusted for request association, hashes and
   invocation identity. In particular, the GLP direction tensor digest is not
   the vector file digest. The comparator rejects missing ranks, duplicate
   observations, fallback cuts, non-native dispatch and unmatched inputs.

   The diagnostic hashes every newly emitted L20 compressed row and key,
   including scales. At the sampled prefill checkpoint it observes the last
   valid 128 KV inputs per layer, the final row's decoder index selections,
   expert routes and weights, owner residuals (collapsed row at L39), and all
   four unsampled vocabulary-logit shards. A text prompt's last one or two
   ordinary step rows are **after** this checkpoint; verify final token IDs
   separately as included above. No per-step logit or snapshot restore proof is
   implied. Exit 0 means matching observations, 1 a divergence (exact repeat
   checked first), 2 invalid evidence. `first` is comparison order, not a
   causal diagnosis. Stop at any mismatch. Synchronization can hide races;
   repeat functional checks without the differential instrumentation.
4. **Held-out retention (offline scoring).** Resolve any failed reference
   controls before spending the private panel. Use the ordinary trace build
   without DIFF for the locked full panel. With the same frozen pool and build
   in both arms, use the collector's `profile.vector` (null or the pinned
   `optional_glp39_sha256`). The arm names here are `off` and `0.75:1-39`.

   ```sh
   python3 scripts/cone_retention.py PARENT_POOL POOL "$FROZEN_POOL_SHA256" \
     OFF_PLAN OFF_EXACT OFF_CONE OFF_REPEAT ON_PLAN ON_EXACT ON_CONE ON_REPEAT
   ```

   The wrapper runs the existing active gate separately per arm and additionally
   requires identical non-GLP profiles and 24 distinct rank invocations. Exit 0
   requires both passes; 1 is a complete failure and 2 is incomplete or invalid.
   No pooling across GLP, replacement of failed tasks or change to the parent
   gate. Even a full pass is not permission to serve. Warm reuse, branching,
   cancellation races, SSD reload, concurrent slots, speculation, packed paths
   and graph capture require independent state and continuation tests.
