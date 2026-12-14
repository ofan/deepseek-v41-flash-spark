# Flash Spark engine benchmarks on four DGX Sparks

The current setup targets **Flash 1214**. The saved runs cover **1214 startup** and
**1017 prefill and output** on four GB10 GPUs. These reference builds differ from
the [public runtime](build.md), whose four-rank GPU qualification is pending.

## Flash 1214 startup

On December 14, 2026, the reference engine loaded [Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
on four GB10s with GLP-39 at 0.75 and a matching 1214 vision pack. Each worker
loaded **72.38 GiB** of weights. Rank 0 also loaded **266 vision tensors in
6.6 seconds** and reported **0.95 GiB** allocated by the CUDA encoder. These are
startup measurements from one run, not image latency or token throughput.

| Rank | Ring connected | Weight load | Load rate | Ready after launch |
|---:|---:|---:|---:|---:|
| 0 | 0.9 s | 14.3 s | 5.45 GB/s | 20 s |
| 1 | 1.7 s | 14.4 s | 5.39 GB/s | 21 s |
| 2 | 1.7 s | 14.5 s | 5.37 GB/s | 21 s |
| 3 | 1.5 s | 16.3 s | 4.75 GB/s | 20 s |

The [engine](../vendor/engine/ds41f-4xgx10-switchless/engine/server/main.cpp)
reports ring connection and readiness relative to each worker’s start. Weight
load is a duration within that interval. The short requests sent afterward
went through a proxy, so they cannot supply comparable prefill or decode rates.

## Cold prefill and single-stream output (2026-12-14)

| Flash 1017 engine timing | First run | Repeat after restart |
|---|---:|---:|
| 32,734 input tokens, no cache reuse | **10,042 tokens/s** (3.260 s) | **9,999 tokens/s** (3.274 s) |
| Counting, median output rate | **170.8 tokens/s** | **169.6 tokens/s** |

These are [engine timings](../vendor/engine/ds41f-4xgx10-switchless/engine/server/serve.cpp),
not HTTP round-trip speeds. On each run, one long prompt asked for an embedded
label. Three separate 2,067-token prompts asked the model to count in order,
with a 180-token output limit, temperature zero and reasoning disabled. Each
hit the limit. Output rates after the first token were **171.0, 169.8, 170.8**
and **169.6, 169.6, 169.8** tokens/s. Counting is highly predictable; use the
next table to estimate code and prose performance.

Source: saved Pico request timings for the two **1017** checks at 15:12 and
16:40 UTC, before the 1214 switch. The November client-side tests used different
workloads and timing boundaries, so these numbers don’t establish a speedup over November.

## Fresh decode battery (2026-11-13)

| Streams | Prose decode tok/s | Code decode tok/s | Prose end-to-end tok/s | Code end-to-end tok/s |
|---:|---:|---:|---:|---:|
| 1 | 72.297 | 73.187 | 68.530 | 69.160 |
| 4 | 107.232 | 161.501 | 105.263 | 156.611 |
| 8 | 156.079 | 261.548 | 58.594 | 259.196 |
| 16 | 236.405 | 320.541 | 234.320 | 252.712 |

**58/58 requests succeeded** on Pico `b7c3eb5`, each with 256 output tokens. Each cell represents
one wave on a shared server, not sustained load. Decode excludes the wait for
the first token. End-to-end rates include it. All multi-stream rates are totals.

From 1 to 16 simultaneous requests, aggregate decode increased **4.38× for code**
(320.541 / 73.187) and **3.27× for prose** (236.405 / 72.297). This compares
concurrency on the same four GPUs, not four GPUs against one. At eight streams
the prose requests waited **21.9–23.6 seconds** for the first token, which is
why the end-to-end rate drops even as decode gets faster.

## Prefill and earlier output measurements (2026-11-11)

| Measurement | tok/s (rounded) | Evidence |
|---|---:|---|
| Text prefill 32K | **8,951** | [V], Prefill baselines and gates (8951.37260359027) |
| Text prefill 131K | **9,259** | [V], same table (9259.254439942204) |
| Text prefill 500K | **9,076** | [V], same table (9076.005975294524) |
| Text prefill 1M | **8,598** | [V], same table (8598.31519705911) |
| Text decode single stream | **88.772** | [V], Remaining frozen gates (88.77236151328667) |
| Text decode c4, aggregate | **151.552** | [V], additional unchanged-suite observation |
| Text decode c16, aggregate | **269.804** | [V], additional unchanged-suite observation |

Prefill is the prompt token count reported by the server divided by the client’s
time to first token, with a one-token completion. The two longest prompts contained
499,972 and 1,047,987 tokens. The latter took **about 122 seconds** to first token
(1,047,987 / 8,598.315). This is near the context limit, not exactly at it.

The earlier decode test divided all completion tokens by full-wave wall time.
It used different prompts and timing boundaries from the November 13 test.

## GPU temperatures under load

A separate November 6 test ran 28 long-context retrieval requests, including
16 concurrent prompts of nearly 1M tokens each. Across all four GPUs the median
was **81 °C** and the highest reading was **86 °C**. Peak readings by rank were
**86 / 85 / 85 / 85 °C**. These are GPU sensor samples, not CPU or ambient readings.

The calculation uses all 97 samples labeled `during` on each GPU (388 readings,
01:43–02:32 UTC), excluding setup and shutdown. Source: [T] below. This earlier
cache experiment used a different build and did not qualify its enlarged cache.
Neither the November 13 throughput run nor the December 14 startup run recorded
comparable temperatures. There is no matched uncapped run to quantify cooling gains.

## November 13 decode methodology

**Benchmarks measured with every GPU capped at 2,200 MHz (graphics clock).**

Read-only requests against the live production vision image `2026.11.08-native-vision-trial-r1`,
engine **b7c3eb5**, stock 1017 + GLP-39 alpha0.75, layers1–39, TP4,16 slots,1M context.
Every GPU has an **active configured 2,200 MHz graphics-clock cap**. Post-run samples
were 2,184–2,190 MHz; the numeric power limit is unavailable (`N/A`). This is a clock
cap, not a claimed wattage setting. No serving setting was changed.

### Method and reproducibility

- Used the existing `bench.py` built-in **prose** and **code** prompts verbatim,
  filtered by their original dictionary keys; no authored/generated eval prompts.
  Each wave repeats that arm's prompt across its streams. It is **not a distinct-user
  prompt mix**, and cached/repeated input can affect first-token timings.
- Reused `multistream.http_streams` and `multistream.report`. Requests go directly
  to the rank0 frontend, streaming, temperature0, thinking disabled, max_tokens256,
 60-second HTTP timeout; stop on the first failing configuration.
- **Decode aggregate** = sum of `(completion_tokens - 1)` divided by
  `(latest completion time - earliest first-output-token time)` across the wave.
  At c1 this is per-stream decode; c4/c8/c16 are aggregate ring throughput.
- **End-to-end aggregate** = sum of completion tokens divided by
  `(latest completion time - earliest submission time)`. This includes first-token
  delay. It is distinct from decode throughput and from prefill throughput.
- The eight-stream prose wave had **21.882–23.619 seconds TTFT**; code at16 had
  **3.478–4.446 seconds TTFT**. The receipt does not attribute these delays. Decode
  throughput alone hides them. No latency or capacity guarantee follows from this run.
- The November 11 c1/c4/c16 rates use different prompt mixtures/denominators;
  do **not** report the new prose/code numbers as a percentage regression against them.

Reproduce on your own idle/authorized server (no endpoint is embedded):

```sh
python3 scripts/benchmark-decode.py --url http://127.0.0.1:8888/v1 \
  --max-tokens 256 --timeout 60 --out decode.json
```

The wrapper imports this repository's included benchmark implementation. Measurement
receipts contain **timings, token counts, prompt/tool hashes and configuration only**,
not request text, generated text, endpoints or deployment identifiers:

- [Every configuration and request timing](benchmarks/2026-11-13-decode.json).
- [All four live GPU caps and restart/OOM counters](benchmarks/2026-11-13-gpu-cap.json).
- Vendored `bench.py` matches the measurement tool hash exactly. `multistream.py`
  differs only in a disclosed generic default data path; the source manifest records
  both hashes. Prompt hashes match the included built-ins. This documents the
  actual measured original tool rather than pretending the sanitized file was run.


## Accepted production correctness and capacity

| Check | Result | Evidence |
|---|---|---|
| Text identity, steering OFF | **9/9 bit-identical**, including 1M needle | [V], Remaining frozen gates |
| Text identity, alpha-zero | **9/9 bit-identical** | [V], same |
| Fixed image QA OFF | **88/88** correct | [V], six fixed cases, streaming/nonstreaming, repeated c1/c16 |
| Fixed image QA GLP-39 | **88/88** correct | [V], same matrix |
| Protocol | **12 rounds, zero leaks/errors** | [V], Remaining frozen gates |
| Stability | **16/16 streams, zero errors/restarts/OOM** | [V], Remaining frozen gates / final fleet |
| Text capability | **6/6** | [V], additional observations |
| Long needles | **2/2 exact**, established 500,025 / 1,048,025 targets | [V], additional observations; [Q], exact lengths |
| Active slots / context | **16 / 1,048,576** | [V], Candidate, packaging and settings |
| Saved-session RAM / SSD per rank | **3 GiB / 160 GiB**, **32 GiB** disk guard | [V], standing settings; [C], storage contract |

These counts do not claim 88 distinct image fixtures or 14 new capability cases. The fixed set has six known-answer images; 88 is the request/repeat/concurrency matrix size per steering arm. The current report records 6/6 capability plus 2/2 needles, not a newly rerun 14-point suite.

## Local serving acceptance (2026-11-14)

This is the **completed small serving acceptance check**, not a standardized
model-quality benchmark. The fresh GLP-39 run scored **14/14 (100%)**:

| Component | GLP-39 ON, alpha 0.75 |
|---|---:|
| Adoption capability | **6/6** |
| Fixed long-context needles | **2/2** |
| P5 capability | **6/6** |
| **Combined serving acceptance** | **14/14** |

The checks are the existing serving-gate quality subset from [Q]. No new prompts
were authored. Default sequential concurrency **1**, stock 1017, engine **b7c3eb5**,
GLP-39 **alpha 0.75, layers 1–39**, 16 slots and 1,048,576-token context:

- Adoption capability and fixed needles: streaming, temperature **0**, seed **42**,
  thinking disabled, maximum **128 output tokens**. Unchanged retrieval inputs
  target **500,025** and **1,048,025** tokens; exact parsed JSON equality determines
  the needle verdict.
- P5 capability only: non-streaming, temperature **0.0**, reasoning effort **high**,
  maximum **8,192 tokens**, no seed set by the suite. Original per-case checks were
  unchanged; these include string checks, not comprehensive code execution.
- Client timeout **300 seconds per request**. The runner paused before submitting
  another check while other requests were admitted or in flight, with a
  **180-second** wait limit. It monitored load every **5 seconds**, stopping if
  at least **4** other requests persisted for **3 consecutive** observations.

The run completed **2026-11-14 15:41:13–15:45:33 UTC**, with **72** load observations
and at most **1** other admitted/in-flight request. It paused for other traffic;
there was no request error or sustained-contention abort. Sampled counters do not
exclude every user's latency impact. Production steering, routing and 2,200 MHz
caps were unchanged; container PIDs/start times and session-file identities/sizes
were preserved, with zero restarts or OOM kills. A real post-run completion returned
HTTP **200** from the expected serving backend.

[Original sanitized serving-check receipt](benchmarks/2026-11-14-quality.json)
retains all 14 verdicts, token usage, durations, prompt/answer hashes and source-tool
hashes. Its original comparison-planning metadata is historical, not the current
benchmark plan. The measured 14-check result is unchanged. It is not an HLE score,
and no numeric comparison between 14/14 and 44.0% is valid. This check does not
qualify the sanitized public runtime for four-rank GPU serving.

## Historical comparisons — not current production

| Historical version / measurement | tok/s | Evidence |
|---|---:|---|
| Sampler r1 text prefill 32K / 131K | 8,999 / 9,380 | [S]; standing baselines reused in [V] |
| Sampler r1 decode c1 | 88.6 | [S]; standing baseline reused in [V] |
| Prior Pico/r5-comparator prefill 32K / 131K | 9,098.9 / 9,479.4 | [C], **Prior Pico** column; reused by [Q] |
| Prior Pico/r5-comparator decode c1 / c4 / c16 | 82.2 / 155.0 / 259.5 | [C], **Prior Pico** column |
| Official-stock vs steered combined capability/needle points | 14/14 vs 14/14, delta0 | [Q], historical r4 gate |

The 14 points are adoption capability6 + needles2 + P5 capability6 [Q], not 14 independent current-vision prompts. [C]'s Fixed r5 column differs from its Prior Pico column; do not conflate them. Current prefill deltas against the sampler comparison are -0.5293%, -1.2873%, +0.0857%, -0.0119% at the four contexts, and decode +0.1945% [V].

## Evidence references

Homeinfra branch `glp/pico-glp-steer-20261106`. Current [V] is pinned at **cf6e8b67c8cb4c7a07dc52aaccf16f09fb39e774**; the other directories are retained historical evidence in that lineage.

- **[V]** `docs/operations/evidence/pico-image-support-20261111/retrial-spark-only/REPORT.md`: accepted current vision rates, QA, identity, protocol and stability.
- **[T]** `docs/operations/evidence/owen-20261026/pico-retest-20261106/{result.md,telemetry.jsonl}` at the same revision: long-context workload and NVIDIA GPU temperature samples.
- **[H]** `docs/operations/evidence/pico-image-support-20261108/window-r2/HOST-QUALIFICATION.md`: 266 tensors; 970,536,960 payload bytes; CPU reference6/6 and zero differing span elements. Host proof, not CUDA/CPU bitwise proof.
- **[S]** `docs/operations/evidence/pico-token-corruption-20261108/README.md`: historical sampler rates and combined14/14.
- **[C]** `docs/operations/evidence/pico-session-cache-fix-20261106/README.md`: method, prior/fixed comparison and session/spill contract.
- **[Q]** `docs/operations/evidence/pico-glp-r4-window-20261106/README.md`: historical14/14 quality and exact needle targets.

Only sanitized documentation/provenance is included here; no raw request, tokenizer, generated-response capture or test image payload is copied into the recipe.

<details>
<summary>Separate evaluation: HLE dataset and adapter notes (Flash 1017)</summary>

## Standardized quality comparison — dataset staged

The comparison selected for this recipe is **HLE without tools, text-only subset**,
with GLP-39 **ON at alpha 0.75, layers 1–39**. DeepSeek's published reference is
**44.0%**. No steering comparison is planned; the local acceptance check above
remains a separate serving check.

| Benchmark | DeepSeek official | Recipe with GLP-39 ON | Recipe minus official |
|---|---:|---|---|
| HLE without tools, text-only | **44.0%** | **Not measured** | N/A |

**Run status: not run; samples 0; raw result absent; recipe score and delta null.**
This does not mean a score of 0%. No partial subset, exact-match smoke score or
local serving score is substituted for an HLE result.

### Dataset access resolved (2026-11-14)

The stored account now holds the access grant. The pinned official parquet was
downloaded and verified locally on **2026-11-14**:

| Item | Value |
|---|---|
| Source | [`cais/hle`](https://huggingface.co/datasets/cais/hle), split `test` |
| Revision | `5a81a4c7271a2a2a312b9a690f0c2fde837e4c29` |
| HTTP status | **200** |
| Questions | 2,500 total; **2,158 text-only**; 342 with images |
| Parquet SHA-256 | `6d0ee0602e8aea6b159509577e884f48ecac7b8e3f6822a35f51335a446c726a` |
| Text-subset SHA-256 | `abd8d7ea4e9f0b0b38e550762006ff86714160996133e22a823ebf60d4036c07` |

Selection uses the evaluator's unchanged image predicate and keeps source order.
Questions and answers are unchanged and stay outside this repository. The counts
are locally measured, not copied from documentation.

### Output-budget fix and limits of the diagnostics

The production frontend uses its compiled **32,768-token** default and cap because
the launcher omitted `--max-tokens`. No engine patch is required: the existing
frontend already accepts an explicit override. The source recipe now passes
`--max-tokens 262144` by default; `--max-output-tokens` configures this in the
launcher, validated between 1 and the 1,048,576-token context. Input plus output
still cannot exceed context. See the [source-launcher setup](setup-spark.md#output-budget-source-launcher-fix).

**Deployment status:** source fix only. The immutable public image, production
processes, clock cap, steering and saved sessions are unchanged. No live long-
output proof or new HLE score is claimed. A controlled drain/start and live cap
verification remain necessary before calling production fixed.

Nine prior diagnostic requests used official questions at `max_tokens=32768`,
temperature 1.0, top-p 1.0, thinking on, effort 100. Five reached the length limit
with no final answer content; four completed with content (19,260–25,990 output
tokens). They ran beside other traffic, included a repeated question, and were
not an isolated or representative scored sample. All are excluded from HLE scores.

**Correction to the previous report:** the disclosed **32,768-token** comparison
was explicitly requested. A settings difference does not make that run prohibited
or unreportable; it must be clearly labeled beside the official **44.0%**. The
probe fraction cannot establish a dataset accuracy ceiling. The earlier roughly
six-day projection used contended throughput at concurrency four, not the adapter's
default concurrency one, and cannot establish the duration of an isolated full run.
It is withdrawn as a scheduling requirement or blocker, not replaced by an invented
runtime. A full run must keep the requested output budget fixed and count every
capped response without dropping it.

For a scored run, pause other Spark admissions through the gateway, drain active
non-benchmark requests, confirm zero external engine activity, and record the
window. The client now aborts on **any observed external request**, rather than
waiting for several competing sessions. Polling alone is not proof of isolation;
retain admission and journal receipts. Rerun every affected question under the
same frozen settings. Resume between bounded windows if needed, restore admissions
exactly after each window, and verify a real pinned-model completion.

### HLE reference only

The [1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/README.md)
reports these scores for the model, not the inference engine:

| Benchmark | Official score (%) |
|---|---:|
| HLE w/o tools | 42.6 full; **44.0 text-only** |

The card lists temperature **1.0**, top-p **1.0**, **1M** context and at least
**256K** maximum output tokens. It does not state the evaluated sample count for
this row. There is no recipe run, so no percentage-point delta is available.

### HTTP adapter implementation (2026-11-14)

The previous **offline-launcher** limitation is addressed by
[`scripts/hle-http.py`](../scripts/hle-http.py). It is a **client-only** transport,
not a model launcher. It preserves the existing DeepInfer HLE implementation at
**`774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`**:

- Unmodified `eval/hle/bench.py` constructs every question/message and selects
  text-only records using its existing image predicate.
- Unmodified `eval/score.py`, `common/judge.py` and Pass@k utilities perform
  LLM grading and aggregation. Exact-match smoke scores are never substituted.
- The vendored subset is Apache-2.0 with its original license and per-file hashes
  in [`vendor/hle-evaluator/SOURCE.json`](../vendor/hle-evaluator/SOURCE.json).
- Streaming HTTP generation defaults to **one concurrent request**, one sample per
  question, temperature **1.0**, top-p **1.0**, thinking enabled, effort **100**,
  deterministic per-question seeds matching the original one-sample seed plan,
  and no tools. The existing messages are rendered by the server frontend instead
  of the offline checkpoint encoder. Final answer content is sent untruncated to
  the existing LLM judge; separately streamed reasoning is not graded.
- Full-set checkpoint/resume never resubmits completed samples. Incomplete streams,
  missing usage, unexpected tool calls and HTTP failures do not become successes.
  Scoring requires complete task coverage and the existing LLM judge; unparsed
  judge responses prevent publication. Length-limited outputs remain counted,
  unchanged, and must be disclosed as truncations.
- A required read-only load observer waits for zero external work and rejects
  a wave if any external request is observed during generation or at completion.
  Gateway admission pause and journal evidence are required in addition to polling.
  No serving, clock or session-management mutation is made by the adapter.
- **24 offline adapter tests pass**, including message identity, unchanged LLM scoring,
  real parquet fixture filtering, streaming, cancellation, output-cap checks and
  resume. These are fixture tests, **not a live HLE score or production transport
  qualification**.
- The staging CLI now reports `status: staged` with the verified counts and hashes
  above. Staging downloads and filters only; it performs no generation.

The dataset requirement is closed. The source-launcher fix is implemented but not
live-deployed. The originally requested 32,768-token run remains an authorized,
disclosed comparison, not an official-settings reproduction. No full isolated,
graded run has completed, and no score or delta is claimed.

The official card specifies **1M** context, temperature **1.0**, top-p **1.0** and
at least **256K** maximum output, but not the judge model or exact row sample count.
The production startup receipt confirms steering **alpha 0.75, 39 layers**. All four
configured **2,200 MHz** cap services are active; zero restarts or OOM kills were
observed. The judge model is **not frozen**, because no generation has started.
Freezing it first prevents choosing a grader after seeing answers.

### Final no-change verification

At **2026-11-14T20:03:31Z**, a real text completion through the proxy on the pinned
Spark model returned **HTTP200** with the expected content; it was not an HLE
sample. All four clock-cap services were active and sampled graphics clocks were
**2,171–2,190 MHz**, temperatures **68–70 °C**, idle GPU power **11.7–13.1 W**.
All four containers kept their images, start times and process identities; restart
counts and OOM-kill counts remained zero. No clock, serving or routing restoration
was necessary because no setting was changed.

The published performance tables and their capped-condition lines are unchanged.

### Source-fix validation (2026-11-14)

The deployed frontend help confirms that `--max-tokens` already exists. All four
clock-cap services remain active with `nvidia-smi -lgc 0,2200`; sampled graphics
clocks were 2,184–2,190 MHz. Containers retain their original start times, with
zero restarts and no OOM kills. A real pinned-model completion returned HTTP200
with the expected text. No admission pause was applied and no benchmark sample
was generated or regenerated in this source-fix update. The nine contended prior
diagnostic generations remain excluded. Live output-budget deployment and HLE
grading remain pending.

Validation: **155/155 recipe tests**, including **24 adapter tests**, pass; working
tree and reachable-history scrubs found **zero forbidden matches**.

### Resume checklist

1. Keep the authorized **32,768-token** budget for an unchanged-production run,
   or verify a controlled launcher upgrade before choosing **262,144** in a new run.
2. Freeze the judge, generation settings and complete official text-only set.
3. Record and pause other Spark admissions, drain active work, verify isolation,
   and run bounded checkpointed windows. Regenerate all affected/contended samples.
4. Restore prior admissions and sessions after each window; verify a real completion.
5. Score complete coverage with the unchanged evaluator; publish capped-response
   counts and setting differences with `recipe − 44.0` only once grading finishes.

[Adapter usage and safeguards](hle-http.md) ·
[Machine-readable provenance and run status](benchmarks/2026-11-14-standardized-quality.json)

</details>
