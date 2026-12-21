# ![Flash Spark — DeepSeek V4.1 Flash 1214 on four DGX Sparks, 1M context. Flash 1017 reference: 10,042 tokens/s for 32K prefill, 73.2 for one code stream and 320.5 total for 16.](docs/assets/flash-spark.svg)

**Flash Spark** is a custom inference engine built specifically for **[DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)** on four DGX Sparks.

## Engine performance

**Flash 1214 startup:** Each worker loaded **72.38 GiB** of weights and was [ready in 20–21 seconds](docs/benchmarks.md#flash-1214-startup).

**Prefill and output** · 4 × GB10 · GLP-39 · 1017 reference runs

- **10,042 tokens/s prefill.** A fresh 32K prompt took **3.26 seconds**. At 1M tokens, time to first token was **about 122 seconds** (8,598 tokens/s).
- **73.2 tokens/s output** for one code stream, **320.5 tokens/s** across 16. A predictable counting task reached **170.8 tokens/s** on one stream.

| Output (tokens/s) | 1 stream | 4 streams | 8 streams | 16 streams |
|---|---:|---:|---:|---:|
| Prose | **72.3** | 107.2 | 156.1 | **236.4** |
| Code | **73.2** | 161.5 | 261.5 | **320.5** |

From 1 to 16 streams, aggregate output rose **4.4× for code** and **3.3× for prose**.
These rates exclude the wait for the first token.
[See time to first token and end-to-end rates](docs/benchmarks.md#fresh-decode-battery-2026-11-13).

## One local API for text and images

Connect your chat or coding client to one OpenAI-compatible endpoint with
**1,048,576 tokens of context** and **16 request slots**.

- **[GLP-39 steering](docs/steering.md)** is on by default. The *uncensored* preset aims to reduce refusals without changing the weights. Choose `--steering off` for stock behavior.
- **[Native vision](docs/setup-spark.md#vision-and-session-notes)** lets you ask about screenshots and diagrams in the same conversation. Rank 0 loaded the 1214 vision encoder [in 6.6 seconds](docs/benchmarks.md#flash-1214-startup).

## Four Sparks, no network switch

**4 × NVIDIA DGX Spark / GB10**, 128 GB each. Connect them in a
**0 → 1 → 2 → 3 → 0** ring. The engine splits each request across all four GPUs.
Each Spark exchanges results with its two neighbors over RoCE. Rank 0 serves the
API and encodes images.

- **CPU:** No CPU quota. The engine pins a communication thread to a core so the GPUs don’t wait for it to wake up between transfers.
- **GPU:** The November benchmarks used a **2,200 MHz** graphics clock ceiling to manage power and heat during long prompts. The launcher leaves your clocks alone.
- **Under load:** A separate long-context run recorded **81 °C median, 86 °C peak** across four GPUs. [Setup, cooling and measurements](docs/setup-spark.md#cpu-gpu-and-cooling)

## Install, pull, run

Use an idle ring on a trusted network. Port **8888** has no authentication or TLS.

1. **[Install once](docs/setup-spark.md#prerequisites).** Set up Docker and the ring, then prepare the Flash 1214 weights and matching vision pack (steps 1–5).
2. **Pull the image** on each Spark: `cd /srv/pico/recipe && ./scripts/spark.py pull`. Confirm `Selected Flash 1214`, matching profile hashes and `pull verified` on all four.
3. **Run** `./scripts/spark.py run` in all four terminals within 120 seconds. After **all four** ring tests pass, type `run` in each terminal to start serving.

On rank 0, [test text and image requests](#5-wait-for-readiness--rank-0-only).
Connect your client to `http://<rank-0-host>:8888/v1` with model `deepseek-v4.1-flash`.

The [public image with 1214 assets](docs/build.md#how-the-1214-install-works) differs from the reference build. Four-rank GPU qualification is pending.

[Setup guide](docs/setup-spark.md) · [Troubleshooting](docs/setup-spark.md#troubleshooting) · [Build from source](docs/build.md)

For an off-serving x86-64 build on dev, see the [ARM64 source-build recipe](docs/build.md#build-both-arm64-binaries-on-dev). No Sparks or model weights are needed.

<details>
<summary>Manual Docker commands, text and image checks, and shutdown</summary>

If you used `spark.py run`, skip to **step 5**. For a manual install, use Bash
and stop at the first failed check. Do not expose port 8888 to the internet.

### 1. Prepare the hosts and direct cables

Follow [setup steps 1–3](docs/setup-spark.md#1-check-the-installed-operating-system-and-tools--every-spark)
after checking the [prerequisites](docs/setup-spark.md#prerequisites).

**Verify:** all four Sparks report `aarch64`, the selected links show `ACTIVE` /
`LINK_UP`, and the large-packet tests show zero loss.

### 2. Prepare and copy the text and vision weights

The public image includes the GLP-39 vector and a legacy vision pack. **It does not contain the text rank files**,
Engram shards or tokenizer. Use [setup steps 4–5](docs/setup-spark.md#4-build-converters-and-prepare-verified-model-files--build-host-only)
to convert the pinned 1214 checkpoint and copy each rank’s files, including the 1214 vision pack on rank 0.

**Verify:** every checksum in the step 5 copy log ends in `OK`.

### 3. Pull the exact image and test the ring

Use the [pull and ring checks in steps 6–7](docs/setup-spark.md#6-pull-and-verify-the-runtime--every-spark).
The helper runs `docker pull` with this exact ARM64 image:

`ghcr.io/ofan/deepseek-v41-flash-spark-public:2026.11.11-native-vision-sanitized-candidate-r4@sha256:bc042a4b33f56d8cbfcfac6f642f3ecf1f59c42ee7a9c26fed81fdfbae3bc979`

**Verify:** every rank must report `rank N: passed;` and exit zero.

### 4. Start all four ranks

Launch on each Spark **within 120 seconds** of the others. For an upgrade,
[save a rollback](docs/setup-spark.md#save-a-rollback-before-an-upgrade) first.
[GLP-39](docs/steering.md) is **ON by default, alpha 0.75, layers 1–39** in this
recipe. Pass the flag explicitly because the immutable image predates that default.
To opt out, use `--steering off` on every rank.

```bash
set -euo pipefail
IMAGE=$(cat /srv/pico/image.ref)
RANK=$(cat /srv/pico/rank)
case "$RANK" in 0|1|2|3) ;; *) echo 'STOP: invalid rank' >&2; exit 1;; esac
test -s /srv/pico/model-1214/SHA256SUMS
test -s /srv/pico/profile-1214.json
VISION=()
if [ "$RANK" = 0 ]; then
  VISION=(--mount type=bind,src=/srv/pico/model-1214/vision.safetensors,dst=/opt/package/vision/vision.safetensors,readonly)
fi
if docker container inspect pico >/dev/null 2>&1; then
  echo 'STOP: container pico already exists; use the stop/rollback instructions' >&2
  exit 1
fi
docker run -d --name pico --network host --gpus all \
  --device /dev/infiniband --ulimit memlock=-1:-1 --cap-add IPC_LOCK \
  --mount type=bind,src=/srv/pico/model-1214,dst=/opt/package/model,readonly \
  --mount type=bind,src=/srv/pico/profile-1214.json,dst=/opt/package/profile.json,readonly \
  "${VISION[@]}" \
  --mount type=bind,src=/srv/pico/fleet.conf,dst=/etc/pico/fleet.conf,readonly \
  --mount type=bind,src=/srv/pico/spill,dst=/var/lib/pico \
  --tmpfs /run/pico:rw,nosuid,nodev,size=64m \
  "$IMAGE" --rank "$RANK" --fleet /etc/pico/fleet.conf --steering glp39
```

**Verify** on each node: the following must print `true 0 false`, and the logs
must show no fatal errors. Check a real response next.

```bash
docker inspect pico --format '{{.State.Running}} {{.RestartCount}} {{.State.OOMKilled}}'
docker logs --tail 30 pico
```

### 5. Wait for readiness — rank 0 only

```bash
set -euo pipefail
timeout 1800 bash -c 'until curl -fsS http://127.0.0.1:8888/health | grep -qx ok; do sleep 5; done'
curl --fail-with-body http://127.0.0.1:8888/health
curl --fail-with-body http://127.0.0.1:8888/v1/models > /srv/pico/models.json
python3 - <<'MODELS'
import json
from pathlib import Path
models = json.loads(Path('/srv/pico/models.json').read_text())['data']
model = next(m for m in models if m['id'] == 'deepseek-v4.1-flash')
assert model['max_model_len'] == 1048576
print('PASS: deepseek-v4.1-flash, context 1048576')
MODELS
```

**Verify:** health prints `ok` and the model check prints `PASS`. If the wait
times out, inspect the logs on all four nodes before continuing.

### 6. Send a text request and read the answer — rank 0 only

```bash
set -euo pipefail
curl --fail-with-body --max-time 180 http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello."}],"max_tokens":32}' \
  > /srv/pico/text-response.json
python3 - <<'ANSWER'
import json
from pathlib import Path
result = json.loads(Path('/srv/pico/text-response.json').read_text())
assert not result.get('error'), result.get('error')
message = result['choices'][0]['message']
text = message.get('content') or message.get('reasoning_content')
assert text, 'No text returned; inspect response and logs'
print(text)
print('PASS: text response received')
ANSWER
```

**Verify:** the answer prints, followed by `PASS: text response received`.

### 7. Send an image and read the answer — rank 0 only

Create a red square with Python and ask the model to describe it.

```bash
python3 - <<'PNG'
import struct, zlib
from pathlib import Path
def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
w = h = 64
pixels = (b'\0' + bytes((255, 0, 0)) * w) * h
image = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
image += chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
Path('/srv/pico/example.png').write_bytes(image)
print('PASS: wrote /srv/pico/example.png (64 by 64 red image)')
PNG
python3 - <<'IMAGE'
import base64, json
from pathlib import Path
url = 'data:image/png;base64,' + base64.b64encode(Path('/srv/pico/example.png').read_bytes()).decode()
request = {'model':'deepseek-v4.1-flash','messages':[{'role':'user','content':[
    {'type':'text','text':'Describe this image.'},
    {'type':'image_url','image_url':{'url':url}}]}],'max_tokens':512}
Path('/srv/pico/image-request.json').write_text(json.dumps(request))
print('PASS: wrote image request')
IMAGE
curl --fail-with-body --max-time 300 http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/srv/pico/image-request.json \
  > /srv/pico/image-response.json
python3 - <<'VISION'
import json
from pathlib import Path
result = json.loads(Path('/srv/pico/image-response.json').read_text())
assert not result.get('error'), result.get('error')
answer = result['choices'][0]['message'].get('content') or ''
assert answer, 'No final image answer; inspect response/finish reason before continuing'
print(answer)
assert 'red' in answer.lower(), 'Expected a description of the red image; inspect answer'
print('PASS: image answer mentions red')
VISION
```

**Verify:** the answer describes the red image and the final check prints `PASS`.

### 8. Stop, resume and roll back — all four nodes

Drain active requests first, then run on **all four** Sparks:

```bash
docker stop --time 120 pico
docker inspect pico --format '{{.State.Running}}'
```

**Verify:** each node prints `false`. Preserve `/srv/pico/spill` for saved sessions.
To resume, run `docker start pico` on all four and repeat steps 5–7.

Before upgrading, [save the old container](docs/setup-spark.md#save-a-rollback-before-an-upgrade)
as `pico-rollback` and its image ID in `/srv/pico/rollback-image-id.txt` on each
Spark. A fresh installation has no previous serving version to restore.

[Troubleshooting](docs/setup-spark.md#troubleshooting) · [Output limits](docs/setup-spark.md#output-budget-source-launcher-fix)

</details>

<details>
<summary>Full timings, latency and serving checks</summary>

These measurements come from the 1017 reference deployment, not the public image or 1214.

## Measured performance

Four GB10s, TP4, **2,200 MHz configured graphics-clock cap on every GPU**.
The GPUs report power limit **N/A**; no wattage cap is inferred. Fresh decode runs
on **2026-11-13**, steering GLP-39 alpha0.75, 256 output tokens per request:

**Benchmarks measured with every GPU capped at 2,200 MHz (graphics clock).**

| Concurrent streams | Prose decode tok/s | Code decode tok/s |
|---:|---:|---:|
| 1 | 72.297 | 73.187 |
| 4 | 107.232 | 161.501 |
| 8 | 156.079 | 261.548 |
| 16 | 236.405 | 320.541 |

Multi-stream numbers are **aggregate**, not per-user. These are one bounded wave
per cell, copies of the existing built-in prompt, on a shared live server. Decode
excludes first-token latency. In particular, prose at eight streams had **21.9–23.6 s
to first token** and only **58.594 tok/s end to end**. Do not read the decode table
as a latency guarantee or sustained-capacity result. All **58/58 requests succeeded**.
[Method, every request timing, end-to-end rates and GPU-cap receipt](docs/benchmarks.md#fresh-decode-battery-2026-11-13).

| Text prefill context | tok/s |
|---|---:|
| 32K | 8,951 |
| 131K | 9,259 |
| Near 500K | 9,076 |
| Near 1M | 8,598 |

Prefill numbers are retained from the accepted production re-trial, not remeasured
here. Evidence: homeinfra `cf6e8b67c`,
`docs/operations/evidence/pico-image-support-20261111/retrial-spark-only/REPORT.md`.
[Full benchmark provenance and limitations](docs/benchmarks.md).

- **Vision check:** the model answers questions about images, **88 of 88 correct**
  with steering off and **88 of 88** with GLP-39 on. Six known-answer images were
  tested across streaming, non-streaming, repeat and concurrency combinations;
  this is not 88 different images.
- **Stock fidelity:** with steering off, output matches the stock-model control
  token for token: **9 of 9 prompts bit-identical**, including a 1M-token needle;
  alpha-zero controls also passed 9/9. This matters because the patches do not
  change stock behavior on those tested prompts; it is not proof for every prompt.

Both checks come from the same accepted production re-trial evidence above.

## Quality

**Serving acceptance check:** 14/14 local checks passed with GLP-39 enabled.
These are not a Humanity’s Last Exam (HLE) score.

**HLE without tools: Not measured.** The 2,158 text-only questions were staged,
but only diagnostics ran with a disclosed 32,768-token limit. The source launcher’s 262,144-token default was
not a deployed production change. No recipe quality score or point delta is claimed.
[HLE method and limits](docs/benchmarks.md#standardized-quality-comparison--dataset-staged)

</details>

Unofficial project · Based on [Pico](https://github.com/Picom-code/pico-dgx-ds4) · [MIT license](LICENSE) · [Credits and notices](NOTICE)
