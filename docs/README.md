# Flash Spark — DeepSeek V4.1 Flash on four DGX Sparks

| Start here | What you’ll find |
|---|---|
| [Engine performance](benchmarks.md) | Prefill, streaming output, end-to-end latency and temperatures under load. |
| [Connect the four Sparks](setup-spark.md) | Hardware, the switchless ring, model preparation and cooling. |
| [Pull and run](setup-spark.md#pull-and-run-on-a-prepared-ring) | Two commands once the four hosts and 1214 assets are ready. |
| [GLP-39 steering](steering.md) | Switch between the default *uncensored* preset and stock behavior without changing weights. |
| [Use native vision](../README.md#7-send-an-image-and-read-the-answer--rank-0-only) | Send a test image to rank 0 and check the reply. |
| [Build from source](build.md) | Rebuild the engine and prepare your own runtime. |

The setup guide targets **Flash 1214** with a matching local vision pack. The
[1214 startup timings](benchmarks.md#flash-1214-startup) and the earlier 1017
throughput tests came from reference deployments, not the public image.

## Source and release records

`vendor/` and `patches/` are the source inputs used by the recipe. `sources.lock.json`
is the asset/source pin set. No external engine checkout is required.

The dated layer-audit, transfer, remediation and publication JSON/Markdown records
are **historical release evidence, not setup instructions**. Their earlier private/
held states describe those dates, not the current public artifact. Read current
`completion-report.md`, `public-release.json` and the anonymous readback receipt for
current access. The protected predecessor is not downloadable through this recipe.
Four-rank GPU qualification of the sanitized public image is still pending.
