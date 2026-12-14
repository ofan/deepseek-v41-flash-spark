# Documentation guide

[Flash 1214 results](benchmarks.md) cover the December reference deployment and
DeepSeek’s published model scores. The public image and setup instructions are
for **Flash 1017**. Their vision assets are not interchangeable.

For first-time users:

1. [Overview, benchmarks and launch examples](../README.md).
2. [Hardware, host and fabric preparation](setup-spark.md).
3. [Build from included source and prepare model assets](build.md).
4. [GLP-39 steering, ON by default (explicit opt-out)](steering.md).
5. [Benchmarks, method, latency caveats and public timing receipts](benchmarks.md).
6. [November public image and qualification status](completion-report.md).

`vendor/` and `patches/` are the source inputs used by the recipe. `sources.lock.json`
is the asset/source pin set. No external engine checkout is required.

The dated layer-audit, transfer, remediation and publication JSON/Markdown records
are **historical release evidence, not setup instructions**. Their earlier private/
held states describe those dates, not the current public artifact. Read current
`completion-report.md`, `public-release.json` and the anonymous readback receipt for
current access. The protected predecessor is not downloadable through this recipe.
Four-rank GPU qualification of the sanitized public image is still pending.
