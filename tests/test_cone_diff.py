"""Synthetic differential receipts and host-only chronological read checks."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cone_diff as diff


def fixture(n=16387, glp="off", family="text"):
    parts = list(diff.chunks(n, family == "vision"))
    cut = diff.cut(dict(family=family, input_tokens=n))
    hashes = []
    for (start, m, layer, name, r), size in diff.inventory(parts, glp):
        digest = diff.sha(f"{start} {layer} {name}".encode())
        hashes.append(
            f"cone-diff-v1 rank={r} start={start} rows={m} layer={layer} tensor={name} bytes={size} sha256={digest}"
        )
    legs = []
    for i, mode in enumerate(("exact", "cone", "exact")):
        first = cut if mode == "cone" else 0
        trace = [
            f"cone-arm-v1 rank={r} glp={glp} image={int(family == 'vision')}"
            for r in range(4)
        ]
        trace.extend(
            f"native-cone rank={r} start={s} rows={m} prefix={int(s < first)} reset={int(0 < first == s)} sample={int(s == parts[-1][0])} native=1"
            for r in range(4)
            for s, m in parts
        )
        legs.append(
            dict(
                mode=mode,
                glp=glp,
                family=family,
                input_tokens=n,
                status="complete",
                cached_tokens=0,
                completion_tokens=12,
                output_sha256="e" * 64,
                finish="stop",
                invocation_ids=[f"{i}-{r}" for r in range(4)],
                trace=trace + hashes,
                **{k: diff.sha(k.encode()) for k in diff.BIND},
            )
        )
    return legs


class DifferentialTests(unittest.TestCase):
    def test_active_boundaries(self):
        for n, glp, family, cut, owner in [
            (10733, "0.75", "vision", 8192, 3),
            (10735, "off", "text", 8192, 3),
            (16387, "off", "text", 8192, 0),
            (18926, "off", "text", 8192, 3),
            (18927, "0.75", "text", 16384, 3),
            (65536, "0.75", "text", 57344, 3),
        ]:
            with self.subTest(n=n):
                legs = fixture(n, glp, family)
                result = diff.evaluate(legs)
                self.assertEqual(result["status"], "matched_observations")
                self.assertEqual(result["cut"], cut)
                lines = legs[0]["trace"]
                self.assertEqual(sum("tensor=ring " in x for x in lines), 160)
                self.assertEqual(
                    sum("tensor=logits bytes=129280 " in x for x in lines), 4
                )
                self.assertEqual(
                    sum("tensor=hidden " in x and f"rank={owner} " in x for x in lines),
                    20,
                )
        with self.assertRaisesRegex(ValueError, "inactive"):
            diff.evaluate(fixture(10734))

    def test_localize_first_and_check_reference_first(self):
        legs = fixture()

        def change(i, name):
            trace = legs[i]["trace"]
            j = next(
                j
                for j, line in enumerate(trace)
                if "rank=2 " in line and f"tensor={name} " in line
            )
            trace[j] = trace[j][:-64] + "d" * 64

        change(1, "logits")
        change(1, "experts")
        result = diff.evaluate(legs)
        self.assertEqual(result["status"], "divergence")
        self.assertEqual(
            result["first"],
            dict(start=16384, rows=2, layer=20, tensor="experts", rank=2),
        )
        change(2, "weights")
        self.assertEqual(diff.evaluate(legs)["status"], "unstable_exact")
        legs = fixture()
        legs[1]["output_sha256"] = "0" * 64
        self.assertEqual(diff.evaluate(legs)["first"], {"tensor": "completion"})

    def test_reject_receipt_corruption(self):
        for bad in (
            "missing",
            "duplicate",
            "arm",
            "leg",
            "invocation",
            "rank",
            "dispatch",
            "size",
            "cached",
            "prompt",
            "partial",
            "build",
            "replica",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                legs = fixture()
                leg = legs[1]
                lines = leg["trace"]
                if bad == "missing":
                    lines.pop()
                if bad == "duplicate":
                    lines.append(lines[-1])
                if bad == "arm":
                    lines[0] = lines[0].replace("off", "0.75")
                if bad == "leg":
                    leg["mode"] = "exact"
                if bad == "invocation":
                    leg["invocation_ids"] = legs[0]["invocation_ids"]
                if bad == "rank":
                    lines[-1] = lines[-1].replace("rank=3", "rank=2")
                if bad == "dispatch":
                    lines[5] = lines[5].replace("reset=1", "reset=0")
                if bad == "size":
                    lines[-1] = lines[-1].replace("bytes=129280", "bytes=8")
                if bad == "cached":
                    leg["cached_tokens"] = 1
                if bad == "prompt":
                    leg["request_sha256"] = "0" * 64
                if bad == "partial":
                    leg["finish"] = "length"
                if bad == "build":
                    leg["build_sha256"] = "0" * 64
                if bad == "replica":
                    for x in legs:
                        j = next(
                            i for i, s in enumerate(x["trace"]) if "tensor=pool " in s
                        )
                        x["trace"][j] = x["trace"][j][:-64] + "0" * 64
                diff.evaluate(legs)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / str(i) for i in range(3)]
            legs = fixture()
            for want in (0, 1, 2):
                if want == 1:
                    legs[1]["finish"] = "tool_calls"
                if want == 2:
                    legs[2]["trace"].append("PRIVATE")
                for f, data in zip(files, legs):
                    f.write_text(json.dumps(data))
                p = subprocess.run(
                    [sys.executable, "-B", diff.__file__, *files],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, want, p.stderr)
                self.assertNotIn("PRIVATE", p.stdout + p.stderr)

    def test_actual_ring_copy_host_double(self):
        # Compile the real C++ Diff::ring with a CPU memcpy and a byte-checking
        # digest sink. This checks pointer math and record layout, not CUDA or SHA.
        engine = ROOT / "vendor/wave5/ds41f-4xgx10-switchless/engine"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for folder in ("attn", "common", "dspark"):
                (path / folder).mkdir()
            (path / "attn/attn.h").write_text(
                "namespace attn { constexpr int kRing=256; }"
            )
            (path / "common/check.h").write_text("""
#include <cassert>
#include <cstdint>
#include <cstring>
using cudaStream_t = int;
constexpr int cudaMemcpyDeviceToHost = 0;
#define CUDA_CHECK(x) do { assert((x) == 0); } while (0)
int cudaMemcpyAsync(void* d,const void* s,size_t n,int,int){ std::memcpy(d,s,n); return 0; }
int cudaStreamSynchronize(int){ return 0; }
""")
            (path / "dspark/dspark.h").write_text("""
int next_pos;
namespace dspark {
void dsdo_sha256(const void* data,size_t n,uint8_t* hash){
    assert(n==128*16);
    for(size_t i=0;i<n;i++) assert(((const uint8_t*)data)[i]==uint8_t(next_pos-128+i/16));
    std::memset(hash,0x5a,32);
}}
""")
            (path / "ring.cpp").write_text("""
#include "model/cone_diff.h"
int main(){
    uint8_t ring[256*16];
    for(size_t i=0;i<sizeof(ring);i++) ring[i]=i/16;
    for(next_pos=8193;next_pos<=8192+256;next_pos++)
        model::cone::Diff{2,8192,next_pos-8192,0}.ring("ring_sc",39,ring,16);
}
""")
            exe = path / "test"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-Wall",
                    "-Werror",
                    "-I",
                    path,
                    "-I",
                    engine,
                    path / "ring.cpp",
                    "-o",
                    exe,
                ],
                check=True,
            )
            records = subprocess.run(
                [exe], check=True, capture_output=True, text=True
            ).stderr.splitlines()
            self.assertEqual(len(records), 256)
            self.assertTrue(
                all(
                    diff.RECORD.fullmatch(line) and line.endswith("5a" * 32)
                    for line in records
                )
            )
