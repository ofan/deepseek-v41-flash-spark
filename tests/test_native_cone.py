"""Host policy, private pool migration and synthetic cone-receipt regressions."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import test_native_replay as legacy

import native_cone_gate as gate
import prepare_cone_pool as prep

fp = gate.fingerprint
ENGINE = legacy.ROOT / "vendor/wave5/ds41f-4xgx10-switchless/engine"


class ConeTests(unittest.TestCase):
    def test_engine_policy_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "check"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-Wall",
                    "-Werror",
                    "-O2",
                    "-I",
                    ENGINE,
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    exe,
                ],
                check=True,
                input=r"""
#include "server/snapshot_policy.h"
#include "model/decoder_cone.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
using namespace model::cone;
int main() {
  for (int n = 9; n <= 1048576; ++n) {
    int pe = srv::prompt_checkpoint(n, 0, false, false);
    for (int end : {n, pe < 0 ? n : pe}) {
      int cut = start(end);
      assert(cut >= 0 && cut % 8192 == 0 && cut < end);
      assert(!cut || end - cut >= 2541);
      assert(end - cut < 8192 + 2541);
      assert(snapshot_ok(cut, end));
      if (cut) {
        assert(!snapshot_ok(cut, cut + 2540));
        assert(snapshot_ok(cut, cut + 2541));
      }
    }
    if (n <= 25000 || n % 8192 < 4 || n % 8192 == 2541)
      std::printf("%d %d %d\n", n, start(n), start(pe < 0 ? n : pe));
  }
}
""",
                text=True,
            )
            for line in subprocess.check_output([exe], text=True).splitlines():
                n, image, text = map(int, line.split())
                for f, cut in [("vision", image), ("probe", text)]:
                    self.assertEqual(
                        gate.cut({"family": f, "input_tokens": n}), cut, (f, n)
                    )

    def test_causal_counterexample(self):
        # Independent integer model: a global encoder-derived prefix, plus a
        # 128-wide local window per layer. Both global and local paths matter.
        n = 8192 + 2541
        global_pool = [i * (i + 1) // 2 for i in range(n)]

        def run(start):
            x = list(range(start + 1, n + 1))
            rings = []
            for _ in range(20):
                rings.append(x[-128:])
                total = 0
                y = []
                for i, v in enumerate(x):
                    total += v
                    if i >= 128:
                        total -= x[i - 128]
                    y.append(total + global_pool[start + i])
                x = y
            return x[-1], rings

        full = run(0)
        for width in (2541, 2542, 8192):
            self.assertEqual(run(n - width), full)
        for width in (128, 2540):
            short = run(n - width)
            self.assertNotEqual(short[0], full[0])
            self.assertNotEqual(short[1], full[1])

    def test_budget_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "v2"
            keys = []
            requests = []
            tasks = []
            for i, (enabled, limit) in enumerate(
                [(True, 2048), (True, 4096), (False, 12)]
            ):
                body = {
                    "max_tokens": limit,
                    "thinking": {"type": "enabled" if enabled else "disabled"},
                    "chat_template_kwargs": {"enable_thinking": enabled},
                    "messages": [{"z": 1, "a": 0}],
                }
                requests.append({"id": str(i), "request": body})
                keys.append({"id": str(i), "answer": "X"})
                tasks.append(
                    {
                        "id": str(i),
                        "thinking": "on" if enabled else "off",
                        "input_tokens": 5000,
                        "max_tokens": limit,
                        "request_sha256": fp(body),
                        "prompt_sha256": fp(i),
                    }
                )

            def freeze():
                assets = {}
                for k, rows in [("keys.jsonl", keys), ("requests.jsonl", requests)]:
                    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
                    (root / k).write_bytes(raw)
                    assets[k] = prep.sha(raw)
                lock = prep.LOCK
                raw = json.dumps(
                    {
                        "model": lock["model_revision"],
                        "tokenizer": lock["metadata_sha256"]["tokenizer.json"],
                        "shards": lock["shard_hashes_sha256"],
                        "glp_arms": ["off", "0.75:1-39"],
                        "sampling": "greedy",
                        "assets": assets,
                        "tasks": tasks,
                    }
                ).encode()
                (root / "pool.json").write_bytes(raw)
                return prep.sha(raw)

            digest = freeze()
            with self.assertRaises(ValueError):
                prep.derive(root, fp("other"), out)
            stats = prep.derive(root, digest, out)
            self.assertEqual(stats["raised"], 2)
            with self.assertRaises(FileExistsError):
                prep.derive(root, digest, out)
            self.assertEqual(
                (root / "keys.jsonl").read_bytes(), (out / "keys.jsonl").read_bytes()
            )
            self.assertEqual(digest, prep.sha((root / "pool.json").read_bytes()))
            revised = prep.parse((out / "pool.json").read_bytes())
            for i, line in enumerate(
                (out / "requests.jsonl").read_bytes().splitlines()
            ):
                body = prep.parse(line)["request"]
                t = revised["tasks"][i]
                self.assertEqual(t["max_tokens"], [16384, 16384, 12][i])
                self.assertEqual(fp(body), t["request_sha256"])
                self.assertEqual(t["prompt_sha256"], fp(i))
                self.assertEqual(list(body["messages"][0]), ["z", "a"])
            (root / "keys.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "asset digest"):
                prep.derive(root, digest, root / "bad")
            tasks[0]["input_tokens"] = 1048576 - 16383
            with self.assertRaisesRegex(ValueError, "context budget"):
                prep.derive(root, freeze(), root / "bad")
            tasks[0]["input_tokens"] = 5000
            for field in ["max_completion_tokens", "thinking_budget"]:
                body = requests[0]["request"]
                body[field] = 10
                tasks[0]["request_sha256"] = fp(body)
                with self.assertRaisesRegex(ValueError, "limit"):
                    prep.derive(root, freeze(), root / "bad")
                del body[field]

    def fixture(self, count=149):
        plan, *legs = legacy.fixture(count=count)
        for t in plan["tasks"]:
            t["request_sha256"] = fp(["request", t["id"]])
            if t["thinking"] == "on":
                t["max_tokens"] = 16384
        raw = json.dumps(
            dict(
                plan,
                trial=prep.TRIAL,
                parent_pool_sha256=fp("parent"),
                thinking_max_tokens=16384,
            )
        ).encode()
        plan["pool_sha256"] = prep.sha(raw)
        profile = dict(
            gate.NATIVE,
            glp="off",
            trial=prep.TRIAL,
            rank_args=[
                "--mode",
                "serve",
                "--max-ctx",
                "1048576",
                "--no-spec",
                "--no-graphs",
                "--disk-gib",
                "0",
                "--keep-gib",
                "0",
                "--prefill-rows",
                "8192",
                "--small-rows",
                "8",
            ],
            front_args=["--thinking-reserve", "0", "--max-tokens", "262144"],
        )
        plan["config_sha256"] = fp(profile)
        for i, leg in enumerate(legs):
            leg.update(
                mode="cone" if i == 1 else "exact",
                plan_sha256=fp(plan),
                config_sha256=fp(profile),
                profile=dict(profile, exact=i != 1),
            )
            for r, t in zip(leg["rows"], plan["tasks"], strict=True):
                lines = []
                for line in r["trace"]:
                    f = dict(kv.split("=") for kv in line.split()[1:])
                    s = int(f["start"])
                    active = i == 1 and t["input_tokens"] == 65536
                    lines.append(
                        f"native-cone rank={f['rank']} start={s} rows={f['rows']} prefix={int(active and s < 57344)} "
                        f"reset={int(active and s == 57344)} sample={f['sample']} native=1"
                    )
                r.update(
                    task_sha256=fp(t), request_sha256=t["request_sha256"], trace=lines
                )
        return plan, raw, *legs

    def test_dispatch_rejects_late_or_repeated_reset(self):
        t = {"id": "x", "family": "probe", "input_tokens": 16387}
        lines = [
            f"native-cone rank={rank} start={start} rows={n} prefix={pre} reset={reset} sample={sample} native=1"
            for rank in range(4)
            for start, n, pre, reset, sample in [
                (0, 8192, 1, 0, 0),
                (8192, 8192, 0, 1, 0),
                (16384, 2, 0, 0, 1),
            ]
        ]
        gate.check_trace(lines, t, True)
        for j in (0, 1, 2):
            bad = lines.copy()
            bad[j] = (
                bad[j]
                .replace("reset=1", "reset=X")
                .replace("reset=0", "reset=1")
                .replace("reset=X", "reset=0")
            )
            with self.assertRaises(ValueError):
                gate.check_trace(bad, t, True)

    def test_full_forward_passes_cannot_inflate_active_evidence(self):
        small = gate.evaluate(*self.fixture())
        self.assertTrue(small["regression_passed"])
        self.assertFalse(small["active_retention_passed"])
        self.assertFalse(small["gate_passed"])
        enough = gate.evaluate(*self.fixture(count=745))
        self.assertEqual(enough["cut_active_only"]["original_correct"], 149)
        self.assertTrue(enough["gate_passed"])

    def test_gate_rejects_incomplete_or_unmatched_evidence(self):
        plan, raw, a, b, c = self.fixture()
        result = gate.evaluate(plan, raw, a, b, c)
        self.assertTrue(result["regression_passed"])
        self.assertEqual(result["cut_active_only"]["tasks"], 30)
        for patch in [
            {"finish": "length"},
            {"status": "incomplete"},
            {"cached_tokens": 1},
            {"request_sha256": fp("bad")},
            {"completion_tokens": 16385},
            {"trace": []},
            {"logprobs": [float("nan")]},
        ]:
            before = b["rows"][0]
            b["rows"][0] = dict(before, **patch)
            with self.assertRaises(ValueError):
                gate.evaluate(plan, raw, a, b, c)
            b["rows"][0] = before
        with self.assertRaises(ValueError):
            gate.evaluate(plan, raw + b" ", a, b, c)
        b["rows"][0]["output_sha256"] = fp("different reasoning")
        b["rows"][1]["logprobs"] = [-1.0]
        b["rows"][10]["passed"] = False
        result = gate.evaluate(plan, raw, a, b, c)
        self.assertFalse(result["regression_passed"])
        self.assertEqual(result["changed_outputs"], ["0"])
        self.assertEqual(result["probe_logprob_changes"], ["1"])
        self.assertEqual(result["functional_failures"], ["10"])
        c["rows"][0]["finish"] = "length"
        with self.assertRaises(ValueError):
            gate.evaluate(plan, raw, a, b, c)


if __name__ == "__main__":
    unittest.main()
