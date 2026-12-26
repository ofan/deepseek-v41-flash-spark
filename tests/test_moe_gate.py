"""Synthetic receipts exercise the offline gate, not model quality."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import moe_gate as gate


def trace(chunks, arm):
    return [
        f"moe-trial rank={r} rows={m} layer={l} path="
        + (arm if m > 2520 and (arm == "E1" or l == 19) else "base")
        for r in range(4)
        for m in chunks
        for l in range(20)
    ]


class GateTest(unittest.TestCase):
    def setUp(self):
        lock = gate.LOCK
        self.plan = []
        self.ref = []
        self.cand = []
        for i, (f, chunks) in enumerate(
            zip(
                sorted(gate.FAMILIES) + ["tools", "code"],
                [[2521], [4096], [16384], [8192] * 8, [4096, 256], [4096], [2520]],
            )
        ):
            task = {
                "id": str(i),
                "family": f,
                "split": "heldout",
                "glp": "off",
                "model": lock["model_revision"],
                "tokenizer": lock["metadata_sha256"]["tokenizer.json"],
                "shards": lock["shard_hashes_sha256"],
                "sampling": "greedy",
                "thinking": "off",
                "max_tokens": 512,
                "input_tokens": sum(chunks),
                "prompt_sha256": f"{i:064x}",
                "dataset_sha256": "d" * 64,
                "grader_sha256": "e" * 64,
            }
            self.plan.append(task)
            a = dict(
                task,
                build_sha256="b" * 64,
                config_sha256="a" * 64,
                mode="official",
                passed=i != 5,
                cached_tokens=0,
                status="complete",
                output_sha256="c" * 64,
            )
            self.ref.append(a)
            self.cand.append(
                dict(
                    a,
                    build_sha256="9" * 64,
                    mode="Q1",
                    config_sha256="f" * 64,
                    passed=i != 1,
                    mask=1 << 19,
                    trace=trace(chunks, "Q1"),
                    output_sha256="1" * 64,
                )
            )

    def q1(self):
        return gate.evaluate(self.plan, self.ref, self.cand[::-1], "Q1", 1 << 19)

    def test_hidden_loss_and_excluded_control(self):
        r = self.q1()["long_only"]
        self.assertEqual(
            (
                r["tasks"],
                r["original_correct"],
                r["candidate_correct"],
                r["lost"],
                r["recovered"],
                r["retention"],
            ),
            (6, 5, 5, 1, 1, 0.8),
        )

    def test_missing_duplicate_mismatch(self):
        for bad in (self.cand[:-1], self.cand + self.cand[:1]):
            self.assertRaises(
                ValueError, gate.evaluate, self.plan, self.ref, bad, "Q1", 1 << 19
            )
        for k, v in {
            "cached_tokens": 1,
            "status": "truncated",
            "thinking": "on",
            "max_tokens": 1,
            "glp": "0.75:1-39",
            "prompt_sha256": "a" * 64,
            "passed": None,
            "tokenizer": "stale",
            "config_sha256": "1" * 64,
            "mode": "other",
            "mask": 1,
        }.items():
            with self.subTest(k=k):
                self.assertRaises(
                    ValueError,
                    gate.evaluate,
                    self.plan,
                    self.ref,
                    [dict(self.cand[0], **{k: v})] + self.cand[1:],
                    "Q1",
                    1 << 19,
                )

    def test_trace_fail_closed(self):
        for bad in (
            [],
            trace([2521], "Q1")[:-1],
            trace([2522], "Q1"),
            trace([2000, 521], "Q1"),
            trace([2521], "E1"),
            trace([2521], "Q1")[::-1],
        ):
            self.assertRaises(ValueError, gate.check_trace, bad, 2521, "Q1", 1 << 19)
        self.assertRaises(
            ValueError,
            gate.check_trace,
            [s.replace("base", "Q1") for s in trace([2520], "Q1")],
            2520,
            "Q1",
            1 << 19,
        )

    def test_exact_parity(self):
        for a, b in zip(self.ref, self.cand):
            a["mode"] = "exact"
            b.update(
                mode="E1",
                mask=0,
                config_sha256=a["config_sha256"],
                passed=a["passed"],
                output_sha256=a["output_sha256"],
                trace=trace([a["input_tokens"]], "E1"),
            )
        self.assertEqual(
            gate.evaluate(self.plan, self.ref, self.cand, "E1")["parity_failures"], []
        )
        self.cand[3]["output_sha256"] = "a" * 64
        self.assertEqual(
            gate.evaluate(self.plan, self.ref, self.cand, "E1")["parity_failures"],
            ["3"],
        )
        self.cand[3]["trace"] = trace([2048] * 32, "E1")
        self.assertRaises(
            ValueError, gate.evaluate, self.plan, self.ref, self.cand, "E1"
        )

    def test_no_reference(self):
        self.ref[0]["passed"] = False
        self.assertRaises(ValueError, self.q1)

    def test_confidence_bound(self):
        for n, t in ((149, 0.98), (299, 0.99)):
            self.assertLess(gate.lower(n - 1, n - 1), t)
            self.assertGreaterEqual(gate.lower(n, n), t)
        self.assertAlmostEqual(gate.lower(1, 2), 1 - math.sqrt(0.95))
        self.assertAlmostEqual(gate.lower(499, 500), 0.9905477, places=5)
