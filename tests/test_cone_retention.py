"""Synthetic only: binding, fail-closed states and redaction."""

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cone_retention as c


def raw(x):
    return json.dumps(x, sort_keys=True).encode()


def fixture():
    pool = b"synthetic pool"
    arms = {}
    for i, arm in enumerate(c.ARMS):
        plan = {
            "glp": arm,
            "config_sha256": str(i) * 64,
            "build_sha256": "a" * 64,
            "tasks": ["synthetic"],
            "pool_sha256": c.sha(pool),
        }
        runs = []
        for j in range(3):
            runs.append(
                {
                    "profile": {
                        "glp": arm,
                        "vector": None if not i else c.VECTOR,
                        "exact": j != 1,
                        "other": 1,
                    },
                    "invocation_ids": [f"{i}-{j}-{n}" for n in range(4)],
                }
            )
        arms[arm] = [raw(plan), *(raw(r) for r in runs)]
    return pool, arms


def result(plan, passed=True):
    return {
        "glp": plan["glp"],
        "plan_sha256": c.fingerprint(plan),
        "gate_passed": passed,
        "regression_passed": passed,
        "base_gate_passed": passed,
        "new_active_passed": True,
        "changed_grades": [],
        "functional_failures": [],
        "probe_logprob_changes": [],
        "new_active_only": dict(
            tasks=400,
            original_correct=300,
            candidate_correct=300,
            retained=300,
            lost=0,
            recovered=0,
            retention=1.0,
            lower95=0.99,
        ),
        "changed_outputs": ["PRIVATE-TASK"],
    }


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.pool, self.arms = fixture()

    def run_gate(self):
        return c.qualify(b"parent", self.pool, c.sha(self.pool), self.arms)

    def evaluate(self, parent, pool, pin, plan, *legs):
        return result(plan)

    def mutate(self, arm, index, fn):
        data = json.loads(self.arms[arm][index])
        fn(data)
        self.arms[arm][index] = raw(data)

    def test_pass_is_separate_and_redacted(self):
        with patch.object(c.gate, "evaluate", side_effect=self.evaluate) as gate:
            receipt = self.run_gate()
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(gate.call_count, 2)
        self.assertNotIn("PRIVATE-TASK", json.dumps(receipt))
        self.assertEqual(set(receipt["arms"]), set(c.ARMS))
        self.assertNotIn("pooled", json.dumps(receipt))

    def test_failed_and_invalid_distinct(self):
        def evaluate(parent, pool, pin, plan, *legs):
            if plan["glp"] == "off":
                return result(plan, False)
            raise ValueError("PRIVATE-TASK")

        with patch.object(c.gate, "evaluate", side_effect=evaluate):
            out = self.run_gate()
        self.assertEqual(out["status"], "blocked_incomplete_or_invalid")
        self.assertEqual(out["arms"]["off"]["status"], "failed")
        self.assertNotIn("PRIVATE-TASK", json.dumps(out))
        with patch.object(
            c.gate,
            "evaluate",
            side_effect=lambda p, q, r, plan, *l: result(plan, plan["glp"] != "off"),
        ):
            self.assertEqual(self.run_gate()["status"], "blocked_failed")

    def test_binding_rejects_mismatch(self):
        cases = [
            ("off", 0, lambda x: x.update(tasks=["different"])),
            ("off", 0, lambda x: x.update(build_sha256="b" * 64)),
            ("off", 0, lambda x: x.update(glp="0.75:1-39")),
            ("0.75:1-39", 1, lambda x: x["profile"].update(vector="b" * 64)),
            ("off", 2, lambda x: x["profile"].update(other=2)),
            (
                "0.75:1-39",
                1,
                lambda x: x.update(invocation_ids=["0-0-0", "a", "b", "c"]),
            ),
        ]
        for arm, idx, change in cases:
            with self.subTest(arm=arm, index=idx):
                _, self.arms = fixture()
                self.mutate(arm, idx, change)
                with patch.object(c.gate, "evaluate") as gate:
                    self.assertEqual(
                        self.run_gate()["status"], "blocked_invalid_binding"
                    )
                    gate.assert_not_called()

    def test_wrong_pin_duplicate_json_and_real_gate(self):
        self.assertEqual(
            c.qualify(b"p", self.pool, "0" * 64, self.arms)["status"],
            "blocked_invalid_binding",
        )
        original = copy.deepcopy(self.arms)
        self.arms["off"][0] = b'{"glp":"off","glp":"off"}'
        self.assertEqual(self.run_gate()["status"], "blocked_invalid_binding")
        self.arms = original
        out = self.run_gate()  # invoke the actual unchanged gate, with deliberately invalid synthetic inputs
        self.assertEqual(out["status"], "blocked_incomplete_or_invalid")
        self.assertTrue(
            all(
                v["status"] == "blocked_incomplete_or_invalid"
                for v in out["arms"].values()
            )
        )

    def test_cli_missing_inputs_is_safe(self):
        script = Path(c.__file__)
        cmd = [
            sys.executable,
            "-B",
            str(script),
            *(["NONEXISTENT-PRIVATE-PATH"] * 2),
            "a" * 64,
            *(["NONEXISTENT-PRIVATE-PATH"] * 8),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
        self.assertEqual(p.returncode, 2)
        self.assertEqual(json.loads(p.stdout)["status"], "blocked_incomplete")
        self.assertNotIn("NONEXISTENT-PRIVATE-PATH", p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
