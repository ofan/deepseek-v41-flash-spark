"""E2 host tests: activation policy and receipt validation, not GPU parity."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import test_moe_gate as fixtures

MODEL = Path(__file__).resolve().parents[1] / "vendor/wave5/ds41f-4xgx10-switchless/engine/model"


class E2PolicyTests(unittest.TestCase):
    def test_dispatch(self):
        source = r'''
#include "moe_trial.h"
#include <cassert>
int main() {
  for (int l = -1; l < 40; ++l)
    for (int f = 0; f < 32; ++f)
      for (int s = 0; s <= 4; ++s) {
        const bool actual = moe_trial::wide_up(l, f & 1, f & 2, f & 4, f & 8, f & 16, s);
        assert(actual == (EXPECTED && l >= 0 && l < 20 && f == 0 && s == 1));
      }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy"
            for enabled in (0, 1):
                flags = ["-DDSGB10_TRIAL_E2=1"] if enabled else []
                subprocess.run(
                    ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", MODEL,
                     *flags, f"-DEXPECTED={enabled}", "-x", "c++", "-", "-o", path],
                    input=source, text=True, check=True,
                )
                subprocess.run([path], check=True)

    def test_mixed_arms_rejected(self):
        for other in ("E1=1", "Q1_MASK=0x80000ULL"):
            r = subprocess.run(
                ["g++", "-std=c++20", "-fsyntax-only", "-I", MODEL, "-DDSGB10_TRIAL_E2=1",
                 "-DDSGB10_TRIAL_" + other, "-x", "c++", "-"],
                input='#include "moe_trial.h"\n', text=True, capture_output=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("isolate E2", r.stderr)


class E2GateTests(unittest.TestCase):
    def setUp(self):
        data = fixtures.GateTest()
        data.setUp()
        self.plan, self.ref, self.cand = data.plan, data.ref, data.cand
        for a, b in zip(self.ref, self.cand):
            a["mode"] = "exact"
            full, tail = divmod(a["input_tokens"], 8192)
            chunks = [8192] * full + ([tail] if tail else [])
            b.update(mode="E2", mask=0, config_sha256=a["config_sha256"],
                     output_sha256=a["output_sha256"], passed=a["passed"],
                     trace=[line.replace("path=E1", "path=E2")
                            for line in fixtures.trace(chunks, "E1")])

    def evaluate(self, mask=0):
        return fixtures.gate.evaluate(self.plan, self.ref, self.cand, "E2", mask)

    def test_parity_and_control(self):
        self.assertEqual(self.evaluate()["parity_failures"], [])
        self.cand[0]["output_sha256"] = "f" * 64
        self.cand[-1]["passed"] = not self.ref[-1]["passed"]
        self.assertEqual(self.evaluate()["parity_failures"], ["0", "6"])

    def test_mismatch_rejected(self):
        self.assertRaises(ValueError, self.evaluate, 1)
        for key, val in (("mode", "fast"), ("config_sha256", "f" * 64)):
            ref = self.ref
            self.ref = [dict(row, **{key: val}) for row in ref]
            self.assertRaises(ValueError, self.evaluate)
            self.ref = ref
        trace = self.cand[0]["trace"]
        for invalid in (trace[:-20], [line.replace("E2", "E1") for line in trace],
                        [line.replace("E2", "base") for line in trace]):
            self.cand[0]["trace"] = invalid
            self.assertRaises(ValueError, self.evaluate)
