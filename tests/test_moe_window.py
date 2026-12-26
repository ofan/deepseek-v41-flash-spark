"""Synthetic offline window tests. None of these claims GPU or model parity."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_moe_gate as fixtures

gate = fixtures.gate
ENGINE = (
    Path(__file__).resolve().parents[1] / "vendor/wave5/ds41f-4xgx10-switchless/engine"
)


def dispatch(chunks, down, arm="E2"):
    lines = []
    for rank in range(4):
        for m in chunks:
            fused = down == 2 or (down == 0 and m <= 2520)
            for layer in range(20):
                eligible = (
                    not fused
                    and (arm != "Q1" or layer == 19)
                    and (arm != "F3" or m >= 1024)
                )
                lines.append(
                    f"moe-trial rank={rank} rows={m} layer={layer} "
                    f"path={arm if eligible else 'base'} down={down} fused={int(fused)}"
                )
    return lines


class WindowTests(unittest.TestCase):
    def receipts(self, arm="E2", down=0):
        f = fixtures.GateTest()
        f.setUp()
        for p, a, b in zip(f.plan, f.ref, f.cand):
            n, tail = divmod(p["input_tokens"], 8192)
            chunks = [8192] * n + ([tail] if tail else [])
            for row in (p, a, b):
                row["dispatch"] = {"down": down, "chunks": chunks}
            b["trace"] = dispatch(chunks, down, arm)
            if arm != "Q1":
                a["mode"] = "fast" if arm == "F3" else "exact"
                b.update(
                    mode=arm,
                    mask=0,
                    config_sha256=a["config_sha256"],
                    output_sha256=a["output_sha256"],
                    passed=a["passed"],
                )
        return f.plan, f.ref, f.cand

    def test_boundary_and_forced_policies(self):
        chunks = [256, 1023, 1024, 2520, 2521, 8192]
        for arm in ("E1", "E2", "E3", "Q1", "F3"):
            mask = 1 << 19 if arm == "Q1" else 0
            for down, count in enumerate((2, 4 if arm == "F3" else 6, 0)):
                result = gate.check_trace(
                    dispatch(chunks, down, arm),
                    sum(chunks),
                    arm,
                    mask,
                    dispatch={"down": down, "chunks": chunks},
                )
                self.assertEqual(result, count * (1 if mask else 20))

    def test_actual_path_not_prompt_length(self):
        for down in (0, 1):
            for arm in ("E1", "E2", "E3", "F3", "Q1"):
                data = self.receipts(arm, down)
                result = gate.evaluate(
                    *data, arm, 1 << 19 if arm == "Q1" else 0, require_runtime=True
                )
                self.assertTrue(result["runtime_verified"])
                self.assertEqual(result["controls"]["tasks"], 1)
                self.assertEqual(result["long_only"]["tasks"], 6)
                if arm != "Q1":
                    self.assertEqual(result["parity_failures"], [])
        self.assertRaisesRegex(
            ValueError,
            "no candidate",
            gate.evaluate,
            *self.receipts(down=2),
            "E2",
            require_runtime=True,
        )
        p, a, b = self.receipts()
        for row in (p[0], a[0], b[0]):
            row["dispatch"] = {"down": 0, "chunks": [2000, 521]}
        b[0]["trace"] = dispatch([2000, 521], 0)
        self.assertRaisesRegex(ValueError, "no candidate", gate.evaluate, p, a, b, "E2")

    def test_fast_control_not_interchangeable(self):
        p, a, b = self.receipts("F3")
        for row in a:
            row["mode"] = "exact"
        self.assertRaisesRegex(ValueError, "unmatched F3", gate.evaluate, p, a, b, "F3")

    def test_fail_closed(self):
        chunks = [2520, 2521]
        good = dispatch(chunks, 0)
        wrong = dispatch(chunks, 1)
        for bad in (
            good[:-1],
            good + good,
            good[:40] + wrong[40:],
            wrong,
            dispatch(chunks[::-1], 0),
            dispatch([5041], 0),
            [s.split(" down=")[0] for s in good],
            [good[0].split(" down=")[0]] + good[1:],
            [s.replace("fused=1", "fused=0") for s in good],
            [s.replace("path=base", "path=E2") for s in good],
            [s.replace("path=E2", "path=base") for s in good],
            [s.replace("down=0", "down=3") for s in good],
        ):
            self.assertRaises(
                ValueError,
                gate.check_trace,
                bad,
                5041,
                "E2",
                0,
                dispatch={"down": 0, "chunks": chunks},
            )
        for plan in (
            None,
            {},
            {"down": False, "chunks": chunks},
            {"down": 0, "chunks": [True, 5040]},
            {"down": 1, "chunks": chunks},
            {"down": 0, "chunks": [2520]},
        ):
            self.assertRaises(
                ValueError, gate.check_trace, good, 5041, "E2", 0, dispatch=plan
            )
        p, a, b = self.receipts()
        p[-1]["dispatch"]["down"] = 1
        b[-1]["trace"] = dispatch([2520], 1)
        self.assertRaisesRegex(
            ValueError, "mixed combine", gate.evaluate, p, a, b, "E2"
        )

    def test_cli_cannot_qualify_old_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / name for name in ("plan", "ref", "candidate")]

            def run(data):
                for path, rows in zip(paths, data):
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return subprocess.run(
                    [sys.executable, "-B", gate.__file__, "E2", *paths],
                    text=True,
                    capture_output=True,
                    check=False,
                )

            data = self.receipts()
            ok = run(data)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(json.loads(ok.stdout)["gate_passed"])
            data[-1][0]["passed"] = False
            self.assertEqual(run(data).returncode, 1)
            for row in data[-1]:
                row["trace"] = [s.split(" down=")[0] for s in row["trace"]]
            self.assertEqual(run(data).returncode, 2)
            for rows in data:
                for row in rows:
                    del row["dispatch"]
            self.assertEqual(run(data).returncode, 2)

    def test_native_dispatch_headers(self):
        program = r"""
#include "kernels/moe_fusion.h"
#include "kernels/w2_reuse.h"
#include "model/moe_trial.h"
#include <cassert>
#include <initializer_list>
int main() {
  using namespace moe_trial;
#if DSGB10_TRIAL_E2
  struct Cfg { bool fp4_act, wide_up; };
  for (int down : {0,1,2}) for (int m : {1,2520,2521,4097,8192}) {
    const bool fused = dsk::combine_fused(m,6,576,down);
    assert(fused == (down == 2 || (!down && m <= 2520)));
    for (int l=-1; l<=20; ++l) for (int f=0; f<32; ++f) for (int s : {1,2,4}) {
      const bool expected = l>=0 && l<20 && !fused && !f && s==1;
      Cfg cfg{bool(f&16), !expected};
      assert(configure_up(cfg,l,fused,f&1,f&2,f&4,f&8,s) == expected);
      assert(cfg.wide_up == expected);
    }
  }
#else
  using namespace dsk::w2_reuse;
  for (int l : {-1,0,19,20}) for (int f=0; f<256; ++f) for (int m : {1,1023,1024,8192})
    for (int l2 : {0,1,3,7}) {
      auto result = w2_path(l,f&1,f&2,f&4,f&8,f&16,f&32,f&64,m,l2,f&128);
      const bool common = DSGB10_TRIAL_E3 && l>=0 && l<20 && !(f&1) && l2==7;
      const bool fast = common && (f&250)==250 && m>=1024;
      const bool exact = common && !(f&94);
      assert(result == (fast ? W2::fast : exact ? W2::exact : W2::base));
    }
  for (bool fp4 : {false,true}) for (int m=1; m<=32768; ++m) {
    const int limit=hot_rows(m,fp4), bytes=fp4 ? 288 : 576;
    assert(limit<=3*m && limit*bytes<=(8<<20));
    assert(limit==3*m || (limit+1)*bytes>(8<<20));
    assert(priority(0,0,64,2)==2 && priority(0,0,64,0)==0);
    assert(priority(limit,limit-1,1,0)==2 && priority(limit,limit-1,2,0)==1);
  }
#endif
}
"""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dispatch"
            for flags in ([], ["-DDSGB10_TRIAL_E2=1"], ["-DDSGB10_TRIAL_E3=1"]):
                subprocess.run(
                    [
                        "g++",
                        "-std=c++20",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-I",
                        ENGINE,
                        *flags,
                        "-x",
                        "c++",
                        "-",
                        "-o",
                        out,
                    ],
                    input=program,
                    text=True,
                    check=True,
                )
                subprocess.run([out], check=True)
