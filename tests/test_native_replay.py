"""Synthetic A/R/A receipts; no weights, network, GPUs or model-quality claims."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import native_replay_gate as gate


def fixture(count=149, target=98, glp="off"):
    # Fixed, independently specified expected chunk sizes, not gate.chunks().
    cases = [
        ("probe", n, [m]) for n, m in [(127, 127), (128, 128), (129, 128), (130, 128)]
    ]
    cases.extend(
        [("probe", 8195, [8192, 2]), ("vision", 210, [210]), ("json", 69, [69])]
    )
    cases.append(("vision", 213, [213]))
    for i in range(count):
        family = ("mmlu", "gpqa", "needle", "code", "tools")[i % 5]
        cases.append(
            (family, 65536, [8192] * 7 + [8190])
            if family == "needle"
            else (family, 8352, [8192, 158])
        )
    profile = dict(gate.NATIVE, glp=glp, slots=16)
    fp = gate.fingerprint
    plan = {
        "model": gate.LOCK["model_revision"],
        "shards": gate.LOCK["shard_hashes_sha256"],
        "tokenizer": gate.LOCK["metadata_sha256"]["tokenizer.json"],
        "sampling": "greedy",
        "glp": glp,
        "target": target,
        "config_sha256": fp(profile),
        "build_sha256": fp("binary"),
        "tasks": [],
    }
    for i, (family, n, _) in enumerate(cases):
        plan["tasks"].append(
            {
                "id": str(i),
                "family": family,
                "input_tokens": n,
                "max_tokens": 64,
                "split": "control" if family in gate.CONTROLS else "heldout",
                "thinking": "off" if i % 2 else "on",
                "prompt_sha256": fp([i, "prompt"]),
                "item_sha256": fp([i, "item"]),
                "dataset_sha256": fp(family),
                "grader_sha256": fp("grade"),
            }
        )

    def leg(num):
        rows = []
        for (family, n, chunks), task in zip(cases, plan["tasks"]):
            ced = int(num == 1 and n >= 128)
            trace = []
            start = 0
            for i, m in enumerate(chunks):
                sample = int(i + 1 == len(chunks))
                for rank in range(4):
                    trace.append(
                        f"native-replay rank={rank} start={start} rows={m} ced={ced} sample={sample} replay={128 * ced * sample} native=1"
                    )
                start += m
            r = {
                "id": task["id"],
                "task_sha256": fp(task),
                "prompt_sha256": task["prompt_sha256"],
                "input_tokens": n,
                "cached_tokens": 0,
                "status": "complete",
                "finish": "tool_calls" if family == "tools" else "stop",
                "passed": True,
                "output_sha256": fp(task["id"]),
                "completion_tokens": 12,
                "trace": trace,
            }
            if family == "probe":
                r["logprobs"] = [-0.02, -0.03]
            rows.append(r)
        return {
            "plan_sha256": fp(plan),
            "profile": dict(profile, exact=num != 1),
            "mode": "replay128" if num == 1 else "exact",
            "config_sha256": fp(profile),
            "build_sha256": fp("binary"),
            "invocation_ids": [f"{num}-{rank}" for rank in range(4)],
            "rows": rows,
        }

    return plan, leg(0), leg(1), leg(2)


class ReplayTests(unittest.TestCase):
    def test_checkpoint_against_engine(self):
        # Check every short length and chunk edges against the real C++ policy.
        include = ROOT / "vendor/wave5/ds41f-4xgx10-switchless/engine/server"
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "check"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-Wall",
                    "-Werror",
                    "-I",
                    include,
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    exe,
                ],
                check=True,
                input="""
#include "snapshot_policy.h"
#include <cstdio>
int main() {
  for (int n = 9; n <= 16400; ++n)
    for (int ced=0; ced<=1; ++ced) {
      int pe = srv::prompt_checkpoint(n,0,false,ced && n>=128);
      std::printf("%d\\n",pe < 0 ? n : pe);
    }
}
""",
                text=True,
            )
            out = subprocess.check_output([exe], text=True).splitlines()
        self.assertEqual(
            list(map(int, out)),
            [
                sum(m for _, m in gate.chunks(n))
                for n in range(9, 16401)
                for _ in range(2)
            ],
        )

    def test_confidence_excludes_probes_and_controls(self):
        for n, target, passed in [
            (148, 98, False),
            (149, 98, True),
            (298, 99, False),
            (299, 99, True),
        ]:
            result = gate.evaluate(*fixture(n, target, "0.75:1-39"))
            self.assertEqual(result["long_only"]["original_correct"], n)
            self.assertEqual(result["gate_passed"], passed)

    def test_quality_is_not_identity(self):
        data = fixture()
        b = data[2]["rows"]
        b[8]["output_sha256"] = "b" * 64
        b[2]["logprobs"][0] = -0.01
        out = gate.evaluate(*data)
        self.assertTrue(out["retention_passed"])
        self.assertFalse(out["gate_passed"])
        self.assertEqual(out["probe_logprob_changes"], ["2"])
        self.assertEqual(out["changed_outputs"], ["8"])

    def test_gains_do_not_cancel_losses_and_controls_must_pass(self):
        plan, a, b, c = fixture()
        for r in (a, c):
            r["rows"][8]["passed"] = False
        b["rows"][9]["passed"] = False
        for r in (a, b, c):
            r["rows"][5]["passed"] = False
        out = gate.evaluate(plan, a, b, c)
        self.assertEqual(out["lost_ids"], ["9"])
        self.assertEqual(out["long_only"]["recovered"], 1)
        self.assertEqual(out["functional_failures"], ["5"])
        self.assertFalse(out["gate_passed"])

    def test_dispatch_requires_exact_runtime_per_rank(self):
        for before, after in [
            ("rank=3", "rank=2"),
            ("start=8192", "start=0"),
            ("rows=2 ", "rows=3 "),
            ("replay=128", "replay=512"),
            ("ced=1", "ced=0"),
            ("native=1", "native=0"),
            ("sample=1", "sample=0"),
        ]:
            data = fixture(5)
            trace = data[2]["rows"][4]["trace"]
            trace[-1] = trace[-1].replace(before, after)
            with self.assertRaisesRegex(ValueError, "dispatch"):
                gate.evaluate(*data)
        data = fixture(5)
        data[1]["rows"][1]["trace"].pop()
        with self.assertRaisesRegex(ValueError, "partial"):
            gate.evaluate(*data)

    def test_untrusted_receipts(self):
        for key, value in [
            ("cached_tokens", 1),
            ("cached_tokens", False),
            ("finish", "length"),
            ("completion_tokens", 65),
            ("status", "error"),
            ("logprobs", [float("nan")]),
            ("passed", 1),
            ("input_tokens", 128),
            ("task_sha256", "e" * 64),
        ]:
            data = fixture(5)
            data[2]["rows"][0][key] = value
            with self.assertRaises(ValueError):
                gate.evaluate(*data)
        for key, value in [
            ("config_sha256", "a" * 64),
            ("build_sha256", "a" * 64),
            ("mode", "exact"),
            ("invocation_ids", ["dup"] * 4),
            ("plan_sha256", "0" * 64),
        ]:
            data = fixture(5)
            data[2][key] = value
            with self.assertRaises(ValueError):
                gate.evaluate(*data)
        data = fixture(5)
        data[3]["rows"][0]["output_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "unstable"):
            gate.evaluate(*data)

    def test_reject_matching_but_lossy_profiles(self):
        plan, *legs = fixture(5)
        profile = dict(gate.NATIVE, glp="off", slots=16, DSGB10_PF_MOE_FP4=1)
        plan["config_sha256"] = gate.fingerprint(profile)
        for leg in legs:
            leg.update(
                profile=dict(profile, exact=leg["mode"] == "exact"),
                config_sha256=plan["config_sha256"],
                plan_sha256=gate.fingerprint(plan),
            )
        with self.assertRaisesRegex(ValueError, "native replay policy"):
            gate.evaluate(plan, *legs)

    def test_plan_coverage_and_duplicates(self):
        for k, v in [
            ("input_tokens", 131),
            ("max_tokens", 1048576),
            ("item_sha256", gate.fingerprint([1, "item"])),
            ("split", "heldout"),
        ]:
            plan = fixture(5)[0]
            plan["tasks"][0][k] = v
            with self.assertRaises(ValueError):
                gate.validate_plan(plan)
        plan = fixture(5)[0]
        plan["tasks"][-1]["input_tokens"] = 2520
        with self.assertRaises(ValueError):
            gate.validate_plan(plan)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            args = [sys.executable, gate.__file__]
            for i, obj in enumerate(fixture(5)):
                path = Path(d) / str(i)
                path.write_text(json.dumps(obj))
                args.append(path)
            self.assertEqual(
                json.loads(subprocess.check_output(args[:3]))["qualification"],
                "not run",
            )
            result = subprocess.run(args, capture_output=True, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(json.loads(result.stdout)["gate_passed"])
            path.write_text('{"rows":[],"rows":[]}')
            result = subprocess.run(args, capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"duplicate JSON key", result.stderr)
