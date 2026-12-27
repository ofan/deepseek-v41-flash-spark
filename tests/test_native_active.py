"""Synthetic offline coverage and receipt tests. No benchmark content."""

import json
import unittest
from unittest.mock import patch

import test_native_cone as old
import test_prepare_native_mcq as source

import native_active_gate as gate
import prepare_cone_active as prep


class ActiveTests(unittest.TestCase):
    def test_selection_and_format(self):
        rows = source.fixture()
        prior, _ = prep.mcq.select(rows, set(), quotas={"gpqa": 5, "mmlu": 8})
        excluded = {
            prep.mcq.stem(x["question"]) for group in prior.values() for x in group
        }
        selected, _ = prep.mcq.select(rows, excluded, quotas={"gpqa": 10, "mmlu": 10})
        for group in selected.values():
            self.assertTrue(
                excluded.isdisjoint(prep.mcq.stem(x["question"]) for x in group)
            )

        def tokenize(body):
            text = body["messages"][0]["content"]
            tags = text.split("\nTags: ")[1].split("\n")[0].split()
            return [0] * (100 + len(tags))

        tasks, assets = prep.extension(selected, old.fp("grade"), tokenize)
        self.assertEqual(len(tasks), 20)
        for i, (t, req, key) in enumerate(
            zip(tasks, assets["requests.jsonl"], assets["keys.jsonl"], strict=True)
        ):
            body = req["request"]
            self.assertEqual(t["id"], key["id"])
            self.assertEqual(t["request_sha256"], old.fp(body))
            self.assertNotIn("correct_index", json.dumps(body))
            self.assertEqual(t["input_tokens"], len(tokenize(body)))
            self.assertEqual(t["max_tokens"], 16384 if i % 2 else 128)
            self.assertEqual(
                prep.cut(t), [8192, 8192, 8192, 16384, 57344][(i // 2) % 5]
            )
        with self.assertRaisesRegex(ValueError, "formatted length"):
            prep.extension(selected, old.fp("grade"), lambda b: [1])
        with self.assertRaisesRegex(ValueError, "too long"):
            prep.extension(selected, old.fp("grade"), lambda b: [1] * 10735)

    def test_bad_pins_and_stale_assets(self):
        with self.assertRaisesRegex(ValueError, "pool pin"):
            gate.evaluate(b"", b"wrong", old.fp("other"), None, None, None, None)
        with self.assertRaisesRegex(ValueError, "parent pin"):
            gate.panel({"parent_pool_sha256": prep.PARENT}, b"wrong")
        with self.assertRaisesRegex(ValueError, "tasks or assets"):
            prep.check_content({"tasks": [], "assets": {}})

    def test_new_denominator_and_unmodified_gate(self):
        plan, parent, *legs = old.ConeTests().fixture(20)
        # Legacy fixture includes four cut-active needles, never counted as new.
        prior_count = len(plan["tasks"])
        plan["target"] = 99
        for family, count in prep.QUOTAS.items():
            for i in range(count):
                n = prep.LENGTHS[(i // 2) % 5]
                name = f"{family}-{i}"
                t = dict(
                    plan["tasks"][-1],
                    id=name,
                    family=family,
                    input_tokens=n,
                    thinking="on" if i % 2 else "off",
                    max_tokens=16384 if i % 2 else 128,
                )
                for field in ("prompt_sha256", "item_sha256", "request_sha256"):
                    t[field] = old.fp([name, field])
                plan["tasks"].append(t)
                for j, leg in enumerate(legs):
                    parts = list(gate.cone.chunks(n))
                    start = prep.cut(t) if j == 1 else 0
                    trace = [
                        f"native-cone rank={r} start={s} rows={m} prefix={int(s < start)} reset={int(0 < start == s)} sample={int(s == parts[-1][0])} native=1"
                        for r in range(4)
                        for s, m in parts
                    ]
                    leg["rows"].append(
                        dict(
                            leg["rows"][-1],
                            id=name,
                            task_sha256=old.fp(t),
                            request_sha256=t["request_sha256"],
                            prompt_sha256=t["prompt_sha256"],
                            input_tokens=n,
                            trace=trace,
                            finish="stop",
                            passed=len(plan["tasks"]) <= prior_count + 298,
                        )
                    )
        pool = dict(
            prep.parse(parent),
            tasks=plan["tasks"],
            target=99,
            parent_pool_sha256=prep.sha(parent),
            assets={},
        )
        raw = prep.line(pool)
        plan["pool_sha256"] = prep.sha(raw)
        for leg in legs:
            leg["plan_sha256"] = old.fp(plan)

        def evaluate():
            return gate.evaluate(parent, raw, prep.sha(raw), plan, *legs)

        with (
            patch.object(gate, "PARENT", prep.sha(parent)),
            patch.object(prep, "CONTENT", old.fp([plan["tasks"], {}])),
        ):
            result = evaluate()
            self.assertTrue(result["base_gate_passed"])
            self.assertEqual(result["new_active_only"]["original_correct"], 298)
            self.assertFalse(result["gate_passed"])
            for leg in legs:
                leg["rows"][-1]["passed"] = True
            self.assertTrue(evaluate()["gate_passed"])
            legs[1]["rows"][-1]["passed"] = False
            self.assertFalse(evaluate()["gate_passed"])
            legs[1]["rows"][-1]["passed"] = True
            legs[1]["rows"][0]["output_sha256"] = old.fp("changed")
            self.assertFalse(evaluate()["gate_passed"])
            legs[1]["rows"].pop()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                evaluate()
            pool["tasks"][-1]["input_tokens"] = 10734
            with self.assertRaisesRegex(ValueError, "active coverage"):
                gate.panel(pool, parent)
