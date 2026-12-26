"""No benchmark material, model, pyarrow or network needed."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_native_mcq as mcq


def fixture():
    return {
        f: [
            {
                "question": f"{f} fixture {i}",
                "choices": ["w", "x", "y", "z"],
                "answer": 3 if f == "gpqa" else i % 4,
            }
            for i in range(55)
        ]
        for f in ["gpqa", "mmlu"]
    }


class TestPrepare(unittest.TestCase):
    def test_mapping_and_balance(self):
        src = fixture()
        picked, _ = mcq.select(src, set())
        for family, rows in picked.items():
            self.assertEqual(len(rows), 50)
            for row in rows:
                source = src[family][int(row["id"].split(":")[1])]
                self.assertEqual(row["question"], source["question"])
                self.assertEqual(
                    row["choices"][row["correct_index"]],
                    source["choices"][source["answer"]],
                )
                self.assertCountEqual(row["choices"], source["choices"])
                if family == "mmlu":
                    self.assertEqual(row["choices"], source["choices"])
        for offset in (0, 1):
            labels = Counter(r["correct_index"] for r in picked["gpqa"][offset::2])
            self.assertEqual(sorted(labels.values()), [6, 6, 6, 7])

    def test_duplicate_stems_and_prior_exposure(self):
        src = fixture()
        src["gpqa"][0]["question"] = "ＭＭＬＵ    FIXTURE ０"
        src["mmlu"][4]["question"] = "mmlu fixture 3"
        picked, stats = mcq.select(src, {mcq.stem("MMLU fixture  2")})
        self.assertEqual(stats["mmlu"]["duplicate"], 3)
        self.assertEqual(stats["gpqa"]["duplicate"], 1)
        self.assertEqual(stats["mmlu"]["excluded"], 1)
        self.assertTrue(
            {"mmlu:0", "gpqa:0", "mmlu:2", "mmlu:3", "mmlu:4"}.isdisjoint(
                r["id"] for rows in picked.values() for r in rows
            )
        )

    def test_ambiguous_or_malformed(self):
        row = fixture()["gpqa"][0]
        for opt in (" W ", "both A and B", "none of the above", "", "<｜tag｜>"):
            self.assertFalse(
                mcq.eligible(dict(row, choices=["w", "x", "y", opt]), "gpqa")
            )
        for idx in (True, -1, 4, "0"):
            with self.assertRaises(ValueError):
                mcq.eligible(dict(row, answer=idx), "mmlu")

    def test_missing_family_or_insufficient_eligible(self):
        src = fixture()
        with self.assertRaises(ValueError):
            mcq.select({"mmlu": src["mmlu"]}, set())
        with self.assertRaises(ValueError):
            mcq.select(src, {mcq.stem(x["question"]) for x in src["gpqa"][:6]})

    def test_order_and_grade_separation(self):
        src = fixture()
        picked, _ = mcq.select(src, set())
        req, keys = mcq.build_requests(picked)
        for rows in src.values():
            rows.reverse()
        self.assertEqual((req, keys), mcq.build_requests(mcq.select(src, set())[0]))
        for i, (r, key) in enumerate(zip(req, keys, strict=True)):
            self.assertEqual(set(r), {"id", "request"})
            self.assertEqual(r["id"], key["id"])
            body = r["request"]
            self.assertNotIn("correct_index", json.dumps(body))
            self.assertNotIn("answer", body)
            self.assertEqual(
                body["chat_template_kwargs"]["enable_thinking"], bool(i % 2)
            )
            self.assertEqual(body["messages"][0]["content"].count("Ledger "), 125)
            if r["id"].startswith("gpqa-"):
                self.assertIn(
                    "\n" + key["answer"] + ". z\n", body["messages"][0]["content"]
                )

    def test_output_integrity_and_pin_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            denied = root / "deny.json"
            dest = root / "private"
            denied.write_text('["unhashed"]')
            with self.assertRaises(ValueError):
                mcq.prepare(root, denied, dest)
            with self.assertRaises(ValueError):
                mcq.verified(denied, "0" * 64)
            self.assertFalse(dest.exists())
            denied.write_text("[]")
            with patch.object(mcq, "sources", return_value=(fixture(), set())):
                m = mcq.prepare(root, denied, dest)
                self.assertEqual(dest.stat().st_mode & 0o077, 0)
                self.assertEqual(
                    set(m["outputs"]),
                    {"mmlu.jsonl", "gpqa.jsonl", "requests.jsonl", "keys.jsonl"},
                )
                for name, pin in m["outputs"].items():
                    mcq.verified(dest / name, pin)
                with self.assertRaises(ValueError):
                    mcq.prepare(root, denied, dest)


if __name__ == "__main__":
    unittest.main()
