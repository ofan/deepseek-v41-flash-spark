"""Compile and run the same policy functions as the optional engine builds."""

import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "vendor/wave5/ds41f-4xgx10-switchless/engine/model"


class TrialPolicyTests(unittest.TestCase):
    def test_enabled_and_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "policy"
            for flags in (
                [],
                ["-DDSGB10_TRIAL_E1=1"],
                ["-DDSGB10_TRIAL_Q1_MASK=0x80000ULL"],
                ["-DDSGB10_TRIAL_Q1_MASK=0xfffffULL"],
            ):
                with self.subTest(flags=flags):
                    subprocess.run(
                        [
                            "g++",
                            "-std=c++20",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-I",
                            MODEL,
                            *flags,
                            ROOT / "tests/moe_trial_fixture.cpp",
                            "-o",
                            binary,
                        ],
                        check=True,
                    )
                    subprocess.run([binary], check=True)

    def test_invalid_settings_rejected(self):
        for flags in (
            ["-DDSGB10_TRIAL_Q1_MASK=0x100000ULL"],
            ["-DDSGB10_TRIAL_Q1_MASK=1ULL", "-DDSGB10_TRIAL_E1=1"],
        ):
            result = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-fsyntax-only",
                    "-I",
                    MODEL,
                    *flags,
                    ROOT / "tests/moe_trial_fixture.cpp",
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("static assertion failed", result.stderr)
