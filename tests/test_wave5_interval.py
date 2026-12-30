"""D6 host regression. A passing CPU test is NOT a TP4 handoff receipt."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'vendor/wave5/ds41f-4xgx10-switchless/engine'


class Interval(unittest.TestCase):
    def run_fixture(self, *args):
        scratch = ROOT / '.tmp'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            out = Path(work)
            reader = (ENGINE / 'server/serve.cpp').read_text()
            (out / 'reader.inc').write_text(reader[reader.index('constexpr uint32_t kMaxFrame'):
                                                   reader.index('struct Session {')])
            helpers = (ROOT / 'tests/wave5_fence_fixture.cpp').read_text()
            (out / 'fixture_helpers.inc').write_text(helpers[:helpers.index('int main(')])
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-pthread', '-I', str(ENGINE),
                            '-I', work, str(ROOT / 'tests/wave5_interval_fixture.cpp'), '-o', 'interval'],
                           env={**os.environ, 'TMPDIR': work}, cwd=work, check=True)
            return subprocess.run(['./interval', *args], cwd=work, text=True, stderr=subprocess.PIPE,
                                  timeout=55, check=True).stderr.splitlines()

    def test_transition_coverage(self):
        self.run_fixture()

    @unittest.skipUnless(os.getenv('WAVE5_INTERVAL_LONG') == '1', 'opt-in 31.5s cadence check')
    def test_parked_cadence(self):
        lines = self.run_fixture('cadence')
        rows = [dict(p.split('=') for p in s.split()[1:]) for s in lines if s.startswith('wave5_interval_v1 ')]
        self.assertGreaterEqual(len(rows), 31)
        self.assertEqual(len({(r['rank'], r['pid'], r['run'], r['receipt'], r['work_generation']) for r in rows}), 1)
        self.assertTrue(all(r['rank'] == '0' and r['busy'] == '0' and r['rdma_chains'] == 'unknown' for r in rows))
        ns = [int(r['mono_ns']) for r in rows]
        gaps = [b - a for a, b in zip(ns, ns[1:])]
        self.assertGreaterEqual(ns[-1] - ns[0], 30_000_000_000)
        self.assertTrue(all(0 < g <= 1_000_000_000 for g in gaps))
        print('host-only frames', len(rows), 'span_ns', ns[-1] - ns[0], 'max_gap_ns', max(gaps))


if __name__ == '__main__':
    unittest.main()
