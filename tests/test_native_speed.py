"""Synthetic offline timing fixtures only; no clients or serving ranks."""
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import native_speed as n


def sha(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def fixture():
    arms = []
    count = 0
    for b in (False, True, False):
        pins = dict({k: sha(k) for k in n.PINS}, profile='native-1214', effective=dict(n.NATIVE), tp=4, slots=16, glp=0, oea=False)
        arm = dict(pins=pins, rank_sha256=sha(b), native_ag=False, unpack8=b,
                   calibration_ms=[110, 90, 100], prefill=[], decode=[])
        for kind in ('prefill', 'decode'):
            d = kind == 'decode'
            for i in range(3):
                start = count * 10**10
                first = start + (40 if d else 4450 if b else 5100) * 10**6
                last = first + (3700 if b else 4200) * 10**6
                arm[kind].append(dict(prompt_sha256=n.PROSE_SHA256 if d else sha((kind, i)), trace_sha256=sha(count),
                    send_ns=start, first_ns=first, last_ns=last, end_ns=last+1, done=True,
                    error=None, finish='length', concurrency=1, cached_tokens=0, top_p=1,
                    temperature=int(d), thinking=d, reasoning_seen=d, workload='prose' if d else 'cold',
                    prompt_tokens=80 if d else 65559, completion_tokens=400 if d else 8,
                    max_tokens=400 if d else 8))
                count += 1
        arms.append(arm)
    return arms


class Screen(unittest.TestCase):
    def test_separate_rates(self):
        r = n.score(fixture())
        self.assertTrue(r['screen_pass'])
        self.assertFalse(r['production_proof'])
        b = r['medians'][1]
        self.assertAlmostEqual(b['raw_prefill'], 65559 / 4.45)
        self.assertAlmostEqual(b['prefill'], 65559 / 4.35)
        self.assertAlmostEqual(b['decode'], 399 / 3.7)

    def test_server_timing(self):
        a = fixture()
        for arm in a:
            for s in arm['prefill']:
                s.update(server_prompt_ms=4400, server_prompt_n=65559)
        self.assertFalse(n.score(a)['screen_pass'])  # no improvement over controls
        a[1]['prefill'][0]['server_prompt_n'] -= 1
        with self.assertRaises(ValueError):
            n.score(a)

    def test_reject(self):
        for key, value in [('cached_tokens', 1), ('cached_tokens', False), ('done', False),
                           ('temperature', 0), ('top_p', True), ('completion_tokens', 399), ('reasoning_seen', False), ('concurrency', 16),
                           ('error', 'SSE'), ('thinking', False), ('first_ns', 0),
                           ('trace_sha256', sha(0)), ('prompt_sha256', sha('other'))]:
            a = fixture()
            a[1]['decode'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                n.score(a)

    def test_wrong_workload_or_fast_profile(self):
        for flag in ['PF_MOE_FP4', 'DEC_FP4', 'OEA', 'AWQ_SCALES']:
            a = fixture()
            for arm in a:
                arm['pins']['effective'][flag] = 1
            with self.assertRaises(ValueError):
                n.score(a)
        a = fixture()
        for arm in a:
            arm['decode'][0]['prompt_sha256'] = sha('easier prompt')
        with self.assertRaises(ValueError):
            n.score(a)

    def test_no_selective_trials(self):
        a = fixture()
        a[0]['prefill'].pop()
        with self.assertRaises(ValueError):
            n.score(a)
        a = fixture()
        a[2]['pins']['oracle_output'] = sha('mismatch')
        with self.assertRaises(ValueError):
            n.score(a)
        a = fixture()
        a[1]['calibration_ms'] = [2000] * 3
        with self.assertRaises(ValueError):
            n.score(a)


if __name__ == '__main__':
    unittest.main()
