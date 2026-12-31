"""Pure host fixtures for D6 diagnostic series; no service or GPU access."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import d6_observation as d

MS = 1_000_000
PINS = d.Pins(tuple(d.Process(f'boot-{i}', f'unit-{i}', i + 1) for i in range(4)),
              tuple(d.Proxy(f'pod-{i}', f'process-{i}', 2) for i in range(2)),
              d.Process('boot-0', 'front', 90), d.Process('boot-0', 'vision', 1),
              'abcdef123456', 2**64 - 1, 2**63 + 1)


def frame(n, delay=100):
    sent = (10000 + n * 400) * MS
    ranks, proxies = [], []
    for i, pin in enumerate(PINS.ranks):
        stamp = sent + i * 500 * d.SECOND
        row = dict.fromkeys(d.RANK_FIELDS, 0)
        row.update(rank=i, pid=pin.pid, mono_ns=stamp, run=PINS.run, receipt=PINS.receipt,
                   work_generation=42, rdma_known=1)
        ranks.append([pin, stamp + delay * MS, 'wave5_interval_v1 ' + ' '.join(
            f'{k}={v}' for k, v in row.items())])
    for i, pin in enumerate(PINS.proxies):
        row = dict.fromkeys(d.PROXY_FIELDS, 0)
        row.update(generation='42', retry_dispatches='2')
        proxies.append([pin.pod_uid, dict(process_id=pin.process, config_generation='2',
            mono_ns=str(sent + i * 200 * d.SECOND), config_hash=PINS.config_hash,
            coverage='local_chat_messages_responses_v1', complete=False, earlier_handlers=0,
            backends={'spark1': row})])
    front = [PINS.frontend, 'wave5_front_v1 pid 90 generation 7 fence_hold 1 closing 0 '
             'engine 1 preparing 0 in_flight 0 waiting 0']
    vision = [PINS.vision, sent + 20 * MS,
              f'wave5_vision_v1 pid=1 mono_ns={sent} generation=3 connections=0']
    return [n, sent, sent + 50 * MS, ranks, proxies, front, vision]


class Quiet(unittest.TestCase):
    def setUp(self):
        self.frames = [frame(i) for i in range(78)]
        self.now = self.frames[-1][2]

    def reject(self, pins=PINS):
        with self.assertRaises(ValueError):
            d.quiet_subseries(pins, self.frames, self.now)

    def test_different_clock_origins(self):
        r = d.quiet_subseries(PINS, self.frames, self.now)
        self.assertEqual(r, dict(frames=78, span_lower_ns=30650*MS, gap_upper_ns=550*MS,
                                 coverage='rank_front_vision_local_proxy_only', complete=False))

    def test_all_rank_gauges_and_binding(self):
        for key in d.RANK_FIELDS[6:-2] + ['rdma_chains']:
            self.frames[1] = f = frame(1)
            f[3][2][2] = f[3][2][2].replace(f' {key}=0', f' {key}=1')
            self.reject()
        for old, new in [('busy=0', 'reads=0'), ('busy=0', 'busy=00'), ('busy=0', 'busy=-0'),
                         ('rdma_known=1', 'rdma_known=0'), ('chains=0', 'chains=unknown'),
                         ('generation=42', 'generation=43'), ('generation=42', 'generation=0'),
                         (f'run={PINS.run}', 'run=1'), (f'receipt={PINS.receipt}', 'receipt=1'),
                         ('pid=3', 'pid=2'), ('rank=2', 'rank=1'), ('peer=0', 'peer=0 extra=0')]:
            self.frames[1] = f = frame(1)
            f[3][2][2] = f[3][2][2].replace(old, new)
            self.reject()

    def test_all_proxy_gauges_retry_and_config_aba(self):
        for field in d.PROXY_FIELDS + ['generation', 'retry_dispatches']:
            self.frames[1] = f = frame(1)
            f[4][1][1]['backends']['spark1'][field] = '43' if field not in d.PROXY_FIELDS else 1
            self.reject()
        for field, val in [('earlier_handlers', 1), ('complete', True), ('coverage', 'other'),
                           ('process_id', 'changed'), ('config_generation', '4'),
                           ('config_hash', 'aaaaaaaaaaaa')]:
            self.frames[1] = f = frame(1)
            f[4][1][1][field] = val
            self.reject()

    def test_frontend_and_vision(self):
        for old, new in [('preparing 0', 'preparing 1'), ('waiting 0', 'waiting 1'),
                         ('fence_hold 1', 'fence_hold 0'), ('generation 7', 'generation 9'),
                         ('engine 1', 'engine 0'), ('in_flight 0', 'in_flight 1')]:
            self.frames[5] = f = frame(5)
            f[5][1] = f[5][1].replace(old, new)
            self.reject()
        for old, new in [('connections=0', 'connections=1'), ('generation=3', 'generation=5'),
                         ('generation=3', 'generation=0'), ('pid=1', 'pid=2')]:
            self.frames[5] = f = frame(5)
            f[6][2] = f[6][2].replace(old, new)
            self.reject()
        self.frames[5] = frame(5)
        self.frames[5][6][1] += d.SECOND
        self.reject()

    def test_identity_and_replay(self):
        self.reject(replace(PINS, ranks=(PINS.ranks[0],)*4))
        self.reject(replace(PINS, proxies=(PINS.proxies[0],)*2))
        self.frames[1][3][1][0] = replace(PINS.ranks[1], invocation='new')
        self.reject()
        self.frames[1] = frame(1)
        self.frames[1][3][2] = self.frames[0][3][2]
        self.reject()
        self.frames[1] = frame(1)
        self.frames[1][4].pop()
        self.reject()
        self.frames.pop(1)
        self.reject()

    def test_slow_replay(self):
        for i, f in enumerate(self.frames):
            f[4][0][1]['mono_ns'] = str(1 + i)
        self.reject()

    def test_latency_bounds(self):
        for delay in [-1, 551, 1000]:
            self.frames[1] = frame(1, delay)
            self.reject()
        self.frames[1] = frame(1)
        self.now += 851 * MS
        self.reject()
        self.frames = self.frames[:76]
        self.now = self.frames[-1][2]
        self.reject()  # Nominally 30s but worst-case span is shorter.
        self.frames = []
        self.reject()


if __name__ == '__main__':
    unittest.main()
