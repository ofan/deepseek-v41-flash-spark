"""Validate a quiet D6 subseries. No permissions, actuators or stop decisions.

Caller authenticates and pins all eight channels. Each round is a fresh fanout;
``sent`` precedes the first challenge, ``received`` follows the last reply.
Rank and vision agents timestamp the selected record on the same host clock as mono_ns
at the time of the reply. Frontend and proxy snapshots are created within the challenge.
This cannot verify the external ledger, locks, policies or other transport.
"""
from dataclasses import dataclass
import re

SECOND = 1_000_000_000
RANK_FIELDS = ('rank pid mono_ns run receipt work_generation busy ready held waiting flights slots '
               'deferred inbox releases reading outbound hints writes reads syncs write_errors peer '
               'rdma_known rdma_chains').split()
PROXY_FIELDS = ('queued retrying admitting inflight transports probes continuations acquiring leases '
                'renewing releasing').split()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(n, minimum=1):
    require(type(n) is int and minimum <= n < 2**64, 'out of range')
    return n


def decimal(s, minimum=1):
    require(type(s) is str and re.fullmatch(r'0|[1-9][0-9]{0,19}', s), 'invalid decimal')
    return integer(int(s), minimum)


@dataclass(frozen=True)
class Process:
    boot: str
    invocation: str
    pid: int


@dataclass(frozen=True)
class Proxy:
    pod_uid: str
    process: str
    config_generation: int


@dataclass(frozen=True)
class Pins:
    ranks: tuple[Process, ...]
    proxies: tuple[Proxy, ...]
    frontend: Process
    vision: Process
    config_hash: str
    run: int
    receipt: int


def rank_sample(index, pin, sample, expected):
    identity, sampled_ns, line = sample
    require(type(identity) is Process and identity == pin, 'rank process changed')
    fields = line.split(' ')
    require(len(fields) == len(RANK_FIELDS) + 1 and fields[0] == 'wave5_interval_v1', 'rank schema')
    row = {}
    for key, pair in zip(RANK_FIELDS, fields[1:]):
        name, sep, val = pair.partition('=')
        require(name == key and sep, 'rank field')
        row[key] = decimal(val, 0)
    require((row['rank'], row['pid'], row['run'], row['receipt']) ==
            (index, pin.pid, expected.run, expected.receipt), 'rank binding')
    require(row['rdma_known'] == 1 and row['rdma_chains'] == 0, 'transport not quiet')
    require(not any(row[k] for k in RANK_FIELDS[6:-2]), 'rank not quiet')
    stamp = integer(row['mono_ns'])
    return stamp, integer(row['work_generation']), integer(sampled_ns) - stamp


def proxy_sample(pin, sample, expected):
    uid, obs = sample
    require((uid, obs['process_id'], decimal(obs['config_generation']), obs['config_hash']) ==
            (pin.pod_uid, pin.process, pin.config_generation, expected.config_hash), 'replica binding')
    require(obs['complete'] is False and obs['coverage'] == 'local_chat_messages_responses_v1',
            'unexpected proxy coverage')
    require(integer(obs['earlier_handlers'], 0) == 0, 'old handlers')
    row = obs['backends']['spark1']
    require(set(row) == set(PROXY_FIELDS + ['generation', 'retry_dispatches']), 'proxy schema')
    require(not any(integer(row[k], 0) for k in PROXY_FIELDS), 'proxy not quiet')
    return decimal(obs['mono_ns']), (decimal(row['generation']), decimal(row['retry_dispatches'], 0)), 0


def frontend_sample(pin, sample):
    identity, line = sample
    require(type(identity) is Process and identity == pin, 'frontend process changed')
    m = re.fullmatch(r'wave5_front_v1 pid ([0-9]+) generation ([0-9]+) fence_hold 1 '
                     r'closing 0 engine 1 preparing 0 in_flight 0 waiting 0', line)
    require(m and decimal(m[1]) == pin.pid, 'frontend not fenced and quiet')
    return None, decimal(m[2]), 0


def vision_sample(pin, sample):
    identity, sampled_ns, line = sample
    require(type(identity) is Process and identity == pin, 'vision process changed')
    m = re.fullmatch(r'wave5_vision_v1 pid=([0-9]+) mono_ns=([0-9]+) '
                     r'generation=([0-9]+) connections=0', line)
    require(m and decimal(m[1]) == pin.pid, 'vision not quiet')
    stamp = decimal(m[2])
    return stamp, decimal(m[3]), integer(sampled_ns) - stamp


def quiet_subseries(pins, rounds, now_ns):
    """Return timing diagnostics only. A rejected round invalidates the series."""
    ranks, proxies = pins.ranks, pins.proxies
    require(len(ranks) == 4 and len(proxies) == 2, 'incomplete cohort')
    for group, attrs in ((ranks, ('boot', 'invocation')), (proxies, ('pod_uid', 'process'))):
        for attr in attrs:
            ids = [getattr(p, attr) for p in group]
            require(len(set(ids)) == len(ids) and all(type(x) is str and x for x in ids), 'pin collision')
    processes = (*ranks, pins.frontend, pins.vision)
    require(len({p.invocation for p in processes}) == 6, 'reused invocation')
    for process in processes:
        integer(process.pid)
        require(type(process.invocation) is str and process.invocation, 'missing invocation')
    require(pins.frontend.boot == pins.vision.boot == ranks[0].boot, 'wrong sidecar host')
    for proxy in proxies:
        integer(proxy.config_generation)
    integer(pins.run)
    integer(pins.receipt)
    require(re.fullmatch('[0-9a-f]{12}', pins.config_hash), 'config pin')
    last = None
    count = 0
    worst = 0
    for serial, sent, received, rank_rows, proxy_rows, front, vision in rounds:
        require(integer(serial, 0) == count and integer(sent) <= integer(received), 'round order')
        require(len(rank_rows) == 4 and len(proxy_rows) == 2, 'missing observer')
        current = [rank_sample(i, p, rank_rows[i], pins) for i, p in enumerate(ranks)]
        current += [proxy_sample(p, proxy_rows[i], pins) for i, p in enumerate(proxies)]
        current += [frontend_sample(pins.frontend, front), vision_sample(pins.vision, vision)]
        # Observer timestamps can lag send time. Include that lag and the whole
        # fanout RTT, not just collector receive-to-receive deltas.
        require(all(0 <= lag < SECOND for _, _, lag in current), 'stale or future sample')
        earliest = sent - max(lag for _, _, lag in current)
        require(0 < earliest <= received and received - earliest <= SECOND, 'delivery delay')
        if last is None:
            start = received
            origins = [clock for clock, _, _ in current]
        else:
            require(sent >= end and received > end, 'overlapping rounds')
            gap = received - previous_earliest
            require(gap <= SECOND, 'unbounded gap')
            worst = max(worst, gap)
            for (clock, generation, _), (old_clock, old_generation, _) in zip(current, last):
                require((clock is None or 0 < clock - old_clock <= SECOND) and generation == old_generation,
                        'replayed, missing or changed work')
        last, previous_earliest, end = current, earliest, received
        count += 1
    require(count >= 31 and previous_earliest - start >= 30 * SECOND, 'short series')
    # Never compare origins across machines. A peer clock that barely advanced
    # (or snapshots replayed slowly) cannot establish the requested duration.
    require(all(t is None or t - origin >= 30 * SECOND
                for (t, _, _), origin in zip(last, origins)), 'short peer series')
    require(end <= integer(now_ns) <= previous_earliest + SECOND, 'expired series')
    return dict(frames=count, span_lower_ns=previous_earliest - start, gap_upper_ns=worst,
                coverage='rank_front_vision_local_proxy_only', complete=False)
