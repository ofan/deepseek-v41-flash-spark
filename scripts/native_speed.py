#!/usr/bin/env python3
"""Offline A/B/A screen only. No route, launch, drain or promotion privileges.

Feed three chronological JSON arms as a list. Each contains a common `pins`
map (including the *invariant* effective configuration, excluding the two
candidate toggles), `rank_sha256`, `native_ag`, `unpack8`, `calibration_ms`
(three 16-token warm TTFTs), `prefill` and `decode` lists. See the unit fixture
for sample fields. The parity hash identifies the actual deterministic oracle
output, not the sampled prose. Keep evidence and artifact manifests outside Git.
Timing reference: MiaAI-Lab/sparkDash e9504e532b8b1c865bfe8314ee25dedd45d860a2,
server/collectors/{PrefillBench,DecodeBench}.js. We require zero cached tokens,
three clean trials and no low-confidence adjustments. Caller must independently
verify pins, exact-path dispatch, sampling and admission; this cannot attest them.
"""
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


# UTF-8 user content before templating: sparkDash src/shared/llmPrompts.js,
# DECODE_PROSE_PROMPT at the revision above (C1 adds no request prefix).
PROSE_SHA256 = '3c40426dd4d293d122a2171772b81c010b724bc126608b30526859fa819d3bce'
# Effective numeric settings, after resolving rank options and environment.
# Activation format and routing are separate from stock packed expert weights.
NATIVE = dict.fromkeys(('DEC_FP4', 'DEC_GATE', 'WIDE_FP4', 'DEC_HADAMARD', 'FP4_MSE',
                        'PF_DENSE_FP4', 'PF_MOE_FP4', 'PF_MOE_AT_BF16', 'PF_MOE_BF16RS',
                        'WIDE_BF16RS', 'PF_IDX_PRUNE', 'GCOUPLE'), 0)
# There is no BATCH_EXACT selector in this Wave 5 tree. Do not invent
# a runtime attestation for Mia's different batching implementation.
NATIVE.update(PF_ATTN32=1, PF_AG_SPLIT=1, GSAMPLE=2, COPY=1, WIDE=64)
PINS = ('weights', 'tokenizer', 'template', 'frontend', 'fleet', 'clocks',
        'invariant_config', 'oracle_output', 'client')


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(x):
    require(type(x) is str and re.fullmatch('[0-9a-f]{64}', x), 'missing SHA-256')
    return x


def positive(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, 'bad interval')
    return x


def integer(x):
    require(type(x) is int and x >= 0, 'bad count')
    return x


def score(arms):
    require(type(arms) is list and len(arms) == 3, 'need A/B/A')
    base, trial, restored = arms
    pins = base['pins']
    for key in PINS:
        digest(pins[key])
    require(pins['profile'] == 'native-1214' and pins['tp'] == 4 and pins['slots'] == 16
            and pins['glp'] == 0 and pins['oea'] is False, 'not native TP4')
    flags = pins['effective']
    require(type(flags) is dict and all(type(flags[k]) in (int, float) and flags[k] == value for k, value in NATIVE.items())
            and not {'OEA', 'AWQ_SCALES', 'DEC_FP8_LAYERS'} & flags.keys(), 'lossy or unmatched flags')
    require(len({s['prompt_sha256'] for s in base['prefill']}) == 3, 'reuse of cold prompt')
    require(base['rank_sha256'] == restored['rank_sha256'], 'A not restored')
    for phase, arm in enumerate(arms):
        require(arm['pins'] == pins, 'configuration or oracle drift')
        digest(arm['rank_sha256'])
        for flag in ('native_ag', 'unpack8'):
            require(type(arm[flag]) is bool and (phase == 1 or not arm[flag]), 'invalid switch')
    require(trial['native_ag'] or trial['unpack8'], 'empty B')
    require((trial['rank_sha256'] != base['rank_sha256']) == trial['unpack8'], 'binary mismatch')
    rows, seen, prior, methods = [], set(), -1, set()
    for arm in arms:
        calibration = arm['calibration_ms']
        require(type(calibration) is list and len(calibration) == 3, 'calibration count')
        overhead = median(map(positive, calibration))
        raw, adjusted, decode = [], [], []
        for kind in ('prefill', 'decode'):
            require(len(arm[kind]) == 3, 'three trials required')
            for index, sample in enumerate(arm[kind]):
                ref = base[kind][index]
                require(digest(sample['prompt_sha256']) == ref['prompt_sha256'], 'prompt changed')
                require(digest(sample['trace_sha256']) not in seen, 'reused trace')
                seen.add(sample['trace_sha256'])
                start, first, last, end = (integer(sample[k]) for k in ('send_ns', 'first_ns', 'last_ns', 'end_ns'))
                require(prior < start < first <= last <= end, 'overlap or bad timestamps')
                prior = end
                require(sample['done'] is True and sample['error'] is None and sample['finish'] in ('stop', 'length')
                        and integer(sample['concurrency']) == 1 and integer(sample['cached_tokens']) == 0,
                        'incomplete, concurrent or cached')
                n = integer(sample['prompt_tokens'])
                m = integer(sample['completion_tokens'])
                require(n > 0 and n == ref['prompt_tokens'] and positive(sample['top_p']) == 1
                        and type(sample['temperature']) in (int, float), 'token or sampler drift')
                require(sample['finish'] != 'length' or m == sample['max_tokens'], 'truncated trace')
                if kind == 'prefill':
                    require(n == 65559 and 1 <= m <= 8 and sample['max_tokens'] == 8
                            and sample['temperature'] == 0 and sample['thinking'] is False, 'not cold 64K')
                    ttft = (first - start) / 1e6
                    raw.append(1000 * n / ttft)
                    if sample.get('server_prompt_ms') is not None or sample.get('server_prompt_n') is not None:
                        require(sample['server_prompt_n'] == n, 'server token mismatch')
                        ms = positive(sample['server_prompt_ms'])
                        require(ms <= ttft, 'server time exceeds TTFT')
                        methods.add('server')
                    else:
                        require(overhead <= 0.3 * ttft, 'low confidence calibration')
                        ms = max(ttft / 2, ttft - overhead)
                        methods.add('calibrated_ttft')
                    adjusted.append(1000 * n / ms)
                else:
                    require(last > first and sample['prompt_sha256'] == PROSE_SHA256, 'wrong C1 trace')
                    require(sample['workload'] == 'prose' and sample['temperature'] == 1
                            and sample['thinking'] is True and sample['reasoning_seen'] is True
                            and 128 <= m <= sample['max_tokens'] == 400, 'not sampled thinking prose')
                    decode.append((m - 1) * 1e9 / (last - first))
        rows.append(dict(raw_prefill=median(raw), prefill=median(adjusted), decode=median(decode)))
    require(len(methods) == 1, 'mixed prefill methods')
    wins = {k: rows[1][k] > max(t, rows[0][k], rows[2][k]) for k, t in
            [('prefill', 14894), ('decode', 100.2)]}
    return dict(method=methods.pop(), medians=rows, above_target_and_controls=wins,
                screen_pass=all(wins.values()), production_proof=False)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: native_speed.py ARMS.json')
    try:
        result = score(json.loads(Path(sys.argv[1]).read_text()))
    except (IndexError, KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        sys.exit(f'invalid evidence: {exc}')
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if result['screen_pass'] else 1)
