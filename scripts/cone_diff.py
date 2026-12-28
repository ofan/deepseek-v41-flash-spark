"""Offline comparison of one serial, active exact/cone/exact TP4 probe.

Supply the three private collector JSON receipts, in order. No server access.
Exit 0 for matched observations, 1 for divergence, 2 for invalid evidence.
"""

import argparse
import json
import re
from pathlib import Path

from moe_gate import digest, require
from native_cone_gate import check_trace, chunks, cut
from prepare_cone_pool import parse, sha


RECORD = re.compile(
    r"cone-diff-v1 rank=([0-3]) start=([0-9]+) rows=([0-9]+) layer=(-?[0-9]+) "
    r"tensor=([a-z_]+) bytes=([0-9]+) sha256=([0-9a-f]{64})"
)
BIND = ("build_sha256", "config_sha256", "request_sha256", "prompt_sha256")


def inventory(parts, glp):
    """Expected observations in causal comparison order, not stderr interleave order."""
    for start, rows in parts:

        def tensor(layer, name, size, ranks=range(4)):
            for r in ranks:
                yield (start, rows, layer, name, r), size

        if not start and glp != "off":
            yield from tensor(-1, "directions", 40 * 5120 * 4)
        yield from tensor(-1, "ids", rows * 4)
        for name, width in [
            ("pool", 256),
            ("pool_sc", 32),
            ("keys", 64),
            ("keys_sc", 4),
        ]:
            yield from tensor(20, name, rows * width)
    # Only the final sample boundary, not every chunk or the decode tail.
    owner = (rows - 1) // (((rows + 3) // 4 + 7) // 8 * 8)
    for layer in range(40):
        yield from tensor(layer, "ring", 128 * 512)
        yield from tensor(layer, "ring_sc", 128 * 16)
        if layer < 20:
            continue
        if layer % 4 == 0:
            yield from tensor(layer, "index", 512 * 4)
        yield from tensor(layer, "experts", 6 * 4)
        yield from tensor(layer, "weights", 6 * 4)
        yield from tensor(
            layer, "hidden", 5120 * 2 * (1 if layer == 39 else 4), [owner]
        )
    yield from tensor(40, "logits", 32320 * 4)


def read_leg(leg, mode, task, expected):
    n = task["input_tokens"]
    require(
        leg["mode"] == mode
        and type(leg["input_tokens"]) is int
        and leg["input_tokens"] == n
        and leg["family"] == task["family"],
        "probe mismatch",
    )
    require(
        leg["status"] == "complete"
        and leg["finish"] in ("stop", "tool_calls")
        and type(leg["cached_tokens"]) is int
        and leg["cached_tokens"] == 0
        and type(leg["completion_tokens"]) is int
        and 0 < leg["completion_tokens"] <= 1048576 - n
        and digest(leg["output_sha256"]),
        "not cold/complete",
    )
    group = leg["invocation_ids"]
    require(
        isinstance(group, list)
        and len(group) == 4
        and all(isinstance(x, str) and x.strip() == x and x for x in group),
        "TP4 invocation",
    )
    require(isinstance(leg["trace"], list), "trace")
    arms, dispatch, hashes = [], [], {}
    for line in leg["trace"]:
        require(isinstance(line, str), "record")
        if line.startswith("native-cone "):
            dispatch.append(line)
        elif line.startswith("cone-arm-v1 "):
            arms.append(line)
        else:
            m = RECORD.fullmatch(line)
            require(m is not None, "malformed fingerprint")
            rank, start, rows, layer, name, size, value = m.groups()
            key = (int(start), int(rows), int(layer), name, int(rank))
            require(
                key not in hashes and expected.get(key) == int(size),
                "duplicate/unexpected size or key",
            )
            hashes[key] = value
    image = int(task["family"] == "vision")
    require(
        sorted(arms)
        == [f"cone-arm-v1 rank={r} glp={leg['glp']} image={image}" for r in range(4)],
        "arm or image",
    )
    check_trace(dispatch, task, mode == "cone")
    require(hashes.keys() == expected.keys(), "missing observations")
    return hashes


def evaluate(legs):
    require(len(legs) == 3, "three legs required")
    a, b, c = legs
    n = a["input_tokens"]
    require(
        type(n) is int and 128 <= n < 1048576 and a["family"] in ("text", "vision"),
        "probe",
    )
    require(a["glp"] in ("off", "0.75"), "arm")
    task = {"id": "probe", "family": a["family"], "input_tokens": n}
    parts = list(chunks(n, a["family"] == "vision"))
    boundary = cut(task)
    require(boundary > 0, "inactive cone")
    expected = dict(inventory(parts, a["glp"]))
    states = []
    for leg, mode in zip(legs, ("exact", "cone", "exact")):
        require(
            all(digest(leg[k]) and leg[k] == a[k] for k in BIND)
            and leg["glp"] == a["glp"],
            "unmatched input/build/config",
        )
        states.append(read_leg(leg, mode, task, expected))
    require(
        len({x for leg in legs for x in leg["invocation_ids"]}) == 12,
        "reused invocation",
    )
    info = dict(
        input_tokens=n,
        cut=boundary,
        glp=a["glp"],
        family=a["family"],
        observations_per_leg=len(expected),
    )
    for index, status in [(2, "unstable_exact"), (1, "divergence")]:
        for key in expected:
            if states[0][key] != states[index][key]:
                start, rows, layer, name, rank = key
                return dict(
                    info,
                    status=status,
                    first=dict(
                        start=start, rows=rows, layer=layer, tensor=name, rank=rank
                    ),
                )
        if any(
            a[k] != legs[index][k]
            for k in ("output_sha256", "completion_tokens", "finish")
        ):
            return dict(info, status=status, first=dict(tensor="completion"))
    # Even identical legs are not evidence if replicas disagree on replicated data.
    for (start, rows, layer, name, rank), value in states[0].items():
        if name not in ("logits", "hidden"):
            require(
                states[0][start, rows, layer, name, 0] == value, "rank disagreement"
            )
    return dict(info, status="matched_observations")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("legs", nargs=3, type=Path)
    try:
        data = [p.read_bytes() for p in cli.parse_args().legs]
        result = evaluate([parse(raw) for raw in data])
        result["receipts_sha256"] = [sha(raw) for raw in data]
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        OSError,
    ):
        print(json.dumps({"status": "invalid_evidence"}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "matched_observations" else 1


if __name__ == "__main__":
    raise SystemExit(main())
