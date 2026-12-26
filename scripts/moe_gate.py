"""Offline E1/E2/E3/F3 parity and Q1 retention gate. Never contacts a model or a service."""

import argparse
import json
import math
import re
from pathlib import Path

LOCK = json.loads(
    (Path(__file__).resolve().parents[1] / "sources.lock.json").read_text()
)["flash_1214"]
EXACT_ARMS = ("E1", "E2", "E3")
PARITY_ARMS = (*EXACT_ARMS, "F3")
# Quality strata, not a dispatch rule. Short forced-separate probes must not
# inflate the long-context retention denominator.
LONG_MIN_TOKENS = 2521
FAMILIES = {"mmlu", "gpqa", "code", "tools", "needle"}
TRACE = re.compile(
    r"moe-trial rank=([0-3]) rows=([1-9][0-9]*) layer=([0-9]+) path=(base|E1|E2|E3|F3|Q1)"
    r"(?: down=([012]) fused=([01]))?"
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lower(k, n):
    # One-sided Clopper-Pearson. Assumes independent representative items.
    if not n:
        return None
    if k == 0:
        return 0.0
    if k == n:
        return 0.05 ** (1 / n)
    a, b = 0.0, 1.0
    coeff = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        for i in range(k, n + 1)
    ]
    for _ in range(52):
        p = (a + b) / 2
        u, v = math.log(p), math.log1p(-p)
        prob = math.fsum(
            math.exp(c + i * u + (n - i) * v) for i, c in enumerate(coeff, k)
        )
        if prob < 0.05:
            a = p
        else:
            b = p
    return a


def index(rows):
    out = {}
    for row in rows:
        key = row["id"]
        require(isinstance(key, str) and key and key not in out, "missing/duplicate id")
        out[key] = row
    return out


def report(rows):
    n = sum(r for r, c in rows)
    k = sum(r and c for r, c in rows)
    bound = lower(k, n)
    return {
        "tasks": len(rows),
        "original_correct": n,
        "candidate_correct": sum(c for r, c in rows),
        "retained": k,
        "lost": n - k,
        "recovered": sum(not r and c for r, c in rows),
        "retention": k / n if n else None,
        "lower95": bound,
    }


def check_trace(lines, tokens, arm, mask, *, dispatch=None, legacy=False):
    # Historical in-process reports only. CLI qualification always requires a
    # frozen plan AND the effective tuning recorded by all ranks, every layer.
    if legacy:
        require(dispatch is None and arm in ("E1", "E2", "Q1"), "invalid legacy trace")
        down = 0
    else:
        require(
            isinstance(dispatch, dict) and set(dispatch) == {"down", "chunks"},
            "missing or malformed dispatch plan",
        )
        down, chunks = dispatch["down"], dispatch["chunks"]
        require(type(down) is int and down in (0, 1, 2), "invalid combine mode")
        require(
            isinstance(chunks, list)
            and chunks
            and all(type(n) is int and n > 0 for n in chunks)
            and sum(chunks) == tokens,
            "invalid planned chunk sizes",
        )
    ranks = [[] for _ in range(4)]
    require(isinstance(lines, list), "missing trace")
    for line in lines:
        match = TRACE.fullmatch(line)
        require(match, "malformed dispatch")
        rank, m, layer, path, mode, fused = match.groups()
        require((mode is None) == legacy, "missing or mixed runtime tuning")
        if not legacy:
            require(int(mode) == down, "unexpected combine mode")
        ranks[int(rank)].append((int(m), int(layer), path, fused))
    rows = ranks[0]
    require(
        rows and len(rows) % 20 == 0 and all(r == rows for r in ranks),
        "rank mismatch or partial trace",
    )
    sizes = [row[0] for row in rows[::20]]
    require(
        sum(sizes) == tokens and (legacy or sizes == chunks), "unmatched chunk sequence"
    )
    active = 0
    for i, size in enumerate(sizes):
        # Independently cross-check the actual runtime decision. down_m affects
        # grouped W2 only. A forced separate/fused policy overrides auto size.
        expected_fused = down == 2 or (down == 0 and size * 6 * (256 + 576) <= 12 << 20)
        for layer in range(20):
            m, l, path, flag = rows[20 * i + layer]
            fused = expected_fused if legacy else bool(int(flag))
            require(
                (m, l, fused) == (size, layer, expected_fused),
                "inconsistent chunk, layer or fusion",
            )
            eligible = not fused and (arm in PARITY_ARMS or (mask >> layer) & 1)
            if arm == "F3" and size < 1024:
                eligible = False  # no register W2 for this shape
            require(
                path == (arm if eligible else "base"), "inconsistent encoder dispatch"
            )
            active += int(eligible)
    return active


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def evaluate(plan, ref, cand, arm, mask=0, *, require_runtime=False):
    require(
        type(mask) is int
        and (
            (arm in PARITY_ARMS and mask == 0) or (arm == "Q1" and 0 < mask < 1 << 20)
        ),
        "invalid arm or mask",
    )
    p, a, b = map(index, (plan, ref, cand))
    require(p.keys() == a.keys() == b.keys(), "task mismatch")
    require({x["family"] for x in p.values()} == FAMILIES, "incomplete suite")
    require(len({x["prompt_sha256"] for x in p.values()}) == len(p), "repeated prompt")
    require(len({x["glp"] for x in p.values()}) == 1, "mixed GLP")
    for side in (a, b):
        for field in ("build_sha256", "config_sha256"):
            require(
                len({x[field] for x in side.values()}) == 1, "mixed builds or profiles"
            )
    legacy = not require_runtime and not any("dispatch" in x for x in plan)
    if not legacy:
        require(
            all(isinstance(x.get("dispatch"), dict) for x in plan),
            "missing dispatch plan",
        )
        require(
            len({x["dispatch"]["down"] for x in plan}) == 1, "mixed combine policies"
        )
    active_layers = 0
    by_family = {f: [] for f in sorted(FAMILIES)}
    controls = []
    changes = []
    for key, task in p.items():
        require(
            task["split"] == "heldout" and task["glp"] in ("off", "0.75:1-39"),
            "split/profile",
        )
        require(
            task["tokenizer"] == LOCK["metadata_sha256"]["tokenizer.json"]
            and task["model"] == LOCK["model_revision"]
            and task["shards"] == LOCK["shard_hashes_sha256"],
            "checkpoint",
        )
        require(
            task["sampling"] == "greedy"
            and task["thinking"] in ("off", "on")
            and all(
                type(task[h]) is int and task[h] > 0
                for h in ("max_tokens", "input_tokens")
            ),
            "policy",
        )
        for h in ("prompt_sha256", "dataset_sha256", "grader_sha256"):
            require(digest(task[h]), "invalid task hash")
        x, y = a[key], b[key]
        for r in (x, y):
            require(all(r[t] == v for t, v in task.items()), "unmatched condition")
            require(
                type(r["cached_tokens"]) is int
                and r["cached_tokens"] == 0
                and r["status"] == "complete"
                and type(r["passed"]) is bool,
                "incomplete receipt",
            )
            for h in ("build_sha256", "config_sha256", "output_sha256"):
                require(digest(r[h]), "invalid receipt hash")
        require(
            x["build_sha256"] != y["build_sha256"]
            and y["mode"] == arm
            and type(y["mask"]) is int
            and y["mask"] == mask,
            "candidate identity",
        )
        if arm in PARITY_ARMS:
            require(
                x["mode"] == ("fast" if arm == "F3" else "exact")
                and x["config_sha256"] == y["config_sha256"],
                f"unmatched {arm} runtime",
            )
            if x["output_sha256"] != y["output_sha256"] or x["passed"] != y["passed"]:
                changes.append(key)
        else:
            require(
                x["mode"] == ("official" if task["glp"] == "off" else "matched-native"),
                "wrong reference",
            )
        active = check_trace(
            y["trace"],
            task["input_tokens"],
            arm,
            mask,
            dispatch=task.get("dispatch"),
            legacy=legacy,
        )
        long_input = task["input_tokens"] >= LONG_MIN_TOKENS
        require(not long_input or active > 0, "no candidate path on long input")
        active_layers += active
        group = by_family[task["family"]] if long_input else controls
        group.append((x["passed"], y["passed"]))
    results = {f: report(rr) for f, rr in by_family.items()}
    require(
        controls and all(x["original_correct"] > 0 for x in results.values()),
        "need short control and long reference passes per family",
    )
    pooled = report([item for group in by_family.values() for item in group])
    return {
        "reference": next(iter(a.values()))["mode"],
        "arm": arm,
        "mask": mask,
        "runtime_verified": not legacy,
        "active_chunk_layers_per_rank": active_layers,
        "controls": report(controls),
        "long_by_family": results,
        "long_only": pooled,
        "parity_failures": changes if arm in PARITY_ARMS else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*PARITY_ARMS, "Q1"))
    for name in ("plan", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mask", type=lambda s: int(s, 0), default=0)
    parser.add_argument("--target", type=int, choices=(98, 99), default=98)
    opts = parser.parse_args()
    try:
        data = [
            [json.loads(s) for s in path.read_text().splitlines()]
            for path in (opts.plan, opts.reference, opts.candidate)
        ]
        result = evaluate(*data, opts.arm, opts.mask, require_runtime=True)
    except (OSError, KeyError, TypeError, ValueError) as e:
        parser.error(str(e))
    ok = (
        not result["parity_failures"]
        if opts.arm in PARITY_ARMS
        else result["long_only"]["lower95"] >= opts.target / 100
    )
    print(json.dumps(dict(result, gate_passed=ok), indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
