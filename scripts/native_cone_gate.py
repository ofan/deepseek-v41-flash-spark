"""Offline cold exact/cone/exact regression screen. Never accepts replay128 traces."""

import argparse
import json
import math
from pathlib import Path

from moe_gate import FAMILIES, digest, index, report, require
from native_replay_gate import (
    CONTROLS,
    NATIVE,
    UNSET,
    chunks,
    fingerprint,
    unique,
    validate_plan,
)

from prepare_cone_pool import BUDGET, TRIAL, parse, sha


def cut(task):
    # Independent of the engine policy: walk backwards from the sampled chunk
    # until the full 20-layer predecessor interval has been covered.
    parts = list(chunks(task["input_tokens"], task["family"] == "vision"))
    needed = 1 + 20 * 127
    for start, rows in reversed(parts):
        needed -= rows
        if needed <= 0:
            return start
    return 0


def check_trace(lines, task, candidate):
    parts = list(chunks(task["input_tokens"], task["family"] == "vision"))
    first = cut(task) if candidate else 0
    require(
        isinstance(lines, list) and len(lines) == len(parts) * 4, "partial/extra trace"
    )
    for rank in range(4):
        prefix = f"native-cone rank={rank} "
        actual = [
            line for line in lines if isinstance(line, str) and line.startswith(prefix)
        ]
        expected = [
            f"{prefix}start={s} rows={m} prefix={int(s < first)} "
            f"reset={int(0 < first == s)} sample={int(i == len(parts) - 1)} native=1"
            for i, (s, m) in enumerate(parts)
        ]
        require(actual == expected, f"{task['id']}: rank {rank} cone dispatch")


def validate(plan, pool_bytes):
    pool = parse(pool_bytes)
    require(
        plan["pool_sha256"] == sha(pool_bytes)
        and pool["trial"] == TRIAL
        and pool["thinking_max_tokens"] == BUDGET
        and digest(pool["parent_pool_sha256"]),
        "wrong pool",
    )
    for key in ("model", "shards", "tokenizer", "sampling", "target", "tasks"):
        require(fingerprint(plan[key]) == fingerprint(pool[key]), f"pool drift: {key}")
    tasks = validate_plan(plan)
    for t in tasks.values():
        require(
            digest(t["request_sha256"])
            and (t["thinking"] != "on" or t["max_tokens"] == BUDGET),
            "budget policy",
        )
    require(any(cut(t) for t in tasks.values()), "no active decoder cuts")
    return tasks


def validate_leg(plan, tasks, leg, mode):
    require(
        leg["mode"] == mode
        and leg["plan_sha256"] == fingerprint(plan)
        and all(leg[k] == plan[k] for k in ("build_sha256", "config_sha256")),
        "wrong run",
    )
    profile = leg["profile"].copy()
    require(
        profile.pop("exact") is (mode == "exact")
        and profile["trial"] == TRIAL
        and profile["glp"] == plan["glp"]
        and fingerprint(profile) == plan["config_sha256"],
        "profile drift",
    )
    require(
        UNSET.isdisjoint(profile)
        and all(type(profile[k]) is int and profile[k] == v for k, v in NATIVE.items()),
        "non-native settings",
    )
    args = profile["rank_args"]
    require(
        "--no-spec" in args
        and "--no-graphs" in args
        and "--spec" not in args
        and "--exact" not in args,
        "rank policy",
    )
    for argv, flag, value in [
        (args, "--mode", "serve"),
        (args, "--max-ctx", "1048576"),
        (args, "--disk-gib", "0"),
        (args, "--keep-gib", "0"),
        (args, "--prefill-rows", "8192"),
        (args, "--small-rows", "8"),
        (profile["front_args"], "--thinking-reserve", "0"),
    ]:
        require(
            argv.count(flag) == 1
            and argv[argv.index(flag) + 1 : argv.index(flag) + 2] == [value],
            flag,
        )
    front = profile["front_args"]
    require(
        front.count("--max-tokens") == 1
        and int(front[front.index("--max-tokens") + 1])
        >= max(t["max_tokens"] for t in tasks.values()),
        "frontend cap",
    )
    rows = index(leg["rows"])
    require(list(rows) == list(tasks), "incomplete or reordered run")
    for key, t in tasks.items():
        r = rows[key]
        require(
            r["task_sha256"] == fingerprint(t)
            and r["prompt_sha256"] == t["prompt_sha256"]
            and r["request_sha256"] == t["request_sha256"]
            and type(r["input_tokens"]) is int
            and r["input_tokens"] == t["input_tokens"],
            f"{key}: input mismatch",
        )
        require(
            type(r["cached_tokens"]) is int
            and r["cached_tokens"] == 0
            and r["status"] == "complete"
            and r["finish"] in ("stop", "tool_calls")
            and type(r["passed"]) is bool
            and digest(r["output_sha256"])
            and type(r["completion_tokens"]) is int
            and 0 < r["completion_tokens"] <= t["max_tokens"],
            f"{key}: noncold or incomplete",
        )
        if r["passed"]:
            require(
                (r["finish"] == "tool_calls") == (t["family"] == "tools"),
                "invalid finish",
            )
        if t["family"] == "probe":
            probs = r["logprobs"]
            require(
                isinstance(probs, list)
                and 0 < len(probs) <= r["completion_tokens"]
                and all(
                    type(p) in (float, int) and math.isfinite(p) and p <= 0
                    for p in probs
                ),
                "probe logprobs",
            )
        check_trace(r["trace"], t, mode == "cone")
    return rows


def evaluate(plan, pool_bytes, first, candidate, repeat):
    tasks = validate(plan, pool_bytes)
    runs = first, candidate, repeat
    ids = [r["invocation_ids"] for r in runs]
    require(
        all(isinstance(group, list) and len(group) == 4 for group in ids)
        and all(isinstance(x, str) and x.strip() for group in ids for x in group)
        and len({x for group in ids for x in group}) == 12,
        "need three fresh TP4 runs",
    )
    a, b, c = [
        validate_leg(plan, tasks, r, mode)
        for r, mode in zip(runs, ("exact", "cone", "exact"))
    ]
    families = {k: [] for k in sorted(FAMILIES)}
    active, changes, grades, probes, failures = [], [], [], [], []
    for key, t in tasks.items():
        x, y, z = a[key], b[key], c[key]
        fields = ("output_sha256", "completion_tokens", "finish", "passed", "logprobs")
        require(
            all(x.get(k) == z.get(k) for k in fields), f"{key}: unstable exact controls"
        )
        if any(x[k] != y[k] for k in fields[:3]):
            changes.append(key)
        if x["passed"] != y["passed"]:
            grades.append(key)
        if t["family"] == "probe" and x["logprobs"] != y["logprobs"]:
            probes.append(key)
        if t["family"] in CONTROLS | {"needle", "tools"} and not (
            x["passed"] and y["passed"]
        ):
            failures.append(key)
        if t["family"] in families:
            pair = x["passed"], y["passed"]
            families[t["family"]].append(pair)
            if cut(t):
                active.append(pair)
    by_family = {k: report(v) for k, v in families.items()}
    require(
        all(v["original_correct"] for v in by_family.values()),
        "no reference pass in a family",
    )
    pooled = report([pair for items in families.values() for pair in items])
    active_report = report(active)
    target = plan["target"] / 100
    active_ok = (active_report["lower95"] or 0) >= target
    ok = pooled["lower95"] >= target and not (changes or grades or probes or failures)
    return {
        "glp": plan["glp"],
        "plan_sha256": fingerprint(plan),
        "long_by_family": by_family,
        "long_only": pooled,
        "cut_active_only": active_report,
        "active_retention_passed": active_ok,
        "gate_passed": ok and active_ok,
        "changed_outputs": changes,
        "changed_grades": grades,
        "probe_logprob_changes": probes,
        "functional_failures": failures,
        "regression_passed": ok,
        "scope": "regression only; not independent task retention or deployment approval",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pool", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("legs", nargs="*", type=Path)
    args = cli.parse_args()
    try:
        require(len(args.legs) in (0, 3), "provide zero or three legs")
        raw = args.pool.read_bytes()
        plan, *legs = [
            json.loads(p.read_bytes(), object_pairs_hook=unique)
            for p in [args.plan, *args.legs]
        ]
        if not legs:
            tasks = validate(plan, raw)
            print(
                json.dumps(
                    {
                        "tasks": len(tasks),
                        "active": sum(bool(cut(t)) for t in tasks.values()),
                        "plan_sha256": fingerprint(plan),
                        "qualification": "not run",
                    }
                )
            )
            return 0
        result = evaluate(plan, raw, *legs)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        AttributeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
