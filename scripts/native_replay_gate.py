"""Offline A/R/A qualification of native ordered MoE with 128-row decoder replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from moe_gate import FAMILIES, LOCK, LONG_MIN_TOKENS, digest, index, report, require

CONTROLS = {"probe", "json", "vision"}
BOUNDARIES = {127, 128, 129, 130, 8195}


# Minimal overlay on the frozen native profile, never a complete launch command.
# Use resolved effective values (including defaults), not a raw shell string.
NATIVE = {
    "prefill_rows": 8192,
    "small_rows": 8,
    "DSGB10_REUSE_EXACT": 1,
    "DSGB10_CED_PYRAMID": 0,
    "DSGB10_CED_MIN_SKIP": 0,
    "DSGB10_PF_MOE_DET": 1,
    "DSGB10_PF_MOE_AT": 0,
    "DSGB10_PF_MOE_AT_BF16": 0,
    "DSGB10_PF_MOE_BF16RS": 0,
    "DSGB10_PF_MOE_FP4": 0,
    "DSGB10_PF_DENSE_FP4": 0,
    "DSGB10_PF_WOA_FP8": 0,
    "DSGB10_PF_IDX_PRUNE": 0,
    "DSGB10_PF_DP": 1,
    "DSGB10_PF_ATTN32": 1,
    "DSGB10_PF_SH": 1,
    "DSGB10_PF_AG_SLICES": 1,
    "DSGB10_DEC_FP4": 0,
    "DSGB10_DEC_GATE": 0,
    "DSGB10_DEC_HADAMARD": 0,
    "DSGB10_DRAFT_FP4": 0,
    "DSGB10_WIDE_FP4": 0,
    "DSGB10_WIDE_BF16RS": 0,
    "DSGB10_WIDE_WOA_FP8": 0,
}
# OEA is a tuple-valued option: setting the literal string "0" is not disabling it.
UNSET = {
    "DSGB10_OEA",
    "DSGB10_WIDE_OEA",
    "DSGB10_AWQ_SCALES",
    "DSGB10_PF_IDX_TOPK_SCHED",
    "DSGB10_PF_FP8_LAYERS",
}


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def chunks(n, image=False):
    # Cold serial serve, small_rows=8, REUSE_EXACT=1. A text checkpoint samples
    # at the last even boundary, BEFORE the 1-2 exact step rows. Spans bypass it.
    pe = (n - 1) & ~1
    end = pe if not image and pe >= 128 else n
    for start in range(0, end, 8192):
        yield start, min(end - start, 8192)


def check_trace(lines, task, replay):
    n = task["input_tokens"]
    ced = replay and n >= 128
    parts = list(chunks(n, task["family"] == "vision"))
    require(
        isinstance(lines, list) and len(lines) == 4 * len(parts), "partial/extra trace"
    )
    # Ranks may interleave but each individual stream must be in order.
    for rank in range(4):
        prefix = f"native-replay rank={rank} "
        actual = [
            line for line in lines if isinstance(line, str) and line.startswith(prefix)
        ]
        expected = []
        for i, (start, rows) in enumerate(parts):
            sample = i == len(parts) - 1
            width = 128 if ced and sample else 0
            expected.append(
                f"{prefix}start={start} rows={rows} ced={int(ced)} "
                f"sample={int(sample)} replay={width} native=1"
            )
        require(
            actual == expected, f"{task['id']}: rank {rank} replay dispatch mismatch"
        )


def validate_plan(plan):
    require(
        plan["model"] == LOCK["model_revision"]
        and plan["shards"] == LOCK["shard_hashes_sha256"]
        and plan["tokenizer"] == LOCK["metadata_sha256"]["tokenizer.json"],
        "checkpoint",
    )
    require(
        plan["glp"] in ("off", "0.75:1-39")
        and plan["sampling"] == "greedy"
        and type(plan["target"]) is int
        and plan["target"] in (98, 99),
        "policy",
    )
    require(
        digest(plan["build_sha256"]) and digest(plan["config_sha256"]),
        "unfrozen build/profile",
    )
    tasks = index(plan["tasks"])
    for field in ("item_sha256", "prompt_sha256"):
        require(
            len({t[field] for t in tasks.values()}) == len(tasks), f"repeated {field}"
        )
    for t in tasks.values():
        for field in (
            "item_sha256",
            "prompt_sha256",
            "dataset_sha256",
            "grader_sha256",
        ):
            require(digest(t[field]), f"invalid {field}")
        n, limit = t["input_tokens"], t["max_tokens"]
        require(
            type(n) is int
            and type(limit) is int
            and n > 8
            and limit > 0
            and n + limit <= 1048576,
            "context budget",
        )
        control = t["family"] in CONTROLS
        require(
            (control and t["split"] == "control")
            or (
                t["family"] in FAMILIES
                and t["split"] == "heldout"
                and n >= LONG_MIN_TOKENS
            ),
            "invalid split or short held-out input",
        )
        require(t["thinking"] in ("off", "on"), "thinking policy")
    require(
        {t["family"] for t in tasks.values()} == FAMILIES | CONTROLS, "missing family"
    )
    require(
        BOUNDARIES
        <= {t["input_tokens"] for t in tasks.values() if t["family"] == "probe"},
        "missing boundary probes",
    )
    require(
        sum(t["family"] == "vision" and t["input_tokens"] > 128 for t in tasks.values())
        >= 2,
        "need two replay-active images",
    )
    require(
        any(
            t["family"] == "needle" and t["input_tokens"] >= 64000
            for t in tasks.values()
        ),
        "missing long needle",
    )
    require(
        {t["thinking"] for t in tasks.values() if t["family"] in FAMILIES}
        == {"on", "off"},
        "need both thinking modes on held-out tasks",
    )
    return tasks


def validate_leg(plan, tasks, leg, mode):
    require(
        leg["plan_sha256"] == fingerprint(plan) and leg["mode"] == mode,
        "wrong plan or mode",
    )
    require(
        leg["build_sha256"] == plan["build_sha256"]
        and leg["config_sha256"] == plan["config_sha256"],
        "not a single-variable pair",
    )
    require(isinstance(leg["profile"], dict), "invalid profile")
    profile = dict(leg["profile"])
    require(profile.pop("exact") is (mode == "exact"), "wrong exact flag")
    require(
        profile["glp"] == plan["glp"] and fingerprint(profile) == plan["config_sha256"],
        "unmatched effective profile",
    )
    require(
        UNSET.isdisjoint(profile)
        and all(type(profile[k]) is int and profile[k] == v for k, v in NATIVE.items()),
        "not the native replay policy",
    )
    rows = index(leg["rows"])
    require(list(rows) == list(tasks), "incomplete or reordered run")
    for key, task in tasks.items():
        r = rows[key]
        require(
            r["task_sha256"] == fingerprint(task)
            and r["prompt_sha256"] == task["prompt_sha256"]
            and type(r["input_tokens"]) is int
            and r["input_tokens"] == task["input_tokens"],
            f"{key}: unmatched task",
        )
        require(
            type(r["cached_tokens"]) is int
            and r["cached_tokens"] == 0
            and r["status"] == "complete"
            and r["finish"] in ("stop", "tool_calls")
            and type(r["passed"]) is bool
            and digest(r["output_sha256"])
            and type(r["completion_tokens"]) is int
            and 0 < r["completion_tokens"] <= task["max_tokens"],
            f"{key}: noncold or incomplete output",
        )
        if r["passed"]:
            require(
                (r["finish"] == "tool_calls") == (task["family"] == "tools"),
                "invalid finish",
            )
        if task["family"] == "probe":
            probs = r["logprobs"]
            require(
                isinstance(probs, list)
                and 0 < len(probs) <= r["completion_tokens"]
                and all(
                    type(p) in (float, int) and math.isfinite(p) and p <= 0
                    for p in probs
                ),
                "missing or invalid probe logprobs",
            )
        check_trace(r["trace"], task, mode == "replay128")
    return rows


def evaluate(plan, first, replay, repeat):
    tasks = validate_plan(plan)
    runs = (first, replay, repeat)
    ids = [r["invocation_ids"] for r in runs]
    require(
        all(isinstance(group, list) and len(group) == 4 for group in ids)
        and all(isinstance(x, str) and x.strip() for group in ids for x in group)
        and len({x for group in ids for x in group}) == 12,
        "need three fresh TP4 runs",
    )
    a, b, c = [
        validate_leg(plan, tasks, leg, mode)
        for leg, mode in zip(runs, ("exact", "replay128", "exact"))
    ]
    groups = {family: [] for family in sorted(FAMILIES)}
    changes, losses, violations, probability_changes, grade_changes = [], [], [], [], []
    for key, t in tasks.items():
        x, y, z = a[key], b[key], c[key]
        fields = ("output_sha256", "completion_tokens", "finish", "passed", "logprobs")
        require(
            all(x.get(k) == z.get(k) for k in fields), f"{key}: unstable exact controls"
        )
        same = all(x[k] == y[k] for k in fields[:3])
        if not same:
            changes.append(key)
        if x["passed"] != y["passed"]:
            grade_changes.append(key)
        if x["passed"] and not y["passed"]:
            losses.append(key)
        if t["family"] == "probe" and x["logprobs"] != y["logprobs"]:
            probability_changes.append(key)
        if t["family"] in FAMILIES:
            groups[t["family"]].append((x["passed"], y["passed"]))
        if t["family"] in CONTROLS | {"tools", "needle"} and not (
            x["passed"] and y["passed"]
        ):
            violations.append(key)
        # Below threshold the engine must do identical work, including sampling.
        if t["input_tokens"] < 128 and (not same or key in probability_changes):
            violations.append(key)
    families = {name: report(items) for name, items in groups.items()}
    require(
        all(r["original_correct"] for r in families.values()),
        "no reference pass in a family",
    )
    pooled = report([item for items in groups.values() for item in items])
    retention = pooled["lower95"] >= plan["target"] / 100
    return {
        "plan_sha256": fingerprint(plan),
        "glp": plan["glp"],
        "target": plan["target"],
        "long_only": pooled,
        "long_by_family": families,
        "lost_ids": losses,
        "changed_grades": grade_changes,
        "functional_failures": sorted(set(violations)),
        "changed_outputs": changes,
        "probe_logprob_changes": probability_changes,
        "retention_passed": retention,
        "observed_output_parity": not changes,
        "gate_passed": retention
        and not violations
        and not grade_changes
        and not changes
        and not probability_changes,
    }


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument(
        "legs", nargs="*", type=Path, help="exact replay128 exact-repeat, in order"
    )
    args = cli.parse_args()
    try:
        require(len(args.legs) in (0, 3), "supply a plan alone or all three legs")
        plan, *legs = [
            json.loads(p.read_text(), object_pairs_hook=unique)
            for p in [args.plan, *args.legs]
        ]
        if not legs:
            tasks = validate_plan(plan)
            print(
                json.dumps(
                    {
                        "plan_sha256": fingerprint(plan),
                        "tasks": len(tasks),
                        "qualification": "not run",
                    }
                )
            )
            return 0
        result = evaluate(plan, *legs)
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
