"""Offline two-arm native-active qualification; consumes receipts, never runs inference.

Each effective profile must additionally contain vector: null for off,
and the sources.lock.json optional_glp39_sha256 for the enabled arm. This is a
collector assertion, not proof that a vector was loaded at runtime.
"""

import argparse
import json
from pathlib import Path

import native_active_gate as gate
from native_replay_gate import fingerprint
from prepare_cone_pool import parse, sha
from moe_gate import digest

ARMS = ("off", "0.75:1-39")
VECTOR = json.loads(
    (Path(__file__).resolve().parents[1] / "sources.lock.json").read_text()
)["optional_glp39_sha256"]
STATS = (
    "tasks",
    "original_correct",
    "candidate_correct",
    "retained",
    "lost",
    "recovered",
    "retention",
    "lower95",
)


def qualify(parent, pool, pin, arms):
    """Evaluate byte snapshots; no input content or exception text is emitted."""
    receipt = {
        "schema": "cone-retention-v1",
        "status": "blocked_incomplete",
        "arms": {a: {"status": "blocked_incomplete"} for a in ARMS},
        "scope": "offline receipt screen only; not production approval",
    }
    try:
        if not digest(pin) or sha(pool) != pin:
            raise ValueError("pool pin")
        plans = [parse(arms[a][0]) for a in ARMS]
        legs = [[parse(x) for x in arms[a][1:]] for a in ARMS]
        if any(len(x) != 3 for x in legs):
            raise ValueError("legs")
        common = [
            {k: v for k, v in p.items() if k not in ("glp", "config_sha256")}
            for p in plans
        ]
        if fingerprint(common[0]) != fingerprint(common[1]):
            raise ValueError("plan mismatch")
        profiles, ids = [], []
        for arm, plan, runs in zip(ARMS, plans, legs):
            if plan["glp"] != arm:
                raise ValueError("arm")
            for run in runs:
                profile = run["profile"]
                if profile["glp"] != arm or profile["vector"] != (
                    None if arm == "off" else VECTOR
                ):
                    raise ValueError("vector")
                profiles.append(
                    {
                        k: v
                        for k, v in profile.items()
                        if k not in ("glp", "vector", "exact")
                    }
                )
                group = run["invocation_ids"]
                if (
                    not isinstance(group, list)
                    or len(group) != 4
                    or any(
                        not isinstance(x, str) or not x or x.strip() != x for x in group
                    )
                ):
                    raise ValueError("invocations")
                ids.extend(group)
        if len(set(ids)) != 24 or len({fingerprint(p) for p in profiles}) != 1:
            raise ValueError("cross-arm identity")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
        receipt["status"] = "blocked_invalid_binding"
        return receipt

    receipt["binding"] = {
        "parent_sha256": sha(parent),
        "pool_sha256": sha(pool),
        "common_plan_sha256": fingerprint(common[0]),
        "normalized_profile_sha256": fingerprint(profiles[0]),
        "vector": VECTOR,
        "inputs": {
            a: {
                "plan_sha256": sha(arms[a][0]),
                "leg_sha256": [sha(x) for x in arms[a][1:]],
            }
            for a in ARMS
        },
    }
    for arm, plan, runs in zip(ARMS, plans, legs):
        try:
            result = gate.evaluate(parent, pool, pin, plan, *runs)
            if (
                result["glp"] != arm
                or result["plan_sha256"] != fingerprint(plan)
                or type(result["gate_passed"]) is not bool
            ):
                raise ValueError("gate identity")
            # Explicit allowlist: never expose gate task IDs, traces, or errors.
            stats = {k: result["new_active_only"][k] for k in STATS}
            if any(type(v) not in (int, float, type(None)) for v in stats.values()):
                raise ValueError("invalid aggregate")
            receipt["arms"][arm] = {
                "regression_passed": result["regression_passed"],
                "new_active_passed": result["new_active_passed"],
                "base_gate_passed": result["base_gate_passed"],
                "counts": {
                    k: len(result[k])
                    for k in (
                        "changed_outputs",
                        "changed_grades",
                        "probe_logprob_changes",
                        "functional_failures",
                    )
                },
                "status": "passed" if result["gate_passed"] else "failed",
                "new_active_only": stats,
            }
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ):
            receipt["arms"][arm] = {"status": "blocked_incomplete_or_invalid"}
    statuses = [receipt["arms"][a]["status"] for a in ARMS]
    receipt["status"] = (
        "blocked_incomplete_or_invalid"
        if "blocked_incomplete_or_invalid" in statuses
        else "blocked_failed"
        if "failed" in statuses
        else "passed"
    )
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "pool"):
        cli.add_argument(name, type=Path)
    cli.add_argument("pool_sha256")
    for prefix in ("off", "glp"):
        for name in ("plan", "exact", "cone", "repeat"):
            cli.add_argument(prefix + "_" + name, type=Path)
    args = cli.parse_args()
    try:
        parent, pool = args.parent.read_bytes(), args.pool.read_bytes()
        arms = {
            arm: [
                getattr(args, prefix + "_" + n).read_bytes()
                for n in ("plan", "exact", "cone", "repeat")
            ]
            for arm, prefix in zip(ARMS, ("off", "glp"))
        }
        result = qualify(parent, pool, args.pool_sha256, arms)
    except OSError:
        result = {
            "schema": "cone-retention-v1",
            "status": "blocked_incomplete",
            "arms": {a: {"status": "blocked_incomplete"} for a in ARMS},
        }
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return (
        0
        if result["status"] == "passed"
        else 1
        if result["status"] == "blocked_failed"
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
