"""Require the unchanged three-leg cone gate AND retention on new active MCQs alone."""

import argparse
import json
from collections import Counter
from pathlib import Path

import native_cone_gate as cone
from moe_gate import report, require
from prepare_cone_active import LENGTHS, PARENT, QUOTAS, check_content
from prepare_cone_pool import parse, sha


def panel(pool, parent):
    require(sha(parent) == pool["parent_pool_sha256"] == PARENT, "parent pin")
    prior = parse(parent)["tasks"]
    require(pool["tasks"][: len(prior)] == prior, "regression prefix changed")
    new = pool["tasks"][len(prior) :]
    expected = Counter(
        {
            (family, n, mode): count // (2 * len(LENGTHS))
            for family, count in QUOTAS.items()
            for n in LENGTHS
            for mode in ("on", "off")
        }
    )
    require(
        pool["target"] == 99
        and len(new) == sum(QUOTAS.values())
        and Counter((t["family"], t["input_tokens"], t["thinking"]) for t in new)
        == expected,
        "active coverage",
    )
    require(all(cone.cut(t) > 0 for t in new), "fallback in extension")
    check_content(pool)
    return [t["id"] for t in new]


def score(ids, first, candidate):
    reference = cone.index(first["rows"])
    trial = cone.index(candidate["rows"])
    stats = report([(reference[k]["passed"], trial[k]["passed"]) for k in ids])
    passed = (
        stats["original_correct"] >= 299
        and not stats["lost"]
        and stats["lower95"] >= 0.99
    )
    return stats, passed


def evaluate(parent, raw, pin, plan, first, candidate, repeat):
    require(sha(raw) == pin, "frozen pool pin")
    ids = panel(parse(raw), parent)
    result = cone.evaluate(plan, raw, first, candidate, repeat)
    stats, passed = score(ids, first, candidate)
    result.update(
        new_active_only=stats,
        new_active_passed=passed,
        base_gate_passed=result["gate_passed"],
        gate_passed=result["gate_passed"] and passed,
    )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("pool", type=Path)
    cli.add_argument("pool_sha256")
    cli.add_argument("plan", type=Path)
    cli.add_argument("legs", nargs=3, type=Path)
    args = cli.parse_args()
    try:
        result = evaluate(
            args.parent.read_bytes(),
            args.pool.read_bytes(),
            args.pool_sha256,
            parse(args.plan.read_bytes()),
            *(parse(p.read_bytes()) for p in args.legs),
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
    ) as e:
        cli.error(str(e))
    print(json.dumps(result, indent=2))
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
