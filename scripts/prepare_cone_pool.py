"""Derive a private, versioned regression pool without editing the frozen input."""

import argparse
import hashlib
import json
from pathlib import Path

from native_replay_gate import LOCK, fingerprint, require, unique

BUDGET = 16384
TRIAL = "native-cone-v2"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def derive(source, expected_sha, output):
    raw = (source / "pool.json").read_bytes()
    require(sha(raw) == expected_sha, "parent pool digest")
    pool = parse(raw)
    require(
        pool["model"] == LOCK["model_revision"]
        and pool["tokenizer"] == LOCK["metadata_sha256"]["tokenizer.json"]
        and pool["shards"] == LOCK["shard_hashes_sha256"]
        and pool["glp_arms"] == ["off", "0.75:1-39"]
        and pool["sampling"] == "greedy",
        "profile",
    )
    require(
        "trial" not in pool and set(pool["assets"]) == {"requests.jsonl", "keys.jsonl"},
        "source format",
    )
    data = {}
    for name, digest in pool["assets"].items():
        data[name] = (source / name).read_bytes()
        require(sha(data[name]) == digest, "parent asset digest")
    tasks = pool["tasks"]
    ids = [t["id"] for t in tasks]
    require(ids and len(ids) == len(set(ids)), "task ids")
    rows = []
    changed = 0
    for t, req, key in zip(
        tasks,
        data["requests.jsonl"].splitlines(),
        data["keys.jsonl"].splitlines(),
        strict=True,
    ):
        entry = parse(req)
        require(entry["id"] == t["id"] == parse(key)["id"], "asset order")
        body = entry["request"]
        require(fingerprint(body) == t["request_sha256"], "request digest")
        on = t["thinking"] == "on"
        require(
            t["thinking"] in ("off", "on")
            and body["chat_template_kwargs"]["enable_thinking"] is on
            and body["thinking"]["type"] == ("enabled" if on else "disabled"),
            "thinking mismatch",
        )
        limit = body["max_tokens"]
        require(
            type(limit) is int
            and type(t["max_tokens"]) is int
            and 0 < limit == t["max_tokens"]
            and "budget_tokens" not in body["thinking"]
            and "thinking_budget" not in body["chat_template_kwargs"]
            and not {
                "max_completion_tokens",
                "thinking_budget",
                "reasoning_budget",
            }.intersection(body),
            "ambiguous limit",
        )
        if on:
            require(limit < BUDGET, "not a budget increase")
            t["max_tokens"] = body["max_tokens"] = BUDGET
            t["request_sha256"] = fingerprint(body)
            changed += 1
        require(
            type(t["input_tokens"]) is int
            and 8 < t["input_tokens"] <= 1048576 - t["max_tokens"],
            "context budget",
        )
        # Preserve nested insertion order, notably in tool definitions.
        rows.append(
            json.dumps(entry, separators=(",", ":"), allow_nan=False).encode()
            if on
            else req
        )
    require(0 < changed < len(tasks), "need both thinking policies")
    data["requests.jsonl"] = b"\n".join(rows) + b"\n"
    pool.update(
        trial=TRIAL,
        parent_pool_sha256=expected_sha,
        thinking_max_tokens=BUDGET,
        status="regression only; recheck formatted tokens, freeze new profiles and builds before collection",
        assets={k: sha(v) for k, v in data.items()},
    )
    data["pool.json"] = (
        json.dumps(pool, sort_keys=True, allow_nan=False).encode() + b"\n"
    )
    output.mkdir(mode=0o700, exist_ok=False)
    for name, raw in data.items():
        with (output / name).open("xb") as f:
            f.write(raw)
    return {
        "pool_sha256": sha(data["pool.json"]),
        "tasks": len(ids),
        "raised": changed,
        "thinking_max_tokens": BUDGET,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("parent_sha256")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps(derive(args.source, args.parent_sha256, args.output)))
    except (OSError, KeyError, TypeError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
