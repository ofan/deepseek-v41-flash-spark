"""Freeze a private long-input extension of the v2 pool. No inference or network."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from random import Random

import prepare_native_mcq as mcq
from moe_gate import LOCK, require
from native_cone_gate import cut
from native_replay_gate import fingerprint
from prepare_cone_pool import BUDGET, parse, sha

PARENT = "bb83bc4e05869ff0c9ffdc79d8ab2e0ba99da7eb9285ad1e89f3809d4a6f499a"
PRIOR = "4071201419844dbb531ce4224df50875a808935ef9e819be7c01d71eaf1004a4"
# Bind logical inputs independently of host-specific encoder binary metadata.
CONTENT = "e8cdad63dea637c686067529c8ae8dc6d787b0071fd467cc73f0f4f8117e0f4b"
QUOTAS = {"mmlu": 320, "gpqa": 80}
# First active text length, two-row tail, either side of the next cut, 64K.
LENGTHS = (10735, 16387, 18926, 18927, 65536)
TAGS = [
    "red",
    "blue",
    "green",
    "stone",
    "high",
    "low",
    "gold",
    "iron",
    "silver",
    "west",
    "north",
    "east",
    "south",
    "sand",
    "lake",
    "wood",
    "oak",
    "pine",
]


def check_content(pool):
    require(
        fingerprint([pool["tasks"], pool["assets"]]) == CONTENT,
        "wrong frozen tasks or assets",
    )


def item_hash(row):
    return fingerprint(
        [mcq.canonical(row["question"]), sorted(map(mcq.canonical, row["choices"]))]
    )


def select(source, previous, exclusions, tasks):
    manifest = parse(mcq.verified(previous / "manifest.json", PRIOR))
    denied = parse(exclusions.read_bytes())
    require(
        fingerprint(sorted(set(denied))) == manifest["exclusions_sha256"],
        "prior exclusions",
    )
    families, blocked = mcq.sources(source)
    blocked.update(denied)
    for family in QUOTAS:
        name = family + ".jsonl"
        rows = [
            parse(x)
            for x in mcq.verified(
                previous / name, manifest["outputs"][name]
            ).splitlines()
        ]
        prior = [t for t in tasks if t["family"] == family]
        require(
            Counter(item_hash(x) for x in rows)
            == Counter(t["item_sha256"] for t in prior),
            "parent MCQ mismatch",
        )
        blocked.update(mcq.stem(r["question"]) for r in rows)
    selected, counts = mcq.select(families, blocked, quotas=QUOTAS)
    return selected, {
        "prior_manifest_sha256": PRIOR,
        "exclusions_sha256": manifest["exclusions_sha256"],
        "sources": manifest["sources"],
        "inputs": mcq.PINS,
        "diamond_sha256": mcq.DIAMOND,
        "counts": counts,
        "seed": mcq.SEED,
    }


def encode(proc, body):
    print(json.dumps(body), file=proc.stdin, flush=True)
    result = parse(proc.stdout.readline())
    mode = "Thinking" if body["chat_template_kwargs"]["enable_thinking"] else "Chat"
    ids = result["ids"]
    require(
        result["thinking"] == mode
        and result["images"] == 0
        and isinstance(ids, list)
        and ids
        and all(type(x) is int and x >= 0 for x in ids),
        "frontend response",
    )
    return ids


def lengthen(entry, length, tokenize):
    body = entry["request"]
    if body["chat_template_kwargs"]["enable_thinking"]:
        body["max_tokens"] = BUDGET
    message = body["messages"][0]
    left, sep, right = message["content"].partition("\nEnd ledger.\n")
    require(sep, "ledger delimiter")
    prefix = left + "\nTags: red"
    message["content"] = prefix + sep + right
    extra = length - len(tokenize(body))
    require(extra > 0, "base request too long")
    rng = Random(fingerprint(["cone-tags", entry["id"]]))
    message["content"] = (
        prefix + " " + " ".join(rng.choices(TAGS, k=extra)) + sep + right
    )
    ids = tokenize(body)
    require(len(ids) == length, "formatted length mismatch")
    return fingerprint({"ids": ids, "media_sha256": []})


def line(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def extension(selected, grader, tokenize):
    tasks = []
    requests, keys = mcq.build_requests(selected)
    entries = iter(requests)
    for family, rows in selected.items():
        dataset = sha(b"".join(map(line, rows)))
        for i, row in enumerate(rows):
            entry = next(entries)
            length = LENGTHS[(i // 2) % len(LENGTHS)]
            prompt = lengthen(entry, length, tokenize)
            body = entry["request"]
            t = {
                "id": entry["id"],
                "family": family,
                "split": "heldout",
                "thinking": "on" if i % 2 else "off",
                "input_tokens": length,
                "max_tokens": body["max_tokens"],
                "dataset_sha256": dataset,
                "grader_sha256": grader,
                "item_sha256": item_hash(row),
                "prompt_sha256": prompt,
                "request_sha256": fingerprint(body),
            }
            require(cut(t) > 0, "full-forward fallback")
            tasks.append(t)
    return tasks, {"keys.jsonl": keys, "requests.jsonl": requests}


def prepare(parent, source, previous, exclusions, encoder, tokenizer, out):
    require(not out.exists(), "refuse to overwrite")
    pool = parse(mcq.verified(parent / "pool.json", PARENT))
    assets = {
        name: mcq.verified(parent / name, h) for name, h in pool["assets"].items()
    }
    selected, info = select(source, previous, exclusions, pool["tasks"])
    mcq.verified(tokenizer, LOCK["metadata_sha256"]["tokenizer.json"])
    info["encoder_sha256"] = sha(encoder.read_bytes())
    with subprocess.Popen(
        [encoder.resolve(), tokenizer],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        tasks, extra = extension(
            selected, pool["sources"]["grade.py"], lambda b: encode(proc, b)
        )
        proc.stdin.close()
        require(not proc.stdout.read() and proc.wait() == 0, "encoder failed")
    for name, rows in extra.items():
        require(assets[name].endswith(b"\n"), "unterminated parent")
        assets[name] += b"".join(map(line, rows))
    full = pool["tasks"] + tasks
    for field in ("id", "prompt_sha256", "item_sha256", "request_sha256"):
        require(len({t[field] for t in full}) == len(full), f"duplicate {field}")
    result = {
        k: pool[k]
        for k in (
            "trial",
            "thinking_max_tokens",
            "glp_arms",
            "target",
            "sampling",
            "tokenizer",
            "model",
            "shards",
            "sources",
        )
    }
    result.update(
        tasks=full,
        parent_pool_sha256=PARENT,
        extension=info,
        assets={name: sha(data) for name, data in assets.items()},
        status="Private prep only; prior review does not cover new questions. No runtime qualification.",
    )
    check_content(result)
    assets["pool.json"] = line(result)
    out.mkdir(mode=0o700)
    for name, data in assets.items():
        with (out / name).open("xb") as f:
            f.write(data)
        (out / name).chmod(0o600)
    return {
        "pool_sha256": sha(assets["pool.json"]),
        "total": len(full),
        "added": len(tasks),
        "planned_cuts": Counter(map(cut, tasks)),
        "qualification": "not run",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "parent",
        "source",
        "previous",
        "exclusions",
        "encoder",
        "tokenizer",
        "out",
    ):
        cli.add_argument(arg, type=Path)
    try:
        print(json.dumps(prepare(**vars(cli.parse_args()))))
    except (OSError, ValueError, KeyError, TypeError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
