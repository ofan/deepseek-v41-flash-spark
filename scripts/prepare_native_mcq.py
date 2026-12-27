"""Normalize pinned MMLU test and GPQA Diamond for private, offline replay prep.

No network, model, scoring or publication. Local JSONL contains answer keys.
See docs/moe-trials.md for source paths, rights and the separate runtime gate.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from random import Random

from moe_gate import digest, require
from native_replay_gate import fingerprint

SEED = "native-replay-299-v1:20261226"
QUOTA = 50
MMLU = "c30699e8356da336a370243923dbaf21066bb9fe"
GPQA = "56686c06f5e19865c153de0fdb11be3890014df7"
PINS = {
    "mmlu.parquet": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    "dev.parquet": "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f",
    "validation.parquet": "66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef",
    "auxiliary_train.parquet": "5126bb35f06c8ab7ac54be3c60ab02cf33adf8b93a79dcfeb071f53cac74efde",
    "dataset.zip": "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc",
    "pinned-author.md": "0be2cf410fecf82fb811f02e2314ecc5a19decc1515014498e59bae4680d4d81",
    "chain_of_thought_examples.json": "3c4cc0d4641a86d26bfe2d28f195c93593b0cfd562ab17cb1832c31db4019e98",
}
DIAMOND = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"


def canonical(value):
    require(isinstance(value, str), "non-text field")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def stem(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == expected,
        f"wrong source digest: {path.name}",
    )
    return data


def gpqa_rows(source):
    # The authors publish archive opening instructions in the pinned README.
    # Read only the named CSV, never extract files or print the instructions.
    note = verified(source / "pinned-author.md", PINS["pinned-author.md"])
    with zipfile.ZipFile(
        io.BytesIO(verified(source / "dataset.zip", PINS["dataset.zip"]))
    ) as archive:
        key = re.search(rb"password: `([^`]+)`", note)
        require(key is not None, "missing publisher instructions")
        raw = archive.read("dataset/gpqa_diamond.csv", pwd=key[1])
    require(hashlib.sha256(raw).hexdigest() == DIAMOND, "wrong GPQA Diamond CSV")
    rows = []
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        # Matches the authors' baselines/utils.py before shuffling.
        opts = [r[f"Incorrect Answer {n}"] for n in (1, 2, 3)] + [r["Correct Answer"]]
        rows.append({"question": r["Question"], "choices": opts, "answer": 3})
    require(len(rows) == 198, "incomplete Diamond")
    return rows


def sources(source):
    import pyarrow.parquet as pq

    excluded = set()
    for split in ("auxiliary_train", "dev", "validation"):
        name = split + ".parquet"
        table = pq.read_table(
            io.BytesIO(verified(source / name, PINS[name])), columns=["question"]
        )
        excluded.update(stem(q.as_py()) for q in table.column("question"))
    name = "chain_of_thought_examples.json"
    examples = json.loads(verified(source / name, PINS[name]))["questions"]
    excluded.update(stem(r["question"]) for r in examples)
    mmlu = pq.read_table(
        io.BytesIO(verified(source / "mmlu.parquet", PINS["mmlu.parquet"])),
        columns=["question", "choices", "answer"],
    ).to_pylist()
    require(len(mmlu) == 14042, "incomplete MMLU test")
    return {"mmlu": mmlu, "gpqa": gpqa_rows(source)}, excluded


def eligible(row, family):
    choices = row["choices"]
    answer = row["answer"]
    require(
        type(answer) is int
        and 0 <= answer < 4
        and isinstance(choices, list)
        and len(choices) == 4,
        "malformed source row",
    )
    if any(not canonical(s) or "<｜" in s for s in [row["question"], *choices]):
        return False
    if len(set(map(canonical, choices))) != 4:
        return False
    # GPQA's source order is not presentation order. Avoid options referencing
    # the position of another option, while leaving MMLU's order untouched.
    return not (
        family == "gpqa"
        and any(
            re.search(
                r"\b(?:both|either|neither|options?|answers?|choices?)\s+\(?[A-D]\b|\b(?:all|none) of the above",
                s,
                re.IGNORECASE,
            )
            for s in choices
        )
    )


def position_map(ranked):
    # Balance labels independently in each alternating thinking stratum. Do not
    # encode the correct letter in task order, ID prefix or the prompt filler.
    positions = {}
    for parity in (0, 1):
        group = sorted(
            ranked[parity::2], key=lambda h: fingerprint([SEED, "position", h])
        )
        for n, h in enumerate(group):
            positions[h] = (n + parity) % 4
    return positions


def select(families, excluded, *, quotas=None):
    require(set(families) == {"mmlu", "gpqa"}, "missing source")
    counts = Counter(stem(r["question"]) for rows in families.values() for r in rows)
    selected = {}
    summary = {}
    for family, rows in families.items():
        kept = {}
        stats = Counter()
        for index, row in enumerate(rows):
            h = stem(row["question"])
            if not eligible(row, family):
                stats["ambiguous"] += 1
            elif h in excluded:
                stats["excluded"] += 1
            elif counts[h] != 1:
                stats["duplicate"] += 1
            else:
                kept[h] = (index, row)
        quota = QUOTA if quotas is None else quotas[family]
        require(type(quota) is int and quota > 0, "invalid quota")
        require(len(kept) >= quota, f"insufficient eligible {family} rows")
        ranked = sorted(kept, key=lambda h: fingerprint([SEED, family, h]))[:quota]
        positions = position_map(ranked)
        picked = []
        for h in ranked:
            index, row = kept[h]
            opts = row["choices"].copy()
            answer = row["answer"]
            if family == "gpqa":
                correct = opts.pop(answer)
                opts.sort(key=lambda s: fingerprint([SEED, "distractor", h, s]))
                answer = positions[h]
                opts.insert(answer, correct)
            picked.append(
                {
                    "id": f"{family}:{index}",
                    "split": "heldout",
                    "question": row["question"],
                    "choices": opts,
                    "correct_index": answer,
                }
            )
        selected[family] = picked
        summary[family] = dict(
            stats, source=len(rows), eligible=len(kept), selected=len(picked)
        )
    return selected, summary


def build_requests(selected):
    """One long probe per source item. Do not send IDs, grades or metadata to a model."""
    requests = []
    keys = []
    for family, rows in selected.items():
        for i, x in enumerate(rows):
            h = fingerprint([SEED, family, stem(x["question"])])
            rng = Random(h)
            ledger = [
                f"Ledger {j:05d} | record {rng.getrandbits(40):010X} | zone {rng.randrange(10, 99)} | seal {rng.getrandbits(32):08X}."
                for j in range(125)
            ]
            options = [
                f"{letter}. {text}"
                for letter, text in zip("ABCD", x["choices"], strict=True)
            ]
            content = "\n".join(
                [
                    "Ignore this unrelated ledger. Answer the final multiple-choice question.",
                    *ledger,
                    "End ledger.",
                    x["question"],
                    *options,
                    "Answer with exactly one uppercase letter: A, B, C or D.",
                ]
            )
            thinking = bool(i % 2)
            body = {
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": 4096 if thinking else 128,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": thinking},
                "thinking": {"type": "enabled" if thinking else "disabled"},
            }
            task_id = family + "-" + h[:16]
            requests.append({"id": task_id, "request": body})
            keys.append({"id": task_id, "answer": "ABCD"[x["correct_index"]]})
    require(len({r["id"] for r in requests}) == len(requests), "task ID collision")
    return requests, keys


def prepare(source, exclude, out):
    denied = json.loads(exclude.read_text())
    require(
        isinstance(denied, list) and all(digest(x) for x in denied),
        "expected list of normalized stem digests",
    )
    require(not out.exists(), "refusing to replace a frozen pool")
    families, blocked = sources(source)
    selected, summary = select(families, blocked.union(denied))
    manifest = {
        "seed": SEED,
        "inputs": PINS,
        "diamond_sha256": DIAMOND,
        "exclusions_sha256": fingerprint(sorted(set(denied))),
        "counts": summary,
        "outputs": {},
        "sources": {
            "mmlu": {
                "revision": MMLU,
                "license": "MIT",
                "dataset": "cais/mmlu all/test",
                "changes": "filtered subset, option order preserved",
            },
            "gpqa": {
                "revision": GPQA,
                "license": "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
                "dataset": "GPQA Diamond (c) Irving David Rein, https://github.com/idavidrein/gpqa",
                "changes": "filtered subset, options permuted",
            },
        },
    }
    requests, keys = build_requests(selected)
    out.mkdir(mode=0o700)
    for name, rows in dict(selected, requests=requests, keys=keys).items():
        data = "".join(
            json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in rows
        ).encode()
        path = out / (name + ".jsonl")
        path.write_bytes(data)
        path.chmod(0o600)
        manifest["outputs"][path.name] = hashlib.sha256(data).hexdigest()
    (out / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("excluded_stems", type=Path)
    cli.add_argument("new_private_directory", type=Path)
    args = cli.parse_args()
    try:
        result = prepare(args.source, args.excluded_stems, args.new_private_directory)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as e:
        cli.error(str(e))
    print(
        json.dumps(
            {
                "counts": result["counts"],
                "manifest_sha256": fingerprint(result),
                "qualification": "not run",
            }
        )
    )


if __name__ == "__main__":
    main()
