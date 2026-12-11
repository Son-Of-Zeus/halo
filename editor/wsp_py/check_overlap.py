"""Contamination check: 0 shared seeds, 0 shared network weight hashes, 0 shared prompts
between the train set and each of the test / hard sets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import tasks as T
from . import transfer_eval as TE

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def _load(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _user_prompt(row):
    if "prompt" in row and isinstance(row["prompt"], list):
        for m in row["prompt"]:
            if m.get("role") == "user":
                return m["content"]
    return row.get("prompt", "")


def _strip_tag(p):
    return re.sub(r"\n\n\[task id:.*?\]", "", p)


def _rebuild(r):
    if r["split"] == "transfer":
        return TE.make_transfer_task(r["family"], r["seed"])
    return T.make_task(r["family"], r["seed"], r["split"])


def weight_hashes(rows):
    hs = set()
    for r in rows:
        hs.add(_rebuild(r).weight_hash())
    return hs


def main():
    train = _load(DATA / "sft_train.jsonl")
    test = _load(DATA / "eval_test.jsonl")
    hard = _load(DATA / "eval_hard.jsonl")
    transfer = _load(DATA / "eval_transfer.jsonl")

    def seeds(rows):
        return {(r["family"], r["seed"]) for r in rows}

    def prompts(rows):
        return {_user_prompt(r) for r in rows}

    def prompts_core(rows):  # prompt text with the unique task-id tag stripped
        return {_strip_tag(_user_prompt(r)) for r in rows}

    tr_seeds, te_seeds, hd_seeds = seeds(train), seeds(test), seeds(hard)
    xf_seeds = seeds(transfer)
    tr_pr, te_pr, hd_pr = prompts(train), prompts(test), prompts(hard)
    xf_pr = prompts(transfer)
    print("computing weight hashes (trains networks; takes a few minutes)...")
    tr_h = weight_hashes(train)
    te_h = weight_hashes(test)
    hd_h = weight_hashes(hard)
    xf_h = weight_hashes(transfer)

    res = {
        "shared_seeds_train_test": len(tr_seeds & te_seeds),
        "shared_seeds_train_hard": len(tr_seeds & hd_seeds),
        "shared_seeds_test_hard": len(te_seeds & hd_seeds),
        "shared_seeds_train_transfer": len(tr_seeds & xf_seeds),
        "shared_weight_hashes_train_test": len(tr_h & te_h),
        "shared_weight_hashes_train_hard": len(tr_h & hd_h),
        "shared_weight_hashes_test_hard": len(te_h & hd_h),
        "shared_weight_hashes_train_transfer": len(tr_h & xf_h),
        "shared_prompts_train_test": len(tr_pr & te_pr),
        "shared_prompts_train_hard": len(tr_pr & hd_pr),
        "shared_prompts_train_transfer": len(tr_pr & xf_pr),
        "distinct_train_prompts": len(tr_pr),
        "distinct_train_prompt_templates_tag_stripped": len(prompts_core(train)),
        "n_train": len(train),
        "n_test": len(test),
        "n_hard": len(hard),
        "n_transfer": len(transfer),
    }
    print(json.dumps(res, indent=2))
    bad = [k for k in res if k.startswith("shared_") and res[k] != 0]
    if bad:
        print("FAIL: non-zero overlap in", bad)
        raise SystemExit(1)
    print("OVERLAP CHECK PASSED: 0 shared seeds / weight hashes / prompts.")


if __name__ == "__main__":
    main()
