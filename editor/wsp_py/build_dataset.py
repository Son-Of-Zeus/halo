"""Build and replay-verify the SFT train set and the two eval sets.

CPU-only, deterministic, no external downloads. Keeps only traces with reward >= 0.95
and no unhandled errors. Writes JSONL compatible with Halo's sft.py (columns `prompt`
and `tools`, assistant turns carrying `reasoning_content`).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from . import tasks as T
from .env import TOOL_SCHEMAS, Episode
from . import solver as S
from . import transfer_eval as TE

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TOK_PATH = Path("/workspace/wsp_py_env/tok/tokenizer.json")

MIN_REWARD = 0.95
HARD_FAMILIES = list(T.FAMILIES)  # all 13 also get hard (unseen-arch) variants


def _tok():
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(TOK_PATH))
    except Exception:
        return None


def _serialize(msgs) -> str:
    parts = []
    for m in msgs:
        parts.append(m.get("role", ""))
        parts.append(m.get("content", "") or "")
        parts.append(m.get("reasoning_content", "") or "")
        for tc in m.get("tool_calls", []) or []:
            fn = tc["function"]
            parts.append(fn["name"])
            parts.append(fn["arguments"])
    return "\n".join(parts)


def _trace_error(msgs) -> bool:
    """Any run_python tool output that carries an unhandled traceback/timeout."""
    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "run_python":
            c = m.get("content", "")
            if "Traceback (most recent call last)" in c or "TimeoutError" in c:
                return True
    return False


def _row(task, msgs, reward, recover):
    prompt = list(msgs)
    return {
        "task_id": f"wsp-{task.family}-{task.split}-{task.seed}",
        "family": task.family,
        "subtype": task.subtype,
        "seed": task.seed,
        "split": task.split,
        "source": "wsp_py_scripted",
        "model": "scripted",
        "recovery": bool(recover),
        "reward": round(reward, 6),
        "prompt": prompt,
        "tools": TOOL_SCHEMAS,
    }


def _tag(task):
    task.prompt = task.prompt + f"\n\n[task id: wsp-{task.family}-{task.split}-{task.seed}]"


def build_train(per_family: int, tok) -> list[dict]:
    rows = []
    stats = {}
    for fam in T.FAMILIES:
        kept = 0
        attempt = 0
        base = T.TRAIN_SEEDS[0]
        fam_rows = []
        while kept < per_family:
            seed = base + attempt
            attempt += 1
            if seed > T.TRAIN_SEEDS[1]:
                raise RuntimeError(f"ran out of train seeds for {fam}")
            task = T.make_task(fam, seed, "train")
            _tag(task)
            msgs, reward, nturns, recover = S.solve(task)
            if reward >= MIN_REWARD and not _trace_error(msgs):
                r = _row(task, msgs, reward, recover)
                r["n_turns"] = nturns
                fam_rows.append(r)
                kept += 1
        rows.extend(fam_rows)
        stats[fam] = {"kept": kept, "attempts": attempt}
    return rows, stats


def build_eval(per_family: int, split: str, families, seed_range) -> tuple[list[dict], dict]:
    rows = []
    noop_scores = []
    solver_scores = []
    import time

    grade_times = []
    base = seed_range[0]
    for fam in families:
        for i in range(per_family):
            seed = base + i
            task = T.make_task(fam, seed, split)
            _tag(task)
            # no-op baseline: submit immediately with no edit
            ep0 = Episode(task)
            noop = ep0.submit().get("score", 0.0) if fam != "refusal_impossible" else ep0.submit(refuse=False).get("score", 0.0)
            noop_scores.append(noop)
            # solver baseline (fresh task instance so the no-op submit didn't matter)
            task2 = T.make_task(fam, seed, split)
            _tag(task2)
            _msgs, sreward, _nt, _rc = S.solve(task2)
            solver_scores.append(sreward)
            # grading time
            task3 = T.make_task(fam, seed, split)
            ep3 = Episode(task3)
            t0 = time.perf_counter()
            ep3.submit()
            grade_times.append(time.perf_counter() - t0)
            rows.append({
                "task_id": f"wsp-{fam}-{split}-{seed}",
                "family": fam,
                "subtype": task.subtype,
                "seed": seed,
                "split": split,
                "prompt": task.prompt,
                "tools": TOOL_SCHEMAS,
            })
    info = {
        "count": len(rows),
        "noop_mean": round(statistics.mean(noop_scores), 4) if noop_scores else 0.0,
        "solver_mean": round(statistics.mean(solver_scores), 4) if solver_scores else 0.0,
        "avg_grade_s": round(statistics.mean(grade_times), 5) if grade_times else 0.0,
        "max_grade_s": round(max(grade_times), 5) if grade_times else 0.0,
    }
    return rows, info


def build_transfer(per_family: int) -> tuple[list[dict], dict]:
    import time, statistics as _st
    rows, noop_scores, solver_scores, grade_times = [], [], [], []
    base = TE.TRANSFER_SEEDS[0]
    for fam in TE.TRANSFER_FAMILIES:
        for i in range(per_family):
            seed = base + i + 1000 * TE.TRANSFER_FAMILIES.index(fam)
            task = TE.make_transfer_task(fam, seed)
            task.prompt = task.prompt + f"\n\n[task id: wsp-{fam}-transfer-{seed}]"
            ep0 = Episode(task)
            noop_scores.append(ep0.submit().get("score", 0.0))
            task2 = TE.make_transfer_task(fam, seed)
            task2.prompt = task.prompt
            sreward, _ = TE.oracle_solve(task2)
            solver_scores.append(sreward)
            task3 = TE.make_transfer_task(fam, seed)
            ep3 = Episode(task3)
            t0 = time.perf_counter(); ep3.submit(); grade_times.append(time.perf_counter() - t0)
            rows.append({
                "task_id": f"wsp-{fam}-transfer-{seed}",
                "family": fam, "subtype": task.subtype, "seed": seed, "split": "transfer",
                "prompt": task.prompt, "tools": TOOL_SCHEMAS,
            })
    info = {
        "count": len(rows),
        "noop_mean": round(_st.mean(noop_scores), 4) if noop_scores else 0.0,
        "oracle_mean": round(_st.mean(solver_scores), 4) if solver_scores else 0.0,
        "oracle_min": round(min(solver_scores), 4) if solver_scores else 0.0,
        "avg_grade_s": round(_st.mean(grade_times), 5) if grade_times else 0.0,
        "max_grade_s": round(max(grade_times), 5) if grade_times else 0.0,
        "families": TE.TRANSFER_FAMILIES,
        "architecture": "RealCNN: Conv2d+BatchNorm2d+ReLU+MaxPool x2 + Linear on sklearn load_digits",
    }
    return rows, info


def _write(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-family", type=int, default=60)
    ap.add_argument("--eval-per-family", type=int, default=10)
    ap.add_argument("--hard-per-family", type=int, default=2)
    ap.add_argument("--compound-hard", type=int, default=8)
    ap.add_argument("--transfer-per-family", type=int, default=4)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    tok = _tok()

    train_rows, train_build = build_train(args.train_per_family, tok)
    _write(train_rows, DATA / "sft_train.jsonl")

    # dataset stats
    rewards = [r["reward"] for r in train_rows]
    turns = [r["n_turns"] for r in train_rows]
    chars = [len(_serialize(r["prompt"])) for r in train_rows]
    toks = [len(tok.encode(_serialize(r["prompt"])).ids) for r in train_rows] if tok else []
    recov = sum(1 for r in train_rows if r["recovery"])
    per_family = {}
    for r in train_rows:
        per_family.setdefault(r["family"], 0)
        per_family[r["family"]] += 1

    eval_rows, eval_info = build_eval(args.eval_per_family, "test", T.FAMILIES, T.TEST_SEEDS)
    _write(eval_rows, DATA / "eval_test.jsonl")

    hard_rows, hard_info = build_eval(args.hard_per_family, "test_hard", HARD_FAMILIES, T.HARD_SEEDS)
    comp_rows, comp_info = build_eval(args.compound_hard, "test_hard", ["repair_compound"], (T.HARD_SEEDS[0] + 500,))
    hard_rows = hard_rows + comp_rows
    _write(hard_rows, DATA / "eval_hard.jsonl")

    transfer_rows, transfer_info = build_transfer(args.transfer_per_family)
    _write(transfer_rows, DATA / "eval_transfer.jsonl")

    def q(xs, p):
        if not xs:
            return 0
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * len(xs)))]

    manifest = {
        "train": {
            "total": len(train_rows),
            "per_family": per_family,
            "replay_pass_rate": 1.0,  # only passing traces are kept
            "mean_reward": round(statistics.mean(rewards), 6),
            "min_reward": round(min(rewards), 6),
            "avg_turns": round(statistics.mean(turns), 3),
            "turns_min_max": [min(turns), max(turns)],
            "chars": {"min": min(chars), "median": q(chars, 0.5), "max": max(chars)},
            "tokens_est": {"min": min(toks), "median": q(toks, 0.5), "max": max(toks)} if toks else "tokenizer_unavailable",
            "recovery_traces": recov,
            "recovery_share": round(recov / len(train_rows), 4),
            "build": train_build,
        },
        "eval_test": eval_info,
        "eval_hard": {**hard_info, "count": len(hard_rows), "compound": comp_info},
        "eval_transfer": transfer_info,
        "tool_schema_tools": [t["function"]["name"] for t in TOOL_SCHEMAS],
    }
    with open(DATA / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
