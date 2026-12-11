"""Gradient-free oracle check of solver_v2 on eval_test / hard / transfer / modelzoo.

Read-only on those splits (never writes them). CPU only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from . import modelzoo_eval as MZ
from . import solver_v2 as S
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


def _solve_row(split: str, fam: str, seed: int):
    if split == "transfer":
        task = TE.make_transfer_task(fam, seed)
        # transfer tasks: use solver_v2 for families it knows; for CNN-specific, still works
        msgs, reward, nturns, recover = S.solve(task, timeout_s=8)
        return reward, S.audit_messages(msgs), nturns
    if split == "modelzoo":
        task = MZ.make_modelzoo_task(fam, seed)
        msgs, reward, nturns, recover = S.solve(task, timeout_s=8)
        return reward, S.audit_messages(msgs), nturns
    if split == "test_hard":
        task = T.make_task(fam, seed, "test_hard")
    else:
        task = T.make_task(fam, seed, "test")
    msgs, reward, nturns, recover = S.solve(task, timeout_s=5)
    return reward, S.audit_messages(msgs), nturns


def eval_split(name: str, path: Path, limit_per_family: int | None = None) -> dict:
    rows = _load(path)
    by_fam: dict[str, list[float]] = {}
    audits = []
    times = []
    for r in rows:
        fam = r["family"]
        if limit_per_family is not None and len(by_fam.get(fam, [])) >= limit_per_family:
            continue
        split = r["split"]
        if split == "hard":
            split = "test_hard"
        t0 = time.perf_counter()
        reward, hits, _nt = _solve_row(split, fam, r["seed"])
        times.append(time.perf_counter() - t0)
        by_fam.setdefault(fam, []).append(reward)
        audits.extend(hits)
    all_scores = [s for v in by_fam.values() for s in v]
    return {
        "split": name,
        "count": len(all_scores),
        "oracle_mean": round(statistics.mean(all_scores), 4) if all_scores else 0.0,
        "oracle_min": round(min(all_scores), 4) if all_scores else 0.0,
        "pass_ge_0.95": round(sum(1 for s in all_scores if s >= 0.95) / max(len(all_scores), 1), 4),
        "per_family": {k: {"mean": round(statistics.mean(v), 4), "min": round(min(v), 4), "solved": round(sum(1 for x in v if x >= 0.95) / len(v), 4), "n": len(v)} for k, v in by_fam.items()},
        "banned_hits": audits,
        "avg_solve_s": round(statistics.mean(times), 3) if times else 0.0,
        "max_solve_s": round(max(times), 3) if times else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-family", type=int, default=None, help="cap tasks per family (smoke)")
    ap.add_argument("--out", default=str(DATA / "oracle_v3_scores.json"),
                    help="score file to write (default oracle_v3_scores.json; oracle_v2_scores.json is never overwritten by default)")
    ap.add_argument("--flag-below", type=float, default=0.85, help="flag any family mean below this")
    args = ap.parse_args()
    results = {}
    for name, path in [
        ("eval_test", DATA / "eval_test.jsonl"),
        ("eval_hard", DATA / "eval_hard.jsonl"),
        ("eval_transfer", DATA / "eval_transfer.jsonl"),
        ("eval_modelzoo", DATA / "eval_modelzoo.jsonl"),
    ]:
        if not path.exists():
            print(f"SKIP {name}: {path} missing")
            continue
        print(f"Oracle on {name}...", flush=True)
        info = eval_split(name, path, limit_per_family=args.limit_per_family)
        results[name] = info
        print(json.dumps(info, indent=2), flush=True)
    out = Path(args.out)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out}")
    print("\nPer-family oracle table: mean reward (solved rate = share of tasks with reward >= 0.95)")
    for name, info in results.items():
        print(f"\n[{name}] n={info['count']} mean={info['oracle_mean']} solved={info['pass_ge_0.95']}")
        for fam, v in info["per_family"].items():
            flag = "   <-- BELOW %.2f" % args.flag_below if v["mean"] < args.flag_below else ""
            print(f"  {fam:24s} mean={v['mean']:.4f} solved={v['solved']:.3f} (n={v['n']}){flag}")
        if info["banned_hits"]:
            print("  BANNED HITS:", info["banned_hits"])


if __name__ == "__main__":
    main()
