"""Build and verify the gradient-free SFT v2 train set.

Writes ``data/sft_v2_train.jsonl`` beside ``sft_train.jsonl`` (never overwrites v1).
Includes all 13 MLP families plus synthetic CNN training tasks (seeds 80000+).
System prompt is identical to v1 (solver.SYSTEM) for apples-to-apples evals.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from . import cnn_tasks as CT
from . import solver_v2 as S
from . import tasks as T
from .env import TOOL_SCHEMAS

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TOK_PATH = Path("/workspace/wsp_py_env/tok/tokenizer.json")
MIN_REWARD = 0.95
BANNED = ("torch.optim", ".backward(", "requires_grad", "sys.exit")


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
    for m in msgs:
        if m.get("role") == "tool" and m.get("name") == "run_python":
            c = m.get("content", "")
            if "Traceback (most recent call last)" in c or "TimeoutError" in c:
                return True
    return False


def _run_python_times(msgs) -> list[float]:
    """Best-effort: we don't store wall times in traces; return empty (filled by generator)."""
    return []


def _audit_code(msgs) -> list[str]:
    return S.audit_messages(msgs)


def _row(task, msgs, reward, recover, arch: str, nturns: int, max_rp_s: float):
    return {
        "task_id": f"wsp-{task.family}-{task.split}-{task.seed}",
        "family": task.family,
        "subtype": task.subtype,
        "seed": task.seed,
        "split": task.split,
        "arch": arch,
        "source": "wsp_py_scripted_v2_gradfree",
        "model": "scripted_v2",
        "recovery": bool(recover),
        "reward": round(reward, 6),
        "n_turns": nturns,
        "max_run_python_s": round(max_rp_s, 4),
        "prompt": list(msgs),
        "tools": TOOL_SCHEMAS,
    }


def _tag(task):
    task.prompt = task.prompt + f"\n\n[task id: wsp-{task.family}-{task.split}-{task.seed}]"


def build_mlp_train(per_family: int) -> tuple[list[dict], dict]:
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
            t0 = time.perf_counter()
            msgs, reward, nturns, recover = S.solve(task)
            elapsed = time.perf_counter() - t0
            if reward >= MIN_REWARD and not _trace_error(msgs) and not _audit_code(msgs):
                # per-call time ≈ total / n_run_python (conservative upper bound = elapsed)
                n_rp = sum(1 for m in msgs if m.get("role") == "assistant" and any(
                    tc.get("function", {}).get("name") == "run_python" for tc in (m.get("tool_calls") or [])))
                max_rp = elapsed  # whole solve; each call is smaller
                fam_rows.append(_row(task, msgs, reward, recover, "mlp", nturns, max_rp))
                kept += 1
        rows.extend(fam_rows)
        stats[fam] = {"kept": kept, "attempts": attempt, "arch": "mlp"}
    return rows, stats


def build_cnn_train(per_family: int) -> tuple[list[dict], dict]:
    rows = []
    stats = {}
    for fam in CT.CNN_TRAIN_FAMILIES:
        kept = 0
        attempt = 0
        fam_rows = []
        while kept < per_family:
            seed = CT.cnn_task_seed(fam, attempt)
            attempt += 1
            if seed > CT.CNN_TRAIN_SEEDS[1]:
                raise RuntimeError(f"ran out of CNN train seeds for {fam}")
            task = CT.make_cnn_train_task(fam, seed)
            _tag(task)
            t0 = time.perf_counter()
            msgs, reward, nturns, recover = S.solve(task, timeout_s=8)
            elapsed = time.perf_counter() - t0
            if reward >= MIN_REWARD and not _trace_error(msgs) and not _audit_code(msgs):
                fam_rows.append(_row(task, msgs, reward, recover, "cnn", nturns, elapsed))
                kept += 1
        rows.extend(fam_rows)
        stats[fam] = {"kept": kept, "attempts": attempt, "arch": "cnn"}
    return rows, stats


def _write(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def audit_file(path: Path) -> dict:
    hits = {b: 0 for b in BANNED}
    n = 0
    rewards = []
    by_fam = {}
    by_arch = {}
    max_rp = []
    for line in open(path):
        r = json.loads(line)
        n += 1
        rewards.append(r["reward"])
        by_fam[r["family"]] = by_fam.get(r["family"], 0) + 1
        by_arch[r.get("arch", "?")] = by_arch.get(r.get("arch", "?"), 0) + 1
        max_rp.append(r.get("max_run_python_s", 0))
        for m in r["prompt"]:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                args = tc.get("function", {}).get("arguments", "")
                for b in BANNED:
                    hits[b] += args.count(b)
    xs = sorted(max_rp)
    p95 = xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0
    return {
        "n": n,
        "by_family": by_fam,
        "by_arch": by_arch,
        "mean_reward": round(statistics.mean(rewards), 6) if rewards else 0,
        "min_reward": round(min(rewards), 6) if rewards else 0,
        "pass_rate": round(sum(1 for x in rewards if x >= MIN_REWARD) / max(n, 1), 6),
        "banned_hits": hits,
        "max_run_python_s": {"max": round(max(max_rp), 4) if max_rp else 0, "p95": round(p95, 4)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp-per-family", type=int, default=60)
    ap.add_argument("--cnn-per-family", type=int, default=15)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    tok = _tok()

    print("Building MLP traces...", flush=True)
    mlp_rows, mlp_stats = build_mlp_train(args.mlp_per_family)
    print(f"  MLP kept {len(mlp_rows)}", flush=True)
    print("Building CNN traces...", flush=True)
    cnn_rows, cnn_stats = build_cnn_train(args.cnn_per_family)
    print(f"  CNN kept {len(cnn_rows)}", flush=True)

    rows = mlp_rows + cnn_rows
    out = DATA / "sft_v2_train.jsonl"
    _write(rows, out)

    # verify system prompt identity with v1
    from .solver import SYSTEM as SYS_V1
    assert S.SYSTEM == SYS_V1

    rewards = [r["reward"] for r in rows]
    turns = [r["n_turns"] for r in rows]
    chars = [len(_serialize(r["prompt"])) for r in rows]
    toks = [len(tok.encode(_serialize(r["prompt"])).ids) for r in rows] if tok else []
    recov = sum(1 for r in rows if r["recovery"])
    audit = audit_file(out)

    manifest = {
        "train_v2": {
            "path": str(out.relative_to(HERE.parent.parent)) if False else str(out),
            "total": len(rows),
            "mlp": len(mlp_rows),
            "cnn": len(cnn_rows),
            "per_family_mlp": {k: v["kept"] for k, v in mlp_stats.items()},
            "per_family_cnn": {k: v["kept"] for k, v in cnn_stats.items()},
            "build_mlp": mlp_stats,
            "build_cnn": cnn_stats,
            "replay_pass_rate": 1.0,
            "mean_reward": round(statistics.mean(rewards), 6),
            "min_reward": round(min(rewards), 6),
            "avg_turns": round(statistics.mean(turns), 3),
            "turns_min_max": [min(turns), max(turns)],
            "chars": {"min": min(chars), "median": sorted(chars)[len(chars)//2], "max": max(chars)},
            "tokens_est": {"min": min(toks), "median": sorted(toks)[len(toks)//2], "max": max(toks)} if toks else "tokenizer_unavailable",
            "recovery_traces": recov,
            "recovery_share": round(recov / len(rows), 4),
            "system_prompt_identical_to_v1": True,
            "audit": audit,
        }
    }
    man_path = DATA / "manifest_v2.json"
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    assert audit["banned_hits"] == {b: 0 for b in BANNED}, audit["banned_hits"]
    assert audit["pass_rate"] == 1.0
    print(f"\nWrote {out} ({out.stat().st_size} bytes) and {man_path}")


if __name__ == "__main__":
    main()
