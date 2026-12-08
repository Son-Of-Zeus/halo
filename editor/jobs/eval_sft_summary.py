"""Summary table for jobs/eval_sft_local.sh.

Reads <root>/<model>_<mode>/seed<N>/rows.jsonl and prints one line per (model, mode): episodes, mean reward
(mean over all episodes, i.e. the mean of the seed means when every seed has 60), solved count (reward >= 0.9,
the same rule as `pass_rate` in weditor.eval), per-seed means, and the stop reasons. A second table gives the mean
reward by task subtype. Missing or partial runs are shown with their real episode count.

Usage: python jobs/eval_sft_summary.py [root]   (default root: results/sft_eval)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SOLVED = 0.9
BASELINES = {  # base Nemotron-Orchestrator-8B, 180 test episodes, H200 / vLLM 0.34.0
    ("base", "reasoning"): (0.128, 5),
    ("base", "noreason"): (0.228, 19),
}
MODEL_ORDER = ["base", "ep1", "ep2", "ep3"]
MODE_ORDER = ["noreason", "reasoning"]


def load_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def collect(root):
    """{(model, mode): {seed: rows}} for every <model>_<mode>/seed<N>/rows.jsonl under root."""
    out = defaultdict(dict)
    root = Path(root)
    for rows_file in sorted(root.glob("*_*/seed*/rows.jsonl")):
        model, _, mode = rows_file.parent.parent.name.partition("_")
        out[(model, mode)][int(rows_file.parent.name.removeprefix("seed"))] = load_rows(rows_file)
    return out


def summarize(runs):
    all_rows = [r for rows in runs.values() for r in rows]
    return {
        "episodes": len(all_rows),
        "mean_reward": mean(float(r.get("reward") or 0) for r in all_rows),
        "solved": sum(float(r.get("reward") or 0) >= SOLVED for r in all_rows),
        "per_seed": {s: mean(float(r.get("reward") or 0) for r in rows) for s, rows in sorted(runs.items())},
        "per_seed_n": {s: len(rows) for s, rows in sorted(runs.items())},
        "stops": dict(Counter(r.get("stop_reason") for r in all_rows)),
        "subtypes": {
            k: mean(float(r.get("reward") or 0) for r in all_rows if f"{r.get('category')}/{r.get('subtype')}" == k)
            for k in sorted({f"{r.get('category')}/{r.get('subtype')}" for r in all_rows})
        },
    }


def sort_key(item):
    (model, mode), _ = item
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else 99, model, MODE_ORDER.index(mode) if mode in MODE_ORDER else 99)


def render(root):
    data = collect(root)
    if not data:
        return f"no results under {root}"
    rows = sorted(((k, summarize(v)) for k, v in data.items()), key=sort_key)
    lines = [f"{'model':<6} {'mode':<10} {'episodes':>8} {'mean_reward':>11} {'solved':>10}  per-seed means  | stop reasons"]
    for (model, mode), s in rows:
        seeds = " ".join(f"s{k}={v:.3f}({s['per_seed_n'][k]})" for k, v in s["per_seed"].items())
        solved = f"{int(s['solved'])}/{s['episodes']}"
        lines.append(f"{model:<6} {mode:<10} {s['episodes']:>8} {s['mean_reward']:>11.3f} {solved:>10}  {seeds}  | {s['stops']}")
    base = [f"base {m}: mean {r} solved {n}/180" for (b, m), (r, n) in BASELINES.items()]
    lines.append("earlier base baselines (HF Jobs H200, 3 seeds): " + "; ".join(base))
    subtypes = sorted({k for _, s in rows for k in s["subtypes"]})
    lines.append("")
    lines.append("mean reward by subtype")
    lines.append(f"{'subtype':<18}" + "".join(f"{m + '/' + md[:3]:>13}" for (m, md), _ in rows))
    for sub in subtypes:
        lines.append(f"{sub:<18}" + "".join(f"{s['subtypes'].get(sub, float('nan')):>13.3f}" for _, s in rows))
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(sys.argv[1] if len(sys.argv) > 1 else "results/sft_eval"))
