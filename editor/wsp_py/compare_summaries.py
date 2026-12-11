"""Print a before/after table from two or more eval_runner summary.json files (or their folders).

    python -m editor.wsp_py.compare_summaries results/eval/base_noreason results/eval/ep1_noreason results/eval/ep2_noreason
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(p: str) -> tuple[str, dict]:
    path = Path(p)
    if path.is_dir():
        path = path / "summary.json"
    return (path.parent.name, json.loads(path.read_text()))


def table(runs: list[tuple[str, dict]]) -> str:
    names = [n for n, _ in runs]
    w = max(24, *(len(n) for n in names)) if names else 24
    lines = []
    head = f"{'':24s} " + " ".join(f"{n[:w]:>{w}s}" for n in names)
    lines.append(head)

    def cell(s: dict, a: dict | None) -> str:
        return f"{a['mean_reward']:.3f} ({a['solved_rate']:.2f})" if a and a.get("n") else "-"

    lines.append(f"{'overall mean (solved)':24s} " + " ".join(f"{cell(s, s['overall']):>{w}s}" for _, s in runs))
    for sp in ("test", "hard", "transfer", "modelzoo"):
        if any(sp in s["per_split"] for _, s in runs):
            lines.append(f"{'split ' + sp:24s} " + " ".join(f"{cell(s, s['per_split'].get(sp)):>{w}s}" for _, s in runs))
    fams = sorted({f for _, s in runs for sp in s["per_family"].values() for f in sp})
    for f in fams:
        vals = []
        for _, s in runs:
            rows = [a for sp in s["per_family"].values() for ff, a in sp.items() if ff == f and a.get("n")]
            n = sum(a["n"] for a in rows)
            if n:
                m = sum(a["mean_reward"] * a["n"] for a in rows) / n
                sr = sum(a["solved_rate"] * a["n"] for a in rows) / n
                vals.append(f"{m:.3f} ({sr:.2f})")
            else:
                vals.append("-")
        lines.append(f"{f:24s} " + " ".join(f"{v:>{w}s}" for v in vals))
    lines.append(f"{'tool_error_rate':24s} " + " ".join(f"{s['tool_error_rate']:>{w}.3f}" for _, s in runs))
    lines.append(f"{'python_error_rate':24s} " + " ".join(f"{s['python_error_rate']:>{w}.3f}" for _, s in runs))
    lines.append(f"{'stop_reasons':24s} " + " ".join(f"{json.dumps(s['stop_reasons'])[:w]:>{w}s}" for _, s in runs))
    same = len({json.dumps(s["task_set_hash_per_split"], sort_keys=True) for _, s in runs}) == 1
    lines.append(f"identical task networks across runs: {same}")
    return "\n".join(lines)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(__doc__)
    print(table([load(a) for a in argv]))


if __name__ == "__main__":
    main()
