"""Print a before/after table from two or more eval_runner summary.json files (or their folders).

    python -m editor.wsp_py.compare_summaries results/eval/base_noreason results/eval/ep1_noreason results/eval/ep2_noreason
"""
from __future__ import annotations

import csv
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


def check_pair(base: Path, trained: Path, archive: Path) -> None:
    """Check every task and sampling seed before comparing results."""
    with archive.open() as stream:
        reference = {(r["split"], r["task_id"], int(r["seed"])): r["weight_hash"] for r in csv.DictReader(stream)}
    if len(reference) != 354:
        raise ValueError("Expected 354 archived episodes")

    def read_run(folder):
        hashes = {}
        for split, seed in sorted({(s, n) for s, _, n in reference}):
            for line in (folder / f"{split}_reason_seed{seed}.jsonl").read_text().splitlines():
                row = json.loads(line)
                key = (row["split"], row["task_id"], row["eval_seed"])
                if key in hashes or (key[0], key[2]) != (split, seed) or not row.get("task_weight_hash"):
                    raise ValueError(f"Invalid episode in {folder}: {key}")
                hashes[key] = row["task_weight_hash"]
        if hashes.keys() != reference.keys():
            raise ValueError(f"Episode IDs or seeds differ from the archive in {folder}")
        return hashes

    left, right = read_run(base), read_run(trained)
    if left != right:
        raise ValueError("Base and trained runs used different initial weights")
    sys.stdout.write(f"Paired initial weights match for all {len(left)} episodes.\n")
    changed = sorted({key[1] for key in left if left[key] != reference[key]})
    if changed:
        raise ValueError(f"Paired rerun differs from archived initial weights for {len(changed)} tasks: {changed}")
    sys.stdout.write("All initial weights match the archive.\n")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "--check-pair":
        if len(argv) != 3:
            raise SystemExit("--check-pair requires BASE_DIR TRAINED_DIR")
        archive = Path(__file__).resolve().parents[2] / "competition/artifacts/paired-h200/paired-results.csv"
        check_pair(Path(argv[1]), Path(argv[2]), archive)
        return
    sys.stdout.write(table([load(a) for a in argv]) + "\n")


if __name__ == "__main__":
    main()
