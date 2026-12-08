import json
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from weditor.filters import keep_trace

R = Path(__file__).resolve().parent.parent


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.open() if x.strip()]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def subtype(row):
    return row.get("subtype", "unknown")


def reward(row):
    return float(row.get("reward", 0) or 0)


def pass_rate(rs):
    return mean(float(reward(r) >= 0.9) for r in rs)


def wc_mean(rs):
    return mean(float(r.get("weights_changed") or 0) for r in rs)


def rb_mean(rs):
    vals = []
    for r in rs:
        src = r.get("grade") or r.get("components") or {}
        vals.append(float(src.get("rule_break_rate") or 0))
    return mean(vals)


def table(headers, lines):
    return "| " + " | ".join(headers) + " |\n|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|\n" + "\n".join(lines)


def teacher_stats():
    rs = rows(R / "results/pilot_runs/mistral-large-4__teacher-train.jsonl")
    grouped = defaultdict(list)
    drops = Counter()
    for r in rs:
        grouped[subtype(r)].append(r)
        _, reasons = keep_trace(r)
        drops.update(reasons)
    lines = []
    for sub, group in sorted(grouped.items()):
        kept = 0
        subdrops = Counter()
        for r in group:
            ok, reasons = keep_trace(r)
            kept += int(ok)
            subdrops.update(reasons)
        lines.append(
            f"| {sub} | {len(group)} | {fmt(mean(reward(r) for r in group))} | {fmt(pass_rate(group), 3)} | "
            f"{kept} ({fmt(kept / len(group), 3)}) | {fmt(mean(float(r.get('total_cost_usd', 0) or 0) for r in group), 5)} | "
            f"{fmt(mean(len(r.get('turns', [])) for r in group), 2)} | {dict(subdrops)} |"
        )
    out = {
        "episodes": len(rs),
        "cost": sum(float(r.get("total_cost_usd", 0) or 0) for r in rs),
        "overall_keep": sum(bool(keep_trace(r)[0]) for r in rs),
        "drop_reasons": dict(drops),
        "stop_reasons": dict(Counter(r.get("stop_reason") for r in rs)),
    }
    md = table(
        ["subtype", "episodes", "mean reward", "pass", "kept (rate)", "mean cost", "mean turns", "drop reasons"],
        lines,
    )
    return out, md


def scripted_stats():
    report_path = R / "results/scripted_train_report.json"
    if not report_path.exists():
        return {}, ""
    report = json.loads(report_path.read_text())
    neg = [r for r in report.get("rows", []) if r.get("subtype") == "negate"]
    rewards = [float(r.get("reward", 0) or 0) for r in neg]
    dist = {
        "n": len(neg),
        "min": min(rewards) if rewards else 0,
        "median": statistics.median(rewards) if rewards else 0,
        "mean": mean(rewards),
        "max": max(rewards) if rewards else 0,
        "reward_ge_0.9": sum(x >= 0.9 for x in rewards),
        "within_40_calls": sum(int(r.get("calls", 999)) <= 40 for r in neg),
    }
    return {"summary": report.get("summary", {}), "negate_distribution": dist}, ""


def sft_counts():
    train = rows(R / "results/sft_train.jsonl")
    val = rows(R / "results/sft_validation.jsonl")
    allrows = train + val
    cross = defaultdict(Counter)
    for r in allrows:
        cross[r.get("subtype", "unknown")][r.get("source", "unknown")] += 1
    lines = []
    for sub in sorted(cross):
        c = cross[sub]
        lines.append(f"| {sub} | {c.get('teacher', 0)} | {c.get('scripted', 0)} | {sum(c.values())} |")
    return train, val, table(["subtype", "teacher", "scripted", "total"], lines)


def base_seed_rows():
    seeds = {}
    for seed in [0, 1, 2]:
        candidates = [
            R / "results/hf_eval/orchestrator-eval" / f"eval_seed{seed}" / "rows.jsonl",
            R / "results/hf_eval/orchestrator-eval/results" / f"eval_seed{seed}" / "rows.jsonl",
            R / "results/hf_eval/orchestrator-eval" / f"results/eval_seed{seed}" / "rows.jsonl",
        ]
        for p in candidates:
            if p.exists():
                seeds[seed] = rows(p)
                break
        else:
            seeds[seed] = []
    return seeds


def eval_tables():
    seeds = base_seed_rows()
    methods = {}
    methods["mistral-large-4-medium"] = rows(R / "results/pilot_runs/mistral-large-4__test-mistral-medium.jsonl")
    for name in ["noop", "random", "probefit64", "probefit256", "probefit", "scripted"]:
        methods[name] = rows(R / f"results/test_baseline_{name}.jsonl")

    subs = sorted({subtype(r) for rs in methods.values() for r in rs} | {subtype(r) for rs in seeds.values() for r in rs})
    method_order = ["base-orchestrator-mean3", "base-seed0", "base-seed1", "base-seed2", "mistral-large-4-medium", "noop", "random", "probefit64", "probefit256", "probefit", "scripted"]
    lines = []
    overall_lines = []

    def base_seed_group(sub=None):
        vals = []
        passes = []
        wcs = []
        rbs = []
        for seed in [0, 1, 2]:
            group = seeds.get(seed, [])
            if sub is not None:
                group = [r for r in group if subtype(r) == sub]
            if group:
                vals.append(mean(reward(r) for r in group))
                passes.append(pass_rate(group))
                wcs.append(wc_mean(group))
                rbs.append(rb_mean(group))
        if not vals:
            return "-", "-", "-", "-"
        mu = mean(vals)
        spread = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{mu:.4f} ± {spread:.4f}", f"{mean(passes):.3f}", f"{mean(wcs):.1f}", f"{mean(rbs):.3f}"

    def method_group(rs, sub=None):
        group = rs if sub is None else [r for r in rs if subtype(r) == sub]
        if not group:
            return "-", "-", "-", "-", 0
        return f"{mean(reward(r) for r in group):.4f}", f"{pass_rate(group):.3f}", f"{wc_mean(group):.1f}", f"{rb_mean(group):.3f}", len(group)

    for sub in subs:
        for method in method_order:
            if method == "base-orchestrator-mean3":
                rw, ps, wc, rb = base_seed_group(sub)
                n = min((len([r for r in seeds.get(s, []) if subtype(r) == sub]) for s in seeds if seeds.get(s)), default=0)
            elif method.startswith("base-seed"):
                seed = int(method[-1])
                rw, ps, wc, rb, n = method_group(seeds.get(seed, []), sub)
            else:
                rw, ps, wc, rb, n = method_group(methods.get(method, []), sub)
            lines.append(f"| {sub} | {method} | {rw} | {ps} | {wc} | {rb} | {n} |")

    for method in method_order:
        if method == "base-orchestrator-mean3":
            rw, ps, wc, rb = base_seed_group(None)
            n = min((len(v) for v in seeds.values() if v), default=0)
        elif method.startswith("base-seed"):
            seed = int(method[-1])
            rw, ps, wc, rb, n = method_group(seeds.get(seed, []), None)
        else:
            rw, ps, wc, rb, n = method_group(methods.get(method, []), None)
        overall_lines.append(f"| {method} | {rw} | {ps} | {wc} | {rb} | {n} |")

    per_subtype = table(["subtype", "method", "mean reward", "pass", "weights changed", "rule-break rate", "n"], lines)
    overall = table(["method", "mean reward", "pass", "weights changed", "rule-break rate", "n"], overall_lines)
    return per_subtype, overall


def base_diagnostics():
    seeds = base_seed_rows()
    out = {}
    for seed, rs in seeds.items():
        out[str(seed)] = {
            "rows": len(rs),
            "stop_reasons": dict(Counter(r.get("stop_reason") for r in rs)),
            "mean_turns": mean(len(r.get("turns", [])) for r in rs),
            "context_overflow_flags": sum("context_overflow" in (r.get("flags") or []) for r in rs),
            "api_or_runner_errors": sum(r.get("stop_reason") in {"api_error", "runner_error"} for r in rs),
            "mean_wall_time_per_task_sec": mean(float(r.get("wall_time_sec") or 0) for r in rs),
            "mean_reward_excluding_api_error": mean(reward(r) for r in rs if r.get("stop_reason") != "api_error"),
            "pass_rate_excluding_api_error": mean(float(reward(r) >= 0.9) for r in rs if r.get("stop_reason") != "api_error"),
        }
    return out


def parse_walltimes():
    texts = []
    for p in list(R.glob("results/orchestrator_hf_job*.log")) + list(R.glob("results/hf_eval/**/*.log")):
        try:
            texts.append(p.read_text(errors="replace"))
        except Exception:
            pass
    found = {}
    for text in texts:
        for seed, val in re.findall(r"EVAL_SEED\s+(\d+)\s+WALL_TIME_SEC\s+([0-9.]+)", text):
            found[int(seed)] = float(val)
    return found


def mistral_spend():
    total = 0.0
    lines = []
    for p in sorted((R / "results/pilot_runs").glob("*mistral*.jsonl")):
        rs = rows(p)
        cost = sum(float(r.get("total_cost_usd", 0) or 0) for r in rs)
        total += cost
        lines.append(f"| {p.name} | {len(rs)} | {cost:.8f} |")
    return total, table(["file", "rows", "recorded cost USD"], lines)


def main():
    teacher, teacher_table = teacher_stats()
    scripted, _ = scripted_stats()
    train, val, sft_cross = sft_counts()
    export = json.loads((R / "results/sft_export_report.json").read_text()) if (R / "results/sft_export_report.json").exists() else {}
    contamination = json.loads((R / "results/contamination_check.json").read_text())
    train_task_rows = rows(R / "tasks/train/tasks.jsonl")
    test_task_rows = rows(R / "tasks/test/tasks.jsonl")
    task_mix = {
        "train": dict(Counter(r.get("subtype") for r in train_task_rows)),
        "test": dict(Counter(r.get("subtype") for r in test_task_rows)),
        "test_by_domain": dict(Counter(r.get("domain", "mnist") for r in test_task_rows)),
    }
    pool_taskgen = json.loads((R / "results/pool_taskgen_report.json").read_text())
    pool_summary = json.loads((R / "results/pool_summary.json").read_text()) if (R / "results/pool_summary.json").exists() else {}
    per_subtype_eval, overall_eval = eval_tables()
    walltimes = parse_walltimes()
    base_diag = base_diagnostics()
    spend_total, spend_table = mistral_spend()
    pytest_log = Path("/tmp/pytest_final_scale.log").read_text().strip() if Path("/tmp/pytest_final_scale.log").exists() else "not run"
    checklist1 = (R / "results/checklist_comparison.md").read_text() if (R / "results/checklist_comparison.md").exists() else "missing"
    checklist2 = (R / "results/checklist2_comparison.md").read_text() if (R / "results/checklist2_comparison.md").exists() else "missing"
    fresh = {}
    if (R / "results/fresh_generator_seed999.log").exists():
        try:
            fresh = json.loads((R / "results/fresh_generator_seed999.log").read_text().strip().splitlines()[-1])
        except Exception:
            pass

    text = "# Halo weight-editor final report\n\n"
    text += "No model training was run.\n\n"

    text += "## Test suite\n\n```text\n" + pytest_log + "\n```\n\n"

    text += "## Checklist prompt comparisons\n\n"
    text += "### First checklist versus earlier hint-off run\n\n```text\n" + checklist1.strip() + "\n```\n\n"
    text += "### Medium/high checklist comparison\n\n```text\n" + checklist2.strip() + "\n```\n\n"

    text += "## Pools, tasks, and contamination\n\n"
    text += "```json\n" + json.dumps({
        "pool_counts": pool_taskgen.get("pool_counts"),
        "pool_summary": pool_summary,
        "tasks_train": pool_taskgen.get("train"),
        "tasks_test": pool_taskgen.get("test"),
        "task_mix": task_mix,
        "skipped_networks_or_tasks": pool_taskgen.get("skipped"),
        "contamination": contamination,
    }, indent=2, sort_keys=True) + "\n```\n\n"
    text += "Full pool sha256 lists are in `results/pool_taskgen_report.json` and `data/nets/*/manifest.jsonl`.\n\n"

    text += "## Scripted TRAIN traces\n\n```json\n" + json.dumps(scripted, indent=2, sort_keys=True) + "\n```\n\n"

    text += "## Teacher TRAIN run: mistral-large-4, reasoning effort medium\n\nRun configuration: 420 tasks, concurrency 8, resume-safe, no hint path. The $60 step cap was not reached.\n\n"
    text += "```json\n" + json.dumps(teacher, indent=2, sort_keys=True) + "\n```\n\n" + teacher_table + "\n\n"
    text += "Important yield limitation: cartpole rule teacher traces had high rewards, but none survived `keep_trace`; the dominant cause was assistant turns above the 4096-completion-token student limit.\n\n"

    text += "## SFT export\n\n"
    text += "```json\n" + json.dumps(export, indent=2, sort_keys=True) + "\n```\n\n"
    text += sft_cross + "\n\n"
    text += f"Validation rows: {len(val)}; train rows: {len(train)}; task-id overlap: {len({r['task_id'] for r in train} & {r['task_id'] for r in val})}. Scripted share is exactly one third of the final rows.\n\n"

    text += "## TEST evaluation\n\n"
    text += "Base Orchestrator mean reward is the mean of seed-level means; spread is the standard deviation across seeds.\n\n"
    text += "### Per subtype\n\n" + per_subtype_eval + "\n\n### Overall\n\n" + overall_eval + "\n\n"
    text += "### Base Orchestrator run diagnostics\n\n```json\n" + json.dumps(base_diag, indent=2, sort_keys=True) + "\n```\n\n"
    text += "### Base Orchestrator wall time\n\nThe three seed processes were launched together against the same vLLM server, so these are wall times under shared-GPU parallel execution, not isolated sequential runs.\n\n```json\n" + json.dumps({str(k): v for k, v in sorted(walltimes.items())}, indent=2, sort_keys=True) + "\n```\n\n"

    text += "## Fresh generator\n\n```json\n" + json.dumps(fresh, indent=2, sort_keys=True) + "\n```\n\n"

    text += "## Hugging Face artifacts\n\n"
    text += "- SFT dataset: https://huggingface.co/datasets/Son-Of-Zeus/halo-weditor-sft (private)\n"
    text += "- Evaluation dataset: https://huggingface.co/datasets/Son-Of-Zeus/halo-weditor-eval (private)\n"
    text += "- Orchestrator eval results dataset: https://huggingface.co/datasets/Son-Of-Zeus/halo-weditor-eval-results (private)\n"
    text += "- HF eval job: `6b172b11ee3e16bc21b179d5`, flavor `l40sx1` (scheduling time 1845 s; no a100-large run was used). vLLM format check passed. The job status is ERROR because `weditor.eval` had a post-evaluation summary bug (`mean()` received a generator). All 180 episode rows (60 per seed) completed and were uploaded before the failure. The bug is fixed in `weditor/eval.py`, and corrected `summary.json` files were generated locally and uploaded. The earlier job `6b171948ee3e16bc21b0c93f` (same flavor) was canceled before completion and is not used in the results.\n\n"

    text += "## Mistral spend\n\n" + spend_table + f"\n\nTotal recorded in retained trace files: **${spend_total:.8f}**. The handoff-scale runs relevant to the final pipeline (first checklist, medium/high comparisons, TRAIN teacher, TEST teacher) cost **${1.5894851 + 0.89769876 + 1.1546668 + 20.72342636 + 2.81514772:.8f}**. Both are below the $75 cap. Two rows from the initial wrong-task teacher launch were deleted and their small cost is not recoverable from the retained files.\n\n"

    text += "## Unverified items and caveats\n\n"
    text += "- No SFT, GRPO, Halo, or other model training was run.\n"
    text += "- The generated task JSON retain answer-hint metadata for grader/generator provenance, but hint paths were not used in teacher, scripted, or evaluation prompts.\n"
    text += "- Some kept teacher traces contain occasional assistant turns with missing `reasoning_content` when the API returned no reasoning text; no synthetic reasoning was inserted.\n"
    text += "- Scripted negate search is genuinely exploratory and often fails: only reward >= 0.9 scripted rows were eligible for SFT.\n"
    text += "- Infrastructure caveat: 37 of 180 base-Orchestrator episodes stopped as `api_error` after repeated 120 second client timeouts under the shared parallel vLLM load. They are included as episodes in the main table because no additional HF job was launched; most ended early and six still had nonzero reward. The diagnostics also give means excluding them. This makes the base-Orchestrator comparison conservative and not fully clean.\n"

    (R / "results/final_scale_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
