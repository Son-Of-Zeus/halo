"""Filter existing teacher traces into SFT-ready traces, with the 28k prompt rule.

The traces in results/pilot_runs/mistral-large-4__teacher-train.jsonl were made WITHOUT live
truncation. They are not cut after the fact (an early assistant turn could then cite an output
the row no longer shows). Instead a row is dropped when its prompt is over 28,000 tokens at
any assistant turn. The existing filter (weditor.filters.keep_trace: reward >= 0.9, replay ok,
no cut-off turn at the 8,192 output limit, no hint, ...) is applied as before.

Usage:
  python -m weditor.filter_traces --in TRACES.jsonl --out FILTERED.jsonl

Tokens are counted with Orchestrator-8B's public tokenizer and chat template (downloaded once,
no weights), the 11 tool definitions and the row's own system prompt included. Rows are measured
as they are trained, with earlier assistant reasoning in the prompt (the larger, safer number);
the count without earlier reasoning is printed too.
"""
import argparse
import json
from collections import Counter, defaultdict

from weditor.context import TRUNCATION_THRESHOLD, orchestrator_tokenizer, trace_max_prompt_tokens
from weditor.filters import keep_trace
from weditor.tools import TOOL_SCHEMAS


def filter_traces(traces, tokenizer=None, threshold=TRUNCATION_THRESHOLD, tools=TOOL_SCHEMAS):
    """Return (kept, report). Each trace gets no new fields; the file content is unchanged."""
    kept = []
    per_type = defaultdict(Counter)
    reasons = Counter()
    over_only = Counter()
    maxima = []
    for trace in traces:
        key = trace.get("subtype", "?")
        per_type[key]["total"] += 1
        ok, why = keep_trace(trace)
        # Measure every row, so the table also shows rows another rule already drops.
        trained = trace_max_prompt_tokens(trace, tools, tokenizer, with_reasoning=True)
        live = trace_max_prompt_tokens(trace, tools, tokenizer, with_reasoning=False)
        maxima.append(trained)
        over = trained > threshold
        for r in why:
            reasons[r] += 1
        if over:
            reasons["prompt_over_28k"] += 1
            per_type[key]["over_28k_any_row"] += 1
        if ok and over:
            over_only[key] += 1
            per_type[key]["dropped_only_by_28k"] += 1
        if ok and not over:
            kept.append(trace)
            per_type[key]["kept"] += 1
        else:
            per_type[key]["dropped"] += 1
        if live > threshold:
            per_type[key]["over_28k_without_reasoning"] += 1
    report = {
        "rows_in": len(maxima),
        "rows_kept": len(kept),
        "rows_dropped": len(maxima) - len(kept),
        "dropped_only_by_28k_rule": sum(over_only.values()),
        "drop_reasons_all_rows": dict(reasons),
        "per_task_type": {k: dict(v) for k, v in sorted(per_type.items())},
        "max_prompt_tokens_over_all_rows": max(maxima, default=0),
    }
    return kept, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", required=True, help="teacher traces jsonl")
    p.add_argument("--out", dest="dst", required=True, help="filtered traces jsonl to write")
    p.add_argument("--threshold", type=int, default=TRUNCATION_THRESHOLD)
    a = p.parse_args(argv)
    with open(a.src) as f:
        traces = [json.loads(x) for x in f if x.strip()]
    tok = orchestrator_tokenizer()
    kept, rep = filter_traces(traces, tok, a.threshold)
    with open(a.dst, "w") as f:
        for t in kept:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    print(f"rows in: {rep['rows_in']}   kept: {rep['rows_kept']}   dropped: {rep['rows_dropped']}")
    print(f"dropped ONLY because of the {a.threshold} token rule (would otherwise be kept): {rep['dropped_only_by_28k_rule']}")
    print(f"largest prompt over all rows: {rep['max_prompt_tokens_over_all_rows']} tokens")
    print("drop reasons (a row can have several):", json.dumps(rep["drop_reasons_all_rows"], sort_keys=True))
    print(f"{'task type':<10} {'total':>6} {'kept':>6} {'dropped':>8} {'only by 28k':>12} {'>28k (any)':>11} {'>28k no reasoning':>18}")
    for k, v in rep["per_task_type"].items():
        print(f"{k:<10} {v.get('total',0):>6} {v.get('kept',0):>6} {v.get('dropped',0):>8} {v.get('dropped_only_by_28k',0):>12} {v.get('over_28k_any_row',0):>11} {v.get('over_28k_without_reasoning',0):>18}")
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
