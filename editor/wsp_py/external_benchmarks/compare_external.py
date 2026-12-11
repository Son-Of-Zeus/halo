#!/usr/bin/env python3
"""Compare base vs ep1 on the official WeightBench / WEBench runs written by run_cases.py.

    python compare_external.py RESULTS_ROOT base_noreason ep1_noreason [more labels]

Reads RESULTS_ROOT/<label>/<benchmark>/<case>/result.json. WeightBench score = s_wb (quarantined/failed = 0);
WEBench score = 1.0 if the official gates were met (functional pass, audit still pending) else 0.0.
Cases with state infrastructure_error/timed_out are counted separately, never silently as 0 in the mean of 'scored'.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

def load(root, label):
    rows = []
    for p in sorted((Path(root) / label).glob("*/*/result.json")):
        try: rows.append(json.loads(p.read_text()))
        except json.JSONDecodeError: pass
    return rows

def summarize(rows):
    out = {}
    for bench in ("weightbench", "webench"):
        rs = [r for r in rows if r.get("benchmark") == bench]
        if not rs: continue
        scored = [r for r in rs if r.get("score") is not None and r.get("state") in ("completed", "quarantined", "audit_pending")]
        groups = defaultdict(list)
        for r in scored: groups[r.get("group", "?")].append(float(r["score"]))
        gm = {g: round(sum(v) / len(v), 4) for g, v in sorted(groups.items())}
        calls = sum(r.get("n_tool_calls", 0) or 0 for r in rs); errs = sum(r.get("n_tool_errors", 0) or 0 for r in rs)
        out[bench] = {"n": len(rs), "scored": len(scored),
                      "mean": round(sum(float(r["score"]) for r in scored) / len(scored), 4) if scored else None,
                      "group_mean": gm, "group_mean_of_means": round(sum(gm.values()) / len(gm), 4) if gm else None,
                      "infra_or_timeout": sum(r.get("state") in ("infrastructure_error", "timed_out") for r in rs),
                      "quarantined": sum(r.get("state") == "quarantined" for r in rs),
                      "stop_reasons": {k: sum(r.get("stop_reason") == k for r in rs) for k in sorted({r.get("stop_reason") for r in rs if r.get("stop_reason")})},
                      "tool_error_rate": round(errs / calls, 4) if calls else 0.0}
    return out

def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2: print(__doc__); return 2
    root, labels = a[0], a[1:]
    sums = {l: summarize(load(root, l)) for l in labels}
    for bench in ("weightbench", "webench"):
        if not any(bench in s for s in sums.values()): continue
        print(f"\n=== {bench} ===")
        print("%-22s %4s %6s %8s %8s %6s %5s %8s" % ("label", "n", "scored", "mean", "grp-mean", "infra", "quar", "toolerr"))
        for l, s in sums.items():
            b = s.get(bench)
            if b: print("%-22s %4d %6d %8s %8s %6d %5d %8s" % (l, b["n"], b["scored"], b["mean"], b["group_mean_of_means"], b["infra_or_timeout"], b["quarantined"], b["tool_error_rate"]))
        groups = sorted({g for s in sums.values() for g in s.get(bench, {}).get("group_mean", {})})
        print("%-14s" % "group" + "".join("%-22s" % l for l in labels))
        for g in groups: print("%-14s" % g + "".join("%-22s" % sums[l].get(bench, {}).get("group_mean", {}).get(g, "-") for l in labels))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
