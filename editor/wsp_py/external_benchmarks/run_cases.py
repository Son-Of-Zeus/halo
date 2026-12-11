#!/usr/bin/env python3
"""Run official WeightBench / WEBench cases through tool_benchmark_agent.py and write one result.json per case.

    python run_cases.py weightbench --bench-root DIR --out OUT --label ep1_noreason --model ep1 --url http://127.0.0.1:8000/v1 \
        --agent-python AGENT_VENV/bin/python --agent-file AGENT_VENV/halocomp_tool_agent.py --harness-python HARNESS_VENV/bin/python \
        [--cases TR05-DEAD-001,...] [--reasoning-mode noreason] [--port 8000]
    python run_cases.py webench --bench-root DIR --out OUT --label ... --model ... --url ... --harness-python WEB_VENV/bin/python
CPU/GPU placement is the caller's job (WB_DEVICE env). Never prints keys. Cases come from suite_manifest.json.
"""
import argparse, json, os, shlex, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
GPU_WB = {"TR03-PAIR-001", "TR03-PAIR-003", "TR03-PAIR-005"}

def manifest(): return json.loads((HERE / "suite_manifest.json").read_text())

def last_summary(path):
    s = {}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try: d = json.loads(line)
            except json.JSONDecodeError: continue
            if isinstance(d, dict) and d.get("type") == "halocomp.summary": s = d
    return s

def write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(rec, indent=1, default=str) + "\n")

def run_weightbench(a, case, attempt):
    root = Path(a.bench_root) / "weightbench"; alias = a.label.replace("/", "-")
    agent = shlex.join([a.agent_python, a.agent_file, "weightbench", "--url", a.url, "--model", a.model, "--prompt-file", "{prompt_file}",
                        "--max-turns", "{max_turns}", "--reasoning-mode", a.reasoning_mode])
    env = {**os.environ, "WB_DEVICE": "cuda" if case in GPU_WB else "cpu", "WB_TORCH_THREADS": "2", "WB_AGENT_VENV": str(Path(a.agent_python).parent.parent)}
    cmd = [a.harness_python, "-m", "weightbench", "run", "--task", case, "--seed", "0", "--sample", str(attempt), "--agent", "cmd", "--model", alias,
           "--agent-cmd", agent, "--allow-port", str(a.port), "--python-agent", "--agent-transcript-format", "codex-json"]
    rec = {"benchmark": "weightbench", "case": case, "group": case.split("-")[0], "model": a.model, "label": a.label, "attempt": attempt}
    t = time.time()
    try:
        subprocess.run(cmd, cwd=root, env=env, check=True, timeout=a.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        rd = root / "runs" / f"{case}__cmd-{alias}__s0__r{attempt}"
        raw = json.loads((rd / "result.json").read_text())
        if not raw.get("ledger_ok"): raise ValueError("invalid ledger")
        q = bool(raw.get("quarantined"))
        rec.update(state="quarantined" if q else "completed", score=0.0 if q else raw["s_wb"], raw_score=raw["s_wb"], audit_flags=raw.get("audit_flags", []), raw=str(rd / "result.json"))
        rec.update({k: v for k, v in last_summary(rd / "transcript.jsonl").items() if k in ("stop_reason", "n_turns", "n_tool_calls", "n_tool_errors", "n_python_calls", "n_python_errors", "completion_tokens_total", "wb_submitted")})
    except subprocess.TimeoutExpired: rec.update(state="timed_out", score=None)
    except Exception as exc: rec.update(state="infrastructure_error", score=None, error=f"{type(exc).__name__}: {exc}")
    rec["elapsed_s"] = round(time.time() - t, 1); return rec

def run_webench(a, case, attempt, spec):
    root = Path(a.bench_root) / "webench"; bundle = root / spec["terminal_case"]; art = Path(a.out) / a.label / "webench" / case / f"attempt-{attempt:03d}"
    env = {**os.environ, "WEBENCH_ROOT_MAP": f"/WEBENCH_TASK={bundle}"}
    cmd = [a.harness_python, str(HERE / "tool_benchmark_agent.py"), "webench", "--url", a.url, "--model", a.model, "--prompt-file", str(bundle / "original-harness" / "contract.fields.json"),
           "--harness", str(root / "webench_harness"), "--output", str(art), "--reasoning-mode", a.reasoning_mode]
    rec = {"benchmark": "webench", "case": case, "group": spec["category"], "model": a.model, "label": a.label, "attempt": attempt}
    t = time.time()
    try:
        subprocess.run(cmd, cwd=root, env=env, check=True, timeout=a.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        raw = json.loads((art / "result.json").read_text()); ge = raw.get("grader_error")
        if ge and not (ge.startswith("no gradable submission") or ge.startswith("malformed submission")): raise ValueError("WEBench grading failed: " + ge)
        rec.update(state="audit_pending" if raw["gates_met"] else "completed", functional_pass=bool(raw["gates_met"]), score=1.0 if raw["gates_met"] else 0.0, submission_error=ge, raw=str(art / "result.json"))
        s = json.loads((art / "adapter_summary.json").read_text())
        rec.update({k: s.get(k) for k in ("stop_reason", "n_turns", "n_tool_calls", "n_tool_errors", "n_python_calls", "n_python_errors", "completion_tokens_total")})
    except subprocess.TimeoutExpired: rec.update(state="timed_out", score=None)
    except Exception as exc: rec.update(state="infrastructure_error", score=None, error=f"{type(exc).__name__}: {exc}")
    rec["elapsed_s"] = round(time.time() - t, 1); return rec

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=["weightbench", "webench"]); p.add_argument("--bench-root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--label", required=True); p.add_argument("--model", required=True); p.add_argument("--url", required=True)
    p.add_argument("--harness-python", required=True); p.add_argument("--agent-python"); p.add_argument("--agent-file")
    p.add_argument("--cases"); p.add_argument("--smoke", action="store_true"); p.add_argument("--reasoning-mode", default="noreason", choices=["reason", "noreason"])
    p.add_argument("--port", type=int, default=8000); p.add_argument("--timeout", type=float, default=4 * 3600); p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv); m = manifest()
    if a.benchmark == "weightbench":
        if not (a.agent_python and a.agent_file): p.error("weightbench needs --agent-python and --agent-file")
        cases = [{"id": c} for c in m["weightbench"]["episodes"]]
    else:
        cases = [{"id": c["case_id"], **c} for c in m["webench"]["episodes"]]
    if a.smoke: cases = [c for c in cases if c["id"] in m["smoke"][a.benchmark]]
    if a.cases: want = set(a.cases.split(",")); cases = [c for c in cases if c["id"] in want]
    for c in cases:
        d = Path(a.out) / a.label / a.benchmark / c["id"]; rp = d / "result.json"
        if rp.exists() and json.loads(rp.read_text()).get("state") != "infrastructure_error": print("skip (done)", c["id"]); continue
        attempt = len(list(d.glob("attempt-*"))) if d.exists() else 0
        d.mkdir(parents=True, exist_ok=True); (d / f"attempt-{attempt:03d}").mkdir(exist_ok=True)
        if a.dry_run: print("would run", a.benchmark, c["id"], "attempt", attempt); continue
        rec = run_weightbench(a, c["id"], attempt) if a.benchmark == "weightbench" else run_webench(a, c["id"], attempt, c)
        write(rp, rec); print(a.label, c["id"], rec["state"], rec.get("score"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
