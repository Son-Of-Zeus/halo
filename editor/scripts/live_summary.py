import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def valid_rate(r):
    calls = r.get("env_log", [])
    if not calls:
        return 1.0
    bad = 0
    for c in calls:
        try:
            bad += int("error" in json.loads(c.get("result", "{}")))
        except Exception:
            bad += 1
    return 1 - bad / len(calls)


def summarize():
    out = {}
    for p in sorted((ROOT / "results" / "pilot_runs").glob("*.jsonl")):
        rs = rows(p)
        usage = [u for r in rs for u in r.get("usage", [])]
        cached = [(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for u in usage]
        out[p.stem] = {
            "episodes": len(rs),
            "mean_reward": sum(r.get("reward", 0) for r in rs) / len(rs) if rs else 0,
            "pass_rate": sum(r.get("reward", 0) >= .9 for r in rs) / len(rs) if rs else 0,
            "cost": sum(r.get("total_cost_usd", 0) for r in rs),
            "stops": dict(Counter(r.get("stop_reason") for r in rs)),
            "tool_valid_mean": sum(valid_rate(r) for r in rs) / len(rs) if rs else 0,
            "context_overflows": sum("context_overflow" in r.get("flags", []) or r.get("stop_reason") == "context_overflow" for r in rs),
            "leak_hint_word": sum(r.get("leak_flags", {}).get("hint_word", False) for r in rs),
            "leak_hint_quote": sum(r.get("leak_flags", {}).get("hint_quote", False) for r in rs),
            "replay_ok_rate": sum(bool(r.get("replay_ok")) for r in rs) / len(rs) if rs else 0,
            "cached_usage_entries_nonzero": sum(x > 0 for x in cached),
            "cached_usage_entries": len(cached),
            "reasoning_episodes": sum(any(t.get("reasoning") for t in r.get("turns", [])) for r in rs),
            "api_errors": sum(r.get("stop_reason") == "api_error" for r in rs),
        }
    return out


if __name__ == "__main__":
    x = summarize()
    (ROOT / "results" / "live_run_summary.json").write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")
    print(json.dumps(x, indent=2, sort_keys=True))
