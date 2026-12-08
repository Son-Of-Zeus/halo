import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def short(x, n=500):
    x = " ".join(str(x).split())
    return x[:n] + ("..." if len(x) > n else "")


def excerpt(row, max_turns=3):
    lines = [f"task={row.get('task_id')} reward={row.get('reward')} stop={row.get('stop_reason')} flags={row.get('flags')}"]
    count = 0
    for turn in row.get("turns", []):
        if count >= max_turns:
            break
        if not (turn.get("reasoning") or turn.get("tool_calls") or turn.get("content")):
            continue
        lines.append(f"turn {turn.get('turn')} reasoning: {short(turn.get('reasoning') or '', 650)}")
        if turn.get("content"):
            lines.append(f"content: {short(turn.get('content'), 250)}")
        for call in (turn.get("tool_calls") or [])[:2]:
            lines.append(f"tool_call {call.get('name')} args={short(json.dumps(call.get('args', {}), separators=(',', ':')), 260)}")
        count += 1
    for rowlog in row.get("env_log", [])[:3]:
        lines.append(f"tool_result {rowlog.get('name')}: {short(rowlog.get('result'), 300)}")
    return "\n".join(lines)


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main():
    out = {}
    large = [r for r in load(ROOT / "results/pilot_runs/mistral-large-4__hint-on.jsonl") if r.get("reward", 0) >= 0.9 and r.get("turns")]
    out["large4_hinted_passing"] = excerpt(large[0])
    glm = [r for r in load(ROOT / "results/pilot_runs/glm-5.4__hint-on.jsonl") if r.get("turns")]
    glm.sort(key=lambda r: (r.get("reward", 0), -len(r.get("turns", []))), reverse=True)
    out["glm"] = excerpt(glm[0])
    op = ROOT / "results/pilot_runs/orchestrator-8b__hint-off.jsonl"
    if op.exists():
        rows = [r for r in load(op) if r.get("turns")]
        if rows:
            rows.sort(key=lambda r: (r.get("reward", 0), len(r.get("turns", []))))
            out["orchestrator_failing"] = excerpt(rows[0])
    text = "\n\n".join(f"===== {k} =====\n{v}" for k, v in out.items()) + "\n"
    (ROOT / "results/live_trace_excerpts.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
