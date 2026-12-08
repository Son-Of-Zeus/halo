"""Write per-turn reasoning for scripted rows with Mistral Large 4 (one call per turn).

Turns within a row are independent (each sees only the original history with reasoning stripped
plus the action at that turn), so they run in parallel. Several rows also run in parallel.
Default concurrency is 16 concurrent HTTP calls (well under the 1000 req/min key limit).

The writer never sees later turns, the answer key, the hint, or the grade. Outgoing messages are
stripped of reasoning_content (fix A). Output is validated (non-empty; numbers must be visible in
the history or be small ints / arithmetic; no hint wording) and a turn is retried at most twice.

Hard cap is enforced before every call (thread-safe). Resume: task_ids already in --out are skipped.

Usage: PYTHONPATH=. python scripts/write_reasoning.py --in ROWS.jsonl --out OUT.jsonl --cap 5.0 [--workers 16] [--spent-so-far N]
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from weditor.llm import load_api_key
from weditor.prompts import SYSTEM_PROMPT

MODEL = "mistral-large-4-0"
IN_PRICE, CACHED_PRICE, OUT_PRICE = 0.70, 0.07, 2.10
URL = "https://api.mistral.ai/v1/chat/completions"

WRITER_SYSTEM = (
    "You are the engineer editing a small neural network through tools, thinking out loud just before "
    "you make one tool call. You are given the task, the tool calls and tool outputs so far, and the exact "
    "next tool call you are about to make. Write the short private reasoning (2 to 4 sentences, first person) "
    "that leads to that call. Rules: rely only on numbers that appear in the task or the tool outputs shown; "
    "you may do simple arithmetic on them and use small counting numbers. Never state which layer or unit is "
    "damaged, or which digit is the target, before a tool output you can see gives evidence for it. Do not "
    "mention a hint, an answer key, a grade, or future steps. Do not restate the tool call verbatim; explain why. "
    "Output only the reasoning text."
)

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def strip_reasoning(messages):
    out = []
    for m in messages:
        if isinstance(m, dict) and "reasoning_content" in m:
            m = {k: v for k, v in m.items() if k != "reasoning_content"}
        out.append(m)
    return out


def visible_text(messages):
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                parts.append(tc["function"]["arguments"])
    return "\n".join(parts)


def numbers_ok(reasoning, history_text):
    hist_nums = set(NUM.findall(history_text))
    hist_round = set()
    for n in hist_nums:
        try:
            hist_round.add(round(float(n), 2))
        except ValueError:
            pass
    bad = []
    for tok in NUM.findall(reasoning):
        val = float(tok)
        if tok in hist_nums:
            continue
        if val.is_integer() and abs(val) <= 64:
            continue
        if round(val, 2) in hist_round:
            continue
        shown = [float(x) for x in hist_nums]
        combos = set()
        for a in shown:
            combos.add(round(a, 2))
            for b in shown:
                for r in (a + b, a - b, a * b, a / b if b else None):
                    if r is not None:
                        combos.add(round(r, 2))
        if round(val, 2) in combos:
            continue
        bad.append(tok)
    return bad


def leakage_ok(reasoning):
    return not re.search(r"\bhint\b|answer key|reference solution|grade|reward", reasoning, re.I)


def clean_echo(text, name):
    return re.sub(r"\s*" + re.escape(name) + r"\s*\{.*\}\s*$", "", text, flags=re.S).strip()


def build_messages(trace, turn_index):
    msgs = trace["messages"]
    seen = -1
    cut = None
    action = None
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            seen += 1
            if seen == turn_index:
                cut = i
                action = m
                break
    history = strip_reasoning(msgs[:cut])
    call = (action.get("tool_calls") or [{}])[0].get("function", {})
    args = call.get("arguments", "{}")
    name = call.get("name", "")
    note = (
        f"The next tool call you are about to make is: {name} with arguments {args}. "
        "Write the private reasoning that leads to this call."
    )
    out = [{"role": "system", "content": WRITER_SYSTEM + "\n\nThe editing task setup:\n" + SYSTEM_PROMPT}]
    for m in history:
        if m.get("role") == "system":
            continue
        out.append(m)
    out.append({"role": "user", "content": note})
    return out, visible_text(history), name


class SpendCap:
    def __init__(self, start, cap):
        self.spent = float(start)
        self.cap = float(cap)
        self.lock = threading.Lock()
        self.consecutive_err = 0
        self.stop = False
        self.stop_reason = None

    def before_call(self):
        with self.lock:
            if self.stop or self.spent >= self.cap:
                self.stop = True
                self.stop_reason = self.stop_reason or "cap reached"
                return False
            return True

    def add(self, cost):
        with self.lock:
            self.spent += cost
            if self.spent >= self.cap:
                self.stop = True
                self.stop_reason = self.stop_reason or "cap reached"

    def note_ok(self):
        with self.lock:
            self.consecutive_err = 0

    def note_err(self):
        with self.lock:
            self.consecutive_err += 1
            if self.consecutive_err > 5:
                self.stop = True
                self.stop_reason = "too many consecutive API errors"
            return self.consecutive_err


def call_mistral(client, key, messages, cache_key):
    payload = {
        "model": MODEL,
        "messages": messages,
        "reasoning_effort": "medium",
        "max_tokens": 2048,
        "prompt_cache_key": cache_key,
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    resp = client.post(URL, json=payload, headers=headers)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    choice = data["choices"][0]["message"]
    content = choice.get("content")
    text = content if isinstance(content, str) else "".join(
        c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
    )
    usage = data.get("usage") or {}
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    out_tok = int(usage.get("completion_tokens", 0) or 0)
    cost = ((prompt - cached) * IN_PRICE + cached * CACHED_PRICE + out_tok * OUT_PRICE) / 1e6
    return text.strip(), cost


def write_one_turn(client, key, spend, trace, ti):
    """Return (ti, text, cost, failed)."""
    messages, hist, name = build_messages(trace, ti)
    text = None
    cost_total = 0.0
    for attempt in range(3):
        if not spend.before_call():
            break
        try:
            text, cost = call_mistral(client, key, messages, cache_key=f"{trace['task_id']}-t{ti}")
            spend.add(cost)
            cost_total += cost
            spend.note_ok()
        except Exception as e:
            n = spend.note_err()
            print(json.dumps({"api_error": str(e)[:200], "consecutive": n, "task": trace["task_id"], "turn": ti}), flush=True)
            time.sleep(min(20, 2 ** attempt))
            text = None
            continue
        text = clean_echo(text, name)
        bad = numbers_ok(text, hist)
        if text and len(text) > 15 and not bad and leakage_ok(text):
            return ti, text, cost_total, False
        text = None
    fallback = ""
    if ti < len(trace.get("turns", [])):
        fallback = trace["turns"][ti].get("reasoning", "") or ""
    return ti, fallback, cost_total, True


def process_row(client, key, spend, turn_pool, r, blank_only=False):
    # Uses turn_pool for HTTP calls. Safe to call from a separate row-pool thread.
    if spend.stop:
        return None
    n_turns = sum(1 for m in r["messages"] if m.get("role") == "assistant")
    # Align turn count with the turns list when present (teacher rows).
    n_turns = min(n_turns, len(r.get("turns") or list(range(n_turns)))) if r.get("turns") else n_turns
    if blank_only:
        todo = [ti for ti in range(n_turns) if not ((r["turns"][ti].get("reasoning") or "").strip())]
    else:
        todo = list(range(n_turns))
    results = {}
    failed_turns = 0
    row_cost = 0.0
    # Keep existing reasoning for turns we do not rewrite.
    for ti in range(n_turns):
        if ti not in todo and ti < len(r.get("turns", [])):
            results[ti] = r["turns"][ti].get("reasoning") or ""
    futs = [turn_pool.submit(write_one_turn, client, key, spend, r, ti) for ti in todo]
    for fut in as_completed(futs):
        ti, text, cost, failed = fut.result()
        results[ti] = text
        row_cost += cost
        if failed:
            failed_turns += 1
    row = dict(r)
    for ti, txt in results.items():
        if ti < len(row["turns"]):
            row["turns"][ti] = dict(row["turns"][ti], reasoning=txt)
    filled = len(todo)
    if blank_only:
        row["reasoning_source"] = ("mistral-large-4-backfill" if failed_turns == 0 else "mistral-large-4-backfill+fallback")
        row["backfill_turns"] = filled
        row["backfill_failed_turns"] = failed_turns
    else:
        row["reasoning_source"] = "mistral-large-4" if failed_turns == 0 else "mistral-large-4+fallback"
    row["reasoning_cost_usd"] = round(row_cost, 5)
    return row, row_cost, failed_turns, filled if blank_only else n_turns


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--spent-so-far", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--blank-only", action="store_true", help="Only fill turns whose reasoning is empty; keep existing reasoning.")
    a = ap.parse_args(argv)
    key = load_api_key()
    assert key, "no MISTRAL_API_KEY"
    rows = [json.loads(x) for x in open(a.src) if x.strip()]
    if a.limit:
        rows = rows[: a.limit]
    done = set()
    if os.path.exists(a.dst):
        for x in open(a.dst):
            if x.strip():
                done.add(json.loads(x)["task_id"])
    todo = [r for r in rows if r["task_id"] not in done]
    print(json.dumps({"resume_skip": len(done), "todo": len(todo), "workers": a.workers, "spent_so_far": a.spent_so_far, "blank_only": a.blank_only}), flush=True)
    spend = SpendCap(a.spent_so_far, a.cap)
    client = httpx.Client(timeout=600.0)
    write_lock = threading.Lock()
    out_f = open(a.dst, "a")
    failures = []
    # Two pools: turn_pool does the HTTP calls; row_pool schedules several rows at once so their
    # turns overlap. Splitting avoids a deadlock where every worker waits on futures that need
    # a free worker from the same pool.
    max_rows = max(1, min(4, a.workers // 4))
    with ThreadPoolExecutor(max_workers=a.workers) as turn_pool, ThreadPoolExecutor(max_workers=max_rows) as row_pool:
        row_futs = {}
        i = 0

        def launch_more():
            nonlocal i
            while i < len(todo) and len(row_futs) < max_rows and not spend.stop:
                r = todo[i]
                i += 1
                row_futs[row_pool.submit(process_row, client, key, spend, turn_pool, r, a.blank_only)] = r["task_id"]

        launch_more()
        while row_futs:
            for fut in as_completed(list(row_futs)):
                tid = row_futs.pop(fut)
                try:
                    result = fut.result()
                except Exception as e:
                    print(json.dumps({"row_error": str(e)[:200], "task": tid}), flush=True)
                    launch_more()
                    break
                if result is None:
                    launch_more()
                    break
                row, row_cost, failed_turns, n_turns = result
                with write_lock:
                    out_f.write(json.dumps(row, sort_keys=True) + "\n")
                    out_f.flush()
                if failed_turns:
                    failures.append({"task_id": tid, "failed_turns": failed_turns})
                print(json.dumps({"task_id": tid, "turns": n_turns, "row_cost": round(row_cost, 4), "spent": round(spend.spent, 4), "failed_turns": failed_turns}), flush=True)
                launch_more()
                break
            if spend.stop and not row_futs:
                break
    out_f.close()
    print(json.dumps({"DONE": True, "spent": round(spend.spent, 4), "stop_reason": spend.stop_reason, "failed_rows": len(failures), "failures": failures[:20]}), flush=True)


if __name__ == "__main__":
    main()
