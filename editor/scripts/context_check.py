"""Context check for the 28k truncation rule (CPU only, no model, no API).

Part A (synthetic worst case): run the real run_episode loop with a scripted fake model, on a
CNN-shaped and a CartPole-shaped network, 40 tool calls (the call budget; 2 calls per turn for
the first 10 turns because an episode has at most 30 model turns), always calling the tools
with the largest real outputs, and assistant turns of 0 ... 8,192 tokens of visible text.
Every scenario is run with the rule ON (the production code) and OFF (threshold removed).
Prompt tokens are counted with Orchestrator-8B's tokenizer and chat template, tool definitions
and system prompt included. "Would overflow" = prompt > 32,768 (40,960 - 8,192): vLLM would
reject the next request.

Part B (real rows): the 177 SFT rows in staging/sft (118 teacher, 59 scripted). Prompts are
measured as trained (earlier reasoning included) and as sent to the model (no earlier reasoning).

Run: cd editor && PYTHONPATH=. python scripts/context_check.py [out.json]
Needs local stand-in nets in data/ (the real ones are not in the repo); see HALO-NOTES.md.
"""
import json
import sys
from pathlib import Path

import httpx

import weditor.runner as runner
from weditor.context import HARD_PROMPT_LIMIT, TRUNCATION_THRESHOLD, fit_context, make_token_counter, orchestrator_tokenizer
from weditor.llm import ChatClient
from weditor.models import get_model
from weditor.tasks import load_net, load_tasks
from weditor.tools import Env, TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parent.parent
TASKS = {t.id: t for t in load_tasks(ROOT / "tasks/pilot/tasks.jsonl")}
TOK = orchestrator_tokenizer()
COUNT = make_token_counter(TOOL_SCHEMAS, TOK)


def n_tokens(text):
    return len(TOK.encode(text))


def text_of(tokens):
    if tokens <= 0:
        return ""
    unit = "the probe accuracy changed after the edit so check the unit again "
    reps = tokens // n_tokens(unit) + 1
    out = unit * reps
    ids = TOK.encode(out)[:tokens]
    return TOK.decode(ids)


def candidate_calls(task, env):
    names = env.net.layer_names
    calls = [("describe_network", {}), ("weight_stats", {"layer": names[-2]}) if len(names) > 1 else ("weight_stats", {"layer": names[0]})]
    for layer in names:
        calls.append(("weight_stats", {"layer": layer}))
        lay = env.net.layer(layer)
        row = int(lay.weight[0].numel())
        count = min(row, 255)
        units = max(1, 256 // (count + 1))
        calls.append(("read_weights", {"layer": layer, "units": list(range(min(units, lay.weight.shape[0]))), "start": 0, "count": count}))
    if task.domain == "cartpole":
        calls.append(("run_episodes", {"n": 1}))
        calls.append(("run_target", {"n": 64, "examples": 8}))
    else:
        for layer in names:
            calls.append(("run_target", {"n": 64, "examples": 8, "layer": layer}))
    return calls


def biggest_calls(task):
    """The call (per tool) with the most tokens in its real output, largest first."""
    env = Env(task, load_net(task.start_net_file))
    sized = []
    for name, args in candidate_calls(task, env):
        probe = Env(task, load_net(task.start_net_file))
        text, _ = probe.call(name, args)
        if "error" in text[:12]:
            continue
        sized.append((n_tokens(text), name, args))
    sized.sort(key=lambda x: -x[0])
    return sized


def plan(task, calls_per_turn_first=2):
    """40 calls over <= 30 turns: 10 turns with 2 calls, 20 turns with 1 call."""
    big = biggest_calls(task)
    pool = [(n, a) for _, n, a in big if n in ("read_weights", "run_target", "weight_stats", "run_episodes")]
    turns, k = [], 0
    for t in range(30):
        per = calls_per_turn_first if t < 10 else 1
        batch = []
        for _ in range(per):
            batch.append(pool[k % min(len(pool), 4)])
            k += 1
        turns.append(batch)
    return turns, big[:5]


def completion(text, calls):
    tool_calls = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]
    msg = {"role": "assistant", "content": text, "tool_calls": tool_calls}
    return {"choices": [{"index": 0, "finish_reason": "stop", "message": msg}], "usage": {"prompt_tokens": 0, "completion_tokens": n_tokens(text)}}


def run_scenario(task, turns, assistant_tokens, rule_on):
    text = text_of(assistant_tokens)
    responses = [completion(text, batch) for batch in turns]
    sizes = []

    def counter(msgs):
        n = COUNT(msgs)
        sizes.append(n)
        return n

    original = runner.fit_context
    if not rule_on:
        runner.fit_context = lambda m, c: fit_context(m, c, threshold=10**9)
    try:
        client = ChatClient(get_model("orchestrator-8b"), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=responses.pop(0)) if responses else httpx.Response(500, json={})), base_url="http://fake/v1/chat/completions")
        trace = runner.run_episode(task, get_model("orchestrator-8b"), False, client=client, token_counter=counter)
    finally:
        runner.fit_context = original
    peak = max(t.get("prompt_tokens", 0) for t in trace["turns"]) if trace["turns"] else 0
    turn_peak = [t.get("prompt_tokens", 0) for t in trace["turns"]]
    return {
        "stop_reason": trace["stop_reason"],
        "model_turns": len(trace["turns"]),
        "tool_calls_used": trace["tool_calls_used"],
        "max_prompt_tokens": max(peak, trace["max_prompt_tokens"]),
        "truncation_triggered": bool(trace["context_events"]),
        "outputs_replaced": len(trace["context_events"]),
        "would_overflow_32768": max(peak, trace["max_prompt_tokens"]) > HARD_PROMPT_LIMIT,
        "context_overflow": trace["stop_reason"] == "context_overflow",
        "first_turn_over_threshold": next((i for i, v in enumerate(turn_peak) if v > TRUNCATION_THRESHOLD), None),
    }


def part_a():
    out = {}
    for label, tid in [("cnn", "cnn-repair-negate-conv3"), ("cartpole", "cartpole-rule-a-x")]:
        task = TASKS[tid]
        turns, top = plan(task)
        rows = []
        for t in (0, 300, 1000, 2000, 4000, 8192):
            on = run_scenario(task, turns, t, True)
            off = run_scenario(task, turns, t, False)
            rows.append({"assistant_text_tokens_per_turn": t, "rule_on": on, "rule_off": off})
            print(label, t, "ON", on["max_prompt_tokens"], on["stop_reason"], "OFF", off["max_prompt_tokens"], off["stop_reason"], flush=True)
        out[label] = {"task": tid, "largest_tool_outputs_tokens": [(n, name) for n, name, _ in top], "scenarios": rows}
    return out


def strip_reasoning(msgs):
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]


def part_b():
    rows = []
    for name in ("sft_train.jsonl", "sft_validation.jsonl"):
        rows += [json.loads(x) for x in open(ROOT / "staging/sft" / name) if x.strip()]
    res = []
    for r in rows:
        msgs = r["prompt"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        entry = {"source": r["source"], "subtype": r["subtype"]}
        for label, m in (("trained", msgs), ("sent", strip_reasoning(msgs))):
            prompt = m[:last]
            entry[f"{label}_max_prompt"] = COUNT(prompt)
            copy = json.loads(json.dumps(prompt))
            fit = fit_context(copy, COUNT)
            entry[f"{label}_triggers"] = bool(fit["events"]) or fit["overflow"]
            entry[f"{label}_overflow"] = fit["overflow"]
            entry[f"{label}_after"] = fit["tokens"]
        res.append(entry)
    def summ(sel):
        xs = [e for e in res if sel(e)]
        if not xs:
            return {}
        out = {"rows": len(xs)}
        for label in ("trained", "sent"):
            v = sorted(e[f"{label}_max_prompt"] for e in xs)
            out[label] = {"max_prompt_tokens": v[-1], "median": v[len(v) // 2], "p95": v[int(0.95 * (len(v) - 1))],
                          "rows_over_28000": sum(x > TRUNCATION_THRESHOLD for x in v), "rows_over_32768": sum(x > HARD_PROMPT_LIMIT for x in v),
                          "truncation_trigger_rate": sum(e[f"{label}_triggers"] for e in xs) / len(xs), "overflow_rows": sum(e[f"{label}_overflow"] for e in xs)}
        return out
    return {"all": summ(lambda e: True), "teacher": summ(lambda e: e["source"] == "teacher"), "scripted": summ(lambda e: e["source"] == "scripted")}


if __name__ == "__main__":
    report = {"part_a_synthetic": part_a(), "part_b_real_sft_rows": part_b()}
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "staging/context_check/report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report["part_b_real_sft_rows"], indent=1, sort_keys=True))
