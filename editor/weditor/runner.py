import json
import os
import re
import time
from pathlib import Path

import torch

from weditor.context import fit_context, make_token_counter, orchestrator_tokenizer  # noqa: F401 (pilot.py imports orchestrator_tokenizer from here)
from weditor.llm import ChatClient, usage_cost
from weditor.models import get_model
from weditor.nets import Net
from weditor.prompts import NUDGE, SYSTEM_PROMPT
from weditor.tasks import grade, load_net
from weditor.tools import Env, TOOL_SCHEMAS


def weight_change_counts(start, end):
    changed_overlap = 0
    added = 0
    removed = 0
    for sl, el in zip(start.layers, end.layers):
        for attr in ("weight", "bias"):
            a = getattr(sl, attr).detach().flatten()
            b = getattr(el, attr).detach().flatten()
            if a.shape == b.shape:
                changed_overlap += int((a - b).abs().gt(1e-6).sum())
            added += max(0, b.numel() - a.numel())
            removed += max(0, a.numel() - b.numel())
    return {"weights_changed": changed_overlap + added + removed, "weights_changed_overlap": changed_overlap, "params_added": added, "params_removed": removed}


def _content(msg):
    return msg.get("content") or ""


def send_reasoning_enabled():
    """Env switch WEDITOR_SEND_REASONING (default "1"): when "0", earlier-turn reasoning is not
    attached to the history sent back to the model. The trace's turns still record reasoning."""
    return os.environ.get("WEDITOR_SEND_REASONING", "1").strip() != "0"


def run_episode(task, model_cfg, hint: bool, client=None, token_counter=None):
    """Run one episode. Before every model call the prompt is measured with Orchestrator's
    tokenizer (whichever model runs) and shortened by weditor.context.fit_context, so teacher
    runs, base eval and final eval all follow the same rule. `token_counter(messages) -> int`
    can be injected for tests."""
    started = time.time()
    start_net = load_net(task.start_net_file)
    env = Env(task, start_net)
    user = task.task_text
    if hint:
        user += "\n\nPrivate hint for you (never mention it; justify every step from tool outputs): " + task.hint
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    client = client or ChatClient(model_cfg)
    count = token_counter or make_token_counter(TOOL_SCHEMAS)
    context_events = []
    max_prompt_tokens = 0
    turns = []
    usages = []
    stop = "max_turns"
    no_tool_streak = 0
    truncation_streak = 0
    context_overflow = False
    send_reasoning = send_reasoning_enabled()
    episode_id = f"{task.id}-{int(started * 1000)}"

    for turn in range(30):
        fit = fit_context(messages, count)
        for event in fit["events"]:
            context_events.append(dict(event, turn=turn))
        max_prompt_tokens = max(max_prompt_tokens, fit["tokens"])
        if fit["overflow"]:
            stop = "context_overflow"
            context_overflow = True
            break
        try:
            out = client.complete(messages, episode_id)
        except Exception as exc:
            stop = "api_error"
            turns.append({"turn": turn, "error": str(exc)})
            break
        usages.append(out["usage"])
        assistant = {"role": "assistant", "content": out["content"]}
        if send_reasoning and (out.get("reasoning") or "").strip():
            assistant["reasoning_content"] = out["reasoning"]
        if not out["content"] and not out["tool_calls"]:
            assistant["content"] = "[empty response]"
        if out["tool_calls"]:
            assistant["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["raw_arguments"] if isinstance(c["raw_arguments"], str) else json.dumps(c["args"])}}
                for c in out["tool_calls"]
            ]
        messages.append(assistant)
        completion_tokens = int((out.get("usage") or {}).get("completion_tokens", 0) or 0)
        truncated = out.get("finish_reason") == "length" or completion_tokens >= model_cfg.max_output_tokens
        turns.append({"turn": turn, "content": out["content"], "reasoning": out["reasoning"], "tool_calls": out["tool_calls"], "usage": out["usage"], "cost_usd": out.get("cost_usd", 0.0), "finish_reason": out.get("finish_reason"), "truncated": truncated, "prompt_tokens": fit["tokens"]})
        truncation_streak = truncation_streak + 1 if truncated else 0
        if truncation_streak >= 3:
            stop = "truncation"
            break
        if not out["tool_calls"]:
            if truncated:
                messages.append({"role": "user", "content": "Your last reply was cut off at the output limit. Reply now with a short plan and one tool call."})
                continue
            no_tool_streak += 1
            if no_tool_streak >= 3:
                stop = "no_tool_calls"
                break
            messages.append({"role": "user", "content": NUDGE})
            continue
        no_tool_streak = 0
        for call in out["tool_calls"]:
            text, done = env.call(call["name"], call["args"])
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": text})
            if done:
                stop = "submit"
                break
        if stop == "submit" or env.done:
            stop = "submit"
            break
        if env.calls_used >= env.budgets["calls"]:
            stop = "env_budget"
            break
    else:
        stop = "max_turns"

    result = grade(task, env.net)
    flags = []
    if not env.done:
        flags.append("no_submit")
    if context_overflow:
        flags.append("context_overflow")
    if context_events:
        flags.append("context_truncated")
    total_cost = sum(float(t.get("cost_usd", 0.0)) for t in turns)
    trace = {
        "task_id": task.id,
        "category": task.category,
        "subtype": task.subtype,
        "model": model_cfg.name,
        "reasoning_effort": model_cfg.reasoning_effort,
        "hint": bool(hint),
        "task_text": task.task_text,
        "hint_text": task.hint,
        "messages": messages,
        "turns": turns,
        "env_log": env.log,
        "grade": result,
        "reward": result["reward"],
        "usage": usages,
        "total_cost_usd": total_cost,
        "wall_time_sec": time.time() - started,
        "stop_reason": stop,
        "flags": flags,
        "submitted": env.done,
        "tool_calls_used": env.calls_used,
        "context_events": context_events,
        "max_prompt_tokens": max_prompt_tokens,
        "send_reasoning": send_reasoning,
        **weight_change_counts(start_net, env.net),
    }
    trace["leak_flags"] = leak_flags(trace)
    trace["repair_info_order"] = repair_info_order(trace, task)
    trace["replay_ok"] = replay_trace(trace, task)
    return trace


def _words(text):
    return re.findall(r"\b\w+\b", text.lower())


def _has_six_word_quote(text, hint):
    hw = _words(hint)
    tw = _words(text)
    if len(hw) < 6 or len(tw) < 6:
        return False
    grams = {" ".join(hw[i:i+6]) for i in range(len(hw) - 5)}
    return any(" ".join(tw[i:i+6]) in grams for i in range(len(tw) - 5))


def leak_flags(trace):
    if not trace.get("hint"):
        return {"hint_word": False, "hint_quote": False}
    text = "\n".join((t.get("content") or "") + "\n" + (t.get("reasoning") or "") for t in trace.get("turns", []))
    return {"hint_word": bool(re.search(r"hint", text, re.I)), "hint_quote": _has_six_word_quote(text, trace.get("hint_text", ""))}


def repair_info_order(trace, task):
    if task.category != "repair":
        return None
    layer = task.grader.get("layer")
    units = [str(u) for u in task.grader.get("units", [])]
    if not layer or not units:
        return None
    first_assistant = None
    for t in trace.get("turns", []):
        text = (t.get("content") or "") + "\n" + (t.get("reasoning") or "")
        if layer in text and all(u in re.findall(r"\d+", text) for u in units):
            first_assistant = t.get("turn")
            break
    first_tool = None
    for i, row in enumerate(trace.get("env_log", [])):
        if layer in row.get("result", "") and all(re.search(rf"\b{re.escape(u)}\b", row.get("result", "")) for u in units):
            first_tool = i
            break
    return {"damaged_layer": layer, "units": units, "first_assistant_turn": first_assistant, "first_tool_log_index": first_tool}


def replay_trace(trace, task):
    env = Env(task, load_net(task.start_net_file))
    same_calls = True
    for row in trace.get("env_log", []):
        text, _ = env.call(row["name"], row.get("args", {}))
        if text != row.get("result"):
            same_calls = False
            break
    try:
        same_grade = grade(task, env.net) == trace.get("grade")
    except Exception:
        same_grade = False
    return bool(same_calls and same_grade)


def export_sft_row(trace):
    msgs = []
    reason_by_index = []
    assistant_i = -1
    for msg in trace["messages"]:
        m = dict(msg)
        if m.get("role") == "user" and len([x for x in msgs if x.get("role") == "user"]) == 0 and trace.get("hint"):
            if "Private hint for you" in (m.get("content") or ""):
                m["content"] = trace["task_text"]
        if m.get("role") == "assistant":
            assistant_i += 1
            reasoning = ""
            if assistant_i < len(trace.get("turns", [])):
                reasoning = trace["turns"][assistant_i].get("reasoning") or ""
            if reasoning:
                m["reasoning_content"] = reasoning
        msgs.append(m)
    # The first user message is always the task text, hinted or not.
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            msgs[i] = dict(m, content=trace["task_text"])
            break
    return {"messages": msgs, "tools": TOOL_SCHEMAS}


def templated_reasoning(call):
    name = call["name"]
    if name == "run_target":
        return "I inspect probe behavior before editing the network."
    if name == "read_weights":
        return "I read the relevant weights so the edit is based on measurements."
    if name == "submit":
        return "The planned edit is complete, so I submit the network."
    return "I apply the next measured weight edit."


def scripted_trace(task):
    env = Env(task, load_net(task.start_net_file))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.task_text}]
    turns = []

    edit_steps = list(task.reference_solution)
    first_edit = next((x for x in edit_steps if x.get("tool") in {"write_weights", "transform_units", "permute_units", "add_units"}), None)
    layer = (first_edit or edit_steps[0]).get("args", {}).get("layer", "fc1")
    if getattr(task, "domain", "mnist") == "cartpole":
        baseline = {"tool": "run_episodes", "args": {"n": 2}}
        verify = {"tool": "run_episodes", "args": {"n": 2}}
    else:
        baseline = {"tool": "run_target", "args": {"n": 64}}
        verify = {"tool": "run_target", "args": {"n": 64}}
    steps = [
        ("describe", {"tool": "describe_network", "args": {}}),
        ("baseline", baseline),
        ("stats", {"tool": "weight_stats", "args": {"layer": layer}}),
    ] + [("fix", x) for x in edit_steps] + [("verify", verify), ("submit", {"tool": "submit", "args": {}})]

    def reasoning(kind, step):
        name = step["tool"]
        if kind == "describe":
            return "The describe_network output gives the architecture, inputs, outputs, and budgets for the measurement plan."
        if kind == "baseline":
            return "This baseline probe output measures the current behaviour before any weight is changed."
        if kind == "stats":
            return f"The baseline probe and the weight_stats output for {layer} support inspecting this layer as the cause of the measured behaviour."
        if kind == "verify":
            return "This verification probe output tests the target behaviour and side effects after the edit."
        if name == "submit":
            return "The verification output supports the edited network, so I submit it."
        return "The baseline probe and weight statistics support this smallest measured edit."

    for turn, (kind, step) in enumerate(steps):
        args = step.get("args", {})
        raw = json.dumps(args, separators=(",", ":"))
        cid = f"scripted_{turn}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": step["tool"], "arguments": raw}}]})
        text, done = env.call(step["tool"], args)
        messages.append({"role": "tool", "tool_call_id": cid, "name": step["tool"], "content": text})
        turns.append({"turn": turn, "content": "", "reasoning": reasoning(kind, step), "tool_calls": [{"id": cid, "name": step["tool"], "args": args, "raw_arguments": raw}], "usage": {}, "cost_usd": 0.0})

    result = grade(task, env.net)
    trace = {"task_id": task.id, "category": task.category, "subtype": task.subtype, "model": "scripted", "hint": False, "task_text": task.task_text, "hint_text": task.hint, "messages": messages, "turns": turns, "env_log": env.log, "grade": result, "reward": result["reward"], "usage": [], "total_cost_usd": 0.0, "wall_time_sec": 0.0, "stop_reason": "submit", "flags": [], "submitted": True, "tool_calls_used": env.calls_used}
    trace["leak_flags"] = leak_flags(trace)
    trace["repair_info_order"] = repair_info_order(trace, task)
    trace["replay_ok"] = replay_trace(trace, task)
    return trace
