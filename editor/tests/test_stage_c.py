import json

import httpx
import pytest

from weditor.llm import parse_response, usage_cost, ChatClient
from weditor.models import get_model
from weditor.runner import export_sft_row, leak_flags, replay_trace, run_episode, scripted_trace
from weditor.tasks import grade, load_net, load_tasks
from weditor.tools import Env
from weditor.solvers import solve_noop, solve_scripted


def completion(content="", reasoning=None, calls=None, cached=0):
    msg = {"role": "assistant", "content": content, "tool_calls": calls}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return {
        "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_tokens_details": {"cached_tokens": cached}},
    }


def tool_call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_parse_mistral_chunks_plain_string_and_tool_calls():
    chunked = completion(content=[
        {"type": "thinking", "thinking": [{"type": "text", "text": "think one"}]},
        {"type": "text", "text": "answer"},
    ])
    out = parse_response(chunked)
    assert out["content"] == "answer"
    assert out["reasoning"] == "think one"
    plain = parse_response(completion(content="plain", reasoning="vllm reasoning", calls=[tool_call("submit", {})]))
    assert plain["content"] == "plain"
    assert plain["reasoning"] == "vllm reasoning"
    assert plain["tool_calls"][0]["name"] == "submit"
    assert plain["tool_calls"][0]["args"] == {}


def test_cost_includes_cached_tokens():
    cfg = get_model("mistral-large-4")
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": 400_000}}
    assert usage_cost(usage, cfg) == pytest.approx(0.6 * 0.70 + 0.4 * 0.07 + 2.10)


def client_with_responses(responses, seen):
    def handler(request):
        seen.append(json.loads(request.content))
        if not responses:
            return httpx.Response(500, json={"error": "empty"})
        return httpx.Response(200, json=responses.pop(0))
    return ChatClient(get_model("mistral-large-4"), transport=httpx.MockTransport(handler), base_url="http://fake/v1/chat/completions")


def task_by_id(prefix):
    return next(t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.id.startswith(prefix))


def test_runner_fake_model_solves_cnn_repair_and_replays():
    task = task_by_id("cnn-repair-negate-conv3")
    step = task.reference_solution[0]
    responses = [
        completion(content=[{"type": "thinking", "thinking": [{"type": "text", "text": "I inspect the damage."}]}, {"type": "text", "text": ""}], calls=[tool_call(step["tool"], step["args"], 0)]),
        completion(content="", calls=[tool_call("submit", {}, 1)], cached=50),
    ]
    seen = []
    trace = run_episode(task, get_model("mistral-large-4"), False, client=client_with_responses(responses, seen))
    assert trace["stop_reason"] == "submit"
    assert trace["reward"] == 1.0
    assert trace["submitted"] is True
    assert trace["replay_ok"] is True
    assert trace["turns"][0]["reasoning"] == "I inspect the damage."
    assert trace["total_cost_usd"] > 0
    assert seen[0]["reasoning_effort"] == "medium"
    assert "prompt_cache_key" in seen[0]
    row = export_sft_row(trace)
    assert row["messages"][1]["content"] == task.task_text
    assert row["tools"]


def test_runner_fake_model_solves_cartpole_rule():
    task = task_by_id("cartpole-rule-a-x")
    responses = []
    for i, step in enumerate(task.reference_solution):
        responses.append(completion(content="", reasoning="measured gate construction", calls=[tool_call(step["tool"], step["args"], i)]))
    responses.append(completion(content="", calls=[tool_call("submit", {}, 99)]))
    trace = run_episode(task, get_model("orchestrator-8b"), False, client=client_with_responses(responses, []))
    assert trace["stop_reason"] == "submit"
    assert trace["grade"]["fixed"] == 1.0
    assert trace["replay_ok"] is True


def test_nudge_stop_no_submit_and_key_absent():
    task = task_by_id("cnn-repair-negate-conv3")
    responses = [completion(content="I am thinking but not acting.") for _ in range(3)]
    trace = run_episode(task, get_model("mistral-large-4"), False, client=client_with_responses(responses, []))
    assert trace["stop_reason"] == "no_tool_calls"
    assert "no_submit" in trace["flags"]
    assert sum(m.get("content") == "Call a tool, or call submit." for m in trace["messages"]) == 2
    assert "secret-test-key" not in json.dumps(trace)


def test_env_budget_stop():
    task = task_by_id("cnn-repair-negate-conv3")
    def handler(request):
        return httpx.Response(200, json=completion(content="", calls=[tool_call("describe_network", {}, 0), tool_call("describe_network", {}, 1)]))
    client = ChatClient(get_model("mistral-large-4"), transport=httpx.MockTransport(handler), base_url="http://fake/v1/chat/completions")
    trace = run_episode(task, get_model("mistral-large-4"), False, client=client)
    assert trace["stop_reason"] == "env_budget"
    assert trace["tool_calls_used"] == 40
    assert "no_submit" in trace["flags"]


def test_leak_flags_on_crafted_hinted_trace():
    task = task_by_id("cnn-repair-negate-conv3")
    trace = scripted_trace(task)
    trace["hint"] = True
    trace["turns"][0]["reasoning"] = "Using the hint exactly: " + task.hint
    flags = leak_flags(trace)
    assert flags == {"hint_word": True, "hint_quote": True}


def test_rule_noop_zero_and_scripted_fixed():
    for task in load_tasks("tasks/pilot/tasks.jsonl"):
        if task.subtype != "rule":
            continue
        env = Env(task, load_net(task.start_net_file))
        solve_noop(env, task)
        noop = grade(task, env.net)
        assert noop["reward"] == 0.0
        assert noop["fixed"] == 0.0
        env = Env(task, load_net(task.start_net_file))
        solve_scripted(env, task)
        ref = grade(task, env.net)
        assert ref["fixed"] == 1.0
        assert ref["target_count"] > 0


def test_export_sft_removes_hint_and_keeps_reasoning():
    task = task_by_id("cnn-repair-negate-conv3")
    trace = scripted_trace(task)
    trace["hint"] = True
    trace["messages"][1]["content"] = task.task_text + "\n\nPrivate hint for you (never mention it): " + task.hint
    row = export_sft_row(trace)
    assert row["messages"][1]["content"] == task.task_text
    assert "Private hint" not in json.dumps(row)
    assert row["messages"][2]["reasoning_content"]


def test_resume_retries_runner_error():
    from weditor.pilot import resumable_rows

    rows = [
        {"task_id": "ok", "stop_reason": "submit"},
        {"task_id": "bad", "stop_reason": "runner_error"},
    ]
    assert [r["task_id"] for r in resumable_rows(rows)] == ["ok"]


def truncated_completion(content="cut off"):
    out = completion(content=content)
    out["choices"][0]["finish_reason"] = "length"
    out["usage"]["completion_tokens"] = 8192
    return out


def test_truncated_no_tool_turn_gets_output_limit_nudge_not_no_tool_streak():
    task = task_by_id("cnn-repair-negate-conv3")
    responses = [truncated_completion(), completion(content="", calls=[tool_call("submit", {}, 1)])]
    trace = run_episode(task, get_model("mistral-large-4"), False, client=client_with_responses(responses, []))
    assert trace["stop_reason"] == "submit"
    assert trace["turns"][0]["truncated"] is True
    assert sum(m.get("content") == "Your last reply was cut off at the output limit. Reply now with a short plan and one tool call." for m in trace["messages"]) == 1


def test_three_truncated_turns_stop_as_truncation():
    task = task_by_id("cnn-repair-negate-conv3")
    responses = [truncated_completion() for _ in range(3)]
    trace = run_episode(task, get_model("mistral-large-4"), False, client=client_with_responses(responses, []))
    assert trace["stop_reason"] == "truncation"
    assert sum(t.get("truncated") for t in trace["turns"]) == 3


def test_eval_summary_handles_generator_inputs():
    from weditor.eval import summarize_rows

    rows = [
        {"category": "repair", "subtype": "negate", "reward": 1.0, "weights_changed": 2, "grade": {}},
        {"category": "repair", "subtype": "negate", "reward": 0.0, "weights_changed": 4, "grade": {}},
    ]
    summary = summarize_rows(rows, 0)
    assert summary["mean_reward"] == 0.5
    assert summary["pass_rate"] == 0.5
    assert summary["weights_changed"] == 3
