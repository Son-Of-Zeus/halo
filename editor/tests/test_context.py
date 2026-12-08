import json

import httpx

from weditor.context import (
    HARD_PROMPT_LIMIT,
    KEEP_RECENT_TOOL_OUTPUTS,
    PLACEHOLDER,
    TRUNCATION_THRESHOLD,
    count_prompt_tokens,
    fit_context,
)
from weditor.llm import ChatClient
from weditor.models import CONTEXT_WINDOW_TOKENS, STUDENT_MAX_OUTPUT_TOKENS, get_model
from weditor.runner import run_episode
from weditor.tasks import load_tasks
from weditor.tools import TOOL_SCHEMAS


def words(messages):
    """Fake counter: one 'token' per character of content."""
    return sum(len(m.get("content") or "") for m in messages)


def convo(sizes):
    msgs = [{"role": "system", "content": "s" * 10}, {"role": "user", "content": "u" * 10}]
    for i, n in enumerate(sizes):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "run_target", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "run_target", "content": f"{i}" * n})
    return msgs


def tool_contents(msgs):
    return [m["content"] for m in msgs if m["role"] == "tool"]


def test_limits_are_the_agreed_numbers():
    assert STUDENT_MAX_OUTPUT_TOKENS == 8192
    assert CONTEXT_WINDOW_TOKENS == 40960
    assert HARD_PROMPT_LIMIT == 40960 - 8192 == 32768
    assert TRUNCATION_THRESHOLD == 28000
    assert KEEP_RECENT_TOOL_OUTPUTS == 2
    assert PLACEHOLDER == "[older output removed; run the tool again if you need it]"


def test_under_threshold_is_untouched():
    msgs = convo([100, 100, 100])
    before = json.dumps(msgs)
    out = fit_context(msgs, words, threshold=1000)
    assert out["events"] == [] and not out["overflow"]
    assert json.dumps(msgs) == before


def test_cuts_oldest_first_one_at_a_time_and_stops_when_under():
    msgs = convo([400, 400, 400, 400, 400])  # 2,020 'tokens'
    out = fit_context(msgs, words, threshold=1500)  # needs to remove ~520: two outputs
    assert [e["message_index"] for e in out["events"]] == [3, 5]  # oldest tool messages first
    assert out["tokens"] <= 1500 and not out["overflow"]
    contents = tool_contents(msgs)
    assert contents[0] == PLACEHOLDER and contents[1] == PLACEHOLDER
    assert contents[2] != PLACEHOLDER and contents[3] != PLACEHOLDER and contents[4] != PLACEHOLDER
    # one at a time: the second cut happened only because the first was not enough
    assert out["events"][0]["tokens_after"] > 1500 >= out["events"][1]["tokens_after"]


def test_never_cuts_the_two_most_recent_outputs():
    msgs = convo([1000, 1000, 1000, 1000])
    out = fit_context(msgs, words, threshold=10)
    contents = tool_contents(msgs)
    assert contents[:2] == [PLACEHOLDER, PLACEHOLDER]
    assert contents[2] == "2" * 1000 and contents[3] == "3" * 1000
    assert out["overflow"] is True  # still over after cutting everything allowed


def test_overflow_when_only_protected_outputs_remain():
    msgs = convo([5000, 5000])
    out = fit_context(msgs, words, threshold=1000)
    assert out["overflow"] and out["events"] == []
    assert tool_contents(msgs) == ["0" * 5000, "1" * 5000]


def test_already_removed_and_short_outputs_are_skipped():
    msgs = convo([5, 600, 600, 600])  # first output is shorter than the placeholder
    out = fit_context(msgs, words, threshold=1500)
    assert tool_contents(msgs)[0] == "0" * 5  # replacing it would not save tokens
    assert out["events"][0]["message_index"] == 5
    again = fit_context(msgs, words, threshold=1500)
    assert again["events"] == []  # placeholders are never "cut" twice


def test_real_tokenizer_counts_system_tools_and_history():
    base = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    n = count_prompt_tokens(base, TOOL_SCHEMAS)
    assert 1900 < n < 2600  # the 11 tool definitions alone are about 2.1k tokens
    longer = base + [{"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "describe_network", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "a", "name": "describe_network", "content": "z" * 3000}]
    assert count_prompt_tokens(longer, TOOL_SCHEMAS) > n + 100


# ---- episode level -------------------------------------------------------------------------

def completion(calls, content=""):
    msg = {"role": "assistant", "content": content, "tool_calls": calls}
    return {"choices": [{"index": 0, "finish_reason": "stop", "message": msg}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def tool_call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def client_with(responses, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0)) if responses else httpx.Response(500, json={"error": "empty"})
    return ChatClient(get_model("orchestrator-8b"), transport=httpx.MockTransport(handler), base_url="http://fake/v1/chat/completions")


def cnn_task():
    return next(t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.id.startswith("cnn-repair-negate-conv3"))


def test_episode_truncates_live_and_records_what_the_model_saw():
    task = cnn_task()
    responses = [completion([tool_call("describe_network", {}, i)]) for i in range(12)] + [completion([tool_call("submit", {}, 99)])]
    seen = []
    counter = lambda msgs: 4 * words(msgs)  # each describe_network output is about 4k fake tokens
    trace = run_episode(task, get_model("orchestrator-8b"), False, client=client_with(responses, seen), token_counter=counter)
    assert trace["context_events"], "the threshold was never crossed; the test counter is too small"
    assert "context_truncated" in trace["flags"]
    tool_msgs = [m for m in trace["messages"] if m["role"] == "tool"]
    cut = [m["content"] == PLACEHOLDER for m in tool_msgs]
    assert cut[-1] is False and cut[-2] is False  # the two newest are intact
    first_kept = cut.index(False)
    assert all(cut[:first_kept]) and not any(cut[first_kept:])  # oldest-first, no gaps
    assert [e["message_index"] for e in trace["context_events"]] == sorted(e["message_index"] for e in trace["context_events"])
    assert all(t["prompt_tokens"] <= TRUNCATION_THRESHOLD for t in trace["turns"] if "prompt_tokens" in t)
    assert trace["max_prompt_tokens"] <= TRUNCATION_THRESHOLD
    # what was sent to the model is what is recorded: the last request carries the placeholders
    last_sent = [m["content"] for m in seen[-1]["messages"] if m["role"] == "tool"]
    assert PLACEHOLDER in last_sent
    assert seen[-1]["max_tokens"] == STUDENT_MAX_OUTPUT_TOKENS


def test_episode_requests_8192_output_tokens():
    seen = []
    run_episode(cnn_task(), get_model("orchestrator-8b"), False, client=client_with([completion([tool_call("submit", {}, 0)])], seen), token_counter=lambda m: 100)
    assert seen[0]["max_tokens"] == 8192


def test_context_overflow_stops_episode_and_is_graded_on_the_current_network():
    task = cnn_task()
    step = task.reference_solution[0]  # the real fix: un-negate conv3 unit 0
    responses = [completion([tool_call(step["tool"], step["args"], 0)]), completion([tool_call("submit", {}, 1)])]
    # one tool output is already over the budget and it is protected, so nothing can be cut
    counter = lambda msgs: 100 if not any(m["role"] == "tool" for m in msgs) else 40000
    trace = run_episode(task, get_model("orchestrator-8b"), False, client=client_with(responses), token_counter=counter)
    assert trace["stop_reason"] == "context_overflow"
    assert "context_overflow" in trace["flags"] and "no_submit" in trace["flags"]
    assert trace["submitted"] is False
    # graded on the network as it stands (the fix was applied): not 0, not skipped
    assert trace["reward"] == 1.0
    assert trace["grade"]["reward"] == 1.0
    assert trace["replay_ok"] is True


def test_overflow_grading_matches_running_out_of_tool_calls():
    from weditor.tasks import grade, load_net
    task = cnn_task()
    # Untouched network: both stops grade the same current state.
    overflow = run_episode(task, get_model("orchestrator-8b"), False, client=client_with([completion([tool_call("describe_network", {}, 0)])]), token_counter=lambda m: 40000 if any(x["role"] == "tool" for x in m) else 1)
    assert overflow["stop_reason"] == "context_overflow"
    assert overflow["grade"] == grade(task, load_net(task.start_net_file))
    calls = [completion([tool_call("describe_network", {}, 0), tool_call("describe_network", {}, 1)]) for _ in range(25)]
    budget = run_episode(task, get_model("orchestrator-8b"), False, client=client_with(calls), token_counter=lambda m: 1)
    assert budget["stop_reason"] == "env_budget"
    assert budget["grade"] == overflow["grade"]


def test_eval_summary_counts_overflow_as_a_normal_scored_row():
    from weditor.eval import summarize_rows

    rows = [
        {"category": "repair", "subtype": "negate", "reward": 1.0, "stop_reason": "submit", "flags": [], "grade": {}},
        {"category": "repair", "subtype": "negate", "reward": 0.5, "stop_reason": "context_overflow", "flags": ["context_overflow", "no_submit"], "grade": {}},
    ]
    s = summarize_rows(rows, 0)
    assert s["n"] == 2 and s["mean_reward"] == 0.75  # the overflow row keeps its graded reward
    assert s["context_overflow"] == 1 and s["stop_reasons"] == {"submit": 1, "context_overflow": 1}
