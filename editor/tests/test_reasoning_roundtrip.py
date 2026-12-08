"""Option A: earlier assistant turns are sent back WITH their reasoning (reasoning_content),
so the served prompt matches the SFT render, which keeps <think> for earlier turns."""
import json

import httpx

from weditor.llm import ChatClient
from weditor.models import get_model
from weditor.runner import run_episode
from weditor.tasks import load_tasks


def completion(content="", reasoning=None, calls=None):
    msg = {"role": "assistant", "content": content, "tool_calls": calls}
    if reasoning is not None:
        msg["reasoning"] = reasoning  # vLLM 0.34.0 response field name
    return {
        "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def tool_call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def client_with_responses(responses, seen):
    def handler(request):
        seen.append(json.loads(request.content))
        if not responses:
            return httpx.Response(500, json={"error": "empty"})
        return httpx.Response(200, json=responses.pop(0))
    return ChatClient(get_model("orchestrator-8b"), transport=httpx.MockTransport(handler), base_url="http://fake/v1/chat/completions")


def cnn_task():
    return next(t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.id.startswith("cnn-repair-negate-conv3"))


def run(responses):
    seen = []
    trace = run_episode(cnn_task(), get_model("orchestrator-8b"), False, client=client_with_responses(responses, seen), token_counter=lambda m: 100)
    return trace, seen


def assistants(messages):
    return [m for m in messages if m.get("role") == "assistant"]


def test_earlier_assistant_reasoning_is_sent_back_on_the_next_call():
    responses = [
        completion(content="", reasoning="First I describe the network.", calls=[tool_call("describe_network", {}, 0)]),
        completion(content="", reasoning="Then I measure it.", calls=[tool_call("run_target", {"n": 64}, 1)]),
        completion(content="", reasoning="Done.", calls=[tool_call("submit", {}, 2)]),
    ]
    trace, seen = run(responses)
    assert trace["stop_reason"] == "submit"
    assert len(seen) == 3
    # second request: the first assistant turn comes back with its reasoning
    sent_2 = assistants(seen[1]["messages"])
    assert [m.get("reasoning_content") for m in sent_2] == ["First I describe the network."]
    # third request: both earlier assistant turns carry theirs, in order
    sent_3 = assistants(seen[2]["messages"])
    assert [m.get("reasoning_content") for m in sent_3] == ["First I describe the network.", "Then I measure it."]
    # the stored trace shows the same messages the model saw
    stored = assistants(trace["messages"])
    assert [m.get("reasoning_content") for m in stored] == ["First I describe the network.", "Then I measure it.", "Done."]
    # content and tool calls are unchanged
    assert all(m["content"] == "" for m in stored)
    assert [m["tool_calls"][0]["function"]["name"] for m in stored] == ["describe_network", "run_target", "submit"]


def test_empty_reasoning_adds_no_field():
    responses = [
        completion(content="", reasoning="", calls=[tool_call("describe_network", {}, 0)]),
        completion(content="", calls=[tool_call("submit", {}, 1)]),  # no reasoning key at all
    ]
    trace, seen = run(responses)
    assert trace["stop_reason"] == "submit"
    for m in assistants(seen[1]["messages"]) + assistants(trace["messages"]):
        assert "reasoning_content" not in m
