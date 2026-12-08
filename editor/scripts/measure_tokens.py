import json

from transformers import AutoTokenizer

from weditor.tasks import load_net, load_tasks
from weditor.tools import Env, TOOL_SCHEMAS


def count(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def main():
    tok = AutoTokenizer.from_pretrained("nvidia/Nemotron-Orchestrator-8B")
    tasks = {t.id: t for t in load_tasks("tasks/pilot/tasks.jsonl")}
    chosen = {"cnn": tasks["cnn-repair-negate-conv3"], "mlp": tasks["mlp-repair-negate-fc1"]}
    out = {"schema_chat_template": {}, "results": {}}
    base = [{"role": "user", "content": "Solve the task."}]
    with_tools = tok.apply_chat_template(base, tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=False)
    without = tok.apply_chat_template(base, tokenize=False, add_generation_prompt=False)
    out["schema_chat_template"] = {
        "with_tools_tokens": count(tok, with_tools),
        "without_tools_tokens": count(tok, without),
        "tool_schema_delta_tokens": count(tok, with_tools) - count(tok, without),
        "with_tools_characters": len(with_tools),
        "without_tools_characters": len(without),
    }
    for key, task in chosen.items():
        env = Env(task, load_net(task.start_net_file))
        calls = {
            "describe_network": ("describe_network", {}),
            "weight_stats_fc1": ("weight_stats", {"layer": "fc1"}),
            "run_target_n64": ("run_target", {"n": 64, "examples": 4}),
            "run_target_n64_layer_fc1": ("run_target", {"n": 64, "examples": 4, "layer": "fc1"}),
        }
        if key == "cnn":
            # 2 units * (127 weights + 1 bias) = 256 numbers.
            calls["read_weights_256_numbers"] = ("read_weights", {"layer": "conv2", "units": [0, 1], "start": 0, "count": 127})
        else:
            # 1 unit * (255 weights + 1 bias) = 256 numbers.
            calls["read_weights_256_numbers"] = ("read_weights", {"layer": "fc1", "units": [0], "start": 0, "count": 255})
        vals = {}
        for label, (name, args) in calls.items():
            text, _ = env.call(name, args)
            vals[label] = {"characters": len(text), "tokens": count(tok, text)}
        out["results"][task.id] = vals
    with open("results/token_costs.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
