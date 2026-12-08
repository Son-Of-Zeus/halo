import hashlib
import json

import torch

from weditor.cartpole import cartpole_net, collect_states, load_state_pools
from weditor.nets import Net, cnn_s, mlp
from weditor.tasks import Task, grade, load_net, load_tasks
from weditor.tools import Env
from weditor.solvers import solve_scripted
from tests.test_stage_a import class_data, perfect_mlp


def test_write_weights_bias_semantics():
    env = Env({"task_text": "t"}, perfect_mlp(), probe=class_data()["probe"])
    text, _ = env.call("write_weights", {"layer": "fc1", "unit": 2, "start": 0, "values": [3.0, 4.0], "field": "bias"})
    assert "error" not in json.loads(text)
    assert float(env.net.layer("fc1").bias[2]) == 3.0
    assert float(env.net.layer("fc1").bias[3]) == 4.0
    text, _ = env.call("write_weights", {"layer": "fc1", "unit": 2, "start": 1, "values": [5.0], "field": "bias"})
    assert "error" in json.loads(text)


def test_cartpole_forward_and_param_count():
    torch.manual_seed(0)
    net = cartpole_net()
    with torch.no_grad():
        net.layer("fc1").weight.normal_(0, 0.1)
        net.layer("fc1").bias.normal_(0, 0.1)
        net.layer("fc2").weight.normal_(0, 0.1)
        net.layer("fc2").bias.normal_(0, 0.1)
    assert net.param_count() == 114
    x = torch.randn(5, 4)
    ref = torch.tanh(x @ net.layer("fc1").weight.T + net.layer("fc1").bias) @ net.layer("fc2").weight.T + net.layer("fc2").bias
    assert torch.allclose(net.forward(x), ref, atol=0, rtol=0)


def rule_tasks():
    return [t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.subtype == "rule"]


def test_cartpole_reference_fixed_and_kept_on_generated_task():
    task = next(t for t in rule_tasks() if t.id == "cartpole-rule-c-x_dot")
    env = Env(task, load_net(task.start_net_file))
    solve_scripted(env, task)
    result = grade(task, env.net)
    assert result["fixed"] == 1.0
    assert result["kept"] >= 0.999


def test_cartpole_tool_domain_rules_and_episode_budget():
    task = rule_tasks()[0]
    env = Env(task, load_net(task.start_net_file), budgets={"episodes": 1})
    text, _ = env.call("run_target", {"label": 1, "n": 2})
    assert "error" in json.loads(text)
    text, _ = env.call("run_episodes", {"n": 1})
    assert "error" not in json.loads(text)
    text, _ = env.call("run_episodes", {"n": 1})
    assert "error" in json.loads(text)

    mnist_env = Env({"task_text": "t"}, perfect_mlp(), probe=class_data()["probe"])
    text, _ = mnist_env.call("run_episodes", {"n": 1})
    assert "error" in json.loads(text)


def test_cartpole_state_and_task_generation_deterministic(tmp_path, monkeypatch):
    import weditor.pilot as pilot
    from weditor.cartpole import rule_frequency

    states_a = collect_states(load_net("data/nets/cartpole/policy_seed0.safetensors"), [0])
    states_b = collect_states(load_net("data/nets/cartpole/policy_seed0.safetensors"), [0])
    assert torch.equal(states_a, states_b)

    monkeypatch.setattr(pilot, "PILOT_NETS", tmp_path)
    h = load_net("data/nets/cartpole/policy_seed0.safetensors")
    t1 = pilot.cartpole_rule_task("det-cp", h, "x", 1, 1, 0, 99)
    digest1 = hashlib.sha256((tmp_path / "det-cp_start.safetensors").read_bytes()).hexdigest()
    t2 = pilot.cartpole_rule_task("det-cp", h, "x", 1, 1, 0, 99)
    digest2 = hashlib.sha256((tmp_path / "det-cp_start.safetensors").read_bytes()).hexdigest()
    assert t1.to_dict() == t2.to_dict()
    assert digest1 == digest2


def test_columnar_weight_outputs():
    env = Env({"task_text": "t"}, perfect_mlp(), probe=class_data()["probe"])
    stats = json.loads(env.call("weight_stats", {"layer": "fc1"})[0])
    assert set(stats) == {"layer", "units", "norm", "mean", "min", "max", "pos", "neg", "bias"}
    assert len(stats["units"]) == len(stats["norm"]) == 10
    read = json.loads(env.call("read_weights", {"layer": "fc1", "units": [0, 1], "start": 0, "count": 2})[0])
    assert set(read) == {"layer", "start", "count", "units", "bias", "weights"}
    assert read["units"] == [0, 1]
    assert len(read["weights"]) == 2 and len(read["weights"][0]) == 2
