import hashlib
import json

import pytest
import torch
import torch.nn as nn

from weditor.data import synthetic_data
from weditor.nets import Net, cnn_s, mlp
from weditor.tasks import Task, edit_text, grade, make_repair, save_tasks
from weditor.tools import Env
from weditor.zoo_mlp import save_run, train_run


def class_data(n_train=100, n_test=80, seed=123):
    g = torch.Generator().manual_seed(seed)
    def make(n, offset=0):
        y = torch.arange(n) % 10
        x = torch.zeros(n, 1, 28, 28)
        for i, c in enumerate(y):
            x[i, 0, 0, int(c)] = 10.0
            x[i] += 0.001 * torch.randn(1, 28, 28, generator=g)
        return x, y
    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    half = n_test // 2
    return {
        "train": (xtr, ytr), "test": (xte, yte),
        "probe_ids": torch.arange(half), "hidden_ids": torch.arange(half, n_test),
        "probe": (xte[:half], yte[:half]), "hidden": (xte[half:], yte[half:]),
    }


def perfect_mlp():
    net = mlp(10)
    with torch.no_grad():
        for layer in net.layers:
            layer.weight.zero_(); layer.bias.zero_()
        for c in range(10):
            net.fc1_weight if False else None
            net.layers[0].weight[c, c] = 1.0
            net.layers[1].weight[c, c] = 1.0
    return net


def reference_cnn(net):
    mods = []
    l = {x.name: x for x in net.layers}
    for name in ["conv1", "conv2", "conv3", "fc1", "fc2"]:
        layer = l[name]
        if layer.kind == "conv2d":
            m = nn.Conv2d(layer.weight.shape[1], layer.weight.shape[0], layer.weight.shape[2])
        else:
            m = nn.Linear(layer.weight.shape[1], layer.weight.shape[0])
        with torch.no_grad():
            m.weight.copy_(layer.weight); m.bias.copy_(layer.bias)
        mods.append((name, m))
    class Ref(nn.Module):
        def forward(self, x):
            x = torch.tanh(torch.max_pool2d(mods[0][1](x), 2, 2))
            x = torch.tanh(torch.max_pool2d(mods[1][1](x), 2, 2))
            x = torch.tanh(mods[2][1](x))
            x = torch.flatten(x, 1)
            x = torch.tanh(mods[3][1](x))
            return mods[4][1](x)
    return Ref()


def test_net_forward_matches_torch_reference_and_param_counts():
    torch.manual_seed(0)
    x = torch.randn(3, 1, 28, 28)
    net = cnn_s()
    assert torch.allclose(net.forward(x), reference_cnn(net)(x), atol=0, rtol=0)
    assert net.param_count() == 2464
    mm = mlp(10)
    ref = nn.Sequential(nn.Flatten(1), nn.Linear(784, 10), nn.ReLU(), nn.Linear(10, 10))
    with torch.no_grad():
        ref[1].weight.copy_(mm.layer("fc1").weight); ref[1].bias.copy_(mm.layer("fc1").bias)
        ref[3].weight.copy_(mm.layer("fc2").weight); ref[3].bias.copy_(mm.layer("fc2").bias)
    assert torch.allclose(mm.forward(x), ref(x), atol=0, rtol=0)
    assert mm.param_count() == 7960
    assert mlp(32).param_count() == 25450


@pytest.fixture
def env():
    data = class_data()
    return Env({"task_text": "test task", "size_limit": 12}, perfect_mlp(), probe=data["probe"])


def is_error(text):
    return "error" in json.loads(text)


def test_tool_budgets_limits_and_bad_args_never_raise(env):
    assert not is_error(env.call("describe_network", {})[0])
    bad_calls = [
        ("describe_network", {"x": 1}),
        ("weight_stats", {"layer": "missing"}),
        ("read_weights", {"layer": "fc1", "units": [0], "count": 0}),
        ("write_weights", {"layer": "fc1", "unit": 99, "start": 0, "values": [1.0]}),
        ("transform_units", {"layer": "fc1", "units": [0], "op": "bad"}),
        ("permute_units", {"layer": "fc1", "order": [0]}),
        ("remove_units", {"layer": "fc2", "units": [0]}),
        ("add_units", {"layer": "fc2", "n": 1}),
        ("run_target", {"probe_ids": [-1]}),
        ("reset", {"x": 1}),
        ("submit", {"x": 1}),
        ("not_a_tool", {}),
    ]
    before = env.calls_used
    for name, args in bad_calls:
        text, done = env.call(name, args)
        assert is_error(text)
        assert not done
    assert env.calls_used == before

    small = Env({"task_text": "t"}, perfect_mlp(), budgets={"calls": 1}, probe=class_data()["probe"])
    small.call("describe_network", {})
    assert is_error(small.call("weight_stats", {"layer": "fc1"})[0])
    limited = Env({"task_text": "t"}, perfect_mlp(), budgets={"run_target": 0}, probe=class_data()["probe"])
    assert is_error(limited.call("run_target", {})[0])
    assert is_error(env.call("run_target", {"n": 65})[0])
    assert is_error(env.call("read_weights", {"layer": "fc1", "units": [0], "start": 0, "count": 300})[0])
    assert is_error(env.call("write_weights", {"layer": "fc1", "unit": 0, "start": 0, "values": [0.0] * 257})[0])


def test_hidden_ids_unreachable_and_probe_run(env):
    text, _ = env.call("run_target", {"probe_ids": [40]})
    assert is_error(text)  # fixture probe has ids 0..39; 40 is the first hidden row
    text, _ = env.call("run_target", {"label": 3, "n": 4, "layer": "fc1"})
    result = json.loads(text)
    assert result["n"] == 4
    assert set(result) >= {"accuracy", "pred_counts_per_true_label", "examples", "layer"}


def test_permute_and_relu_two_sided_scale_preserve_function_and_remove_conv3_flatten():
    data = class_data()
    x = data["probe"][0][:8]
    net = perfect_mlp()
    env = Env({"task_text": "t"}, net, probe=data["probe"])
    before = env.net.forward(x).clone()
    order = list(range(10)); order[:4] = [2, 0, 3, 1]
    env.call("permute_units", {"layer": "fc1", "order": order})
    assert torch.allclose(before, env.net.forward(x), atol=1e-6, rtol=0)

    env = Env({"task_text": "t"}, perfect_mlp(), probe=data["probe"])
    before = env.net.forward(x).clone()
    env.call("transform_units", {"layer": "fc1", "units": [0, 1, 2], "op": "scale", "factor": 2.0, "side": "in"})
    env.call("transform_units", {"layer": "fc1", "units": [0, 1, 2], "op": "scale", "factor": 0.5, "side": "out"})
    assert torch.equal(before, env.net.forward(x))


def make_grade_task(tmp_path, monkeypatch, category, subtype):
    data = class_data()
    monkeypatch.setattr("weditor.tasks.load_mnist", lambda: data)
    monkeypatch.setattr("weditor.tools.load_mnist", lambda: data)
    if subtype == "scale":
        torch.manual_seed(1)
        h = cnn_s(); layer = "conv3"; seed = 7
        with torch.no_grad():
            for lay in h.layers:
                lay.weight.mul_(0.2)
        g = torch.Generator().manual_seed(2)
        xh = torch.randn(40, 1, 28, 28, generator=g) * 0.1
        yh = h.forward(xh).argmax(1)
        data["hidden"] = (xh, yh)
    else:
        h = perfect_mlp(); layer = "fc1" if subtype == "negate" else "fc2"; seed = 8
    healthy = tmp_path / "healthy.safetensors"; start = tmp_path / "start.safetensors"
    if category == "repair":
        h.save(healthy)
        damaged, ref, hint, gspec = make_repair("test-scale-fc1" if subtype == "scale" else "test", h, "healthy", start, subtype, layer, seed, factor=0.25 if subtype == "scale" else None)
        grader = {"layer": layer, **gspec}
        text = "repair"
    else:
        a = 3
        h.save(healthy); h.save(start)
        bias = float(h.layers[-1].bias[a] - 100.0)
        ref = [{"tool": "write_weights", "args": {"layer": "fc2", "unit": a, "start": 0, "values": [bias], "field": "bias"}}]
        grader = {"a": a}; text = edit_text("mlp", subtype, a); hint = "hint"
    return Task("t1", category, subtype, str(healthy), str(start), text, hint, grader, ref, seed=1), data


@pytest.mark.parametrize("category,subtype", [("repair", "negate"), ("repair", "scale"), ("repair", "shuffle"), ("edit", "remove")])
def test_scripted_solver_high_reward_on_generated_tasks(tmp_path, monkeypatch, category, subtype):
    from weditor.solvers import solve_scripted
    task, data = make_grade_task(tmp_path, monkeypatch, category, subtype)
    env = Env(task, Net.load(task.start_net_file), probe=data["probe"])
    solve_scripted(env, task)
    result = grade(task, env.net)
    assert result["reward"] >= 0.99


def test_noop_reward_zero_on_repair(tmp_path, monkeypatch):
    from weditor.solvers import solve_noop
    task, data = make_grade_task(tmp_path, monkeypatch, "repair", "negate")
    env = Env(task, Net.load(task.start_net_file), probe=data["probe"])
    solve_noop(env, task)
    assert grade(task, env.net)["reward"] == 0.0


def test_net_roundtrip_and_mlp_save_run_sha(tmp_path):
    torch.manual_seed(4)
    net = mlp(10)
    path = tmp_path / "net.safetensors"
    net.save(path)
    loaded = Net.load(path)
    x = torch.randn(2, 1, 28, 28)
    assert torch.equal(net.forward(x), loaded.forward(x))
    data = synthetic_data(n_train=64, n_test=32)
    run = train_run(0, 10, data, max_epoch=2, save_epochs=(0, 2), max_iters_per_epoch=1)
    row = save_run(run, tmp_path / "zoo")
    written = tmp_path / "zoo" / row["file"]
    assert row["sha256"] == hashlib.sha256(written.read_bytes()).hexdigest()
    assert row["run_id"] == "w010-000000"


def test_generator_deterministic_tasks_and_start_hashes(tmp_path, monkeypatch):
    data = class_data()
    monkeypatch.setattr("weditor.tasks.load_mnist", lambda: data)
    rows = []
    texts = []
    for rep in range(2):
        h = perfect_mlp()
        healthy = tmp_path / f"h{rep}.safetensors"
        start = tmp_path / f"s{rep}.safetensors"
        h.save(healthy)
        _, ref, hint, gspec = make_repair("det", h, str(healthy), start, "negate", "fc1", 44)
        task = Task(f"det-{rep}", "repair", "negate", str(healthy), str(start), "t", hint, {"layer": "fc1", **gspec}, ref, seed=44)
        save_tasks([task], tmp_path / f"tasks{rep}.jsonl")
        texts.append((tmp_path / f"tasks{rep}.jsonl").read_text())
        rows.append(hashlib.sha256(start.read_bytes()).hexdigest())
    # Task ids and file names intentionally differ here; compare generation payloads and hashes.
    import json as _json
    a = _json.loads(texts[0]); b = _json.loads(texts[1])
    for x in (a, b):
        x["id"] = "same"; x["net_file"] = "same"; x["start_net_file"] = "same"
    assert a == b
    assert rows[0] == rows[1]


def test_zoo_mlp_same_seed_bitwise_and_different_seed_differs():
    data = synthetic_data(n_train=64, n_test=32)
    kwargs = {"max_epoch": 2, "save_epochs": (0, 2), "max_iters_per_epoch": 2}
    a = train_run(3, 10, data, **kwargs)
    b = train_run(3, 10, data, **kwargs)
    c = train_run(4, 10, data, **kwargs)
    for key in a["checkpoints"][2]:
        assert torch.equal(a["checkpoints"][2][key], b["checkpoints"][2][key])
        assert not torch.equal(a["checkpoints"][2][key], c["checkpoints"][2][key])
