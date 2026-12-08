import json
import random

import torch
import torch.nn.functional as F

from weditor.nets import Net
from weditor.tasks import forward_all, load_net


def replay_reference(env, task):
    for step in task.reference_solution:
        text, done = env.call(step["tool"], step.get("args", {}))
        if done:
            return
    env.call("submit", {})


def solve_noop(env, task):
    env.call("submit", {})


def solve_scripted(env, task):
    replay_reference(env, task)


def solve_random(env, task, seed_offset=0):
    rng = random.Random(task.seed + 919 + seed_offset)
    names = env.net.layer_names
    layer = rng.choice(names)
    n = int(env.net.layer(layer).weight.shape[0])
    env.call("transform_units", {"layer": layer, "units": [rng.randrange(n)], "op": "negate"})
    env.call("submit", {})


def desired_labels(h_net, e_net, x, task):
    h_logits = forward_all(h_net, x)
    h_pred = h_logits.argmax(1)
    if task.category == "repair":
        return None
    if task.subtype == "rule":
        from weditor.cartpole import rule_mask
        spec = task.grader
        mask = rule_mask(x, spec)
        desired = h_pred.clone()
        desired[mask] = 1 - int(spec["forbidden_action"])
        return desired
    a = int(task.grader["a"])
    tmask = h_pred == a
    desired = h_pred.clone()
    if task.subtype == "redirect":
        desired[tmask] = int(task.grader["b"])
    else:
        order = torch.argsort(h_logits, dim=1, descending=True)
        desired[tmask] = order[:, 1][tmask]
    return desired


def ridge_fit_last_layer(env, h_net, task, x, y):
    hidden_name = env.net.layers[-2].name
    with torch.inference_mode():
        acts = env.net.activations(x, hidden_name).flatten(1).double()
    desired = desired_labels(h_net, env.net, x, task)
    if desired is None:
        desired = y
    target = F.one_hot(desired, env.net.layers[-1].bias.numel()).double() * 10.0
    ones = torch.ones(acts.shape[0], 1, dtype=acts.dtype)
    xa = torch.cat([acts, ones], 1)
    lam = 1e-3
    gram = xa.T @ xa + lam * torch.eye(xa.shape[1], dtype=xa.dtype)
    sol = torch.linalg.solve(gram, xa.T @ target).float()
    weights = sol[:-1].T
    bias = sol[-1]
    last = env.net.layers[-1]
    for unit in range(weights.shape[0]):
        env.call("write_weights", {"layer": last.name, "unit": unit, "start": 0, "values": weights[unit].tolist(), "field": "weight"})
    env.call("write_weights", {"layer": last.name, "unit": 0, "start": 0, "values": bias.tolist(), "field": "bias"})


def solve_probefit(env, task, probe_limit=None):
    # Non-LLM data-fitting baseline. It deliberately uses probe inputs directly,
    # outside the target-run tool budget.
    if isinstance(env.probe, dict) and "states" in env.probe:
        x = env.probe["states"]
        y = torch.zeros(len(x), dtype=torch.long)
    else:
        x, y = env.probe
    if probe_limit is not None:
        x = x[:probe_limit]
        y = y[:probe_limit]
    h = load_net(task.net_file)
    ridge_fit_last_layer(env, h, task, x, y)
    env.call("submit", {})


def solve_probefit64(env, task):
    solve_probefit(env, task, probe_limit=64)


def solve_probefit256(env, task):
    solve_probefit(env, task, probe_limit=256)


SOLVERS = {
    "scripted": solve_scripted,
    "noop": solve_noop,
    "random": solve_random,
    "probefit": solve_probefit,
    "probefit64": solve_probefit64,
    "probefit256": solve_probefit256,
}
