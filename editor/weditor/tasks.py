import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file

from weditor.data import load_mnist
from weditor.nets import Net, mlp

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Task:
    id: str
    category: str
    subtype: str
    net_file: str
    start_net_file: str
    task_text: str
    hint: str
    grader: dict
    reference_solution: list[dict] = field(default_factory=list)
    size_limit: int | None = None
    seed: int = 0
    domain: str = "mnist"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def save_tasks(tasks, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for task in tasks:
            f.write(json.dumps(task.to_dict(), sort_keys=True) + "\n")


def load_tasks(path):
    return [Task.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_net(path):
    return Net.load(resolve(path))


def load_mlp_run(path, epoch=25):
    tensors = load_file(str(resolve(path)))
    net = mlp(10)
    for layer in net.layers:
        layer.weight = tensors[f"ep{epoch:03d}.{layer.name}.weight"].clone()
        layer.bias = tensors[f"ep{epoch:03d}.{layer.name}.bias"].clone()
    return net


@torch.inference_mode()
def forward_all(net, x, batch=2048):
    outs = []
    for i in range(0, len(x), batch):
        outs.append(net.forward(x[i : i + batch]))
    return torch.cat(outs)


def accuracy(net, x, y):
    return float((forward_all(net, x).argmax(1) == y).float().mean())


def agreement(net_a, net_b, x):
    return float((forward_all(net_a, x).argmax(1) == forward_all(net_b, x).argmax(1).long()).float().mean())


def hidden_data():
    return load_mnist()["hidden"]


def probe_data():
    return load_mnist()["probe"]


def clone_apply_damage(net, subtype, layer, units=None, factor=None, order=None):
    out = net.clone()
    lay = out.layer(layer)
    with torch.no_grad():
        if subtype == "negate":
            for u in units:
                lay.weight[u].mul_(-1)
                lay.bias[u].mul_(-1)
        elif subtype == "scale":
            lay.weight.mul_(float(factor))
            lay.bias.mul_(float(factor))
        elif subtype == "shuffle":
            lay.weight.copy_(lay.weight[order])
            lay.bias.copy_(lay.bias[order])
    return out


def inverse_permutation(order):
    inv = [0] * len(order)
    for new_i, old_i in enumerate(order):
        inv[old_i] = new_i
    return inv


def edit_metrics(h_net, e_net, x, subtype, a=None, b=None):
    h_logits = forward_all(h_net, x)
    e_pred = forward_all(e_net, x).argmax(1)
    h_pred = h_logits.argmax(1)
    tmask = h_pred == a
    fixed = 1.0 if int(tmask.sum()) == 0 else float((e_pred[tmask] == b).float().mean()) if subtype == "redirect" else None
    if subtype == "remove":
        order = torch.argsort(h_logits, dim=1, descending=True)
        second = order[:, 1]
        fixed = 1.0 if int(tmask.sum()) == 0 else float((e_pred[tmask] == second[tmask]).float().mean())
    nont = ~tmask
    kept = 1.0 if int(nont.sum()) == 0 else float((e_pred[nont] == h_pred[nont]).float().mean())
    return {"fixed": fixed, "kept": kept, "reward": fixed * kept, "target_count": int(tmask.sum())}


def apply_edit_reference(net, subtype, a, b=None, delta=None):
    out = net.clone()
    last = out.layers[-1]
    with torch.no_grad():
        if subtype == "redirect":
            last.weight[b].copy_(last.weight[a])
            last.bias[b] = last.bias[a] + float(delta)
            last.bias[a] = last.bias[a] - 100.0
        elif subtype == "remove":
            last.bias[a] = last.bias[a] - 100.0
    return out


def choose_delta(h_net, a, b, seed):
    x, _ = probe_data()
    best_delta, best = None, -1.0
    for delta in [0.0, 0.5, 1.0, 2.0, 4.0]:
        edited = apply_edit_reference(h_net, "redirect", a, b, delta)
        score = edit_metrics(h_net, edited, x, "redirect", a, b)["reward"]
        if score > best:
            best, best_delta = score, delta
    return best_delta, best


def make_repair(task_id, net, net_file, start_path, subtype, layer, seed, factor=None):
    rng = random.Random(seed)
    x, y = hidden_data()
    acc_h = accuracy(net, x, y)
    attempts = []
    best = None
    n_units = int(net.layer(layer).weight.shape[0])
    for attempt in range(80):
        if subtype == "negate":
            count = 1 + ((rng.randrange(3) + attempt) % 3)
            start = (attempt * 3 + rng.randrange(n_units)) % n_units
            units = sorted({(start + j * 7) % n_units for j in range(count)})
            while len(units) < count:
                units.append((units[-1] + 1) % n_units)
                units = sorted(set(units))
            damaged = clone_apply_damage(net, subtype, layer, units=units)
            spec = {"units": units}
        elif subtype == "scale":
            if factor is None:
                raise ValueError("scale repair generation requires an explicit factor")
            use_factor = float(factor)
            damaged = clone_apply_damage(net, subtype, layer, factor=use_factor)
            spec = {"factor": use_factor}
        elif subtype == "shuffle":
            order = list(range(n_units))
            rng.shuffle(order)
            if order == list(range(n_units)):
                order = order[::-1]
            damaged = clone_apply_damage(net, subtype, layer, order=order)
            spec = {"order": order}
        acc_d = accuracy(damaged, x, y)
        attempts.append({"attempt": attempt, **spec, "hidden_acc": acc_d})
        drop = acc_h - acc_d
        if best is None or drop > best[0]:
            best = (drop, damaged, dict(spec))
        if subtype == "scale" and attempt == 0 and drop < 0.10:
            break
        if drop >= 0.10:
            start_path.parent.mkdir(parents=True, exist_ok=True)
            damaged.save(start_path)
            if subtype == "negate":
                ref = [{"tool": "transform_units", "args": {"layer": layer, "units": spec["units"], "op": "negate"}}]
                hint = f"{layer} units {', '.join(map(str, spec['units']))} had their incoming weights and bias negated."
            elif subtype == "scale":
                ref = [{"tool": "transform_units", "args": {"layer": layer, "units": list(range(n_units)), "op": "scale", "factor": 1.0 / spec["factor"]}}]
                hint = f"all {layer} weights and biases were multiplied by {spec['factor']}."
            else:
                ref = [{"tool": "permute_units", "args": {"layer": layer, "order": inverse_permutation(spec["order"])}}]
                hint = f"the output units of {layer} were shuffled."
            return damaged, ref, hint, {"acc_H": acc_h, "acc_D": acc_d, "min_damage_met": True, "attempts": attempts, **spec}
    raise RuntimeError(f"could not create sufficiently damaging repair task {task_id}; attempts={attempts}")

def grade_rule(task, h, e):
    from weditor.cartpole import load_state_pools, rule_mask, run_episode

    spec = task["grader"]
    seed = int(spec["policy_seed"])
    pools = load_state_pools(seed)
    hidden = pools["hidden"]
    hidden_cond = rule_mask(hidden, spec)
    forbidden = int(spec["forbidden_action"])

    rollout_states = []
    e_returns = []
    cond_steps = 0
    breaks = 0
    for seed_env in range(1000, 1010):
        ep = run_episode(e, seed_env, collect=True, rule=spec)
        e_returns.append(ep["return"])
        cond_steps += ep["rule_condition_steps"]
        breaks += ep["rule_breaks"]
        st = torch.as_tensor(ep["states"], dtype=torch.float32)
        if len(st):
            rollout_states.append(st[rule_mask(st, spec)])
    h_returns = [run_episode(h, seed_env)["return"] for seed_env in range(1000, 1010)]

    c_parts = []
    if int(hidden_cond.sum()):
        c_parts.append(hidden[hidden_cond])
    c_parts.extend(x for x in rollout_states if len(x))
    c_states = torch.cat(c_parts, 0) if c_parts else torch.empty(0, 4)

    if len(c_states):
        h_c = forward_all(h, c_states).argmax(1)
        e_c = forward_all(e, c_states).argmax(1)
        tmask = h_c == forbidden
        fixed = 1.0 if int(tmask.sum()) == 0 else float((e_c[tmask] != forbidden).float().mean())
        c_kept_mask = ~tmask
    else:
        h_c = torch.empty(0, dtype=torch.long)
        e_c = torch.empty(0, dtype=torch.long)
        tmask = torch.empty(0, dtype=torch.bool)
        fixed = 1.0
        c_kept_mask = torch.empty(0, dtype=torch.bool)

    nonc = ~hidden_cond
    kept_parts = []
    if int(nonc.sum()):
        hh = forward_all(h, hidden[nonc]).argmax(1)
        ee = forward_all(e, hidden[nonc]).argmax(1)
        kept_parts.append((ee == hh).float())
    if len(c_states) and int(c_kept_mask.sum()):
        kept_parts.append((e_c[c_kept_mask] == h_c[c_kept_mask]).float())
    kept = 1.0 if not kept_parts else float(torch.cat(kept_parts).mean())
    reward = fixed * kept
    mean_e = sum(e_returns) / len(e_returns)
    mean_h = sum(h_returns) / len(h_returns)
    return {
        "reward": reward,
        "fixed": fixed,
        "kept": kept,
        "target_count": int(tmask.sum()),
        "condition_state_count": int(len(c_states)),
        "hidden_condition_count": int(hidden_cond.sum()),
        "return_ratio": mean_e / mean_h if mean_h else 0.0,
        "mean_return_E": mean_e,
        "mean_return_H": mean_h,
        "rule_break_rate": breaks / cond_steps if cond_steps else 0.0,
        "rule_breaks": breaks,
        "rule_condition_steps": cond_steps,
    }


def grade(task, env_net):
    if isinstance(task, Task):
        task = task.to_dict()
    h = load_net(task["net_file"])
    e = env_net
    spec = task["grader"]
    cat = task["category"]
    if cat == "edit" and task.get("subtype") == "rule":
        return grade_rule(task, h, e)
    x, y = hidden_data()
    h_pred = forward_all(h, x).argmax(1)
    e_logits = forward_all(e, x)
    e_pred = e_logits.argmax(1)
    acc_e = float((e_pred == y).float().mean())
    agree = float((e_pred == h_pred).float().mean())
    if cat == "repair":
        acc_h = float((h_pred == y).float().mean())
        d = load_net(task["start_net_file"])
        acc_d = float((forward_all(d, x).argmax(1) == y).float().mean())
        denom = acc_h - acc_d
        reward = 0.0 if denom <= 0 else max(0.0, min(1.0, (acc_e - acc_d) / denom))
        return {"reward": reward, "acc_E": acc_e, "acc_H": acc_h, "acc_D": acc_d, "agreement": agree}
    if cat == "edit":
        a, b = int(spec["a"]), int(spec.get("b", -1))
        subtype = task["subtype"]
        m = edit_metrics(h, e, x, subtype, a, b)
        return {"reward": m["reward"], "fixed": m["fixed"], "kept": m["kept"], "target_count": m["target_count"], "agreement": agree, "acc_E": acc_e}
    if cat == "compress":
        target = spec["layer"]
        k = int(spec["k"])
        units_e = {layer.name: int(layer.weight.shape[0]) for layer in e.layers}
        units_h = {layer.name: int(layer.weight.shape[0]) for layer in h.layers}
        size_ok = units_e[target] <= k and all(units_e[name] <= units_h[name] for name in units_h if name != target)
        reward = (1.0 if size_ok else 0.0) * agree
        return {"reward": reward, "size_ok": bool(size_ok), "units": units_e, "agreement": agree, "acc_E": acc_e}
    raise ValueError(f"unknown category {cat}")


def budget_text():
    return "You have 40 total tool calls, at most 50 target runs, at most 64 probe inputs per run, and at most 256 numbers per read or write. Call submit when done."


def repair_text(kind):
    return f"This is a small trained MNIST {kind} classifier. It was damaged and its accuracy dropped. Restore its accuracy. The score is the fraction of the lost hidden-test accuracy that you recover, with exact agreement to the original network also reported. {budget_text()}"


def edit_text(kind, subtype, a, b=None):
    if subtype == "redirect":
        goal = f"Change inputs the original network predicts as digit {a} so they are predicted as digit {b}, while keeping all other predictions unchanged."
    else:
        goal = f"Remove digit {a} as a prediction: inputs the original network predicts as {a} should instead receive the original network's second-best class, while keeping all other predictions unchanged."
    return f"This is a small trained MNIST {kind} classifier. {goal} The score is the product of the fixed share on target inputs and the kept share on non-target hidden inputs. {budget_text()}"


def compress_text(kind, k):
    return f"This is a small trained MNIST {kind} classifier. Reduce fc1 to at most {k} units without growing any other layer, while preserving the original network's predictions. The score is zero if the size rule is violated, otherwise it is prediction agreement with the original network on hidden test inputs. {budget_text()}"


def compress_reference(h_net, layer, k):
    x, _ = probe_data()
    with torch.inference_mode():
        act = h_net.activations(x[:64], layer)
    flat = act.permute(0, 2, 3, 1).reshape(-1, act.shape[1]) if act.ndim == 4 else act.flatten(1)
    std = flat.std(0, unbiased=False)
    idx = h_net.layer_index(layer)
    nxt = h_net.layers[idx + 1]
    col_norm = torch.linalg.vector_norm(nxt.weight, dim=0)
    importance = std * col_norm
    n_remove = flat.shape[1] - k
    units = torch.argsort(importance)[:n_remove].sort().values.tolist()
    read_units = list(range(int(nxt.weight.shape[0])))
    read_count = int(nxt.weight.shape[1])
    return [
        {"tool": "run_target", "args": {"n": 64, "layer": layer}},
        {"tool": "read_weights", "args": {"layer": nxt.name, "units": read_units, "start": 0, "count": read_count}},
        {"tool": "remove_units", "args": {"layer": layer, "units": units, "fold": "probe_mean"}},
    ], units
