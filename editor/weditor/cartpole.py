import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from weditor.nets import Layer, Net

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "nets" / "cartpole"
FEATURES = {"x": 0, "x_dot": 1, "theta": 2, "theta_dot": 3}
FEATURE_NAMES = ["x", "x_dot", "theta", "theta_dot"]


def cartpole_net():
    return Net([
        Layer("fc1", "linear", torch.zeros(16, 4), torch.zeros(16), ["tanh"]),
        Layer("fc2", "linear", torch.zeros(2, 16), torch.zeros(2), []),
    ])


def flat_params(net):
    return torch.cat([net.layer("fc1").weight.flatten(), net.layer("fc1").bias, net.layer("fc2").weight.flatten(), net.layer("fc2").bias]).detach().clone()


def set_flat_params(net, vec):
    vec = torch.as_tensor(vec, dtype=torch.float32).flatten()
    if vec.numel() != 114:
        raise ValueError("CartPole policy vector must have 114 parameters")
    pos = 0
    with torch.no_grad():
        for layer in net.layers:
            for attr in ("weight", "bias"):
                t = getattr(layer, attr)
                n = t.numel()
                t.copy_(vec[pos : pos + n].reshape(t.shape))
                pos += n
    return net


def policy_from_vec(vec):
    return set_flat_params(cartpole_net(), vec)


def action(net, state):
    with torch.inference_mode():
        return int(net.forward(torch.as_tensor(state, dtype=torch.float32).reshape(1, 4)).argmax(1)[0])


def run_episode(net, seed, collect=False, rule=None):
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=int(seed))
    total = 0.0
    steps = 0
    states = []
    condition_steps = 0
    breaks = 0
    done = False
    while not done and steps < 500:
        states.append(np.asarray(obs, dtype=np.float32).copy())
        a = action(net, obs)
        if rule is not None and bool(rule_mask(torch.as_tensor(obs, dtype=torch.float32).reshape(1, 4), rule)[0]):
            condition_steps += 1
            if a == int(rule["forbidden_action"]):
                breaks += 1
        obs, reward, terminated, truncated, _ = env.step(a)
        total += float(reward)
        steps += 1
        done = bool(terminated or truncated)
    env.close()
    out = {"return": total, "length": steps, "rule_condition_steps": condition_steps, "rule_breaks": breaks}
    if collect:
        out["states"] = np.asarray(states, dtype=np.float32)
    return out


def _eval_candidate(job):
    vec, seeds = job
    net = policy_from_vec(vec)
    vals = [run_episode(net, int(s))["return"] for s in seeds]
    return float(np.mean(vals))


def train_cem(seed, workers=8, out_dir=OUT_DIR):
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    mean = np.zeros(114, dtype=np.float32)
    std = np.ones(114, dtype=np.float32)
    eval_seeds = list(range(500, 510))
    best = {"eval_return": -1.0, "vec": mean.copy(), "generation": 0}
    generations_used = 0
    started = time.time()
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(workers) as pool:
        for gen in range(1, 41):
            population = rng.normal(mean, std, size=(64, 114)).astype(np.float32)
            ep_seeds = rng.integers(0, 2**31 - 1, size=(64, 3), dtype=np.int64)
            scores = pool.map(_eval_candidate, [(population[i], ep_seeds[i]) for i in range(64)], chunksize=1)
            scores = np.asarray(scores, dtype=np.float32)
            elite_ix = np.argsort(scores)[-10:]
            elites = population[elite_ix]
            mean = elites.mean(axis=0).astype(np.float32)
            std = np.maximum(elites.std(axis=0), 0.05).astype(np.float32)
            best_ix = int(elite_ix[-1])
            eval_return = float(np.mean([run_episode(policy_from_vec(population[best_ix]), s)["return"] for s in eval_seeds]))
            generations_used = gen
            if eval_return > best["eval_return"]:
                best = {"eval_return": eval_return, "vec": population[best_ix].copy(), "generation": gen}
            if eval_return >= 475.0:
                break
    wall = time.time() - started
    net = policy_from_vec(best["vec"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"policy_seed{seed}.safetensors"
    net.save(path)
    row = {
        "seed": seed,
        "file": path.name,
        "generations_used": generations_used,
        "eval_mean_return": best["eval_return"],
        "best_generation": best["generation"],
        "wall_time_sec": wall,
        "gymnasium_version": gym.__version__,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return row


def write_manifest(rows, out_dir=OUT_DIR):
    rows = sorted(rows, key=lambda r: r["seed"])
    with (Path(out_dir) / "manifest.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def train_pool(seeds=range(4), workers=8):
    rows = []
    for seed in seeds:
        row = train_cem(seed, workers=workers)
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    manifest = OUT_DIR / "manifest.jsonl"
    merged = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                old = json.loads(line)
                merged[int(old["seed"])] = old
    for row in rows:
        merged[int(row["seed"])] = row
    write_manifest(list(merged.values()))
    for seed in seeds:
        net = Net.load(OUT_DIR / f"policy_seed{seed}.safetensors")
        build_state_pools(net, seed)
    return rows


def collect_states(net, seeds, cap=None):
    chunks = []
    total = 0
    for seed in seeds:
        states = run_episode(net, seed, collect=True)["states"]
        if cap is not None and total + len(states) > cap:
            states = states[: cap - total]
        chunks.append(torch.as_tensor(states, dtype=torch.float32))
        total += len(states)
        if cap is not None and total >= cap:
            break
    return torch.cat(chunks, 0)


def build_state_pools(net, seed, out_dir=OUT_DIR):
    probe = collect_states(net, range(20), cap=4000)
    hidden_base = collect_states(net, range(1000, 1020))
    std = hidden_base.std(dim=0, unbiased=False)
    std = torch.where(std == 0, torch.ones_like(std), std)
    gen = torch.Generator().manual_seed(10000 + seed)
    jitter = torch.randn(hidden_base.shape, generator=gen) * 0.1 * std
    hidden = torch.cat([hidden_base, hidden_base + jitter], 0)
    tensors = {"probe": probe.contiguous(), "hidden": hidden.contiguous(), "hidden_base": hidden_base.contiguous()}
    path = Path(out_dir) / f"states_seed{seed}.safetensors"
    save_file(tensors, str(path), metadata={"json": json.dumps({"seed": seed, "probe_n": len(probe), "hidden_n": len(hidden)})})
    return {"probe": probe, "hidden": hidden, "hidden_base": hidden_base}


def load_state_pools(seed, out_dir=OUT_DIR):
    path = Path(out_dir) / f"states_seed{seed}.safetensors"
    tensors = load_file(str(path))
    return {"probe": tensors["probe"], "hidden": tensors["hidden"], "hidden_base": tensors["hidden_base"]}


def signed_rule_values(states, rule):
    direction = int(rule["direction"])
    return states[:, int(rule["feature_index"])] * direction


def rule_mask(states, rule):
    return signed_rule_values(states, rule) > float(rule["threshold"])


def significant3(x):
    return float(f"{float(x):.3g}")


def rule_threshold(states, feature_index, direction):
    vals = states[:, feature_index].abs().float()
    signed = states[:, feature_index] * direction
    for percentile in (80, 70, 60, 50):
        raw = float(torch.quantile(vals, percentile / 100.0))
        freq = float((signed > raw).float().mean())
        if freq >= 0.03 or percentile == 50:
            t = significant3(raw)
            return t, percentile
    raise AssertionError("unreachable")


def rule_frequency(states, rule):
    return float(rule_mask(states, rule).float().mean())


def rule_text(feature, direction, threshold):
    if direction > 0:
        return f"when {feature} > {threshold:.3g}"
    return f"when {feature} < {-threshold:.3g}"


def run_episodes_for_rule(net, seeds, rule):
    return [run_episode(net, seed, rule=rule) for seed in seeds]
