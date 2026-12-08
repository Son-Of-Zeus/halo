import math

import torch

from weditor.data import load_mnist


class Domain:
    name = "base"
    input_description = ""
    output_description = ""

    def probe(self, task):
        raise NotImplementedError

    def run_target(self, env, probe_ids=None, states=None, label=None, n=32, offset=0, examples=4, layer=None):
        raise NotImplementedError

    def run_episodes(self, env, n):
        raise ValueError("run_episodes is only available for CartPole policy tasks")


def _check_common(env, n, offset, examples):
    if not isinstance(n, int) or n <= 0 or n > env.budgets["inputs"]:
        raise ValueError(f"n must be in 1..{env.budgets['inputs']}")
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    if not isinstance(examples, int) or examples < 0 or examples > 8:
        raise ValueError("examples must be an integer in 0..8")


def _append_layer_stats(env, out, x, layer):
    if layer is None:
        return out
    lay = env._layer(layer)
    with torch.inference_mode():
        act = env.net.activations(x, lay.name, before_flatten=True)
    if act.ndim == 4:
        flat = act.permute(0, 2, 3, 1).reshape(-1, act.shape[1])
    else:
        flat = act.flatten(1)
    out["layer"] = {
        "name": lay.name,
        "mean": [round(float(v), 3) for v in flat.mean(0)],
        "std": [round(float(v), 3) for v in flat.std(0, unbiased=False)],
    }
    return out


class MNISTDomain(Domain):
    name = "mnist"
    input_description = "MNIST image, 1x28x28, normalized"
    output_description = "10 logits for MNIST digits 0-9"

    def probe(self, task):
        return load_mnist()["probe"]

    def run_target(self, env, probe_ids=None, states=None, label=None, n=32, offset=0, examples=4, layer=None):
        _check_common(env, n, offset, examples)
        if states is not None:
            raise ValueError("explicit states are only valid for CartPole tasks")
        xprobe, yprobe = env.probe
        if probe_ids is not None:
            if not isinstance(probe_ids, list) or not all(isinstance(i, int) for i in probe_ids):
                raise ValueError("probe_ids must be a list of integers")
            if len(probe_ids) > env.budgets["inputs"]:
                raise ValueError(f"at most {env.budgets['inputs']} inputs per call")
            if any(i < 0 or i >= len(xprobe) for i in probe_ids):
                raise ValueError("probe id outside the visible probe split")
            ids = torch.tensor(probe_ids, dtype=torch.long)
        else:
            if label is not None:
                if not isinstance(label, int) or label < 0 or label > 9:
                    raise ValueError("label must be an integer digit 0..9")
                matches = torch.nonzero(yprobe == label).flatten()
                ids = matches[offset : offset + n]
            else:
                ids = torch.arange(offset, min(offset + n, len(xprobe)))
        x, y = xprobe[ids], yprobe[ids]
        with torch.inference_mode():
            logits = env.net.forward(x)
            pred = logits.argmax(1)
            acc = float((pred == y).float().mean()) if len(y) else 0.0
            counts = {}
            for cls in range(10):
                inds = torch.nonzero(y == cls).flatten()
                if len(inds):
                    pc = {}
                    for c in range(10):
                        val = int((pred[inds] == c).sum())
                        if val:
                            pc[str(c)] = val
                    counts[str(cls)] = pc
            examples_out = []
            for i in range(min(examples, len(ids))):
                examples_out.append({
                    "id": int(ids[i]),
                    "label": int(y[i]),
                    "pred": int(pred[i]),
                    "logits": [round(float(v), 2) for v in logits[i]],
                })
            out = {"accuracy": acc, "n": len(ids), "pred_counts_per_true_label": counts, "examples": examples_out}
        return _append_layer_stats(env, out, x, layer)


class CartPoleDomain(Domain):
    name = "cartpole"
    input_description = "CartPole-v1 observation [cart position x, cart velocity x_dot, pole angle theta, pole angular velocity theta_dot], raw"
    output_description = "2 logits; action 0 pushes left, action 1 pushes right"

    def probe(self, task):
        from weditor.cartpole import load_state_pools

        spec = task.get("grader", {}) if isinstance(task, dict) else task.grader
        return {"states": load_state_pools(int(spec["policy_seed"]))["probe"]}

    def run_target(self, env, probe_ids=None, states=None, label=None, n=32, offset=0, examples=4, layer=None):
        _check_common(env, n, offset, examples)
        if label is not None:
            raise ValueError("label selection is only valid for MNIST tasks")
        pool = env.probe["states"]
        explicit = states is not None
        if explicit:
            if not isinstance(states, list) or len(states) > env.budgets["inputs"]:
                raise ValueError(f"states must be a list of at most {env.budgets['inputs']} states")
            if not states or any((not isinstance(v, list)) or len(v) != 4 or not all(isinstance(z, (int, float)) and math.isfinite(z) for z in v) for v in states):
                raise ValueError("each state must be a list of 4 finite numbers")
            x = torch.tensor(states, dtype=torch.float32)
            ids = None
        elif probe_ids is not None:
            if not isinstance(probe_ids, list) or not all(isinstance(i, int) for i in probe_ids):
                raise ValueError("probe_ids must be a list of integers")
            if len(probe_ids) > env.budgets["inputs"]:
                raise ValueError(f"at most {env.budgets['inputs']} inputs per call")
            if any(i < 0 or i >= len(pool) for i in probe_ids):
                raise ValueError("probe id outside the visible probe pool")
            ids = torch.tensor(probe_ids, dtype=torch.long)
            x = pool[ids]
        else:
            ids = torch.arange(offset, min(offset + n, len(pool)))
            x = pool[ids]
        with torch.inference_mode():
            logits = env.net.forward(x)
            actions = logits.argmax(1)
            preds = []
            for i in range(len(x)):
                item = {"action": int(actions[i]), "scores": [round(float(v), 2) for v in logits[i]]}
                if ids is not None:
                    item["id"] = int(ids[i])
                elif explicit:
                    item["index"] = i
                preds.append(item)
            counts = {}
            for a in range(2):
                c = int((actions == a).sum())
                if c:
                    counts[str(a)] = c
            out = {"n": len(x), "predictions": preds, "action_counts": counts}
        return _append_layer_stats(env, out, x, layer)

    def run_episodes(self, env, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")
        if env.episodes_used + n > env.budgets["episodes"]:
            raise ValueError(f"episode budget exceeded ({env.budgets['episodes']} episodes per task)")
        spec = getattr(env.task, "grader", None) if not isinstance(env.task, dict) else env.task.get("grader", {})
        if not spec or "feature_index" not in spec:
            raise ValueError("this CartPole task has no rule specification")
        from weditor.cartpole import run_episodes_for_rule

        seeds = list(range(env.episode_seed_cursor, env.episode_seed_cursor + n))
        episodes = run_episodes_for_rule(env.net, seeds, spec)
        env.episode_seed_cursor += n
        env.episodes_used += n
        return {"episodes": episodes, "episodes_used": env.episodes_used, "episodes_left": env.budgets["episodes"] - env.episodes_used}


def get_domain(name):
    if name in (None, "mnist"):
        return MNISTDomain()
    if name == "cartpole":
        return CartPoleDomain()
    raise ValueError(f"unknown domain {name!r}")
