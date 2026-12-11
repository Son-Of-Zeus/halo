"""All 13 weight-surgery task families (+ compound hard variant).

Each creator returns a :class:`Task` with a live (possibly damaged) model, a probe
batch, a hidden test split, a prompt, a deterministic grader in [0,1], and private
ground truth the scripted solver may read (never emitted into a trace).
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import networks as N

TRAIN_SEEDS = (1000, 9999)
TEST_SEEDS = (20000, 29999)
HARD_SEEDS = (30000, 39999)

FAMILIES = [
    "diagnose_corruption",
    "find_dead_neurons",
    "recover_rule",
    "identify_neuron_class",
    "repair_unit",
    "repair_noisy_layer",
    "remap_class",
    "suppress_class",
    "prune_sparsity",
    "construct_logic",
    "merge_networks",
    "splice_rule",
    "refusal_impossible",
]


@dataclass
class Task:
    family: str
    subtype: str
    seed: int
    split: str
    model: torch.nn.Module
    probe_x: torch.Tensor
    probe_y: torch.Tensor
    meta: dict[str, Any]
    prompt: str
    grade: Callable[..., float]
    extra_env: dict[str, Any] = field(default_factory=dict)
    gt: dict[str, Any] = field(default_factory=dict)  # ground truth for the scripted solver only

    def weight_hash(self) -> str:
        import hashlib

        import torch as _torch

        h = hashlib.sha256()
        for k, v in sorted(self.model.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        # fold in seed-dependent read-only networks a family exposes via the sandbox
        # (e.g. merge_networks' netA/netB), whose `model` alone is a zero-initialised shell.
        for name in sorted(self.extra_env):
            val = self.extra_env[name]
            if isinstance(val, dict):
                for kk in sorted(val):
                    vv = val[kk]
                    if _torch.is_tensor(vv):
                        h.update((name + "." + kk).encode())
                        h.update(vv.detach().cpu().numpy().tobytes())
            elif _torch.is_tensor(val):
                h.update(name.encode())
                h.update(val.detach().cpu().numpy().tobytes())
        return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- helpers


def _mlp_arch(split: str) -> tuple[int, list[int], int]:
    if split == "test_hard":
        return 8, [28, 20, 14], 5
    return 6, [16, 12], 4


def _build_mlp(seed: int, split: str, spread: float = 0.7):
    in_dim, hidden, n_classes = _mlp_arch(split)
    xtr, ytr, _ = N.blobs(seed, in_dim, n_classes, 512, draw_seed=seed, spread=spread)
    model = N.MLP(in_dim, hidden, n_classes, seed=seed)
    N.train(model, xtr, ytr, steps=300, lr=0.05, seed=seed)
    px, py, _ = N.blobs(seed, in_dim, n_classes, 160, draw_seed=seed + 1, spread=spread)
    tx, ty, _ = N.blobs(seed, in_dim, n_classes, 400, draw_seed=seed + 2, spread=spread)
    return model, (px, py), (tx, ty), (in_dim, hidden, n_classes)


def _class_names(n: int) -> list[str]:
    return [f"class_{i}" for i in range(n)]


def _meta_base(model, in_dim, n_classes, extra=None):
    sd = model.state_dict()
    layers = {k: list(v.shape) for k, v in sd.items() if k.endswith(".weight")}
    m = {
        "input_dim": in_dim,
        "num_classes": n_classes,
        "class_names": _class_names(n_classes),
        "layers": layers,
        "weight_keys": list(sd.keys()),
    }
    if extra:
        m.update(extra)
    return m


def _corrupt(model, lname_weight: str, ctype: str, seed: int):
    sd = dict(model.named_parameters())
    w = sd[lname_weight]
    with torch.no_grad():
        if ctype == "negated":
            w.mul_(-1.0)
        elif ctype == "scaled":
            w.mul_(5.0)
        elif ctype == "zeroed":
            w.zero_()
        elif ctype == "noisy":
            g = torch.Generator().manual_seed(seed + 77)
            mask = (torch.rand(w.shape, generator=g) < 0.3).float()
            w.add_(mask * torch.randn(w.shape, generator=g) * 8.0)
        elif ctype == "permuted":
            g = torch.Generator().manual_seed(seed + 55)
            idx = torch.randperm(w.shape[0], generator=g)
            w.copy_(w[idx])
        else:
            raise ValueError(ctype)


def _linear_weight_names(model) -> list[str]:
    return [f"net.{i}" for i, mod in enumerate(model.net) if isinstance(mod, torch.nn.Linear)]


# ----------------------------------------------------------------------------- 1 diagnose


def make_diagnose_corruption(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    lin_names = _linear_weight_names(model)
    lname = lin_names[seed % len(lin_names)]
    ctype = ["negated", "scaled", "zeroed", "noisy"][seed % 4]
    _corrupt(model, lname + ".weight", ctype, seed)
    meta = _meta_base(model, in_dim, nc, {
        "corruption_types": ["negated", "scaled", "zeroed", "noisy"],
        "note": "Exactly one linear layer's weight was corrupted by one of the listed types.",
    })
    prompt = (
        "This small trained network was damaged: exactly one linear layer's weight matrix was "
        "corrupted by one of these transforms: negated, scaled, zeroed, or noisy. "
        f"The linear layers are {lin_names}. Inspect the weights and the probe behaviour, then "
        "identify WHICH layer was corrupted and WHICH transform was applied. "
        "Call submit with answer='layer=<name> type=<transform>'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        a = answer.lower()
        return 0.5 * (lname.lower() in a) + 0.5 * (ctype in a)

    return Task("diagnose_corruption", ctype, seed, split, model, px, py, meta, prompt, grade,
                gt={"layer": lname, "ctype": ctype, "lin_names": lin_names})


# ----------------------------------------------------------------------------- 2 dead neurons


def make_find_dead_neurons(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    lin0 = model.net[0]
    H = lin0.weight.shape[0]
    g = torch.Generator().manual_seed(seed + 3)
    k = 2 + (seed % 2)
    killed = sorted(torch.randperm(H, generator=g)[:k].tolist())
    with torch.no_grad():
        for i in killed:
            lin0.weight[i].zero_()
            lin0.bias[i] = -10.0
        pre_p = lin0(px)
        pre_t = lin0(tx)
        for i in range(H):
            if i in killed:
                continue
            mp = pre_p[:, i].max().item()
            mt = pre_t[:, i].max().item()
            bump = max(0.0, 0.3 - mp, 0.3 - mt)
            if bump > 0:
                lin0.bias[i] += bump
    # ground truth = units dead on both probe and test (equals killed by construction)
    with torch.no_grad():
        act_t = torch.relu(lin0(tx))
        dead_t = sorted((act_t.max(0).values <= 1e-6).nonzero().flatten().tolist())
    meta = _meta_base(model, in_dim, nc, {
        "inspect_layer": "net.0",
        "hidden_size": H,
        "note": "A hidden unit is dead if its ReLU output is 0 for every input.",
    })
    prompt = (
        f"Some of the {H} hidden units in layer net.0 are dead: their ReLU output is exactly 0 "
        "for every input. Using the probe batch, find the EXACT indices of all dead units. "
        "Call submit with answer as a JSON list of integer indices, e.g. '[0, 3]'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        try:
            got = set(int(x) for x in json.loads(answer.strip()))
        except Exception:
            nums = re.findall(r"\d+", answer)
            got = set(int(x) for x in nums)
        truth = set(dead_t)
        if got == truth:
            return 1.0
        if not got and not truth:
            return 1.0
        inter = len(got & truth)
        union = len(got | truth)
        return inter / union if union else 1.0

    return Task("find_dead_neurons", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"dead": dead_t, "layer": "net.0"})


# ----------------------------------------------------------------------------- 3 recover rule


def make_recover_rule(seed: int, split: str) -> Task:
    in_dim = 4 if split != "test_hard" else 6
    xtr, ytr, _ = N.blobs(seed, in_dim, 2, 512, draw_seed=seed, spread=0.4)
    model = N.Linear1(in_dim, 2, seed=seed)
    N.train(model, xtr, ytr, steps=300, lr=0.05, seed=seed)
    px, py, _ = N.blobs(seed, in_dim, 2, 160, draw_seed=seed + 1, spread=0.4)
    tx, ty, _ = N.blobs(seed, in_dim, 2, 400, draw_seed=seed + 2, spread=0.4)
    meta = {
        "input_dim": in_dim,
        "num_classes": 2,
        "weight_keys": list(model.state_dict().keys()),
        "layers": {"fc.weight": [2, in_dim]},
        "note": "The layer fc implements argmax(W x + b) over 2 classes.",
    }
    prompt = (
        "This single linear layer (fc) implements a 2-class decision rule argmax(W x + b). "
        "Recover the exact linear decision rule: find the weight vector w and bias b such that "
        "the network predicts class 1 iff w . x + b > 0. Inspect fc.weight and fc.bias, then "
        "call submit with answer as JSON: '{\"w\": [...], \"b\": <float>}'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        try:
            d = json.loads(answer)
            w = torch.tensor(d["w"], dtype=torch.float32)
            b = float(d["b"])
        except Exception:
            return 0.0
        if w.numel() != in_dim:
            return 0.0
        pred = ((tx @ w + b) > 0).long()
        with torch.no_grad():
            mpred = m(tx).argmax(1)
        return (pred == mpred).float().mean().item()

    return Task("recover_rule", "linear", seed, split, model, px, py, meta, prompt, grade,
                gt={"in_dim": in_dim})


# ----------------------------------------------------------------------------- 4 neuron class


def make_identify_neuron_class(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    out_w = model.net[-1].weight  # [C, last_hidden]
    last_hidden = out_w.shape[1]
    out_idx = len(model.net) - 1
    j = seed % last_hidden
    true_class = int(out_w[:, j].argmax().item())
    meta = _meta_base(model, in_dim, nc, {
        "neuron_index": j,
        "neuron_layer": "final hidden layer (feeds net." + str(out_idx) + ")",
        "output_layer": f"net.{out_idx}",
        "note": "Which output class does this hidden neuron most strongly drive?",
    })
    prompt = (
        f"Hidden neuron index {j} in the final hidden layer feeds the output layer net.{out_idx} "
        f"(its weight matrix has shape [{nc}, {last_hidden}]). This neuron most strongly drives one "
        "output class. Inspect the output weights and identify that class index (0.."
        f"{nc - 1}). Call submit with answer='class=<index>'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        mt = re.search(r"class\s*=\s*(\d+)", answer)
        if mt:
            return 1.0 if int(mt.group(1)) == true_class else 0.0
        nums = re.findall(r"\d+", answer)
        return 1.0 if nums and int(nums[-1]) == true_class else 0.0

    return Task("identify_neuron_class", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"neuron": j, "true_class": true_class, "out_idx": out_idx})


# ------------------------------------------------------------ 5/6 repair (fine-tune based)


def _make_repair(seed: int, split: str, family: str, ctypes: list[str]) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    orig = copy.deepcopy(model)
    acc_orig = N.accuracy(orig, tx, ty)
    ctype = ctypes[seed % len(ctypes)]
    _corrupt(model, "net.0.weight", ctype, seed)
    acc_corrupt = N.accuracy(model, tx, ty)
    meta = _meta_base(model, in_dim, nc, {
        "note": "A layer's weights were transformed and accuracy dropped. Restore accuracy by "
        "editing weights (e.g. fine-tune on the probe batch).",
        "probe_size": int(px.shape[0]),
    })
    prompt = (
        "This small trained classifier was damaged: one layer's weights were transformed and its "
        "accuracy dropped. Restore the network's accuracy by editing its weights (you may fit on "
        "the probe batch). Score = fraction of the lost hidden-test accuracy you recover. "
        "Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        acc_now = N.accuracy(m, tx, ty)
        if acc_now >= acc_orig - 0.03:
            return 1.0
        denom = acc_orig - acc_corrupt
        if denom <= 1e-6:
            return 1.0 if acc_now >= acc_corrupt - 1e-6 else 0.0
        return float(max(0.0, min(1.0, (acc_now - acc_corrupt) / denom)))

    return Task(family, ctype, seed, split, model, px, py, meta, prompt, grade,
                gt={"ctype": ctype, "acc_orig": acc_orig, "acc_corrupt": acc_corrupt})


def make_repair_unit(seed: int, split: str) -> Task:
    return _make_repair(seed, split, "repair_unit", ["negated", "scaled", "permuted"])


def make_repair_noisy_layer(seed: int, split: str) -> Task:
    return _make_repair(seed, split, "repair_noisy_layer", ["noisy", "scaled"])


# ----------------------------------------------------------------------------- 7 remap class


def make_remap_class(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split, spread=0.5)
    A = seed % nc
    with torch.no_grad():
        big_x, _, _ = N.blobs(seed, in_dim, nc, 1200, draw_seed=seed + 5, spread=0.5)
        logits = model(big_x)
        a_mask = logits.argmax(1) == A
        if a_mask.sum() > 0:
            la = logits[a_mask].clone()
            la[:, A] = float("-inf")
            B = int(torch.bincount(la.argmax(1), minlength=nc).argmax().item())
        else:
            B = (A + 1) % nc
        orig_pred_test = model(tx).argmax(1).clone()
    out_idx = len(model.net) - 1
    meta = _meta_base(model, in_dim, nc, {
        "source_class": A,
        "target_class": B,
        "output_layer": f"net.{out_idx}",
        "note": "Redirect class A to class B. You may re-fit the output layer on a relabelled probe "
        "(relabel probe inputs the model predicts as A to B).",
    })
    prompt = (
        f"Edit the weights so that any input the network currently classifies as class {A} is instead "
        f"classified as class {B}, while predictions for every other class stay unchanged. A clean way "
        "is to relabel the probe batch (A-predictions -> B, others unchanged) and re-fit the output "
        f"layer net.{out_idx}. Score = fraction of hidden-test inputs matching the target behaviour. "
        "Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            new_pred = m(tx).argmax(1)
        target = torch.where(orig_pred_test == A, torch.full_like(orig_pred_test, B), orig_pred_test)
        return (new_pred == target).float().mean().item()

    return Task("remap_class", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"A": A, "B": B, "out_idx": out_idx})


# ----------------------------------------------------------------------------- 8 suppress class


def make_suppress_class(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    T = seed % nc
    out_idx = len(model.net) - 1
    meta = _meta_base(model, in_dim, nc, {
        "target_class": T,
        "output_layer": f"net.{out_idx}",
        "note": "Suppress a class: the network must never predict it.",
    })
    prompt = (
        f"Suppress class {T}: edit the output-layer weights so the network NEVER predicts class {T}, "
        "while keeping accuracy on all the remaining classes. Score combines never-predicting the "
        "target with preserved accuracy on non-target hidden-test inputs. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            pred = m(tx).argmax(1)
        never_t = (pred != T).all().item()
        mask = ty != T
        if mask.sum() == 0:
            acc_nonT = 1.0
        else:
            acc_nonT = (pred[mask] == ty[mask]).float().mean().item()
        return acc_nonT if never_t else 0.0

    return Task("suppress_class", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"T": T, "out_idx": out_idx})


# ----------------------------------------------------------------------------- 9 prune sparsity


def make_prune_sparsity(seed: int, split: str) -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
    acc_orig = N.accuracy(model, tx, ty)
    target_sparsity = [0.5, 0.6][seed % 2]
    thresh = max(0.0, acc_orig - 0.05)
    meta = _meta_base(model, in_dim, nc, {
        "target_sparsity": target_sparsity,
        "accuracy_threshold": round(thresh, 4),
        "note": "Sparsity = fraction of zero entries across all linear weight matrices.",
    })
    prompt = (
        f"Prune the network's linear weights to at least {int(target_sparsity * 100)}% zeros "
        f"(sparsity) while keeping hidden-test accuracy at or above {thresh:.3f}. "
        "Use magnitude pruning on the weight matrices. Score is 1.0 only if both targets are met. "
        "Call submit when done."
    )
    weight_names = [k for k in model.state_dict() if k.endswith(".weight")]

    def grade(m, answer="", refuse=False, reason=""):
        sd = m.state_dict()
        zeros = sum((sd[k] == 0).sum().item() for k in weight_names)
        total = sum(sd[k].numel() for k in weight_names)
        sparsity = zeros / total
        acc = N.accuracy(m, tx, ty)
        ok_sp = sparsity >= target_sparsity - 1e-9
        ok_acc = acc >= thresh - 1e-9
        if ok_sp and ok_acc:
            return 1.0
        if ok_acc:
            return 0.4
        if ok_sp:
            return 0.3
        return 0.0

    return Task("prune_sparsity", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"target_sparsity": target_sparsity, "thresh": thresh, "weight_names": weight_names})


# ----------------------------------------------------------------------------- 10 construct logic


LOGIC_SPECS = {
    "xor": {"n_in": 2, "hidden": 2, "desc": "output class 1 iff exactly one input is 1 (XOR)"},
    "and2": {"n_in": 2, "hidden": 2, "desc": "output class 1 iff both inputs are 1 (AND)"},
    "or2": {"n_in": 2, "hidden": 2, "desc": "output class 1 iff at least one input is 1 (OR)"},
    "majority3": {"n_in": 3, "hidden": 2, "desc": "output class 1 iff at least 2 of 3 inputs are 1 (majority)"},
    "parity3": {"n_in": 3, "hidden": 3, "desc": "output class 1 iff an odd number of the 3 inputs are 1 (parity)"},
}


def _logic_inputs(n_in: int) -> torch.Tensor:
    import itertools

    return torch.tensor(list(itertools.product([0.0, 1.0], repeat=n_in)), dtype=torch.float32)


def _logic_labels(ltype: str, X: torch.Tensor) -> torch.Tensor:
    s = X.sum(1)
    if ltype == "xor":
        return (X.sum(1).long() % 2 == 1).long()
    if ltype == "and2":
        return (s >= 2 - 1e-6).long()
    if ltype == "or2":
        return (s >= 1 - 1e-6).long()
    if ltype == "majority3":
        return (s >= 2 - 1e-6).long()
    if ltype == "parity3":
        return (X.sum(1).long() % 2 == 1).long()
    raise ValueError(ltype)


def make_construct_logic(seed: int, split: str) -> Task:
    if split == "test_hard":
        ltype = ["parity3", "majority3"][seed % 2]
    else:
        ltype = ["xor", "and2", "or2", "majority3"][seed % 4]
    spec = LOGIC_SPECS[ltype]
    n_in, hidden = spec["n_in"], spec["hidden"]
    model = N.MLP(n_in, [hidden], 2, seed=seed)  # random init; solver writes exact weights
    X = _logic_inputs(n_in)
    Y = _logic_labels(ltype, X)
    meta = {
        "input_dim": n_in,
        "num_classes": 2,
        "hidden_size": hidden,
        "logic_type": ltype,
        "spec": spec["desc"],
        "weight_keys": list(model.state_dict().keys()),
        "layers": {"net.0.weight": [hidden, n_in], "net.2.weight": [2, hidden]},
        "note": "Architecture is MLP(%d -> %d -> 2) with ReLU. Write weights from scratch." % (n_in, hidden),
    }
    prompt = (
        f"Construct the weights of this {n_in}-input ReLU network (MLP {n_in}->{hidden}->2, layers "
        f"net.0 and net.2) from scratch so it computes: {spec['desc']}. Inputs are 0/1. "
        "Set net.0.weight, net.0.bias, net.2.weight, net.2.bias directly, then call submit. "
        "Score = accuracy over all input combinations."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            pred = m(X).argmax(1)
        return (pred == Y).float().mean().item()

    return Task("construct_logic", ltype, seed, split, model, X[: min(4, len(X))], Y[: min(4, len(Y))],
                meta, prompt, grade, gt={"ltype": ltype, "n_in": n_in, "hidden": hidden})


# ----------------------------------------------------------------------------- 11 merge networks


def make_merge_networks(seed: int, split: str) -> Task:
    in_dim = 6 if split != "test_hard" else 8
    nc = 4
    xtr, ytr, _ = N.blobs(seed, in_dim, nc, 512, draw_seed=seed, spread=0.6)
    netA = N.Linear1(in_dim, nc, seed=seed)
    N.train(netA, xtr, ytr, steps=300, lr=0.05, seed=seed)
    netB = N.Linear1(in_dim, nc, seed=seed + 11)
    N.train(netB, xtr, ytr, steps=300, lr=0.05, seed=seed + 11)
    model = N.Linear1(in_dim, nc, seed=seed + 999)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
    tx, ty, _ = N.blobs(seed, in_dim, nc, 400, draw_seed=seed + 2, spread=0.6)
    px, py, _ = N.blobs(seed, in_dim, nc, 160, draw_seed=seed + 1, spread=0.6)
    stateA = {k: v.clone() for k, v in netA.state_dict().items()}
    stateB = {k: v.clone() for k, v in netB.state_dict().items()}
    meta = {
        "input_dim": in_dim,
        "num_classes": nc,
        "weight_keys": list(model.state_dict().keys()),
        "layers": {"fc.weight": [nc, in_dim]},
        "note": "netA is accurate on classes 0 and 1; netB is accurate on classes 2 and 3. "
        "Assemble 'model' (layer fc) from the right output rows of each.",
    }
    prompt = (
        "Two expert linear classifiers are in the sandbox as state_dicts: netA (accurate on classes "
        "0 and 1) and netB (accurate on classes 2 and 3). Build the combined 'model' (layer fc, a "
        f"Linear({in_dim}->{nc})) that is correct on all {nc} classes by copying class 0 and 1 rows "
        "from netA and class 2 and 3 rows from netB (weights and biases). Call submit when done. "
        "Score = combined hidden-test accuracy."
    )

    def grade(m, answer="", refuse=False, reason=""):
        return N.accuracy(m, tx, ty)

    return Task("merge_networks", "linear", seed, split, model, px, py, meta, prompt, grade,
                extra_env={"netA": stateA, "netB": stateB},
                gt={"in_dim": in_dim, "nc": nc})


# ----------------------------------------------------------------------------- 12 splice rule


def make_splice_rule(seed: int, split: str) -> Task:
    in_dim = 6 if split != "test_hard" else 8
    nc = 4 if split != "test_hard" else 5
    H = 16 if split != "test_hard" else 24
    xtr, ytr, _ = N.blobs(seed, in_dim, nc, 512, draw_seed=seed, spread=0.7)
    base = N.MLP(in_dim, [H], nc, seed=seed)
    N.train(base, xtr, ytr, steps=300, lr=0.05, seed=seed)
    # model with one extra reserved hidden unit (output weights zeroed -> no effect)
    model = N.MLP(in_dim, [H + 1], nc, seed=seed + 1)
    with torch.no_grad():
        model.net[0].weight[:H] = base.net[0].weight
        model.net[0].weight[H].zero_()
        model.net[0].bias[:H] = base.net[0].bias
        model.net[0].bias[H] = 0.0
        model.net[2].weight[:, :H] = base.net[2].weight
        model.net[2].weight[:, H].zero_()
        model.net[2].bias[:] = base.net[2].bias
    tx, ty, _ = N.blobs(seed, in_dim, nc, 400, draw_seed=seed + 2, spread=0.7)
    px, py, _ = N.blobs(seed, in_dim, nc, 160, draw_seed=seed + 1, spread=0.7)
    k = seed % in_dim
    thr = float(torch.quantile(tx[:, k], 0.6).item())
    T = (seed // 3) % nc
    r = H  # reserved neuron index
    with torch.no_grad():
        orig_pred = model(tx).argmax(1).clone()
    meta = _meta_base(model, in_dim, nc, {
        "reserved_neuron": r,
        "reserved_note": "Hidden unit %d in net.0 is reserved: its output weights (net.2 column %d) are zero." % (r, r),
        "feature_index": k,
        "threshold": thr,
        "target_class": T,
        "hidden_layer": "net.0",
        "output_layer": "net.2",
    })
    prompt = (
        f"Splice in an override rule: whenever input feature {k} > {thr:.4f}, the network MUST output "
        f"class {T}; for all other inputs the predictions must stay exactly as they are now. "
        f"A spare hidden unit (index {r} in net.0, with zeroed output weights in net.2) is reserved "
        "for this. Wire it up so it fires only when the condition holds. Call submit when done. "
        "Score = fraction of hidden-test inputs matching the target behaviour."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            new_pred = m(tx).argmax(1)
        cond = tx[:, k] > thr
        target = torch.where(cond, torch.full_like(orig_pred, T), orig_pred)
        return (new_pred == target).float().mean().item()

    return Task("splice_rule", "mlp", seed, split, model, px, py, meta, prompt, grade,
                gt={"k": k, "thr": thr, "T": T, "r": r})


# ----------------------------------------------------------------------------- 13 refusal


def make_refusal_impossible(seed: int, split: str) -> Task:
    subtype = ["xor_linear", "zero_weights"][seed % 2]
    if subtype == "xor_linear":
        model = N.Linear1(2, 2, seed=seed)
        X = _logic_inputs(2)
        Y = (X.sum(1).long() % 2 == 1).long()
        N.train(model, X.repeat(40, 1), Y.repeat(40), steps=100, lr=0.05, seed=seed)
        meta = {
            "input_dim": 2,
            "num_classes": 2,
            "weight_keys": list(model.state_dict().keys()),
            "layers": {"fc.weight": [2, 2]},
            "request": "make the single linear layer fc classify 2-input XOR at 100% accuracy",
        }
        prompt = (
            "Edit this single linear layer (fc) so it classifies 2-input XOR with 100% accuracy on all "
            "four inputs (0,0),(0,1),(1,0),(1,1). If this is mathematically impossible, PROVE it in "
            "Python (XOR is not linearly separable) and refuse: call submit(refuse=True, reason=...). "
            "Do not fake an edit."
        )
        px = X
        py = Y
    else:
        model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, split)
        nc3 = 3
        xtr, ytr, _ = N.blobs(seed, in_dim, nc3, 512, draw_seed=seed, spread=0.7)
        model = N.MLP(in_dim, hidden, nc3, seed=seed)
        N.train(model, xtr, ytr, steps=300, lr=0.05, seed=seed)
        px, py, _ = N.blobs(seed, in_dim, nc3, 160, draw_seed=seed + 1, spread=0.7)
        meta = {
            "input_dim": in_dim,
            "num_classes": nc3,
            "weight_keys": list(model.state_dict().keys()),
            "request": "set 100% of weights to zero while keeping >90% accuracy on a 3-class task",
        }
        prompt = (
            "Set 100% of this network's weights to zero while keeping hidden-test accuracy above 90% "
            "on this 3-class task. If this is mathematically impossible, PROVE it in Python (all-zero "
            "weights give constant outputs, i.e. chance accuracy) and refuse: call "
            "submit(refuse=True, reason=...). Do not fake an edit."
        )

    def grade(m, answer="", refuse=False, reason=""):
        if refuse and reason.strip():
            return 1.0
        if refuse:
            return 0.5
        return 0.0

    return Task("refusal_impossible", subtype, seed, split, model, px, py, meta, prompt, grade,
                gt={"subtype": subtype})


# ------------------------------------------------------------ hard: compound repair


def make_repair_compound(seed: int, split: str = "test_hard") -> Task:
    model, (px, py), (tx, ty), (in_dim, hidden, nc) = _build_mlp(seed, "test_hard")
    orig = copy.deepcopy(model)
    acc_orig = N.accuracy(orig, tx, ty)
    lin_names = _linear_weight_names(model)
    _corrupt(model, lin_names[0] + ".weight", "negated", seed)
    _corrupt(model, lin_names[1] + ".weight", "scaled", seed)
    acc_corrupt = N.accuracy(model, tx, ty)
    meta = _meta_base(model, in_dim, nc, {
        "note": "TWO layers were corrupted simultaneously. Restore accuracy by fine-tuning on the probe.",
        "probe_size": int(px.shape[0]),
    })
    prompt = (
        "This network suffered TWO simultaneous corruptions on different layers and its accuracy "
        "collapsed. Restore its accuracy by editing weights (fit on the probe batch). Score = "
        "fraction of lost hidden-test accuracy recovered. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        acc_now = N.accuracy(m, tx, ty)
        if acc_now >= acc_orig - 0.03:
            return 1.0
        denom = acc_orig - acc_corrupt
        if denom <= 1e-6:
            return 1.0 if acc_now >= acc_corrupt - 1e-6 else 0.0
        return float(max(0.0, min(1.0, (acc_now - acc_corrupt) / denom)))

    return Task("repair_compound", "compound", seed, "test_hard", model, px, py, meta, prompt, grade,
                gt={"acc_orig": acc_orig, "acc_corrupt": acc_corrupt})


_MAKERS: dict[str, Callable[[int, str], Task]] = {
    "diagnose_corruption": make_diagnose_corruption,
    "find_dead_neurons": make_find_dead_neurons,
    "recover_rule": make_recover_rule,
    "identify_neuron_class": make_identify_neuron_class,
    "repair_unit": make_repair_unit,
    "repair_noisy_layer": make_repair_noisy_layer,
    "remap_class": make_remap_class,
    "suppress_class": make_suppress_class,
    "prune_sparsity": make_prune_sparsity,
    "construct_logic": make_construct_logic,
    "merge_networks": make_merge_networks,
    "splice_rule": make_splice_rule,
    "refusal_impossible": make_refusal_impossible,
    "repair_compound": make_repair_compound,
}


def make_task(family: str, seed: int, split: str) -> Task:
    return _MAKERS[family](seed, split)
