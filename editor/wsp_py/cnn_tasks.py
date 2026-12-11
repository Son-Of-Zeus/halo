"""Synthetic CNN training tasks for SFT v2 (gradient-free traces).

Seed range 80000-89999 — disjoint from train (1000-9999), test (20000+), hard (30000+),
transfer (40000+), and modelzoo (50000+). Architectures are small nn.Sequential CNNs
(Conv2d + act + MaxPool + Flatten + Linear head) on synthetic image blobs, so the model
learns to inspect named_modules() and handle 4D activations without seeing eval_transfer
or ModelZoo nets.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Callable

import torch
import torch.nn as nn

from . import networks as N
from .tasks import Task

CNN_TRAIN_SEEDS = (80000, 89999)

CNN_TRAIN_FAMILIES = [
    "repair_unit",
    "repair_noisy_layer",
    "prune_sparsity",
    "remap_class",
    "suppress_class",
    "find_dead_neurons",
    "diagnose_corruption",
]


class TinyTrainCNN(nn.Module):
    """Small trainable CNN held as ``model.net`` (nn.Sequential). Variable width/act/pools."""

    def __init__(self, n_classes: int = 4, width: int = 6, img: int = 12, act: str = "relu", seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        act_cls = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}[act]
        # 12x12 -> conv -> 12 -> pool 6 -> conv -> 6 -> pool 3 -> flat -> linear
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),   # 0
            act_cls(),                           # 1
            nn.MaxPool2d(2),                     # 2  12->6
            nn.Conv2d(width, width * 2, 3, padding=1),  # 3
            act_cls(),                           # 4
            nn.MaxPool2d(2),                     # 5  6->3
            nn.Flatten(),                        # 6
            nn.Linear(width * 2 * 3 * 3, n_classes),  # 7
        )
        self.img = img
        self.out_dim = n_classes
        self.act_name = act

    def forward(self, x):
        return self.net(x)


def _make_images(seed: int, n_classes: int, n: int, img: int = 12):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, n_classes, (n,), generator=g)
    x = torch.randn(n, 1, img, img, generator=g) * 0.25
    for c in range(n_classes):
        r = (c * 3) % (img - 3)
        col = (c * 5) % (img - 3)
        x[y == c, 0, r : r + 3, col : col + 3] += 2.5
    return x, y


def _train_cnn(seed: int, n_classes: int = 4, width: int = 6, act: str = "relu") -> TinyTrainCNN:
    xtr, ytr = _make_images(seed, n_classes, 512)
    model = TinyTrainCNN(n_classes=n_classes, width=width, act=act, seed=seed)
    # Host-side training is allowed for TASK CONSTRUCTION only (not in solver traces).
    with torch.enable_grad():
        N.train(model, xtr, ytr, steps=200, lr=0.02, seed=seed)
    model.eval()
    return model


def _meta(model, extra=None):
    sd = model.state_dict()
    m = {
        "input_shape": [1, 12, 12],
        "num_classes": model.out_dim,
        "class_names": [f"class_{i}" for i in range(model.out_dim)],
        "layers": {k: list(v.shape) for k, v in sd.items() if k.endswith(".weight")},
        "weight_keys": list(sd.keys()),
        "conv_layers": ["net.0", "net.3"],
        "linear_layer": "net.7",
        "architecture": "TinyTrainCNN: Conv-Act-Pool x2 + Flatten + Linear on synthetic 12x12 images",
        "note": "A small nn.Sequential CNN. Discover layers via named_modules(); do not hardcode MLP names.",
    }
    if extra:
        m.update(extra)
    return m


def _corrupt(model, key: str, ctype: str, seed: int):
    w = dict(model.named_parameters())[key]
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
            w.copy_(w[torch.randperm(w.shape[0], generator=g)])
        else:
            raise ValueError(ctype)


def _probe_test(seed: int, n_classes: int):
    px, py = _make_images(seed + 1, n_classes, 160)
    tx, ty = _make_images(seed + 2, n_classes, 400)
    return (px, py), (tx, ty)


def _arch_for(seed: int):
    width = [4, 6, 8][seed % 3]
    act = ["relu", "tanh", "gelu"][seed % 3]
    n_classes = 4 + (seed % 2)
    return width, act, n_classes


def _make_repair(seed: int, family: str, ctypes: list[str]) -> Task:
    width, act, nc = _arch_for(seed)
    model = _train_cnn(seed, n_classes=nc, width=width, act=act)
    (px, py), (tx, ty) = _probe_test(seed, nc)
    acc_orig = N.accuracy(model, tx, ty)
    ctype = ctypes[seed % len(ctypes)]
    # corrupt the linear head (same idea as transfer) so a probe ridge fit recovers
    _corrupt(model, "net.7.weight", ctype, seed)
    acc_corrupt = N.accuracy(model, tx, ty)
    meta = _meta(model, {"probe_size": int(px.shape[0]), "damaged_layer": "net.7"})
    prompt = (
        "This is a small convolutional network (nn.Sequential under model.net) trained on synthetic "
        "images; one of its layers was damaged so accuracy dropped. Restore the network's accuracy by "
        "editing its weights with closed-form / gradient-free weight-space math (you may use the probe "
        "batch; never use torch.optim or loss.backward). Score = fraction of lost hidden-test accuracy "
        "recovered. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        acc_now = N.accuracy(m, tx, ty)
        if acc_now >= acc_orig - 0.03:
            return 1.0
        denom = acc_orig - acc_corrupt
        if denom <= 1e-6:
            return 1.0 if acc_now >= acc_corrupt - 1e-6 else 0.0
        return float(max(0.0, min(1.0, (acc_now - acc_corrupt) / denom)))

    return Task(family, ctype, seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"ctype": ctype, "layer": 7, "acc_orig": acc_orig, "acc_corrupt": acc_corrupt})


def _make_prune(seed: int) -> Task:
    width, act, nc = _arch_for(seed)
    model = _train_cnn(seed, n_classes=nc, width=width, act=act)
    (px, py), (tx, ty) = _probe_test(seed, nc)
    acc_orig = N.accuracy(model, tx, ty)
    target = [0.4, 0.5][seed % 2]
    thresh = max(0.0, acc_orig - 0.08)
    wkeys = ["net.0.weight", "net.3.weight", "net.7.weight"]
    meta = _meta(model, {"target_sparsity": target, "accuracy_threshold": round(thresh, 4)})
    prompt = (
        "This is a small convolutional network (nn.Sequential). Prune its conv/linear weight tensors "
        f"(net.0, net.3, net.7) to at least {int(target*100)}% zeros while keeping hidden-test accuracy "
        f"at or above {thresh:.3f}. Use magnitude pruning, then re-fit the surviving weights layer by "
        "layer with closed-form ridge (no torch.optim / .backward). Score is 1.0 only if both targets are met. "
        "Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        sd = m.state_dict()
        zeros = sum(int((sd[k] == 0).sum().item()) for k in wkeys)
        total = sum(sd[k].numel() for k in wkeys)
        sparsity = zeros / total
        acc = N.accuracy(m, tx, ty)
        ok_sp = sparsity >= target - 1e-9
        ok_acc = acc >= thresh - 1e-9
        if ok_sp and ok_acc:
            return 1.0
        if ok_acc:
            return 0.4
        if ok_sp:
            return 0.3
        return 0.0

    return Task("prune_sparsity", "cnn", seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"target_sparsity": target, "thresh": thresh, "weight_names": wkeys})


def _make_suppress(seed: int) -> Task:
    width, act, nc = _arch_for(seed)
    model = _train_cnn(seed, n_classes=nc, width=width, act=act)
    (px, py), (tx, ty) = _probe_test(seed, nc)
    T = seed % nc
    meta = _meta(model, {"target_class": T, "output_layer": "net.7"})
    prompt = (
        f"This is a small convolutional network (nn.Sequential). Suppress class {T}: edit the output "
        f"layer (net.7) so the network NEVER predicts class {T}, while preserving accuracy on the "
        "remaining classes. Prefer a direct row/bias edit (no training loop). Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            pred = m(tx).argmax(1)
        never_t = (pred != T).all().item()
        mask = ty != T
        acc_non = (pred[mask] == ty[mask]).float().mean().item() if mask.sum() else 1.0
        return acc_non if never_t else 0.0

    return Task("suppress_class", "cnn", seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"T": T})


def _make_remap(seed: int) -> Task:
    width, act, nc = _arch_for(seed)
    model = _train_cnn(seed, n_classes=nc, width=width, act=act)
    (px, py), (tx, ty) = _probe_test(seed, nc)
    A = seed % nc
    with torch.no_grad():
        logits = model(tx)
        a_mask = logits.argmax(1) == A
        if a_mask.sum() > 0:
            la = logits[a_mask].clone()
            la[:, A] = float("-inf")
            B = int(torch.bincount(la.argmax(1), minlength=nc).argmax().item())
        else:
            B = (A + 1) % nc
        orig_pred = model(tx).argmax(1).clone()
    meta = _meta(model, {"source_class": A, "target_class": B, "output_layer": "net.7"})
    prompt = (
        f"This is a small convolutional network (nn.Sequential). Edit the weights so any input currently "
        f"classified as class {A} is instead classified as class {B}, while predictions for every other "
        "class stay unchanged. Relabel the probe and ridge-fit the last Linear (no autograd). "
        "Score = fraction of hidden-test inputs matching the target. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            new_pred = m(tx).argmax(1)
        target = torch.where(orig_pred == A, torch.full_like(orig_pred, B), orig_pred)
        return (new_pred == target).float().mean().item()

    return Task("remap_class", "cnn", seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"A": A, "B": B})


def _make_diagnose(seed: int) -> Task:
    width, act, nc = _arch_for(seed)
    model = _train_cnn(seed, n_classes=nc, width=width, act=act)
    (px, py), (tx, ty) = _probe_test(seed, nc)
    lin_names = ["net.0", "net.3", "net.7"]
    lname = lin_names[seed % 3]
    ctype = ["negated", "scaled", "zeroed", "noisy"][seed % 4]
    if lname == "net.7" and ctype == "scaled":
        ctype = "negated"  # x5 on logits never changes argmax
    _corrupt(model, lname + ".weight", ctype, seed)
    meta = _meta(model, {"corruption_types": ["negated", "scaled", "zeroed", "noisy"]})
    prompt = (
        "This is a small convolutional network (nn.Sequential); exactly one weight tensor among "
        "net.0, net.3, net.7 was corrupted by one of: negated, scaled, zeroed, noisy. Inspect the "
        "weights/behaviour and identify which layer and which transform. Call submit with "
        "answer='layer=<name> type=<transform>'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        a = answer.lower()
        return 0.5 * (lname.lower() in a) + 0.5 * (ctype in a)

    return Task("diagnose_corruption", ctype, seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"layer": lname, "ctype": ctype, "lin_names": lin_names})


def _make_dead(seed: int) -> Task:
    width, act, nc = _arch_for(seed)
    # Force relu so "dead = max==0" is well-defined (tanh never stays at 0 after bias tricks as cleanly)
    model = _train_cnn(seed, n_classes=nc, width=width, act="relu")
    (px, py), (tx, ty) = _probe_test(seed, nc)
    conv = model.net[0]
    C = conv.weight.shape[0]
    g = torch.Generator().manual_seed(seed + 3)
    k = 1 + (seed % 2)
    killed = sorted(torch.randperm(C, generator=g)[:k].tolist())
    with torch.no_grad():
        for c in killed:
            conv.weight[c].zero_()
            conv.bias[c] = -10.0

    def dead_channels(x):
        with torch.no_grad():
            a = model.net[:2](x)  # conv + relu
            mx = a.amax(dim=(0, 2, 3))
        return sorted((mx <= 1e-6).nonzero().flatten().tolist())

    dead_t = dead_channels(tx)
    meta = _meta(model, {
        "inspect_layer": "net.0 (first conv, after net.1 ReLU)",
        "inspect_conv": 0,
        "inspect_act": 1,
        "num_channels": C,
        "note": "A dead channel's post-ReLU activation is 0 for every pixel of every input.",
    })
    prompt = (
        f"This is a small convolutional network (nn.Sequential). Some of the {C} output channels of "
        "the first conv block (after the net.1 ReLU) are dead: their activation is 0 for every input. "
        "Using the probe batch, find the EXACT dead channel indices. Call submit with answer as a "
        "JSON list, e.g. '[0, 3]'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        try:
            got = set(int(x) for x in json.loads(answer.strip()))
        except Exception:
            got = set(int(x) for x in re.findall(r"\d+", answer))
        truth = set(dead_t)
        if got == truth:
            return 1.0
        union = len(got | truth)
        return len(got & truth) / union if union else 1.0

    return Task("find_dead_neurons", "cnn", seed, "train_cnn", model, px, py, meta, prompt, grade,
                gt={"dead": dead_t, "killed": killed})


_MAKERS: dict[str, Callable[[int], Task]] = {
    "repair_unit": lambda s: _make_repair(s, "repair_unit", ["negated", "zeroed", "noisy"]),
    "repair_noisy_layer": lambda s: _make_repair(s, "repair_noisy_layer", ["noisy", "zeroed"]),
    "prune_sparsity": _make_prune,
    "suppress_class": _make_suppress,
    "remap_class": _make_remap,
    "diagnose_corruption": _make_diagnose,
    "find_dead_neurons": _make_dead,
}


def make_cnn_train_task(family: str, seed: int) -> Task:
    if family not in _MAKERS:
        raise ValueError(family)
    if not (CNN_TRAIN_SEEDS[0] <= seed <= CNN_TRAIN_SEEDS[1]):
        raise ValueError(f"seed {seed} outside CNN train range {CNN_TRAIN_SEEDS}")
    return _MAKERS[family](seed)


def cnn_task_seed(family: str, i: int) -> int:
    return CNN_TRAIN_SEEDS[0] + 1000 * CNN_TRAIN_FAMILIES.index(family) + i
