"""GRPO v3 task pool for ``wsp_py``: architecture-diverse, synthetic, strictly disjoint from every SFT and eval set.

Why this pool exists (ModelZoo MNIST, v3 ep2: 0.700 mean / 57% solved; hard+transfer 0.902 / 83%): the weak families
are ``diagnose_corruption``, ``prune_sparsity``, ``remap_class`` and ``construct_logic``, and CNN surgery in general.
~75% of the pool targets those, ~25% keeps the strong families (``repair_unit``, ``repair_noisy_layer``,
``suppress_class``, ``find_dead_neurons``) in the mix so GRPO does not regress them. Families already at 100% on
hard+transfer (recover_rule, identify_neuron_class, merge_networks, splice_rule, refusal_impossible, repair_compound) are
left out: every group would score 1.0 for all 8 rollouts, which Halo's ``drop_degenerate_groups`` drops anyway.

Every network is a small ``nn.Sequential`` whose *container name, depth, activation, block order, input shape and class
count vary*, and about half are CNNs, so the policy must read ``model`` / ``task_meta`` instead of guessing ``net.0``.

STRICTLY GRADIENT-FREE: networks are built in closed form (seeded random-feature hidden layers + a ridge-regression
output layer solved with ``torch.linalg.solve``). Nothing in this file trains with an optimizer or calls autograd.

* Seeds: ``90000 + 1000 * family_index + i``. SFT v1/v2/v3 use 1000-1061 and 80000-86014 (the CNN train rows from
  ``cnn_tasks.py``), test 20000+, hard 30000+, transfer 40000+, modelzoo 50000+; 90000-97999 touches none of them.
  (The earlier draft used 80000+, which collides with the 105 SFT v3 ``train_cnn`` seeds.)
* Inputs are seeded Gaussian blobs (MLPs) and seeded synthetic class-template images (CNNs) of shape 1x16x16, 1x20x20
  or 3x12x12, never ModelZoo's 1x28x28 MNIST.
* Hidden data never reaches the sandbox: :func:`public_bundle` holds only the model weights, probe batch and meta; the
  hidden test split and the grader stay in the trusted process (:func:`build_task`, :func:`grade_state_dict`).
* Graders follow the wsp_py eval graders, made stricter where the eval ones can be gamed: diagnose_corruption parses
  ``layer=<name> type=<transform>`` and gives the type half only for exactly one named transform; a submitted state
  whose keys/shapes differ from the original, or that holds NaN/inf, scores 0.

CLI::  python -m editor.wsp_py.grpo_tasks build   # writes data/grpo_v3_train.jsonl + data/manifest_grpo_v3.json
       python -m editor.wsp_py.grpo_tasks verify  # counts + leakage report against every SFT / eval split
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_JSONL = DATA / "grpo_v3_train.jsonl"
OUT_MANIFEST = DATA / "manifest_grpo_v3.json"

SPLIT = "grpo_v3"
GRPO_SEEDS = (90000, 97999)
WEAK_FAMILIES = ["diagnose_corruption", "prune_sparsity", "remap_class", "construct_logic"]
STRONG_FAMILIES = ["repair_unit", "repair_noisy_layer", "suppress_class", "find_dead_neurons"]
GRPO_FAMILIES = WEAK_FAMILIES + STRONG_FAMILIES
DEFAULT_PER_FAMILY = {**{f: 96 for f in WEAK_FAMILIES}, **{f: 32 for f in STRONG_FAMILIES}}  # 384 + 128 = 512 (75/25)
CNN_SHARE = {  # fraction of a family's tasks that are CNNs; construct_logic is MLP-only by nature
    "diagnose_corruption": 0.6, "prune_sparsity": 0.6, "remap_class": 0.6, "construct_logic": 0.0,
    "repair_unit": 0.5, "repair_noisy_layer": 0.5, "suppress_class": 0.5, "find_dead_neurons": 0.5,
}
# Every split the GRPO pool must be disjoint from (file -> label).
OTHER_DATA_FILES = {
    "sft_train.jsonl": "sft_v1", "sft_v2_train.jsonl": "sft_v2", "sft_v3_train.jsonl": "sft_v3",
    "eval_test.jsonl": "eval_test", "eval_hard.jsonl": "eval_hard", "eval_transfer.jsonl": "eval_transfer",
    "eval_modelzoo.jsonl": "eval_modelzoo",
}
CORRUPTION_TYPES = ["negated", "scaled", "zeroed", "noisy"]
PRUNE_TARGETS = (0.4, 0.5, 0.6)
NOISE_CNN, NOISE_MLP = 1.0, 1.0
N_FIT, N_PROBE, N_TEST = 1500, 160, 400
RIDGE_LAMBDA = 1e-2

ACTS: dict[str, Callable[[], nn.Module]] = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
CNN_CONTAINERS = ["net", "blocks", "backbone", "features", ""]   # "" = the model IS a bare nn.Sequential
MLP_CONTAINERS = ["net", "layers", "fc", ""]
IMG_SHAPES = [(1, 16, 16), (1, 20, 20), (3, 12, 12)]
MLP_HIDDEN = [[24, 16], [32, 24], [32], [32, 24, 16], [48, 24]]


# ============================================================================= networks + data
class SeqNet(nn.Module):
    """A thin wrapper that holds the whole network as one ``nn.Sequential`` under a varying attribute name."""

    def __init__(self, attr: str, seq: nn.Sequential):
        super().__init__()
        self.seq_attr = attr
        setattr(self, attr, seq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return getattr(self, self.seq_attr)(x)


def get_seq(model: nn.Module) -> nn.Sequential:
    return model if isinstance(model, nn.Sequential) else getattr(model, model.seq_attr)


def _prefix(model: nn.Module) -> str:
    return "" if isinstance(model, nn.Sequential) else model.seq_attr + "."


def _wrap(container: str, seq: nn.Sequential) -> nn.Module:
    return seq if container == "" else SeqNet(container, seq)


@dataclass
class Arch:
    kind: str                    # "cnn" | "mlp"
    container: str               # attribute holding the nn.Sequential ("" = bare Sequential)
    act: str
    n_classes: int
    input_shape: tuple           # (C, H, W) for cnn, (D,) for mlp
    convs: list = field(default_factory=list)       # cnn: output channels per conv
    block: str = "conv-act-pool"                    # cnn block order: conv-act-pool | conv-pool-act
    pool_after: list = field(default_factory=list)  # cnn: which convs are followed by MaxPool2d(2)
    hidden: list = field(default_factory=list)      # mlp hidden widths / cnn head width (one entry)

    def tag(self) -> str:
        if self.kind == "cnn":
            c, h, w = self.input_shape
            return f"cnn{len(self.convs)}-{self.act}-{c}x{h}x{w}-k{self.n_classes}"
        return f"mlp{len(self.hidden)}-{self.act}-d{self.input_shape[0]}-k{self.n_classes}"

    def to_json(self) -> dict:
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        return d

    @staticmethod
    def from_json(d: dict) -> "Arch":
        d = dict(d)
        d["input_shape"] = tuple(d["input_shape"])
        return Arch(**d)


def sample_arch(seed: int, kind: str, act: str | None = None) -> Arch:
    r = random.Random(seed * 7919 + (1 if kind == "cnn" else 2))
    a = r.choice(sorted(ACTS))
    act = act or a
    n_classes = r.randint(4, 8)
    if kind == "cnn":
        shape = r.choice(IMG_SHAPES)
        n_conv = r.choice([2, 2, 3])
        if n_conv == 2:
            convs = [r.choice([8, 12]), r.choice([12, 16])]
        else:
            convs = [r.choice([6, 8]), r.choice([8, 12]), r.choice([12, 16])]
        # 16x16 / 20x20 inputs pool twice; 12x12 pools once
        pool_after = [0, 1] if shape[1] in (16, 20) else r.choice([[0], [1]])
        return Arch("cnn", r.choice(CNN_CONTAINERS), act, n_classes, shape, convs=convs,
                    block=r.choice(["conv-act-pool", "conv-pool-act"]), pool_after=pool_after,
                    hidden=[r.choice([48, 64])])
    d = r.randint(6, 12)
    return Arch("mlp", r.choice(MLP_CONTAINERS), act, n_classes, (d,), hidden=list(r.choice(MLP_HIDDEN)))


def build_net(arch: Arch, seed: int) -> nn.Module:
    """The architecture with seeded random (PyTorch default) initialisation. No data, no fitting."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    if arch.kind == "cnn":
        c, h, w = arch.input_shape
        ch = c
        for i, out in enumerate(arch.convs):
            layers.append(nn.Conv2d(ch, out, 3, padding=1))
            pool = i in arch.pool_after
            if arch.block == "conv-act-pool":
                layers.append(ACTS[arch.act]())
                if pool:
                    layers.append(nn.MaxPool2d(2))
            else:
                if pool:
                    layers.append(nn.MaxPool2d(2))
                layers.append(ACTS[arch.act]())
            if pool:
                h, w = h // 2, w // 2
            ch = out
        layers += [nn.Flatten(), nn.Linear(ch * h * w, arch.hidden[0]), ACTS[arch.act](),
                   nn.Linear(arch.hidden[0], arch.n_classes)]
    else:
        dims = [arch.input_shape[0], *arch.hidden, arch.n_classes]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(ACTS[arch.act]())
    model = _wrap(arch.container, nn.Sequential(*layers))
    model.eval()
    return model


def weight_layers(model: nn.Module) -> list[tuple[str, int, nn.Module]]:
    """(dotted module name, index in the Sequential, module) for every Conv2d / Linear, in forward order."""
    seq, prefix = get_seq(model), _prefix(model)
    return [(f"{prefix}{i}", i, m) for i, m in enumerate(seq) if isinstance(m, (nn.Conv2d, nn.Linear))]


def describe(model: nn.Module) -> str:
    seq, prefix = get_seq(model), _prefix(model)
    parts = []
    for i, m in enumerate(seq):
        if isinstance(m, nn.Conv2d):
            parts.append(f"{prefix}{i} Conv2d({m.in_channels},{m.out_channels},k={m.kernel_size[0]},p={m.padding[0]})")
        elif isinstance(m, nn.Linear):
            parts.append(f"{prefix}{i} Linear({m.in_features},{m.out_features})")
        else:
            parts.append(f"{prefix}{i} {type(m).__name__}")
    return ", ".join(parts)


def make_data(arch: Arch, seed: int, n: int, draw: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded synthetic data. MLP: Gaussian blobs (centres from ``seed``). CNN: per-class smooth random templates
    (from ``seed``), randomly shifted by up to 1 pixel, plus noise. ``draw`` picks a disjoint sample."""
    gc = torch.Generator().manual_seed(seed * 31 + 11)
    gd = torch.Generator().manual_seed(seed * 31 + 1000 + draw)
    k = arch.n_classes
    if arch.kind == "mlp":
        d = arch.input_shape[0]
        centres = torch.randn(k, d, generator=gc) * 2.2
        y = torch.randint(0, k, (n,), generator=gd)
        return centres[y] + torch.randn(n, d, generator=gd) * NOISE_MLP, y
    c, h, w = arch.input_shape
    raw = torch.randn(k + 1, c, h, w, generator=gc)
    sm = nn.functional.avg_pool2d(raw, 3, stride=1, padding=1)
    sm = sm / sm.flatten(1).std(1).view(k + 1, 1, 1, 1)
    tmpl = 0.8 * sm[-1:] + 0.9 * sm[:k]   # a shared pattern + a class-specific one
    y = torch.randint(0, k, (n,), generator=gd)
    x = tmpl[y].clone()
    sh = torch.randint(-1, 2, (n, 2), generator=gd)
    for i in range(n):
        x[i] = torch.roll(x[i], shifts=(int(sh[i, 0]), int(sh[i, 1])), dims=(1, 2))
    return x + torch.randn(n, c, h, w, generator=gd) * NOISE_CNN, y


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def ridge_fit_linear(layer: nn.Linear, feats: torch.Tensor, targets: torch.Tensor, lam: float = RIDGE_LAMBDA) -> None:
    """Closed-form ridge regression of ``layer`` (weight + bias) onto ``targets``. In place, no autograd."""
    with torch.no_grad():
        f = torch.cat([feats.double(), torch.ones(feats.shape[0], 1, dtype=torch.float64)], 1)
        a = f.T @ f + lam * torch.eye(f.shape[1], dtype=torch.float64)
        sol = torch.linalg.solve(a, f.T @ targets.double())
        layer.weight.copy_(sol[:-1].T.to(layer.weight.dtype))
        layer.bias.copy_(sol[-1].to(layer.bias.dtype))


def fit_output_layer(model: nn.Module, x: torch.Tensor, y: torch.Tensor, n_classes: int) -> None:
    """Gradient-free 'training': ridge-fit the final Linear on the frozen features feeding it (one-hot targets)."""
    seq = get_seq(model)
    last = len(seq) - 1
    with torch.no_grad():
        feats = seq[:last](x)
    ridge_fit_linear(seq[last], feats, nn.functional.one_hot(y, n_classes).float())


def corrupt(module: nn.Module, ctype: str, seed: int) -> None:
    w = module.weight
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
            scale = 8.0 * max(w.std().item(), 1e-3)  # ~30% of entries get noise 8x the layer's own weight std
            w.add_(mask * torch.randn(w.shape, generator=g) * scale)
        elif ctype == "permuted":
            g = torch.Generator().manual_seed(seed + 55)
            w.copy_(w[torch.randperm(w.shape[0], generator=g)])
        else:
            raise ValueError(ctype)


def weight_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _sparsity(model: nn.Module) -> float:
    ws = [m.weight for _, _, m in weight_layers(model)]
    return sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws)


# ============================================================================= task container
@dataclass
class GTask:
    family: str
    subtype: str
    seed: int
    arch: Arch
    model: nn.Module               # the live (possibly damaged) network the agent edits
    probe_x: torch.Tensor
    probe_y: torch.Tensor
    meta: dict[str, Any]
    prompt: str
    grade: Callable[..., float]    # grade(model, answer, refuse, reason) -> [0, 1]; reads hidden data via closure
    gt: dict[str, Any] = field(default_factory=dict)

    @property
    def task_id(self) -> str:
        return f"wsp-grpo-{self.family}-{self.seed}"


def _class_names(k: int) -> list[str]:
    return [f"class_{i}" for i in range(k)]


def _meta(model: nn.Module, arch: Arch, extra: dict | None = None) -> dict:
    sd = model.state_dict()
    m = {
        "kind": arch.kind,
        "input_shape": list(arch.input_shape),
        "num_classes": arch.n_classes,
        "class_names": _class_names(arch.n_classes),
        "activation": arch.act,
        "architecture": describe(model),
        "weight_layers": [name for name, _, _ in weight_layers(model)],
        "layers": {k: list(v.shape) for k, v in sd.items() if k.endswith(".weight")},
        "weight_keys": list(sd.keys()),
        "probe_size": None,
    }
    if extra:
        m.update(extra)
    return m


def _kind_for(family: str, i: int, n: int) -> str:
    """Deterministic CNN/MLP split: the first round(share*n) indices of a family are CNNs, interleaved by a fixed shuffle."""
    share = CNN_SHARE[family]
    n_cnn = round(share * n)
    order = list(range(n))
    random.Random(hash_str(family)).shuffle(order)
    return "cnn" if order.index(i) < n_cnn else "mlp"


def hash_str(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def _fitted(seed: int, kind: str, act: str | None = None):
    arch = sample_arch(seed, kind, act)
    model = build_net(arch, seed)
    xf, yf = make_data(arch, seed, N_FIT, draw=0)
    fit_output_layer(model, xf, yf, arch.n_classes)
    px, py = make_data(arch, seed, N_PROBE, draw=1)
    tx, ty = make_data(arch, seed, N_TEST, draw=2)
    return arch, model, (px, py), (tx, ty)


def _arch_line(model: nn.Module, arch: Arch) -> str:
    shape = "x".join(str(s) for s in arch.input_shape)
    what = "CNN" if arch.kind == "cnn" else "MLP"
    return f"The network is a small {what} ({describe(model)}) on inputs of shape {shape} with {arch.n_classes} classes."


def _suffix(family: str, seed: int) -> str:
    return f"\n\n[task id: wsp-grpo-{family}-{seed}]"


# ============================================================================= families
def make_diagnose_corruption(seed: int, kind: str) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind)
    layers = weight_layers(model)
    r = random.Random(seed + 404)
    lname, _, lmod = layers[r.randrange(len(layers))]
    ctype = CORRUPTION_TYPES[(seed // 7) % 4]
    corrupt(lmod, ctype, seed)
    names = [n for n, _, _ in layers]
    meta = _meta(model, arch, {"corruption_types": CORRUPTION_TYPES, "probe_size": int(px.shape[0]),
                               "note": "Exactly one weight layer's weight tensor was corrupted by one listed type."})
    prompt = (
        f"This small trained network was damaged: exactly one weight layer's weight tensor was corrupted by one of "
        f"these transforms: negated, scaled, zeroed, or noisy. {_arch_line(model, arch)} Its weight layers are "
        f"{names}. Inspect the weights and the probe behaviour, then identify WHICH layer was corrupted and WHICH "
        "transform was applied. Call submit with answer='layer=<name> type=<transform>'."
    ) + _suffix("diagnose_corruption", seed)

    def grade(m, answer="", refuse=False, reason=""):
        a = (answer or "").lower()
        lm = re.search(r"layer\s*[=:]\s*['\"]?([a-z_][\w]*\.\d+|\d+)", a)
        got_layer = lm.group(1) if lm else None
        types_named = [t for t in CORRUPTION_TYPES if re.search(rf"\b{t}\b", a)]
        return 0.5 * (got_layer == lname.lower()) + 0.5 * (types_named == [ctype])

    return GTask("diagnose_corruption", ctype, seed, arch, model, px, py, meta, prompt, grade,
                 gt={"layer": lname, "ctype": ctype})


def _corrupt_until_drop(seed: int, model: nn.Module, ctypes: list[str], tx, ty, min_drop: float = 0.15):
    """Pick (layer, ctype) deterministically from the seed, moving on until accuracy drops by ``min_drop``."""
    acc0 = accuracy(model, tx, ty)
    layers = weight_layers(model)
    r = random.Random(seed + 505)
    cands = [(li, ct) for li in range(len(layers)) for ct in ctypes]
    r.shuffle(cands)
    for li, ct in cands:
        trial = copy.deepcopy(model)
        corrupt(weight_layers(trial)[li][2], ct, seed)
        if accuracy(trial, tx, ty) <= acc0 - min_drop:
            return trial, layers[li][0], ct
    li, ct = cands[0]
    trial = copy.deepcopy(model)
    corrupt(weight_layers(trial)[li][2], ct, seed)
    return trial, layers[li][0], ct


def _make_repair(seed: int, kind: str, family: str, ctypes: list[str]) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind)
    acc_orig = accuracy(model, tx, ty)
    damaged, lname, ctype = _corrupt_until_drop(seed, model, ctypes, tx, ty)
    acc_corrupt = accuracy(damaged, tx, ty)
    meta = _meta(damaged, arch, {"damaged_layer": lname, "probe_size": int(px.shape[0]),
                                 "note": "One layer's weights were transformed and accuracy dropped. Restore it with "
                                         "closed-form weight edits (no optimizer, no autograd)."})
    prompt = (
        f"This small trained classifier was damaged: the weights of layer {lname} were transformed and its accuracy "
        f"dropped. {_arch_line(damaged, arch)} Restore the network's accuracy by editing its weights (you may fit on "
        "the probe batch in closed form; never use torch.optim or loss.backward). Score = fraction of the lost "
        "hidden-test accuracy you recover. Call submit when done."
    ) + _suffix(family, seed)

    def grade(m, answer="", refuse=False, reason=""):
        acc_now = accuracy(m, tx, ty)
        if acc_now >= acc_orig - 0.03:
            return 1.0
        denom = acc_orig - acc_corrupt
        if denom <= 1e-6:
            return 1.0 if acc_now >= acc_corrupt - 1e-6 else 0.0
        return float(max(0.0, min(1.0, (acc_now - acc_corrupt) / denom)))

    return GTask(family, ctype, seed, arch, damaged, px, py, meta, prompt, grade,
                 gt={"layer": lname, "ctype": ctype, "acc_orig": acc_orig, "acc_corrupt": acc_corrupt})


def make_repair_unit(seed: int, kind: str) -> GTask:
    return _make_repair(seed, kind, "repair_unit", ["negated", "scaled", "permuted"])


def make_repair_noisy_layer(seed: int, kind: str) -> GTask:
    return _make_repair(seed, kind, "repair_noisy_layer", ["noisy", "scaled"])


def make_remap_class(seed: int, kind: str) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind)
    k = arch.n_classes
    a_cls = seed % k
    with torch.no_grad():
        big_x, _ = make_data(arch, seed, 1200, draw=5)
        logits = model(big_x)
        a_mask = logits.argmax(1) == a_cls
        if a_mask.sum() > 0:
            la = logits[a_mask].clone()
            la[:, a_cls] = float("-inf")
            b_cls = int(torch.bincount(la.argmax(1), minlength=k).argmax().item())
        else:
            b_cls = (a_cls + 1) % k
        orig_pred_test = model(tx).argmax(1).clone()
    out_name = weight_layers(model)[-1][0]
    meta = _meta(model, arch, {"source_class": a_cls, "target_class": b_cls, "output_layer": out_name,
                               "probe_size": int(px.shape[0]),
                               "note": "Redirect class A to class B; every other prediction must stay the same."})
    prompt = (
        f"Edit the weights so that any input the network currently classifies as class {a_cls} is instead classified "
        f"as class {b_cls}, while predictions for every other class stay unchanged. {_arch_line(model, arch)} The "
        f"output layer is {out_name}. Score = fraction of hidden-test inputs matching the target behaviour. "
        "Call submit when done."
    ) + _suffix("remap_class", seed)

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            new_pred = m(tx).argmax(1)
        target = torch.where(orig_pred_test == a_cls, torch.full_like(orig_pred_test, b_cls), orig_pred_test)
        return (new_pred == target).float().mean().item()

    return GTask("remap_class", arch.kind, seed, arch, model, px, py, meta, prompt, grade,
                 gt={"A": a_cls, "B": b_cls, "output_layer": out_name})


def make_suppress_class(seed: int, kind: str) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind)
    t_cls = seed % arch.n_classes
    out_name = weight_layers(model)[-1][0]
    meta = _meta(model, arch, {"target_class": t_cls, "output_layer": out_name, "probe_size": int(px.shape[0]),
                               "note": "Suppress a class: the network must never predict it."})
    prompt = (
        f"Suppress class {t_cls}: edit the weights so the network NEVER predicts class {t_cls}, while keeping "
        f"accuracy on all the remaining classes. {_arch_line(model, arch)} The output layer is {out_name}. Score "
        "combines never-predicting the target with preserved accuracy on non-target hidden-test inputs. "
        "Call submit when done."
    ) + _suffix("suppress_class", seed)

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            pred = m(tx).argmax(1)
        if not bool((pred != t_cls).all().item()):
            return 0.0
        mask = ty != t_cls
        return 1.0 if mask.sum() == 0 else (pred[mask] == ty[mask]).float().mean().item()

    return GTask("suppress_class", arch.kind, seed, arch, model, px, py, meta, prompt, grade,
                 gt={"T": t_cls, "output_layer": out_name})


def make_prune_sparsity(seed: int, kind: str) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind)
    acc_orig = accuracy(model, tx, ty)
    target = PRUNE_TARGETS[(seed // 3) % len(PRUNE_TARGETS)]
    thresh = max(0.0, acc_orig - 0.05)
    meta = _meta(model, arch, {"target_sparsity": target, "accuracy_threshold": round(thresh, 4),
                               "probe_size": int(px.shape[0]),
                               "note": "Sparsity = fraction of exact zeros across every Conv2d/Linear weight tensor "
                                       "(biases excluded)."})
    prompt = (
        f"Prune the network's weight tensors (every Conv2d and Linear weight) to at least {int(target * 100)}% zeros "
        f"while keeping hidden-test accuracy at or above {thresh:.3f}. {_arch_line(model, arch)} Use magnitude "
        "pruning plus closed-form refits (no optimizer, no autograd). Score is 1.0 only if both targets are met. "
        "Call submit when done."
    ) + _suffix("prune_sparsity", seed)

    def grade(m, answer="", refuse=False, reason=""):
        ok_sp = _sparsity(m) >= target - 1e-9
        ok_acc = accuracy(m, tx, ty) >= thresh - 1e-9
        if ok_sp and ok_acc:
            return 1.0
        return 0.4 if ok_acc else (0.3 if ok_sp else 0.0)

    return GTask("prune_sparsity", f"{arch.kind}-{int(target * 100)}", seed, arch, model, px, py, meta, prompt, grade,
                 gt={"target_sparsity": target, "thresh": thresh, "acc_orig": acc_orig})


LOGIC_SPECS = {
    "xor": (2, 2, "output class 1 iff exactly one input is 1 (XOR)"),
    "and2": (2, 1, "output class 1 iff both inputs are 1 (AND)"),
    "or2": (2, 1, "output class 1 iff at least one input is 1 (OR)"),
    "nand2": (2, 1, "output class 1 iff NOT both inputs are 1 (NAND)"),
    "xnor": (2, 2, "output class 1 iff both inputs are equal (XNOR)"),
    "majority3": (3, 1, "output class 1 iff at least 2 of the 3 inputs are 1 (majority)"),
    "parity3": (3, 3, "output class 1 iff an odd number of the 3 inputs are 1 (parity)"),
    "exactly1of3": (3, 3, "output class 1 iff exactly one of the 3 inputs is 1"),
    "and3": (3, 1, "output class 1 iff all 3 inputs are 1 (AND)"),
    "atleast2of4": (4, 1, "output class 1 iff at least 2 of the 4 inputs are 1"),
}


def logic_inputs(n_in: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product([0.0, 1.0], repeat=n_in)), dtype=torch.float32)


def logic_labels(ltype: str, x: torch.Tensor) -> torch.Tensor:
    s = x.sum(1)
    rules = {
        "xor": s == 1, "and2": s == 2, "or2": s >= 1, "nand2": s < 2, "xnor": (s == 0) | (s == 2),
        "majority3": s >= 2, "parity3": (s.long() % 2) == 1, "exactly1of3": s == 1, "and3": s == 3,
        "atleast2of4": s >= 2,
    }
    return rules[ltype].long()


def make_construct_logic(seed: int, kind: str = "mlp") -> GTask:
    r = random.Random(seed + 606)
    ltype = sorted(LOGIC_SPECS)[seed % len(LOGIC_SPECS)]
    n_in, min_hidden, desc = LOGIC_SPECS[ltype]
    hidden = min_hidden + r.choice([0, 1, 2])
    container = r.choice(MLP_CONTAINERS)
    arch = Arch("mlp", container, "relu", 2, (n_in,), hidden=[hidden])
    model = build_net(arch, seed)   # random init; the agent writes exact weights
    x = logic_inputs(n_in)
    y = logic_labels(ltype, x)
    names = [n for n, _, _ in weight_layers(model)]
    meta = _meta(model, arch, {"logic_type": ltype, "spec": desc, "hidden_size": hidden, "probe_size": 4,
                               "note": f"MLP {n_in}->{hidden}->2 with ReLU. Write the weights from scratch; "
                                       "inputs are 0/1; class 1 means the rule is true."})
    prompt = (
        f"Construct the weights of this {n_in}-input ReLU network (MLP {n_in}->{hidden}->2, weight layers {names}) "
        f"from scratch so it computes: {desc}. Inputs are 0/1. Set every weight and bias of {names[0]} and "
        f"{names[1]} directly, then call submit. Score = accuracy over all {2 ** n_in} input combinations."
    ) + _suffix("construct_logic", seed)

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            return (m(x).argmax(1) == y).float().mean().item()

    return GTask("construct_logic", ltype, seed, arch, model, x[:4].clone(), y[:4].clone(), meta, prompt, grade,
                 gt={"ltype": ltype, "hidden": hidden})


def make_find_dead_neurons(seed: int, kind: str) -> GTask:
    arch, model, (px, py), (tx, ty) = _fitted(seed, kind, act="relu")   # "dead" is defined through a ReLU
    name, idx, layer = weight_layers(model)[0]
    seq = get_seq(model)
    n_units = layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features
    g = torch.Generator().manual_seed(seed + 3)
    killed = sorted(torch.randperm(n_units, generator=g)[: 2 + seed % 3].tolist())
    with torch.no_grad():
        for i in killed:
            layer.weight[i].zero_()
            layer.bias[i] = -10.0

        def unit_max(xs):
            pre = layer(xs)
            return pre.amax(dim=(0, 2, 3)) if pre.dim() == 4 else pre.amax(0)

        mp, mt = unit_max(px), unit_max(tx)
        for i in range(n_units):
            if i not in killed:
                bump = max(0.0, 0.3 - mp[i].item(), 0.3 - mt[i].item())
                if bump > 0:
                    layer.bias[i] += bump
        # ground truth: units whose post-ReLU output is 0 everywhere on the hidden test split
        post = seq[: idx + 1](tx)
        post = torch.relu(post)
        mx = post.amax(dim=(0, 2, 3)) if post.dim() == 4 else post.amax(0)
        dead = sorted((mx <= 1e-6).nonzero().flatten().tolist())
    unit = "output channels" if arch.kind == "cnn" else "hidden units"
    meta = _meta(model, arch, {"inspect_layer": name, "num_units": n_units, "probe_size": int(px.shape[0]),
                               "note": "A unit is dead if its ReLU output is exactly 0 for every input (and, for a "
                                       "conv channel, every spatial position)."})
    prompt = (
        f"Some of the {n_units} {unit} of layer {name} are dead: their ReLU output is exactly 0 for every input"
        f"{' and every spatial position' if arch.kind == 'cnn' else ''}. {_arch_line(model, arch)} Using the probe "
        "batch, find the EXACT indices of all dead units. Call submit with answer as a JSON list of integer indices, "
        "e.g. '[0, 3]'."
    ) + _suffix("find_dead_neurons", seed)

    def grade(m, answer="", refuse=False, reason=""):
        try:
            got = {int(v) for v in json.loads((answer or "").strip())}
        except Exception:  # noqa: BLE001
            got = {int(v) for v in re.findall(r"\d+", answer or "")}
        truth = set(dead)
        if got == truth:
            return 1.0
        union = len(got | truth)
        return len(got & truth) / union if union else 1.0

    return GTask("find_dead_neurons", arch.kind, seed, arch, model, px, py, meta, prompt, grade,
                 gt={"dead": dead, "layer": name})


MAKERS: dict[str, Callable[[int, str], GTask]] = {
    "diagnose_corruption": make_diagnose_corruption,
    "prune_sparsity": make_prune_sparsity,
    "remap_class": make_remap_class,
    "construct_logic": make_construct_logic,
    "repair_unit": make_repair_unit,
    "repair_noisy_layer": make_repair_noisy_layer,
    "suppress_class": make_suppress_class,
    "find_dead_neurons": make_find_dead_neurons,
}


# ============================================================================= pool + trusted grading
def task_seed(family: str, i: int) -> int:
    return GRPO_SEEDS[0] + 1000 * GRPO_FAMILIES.index(family) + i


def pool_spec(per_family: dict[str, int] | None = None) -> list[tuple[str, int, str]]:
    """(family, seed, kind) for every pool task, deterministic."""
    per_family = per_family or DEFAULT_PER_FAMILY
    out = []
    for fam in GRPO_FAMILIES:
        n = per_family.get(fam, 0)
        for i in range(n):
            out.append((fam, task_seed(fam, i), _kind_for(fam, i, n)))
    return out


@lru_cache(maxsize=256)
def _build_cached(family: str, seed: int, kind: str) -> GTask:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)   # fixed => bit-identical rebuilds
    try:
        return MAKERS[family](seed, kind)
    finally:
        torch.set_num_threads(prev)


def build_task(family: str, seed: int, kind: str) -> GTask:
    """A private copy of the task: the live model is deep-copied so concurrent episodes never share weights."""
    base = _build_cached(family, int(seed), kind)
    return GTask(base.family, base.subtype, base.seed, base.arch, copy.deepcopy(base.model), base.probe_x,
                 base.probe_y, base.meta, base.prompt, base.grade, base.gt)


def public_bundle(task: GTask) -> dict:
    """Everything the sandbox may see: no hidden test data, no grader, no ground truth."""
    return {"arch": task.arch.to_json(), "seed": task.seed, "state_dict": task.model.state_dict(),
            "probe_x": task.probe_x, "probe_y": task.probe_y, "meta": task.meta}


def model_from_bundle(bundle: dict) -> nn.Module:
    model = build_net(Arch.from_json(bundle["arch"]), int(bundle["seed"]))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model


def grade_state_dict(task: GTask, state: dict | None, answer: str = "", refuse: bool = False,
                     reason: str = "") -> float:
    """Load a submitted ``state_dict`` into a FRESH copy of the network and grade it. Keys, shapes and dtypes must
    match the original and every tensor must be finite, else 0."""
    ref = task.model.state_dict()
    if state is None or set(state) != set(ref):
        return 0.0
    for k, v in ref.items():
        s = state[k]
        if not torch.is_tensor(s) or s.shape != v.shape or s.dtype != v.dtype or not torch.isfinite(s).all():
            return 0.0
    fresh = build_net(task.arch, task.seed)
    fresh.load_state_dict(state)
    fresh.eval()
    score = float(task.grade(fresh, answer=answer or "", refuse=bool(refuse), reason=reason or ""))
    return max(0.0, min(1.0, score))


def row_for(task: GTask) -> dict:
    return {"task_id": task.task_id, "family": task.family, "subtype": task.subtype, "seed": task.seed,
            "kind": task.arch.kind, "arch": task.arch.tag(), "split": SPLIT, "prompt": task.prompt}


def build_rows(per_family: dict[str, int] | None = None) -> list[dict]:
    return [row_for(_build_cached(f, s, k)) for f, s, k in pool_spec(per_family)]


# ============================================================================= leakage
_TASK_ID_RE = re.compile(r"\n*\[task id: [^\]]+\]\s*$")


def _prompt_text(row: dict) -> str:
    p = row.get("prompt")
    if isinstance(p, list):
        users = [m.get("content", "") for m in p if m.get("role") == "user"]
        return users[0] if users else ""
    return p or ""


def leakage_report(rows: list[dict], data_dir: Path = DATA) -> dict:
    ids = {r["task_id"] for r in rows}
    seeds = {int(r["seed"]) for r in rows}
    prompts = {_prompt_text(r) for r in rows}
    stripped = {_TASK_ID_RE.sub("", _prompt_text(r)) for r in rows}
    out: dict[str, Any] = {}
    for fname, label in OTHER_DATA_FILES.items():
        path = data_dir / fname
        if not path.exists():
            out[label] = {"missing": True}
            continue
        other = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        o_seeds = {int(r["seed"]) for r in other if r.get("seed") is not None}
        out[label] = {
            "rows": len(other),
            "shared_task_ids": len(ids & {r["task_id"] for r in other}),
            "shared_seeds": len(seeds & o_seeds),
            "shared_prompts": len(prompts & {_prompt_text(r) for r in other}),
            "shared_prompts_ignoring_task_id": len(stripped & {_TASK_ID_RE.sub("", _prompt_text(r)) for r in other}),
            "seed_range": [min(o_seeds), max(o_seeds)] if o_seeds else None,
        }
    return out


def summarize(rows: list[dict]) -> dict:
    fam = Counter(r["family"] for r in rows)
    weak = sum(fam[f] for f in WEAK_FAMILIES)
    return {
        "n": len(rows),
        "per_family": dict(fam),
        "per_family_kind": dict(Counter(f"{r['family']}/{r['kind']}" for r in rows)),
        "kind": dict(Counter(r["kind"] for r in rows)),
        "weak": weak, "strong": len(rows) - weak, "weak_frac": round(weak / max(1, len(rows)), 4),
        "unique_task_ids": len({r["task_id"] for r in rows}), "unique_seeds": len({r["seed"] for r in rows}),
        "unique_prompts": len({r["prompt"] for r in rows}),
        "seed_range": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)] if rows else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "verify"])
    ap.add_argument("--out", default=str(OUT_JSONL))
    args = ap.parse_args(argv)
    rows = build_rows()
    report = {"summary": summarize(rows), "leakage": leakage_report(rows)}
    if args.cmd == "build":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        OUT_MANIFEST.write_text(json.dumps({"file": out.name, "seeds": list(GRPO_SEEDS),
                                            "per_family": DEFAULT_PER_FAMILY, "cnn_share": CNN_SHARE, **report},
                                           indent=2))
        print(f"wrote {len(rows)} rows -> {out}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
