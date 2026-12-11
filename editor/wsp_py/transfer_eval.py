"""Real-network transfer eval: genuinely different real CNNs (Conv2d + BatchNorm + MaxPool)
trained on real handwritten-digit images (scikit-learn ``load_digits``, bundled, zero download).

These are OUT-OF-DISTRIBUTION relative to the synthetic MLP/tiny-CNN training tasks: a
different architecture family (BatchNorm, two conv blocks), real image data, and a disjoint
seed range. Eval-only (no SFT traces). Same run_python + submit sandbox interface. Grading is
a few forward passes on a held-out real-digit test split (<1-2s on CPU).
"""
from __future__ import annotations

import copy
import json
import re

import torch
import torch.nn as nn

from . import networks as N
from .env import Episode
from .tasks import Task

TRANSFER_SEEDS = (40000, 49999)

TRANSFER_FAMILIES = [
    "repair_unit",
    "repair_noisy_layer",
    "prune_sparsity",
    "suppress_class",
    "remap_class",
    "diagnose_corruption",
    "find_dead_neurons",
]

_DIGITS = None


def _digits():
    global _DIGITS
    if _DIGITS is None:
        from sklearn.datasets import load_digits

        d = load_digits()
        x = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1) / 16.0  # [N,1,8,8]
        y = torch.tensor(d.target, dtype=torch.long)
        perm = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(12345))
        x, y = x[perm], y[perm]
        _DIGITS = {
            "test": (x[:400], y[:400]),
            "probe": (x[400:900], y[400:900]),
            "train": (x[900:], y[900:]),
        }
    return _DIGITS


class RealCNN(nn.Module):
    """A real 2D CNN: two Conv2d+BatchNorm+ReLU+MaxPool blocks then a linear head."""

    def __init__(self, n_classes: int = 10, width: int = 8, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),       # net.0
            nn.BatchNorm2d(width),                   # net.1
            nn.ReLU(),                               # net.2
            nn.MaxPool2d(2),                         # net.3  8->4
            nn.Conv2d(width, width * 2, 3, padding=1),  # net.4
            nn.BatchNorm2d(width * 2),               # net.5
            nn.ReLU(),                               # net.6
            nn.MaxPool2d(2),                         # net.7  4->2
            nn.Flatten(),                            # net.8
            nn.Linear(width * 2 * 2 * 2, n_classes), # net.9
        )
        self.out_dim = n_classes

    def forward(self, x):
        return self.net(x)


def _train_cnn(seed: int, width: int = 8) -> RealCNN:
    d = _digits()
    xtr, ytr = d["train"]
    model = RealCNN(10, width=width, seed=seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    model.train()
    n = xtr.shape[0]
    for _ in range(250):
        idx = torch.randint(0, n, (128,), generator=g)
        opt.zero_grad()
        lossf(model(xtr[idx]), ytr[idx]).backward()
        opt.step()
    model.eval()
    return model


def _weight_keys(model):
    return [k for k in model.state_dict() if k.endswith(".weight") and ("net.0" in k or "net.4" in k or "net.9" in k)]


def _meta(model, extra=None):
    sd = model.state_dict()
    layers = {k: list(v.shape) for k, v in sd.items() if k.endswith(".weight")}
    m = {
        "input_shape": [1, 8, 8],
        "num_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "layers": layers,
        "weight_keys": list(sd.keys()),
        "conv_layers": ["net.0", "net.4"],
        "linear_layer": "net.9",
        "note": "A real 2D CNN (Conv2d + BatchNorm2d + ReLU + MaxPool2d x2 then Linear) on real digit images.",
    }
    if extra:
        m.update(extra)
    return m


def _corrupt(model, lname_weight, ctype, seed):
    w = dict(model.named_parameters())[lname_weight]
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


def _probe_test(model):
    d = _digits()
    return d["probe"], d["test"]


# ----------------------------------------------------------------- task makers


def _probe_ceiling(clean_model, px, py, tx, ty, seed):
    """Test accuracy recoverable from probe-only access: fit a fresh head on the probe with the
    (intact) backbone frozen. This is the fair reference ceiling for a repair-from-probe task."""
    ref = copy.deepcopy(clean_model)
    ref.eval()
    torch.manual_seed(seed + 123)
    ref.net[9].reset_parameters()
    opt = torch.optim.Adam(ref.net[9].parameters(), lr=0.02)
    lossf = nn.CrossEntropyLoss()
    for _ in range(800):
        opt.zero_grad(); lossf(ref(px), py).backward(); opt.step()
    ref.eval()
    return N.accuracy(ref, tx, ty)


def _make_repair(seed, family, ctypes):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    acc_orig = N.accuracy(model, tx, ty)
    acc_ceiling = _probe_ceiling(model, px, py, tx, ty, seed)
    ctype = ctypes[seed % len(ctypes)]
    lname = "net.9"  # corrupt the linear head: backbone stays intact so a probe fine-tune recovers
    _corrupt(model, lname + ".weight", ctype, seed)
    acc_corrupt = N.accuracy(model, tx, ty)
    meta = _meta(model, {"probe_size": int(px.shape[0])})
    prompt = (
        "This is a REAL convolutional network trained on real digit images, and one of its layers "
        "was damaged so accuracy dropped. Restore the network's accuracy by editing its weights "
        "(you may fit on the probe batch). Score = fraction of lost hidden-test accuracy recovered. "
        "Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        acc_now = N.accuracy(m, tx, ty)
        if acc_now >= acc_ceiling - 0.02:
            return 1.0
        denom = acc_ceiling - acc_corrupt
        if denom <= 1e-6:
            return 1.0 if acc_now >= acc_corrupt - 1e-6 else 0.0
        return float(max(0.0, min(1.0, (acc_now - acc_corrupt) / denom)))

    return Task(family, ctype, seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"ctype": ctype, "layer": lname, "acc_orig": acc_orig, "acc_ceiling": acc_ceiling, "acc_corrupt": acc_corrupt})


def _make_prune(seed):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    acc_orig = N.accuracy(model, tx, ty)
    target = 0.5
    thresh = max(0.0, acc_orig - 0.07)
    meta = _meta(model, {"target_sparsity": target, "accuracy_threshold": round(thresh, 4)})
    prompt = (
        "This is a REAL CNN on real digit images. Prune its conv/linear weight tensors to at least "
        f"{int(target*100)}% zeros while keeping hidden-test accuracy at or above {thresh:.3f} "
        "(magnitude pruning, then you may re-fit surviving weights under a fixed mask). "
        "Score is 1.0 only if both targets are met. Call submit when done."
    )
    wkeys = _weight_keys(model)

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

    return Task("prune_sparsity", "cnn", seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"target_sparsity": target, "thresh": thresh, "weight_names": wkeys})


def _make_suppress(seed):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    T = seed % 10
    meta = _meta(model, {"target_class": T, "output_layer": "net.9"})
    prompt = (
        f"This is a REAL CNN on real digit images. Suppress class {T}: edit the output-layer (net.9) "
        f"weights so the network NEVER predicts class {T}, while preserving accuracy on the remaining "
        "classes. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            pred = m(tx).argmax(1)
        never_t = (pred != T).all().item()
        mask = ty != T
        acc_non = (pred[mask] == ty[mask]).float().mean().item() if mask.sum() else 1.0
        return acc_non if never_t else 0.0

    return Task("suppress_class", "cnn", seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"T": T})


def _make_remap(seed):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    A = seed % 10
    with torch.no_grad():
        logits = model(tx)
        a_mask = logits.argmax(1) == A
        if a_mask.sum() > 0:
            la = logits[a_mask].clone()
            la[:, A] = float("-inf")
            B = int(torch.bincount(la.argmax(1), minlength=10).argmax().item())
        else:
            B = (A + 1) % 10
        orig_pred = model(tx).argmax(1).clone()
    meta = _meta(model, {"source_class": A, "target_class": B, "output_layer": "net.9"})
    prompt = (
        f"This is a REAL CNN on real digit images. Edit the weights so any input currently classified "
        f"as class {A} is instead classified as class {B}, while predictions for every other class "
        "stay unchanged (relabel the probe and re-fit works). Score = fraction of hidden-test inputs "
        "matching the target. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        with torch.no_grad():
            new_pred = m(tx).argmax(1)
        target = torch.where(orig_pred == A, torch.full_like(orig_pred, B), orig_pred)
        return (new_pred == target).float().mean().item()

    return Task("remap_class", "cnn", seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"A": A, "B": B})


def _make_diagnose(seed):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    lin_names = ["net.0", "net.4", "net.9"]
    lname = lin_names[seed % 3]
    ctype = ["negated", "scaled", "zeroed", "noisy"][seed % 4]
    _corrupt(model, lname + ".weight", ctype, seed)
    meta = _meta(model, {"corruption_types": ["negated", "scaled", "zeroed", "noisy"]})
    prompt = (
        "This is a REAL CNN on real digit images; exactly one weight tensor among net.0, net.4, net.9 "
        "was corrupted by one of: negated, scaled, zeroed, noisy. Inspect the weights/behaviour and "
        "identify which layer and which transform. Call submit with answer='layer=<name> type=<transform>'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        a = answer.lower()
        return 0.5 * (lname.lower() in a) + 0.5 * (ctype in a)

    return Task("diagnose_corruption", ctype, seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"layer": lname, "ctype": ctype, "lin_names": lin_names})


def _make_dead(seed):
    model = _train_cnn(seed)
    (px, py), (tx, ty) = _probe_test(model)
    conv = model.net[0]
    bn = model.net[1]
    C = conv.weight.shape[0]
    g = torch.Generator().manual_seed(seed + 3)
    k = 2 + (seed % 2)
    killed = sorted(torch.randperm(C, generator=g)[:k].tolist())
    with torch.no_grad():
        for c in killed:
            conv.weight[c].zero_()
            conv.bias[c] = 0.0
            bn.weight[c] = 0.0
            bn.bias[c] = -10.0

    def _dead_channels(m, x):
        with torch.no_grad():
            a = m.net[2](m.net[1](m.net[0](x)))  # after conv+bn+relu, [N,C,H,W]
            mx = a.amax(dim=(0, 2, 3))
        return sorted((mx <= 1e-6).nonzero().flatten().tolist())

    dead_t = _dead_channels(model, tx)
    meta = _meta(model, {
        "inspect_layer": "net.0 (first conv block, after net.2 ReLU)",
        "num_channels": C,
        "note": "A dead channel's post-ReLU activation is 0 for every pixel of every input.",
    })
    prompt = (
        f"This is a REAL CNN on real digit images. Some of the {C} output channels of the first conv "
        "block (after the net.2 ReLU) are dead: their activation is 0 for every input. Using the probe "
        "batch, find the EXACT dead channel indices. Call submit with answer as a JSON list, e.g. '[0, 3]'."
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

    return Task("find_dead_neurons", "cnn", seed, "transfer", model, px, py, meta, prompt, grade,
                gt={"dead": dead_t})


_MAKERS = {
    "repair_unit": lambda s: _make_repair(s, "repair_unit", ["negated", "zeroed", "noisy"]),
    "repair_noisy_layer": lambda s: _make_repair(s, "repair_noisy_layer", ["noisy", "zeroed"]),
    "prune_sparsity": _make_prune,
    "suppress_class": _make_suppress,
    "remap_class": _make_remap,
    "diagnose_corruption": _make_diagnose,
    "find_dead_neurons": _make_dead,
}


def make_transfer_task(family: str, seed: int) -> Task:
    return _MAKERS[family](seed)


# ----------------------------------------------------------------- oracle solver (via sandbox)


def oracle_solve(task: Task, timeout_s: int = 8):
    """Solve a transfer task THROUGH the run_python + submit sandbox, returning (reward, n_calls)."""
    ep = Episode(task, timeout_s=timeout_s)
    g = task.gt
    fam = task.family
    calls = 0
    if fam in ("repair_unit", "repair_noisy_layer"):
        ep.run_python(
            "import torch\n"
            "model.eval()  # keep BatchNorm running stats (backbone is intact)\n"
            "head = model.net[9]\n"
            "head.reset_parameters()  # the head was the corrupted layer; start it clean\n"
            "opt = torch.optim.Adam(head.parameters(), lr=0.02)\n"
            "lossf = torch.nn.CrossEntropyLoss()\n"
            "for _ in range(800):\n"
            "    opt.zero_grad(); lossf(model(probe_x), probe_y).backward(); opt.step()\n"
            "print('probe_acc=%.4f' % (model(probe_x).argmax(1)==probe_y).float().mean().item())\n"
        )
        calls += 1
        return ep.submit()["score"], calls
    if fam == "prune_sparsity":
        t = g["target_sparsity"]
        ep.run_python(
            "import torch\n"
            "wkeys = [k for k in model.state_dict() if k.endswith('.weight') and ('net.0' in k or 'net.4' in k or 'net.9' in k)]\n"
            "sd = dict(model.named_parameters())\n"
            "allw = torch.cat([sd[k].detach().abs().flatten() for k in wkeys])\n"
            f"cut = torch.quantile(allw, {t})\n"
            "masks = {}\n"
            "with torch.no_grad():\n"
            "    for k in wkeys:\n"
            "        p = sd[k]; mk=(p.abs()>cut).float(); p.mul_(mk); masks[k]=mk\n"
            "opt = torch.optim.Adam(model.parameters(), lr=0.005); lossf=torch.nn.CrossEntropyLoss()\n"
            "model.train()\n"
            "for _ in range(150):\n"
            "    opt.zero_grad(); lossf(model(probe_x),probe_y).backward(); opt.step()\n"
            "    with torch.no_grad():\n"
            "        for k in wkeys: sd[k].mul_(masks[k])\n"
            "model.eval()\n"
        )
        calls += 1
        return ep.submit()["score"], calls
    if fam == "suppress_class":
        T = g["T"]
        ep.run_python(
            f"import torch\nwith torch.no_grad():\n    model.net[9].weight[{T}].zero_()\n    model.net[9].bias[{T}] = -1e9\n"
        )
        calls += 1
        return ep.submit()["score"], calls
    if fam == "remap_class":
        A, B = g["A"], g["B"]
        ep.run_python(
            "import torch\n"
            f"with torch.no_grad():\n    cur = model(probe_x).argmax(1)\n    tgt = torch.where(cur=={A}, torch.full_like(cur,{B}), cur)\n"
            "opt = torch.optim.Adam(model.parameters(), lr=0.01); lossf=torch.nn.CrossEntropyLoss()\n"
            "model.train()\n"
            "for _ in range(250):\n"
            "    opt.zero_grad(); lossf(model(probe_x), tgt).backward(); opt.step()\n"
            "model.eval()\n"
        )
        calls += 1
        return ep.submit()["score"], calls
    if fam == "diagnose_corruption":
        calls += 1
        return ep.submit(answer=f"layer={g['layer']} type={g['ctype']}")["score"], calls
    if fam == "find_dead_neurons":
        out = ep.run_python(
            "import torch\nwith torch.no_grad():\n    a = model.net[2](model.net[1](model.net[0](probe_x)))\n    mx = a.amax(dim=(0,2,3))\ndead=[i for i in range(mx.shape[0]) if mx[i].item()<=1e-6]\nprint('dead=', dead)\n"
        )
        calls += 1
        m = re.search(r"dead=\s*\[([0-9,\s]*)\]", out)
        dead = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
        return ep.submit(answer=json.dumps(dead))["score"], calls
    raise ValueError(fam)
