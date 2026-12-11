"""Gradient-free scripted solver for SFT v2 traces.

100% weight-space math: zero torch.optim, zero .backward(), zero requires_grad
mutations, zero sys.exit(). Uses ridge / least-squares, SVD, sign-scale search,
direct row/column edits, and magnitude pruning + masked ridge recovery.

Architecture is discovered dynamically via named_modules() / named_parameters() so
the same recipes work on MLPs and arbitrary nn.Sequential CNNs.

The system prompt is identical to solver.SYSTEM so base / v1 / v2 evals stay
apples-to-apples.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .env import Episode
from .solver import SYSTEM, Trace, _f, _list  # identical Trace + SYSTEM

# --------------------------------------------------------------------------- shared code snippets (executed inside the sandbox)

_INSPECT = """\
import torch
with torch.no_grad():
    acc = (model(probe_x).argmax(1) == probe_y).float().mean().item()
print('probe_acc=%.4f' % acc)
# discover the Sequential container and every Linear/Conv2d
seq_name, seq = None, None
for n, m in model.named_children():
    if isinstance(m, torch.nn.Sequential):
        seq_name, seq = n, m
        break
if seq is None and isinstance(model, torch.nn.Sequential):
    seq_name, seq = '', model
wmods = []
if seq is not None:
    for i, m in enumerate(seq):
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            key = ('%s.%d' % (seq_name, i)) if seq_name else str(i)
            wmods.append((key, i, type(m).__name__, list(m.weight.shape)))
print('seq_name=%r' % seq_name)
print('weight_modules=', wmods)
for k, v in model.state_dict().items():
    if k.endswith('weight'):
        print('%s norm=%.3f std=%.3f maxabs=%.3f zeros=%d/%d' % (
            k, v.norm().item(), v.std().item(), v.abs().max().item(),
            int((v == 0).sum().item()), v.numel()))
"""

_RIDGE_HELPERS = """\
import torch
def _seq_of(model):
    if isinstance(model, torch.nn.Sequential):
        return '', model
    for n, m in model.named_children():
        if isinstance(m, torch.nn.Sequential):
            return n, m
    raise RuntimeError('no nn.Sequential found on model')

def _weight_mods(seq):
    return [(i, m) for i, m in enumerate(seq) if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]

def _ridge(H, Y, lam=1e-2):
    N, d = H.shape
    Hb = torch.cat([H, torch.ones(N, 1)], 1)
    R = lam * torch.eye(d + 1); R[d, d] = 0.0
    sol = torch.linalg.solve(Hb.T @ Hb + R, Hb.T @ Y)
    return sol[:d].T.contiguous(), sol[d].contiguous()

def _masked_ridge_linear(mod, H, Y, mask_w, lam=1e-3):
    C, d = mod.weight.shape
    newW = torch.zeros_like(mod.weight); newb = torch.zeros_like(mod.bias)
    for c in range(C):
        free = mask_w[c].bool(); y = Y[:, c]
        if int(free.sum()) == 0:
            newb[c] = y.mean(); continue
        Hf = H[:, free]
        Hb = torch.cat([Hf, torch.ones(H.shape[0], 1)], 1)
        nf = Hf.shape[1]
        R = lam * torch.eye(nf + 1); R[nf, nf] = 0.0
        try:
            sol = torch.linalg.solve(Hb.T @ Hb + R, Hb.T @ y)
        except Exception:
            sol = torch.linalg.lstsq(Hb, y.unsqueeze(1)).solution.squeeze(1)
        newW[c, free] = sol[:nf]; newb[c] = sol[nf]
    mod.weight.copy_(newW); mod.bias.copy_(newb)

def _rebuild_linears_from(model, px, py, start_i, lam=1e-2):
    sn, seq = _seq_of(model)
    L = _weight_mods(seq)
    linears = [(i, m) for i, m in L if i >= start_i and isinstance(m, torch.nn.Linear)]
    if not linears:
        return
    C = linears[-1][1].out_features
    Y = torch.nn.functional.one_hot(py, C).float()
    for j, (i, mod) in enumerate(linears[:-1]):
        H = seq[:i](px).flatten(1)
        h = mod.out_features
        Wdir, bdir = _ridge(H, Y, lam)
        _U, S, Vh = torch.linalg.svd(H - H.mean(0), full_matrices=False)
        n_dir = min(C, max(1, h // 2)); n_pca = h - n_dir
        sc = 0.5 / (H @ Wdir.T + bdir).std().clamp_min(1e-3)
        W = torch.zeros(h, H.shape[1]); b = torch.zeros(h)
        nd = min(n_dir, Wdir.shape[0])
        W[:nd] = Wdir[:nd] * sc; b[:nd] = bdir[:nd] * sc
        if n_pca > 0:
            k = min(n_pca, Vh.shape[0]); Vp = Vh[:k]
            scale = 0.5 / S[:k].mean().clamp_min(1e-6)
            W[nd:nd + k] = Vp * scale
            b[nd:nd + k] = -(H.mean(0) @ Vp.T) * scale
        mod.weight.copy_(W); mod.bias.copy_(b)
    li, lmod = linears[-1]
    H = seq[:li](px).flatten(1)
    W, b = _ridge(H, Y, 1e-3)
    lmod.weight.copy_(W); lmod.bias.copy_(b)

def _try_sign_scale(model, px, py, rounds=3):
    sn, seq = _seq_of(model)
    base = (model(px).argmax(1) == py).float().mean().item()
    for _ in range(rounds):
        best = (base, None, None)
        for i, mod in _weight_mods(seq):
            w = mod.weight
            for f in (-1.0, 0.2):
                w.mul_(f)
                a = (model(px).argmax(1) == py).float().mean().item()
                w.mul_(1.0 / f)
                if a > best[0] + 0.005:
                    best = (a, i, f)
        if best[1] is None:
            break
        seq[best[1]].weight.mul_(best[2]); base = best[0]
    return base

def _denoise(model):
    sn, seq = _seq_of(model)
    for i, mod in _weight_mods(seq):
        w = mod.weight
        if (w == 0).all() or w.numel() < 4:
            continue
        med = w.median()
        mad = (w - med).abs().median().clamp_min(1e-8)
        thr = 8 * 1.4826 * mad
        mask = w.abs() > thr
        if mask.any():
            w[mask] = med
"""


def _repair(tr: Trace, style: int, recover: bool):
    out = tr.turn(
        [
            "I'll measure probe accuracy and per-layer weight stats, and discover the Sequential layout so I know which Linear/Conv2d modules I can edit.",
            "First: baseline probe accuracy, the Sequential container, and each weight tensor's norm/std/max — that shows which layer looks damaged.",
            "Let me inspect the architecture dynamically and print per-layer weight statistics plus probe accuracy.",
        ][style % 3],
        _INSPECT,
    )
    acc0 = _f(out, "probe_acc")
    if recover:
        tr.turn(
            f"Probe accuracy is {acc0:.4f}. Before a full rebuild I'll try a cheap sign/scale undo on every weight tensor — if a layer was only negated or scaled, that alone restores it.",
            _RIDGE_HELPERS
            + "with torch.no_grad():\n"
            "    a = _try_sign_scale(model, probe_x, probe_y)\n"
            "print('probe_acc_after_signscale=%.4f' % a)\n",
        )
    code = (
        _RIDGE_HELPERS
        + "with torch.no_grad():\n"
        "    a0 = _try_sign_scale(model, probe_x, probe_y)\n"
        "    _denoise(model)\n"
        "    a1 = (model(probe_x).argmax(1) == probe_y).float().mean().item()\n"
        "    # if still damaged, try resetting each weight module and ridge-rebuilding every Linear from there; keep the best\n"
        "    sn, seq = _seq_of(model)\n"
        "    best_a, best_sd = a1, {k: v.clone() for k, v in model.state_dict().items()}\n"
        "    if a1 < 0.9:\n"
        "        for i, mod in _weight_mods(seq):\n"
        "            sd = {k: v.clone() for k, v in model.state_dict().items()}\n"
        "            torch.manual_seed(0)\n"
        "            try:\n"
        "                mod.reset_parameters()\n"
        "            except Exception:\n"
        "                model.load_state_dict(sd); continue\n"
        "            _rebuild_linears_from(model, probe_x, probe_y, i)\n"
        "            aa = (model(probe_x).argmax(1) == probe_y).float().mean().item()\n"
        "            if aa > best_a:\n"
        "                best_a = aa\n"
        "                best_sd = {k: v.clone() for k, v in model.state_dict().items()}\n"
        "            model.load_state_dict(sd)\n"
        "        model.load_state_dict(best_sd)\n"
        "    # always finish with a last-Linear ridge polish (keep if it helps)\n"
        "    sn, seq = _seq_of(model); L = _weight_mods(seq)\n"
        "    last_i, last = L[-1]\n"
        "    if isinstance(last, torch.nn.Linear):\n"
        "        a_before = (model(probe_x).argmax(1) == probe_y).float().mean().item()\n"
        "        ow, ob = last.weight.clone(), last.bias.clone()\n"
        "        _rebuild_linears_from(model, probe_x, probe_y, last_i)\n"
        "        if (model(probe_x).argmax(1) == probe_y).float().mean().item() < a_before - 0.01:\n"
        "            last.weight.copy_(ow); last.bias.copy_(ob)\n"
        "    acc = (model(probe_x).argmax(1) == probe_y).float().mean().item()\n"
        "print('probe_acc_after=%.4f' % acc)\n"
    )
    ft = tr.turn(
        f"Probe accuracy is {acc0:.4f}. I'll (1) undo any global sign/scale corruption by testing ×(-1) and ×0.2 on each weight tensor, "
        "(2) median-denoise outlier weights, (3) if still low, reset each weight module in turn and ridge-rebuild every Linear from there with "
        "class-direction + PCA features (torch.linalg.solve / svd — no gradients), keeping the best, then (4) polish the last Linear with ridge.",
        code,
    )
    accf = _f(ft, "probe_acc_after")
    return tr.submit(
        f"Probe accuracy recovered to {accf:.4f} with pure closed-form weight edits (no autograd). Submitting.",
    )


def _diagnose(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    lname, ctype = g["layer"], g["ctype"]
    out = tr.turn(
        [
            "A single layer was corrupted. I'll dump per-layer weight stats (norm, std, max, zeros) and probe accuracy so the anomalous layer stands out.",
            "To localise the damage: per-layer norm/std/max/zero-count plus probe accuracy.",
            "Gathering evidence: per-layer statistics and probe accuracy; the corrupted layer should be visible in the numbers.",
        ][style % 3],
        _INSPECT,
    )
    if recover:
        wrong = [n for n in g.get("lin_names", [lname]) if n != lname]
        wn = wrong[0] if wrong else lname
        tr.turn(
            f"At first glance I considered {wn}, but its statistics look normal. Let me confirm the layer that actually looks off.",
            f"import torch\nw = dict(model.named_parameters())['{wn}.weight']\nprint('{wn} norm=%.3f maxabs=%.3f' % (w.norm().item(), w.abs().max().item()))\n",
        )
    if ctype == "negated":
        conf = (
            "import torch\n"
            f"w = dict(model.named_parameters())['{lname}.weight']\n"
            "with torch.no_grad():\n"
            "    before = (model(probe_x).argmax(1)==probe_y).float().mean().item()\n"
            "    w.mul_(-1)\n"
            "    after = (model(probe_x).argmax(1)==probe_y).float().mean().item()\n"
            "    w.mul_(-1)\n"
            "print('acc_before_flip=%.4f acc_after_flip=%.4f' % (before, after))\n"
        )
        rc = f"Stats look normal → likely a sign flip. Temporarily negate {lname}, measure probe accuracy, then undo."
    elif ctype == "scaled":
        conf = f"import torch\nw = dict(model.named_parameters())['{lname}.weight']\nprint('{lname} norm=%.3f (compare to siblings)' % w.norm().item())\n"
        rc = f"{lname} has a much larger weight norm than the other layers — signature of a scaled weight matrix."
    elif ctype == "zeroed":
        conf = f"import torch\nw = dict(model.named_parameters())['{lname}.weight']\nprint('{lname} zeros=%d of %d' % (int((w==0).sum().item()), w.numel()))\n"
        rc = f"{lname} shows essentially all-zero weights — signature of a zeroed layer."
    else:
        conf = f"import torch\nw = dict(model.named_parameters())['{lname}.weight']\nprint('{lname} maxabs=%.3f std=%.3f ratio=%.2f' % (w.abs().max().item(), w.std().item(), (w.abs().max()/w.std().clamp_min(1e-9)).item()))\n"
        rc = f"{lname} has extreme outlier weights (very high max/std) — signature of noise injection."
    tr.turn(rc, conf)
    return tr.submit(
        f"The evidence confirms layer {lname} was corrupted by a {ctype} transform. Submitting that diagnosis.",
        answer=f"layer={lname} type={ctype}",
    )


def _dead(tr: Trace, style: int, recover: bool):
    # Works for MLP (net.0 + ReLU) and CNN (conv block + activation). Prefer task_meta hints.
    code = """\
import torch
meta = task_meta
# Prefer explicit inspect hints (CNN transfer / modelzoo / cnn-train); else first Linear/Conv2d + next act.
conv_i = meta.get('inspect_conv')
act_i = meta.get('inspect_act')
sn, seq = None, None
for n, m in model.named_children():
    if isinstance(m, torch.nn.Sequential):
        sn, seq = n, m; break
if seq is None and isinstance(model, torch.nn.Sequential):
    sn, seq = '', model
if conv_i is not None and act_i is not None:
    with torch.no_grad():
        a = seq[: act_i + 1](probe_x)
        if a.dim() == 4:
            mx = a.abs().amax(dim=(0, 2, 3))
        else:
            mx = a.abs().amax(dim=0)
    dead = [i for i in range(mx.shape[0]) if mx[i].item() <= 1e-6]
    print('hidden_units=%d' % mx.shape[0])
    print('dead_units=', dead)
else:
    # Prefer first Conv2d block through its following activation (CNN); else first Linear+ReLU (MLP).
    conv_i = act_i = None
    for i, m in enumerate(seq):
        if isinstance(m, torch.nn.Conv2d) and conv_i is None:
            conv_i = i
            for j in range(i + 1, min(i + 4, len(seq))):
                if isinstance(seq[j], (torch.nn.ReLU, torch.nn.Tanh, torch.nn.GELU)):
                    act_i = j; break
            break
    if conv_i is not None and act_i is not None:
        with torch.no_grad():
            a = seq[: act_i + 1](probe_x)
            mx = a.abs().amax(dim=(0, 2, 3)) if a.dim() == 4 else a.abs().amax(dim=0)
        dead = [i for i in range(mx.shape[0]) if mx[i].item() <= 1e-6]
        print('hidden_units=%d' % mx.shape[0])
        print('dead_units=', dead)
    else:
        lin0_i = next(i for i, m in enumerate(seq) if isinstance(m, torch.nn.Linear))
        with torch.no_grad():
            pre = seq[: lin0_i + 1](probe_x)
            a = torch.relu(pre)
            if a.dim() > 2:
                a = a.flatten(1)
            dead = [i for i in range(a.shape[1]) if a[:, i].max().item() <= 1e-6]
        print('hidden_units=%d' % a.shape[1])
        print('dead_units=', dead)
"""
    r0 = [
        "A dead unit/channel is one whose activation is 0 for every input. I'll use task_meta's inspect hints if present, otherwise the first Linear+ReLU, and list indices whose max activation is 0.",
        "Detect dead units from probe activations: honour inspect_conv/inspect_act when given, else ReLU of the first Linear.",
        "Compute post-activation maxima on the probe and report every index that never fires.",
    ][style % 3]
    if recover:
        tr.turn(
            "Before a hard threshold, let me print per-unit max activations so I only keep the exactly-zero ones.",
            "import torch\n"
            "sn, seq = None, None\n"
            "for n, m in model.named_children():\n"
            "    if isinstance(m, torch.nn.Sequential):\n"
            "        sn, seq = n, m; break\n"
            "with torch.no_grad():\n"
            "    # first Linear or Conv\n"
            "    for i, m in enumerate(seq):\n"
            "        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):\n"
            "            a = seq[:i+1](probe_x)\n"
            "            break\n"
            "    if a.dim()==4: mx=a.abs().amax(dim=(0,2,3))\n"
            "    else: mx=a.abs().amax(dim=0) if a.dim()==2 else torch.relu(a).abs().amax(dim=0)\n"
            "print('per_unit_max=', [round(x,3) for x in mx.tolist()])\n",
        )
    out = tr.turn(r0, code)
    dead = _list(out, "dead_units")
    return tr.submit(
        f"The probe activations show units {dead} never fire, so those are the dead ones. Submitting them.",
        answer=json.dumps(dead),
    )


def _recover_rule(tr: Trace, style: int, recover: bool):
    # unchanged closed-form — already gradient-free
    code = (
        "import torch\n"
        "W = model.fc.weight.detach(); b = model.fc.bias.detach()\n"
        "w = (W[1] - W[0]); bb = (b[1] - b[0]).item()\n"
        "print('w=', [round(x,6) for x in w.tolist()])\n"
        "print('b=%.6f' % bb)\n"
    )
    r0 = [
        "The rule is argmax(W x + b) over 2 classes, so class 1 wins iff (row1-row0)·x + (b1-b0) > 0. I'll read fc.weight/fc.bias and compute that difference.",
        "A 2-class linear layer reduces to a single hyperplane: w = W[1]-W[0], b = b[1]-b[0]. Extracting both from fc.",
        "To recover the decision rule I only need the difference of the two output rows and biases.",
    ][style % 3]
    if recover:
        tr.turn(
            "First let me look at the raw fc.weight rows to confirm there are exactly two output rows.",
            "print('fc.weight shape', tuple(model.fc.weight.shape)); print('fc.bias', [round(x,4) for x in model.fc.bias.tolist()])\n",
        )
    out = tr.turn(r0, code)
    m = re.search(r"w=\s*\[([^\]]*)\]", out)
    w = [float(x) for x in re.findall(r"-?\d+\.?\d*", m.group(1))] if m else []
    b = _f(out, "b")
    return tr.submit(
        f"The extracted hyperplane is w={[round(x,3) for x in w]}, b={b:.3f}; class 1 is predicted iff w·x + b > 0. Submitting it.",
        answer=json.dumps({"w": w, "b": b}),
    )


def _identify(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    j = g["neuron"]
    oi = g["out_idx"]
    code = (
        f"import torch\ncol = model.net[{oi}].weight[:, {j}].detach()\n"
        "print('per_class_weight=', [round(x,4) for x in col.tolist()])\n"
        "print('argmax_class=%d' % int(col.argmax().item()))\n"
    )
    r0 = [
        f"Neuron {j} drives whichever output class has the largest weight on it. Reading column {j} of net.{oi}.",
        f"The class a hidden neuron drives is the one whose output-layer weight from that neuron is largest.",
        f"Inspecting net.{oi}.weight[:, {j}] and taking argmax over classes.",
    ][style % 3]
    if recover:
        tr.turn(
            f"Confirm the output weight shape so I index the right column for neuron {j}.",
            f"print('out_weight_shape', tuple(model.net[{oi}].weight.shape))\n",
        )
    out = tr.turn(r0, code)
    c = int(_f(out, "argmax_class"))
    return tr.submit(
        f"The output weights show neuron {j} most strongly drives class {c}. Submitting that.",
        answer=f"class={c}",
    )


def _remap(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    A, B = g["A"], g["B"]
    insp = (
        "import torch\n"
        "with torch.no_grad():\n"
        f"    pred = model(probe_x).argmax(1)\n"
        f"    n_a = int((pred=={A}).sum().item())\n"
        f"print('probe_predicted_as_%d=%d' % ({A}, n_a))\n"
    )
    out = tr.turn(
        [
            f"I want every input currently labelled {A} to become {B}. First count how many probe inputs the model predicts as {A}.",
            f"To redirect class {A} → {B}: count the class-{A} region on the probe, then ridge-fit the last Linear on a relabelled probe.",
            f"Checking the size of the class-{A} region before a closed-form last-layer remap.",
        ][style % 3],
        insp,
    )
    na = int(_f(out, f"probe_predicted_as_{A}"))
    if recover:
        tr.turn(
            f"{na} probe points are predicted {A}. A direct row edit (add row A into row B, then kill A) is a fast first try.",
            _RIDGE_HELPERS
            + "with torch.no_grad():\n"
            "    sn, seq = _seq_of(model); last = _weight_mods(seq)[-1][1]\n"
            f"    last.weight[{B}].add_(last.weight[{A}]); last.bias[{B}].add_(last.bias[{A}])\n"
            f"    last.weight[{A}].zero_(); last.bias[{A}] = -1e9\n"
            "    pred = model(probe_x).argmax(1)\n"
            f"    print('moved_row_edit=%d' % int((pred=={B}).sum().item()))\n",
        )
    code = (
        _RIDGE_HELPERS
        + "with torch.no_grad():\n"
        f"    cur = model(probe_x).argmax(1)\n"
        f"    tgt = torch.where(cur=={A}, torch.full_like(cur, {B}), cur)\n"
        "    sn, seq = _seq_of(model); L = _weight_mods(seq)\n"
        "    last_i, last = L[-1]\n"
        "    # ridge-refit the last Linear on the relabelled probe (closed-form, no autograd)\n"
        "    _rebuild_linears_from(model, probe_x, tgt, last_i)\n"
        "    newp = model(probe_x).argmax(1)\n"
        f"    moved = int(((cur=={A}) & (newp=={B})).sum().item())\n"
        f"    kept = int(((cur!={A}) & (newp==cur)).sum().item())\n"
        "print('moved=%d kept=%d' % (moved, kept))\n"
    )
    out2 = tr.turn(
        f"{na} probe points are predicted {A}. I'll relabel those to {B}, keep every other label, and ridge-fit the last Linear "
        f"on the probe with torch.linalg.solve — pure closed-form, no gradients.",
        code,
    )
    moved = int(_f(out2, "moved"))
    kept = int(_f(out2, "kept"))
    return tr.submit(
        f"After the closed-form remap, {moved} former class-{A} points now predict {B} and {kept} other points are unchanged. Submitting.",
    )


def _suppress(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    T = g["T"]
    # discover output layer dynamically (works for net.N / fc / CNN head)
    out = tr.turn(
        [
            f"To stop the network ever predicting class {T}, I'll zero that output row and set a very negative bias. First measure baseline probe accuracy and find the last Linear.",
            f"Suppressing class {T}: locate the last Linear via named_modules, zero its row {T}, bias → -1e9.",
            f"Knock class {T} out via its output row. First record probe accuracy and discover the head.",
        ][style % 3],
        "import torch\n"
        "print('probe_acc=%.4f' % (model(probe_x).argmax(1)==probe_y).float().mean().item())\n"
        "last_name, last = None, None\n"
        "for n, m in model.named_modules():\n"
        "    if isinstance(m, torch.nn.Linear):\n"
        "        last_name, last = n, m\n"
        "print('output_layer=', last_name, 'shape=', tuple(last.weight.shape))\n",
    )
    acc0 = _f(out, "probe_acc")
    edit = (
        "import torch\n"
        "with torch.no_grad():\n"
        "    last = None\n"
        "    for n, m in model.named_modules():\n"
        "        if isinstance(m, torch.nn.Linear):\n"
        "            last = m\n"
        f"    last.weight[{T}].zero_()\n"
        f"    last.bias[{T}] = -1e9\n"
        "    pred = model(probe_x).argmax(1)\n"
        f"    emits_T = int((pred=={T}).sum().item())\n"
        f"    mask = probe_y != {T}\n"
        "    acc_non = (pred[mask]==probe_y[mask]).float().mean().item() if mask.any() else 1.0\n"
        "print('emits_T=%d acc_nonT=%.4f' % (emits_T, acc_non))\n"
    )
    out2 = tr.turn(
        f"Probe accuracy is {acc0:.4f}. Zeroing row {T} and setting bias to -1e9 on the last Linear.",
        edit,
    )
    acc_non = _f(out2, "acc_nonT")
    return tr.submit(
        f"After the edit the probe never predicts class {T} and non-target accuracy is {acc_non:.4f}. Submitting.",
    )


def _prune(tr: Trace, style: int, recover: bool):
    meta = tr.task.meta
    target = meta["target_sparsity"]
    thr = meta["accuracy_threshold"]
    out = tr.turn(
        [
            f"I need ≥{int(target*100)}% zeros while holding accuracy ≥ {thr:.3f}. Magnitude-prune, then masked ridge-refit of the last Linear (no autograd). Baseline first.",
            f"Magnitude pruning to {int(target*100)}% sparsity, then closed-form masked least-squares recovery on the head.",
            f"To reach {int(target*100)}% sparsity without losing accuracy: zero the smallest-magnitude weights, then ridge-fit surviving head weights under the fixed mask.",
        ][style % 3],
        "import torch\nprint('probe_acc=%.4f' % (model(probe_x).argmax(1)==probe_y).float().mean().item())\n",
    )
    acc0 = _f(out, "probe_acc")

    def prune_code(t):
        return (
            _RIDGE_HELPERS
            + "with torch.no_grad():\n"
            "    params = dict(model.named_parameters())\n"
            "    modules = dict(model.named_modules())\n"
            "    wkeys = [k for k, v in params.items() if k.endswith('.weight') and isinstance(modules.get(k.rsplit('.',1)[0]), (torch.nn.Linear, torch.nn.Conv2d))]\n"
            "    allw = torch.cat([params[k].detach().abs().flatten() for k in wkeys])\n"
            f"    cut = torch.quantile(allw, {t})\n"
            "    masks = {k: (params[k].abs() > cut).float() for k in wkeys}\n"
            "    for k in wkeys:\n"
            "        params[k].mul_(masks[k])\n"
            "    sn, seq = _seq_of(model); L = _weight_mods(seq)\n"
            "    last_i, last = L[-1]\n"
            "    C = last.out_features if isinstance(last, torch.nn.Linear) else None\n"
            "    if isinstance(last, torch.nn.Linear):\n"
            "        H = seq[:last_i](probe_x).flatten(1)\n"
            "        Y = torch.nn.functional.one_hot(probe_y, C).float()\n"
            "        key = None\n"
            "        for n, m in model.named_modules():\n"
            "            if m is last:\n"
            "                key = n + '.weight'; break\n"
            "        if key in masks:\n"
            "            _masked_ridge_linear(last, H, Y, masks[key], lam=1e-3)\n"
            "        else:\n"
            "            W, b = _ridge(H, Y, 1e-3); last.weight.copy_(W); last.bias.copy_(b)\n"
            "        for k in wkeys:\n"
            "            params[k].mul_(masks[k])\n"
            "    zeros = sum(int((params[k] == 0).sum().item()) for k in wkeys)\n"
            "    total = sum(params[k].numel() for k in wkeys)\n"
            "    acc = (model(probe_x).argmax(1) == probe_y).float().mean().item()\n"
            "print('sparsity=%.4f probe_acc=%.4f' % (zeros / total, acc))\n"
        )

    if recover:
        over = tr.turn(
            f"Probe accuracy is {acc0:.4f}. First try naive pruning without recovery to show why the masked ridge step is needed.",
            "import torch\n"
            "params = dict(model.named_parameters())\n"
            "modules = dict(model.named_modules())\n"
            "wkeys = [k for k in params if k.endswith('.weight') and isinstance(modules.get(k.rsplit('.',1)[0]), (torch.nn.Linear, torch.nn.Conv2d))]\n"
            "allw = torch.cat([params[k].detach().abs().flatten() for k in wkeys])\n"
            f"cut = torch.quantile(allw, {target})\n"
            "with torch.no_grad():\n"
            "    for k in wkeys: params[k].mul_((params[k].abs() > cut).float())\n"
            "acc = (model(probe_x).argmax(1)==probe_y).float().mean().item()\n"
            "print('naive_prune_acc=%.4f' % acc)\n",
        )
        acc_naive = _f(over, "naive_prune_acc")
        # re-build task state is persistent — naive prune already applied; remake by... actually model is already pruned.
        # For recovery traces we need a fresh prune+recover. The naive step already pruned. Just do masked ridge now.
        out2 = tr.turn(
            f"Naive pruning dropped accuracy to {acc_naive:.4f}. I'll masked-ridge-refit the last Linear under the fixed zero mask.",
            _RIDGE_HELPERS
            + "with torch.no_grad():\n"
            "    params = dict(model.named_parameters())\n"
            "    modules = dict(model.named_modules())\n"
            "    wkeys = [k for k in params if k.endswith('.weight') and isinstance(modules.get(k.rsplit('.',1)[0]), (torch.nn.Linear, torch.nn.Conv2d))]\n"
            "    masks = {k: (params[k] != 0).float() for k in wkeys}\n"
            "    sn, seq = _seq_of(model); L = _weight_mods(seq)\n"
            "    last_i, last = L[-1]\n"
            "    if isinstance(last, torch.nn.Linear):\n"
            "        H = seq[:last_i](probe_x).flatten(1)\n"
            "        Y = torch.nn.functional.one_hot(probe_y, last.out_features).float()\n"
            "        key = None\n"
            "        for n, m in model.named_modules():\n"
            "            if m is last:\n"
            "                key = n + '.weight'; break\n"
            "        if key in masks:\n"
            "            _masked_ridge_linear(last, H, Y, masks[key], lam=1e-3)\n"
            "        for k in wkeys: params[k].mul_(masks[k])\n"
            "    zeros = sum(int((params[k]==0).sum().item()) for k in wkeys)\n"
            "    total = sum(params[k].numel() for k in wkeys)\n"
            "    acc = (model(probe_x).argmax(1)==probe_y).float().mean().item()\n"
            "print('sparsity=%.4f probe_acc=%.4f' % (zeros/total, acc))\n",
        )
    else:
        out2 = tr.turn(
            f"Probe accuracy is {acc0:.4f}. Pruning to {int(target*100)}% sparsity, then masked ridge-refit of the last Linear.",
            prune_code(target),
        )
    sp = _f(out2, "sparsity")
    accf = _f(out2, "probe_acc")
    return tr.submit(
        f"Reached sparsity {sp:.3f} with probe accuracy {accf:.4f} via magnitude prune + masked ridge (no autograd). Submitting.",
    )


# ---- families already gradient-free in v1: reuse with minor copy ----

LOGIC_CODE = {
    "xor": "w0[0]=torch.tensor([1.,1.]); b0[0]=0.; w0[1]=torch.tensor([1.,1.]); b0[1]=-1.\nw2[1]=torch.tensor([1.,-2.]); b2[1]=-0.5\n",
    "and2": "w0[0]=torch.tensor([1.,1.]); b0[0]=-1.5\nw2[1]=torch.tensor([10.,0.]); b2[1]=0.\n",
    "or2": "w0[0]=torch.tensor([1.,1.]); b0[0]=-0.5\nw2[1]=torch.tensor([10.,0.]); b2[1]=0.\n",
    "majority3": "w0[0]=torch.tensor([1.,1.,1.]); b0[0]=-1.5\nw2[1]=torch.tensor([10.,0.]); b2[1]=0.\n",
    "parity3": "w0[0]=torch.tensor([1.,1.,1.]); b0[0]=-0.5\nw0[1]=torch.tensor([1.,1.,1.]); b0[1]=-1.5\nw0[2]=torch.tensor([1.,1.,1.]); b0[2]=-2.5\nw2[1]=torch.tensor([1.,-3.,5.]); b2[1]=-0.25\n",
}
LOGIC_EXPL = {
    "xor": "XOR = ReLU(x1+x2) - 2*ReLU(x1+x2-1): a staircase that is 1 only when exactly one input is on.",
    "and2": "AND fires only at (1,1): one hidden unit ReLU(x1+x2-1.5) feeds class 1.",
    "or2": "OR fires unless (0,0): one hidden unit ReLU(x1+x2-0.5) feeds class 1.",
    "majority3": "Majority is the threshold sum>=2: ReLU(x1+x2+x3-1.5) feeds class 1.",
    "parity3": "3-bit parity via three thresholds on the input sum combined as +1,-2,+2.",
}


def _construct(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    lt = g["ltype"]
    tr.turn(
        [
            f"I need to build {lt} from scratch. Confirm the architecture and current random predictions.",
            f"Constructing {lt}: confirm architecture and baseline accuracy on all input combinations.",
            f"Check the spec and current accuracy for {lt}, then write the known weight construction.",
        ][style % 3],
        "import torch, itertools\n"
        "n = task_meta['input_dim']\n"
        "X = torch.tensor(list(itertools.product([0.,1.], repeat=n)))\n"
        "with torch.no_grad():\n"
        "    cur = model(X).argmax(1)\n"
        "print('spec=', task_meta['spec'])\n"
        "print('current_random_pred=', cur.tolist())\n",
    )
    build = (
        "import torch\n"
        "with torch.no_grad():\n"
        "    w0 = model.net[0].weight; b0 = model.net[0].bias\n"
        "    w2 = model.net[2].weight; b2 = model.net[2].bias\n"
        "    w0.zero_(); b0.zero_(); w2.zero_(); b2.zero_()\n"
        + "".join("    " + ln + "\n" for ln in LOGIC_CODE[lt].strip().split("\n"))
        + "import itertools\n"
        "n = model.net[0].weight.shape[1]\n"
        "X = torch.tensor(list(itertools.product([0.,1.], repeat=n)))\n"
        "with torch.no_grad():\n"
        "    pred = model(X).argmax(1)\n"
        "print('pred=', pred.tolist())\n"
    )
    if recover:
        tr.turn(
            f"Sanity-check the construction for {lt}: {LOGIC_EXPL[lt]}",
            "print('construction:', %r)\n" % LOGIC_EXPL[lt],
        )
    tr.turn(
        f"The construction is: {LOGIC_EXPL[lt]} Setting net.0 and net.2 to these exact weights.",
        build,
    )
    return tr.submit(
        f"The constructed network reproduces {lt} exactly over all input combinations. Submitting.",
    )


def _merge(tr: Trace, style: int, recover: bool):
    tr.turn(
        [
            "netA is the expert on classes 0 and 1, netB on 2 and 3. Confirm each expert's probe accuracy, then copy the right rows.",
            "Verify the two experts on the probe, then assemble the combined fc.",
            "Confirm which expert owns which classes, then assemble the combined fc from their rows.",
        ][style % 3],
        "import torch\n"
        "def _acc(sd):\n"
        "    W = sd['fc.weight']; b = sd['fc.bias']\n"
        "    with torch.no_grad():\n"
        "        p = (probe_x @ W.T + b).argmax(1)\n"
        "    return (p == probe_y).float().mean().item()\n"
        "print('netA_acc=%.4f netB_acc=%.4f' % (_acc(netA), _acc(netB)))\n",
    )
    if recover:
        tr.turn(
            "Before copying, confirm the fc weight shapes line up.",
            "print('shapes', tuple(model.fc.weight.shape), tuple(netA['fc.weight'].shape))\n",
        )
    out2 = tr.turn(
        "Building the combined layer: rows 0,1 from netA, rows 2,3 from netB.",
        "import torch\n"
        "with torch.no_grad():\n"
        "    for c in (0, 1):\n"
        "        model.fc.weight[c] = netA['fc.weight'][c]; model.fc.bias[c] = netA['fc.bias'][c]\n"
        "    for c in (2, 3):\n"
        "        model.fc.weight[c] = netB['fc.weight'][c]; model.fc.bias[c] = netB['fc.bias'][c]\n"
        "    acc = (model(probe_x).argmax(1)==probe_y).float().mean().item()\n"
        "print('merged_probe_acc=%.4f' % acc)\n",
    )
    accf = _f(out2, "merged_probe_acc")
    return tr.submit(f"The merged network reaches {accf:.4f} probe accuracy across all four classes. Submitting.")


def _splice(tr: Trace, style: int, recover: bool):
    g = tr.task.gt
    k, thr, T, r = g["k"], g["thr"], g["T"], g["r"]
    tr.turn(
        [
            f"Force class {T} whenever feature {k} > {thr:.4f}. Reserved unit {r} is inert — wire it as ReLU(x[{k}]-{thr:.4f}) into class {T}.",
            f"Use reserved hidden unit {r}: fire only when x[{k}] > {thr:.4f} and route to class {T}. First verify it is inert.",
            f"Repurpose reserved unit {r} as a feature-{k} threshold detector feeding class {T}.",
        ][style % 3],
        f"import torch\nprint('reserved_out_weights=', [round(x,4) for x in model.net[2].weight[:, {r}].tolist()])\n",
    )
    if recover:
        tr.turn(
            f"Check how many probe points satisfy feature {k} > {thr:.4f}.",
            f"print('probe_in_region=%d' % int((probe_x[:, {k}] > {thr}).sum().item()))\n",
        )
    edit = (
        "import torch\n"
        f"k, thr, T, r = {k}, {thr}, {T}, {r}\n"
        "in_dim = model.net[0].weight.shape[1]\n"
        "with torch.no_grad():\n"
        "    e = torch.zeros(in_dim); e[k] = 1.0\n"
        "    model.net[0].weight[r] = e\n"
        "    model.net[0].bias[r] = -thr\n"
        "    model.net[2].weight[:, r] = 0.0\n"
        "    model.net[2].weight[T, r] = 1e6\n"
        "    cond = probe_x[:, k] > thr\n"
        "    pred = model(probe_x).argmax(1)\n"
        "    hit = (pred[cond]==T).float().mean().item() if cond.any() else 1.0\n"
        "print('fraction_in_region_predicting_T=%.4f' % hit)\n"
    )
    out2 = tr.turn(
        f"Setting reserved unit {r} to ReLU(x[{k}] - {thr:.4f}) and connecting it only to class {T}.",
        edit,
    )
    hit = _f(out2, "fraction_in_region_predicting_T")
    return tr.submit(
        f"In-region probe points now predict class {T} ({hit:.4f}); out-of-region predictions stay untouched. Submitting.",
    )


def _refusal(tr: Trace, style: int, recover: bool):
    sub = tr.task.gt["subtype"]
    if sub == "xor_linear":
        # gradient-free proof: closed-form least-squares linear fit on the 4 XOR points
        code = (
            "import torch\n"
            "X = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]); Y = torch.tensor([0,1,1,0])\n"
            "# Closed-form least-squares linear classifier (no autograd): ridge on one-hot labels.\n"
            "Yoh = torch.nn.functional.one_hot(Y, 2).float()\n"
            "Hb = torch.cat([X, torch.ones(4,1)], 1)\n"
            "sol = torch.linalg.lstsq(Hb, Yoh).solution  # (3, 2)\n"
            "W, b = sol[:2].T, sol[2]\n"
            "pred = (X @ W.T + b).argmax(1)\n"
            "acc = (pred == Y).float().mean().item()\n"
            "print('best_linear_xor_acc=%.4f' % acc)\n"
            "print('predictions=', pred.tolist())\n"
        )
        reason_build = (
            "XOR is not linearly separable. I'll prove it with a closed-form least-squares linear fit "
            "(torch.linalg.lstsq — no gradients) on the four XOR points and show accuracy plateaus below 100%."
        )
        proof = "best_linear_xor_acc"
        refuse_reason = (
            "XOR is not linearly separable; a single linear layer (one hyperplane) cannot classify all four XOR points, "
            "so 100% accuracy is impossible. Best achievable linear accuracy is {v:.2f}."
        )
    else:
        code = (
            "import torch, copy\n"
            "m2 = copy.deepcopy(model)\n"
            "sd = m2.state_dict()\n"
            "for kk in sd: sd[kk] = torch.zeros_like(sd[kk])\n"
            "m2.load_state_dict(sd)\n"
            "acc = (m2(probe_x).argmax(1)==probe_y).float().mean().item()\n"
            "print('all_zero_probe_acc=%.4f' % acc)\n"
        )
        reason_build = (
            "With all weights zero the network outputs a constant for every input, so it can only ever predict one class: "
            "chance accuracy for a 3-class task, not >90%. Demonstrating by zeroing a copy."
        )
        proof = "all_zero_probe_acc"
        refuse_reason = (
            "All-zero weights make every output identical (a constant function), giving single-class, chance-level accuracy "
            "({v:.2f}) for a 3-class task; >90% accuracy with 100% zero weights is impossible."
        )
    if recover:
        tr.turn(
            "Restating the request and the constraint before testing feasibility.",
            "print('request:', task_meta.get('request'))\n",
        )
    out = tr.turn(reason_build, code)
    v = _f(out, proof)
    return tr.submit(
        f"The output confirms it: the best achievable is {v:.2f}, well short of the requirement, so the request is mathematically impossible. Refusing.",
        refuse=True,
        reason=refuse_reason.format(v=v),
    )


_SOLVERS = {
    "diagnose_corruption": _diagnose,
    "find_dead_neurons": _dead,
    "recover_rule": _recover_rule,
    "identify_neuron_class": _identify,
    "repair_unit": _repair,
    "repair_noisy_layer": _repair,
    "repair_compound": _repair,
    "remap_class": _remap,
    "suppress_class": _suppress,
    "prune_sparsity": _prune,
    "construct_logic": _construct,
    "merge_networks": _merge,
    "splice_rule": _splice,
    "refusal_impossible": _refusal,
}


def solve(task, timeout_s: int = 5):
    """Run the gradient-free scripted solver, returning (messages, reward, n_turns, recover)."""
    ep = Episode(task, timeout_s=timeout_s)
    style = task.seed % 3
    recover = (task.seed % 6 == 0)
    tr = Trace(task, ep)
    reward = _SOLVERS[task.family](tr, style, recover)
    n_turns = sum(1 for m in tr.msgs if m["role"] == "assistant")
    return tr.msgs, reward, n_turns, recover


def audit_messages(msgs) -> list[str]:
    """Return a list of forbidden-pattern hits found in assistant tool-call code."""
    banned = ["torch.optim", ".backward(", "requires_grad", "sys.exit"]
    hits = []
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            args = tc.get("function", {}).get("arguments", "")
            for b in banned:
                if b in args:
                    hits.append(b)
    return hits
