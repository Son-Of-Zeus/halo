# Adapted from G.pt data_gen/train_mnist.py at commit
# fd072255a5ad33990b88ffcbef462e1b31fb6d96.
#
# Copyright (c) 2022, Bill Peebles, Ilija Radosavovic, Tim Brooks
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from weditor.data import load_mnist
from weditor.nets import mlp

HYPERPARAMETERS = {
    "base_lr": 0.1,
    "momentum": 0.9,
    "nesterov": True,
    "dampening": 0.0,
    "weight_decay": 5e-4,
    "batch_size": 128,
    "drop_last": True,
    "max_epoch": 25,
}


def lr_cos(base_lr, epoch, max_epoch):
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * epoch / max_epoch))


@torch.inference_mode()
def evaluate(net, x, y, batch=4096):
    losses = []
    correct = 0
    for start in range(0, len(x), batch):
        logits = net.forward(x[start : start + batch])
        losses.append(F.cross_entropy(logits, y[start : start + batch], reduction="sum"))
        correct += (logits.argmax(1) == y[start : start + batch]).sum()
    n = len(x)
    return losses and (torch.stack(losses).sum().item() / n, 1.0 - correct.item() / n) or (0.0, 0.0)


def train_run(seed, width, data, max_epoch=25, save_epochs=(0, 1, 2, 5, 10, 25), max_iters_per_epoch=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = mlp(width)
    params = []
    for layer in net.layers:
        layer.weight.requires_grad_()
        layer.bias.requires_grad_()
        params.extend([layer.weight, layer.bias])
    optimizer = torch.optim.SGD(
        params,
        lr=HYPERPARAMETERS["base_lr"],
        momentum=HYPERPARAMETERS["momentum"],
        dampening=HYPERPARAMETERS["dampening"],
        weight_decay=HYPERPARAMETERS["weight_decay"],
        nesterov=HYPERPARAMETERS["nesterov"],
    )
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    checkpoints = {}
    metrics = {}

    def record(epoch):
        sd = {}
        for layer in net.layers:
            sd[f"{layer.name}.weight"] = layer.weight.detach().clone()
            sd[f"{layer.name}.bias"] = layer.bias.detach().clone()
        checkpoints[epoch] = sd
        tr_loss, tr_err = evaluate(net, xtr, ytr)
        te_loss, te_err = evaluate(net, xte, yte)
        metrics[str(epoch)] = {
            "train_loss": tr_loss,
            "train_err": tr_err,
            "test_loss": te_loss,
            "test_err": te_err,
        }

    if 0 in save_epochs:
        record(0)
    shuffle_gen = torch.Generator().manual_seed(seed)
    batch_size = HYPERPARAMETERS["batch_size"]
    n_batches = len(xtr) // batch_size
    for epoch in range(max_epoch):
        lr = lr_cos(HYPERPARAMETERS["base_lr"], epoch, max_epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        perm = torch.randperm(len(xtr), generator=shuffle_gen)
        iters = n_batches if max_iters_per_epoch is None else min(n_batches, max_iters_per_epoch)
        for ix in range(iters):
            ids = perm[ix * batch_size : (ix + 1) * batch_size]
            xb, yb = xtr[ids], ytr[ids]
            logits = net.forward(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch + 1 in save_epochs:
            record(epoch + 1)
    for layer in net.layers:
        layer.weight.requires_grad_(False)
        layer.bias.requires_grad_(False)
    return {"checkpoints": checkpoints, "metrics": metrics, "net": net, "width": width, "seed": seed}


def save_run(run, out_dir):
    out_dir = Path(out_dir)
    width = int(run["width"])
    seed = int(run["seed"])
    rel = Path(f"w{width:03d}") / f"{seed:06d}.safetensors"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for epoch in sorted(run["checkpoints"]):
        for key, value in run["checkpoints"][epoch].items():
            tensors[f"ep{epoch:03d}.{key}"] = value.detach().cpu().float().contiguous()
    save_file(tensors, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    hp = dict(HYPERPARAMETERS)
    hp["max_epoch"] = max(int(e) for e in run["metrics"])
    hp["save_epochs"] = sorted(int(e) for e in run["metrics"])
    hp["seed"] = seed
    hp["width"] = width
    return {
        "run_id": f"w{width:03d}-{seed:06d}",
        "width": width,
        "seed": seed,
        "n_params": sum(v.numel() for v in run["checkpoints"][max(run["checkpoints"])].values()),
        "hyperparameters": hp,
        "metrics": {k: run["metrics"][k] for k in sorted(run["metrics"], key=int)},
        "file": str(rel),
        "sha256": digest,
        "torch_version": torch.__version__,
    }


def _worker(job):
    out, seed, width, data_root = job
    torch.set_num_threads(1)
    started = time.time()
    data = load_mnist(data_root)
    run = train_run(seed, width, data)
    row = save_run(run, out)
    row["wall_time_sec"] = time.time() - started
    return row


def parse_seeds(text):
    if ":" in text:
        a, b = text.split(":", 1)
        return list(range(int(a), int(b)))
    return [int(x) for x in text.split(",") if x]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--seeds", default="0:200")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--data-root", default=str(Path(__file__).resolve().parent.parent / "data" / "vision_datasets"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    existing = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["run_id"]] = row
    jobs = []
    for seed in parse_seeds(args.seeds):
        path = out / f"w{args.width:03d}" / f"{seed:06d}.safetensors"
        run_id = f"w{args.width:03d}-{seed:06d}"
        if path.exists() and run_id in existing:
            continue
        if path.exists():
            continue
        jobs.append((str(out), seed, args.width, args.data_root))
    rows = []
    if jobs:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(min(args.workers, len(jobs))) as pool:
            rows = pool.map(_worker, jobs)
    for row in rows:
        wall = row.pop("wall_time_sec", None)
        if wall is not None:
            print(json.dumps({"run_id": row["run_id"], "wall_time_sec": wall, "final_test_err": row["metrics"][str(max(int(e) for e in row["metrics"]))]["test_err"]}))
        existing[row["run_id"]] = row
    ordered = [existing[k] for k in sorted(existing)]
    with manifest_path.open("w") as f:
        for row in ordered:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"completed": len(jobs), "total_manifest_rows": len(ordered)}))


if __name__ == "__main__":
    main()
