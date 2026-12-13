"""Load a published evaluation instance without changing the fresh task generator."""

import csv
import io
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import networks
from .eval_runner import build_task

REFERENCE = Path(__file__).resolve().parents[2] / "competition/artifacts/paired-h200/paired-results.csv"


@lru_cache(maxsize=1)
def reference_hashes():
    expected = {}
    with REFERENCE.open() as stream:
        for row in csv.DictReader(stream):
            key = row["split"], row["task_id"]
            if expected.setdefault(key, row["weight_hash"]) != row["weight_hash"]:
                raise ValueError(f"Inconsistent archived hashes for {key}")
    return expected


def build_frozen_task(split, row, archive):
    task_id = row["task_id"]
    expected = reference_hashes()[split, task_id]
    states = {}
    with zipfile.ZipFile(archive) as outer, np.load(
        io.BytesIO(outer.read(task_id + ".npz")), allow_pickle=False
    ) as tensors:
        for name in tensors.files:
            group, key = name.split("/")
            states.setdefault(group, {})[key] = torch.from_numpy(tensors[name])

    # Use clean states before the generator computes reference accuracies and
    # grading thresholds. Some tasks train more than one network in sequence.
    clean = [states[name] for name in sorted(states) if name.startswith("clean")]
    token = networks.frozen_states.set({"clean": clean, "initial": states["initial"]})
    try:
        task = build_task(split, row)
    finally:
        networks.frozen_states.reset(token)
    if clean:
        raise ValueError(f"Unused reference networks for {task_id}")
    task.model.load_state_dict(states["initial"])
    if split == "hard":
        task.probe_x, task.probe_y = states["probe"]["x"], states["probe"]["y"]
    for name in task.extra_env:
        task.extra_env[name] = states[name]
    if task.weight_hash() != expected:
        raise ValueError(f"Archived weight hash mismatch for {task_id}")
    return task
