"""Unit tests for the gradient-free solver_v2 + CNN train tasks."""
from __future__ import annotations

import json
import re

import pytest
import torch

from editor.wsp_py import cnn_tasks as CT
from editor.wsp_py import solver_v2 as S2
from editor.wsp_py import tasks as T
from editor.wsp_py.solver import SYSTEM as SYSTEM_V1


BANNED = ("torch.optim", ".backward(", "requires_grad", "sys.exit")


def test_system_prompt_identical_to_v1():
    assert S2.SYSTEM == SYSTEM_V1


@pytest.mark.parametrize("fam", T.FAMILIES)
def test_mlp_solver_v2_reaches_reward(fam):
    task = T.make_task(fam, 1000 + T.FAMILIES.index(fam), "train")
    msgs, reward, nturns, recover = S2.solve(task)
    assert reward >= 0.95, (fam, reward)
    assert not S2.audit_messages(msgs)
    # every assistant run_python body is free of banned patterns
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            args = tc["function"]["arguments"]
            for b in BANNED:
                assert b not in args, (fam, b)


@pytest.mark.parametrize("fam", CT.CNN_TRAIN_FAMILIES)
def test_cnn_train_solver_v2_reaches_reward(fam):
    seed = CT.cnn_task_seed(fam, 0)
    task = CT.make_cnn_train_task(fam, seed)
    assert isinstance(task.model.net, torch.nn.Sequential)
    msgs, reward, nturns, recover = S2.solve(task, timeout_s=8)
    assert reward >= 0.95, (fam, reward)
    assert not S2.audit_messages(msgs)


def test_gradient_free_audit_helper_flags_banned_strings():
    fake = [{
        "role": "assistant",
        "tool_calls": [{
            "function": {"name": "run_python", "arguments": json.dumps({"code": "torch.optim.Adam(model.parameters())\nloss.backward()"})},
        }],
    }]
    hits = S2.audit_messages(fake)
    assert "torch.optim" in hits and ".backward(" in hits


def test_cnn_seed_range_disjoint():
    assert CT.CNN_TRAIN_SEEDS[0] >= 80000
    assert CT.CNN_TRAIN_SEEDS[0] > T.TRAIN_SEEDS[1]
    assert CT.CNN_TRAIN_SEEDS[0] > 59999  # above modelzoo


def test_sft_v2_yaml_points_at_v2_dataset_and_distinct_output():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "jobs" / "sft_orchestrator_wsp_py_v2.yaml").read_text())
    assert cfg["dataset"] == ["editor/wsp_py/data/sft_v2_train.jsonl"]
    assert "v2" in cfg["output_dir"]
    assert "wsp-py-v2" in cfg["output_dir"] or cfg["output_dir"].endswith("wsp-py-v2")
    v1 = yaml.safe_load((Path(__file__).resolve().parents[1] / "jobs" / "sft_orchestrator_wsp_py.yaml").read_text())
    assert cfg["output_dir"] != v1["output_dir"]
    assert cfg["dataset"] != v1["dataset"]


def test_run_sft_v2_script_is_valid_bash():
    import subprocess
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "jobs" / "run_sft_v2.sh"
    assert p.exists()
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0
    text = p.read_text()
    assert "modal" not in text.lower()
    assert "sft_v2_train.jsonl" in text
    r = subprocess.run(["bash", str(p), "train", "--dry-run"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert "DRY RUN" in r.stdout and "sft_orchestrator_wsp_py_v2.yaml" in r.stdout
