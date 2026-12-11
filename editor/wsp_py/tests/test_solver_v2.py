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


# --------------------------------------------------------------------------- SFT v3 (layer-wise ridge prune_sparsity)

def _run_python_codes(msgs):
    out = []
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "run_python":
                out.append(json.loads(tc["function"]["arguments"])["code"])
    return out


@pytest.mark.parametrize("seed_off", range(6))  # covers both recover (seed % 6 == 0) and non-recover traces
def test_prune_v3_mlp_layerwise_ridge_gradient_free(seed_off):
    task = T.make_task("prune_sparsity", 1000 + seed_off, "train")
    msgs, reward, _n, recover = S2.solve(task)
    assert reward >= 0.95, (seed_off, reward)
    assert not S2.audit_messages(msgs)
    codes = _run_python_codes(msgs)
    edit = [c for c in codes if "argsort" in c]
    assert edit and all("torch.no_grad()" in c and "torch.linalg.solve" in c for c in edit)
    assert not any("Traceback" in m.get("content", "") for m in msgs if m["role"] == "tool")


@pytest.mark.parametrize("i", range(6))
def test_prune_v3_cnn_unfold_layerwise_ridge(i):
    seed = CT.cnn_task_seed("prune_sparsity", i)
    task = CT.make_cnn_train_task("prune_sparsity", seed)
    msgs, reward, _n, recover = S2.solve(task, timeout_s=5)  # real sandbox budget
    assert reward >= 0.95, (seed, reward)
    assert not S2.audit_messages(msgs)
    edit = [c for c in _run_python_codes(msgs) if "argsort" in c]
    assert edit and all("F.unfold" in c and "torch.no_grad()" in c for c in edit)


def test_prune_v3_sparsity_target_is_met_exactly_per_layer():
    task = CT.make_cnn_train_task("prune_sparsity", CT.cnn_task_seed("prune_sparsity", 1))
    S2.solve(task, timeout_s=5)
    target = task.meta["target_sparsity"]
    for k in task.gt["weight_names"]:
        w = task.model.state_dict()[k]
        assert (w == 0).float().mean().item() >= target - 1e-9, k  # uniform per-layer


@pytest.mark.parametrize("fam,gen", [
    ("suppress_class", lambda i: T.make_task("suppress_class", 1000 + i, "train")),
    ("suppress_class", lambda i: CT.make_cnn_train_task("suppress_class", CT.cnn_task_seed("suppress_class", i))),
])
def test_suppress_class_always_sets_large_negative_bias(fam, gen):
    for i in range(6):
        task = gen(i)
        T_ = task.gt["T"]
        msgs, reward, _n, _r = S2.solve(task, timeout_s=8)
        assert reward >= 0.95
        edit = "\n".join(_run_python_codes(msgs))
        assert f"last.bias[{T_}] = -1e9" in edit
        assert f"bias[{T_}].zero_()" not in edit


def test_sft_v3_yaml_matches_v2_settings_and_points_at_v3():
    import yaml
    from pathlib import Path
    jobs = Path(__file__).resolve().parents[1] / "jobs"
    v3 = yaml.safe_load((jobs / "sft_orchestrator_wsp_py_v3.yaml").read_text())
    v2 = yaml.safe_load((jobs / "sft_orchestrator_wsp_py_v2.yaml").read_text())
    assert v3["dataset"] == ["editor/wsp_py/data/sft_v3_train.jsonl"]
    assert v3["output_dir"] == "checkpoints/sft-orchestrator-8b-wsp-py-v3" != v2["output_dir"]
    assert "mask_assistant_turns_before_nudge" not in v3
    for k in v2:
        if k not in ("dataset", "output_dir"):
            assert v3.get(k) == v2[k], k
    assert set(v3) == set(v2)
    assert (v3["lora_r"], v3["lora_alpha"], v3["learning_rate"], v3["num_train_epochs"]) == (64, 128, 1e-4, 2.0)


def test_run_sft_v3_script_is_valid_bash_and_dry_runs():
    import subprocess
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "jobs" / "run_sft_v3.sh"
    assert p.exists()
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0
    text = p.read_text()
    assert "modal" not in text.lower()
    assert "sft_v3_train.jsonl" in text and "sft_orchestrator_wsp_py_v3.yaml" in text
    assert '--output_dir="$CKPT_DIR"' in text
    r = subprocess.run(["bash", str(p), "train", "--dry-run"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert "DRY RUN" in r.stdout and "sft_orchestrator_wsp_py_v3.yaml" in r.stdout
    assert "--output_dir=checkpoints/sft-orchestrator-8b-wsp-py-v3" in r.stdout
