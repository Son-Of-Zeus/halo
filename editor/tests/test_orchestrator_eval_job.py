"""The HF Jobs eval script: SEEDS parsing and the per-seed upload folder."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

JOB = Path(__file__).resolve().parents[1] / "jobs" / "orchestrator_eval.py"


def load_job():
    spec = importlib.util.spec_from_file_location("orchestrator_eval_job", JOB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_seeds(monkeypatch):
    job = load_job()
    monkeypatch.delenv("SEEDS", raising=False)
    assert job.parse_seeds() == [0, 1, 2]
    monkeypatch.setenv("SEEDS", "1")
    assert job.parse_seeds() == [1]
    assert job.parse_seeds("2, 0") == [2, 0]
    with pytest.raises(ValueError):
        job.parse_seeds(" , ")


def test_upload_goes_to_new_per_seed_folder(monkeypatch, tmp_path):
    job = load_job()
    monkeypatch.setattr(job, "ROOT", tmp_path)
    (tmp_path / "results" / "eval_seed1").mkdir(parents=True)
    (tmp_path / "results" / "eval_seed1" / "summary.json").write_text("{}")
    (tmp_path / "vllm.log").write_text("log")
    calls = []

    class Api:
        def whoami(self):
            return {"name": "someone"}

        def create_repo(self, *a, **k):
            pass

        def upload_folder(self, **k):
            calls.append(("folder", k["folder_path"], k["path_in_repo"]))

        def upload_file(self, **k):
            calls.append(("file", k["path_or_fileobj"], k["path_in_repo"]))

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    assert job.upload_results([1]) == "someone/halo-weditor-eval-results"
    assert calls == [
        ("folder", str(tmp_path / "results" / "eval_seed1"), "orchestrator-eval-h200/seed1"),
        ("file", str(tmp_path / "vllm.log"), "orchestrator-eval-h200/seed1/vllm.log"),
    ]
    assert not any(c[2].startswith("orchestrator-eval/") for c in calls)


def test_upload_dir_env_selects_a_new_folder(monkeypatch):
    job = load_job()
    monkeypatch.delenv("UPLOAD_DIR", raising=False)
    assert job.UPLOAD_DIR == "orchestrator-eval-h200"
    monkeypatch.setenv("UPLOAD_DIR", "orchestrator-eval-h200-noreason")
    job = load_job()
    assert job.UPLOAD_DIR == "orchestrator-eval-h200-noreason"
    monkeypatch.setenv("UPLOAD_DIR", "  ")
    assert load_job().UPLOAD_DIR == "orchestrator-eval-h200"
