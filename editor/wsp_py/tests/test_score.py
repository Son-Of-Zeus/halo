"""Release inputs, model routing and failure handling for the evaluation command."""

import csv
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import pytest

from editor.wsp_py import compare_summaries, eval_runner, score


def test_pair_checks_each_seed_and_distinguishes_archive_drift(tmp_path):
    ref = Path(__file__).resolve().parents[3] / "competition/artifacts/paired-h200/paired-results.csv"
    base, trained = tmp_path / "base", tmp_path / "trained"
    with ref.open() as stream:
        rows = list(csv.DictReader(stream))
    for folder in (base, trained):
        folder.mkdir()
        for row in rows:
            split, seed = row["split"], int(row["seed"])
            with eval_runner.out_path(folder, split, "reason", seed).open("a") as out:
                episode = {"split": split, "eval_seed": seed, "task_id": row["task_id"],
                           "task_weight_hash": row["weight_hash"]}
                out.write(json.dumps(episode) + "\n")
    compare_summaries.check_pair(base, trained, ref)
    path = eval_runner.out_path(base, "hard", "reason", 0)
    path.write_text(path.read_text().replace(rows[0]["weight_hash"], "changed", 1))
    with pytest.raises(ValueError, match="different initial weights"):
        compare_summaries.check_pair(base, trained, ref)
    (trained / path.name).write_text(path.read_text())
    with pytest.raises(ValueError, match="differs from archived"):
        compare_summaries.check_pair(base, trained, ref)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        compare_summaries.check_pair(base, trained, ref)


def test_release_input_integrity(tmp_path, monkeypatch):
    path = tmp_path / "eval_hard.jsonl"
    path.write_text('{"task_id":"original"}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(score, "INPUTS", (("hard", 1, digest),))
    directory = score.prepare_inputs(tmp_path, tmp_path)
    assert eval_runner.load_rows("hard", None, directory) == [{"task_id": "original"}]
    path.write_text('{"task_id":"replacement"}\n')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        score.prepare_inputs(tmp_path, tmp_path)


def test_base_and_lora_use_different_backbones(tmp_path, monkeypatch):
    base = score.server_command("base", tmp_path, 8000)
    assert base[2] == "nvidia/Nemotron-Orchestrator-8B"
    assert "--enable-lora" not in base
    path = tmp_path / "adapter"
    path.mkdir()
    weights = path / "adapter_model.safetensors"
    weights.write_bytes(b"test adapter")
    monkeypatch.setattr(score, "ADAPTER_SHA256", hashlib.sha256(weights.read_bytes()).hexdigest())
    monkeypatch.setattr(score.subprocess, "run", lambda command, check: None)
    config = path / "adapter_config.json"
    config.write_text(json.dumps({"base_model_name_or_path": score.MERGED, "r": 64, "lora_alpha": 128}))
    trained = score.server_command("trained", tmp_path, 8000)
    assert trained[2] == "Son-Of-Zeus/Nemotron-8B-WSP-SFT-Merged"
    assert trained[trained.index("--lora-modules") + 1] == f"grpo-v4={path}"
    config.write_text(json.dumps({"base_model_name_or_path": base[2]}))
    with pytest.raises(ValueError, match="step-64"):
        score.server_command("trained", tmp_path, 8000)


@pytest.mark.parametrize("stop", ["api_error", "worker_error", "task_build_error"])
def test_incomplete_run_is_rejected(stop):
    summary = {"per_split": {"hard": {"n": 102}, "transfer": {"n": 84}, "modelzoo": {"n": 168}},
               "stop_reasons": {"submit": 354}}
    summary.update(seeds=[0, 1, 2], per_seed={str(i): {"n": 118} for i in range(3)})
    score.verify_summary(summary, [0, 1, 2])
    summary["stop_reasons"] = {stop: 1, "submit": 353}
    with pytest.raises(RuntimeError, match=stop):
        score.verify_summary(summary, [0, 1, 2])
    summary["per_split"]["transfer"]["n"] -= 1
    with pytest.raises(ValueError, match="Incomplete evaluation for transfer"):
        score.verify_summary(summary, [0, 1, 2])


@pytest.mark.parametrize(("flags", "seeds"), [([], [0, 1, 2]), (["--seeds", "7"], [7]), (["--seeds", "4,9"], [4, 9])])
@pytest.mark.parametrize("model", ["base", "trained"])
def test_sampling_seed_cli(tmp_path, monkeypatch, flags, seeds, model):
    monkeypatch.setenv("WSP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(score, "prepare_inputs", lambda data, work: work)
    monkeypatch.setattr(score, "prepare_weights", lambda path, work: tmp_path / "eval_weights.zip")
    monkeypatch.setattr(score, "serving", lambda *args: nullcontext("http://localhost/v1"))

    def run(argv, *, frozen_weights):
        assert frozen_weights == tmp_path / "eval_weights.zip"
        assert argv[argv.index("--seeds") + 1] == ",".join(map(str, seeds))
        return {"per_split": {key: {"n": count * len(seeds)} for key, count, _ in score.INPUTS},
                "seeds": seeds, "per_seed": {str(i): {"n": 118} for i in seeds}, "stop_reasons": {}}

    monkeypatch.setattr(eval_runner, "main", run)
    score.main([model, "--output-dir", str(tmp_path / "out"), *flags])


@pytest.mark.parametrize("value", ["", "1,1", "1,", "-1", "text"])
def test_invalid_seeds_rejected_before_launch(value):
    with pytest.raises(SystemExit) as error:
        score.main(["base", "--seeds", value])
    assert error.value.code == 2


def test_missing_seed_rejected():
    summary = {"per_split": {key: {"n": count} for key, count, _ in score.INPUTS},
               "seeds": [7], "per_seed": {"7": {"n": 117}}}
    with pytest.raises(ValueError, match="requested seeds"):
        score.verify_summary(summary, [7])


def test_weights_must_match_digest(tmp_path, monkeypatch):
    path = tmp_path / "eval_weights.zip"
    path.write_bytes(b"original")
    monkeypatch.setattr(score, "WEIGHTS_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert score.prepare_weights(path, tmp_path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        score.prepare_weights(path, tmp_path)
