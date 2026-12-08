"""--model-id: the `model` field of the chat request is the LoRA name; the default stays the config's model_id.
Also the SFT eval summary helper (jobs/eval_sft_summary.py)."""
import argparse
import importlib.util
import json
from pathlib import Path

import httpx

import weditor.eval as ev
from weditor.llm import ChatClient
from weditor.models import get_model


def _run_eval_capture_cfg(monkeypatch, tmp_path, **extra):
    seen = {}
    monkeypatch.setattr(ev, "orchestrator_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(ev, "load_tasks", lambda path: ["t"])
    monkeypatch.setattr(ev, "one", lambda task, cfg, seed: seen.setdefault("cfg", cfg) and {"task_id": "t", "reward": 1.0})
    args = argparse.Namespace(server_url="http://127.0.0.1:1", model="orchestrator-8b", seed=0, tasks="test", concurrency=1, out=str(tmp_path / "out"), **extra)
    ev.run_eval(args)
    return seen["cfg"]


def test_default_model_id_is_unchanged(monkeypatch, tmp_path):
    assert _run_eval_capture_cfg(monkeypatch, tmp_path).model_id == "nvidia/Nemotron-Orchestrator-8B"
    assert _run_eval_capture_cfg(monkeypatch, tmp_path, model_id=None).model_id == "nvidia/Nemotron-Orchestrator-8B"


def test_model_id_override_changes_only_model_id(monkeypatch, tmp_path):
    cfg = _run_eval_capture_cfg(monkeypatch, tmp_path, model_id="ep3")
    base = get_model("orchestrator-8b")
    assert cfg.model_id == "ep3"
    assert (cfg.name, cfg.api, cfg.max_output_tokens) == (base.name, base.api, base.max_output_tokens)
    assert get_model("orchestrator-8b").model_id == "nvidia/Nemotron-Orchestrator-8B"  # the shared config is untouched


def test_request_carries_the_lora_name():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}})

    cfg = get_model("orchestrator-8b")
    import dataclasses

    client = ChatClient(dataclasses.replace(cfg, model_id="ep2"), transport=httpx.MockTransport(handler))
    client.complete([{"role": "user", "content": "hi"}], "ep")
    assert sent[0]["model"] == "ep2"


def _load_summary():
    path = Path(__file__).resolve().parents[1] / "jobs" / "eval_sft_summary.py"
    spec = importlib.util.spec_from_file_location("eval_sft_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root, model, mode, seed, rewards):
    d = root / f"{model}_{mode}" / f"seed{seed}"
    d.mkdir(parents=True)
    with (d / "rows.jsonl").open("w") as f:
        for i, r in enumerate(rewards):
            f.write(json.dumps({"task_id": f"t{i}", "reward": r, "category": "repair", "subtype": "negate", "stop_reason": "submit"}) + "\n")


def test_summary_counts_solved_and_means(tmp_path):
    mod = _load_summary()
    _write(tmp_path, "ep3", "reasoning", 0, [1.0, 0.0, 0.95, 0.5])
    _write(tmp_path, "ep3", "reasoning", 1, [0.0, 0.0, 0.0, 0.0])
    _write(tmp_path, "base", "noreason", 0, [0.9])
    s = mod.summarize(mod.collect(tmp_path)[("ep3", "reasoning")])
    assert s["episodes"] == 8 and s["solved"] == 2
    assert abs(s["mean_reward"] - (1.0 + 0.95 + 0.5) / 8) < 1e-9
    assert s["per_seed_n"] == {0: 4, 1: 4}
    text = mod.render(tmp_path)
    lines = text.splitlines()
    assert lines[1].startswith("base") and lines[2].startswith("ep3")  # base first
    assert "2/8" in lines[2] and "1/1" in lines[1]
    assert mod.render(tmp_path / "nothing").startswith("no results")
