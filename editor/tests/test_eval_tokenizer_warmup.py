"""run_eval must load Orchestrator's tokenizer before its worker threads start (parallel first imports of transformers can fail)."""
import argparse

import weditor.eval as ev


def test_run_eval_loads_tokenizer_before_thread_pool(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ev, "orchestrator_tokenizer", lambda *a, **k: calls.append("tokenizer"))

    class Pool:
        def __init__(self, max_workers):
            calls.append("pool")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(ev, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(ev, "load_tasks", lambda path: [])
    args = argparse.Namespace(server_url="http://127.0.0.1:1", model="orchestrator-8b", seed=0, tasks="test", concurrency=4, out=str(tmp_path / "out"))
    ev.run_eval(args)
    assert calls == ["tokenizer", "pool"]
    assert (tmp_path / "out" / "summary.json").exists()
