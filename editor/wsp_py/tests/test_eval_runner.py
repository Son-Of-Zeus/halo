"""eval_runner end-to-end against an in-process mock of vLLM's /v1/chat/completions.

The mock picks its behaviour from the requested model name and records every request payload, so the
tests can inspect what the runner actually sent (enable_thinking, reasoning in history, seed, ...).
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from editor.wsp_py import eval_runner as ER

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent.parent
JOBS = HERE / "jobs"


def _tc(name, args, cid="call_0", raw=None):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args)}}


def _resp(msg, finish="tool_calls", usage=(500, 20)):
    return {"choices": [{"index": 0, "message": {"role": "assistant", **msg}, "finish_reason": finish}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}}


class Mock:
    def __init__(self):
        self.requests = []
        self.flaky_left = 1
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mock.requests.append(body)
                code, out = mock.reply(body)
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()

    @staticmethod
    def n_asst(body):
        return sum(1 for m in body["messages"] if m["role"] == "assistant")

    def reply(self, body):
        name, k = body["model"], self.n_asst(body)
        if name == "mock-ok":  # real tool calls: run_python, then submit
            if k == 0:
                return 200, _resp({"content": "", "tool_calls": [_tc("run_python", {"code": "print(task_meta.get('layers', 'x'))"})]})
            return 200, _resp({"content": "", "tool_calls": [_tc("submit", {"answer": "layer=net.0 type=negated"}, "call_1")]})
        if name == "mock-refuse":  # scores 1.0 on refusal_impossible
            return 200, _resp({"content": "", "tool_calls": [_tc("submit", {"refuse": True, "reason": "impossible: proved in python"})]})
        if name == "mock-reason":  # reasoning_content in the response; the history must carry it back in reason mode
            if k == 0:
                return 200, _resp({"content": "", "reasoning_content": "THINK-A", "tool_calls": [_tc("run_python", {"code": "print(1)"})]})
            return 200, _resp({"content": "", "reasoning": "THINK-B", "tool_calls": [_tc("submit", {}, "call_1")]})
        if name == "mock-malformed":  # bad JSON, unknown tool, wrong arg type, then a valid submit
            seq = [_tc("run_python", None, raw='{"code": "print(1'), _tc("nope", {}), _tc("run_python", {"code": 5}),
                   _tc("submit", {"bogus": 1})]
            if k < len(seq):
                return 200, _resp({"content": "", "tool_calls": [seq[k]]})
            return 200, _resp({"content": "", "tool_calls": [_tc("submit", {})]})
        if name == "mock-notool":
            return 200, _resp({"content": "I think the answer is 42."}, finish="stop")
        if name == "mock-length":
            return 200, _resp({"content": "blah"}, finish="length")
        if name == "mock-loop":  # never submits
            return 200, _resp({"content": "", "tool_calls": [_tc("run_python", {"code": "print(2)"}, f"c{k}")]})
        if name == "mock-ctx":
            return 400, {"error": {"message": "This model's maximum context length is 40960 tokens. However, you requested 41000"}}
        if name == "mock-400":
            return 400, {"error": {"message": "bad request"}}
        if name == "mock-flaky":
            if self.flaky_left > 0:
                self.flaky_left -= 1
                return 503, {"error": "overloaded"}
            return 200, _resp({"content": "", "tool_calls": [_tc("submit", {})]})
        if name == "mock-bigusage":  # usage says the context is nearly full after the first call
            if k == 0:
                return 200, _resp({"content": "", "tool_calls": [_tc("run_python", {"code": "print(1)"})]}, usage=(39000, 900))
            return 200, _resp({"content": "", "tool_calls": [_tc("submit", {})]})
        return 500, {"error": "unknown mock"}


@pytest.fixture()
def mock():
    m = Mock()
    yield m
    m.close()


def run(mock, out, model, splits="test", limit=1, seeds="0", extra=(), mode="noreason"):
    argv = ["--base-url", mock.url, "--model", model, "--splits", splits, "--output-dir", str(out), "--seeds", seeds,
            "--limit", str(limit), "--mode", mode, "--concurrency", "1", "--retry-delay", "0.01", *extra]
    return ER.main(argv)


def rows_of(out, split="test", mode="noreason", seed=0):
    p = out / f"{split}_{mode}_seed{seed}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()]


# ------------------------------------------------------------------ happy path on all three splits
def test_end_to_end_all_splits_and_summary(mock, tmp_path):
    s = run(mock, tmp_path, "mock-ok", splits="all", limit=2, seeds="0,1")
    assert s["n_episodes"] == 2 * 3 * 2
    for split in ("test", "hard", "transfer"):
        for sd in (0, 1):
            rows = rows_of(tmp_path, split, "noreason", sd)
            assert len(rows) == 2
            for r in rows:
                assert r["stop_reason"] == "submit" and r["submitted"] is True
                assert r["n_turns"] == 2 and r["n_python_calls"] == 1
                roles = [m["role"] for m in r["messages"]]
                assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
                assert 0.0 <= r["reward"] <= 1.0
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["overall"]["n"] == 12
    assert set(saved["per_split"]) == {"test", "hard", "transfer"}
    assert all(f in saved["per_family"]["test"] for f in ["diagnose_corruption", "refusal_impossible"][:1])
    assert saved["stop_reasons"] == {"submit": 12}
    for key in ("tool_error_rate", "python_error_rate", "run_wall_time_sec", "seed_mean_of_means", "task_set_hash_per_split"):
        assert key in saved
    assert saved["tool_error_rate"] == 0.0
    # the request really carried the two-tool schema + sampling params
    req = mock.requests[0]
    assert [t["function"]["name"] for t in req["tools"]] == ["run_python", "submit"]
    assert req["temperature"] == 0.6 and req["seed"] in (0, 1) and req["tool_choice"] == "auto"
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert "repetition_penalty" not in req


def test_transfer_cnn_task_runs_and_is_graded(mock, tmp_path):
    s = run(mock, tmp_path, "mock-ok", splits="transfer", limit=1)
    r = rows_of(tmp_path, "transfer")[0]
    assert r["split"] == "transfer" and r["task_seed"] >= 40000
    assert r["task_weight_hash"] and 0.0 <= r["reward"] < 0.95  # a no-op-ish run must not look solved
    assert s["per_split"]["transfer"]["n"] == 1


def test_real_reward_flows_through_refusal_grader(mock, tmp_path):
    run(mock, tmp_path, "mock-refuse", splits="test", limit=13)
    rows = rows_of(tmp_path)
    ref = [r for r in rows if r["family"] == "refusal_impossible"][0]
    assert ref["reward"] >= 0.95 and ref["solved"] is True
    other = [r for r in rows if r["family"] == "repair_unit"][0]
    assert other["reward"] < 0.95


def test_repetition_penalty_top_k_and_temperature_forwarded(mock, tmp_path):
    run(mock, tmp_path, "mock-ok", extra=["--repetition-penalty", "1.05", "--temperature", "0.3", "--top-k", "20"])
    req = mock.requests[0]
    assert req["repetition_penalty"] == 1.05 and req["temperature"] == 0.3 and req["top_k"] == 20


# ------------------------------------------------------------------ reasoning / thinking mode
def test_reason_mode_sends_enable_thinking_and_reasoning_history(mock, tmp_path):
    run(mock, tmp_path, "mock-reason", mode="reason")
    first, second = mock.requests[0], mock.requests[1]
    assert first["chat_template_kwargs"] == {"enable_thinking": True}
    asst = [m for m in second["messages"] if m["role"] == "assistant"][0]
    assert asst["reasoning_content"] == "THINK-A"  # sent back, as reasoning_content
    r = rows_of(tmp_path, mode="reason")[0]
    assert r["turns"][1]["reasoning"] == "THINK-B"  # the newer `reasoning` response field is read too
    assert r["send_reasoning"] is True


def test_noreason_mode_does_not_send_reasoning_back(mock, tmp_path):
    run(mock, tmp_path, "mock-reason", mode="noreason")
    assert mock.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    asst = [m for m in mock.requests[1]["messages"] if m["role"] == "assistant"][0]
    assert "reasoning_content" not in asst
    r = rows_of(tmp_path)[0]
    assert r["turns"][0]["reasoning"] == "THINK-A"  # still recorded in the trace


def test_send_reasoning_override_is_independent_of_thinking(mock, tmp_path):
    run(mock, tmp_path, "mock-reason", mode="noreason", extra=["--send-reasoning", "1"])
    asst = [m for m in mock.requests[1]["messages"] if m["role"] == "assistant"][0]
    assert asst["reasoning_content"] == "THINK-A"
    assert mock.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


# ------------------------------------------------------------------ edge cases
def test_malformed_tool_json_gives_clean_error_not_crash(mock, tmp_path):
    s = run(mock, tmp_path, "mock-malformed")
    r = rows_of(tmp_path)[0]
    tool_msgs = [m["content"] for m in r["messages"] if m["role"] == "tool"]
    assert "not valid JSON" in tool_msgs[0]
    assert "unknown tool 'nope'" in tool_msgs[1]
    assert "string argument 'code'" in tool_msgs[2]
    assert "unexpected argument" in tool_msgs[3]
    assert r["stop_reason"] == "submit" and r["n_tool_errors"] == 4
    assert s["tool_error_rate"] == 0.8  # 4 bad of 5 calls
    assert r["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"code": "print(1'  # raw kept


def test_no_tool_calls_nudges_then_records_no_tool_calls(mock, tmp_path):
    s = run(mock, tmp_path, "mock-notool")
    r = rows_of(tmp_path)[0]
    assert r["stop_reason"] == "no_tool_calls" and r["submitted"] is False and r["n_turns"] == 3
    users = [m["content"] for m in r["messages"] if m["role"] == "user"]
    assert users[1:] == [ER.NUDGE, ER.NUDGE]
    assert s["stop_reasons"] == {"no_tool_calls": 1}
    assert 0.0 <= r["reward"] <= 1.0  # graded as it stands


def test_truncation_streak_stops(mock, tmp_path):
    run(mock, tmp_path, "mock-length")
    r = rows_of(tmp_path)[0]
    assert r["stop_reason"] == "truncation" and r["n_turns"] == 3
    assert any(m["content"] == ER.TRUNC_NUDGE for m in r["messages"] if m["role"] == "user")


def test_max_turns_grades_current_model(mock, tmp_path):
    run(mock, tmp_path, "mock-loop", extra=["--max-turns", "4"])
    r = rows_of(tmp_path)[0]
    assert r["stop_reason"] == "max_turns" and r["n_turns"] == 4 and r["submitted"] is False
    assert r["n_python_calls"] == 4 and isinstance(r["reward"], float)


def test_context_overflow_http_400(mock, tmp_path):
    run(mock, tmp_path, "mock-ctx")
    r = rows_of(tmp_path)[0]
    assert r["stop_reason"] == "context_overflow" and "maximum context length" in r["error"]
    assert len(mock.requests) == 1  # not retried


def test_context_guard_before_call_and_from_usage(mock, tmp_path):
    run(mock, tmp_path, "mock-ok", extra=["--context-limit", "9000", "--max-output-tokens", "8192", "--context-margin", "0"],
        seeds="0")
    assert rows_of(tmp_path)[0]["stop_reason"] == "context_overflow" and not mock.requests  # guard fired pre-call
    out2 = tmp_path / "b"
    run(mock, out2, "mock-bigusage")
    r = rows_of(out2)[0]
    assert r["stop_reason"] == "context_overflow" and r["n_turns"] == 1 and r["max_prompt_tokens"] == 39000


def test_http_503_retried_but_400_not(mock, tmp_path):
    run(mock, tmp_path, "mock-flaky")
    assert rows_of(tmp_path)[0]["stop_reason"] == "submit" and len(mock.requests) == 2
    out2 = tmp_path / "b"
    n = len(mock.requests)
    run(mock, out2, "mock-400")
    r = rows_of(out2)[0]
    assert r["stop_reason"] == "api_error" and len(mock.requests) == n + 1


def test_connection_refused_is_api_error_not_crash(tmp_path):
    argv = ["--base-url", "http://127.0.0.1:9/v1", "--model", "x", "--splits", "test", "--output-dir", str(tmp_path),
            "--seeds", "0", "--limit", "1", "--concurrency", "1", "--retries", "1", "--retry-delay", "0.01"]
    s = ER.main(argv)
    assert s["stop_reasons"] == {"api_error": 1}


# ------------------------------------------------------------------ resume + concurrency + CLI
def test_resume_skips_completed_rows(mock, tmp_path):
    run(mock, tmp_path, "mock-ok", limit=2, seeds="0")
    n1 = len(mock.requests)
    f = tmp_path / "test_noreason_seed0.jsonl"
    lines = f.read_text().splitlines()
    f.write_text(lines[0] + "\n" + lines[1][:30])  # 2nd row half-written (a killed run)
    s = run(mock, tmp_path, "mock-ok", limit=3, seeds="0", extra=["--resume"])
    assert len(mock.requests) - n1 == 2 * 2  # row 2 re-run + new row 3, 2 requests each; row 1 skipped
    keys = [ER.row_key(r) for r in rows_of(tmp_path)]  # every line parses: the half-written one was dropped
    assert len(keys) == len(set(keys)) == 3
    assert s["overall"]["n"] == 3
    s2 = run(mock, tmp_path, "mock-ok", limit=3, seeds="0", extra=["--resume"])
    assert s2["episodes_run_this_invocation"] == 0


def test_without_resume_old_rows_are_replaced(mock, tmp_path):
    run(mock, tmp_path, "mock-ok", limit=2)
    run(mock, tmp_path, "mock-ok", limit=1)
    assert len(rows_of(tmp_path)) == 1


def test_process_pool_concurrency(mock, tmp_path):
    argv = ["--base-url", mock.url, "--model", "mock-ok", "--splits", "test,hard", "--output-dir", str(tmp_path),
            "--seeds", "0,1", "--limit", "3", "--concurrency", "3"]
    s = ER.main(argv)
    assert s["n_episodes"] == 3 * 2 * 2 and s["stop_reasons"] == {"submit": 12}


def test_cli_defaults():
    a = ER.parse_args(["--output-dir", "x"])
    assert a.base_url == "http://localhost:8000/v1" and a.model == "nvidia/Nemotron-Orchestrator-8B"
    assert a.mode == "noreason" and a.seeds == "0,1,2" and a.max_turns == 15 and a.concurrency == 4
    assert a.temperature == 0.6 and a.splits == "all" and a.resume is False


def test_eval_rows_rebuild_to_the_stored_prompt():
    from editor.wsp_py import tasks as T
    for split in ("test", "hard"):
        for row in ER.load_rows(split, 4):
            assert row["prompt"].startswith(T.make_task(row["family"], row["seed"], row["split"]).prompt)


# ------------------------------------------------------------------ YAML / job-script checks
def _halo_field_names():
    """Field names declared in halo/configs/*.py dataclasses (static AST scan; halo itself needs trl/transformers)."""
    import ast
    names = set()
    for p in (REPO / "halo" / "configs").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
    return names


def test_sft_yaml_parses_and_keys_match_brev_and_halo():
    brev = yaml.safe_load((REPO / "editor/jobs/sft_orchestrator_brev.yaml").read_text())
    cfg = yaml.safe_load((JOBS / "sft_orchestrator_wsp_py.yaml").read_text())
    unknown = set(cfg) - set(brev) - _halo_field_names()
    assert not unknown, unknown
    assert set(cfg) <= set(brev)  # the stricter claim: nothing the proven brev config didn't already use
    for k in ("model_name_or_path", "conversation_field", "tools_field", "assistant_message_template",
              "train_on_completions_only", "use_peft", "lora_target_modules", "bf16", "gradient_checkpointing"):
        assert cfg[k] == brev[k], k
    assert cfg["model_name_or_path"] == "nvidia/Nemotron-Orchestrator-8B"
    assert cfg["dataset"] == ["editor/wsp_py/data/sft_train.jsonl"]
    assert cfg["num_train_epochs"] == 2.0 and cfg["lora_r"] == 64 and cfg["lora_alpha"] == 128
    assert cfg["lr_scheduler_type"] == "cosine" and cfg["warmup_steps"] == 0.1
    assert cfg["learning_rate"] == brev["learning_rate"] == 1e-4
    assert cfg["save_strategy"] == "epoch" and cfg["save_total_limit"] >= 2 and cfg["save_only_model"] is True
    assert cfg["max_length"] == 4096
    # mask_assistant_turns_before_nudge needs packing (Halo help text); our rows carry no nudge
    if cfg.get("mask_assistant_turns_before_nudge"):
        assert cfg["packing"] is True
    assert cfg["output_dir"] != brev["output_dir"]  # never overwrite the weditor checkpoints


def test_sft_yaml_max_length_clears_longest_row():
    man = json.loads((HERE / "data" / "manifest.json").read_text()) if (HERE / "data" / "manifest.json").exists() else None
    if man is None:
        pytest.skip("data/ not built")
    cfg = yaml.safe_load((JOBS / "sft_orchestrator_wsp_py.yaml").read_text())
    assert man["train"]["tokens_est"]["max"] * 2 < cfg["max_length"]  # rows over max_length are DROPPED, so keep 2x headroom


@pytest.mark.parametrize("script", ["run_step2_base_eval.sh", "run_step3_sft_and_eval.sh"])
def test_job_scripts_are_valid_bash_and_not_executed(script):
    import subprocess
    p = JOBS / script
    assert p.exists()
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0
    text = p.read_text()
    assert "modal" not in text.lower()
    assert re.search(r"set -[a-z]*u", text)


def test_step2_script_help_and_dry_run_never_start_vllm():
    import subprocess
    r = subprocess.run(["bash", str(JOBS / "run_step2_base_eval.sh"), "--dry-run"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert "DRY RUN" in r.stdout and "vllm.entrypoints.openai.api_server" in r.stdout
    assert "eval_runner" in r.stdout


def test_step3_script_dry_run_lists_smoke_train_and_eval():
    import subprocess
    r = subprocess.run(["bash", str(JOBS / "run_step3_sft_and_eval.sh"), "all", "--dry-run"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "DRY RUN" in out and "scripts/training/sft.py" in out and "--enable-lora" in out and "eval_runner" in out


def test_cli_module_entrypoint_with_process_pool(mock, tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "editor.wsp_py.eval_runner", "--base-url", mock.url, "--model", "mock-ok",
                        "--splits", "test,transfer", "--limit", "2", "--seeds", "0", "--concurrency", "2",
                        "--output-dir", str(tmp_path)], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "=== wsp_py eval summary ===" in r.stdout
    assert json.loads((tmp_path / "summary.json").read_text())["n_episodes"] == 4


def test_compare_summaries_table(mock, tmp_path):
    from editor.wsp_py import compare_summaries as C
    run(mock, tmp_path / "a", "mock-ok", limit=2)
    run(mock, tmp_path / "b", "mock-refuse", limit=2)
    table = C.table([C.load(str(tmp_path / "a")), C.load(str(tmp_path / "b"))])
    assert "overall mean (solved)" in table and "split test" in table and "diagnose_corruption" in table
    assert "identical task networks across runs: True" in table


def test_sandbox_catches_system_exit():
    from editor.wsp_py.sandbox import Sandbox
    sb = Sandbox({})
    out = sb.run("import sys; sys.exit(0)")
    assert "[stderr]" in out
    assert "SystemExit" in out
