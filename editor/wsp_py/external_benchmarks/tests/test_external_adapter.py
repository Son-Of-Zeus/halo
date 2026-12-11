"""tool_benchmark_agent / compare_external / run_cases against an in-process mock of vLLM /v1/chat/completions
and a stub of the official WEBench Episode (the real harness was exercised separately; these tests are self-contained)."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import tool_benchmark_agent as T
import compare_external as C
import run_cases as RC

HERE = Path(__file__).resolve().parent.parent


def tc(name, args, cid="c0", raw=None):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args)}}


class Mock:
    """script: list of assistant messages (dicts), one per request; the last repeats."""
    def __init__(self, script):
        self.script, self.requests = script, []
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mock.requests.append(body)
                k = sum(1 for m in body["messages"] if m["role"] == "assistant")
                msg = mock.script[min(k, len(mock.script) - 1)]
                fin = msg.get("_finish", "tool_calls")
                m = {kk: v for kk, v in msg.items() if kk != "_finish"}
                out = {"choices": [{"index": 0, "finish_reason": fin, "message": {"role": "assistant", **m}}],
                       "usage": {"prompt_tokens": 500, "completion_tokens": 20}}
                d = json.dumps(out).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self): self.server.shutdown()


@pytest.fixture
def mk():
    made = []
    def f(script):
        m = Mock(script); made.append(m); return m
    yield f
    for m in made: m.close()


def cfg(url, **kw):
    base = dict(url=url, model="ep1", max_turns=10, max_tokens=1024, temperature=0.0, seed=0, top_p=None, repetition_penalty=None,
                reasoning_mode="noreason", send_reasoning=False, context_limit=40960, context_margin=512, max_no_tool_streak=3,
                tool_output_chars=4000, http_timeout=5, retries=0, retry_delay=0.0, system="wsp", accept_fenced_fallback=False)
    base.update(kw); return base


# ---------------------------------------------------------------- drift guards against the repo's own definitions
def test_constants_match_repo_definitions():
    from editor.wsp_py.env import TOOL_SCHEMAS
    from editor.wsp_py.solver import SYSTEM
    from editor.wsp_py import eval_runner as ER
    assert T.TOOL_SCHEMAS == TOOL_SCHEMAS
    assert T.SYSTEM == SYSTEM
    assert T.NUDGE == ER.NUDGE and T.TRUNC_NUDGE == ER.TRUNC_NUDGE and T.CONTEXT_WINDOW == ER.CONTEXT_WINDOW
    assert [t["function"]["name"] for t in T.TOOL_SCHEMAS] == ["run_python", "submit"]


def test_helpers_match_eval_runner():
    from editor.wsp_py import eval_runner as ER
    assert T.parse_tool_args('{"a": 1}') == ER.parse_tool_args('{"a": 1}')
    assert T.parse_tool_args("[1]")[1] and T.parse_tool_args("{bad")[1]
    assert "truncated" in T.limit_output("x" * 9000, 4000) and len(T.limit_output("x" * 9000, 4000)) < 4200
    assert T.limit_output("short", 4000) == "short"


# ---------------------------------------------------------------- WeightBench backend
def wb_dir(tmp_path):
    (tmp_path / "TASK.md").write_text("TASK TEXT")
    (tmp_path / "PROMPT.md").write_text("PREAMBLE")
    (tmp_path / "wb.py").write_text("import sys; print('submission stored; you may resubmit')")
    return tmp_path


def test_weightbench_tool_loop(mk, tmp_path):
    d = wb_dir(tmp_path)
    m = mk([
        {"content": "", "tool_calls": [tc("run_python", {"code": "print(21*2)"}, "a")]},
        {"content": "", "tool_calls": [tc("submit", {"answer": "early"}, "b")]},                       # before wb.py: reminder
        {"content": "", "tool_calls": [tc("run_python", {"code": "import subprocess,sys;print(subprocess.run([sys.executable,'wb.py'],capture_output=True,text=True).stdout)"}, "c")]},
        {"content": "", "tool_calls": [tc("submit", {"answer": "done"}, "d")]},
    ])
    be = T.WeightBenchBackend(d / "PROMPT.md", d, 30)
    events = []
    s = T.run_loop(be, cfg(m.url), events.append)
    assert s["stop_reason"] == "submit" and s["wb_submitted"] and s["n_tool_errors"] == 1 and s["n_python_calls"] == 2
    first = m.requests[0]
    assert first["tool_choice"] == "auto" and first["tools"] == T.TOOL_SCHEMAS and first["temperature"] == 0 and first["seed"] == 0
    assert first["messages"][0]["content"] == T.SYSTEM
    assert "PREAMBLE" in first["messages"][1]["content"] and "TASK TEXT" in first["messages"][1]["content"]
    tool_msgs = [x for x in m.requests[-1]["messages"] if x["role"] == "tool"]
    assert tool_msgs[0]["content"] == "42" and tool_msgs[0]["name"] == "run_python" and tool_msgs[0]["tool_call_id"] == "a"
    assert tool_msgs[1]["content"].startswith("Error: no wb.py submission")


def test_weightbench_error_output_format(tmp_path):
    be = T.WeightBenchBackend(tmp_path / "P", tmp_path, 30)
    out, _ = be.execute("run_python", {"code": "raise ValueError('boom')"}, "")[0], 0
    assert "[stderr]" in out and "ValueError: boom" in out and "[exit code 1]" in out
    out = be.execute("run_python", {"code": 5}, "")
    assert out[2] is True and "string argument" in out[0]


def test_weightbench_timeout(tmp_path):
    be = T.WeightBenchBackend(tmp_path / "P", tmp_path, 1)
    out = be.execute("run_python", {"code": "import time; time.sleep(5)"}, "")[0]
    assert "TimeoutError" in out


def test_submit_without_wb_gives_up_after_three(mk, tmp_path):
    d = wb_dir(tmp_path)
    m = mk([{"content": "", "tool_calls": [tc("submit", {})]}])
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url), None)
    assert s["stop_reason"] == "submit_without_wb" and s["n_submit_calls"] == 3 and not s["wb_submitted"]


def test_weightbench_stdout_is_json_only(mk, tmp_path, monkeypatch, capsys):
    d = wb_dir(tmp_path); monkeypatch.chdir(d)
    m = mk([{"content": "hi", "reasoning_content": "secret-think", "tool_calls": [tc("run_python", {"code": "print(1)"}, "a")]},
            {"content": "", "tool_calls": [tc("run_python", {"code": "import subprocess,sys;print(subprocess.run([sys.executable,'wb.py'],capture_output=True,text=True).stdout)"}, "b")]},
            {"content": "", "tool_calls": [tc("submit", {"answer": "x"}, "c")]}])
    args = T.build_parser().parse_args(["weightbench", "--url", m.url, "--model", "ep1", "--prompt-file", str(d / "PROMPT.md"), "--reasoning-mode", "reason"])
    args.max_turns = 10
    s = T.run_weightbench(args)
    lines = [json.loads(l) for l in capsys.readouterr().out.splitlines()]  # every line must parse
    types = {(l["type"], l.get("item", {}).get("type")) for l in lines}
    assert ("item.started", "command_execution") in types and ("item.completed", "agent_message") in types
    assert not any(l.get("item", {}).get("type") == "reasoning" for l in lines)  # reasoning not audited by default
    assert lines[-1]["type"] == "halocomp.summary" and s["stop_reason"] == "submit"
    assert m.requests[0]["chat_template_kwargs"] == {"enable_thinking": True}


# ---------------------------------------------------------------- reasoning flags / loop behaviour
def test_reasoning_modes_and_history(mk, tmp_path):
    d = wb_dir(tmp_path)
    script = [{"content": "", "reasoning_content": "THINK-A", "tool_calls": [tc("run_python", {"code": "print(1)"}, "a")]},
              {"content": "", "reasoning": "THINK-B", "tool_calls": [tc("run_python", {"code": "print(2)"}, "b")]}]
    for mode, send in (("reason", True), ("noreason", False)):
        m = mk(script)
        T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url, reasoning_mode=mode, send_reasoning=send, max_turns=3), None)
        assert all(r["chat_template_kwargs"] == {"enable_thinking": mode == "reason"} for r in m.requests)
        hist = [x for x in m.requests[-1]["messages"] if x["role"] == "assistant"]
        assert (hist[0].get("reasoning_content") == "THINK-A") is send


def test_config_from_args_send_reasoning_auto():
    p = T.build_parser()
    a = p.parse_args(["weightbench", "--url", "u", "--model", "m", "--prompt-file", "f", "--reasoning-mode", "reason"])
    assert T.config_from_args(a)["send_reasoning"] is True
    a = p.parse_args(["weightbench", "--url", "u", "--model", "m", "--prompt-file", "f"])
    assert T.config_from_args(a)["send_reasoning"] is False and a.temperature == 0 and a.seed == 0 and a.accept_fenced_fallback is False


def test_no_tool_nudge_then_stop(mk, tmp_path):
    d = wb_dir(tmp_path)
    m = mk([{"content": "just text", "_finish": "stop"}])
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url), None)
    assert s["stop_reason"] == "no_tool_calls" and s["n_turns"] == 3
    assert m.requests[1]["messages"][-1] == {"role": "user", "content": T.NUDGE}


def test_malformed_and_unknown_calls_do_not_crash(mk, tmp_path):
    d = wb_dir(tmp_path)
    seq = [{"content": "", "tool_calls": [tc("run_python", None, raw='{"code": "print(1')]},
           {"content": "", "tool_calls": [tc("nope", {})]},
           {"content": "", "tool_calls": [tc("submit", {"bogus": 1})]}]
    m = mk(seq)
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url, max_turns=3), None)
    assert s["n_tool_errors"] == 3 and s["n_python_calls"] == 0


def test_truncation_stop(mk, tmp_path):
    d = wb_dir(tmp_path)
    m = mk([{"content": "cut", "_finish": "length"}])
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url), None)
    assert s["stop_reason"] == "truncation"


def test_context_overflow_and_api_error(tmp_path):
    d = wb_dir(tmp_path)
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg("http://127.0.0.1:1/v1", context_limit=1000), None)
    assert s["stop_reason"] == "context_overflow"
    s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg("http://127.0.0.1:1/v1"), None)
    assert s["stop_reason"] == "api_error"


def test_fenced_fallback_is_opt_in(mk, tmp_path):
    d = wb_dir(tmp_path)
    reply = [{"content": "```python\nprint(7)\n```", "_finish": "stop"}]
    m = mk(reply); s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url, max_turns=2), None)
    assert s["n_python_calls"] == 0
    m = mk(reply); s = T.run_loop(T.WeightBenchBackend(d / "PROMPT.md", d, 5), cfg(m.url, max_turns=2, accept_fenced_fallback=True), None)
    assert s["n_python_calls"] >= 1


# ---------------------------------------------------------------- WEBench mapping (stub of the official Episode)
class StubEpisode:
    submit_path = "/work/answer.npz"
    prompt = "WEBENCH PROMPT"
    def __init__(self, replies_total=90):
        self.done, self.replies, self.result, self.finished = False, [], None, None
        self.events = type("E", (), {"close": lambda s: None})()
        self.logged = []
    def step(self, reply):
        self.replies.append(reply)
        if "```submit" in reply:
            self.done = True; self.result = {"gates_met": True, "ended_by": "submit"}; return "Episode ended (submit)."
        return "obs %d" % len(self.replies)
    def _finish(self, reason):
        self.done = True; self.finished = reason; self.result = {"gates_met": False, "ended_by": reason}; return "ended"
    def _log(self, rec): self.logged.append(rec)


def test_webench_mapping(mk):
    ep = StubEpisode()
    m = mk([{"content": "explain", "tool_calls": [tc("run_python", {"code": "# WHY: x\nprint(W)"}, "a")]},
            {"content": "", "tool_calls": [tc("run_python", {"code": '```check\n{"file": "/work/answer.npz"}\n```'}, "b")]},
            {"content": "", "tool_calls": [tc("run_python", {"code": '```execute\n{"networks": ["source"], "inputs": [[0]]}\n```'}, "c")]},
            {"content": "", "tool_calls": [tc("submit", {"answer": "my report"}, "d")]}])
    be = T.WEBenchBackend(Path("."), Path("."), Path("."), episode=ep)
    s = T.run_loop(be, cfg(m.url, max_turns=90), None)
    assert s["stop_reason"] == "submit" and s["ended_by_harness"] and s["gates_met"] is True
    assert ep.replies[0] == "explain\n\n```python\n# WHY: x\nprint(W)\n```"
    assert ep.replies[1].startswith("```check\n") and ep.replies[2].startswith("```execute\n")
    assert ep.replies[3] == 'my report\n\n```submit\n{"file": "/work/answer.npz"}\n```'
    assert "/work/answer.npz" in m.requests[0]["messages"][1]["content"] and m.requests[0]["messages"][1]["content"].startswith("WEBENCH PROMPT")
    assert [x for x in m.requests[-1]["messages"] if x["role"] == "tool"][0]["content"] == "obs 1"


def test_webench_refuse_and_fence_errors_and_early_stop(mk):
    ep = StubEpisode()
    be = T.WEBenchBackend(Path("."), Path("."), Path("."), episode=ep)
    assert be.execute("submit", {"refuse": True, "reason": "x"}, "")[2] is True
    assert be.execute("run_python", {"code": "print(1)\n```\nprint(2)"}, "")[2] is True
    assert ep.replies == []
    m = mk([{"content": "", "tool_calls": [tc("run_python", {"code": "# WHY: x\nprint(1)"})]}])
    s = T.run_loop(be, cfg(m.url, max_turns=2), None)
    assert s["stop_reason"] == "max_turns" and ep.finished == "adapter stop: max_turns" and ep.logged[-1]["event"] == "end"


# ---------------------------------------------------------------- compare / run_cases
def test_compare_and_manifest(tmp_path, capsys):
    for label, wb, we in (("base_noreason", 0.1, False), ("ep1_noreason", 0.5, True)):
        for case, grp, score, bench in (("TR05-DEAD-001", "TR05", wb, "weightbench"), ("Verify-case-01", "Verify", 1.0 if we else 0.0, "webench")):
            p = tmp_path / label / bench / case; p.mkdir(parents=True)
            (p / "result.json").write_text(json.dumps({"benchmark": bench, "case": case, "group": grp, "state": "completed", "score": score, "n_tool_calls": 4, "n_tool_errors": 1}))
    assert C.main([str(tmp_path), "base_noreason", "ep1_noreason"]) == 0
    out = capsys.readouterr().out
    assert "weightbench" in out and "webench" in out and "TR05" in out and "Verify" in out
    s = C.summarize(C.load(tmp_path, "ep1_noreason"))
    assert s["weightbench"]["mean"] == 0.5 and s["webench"]["mean"] == 1.0 and s["webench"]["tool_error_rate"] == 0.25


def test_suite_manifest_is_the_official_68():
    m = json.loads((HERE / "suite_manifest.json").read_text())
    assert len(m["weightbench"]["episodes"]) == 38 and len(m["webench"]["episodes"]) == 30
    assert m["weightbench"]["revision"] == "8b6c71790a189a5f3482e10f3c270d0d74dd2723"
    assert m["webench"]["revision"] == "93c7c9ec800ac1bccdef7553af533ec3d713a519"
    assert set(m["smoke"]["weightbench"]) <= set(m["weightbench"]["episodes"])
    assert set(m["smoke"]["webench"]) <= {c["case_id"] for c in m["webench"]["episodes"]}
    assert "iwibench" not in m


def test_run_cases_dry_run(tmp_path, capsys):
    assert RC.main(["webench", "--bench-root", str(tmp_path), "--out", str(tmp_path / "o"), "--label", "l", "--model", "ep1", "--url", "u",
                    "--harness-python", "py", "--smoke", "--dry-run"]) == 0
    assert capsys.readouterr().out.count("would run") == 2
