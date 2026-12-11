"""wsp_py GRPO v3: sandbox thread-safety, reward rules, the Halo 1.3.0 adapter, the task pool and the launch config.

CPU only. Halo's GPU stack is not installed on this box, so the adapter test imports the REAL Halo environment modules
(environment_base, native_tool_use, registry, ...) in a subprocess with third-party roots stubbed, and the YAML is
checked by reading the Halo 1.3.0 / trl / transformers config dataclasses with ``ast``.
"""
from __future__ import annotations

import ast
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from editor.wsp_py import grpo_episode as GE
from editor.wsp_py import grpo_tasks as GT
from editor.wsp_py.env import TOOL_SCHEMAS
from editor.wsp_py.grpo_sandbox import SubprocessSandbox, write_bundle

ROOT = Path(__file__).resolve().parents[3]
WSP = ROOT / "editor" / "wsp_py"
YAML_PATH = WSP / "jobs" / "grpo_orchestrator_wsp_py_v3.yaml"
SCHEMA_SRC = Path(os.environ.get("HALO_SCHEMA_SRC", "/workspace/grpo_wsp_py/schema_src"))
DEAD_CODE = (
    "seq=[m for m in model.modules() if isinstance(m, torch.nn.Sequential)][0]\n"
    "h=torch.relu(seq[0](probe_x))\n"
    "print([i for i in range(h.shape[1]) if h[:, i].max() <= 0])"
)


def _dead_task(i: int = 0, kind: str = "mlp"):
    fam = "find_dead_neurons"
    return fam, GT.task_seed(fam, i), kind


def _solve_dead(ep: GE.WspEpisode) -> str:
    ep.begin_turn()
    out = ep.run_python(DEAD_CODE)
    ep.end_turn()
    return out.strip().splitlines()[-1]


# ----------------------------------------------------------------------------------------------------- sandbox
def test_sandbox_concurrent_episodes_isolated_no_sigalrm():
    before = signal.getsignal(signal.SIGALRM)
    tasks = [_dead_task(i) for i in range(6)]

    def episode(args):
        fam, seed, kind = args
        ep = GE.WspEpisode(fam, seed, kind, timeout_s=3, grace_s=2)
        try:
            assert threading.current_thread() is not threading.main_thread()
            ep.run_python(f"MARK = {seed}\nwith torch.no_grad():\n    list(model.parameters())[0].mul_(0)")
            persisted = ep.run_python("print(MARK, float(list(model.parameters())[0].abs().sum()))")
            timeout_out = ep.run_python("while True: pass") if seed % 2 == 0 else ""
            after = ep.run_python("print(MARK)")
            return seed, persisted, timeout_out, after
        finally:
            ep.close()

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(episode, tasks))
    for seed, persisted, timeout_out, after in results:
        assert persisted.split() == [str(seed), "0.0"]          # own marker + own edit only
        if seed % 2 == 0:
            assert "TimeoutError" in timeout_out and timeout_out.startswith("[stderr]")
        assert after.strip() == str(seed)                        # survives the timeout with state intact
    assert signal.getsignal(signal.SIGALRM) == before            # no SIGALRM handler installed anywhere


def test_sandbox_hard_crash_restarts_pristine(tmp_path):
    fam, seed, kind = _dead_task(1)
    task = GT.build_task(fam, seed, kind)
    sb = SubprocessSandbox(write_bundle(GT.public_bundle(task), tmp_path), timeout_s=2, grace_s=1)
    try:
        sb.run("X = 1")
        out = sb.run("import os; os._exit(7)")
        assert "[stderr]" in out and "reset" in out and sb.restarts == 1
        assert "NameError" in sb.run("print(X)")
        assert sb.run("print(torch.is_grad_enabled())").strip() == "False"
        assert "EOFError" in sb.run("input()")                  # stdin can never eat protocol messages
    finally:
        sb.close()


def test_sandbox_env_has_no_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_should_not_leak")
    fam, seed, kind = _dead_task(2)
    task = GT.build_task(fam, seed, kind)
    sb = SubprocessSandbox(write_bundle(GT.public_bundle(task), tmp_path))
    try:
        assert sb.run("import os; print(os.environ.get('HF_TOKEN'))").strip() == "None"
    finally:
        sb.close()


# ----------------------------------------------------------------------------------------------------- reward
def test_reward_valid_solution():
    ep = GE.WspEpisode(*_dead_task(3))
    try:
        ans = _solve_dead(ep)
        out = json.loads(ep.submit(answer=ans))
        assert out["submitted"] and out["score"] == 1.0
        r = ep.final_result()
        assert r["reward"] == 1.0 and r["verifier"] == 1.0 and r["python_error_turns"] == 0
        assert ep.run_python("print(1)") == GE.ALREADY_SUBMITTED
    finally:
        ep.close()


def test_reward_failing_solution():
    ep = GE.WspEpisode(*_dead_task(4))
    try:
        ep.submit(answer="[0]")
        r = ep.final_result()
        assert r["verifier"] < 0.5 and r["reward"] == pytest.approx(r["verifier"])
    finally:
        ep.close()


@pytest.mark.parametrize("cheat", [
    "w = torch.zeros(3, requires_grad=True)",
    "opt = torch.optim.SGD([torch.zeros(1)], lr=0.1)",
    "loss = model(probe_x).sum()\nloss.backward()",
    "from torch import optim",
    "loss = model(probe_x).sum()\nloss.backward ()",
    'getattr(loss, "backward")()',
    "g = torch.autograd.grad",
    "with torch.enable_grad():\n    pass",
])
def test_reward_gradient_cheat_is_hard_zero(cheat):
    ep = GE.WspEpisode(*_dead_task(5))
    try:
        ans = _solve_dead(ep)
        ep.begin_turn(); ep.run_python(cheat); ep.end_turn()
        ep.submit(answer=ans)
        r = ep.final_result()
        assert r["verifier"] == 1.0 and r["reward"] == 0.0 and r["banned_tokens"]
    finally:
        ep.close()


@pytest.mark.parametrize("code", [
    "from torch import optim", "import torch.optim as O", "loss.backward ()", "loss .backward()",
    'getattr(loss, "backward")()', "getattr(loss, 'backward')()", 'getattr(torch, "optim")',
    "torch.autograd.backward(loss)", "o = RMSprop(model.parameters())", "LBFGS(model.parameters())",
    "AdamW(model.parameters())", "torch.set_grad_enabled(True)", "p.requires_grad_(True)", "p.requires_grad = True",
    "opt.zero_grad()", "def f(:\n  loss.backward ()",
])
def test_tightened_detector_catches_gradient_tricks(code):
    assert GE.find_banned(code), code


@pytest.mark.parametrize("code", [
    "with torch.no_grad():\n    h = torch.relu(model.net[0](probe_x))",
    "for p in model.parameters():\n    p.requires_grad_(False)",
    "p.requires_grad = False",
    "# Adam optimizer is banned; use closed-form ridge\nx = 1",
    "loss = torch.nn.functional.cross_entropy(model(probe_x), probe_y)\nprint(loss.item())",
    "note = 'never call loss.backward() or torch.optim'\nprint(note)",
    "torch.set_grad_enabled(False)",
    "with torch.inference_mode():\n    pass",
])
def test_tightened_detector_allows_harmless_code(code):
    assert GE.find_banned(code) == [], (code, GE.find_banned(code))


def test_tightened_detector_zero_false_positives_on_sft_v3():
    sft = WSP / "data" / "sft_v3_train.jsonl"
    if not sft.exists():
        pytest.skip("sft_v3_train.jsonl not present")
    rows = [json.loads(l) for l in sft.read_text().splitlines() if l.strip()]
    assert len(rows) == 885
    flagged = []
    for r in rows:
        for m in r["prompt"]:
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", tc)
                if f.get("name") == "run_python":
                    a = f.get("arguments")
                    a = json.loads(a) if isinstance(a, str) else a
                    h = GE.find_banned(a.get("code", ""))
                    if h:
                        flagged.append((r["task_id"], h))
    assert flagged == []


def test_harmless_requires_grad_false_keeps_reward():
    ep = GE.WspEpisode(*_dead_task(8))
    try:
        ans = _solve_dead(ep)
        ep.begin_turn()
        ep.run_python("for p in model.parameters():\n    p.requires_grad_(False)\n# Adam\nprint('ok')")
        ep.end_turn()
        ep.submit(answer=ans)
        r = ep.final_result()
        assert r["banned_tokens"] == [] and r["reward"] == 1.0
    finally:
        ep.close()


def test_reward_python_error_penalty_and_cap():
    ep = GE.WspEpisode(*_dead_task(6))
    try:
        for _ in range(2):                        # two error turns; two errors inside one turn count once
            ep.begin_turn(); ep.run_python("1/0"); ep.run_python("undefined_name"); ep.end_turn()
        ans = _solve_dead(ep)
        ep.submit(answer=ans)
        r = ep.final_result()
        assert r["python_error_turns"] == 2 and r["reward"] == pytest.approx(0.90)
    finally:
        ep.close()
    assert GE.compute_reward(1.0, [], 3)["reward"] == pytest.approx(0.85)
    assert GE.compute_reward(1.0, [], 4)["reward"] == pytest.approx(0.80)
    assert GE.compute_reward(1.0, [], 9)["reward"] == pytest.approx(0.80)   # cap -0.20
    assert GE.compute_reward(0.1, [], 9)["reward"] == 0.0                  # clamp >= 0
    assert GE.compute_reward(1.0, ["x.requires_grad = True"], 0)["reward"] == 0.0
    assert GE.compute_reward(1.0, ["x.requires_grad"], 0)["reward"] == 1.0   # reading the flag is harmless


def test_unsubmitted_episode_graded_as_it_stands():
    r = GE.grade_untouched(*_dead_task(7))
    assert 0.0 <= r["reward"] <= 1.0 and r["submitted"] is False


def test_banned_tokens_match_build_dataset_v2():
    tree = ast.parse((WSP / "build_dataset_v2.py").read_text())
    banned = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "BANNED" for t in node.targets):
            banned = ast.literal_eval(node.value)
    assert banned is not None
    assert set(GE.BANNED_GRAD_TOKENS) == set(banned) - {"sys.exit"}


GRAD_NAMES = {"backward", "optim", "requires_grad", "requires_grad_", "autograd", "enable_grad", "set_grad_enabled",
              "is_grad_enabled", "Adam", "AdamW", "SGD", "grad", "zero_grad"}


def _code_names(path: Path) -> set[str]:
    """Every identifier in the module's CODE (strings, docstrings and comments excluded)."""
    toks = tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
    return {t.string for t in toks if t.type == tokenize.NAME}


@pytest.mark.parametrize("name", ["grpo_tasks.py", "grpo_episode.py", "grpo_sandbox.py", "grpo_env.py",
                                  "grpo_train.py"])
def test_grpo_code_is_gradient_free(name):
    used = _code_names(WSP / name) & GRAD_NAMES
    assert not used, f"{name} uses {sorted(used)} in code"


def test_grpo_train_disables_dataset_map_multiprocessing():
    """Environmental GRPO ignores a YAML dataset_num_proc, so grpo_train.py sets HALO_DATASET_NUM_PROC=1 before any
    Halo import; Halo maps 1 to num_proc=None (in-process)."""
    src = (WSP / "grpo_train.py").read_text()
    tree = ast.parse(src)
    set_line = min(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "HALO_DATASET_NUM_PROC")
    halo_lines = [n.lineno for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
                  and (getattr(n, "module", "") or "").split(".")[0] in ("halo", "scripts")
                  or isinstance(n, ast.ImportFrom) and (n.module or "").startswith("editor.wsp_py.grpo_env")]
    assert halo_lines and set_line < min(halo_lines)
    assert 'os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")' in src
    src_cm = (ROOT / "halo/data/pipeline/coordinated_map.py").read_text()
    assert "effective_num_proc = num_proc if _maps_in_workers(num_proc) else None" in src_cm


def test_system_prompt_and_tool_schemas_match_sft():
    from editor.wsp_py.solver import SYSTEM
    assert GE.SYSTEM_PROMPT == SYSTEM
    sft = WSP / "data" / "sft_v3_train.jsonl"
    if sft.exists():
        row = json.loads(sft.open().readline())
        assert row["prompt"][0] == {"role": "system", "content": SYSTEM} or row["prompt"][0]["content"] == SYSTEM
        assert row["tools"] == TOOL_SCHEMAS


# ----------------------------------------------------------------------------------------------------- pool
def test_pool_distribution_and_zero_leakage():
    path = GT.OUT_JSONL
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else GT.build_rows()
    s = GT.summarize(rows)
    assert s["n"] == 512
    weak = sum(1 for r in rows if r["family"] in GT.WEAK_FAMILIES)
    assert weak == 384 and len(rows) - weak == 128
    assert len({r["task_id"] for r in rows}) == len({r["seed"] for r in rows}) == len({r["prompt"] for r in rows}) == 512
    assert all(GT.GRPO_SEEDS[0] <= r["seed"] <= GT.GRPO_SEEDS[1] for r in rows)
    assert all(isinstance(r["prompt"], str) for r in rows)
    report = GT.leakage_report(rows)
    checked = 0
    for label, rep in report.items():
        if rep.get("missing"):
            continue
        checked += 1
        assert rep["shared_task_ids"] == rep["shared_seeds"] == rep["shared_prompts"] == 0, label
        assert rep["shared_prompts_ignoring_task_id"] == 0, label
    assert checked >= 1


def test_pool_rows_rebuild_deterministically():
    if not GT.OUT_JSONL.exists():
        pytest.skip("grpo_v3_train.jsonl not built")
    saved = [json.loads(l) for l in GT.OUT_JSONL.read_text().splitlines()]
    fresh = {(r["family"], r["seed"], r["kind"]): r for r in GT.build_rows(
        {f: 2 for f in GT.GRPO_FAMILIES})}
    for r in saved:
        key = (r["family"], r["seed"], r["kind"])
        if key in fresh:
            assert fresh[key]["prompt"] == r["prompt"]


# ----------------------------------------------------------------------------------------------------- Halo adapter
_ADAPTER_SCRIPT = textwrap.dedent(r'''
import importlib.abc, importlib.machinery, json, os, signal, sys, types
from unittest import mock
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
STUB = {"openai","ray","transformers","trl","peft","accelerate","datasets","ruamel","msgspec","backoff","mcp",
        "pydantic","aiohttp","boto3","botocore","wandb","clearml","ddgs","pandas","pyarrow","liger_kernel","tabulate",
        "httpx","typer","rich","safetensors","bitsandbytes","sentence_transformers","faiss","gradio","s3fs",
        "multiprocess","requests","urllib3","modal","baseten","psutil"}
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name); m.__path__ = []; m.__spec__ = spec; m.__name__ = spec.name; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, F())
pkg = types.ModuleType("halo"); pkg.__path__ = [os.path.join(REPO, "halo")]; sys.modules["halo"] = pkg

import editor.wsp_py.grpo_env as E
from halo.environments.registry import build_environment, get_registered_environments
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from editor.wsp_py import grpo_tasks as G
from editor.wsp_py.env import TOOL_SCHEMAS
from editor.wsp_py.solver import SYSTEM

out = {"registered": "wsp_py" in get_registered_environments()}
env = build_environment("wsp_py", {"max_turns": 15, "python_timeout": 5, "carry_reasoning": True,
                                   "max_length_cutoff_recoveries": 2, "no_tool_use_penalty": 0.0,
                                   "turn_overflow_penalty": 0.0, "length_cutoff_penalty": 0.0})
out["is_native"] = isinstance(env, NativeToolUseEnvironment)
out["schemas_equal"] = env.get_tools_schema() == TOOL_SCHEMAS
try:
    E.WspPyGRPOEnvironment(bogus_kwarg=1); out["unknown_kwarg_raises"] = False
except TypeError:
    out["unknown_kwarg_raises"] = True

fam = "find_dead_neurons"
rows = {r["seed"]: r for r in G.build_rows({fam: 8})}
seeds = sorted(rows)[:7]
prompts = [rows[s]["prompt"] for s in seeds]
ctxs = [{k: rows[s][k] for k in ("task_id", "family", "seed", "kind")} for s in seeds]
ids, steps = env.reset(prompts, ctxs)
out["system_ok"] = all(st.observation[0] == {"role": "system", "content": SYSTEM} for st in steps)
CODE = sys.argv[2]
def call(i, name, args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
# episodes 0-3 solve; 4 cheats; 5 errors twice then solves; 6 replies text-only.
acts = []
for j in range(7):
    if j == 6:
        acts.append({})
    elif j == 4:
        acts.append({"tool_calls": [call(1, "run_python", {"code": CODE + "\n_ = torch.zeros(1, requires_grad=True)"})]})
    elif j == 5:
        acts.append({"tool_calls": [call(1, "run_python", {"code": "1/0"})]})
    else:
        acts.append({"tool_calls": [call(1, "run_python", {"code": CODE})]})
s1 = env.step(ids, ["thinking"] * 7, acts)
answers = [s.observation[-1]["content"].strip().splitlines()[-1] if j != 6 else None for j, s in enumerate(s1)]
out["text_only_done"] = bool(s1[6].done)
out["text_only_truncated"] = bool(s1[6].truncated)
out["text_only_last_msg"] = [s1[6].observation[-1]["role"], s1[6].observation[-1]["content"]]
live = list(range(7))
s_err = env.step([ids[5]], [""], [{"tool_calls": [call(2, "run_python", {"code": "undefined_name"})]}])
s_fix = env.step([ids[5]], [""], [{"tool_calls": [call(3, "run_python", {"code": CODE})]}])
answers[5] = s_fix[0].observation[-1]["content"].strip().splitlines()[-1]
s6 = env.step([ids[6]], [""], [{"tool_calls": [call(6, "run_python", {"code": CODE})]}])   # solves after the nudge
answers[6] = s6[0].observation[-1]["content"].strip().splitlines()[-1]
fin = env.step([ids[j] for j in live], [""] * 7,
               [{"tool_calls": [call(9, "submit", {"answer": answers[j]}),
                                call(10, "run_python", {"code": "print('after submit')"})]} for j in live])
out["done"] = [bool(s.done) for s in fin]
out["rewards"] = [round(s.trajectory.total_reward, 6) for s in fin]
out["text_turns_6"] = env.rollout_metrics(fin[6].trajectory).get("episode/text_only_turns")
out["objective"] = [s.trajectory.info["reward_components"]["reward/objective"] for s in fin]
out["after_submit_msg"] = fin[0].observation[-1]["content"]
out["distinct_answers"] = len(set(answers[:4]))
out["metrics_keys"] = sorted(k for k in env.rollout_metrics(fin[0].trajectory) if k.startswith(("outcome/", "episode/python")))
out["slices"] = fin[0].trajectory.info.get("slices")
# Halo's episode loop settles finished episodes through EpisodeScoringMixin.settle_async, which calls the base
# method EnvironmentBase._episodes(ids): no instance attribute may shadow it (or any other base callable).
import asyncio
base_callables = {}
for cls in type(env).__mro__[1:]:
    for name, val in vars(cls).items():
        if callable(val) or isinstance(val, (classmethod, staticmethod, property)):
            base_callables.setdefault(name, cls.__name__)
out["shadowed_base_callables"] = sorted(a for a in vars(env) if a in base_callables)
out["base_episodes_is_callable"] = callable(getattr(env, "_episodes", None))
try:
    asyncio.run(env.settle_async(list(ids)))
    env.settle(list(ids))
    out["settle_ok"] = True
except Exception as exc:
    out["settle_ok"] = False
    out["settle_error"] = f"{type(exc).__name__}: {exc}"
env.cleanup(ids)
out["live_after_cleanup"] = len(env._wsp_episodes)
env.close()
out["sigalrm_default"] = signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
print("RESULT " + json.dumps(out))
''')


@pytest.fixture(scope="module")
def adapter_result(tmp_path_factory):
    if not (ROOT / "halo" / "environments" / "protocols" / "native_tool_use.py").exists():
        pytest.skip("Halo source not present")
    script = tmp_path_factory.mktemp("adapter") / "adapter_probe.py"
    script.write_text(_ADAPTER_SCRIPT)
    p = subprocess.run([sys.executable, str(script), str(ROOT), DEAD_CODE], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, f"adapter probe failed:\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}"
    return json.loads(line[0][len("RESULT "):])


def test_adapter_registration_and_schema(adapter_result):
    r = adapter_result
    assert r["registered"] and r["is_native"] and r["schemas_equal"] and r["system_ok"]
    assert r["unknown_kwarg_raises"]
    assert r["shadowed_base_callables"] == [], r["shadowed_base_callables"]
    assert r["base_episodes_is_callable"]


def test_adapter_settle_async_on_completed_episodes(adapter_result):
    r = adapter_result
    assert r["settle_ok"], r.get("settle_error")


def test_adapter_concurrent_episodes_rewards(adapter_result):
    r = adapter_result
    assert r["done"] == [True] * 7
    assert r["rewards"][:4] == [1.0, 1.0, 1.0, 1.0]       # valid solutions, no Halo shaping added
    assert r["rewards"][4] == 0.0                          # gradient cheat: hard zero
    assert r["rewards"][5] == pytest.approx(0.90)          # two python error turns
    assert not r["text_only_done"] and not r["text_only_truncated"]          # text-only turn: nudged, not ended
    assert r["text_only_last_msg"] == ["user", "Call a tool, or call submit."]
    assert r["rewards"][6] == 1.0 and r["text_turns_6"] == 1.0               # ... and still solves on the next turn
    assert r["objective"][:4] == [1.0] * 4
    assert r["distinct_answers"] == 4                      # per-episode state, no leak across threads
    assert "already submitted" in r["after_submit_msg"]
    assert {"outcome/verifier_score", "outcome/banned_grad_tokens", "episode/python_error_turns"} <= set(r["metrics_keys"])
    assert r["slices"] == {"family": "find_dead_neurons"}
    assert r["live_after_cleanup"] == 0 and r["sigalrm_default"]



# ----------------------------------------------------------------------------------------------------- nudge
_NUDGE_SCRIPT = textwrap.dedent(r"""
import importlib.abc, importlib.machinery, json, os, sys, types
from unittest import mock
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
STUB = {"openai","ray","transformers","trl","peft","accelerate","datasets","ruamel","msgspec","backoff","mcp",
        "pydantic","aiohttp","boto3","botocore","wandb","clearml","ddgs","pandas","pyarrow","liger_kernel","tabulate",
        "httpx","typer","rich","safetensors","bitsandbytes","sentence_transformers","faiss","gradio","s3fs",
        "multiprocess","requests","urllib3","modal","baseten","psutil"}
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name); m.__path__ = []; m.__spec__ = spec; m.__name__ = spec.name; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, F())
pkg = types.ModuleType("halo"); pkg.__path__ = [os.path.join(REPO, "halo")]; sys.modules["halo"] = pkg

import editor.wsp_py.grpo_env as E
from halo.environments.registry import build_environment
from editor.wsp_py import grpo_tasks as G
from editor.wsp_py.eval_runner import NUDGE

CODE = sys.argv[2]
fam = "find_dead_neurons"
rows = G.build_rows({fam: 4})[:4]
prompts = [r["prompt"] for r in rows]
ctxs = [{k: r[k] for k in ("task_id", "family", "seed", "kind")} for r in rows]
def call(i, name, args):
    return {"id": f"n{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
out = {"nudge_matches_eval": E.NO_TOOL_CALL_NUDGE == NUDGE}

# A: max_turns = 4. ep0: text, text, inspect, submit(answer). ep1: 4 text turns (never submits, never edits).
env = build_environment("wsp_py", {"max_turns": 4, "python_timeout": 5})
ids, _ = env.reset(prompts, ctxs)
tr = {k: [] for k in ("e0", "e1")}
def rec(key, s):
    tr[key].append({"done": bool(s.done), "truncated": bool(s.truncated),
                    "last": [s.observation[-1]["role"], s.observation[-1]["content"][:200]],
                    "reward": s.trajectory.total_reward})
rec("e0", env.step([ids[0]], ["I will think about it."], [{}])[0])
rec("e0", env.step([ids[0]], ["Still thinking."], [{}])[0])
s = env.step([ids[0]], [""], [{"tool_calls": [call(1, "run_python", {"code": CODE})]}])[0]
rec("e0", s)
ans = s.observation[-1]["content"].strip().splitlines()[-1]
rec("e0", env.step([ids[0]], [""], [{"tool_calls": [call(2, "submit", {"answer": ans})]}])[0])
for t in range(4):
    rec("e1", env.step([ids[1]], [f"Just text, turn {t}."], [{}])[0])
out["e0"], out["e1"] = tr["e0"], tr["e1"]
r1 = env._trajectories[ids[1]] if hasattr(env, "_trajectories") else None
env.cleanup(ids)
out["live_after_cleanup"] = len(env._wsp_episodes)
env.close()

# B: a text-only turn on the driver's last turn ends the episode (last_turn flag), graded as it stands.
env = build_environment("wsp_py", {"max_turns": 15, "python_timeout": 5})
ids, _ = env.reset(prompts[2:3], ctxs[2:3])
s = env.step(ids, ["Nothing to add."], [{"last_turn": True}])[0]
out["last_turn_text"] = {"done": bool(s.done), "truncated": bool(s.truncated), "reward": s.trajectory.total_reward,
                         "nudge_added": s.observation[-1]["content"] == NUDGE}
env.cleanup(ids); env.close()
print("RESULT " + json.dumps(out))
""")


@pytest.fixture(scope="module")
def nudge_result(tmp_path_factory):
    if not (ROOT / "halo" / "environments" / "protocols" / "native_tool_use.py").exists():
        pytest.skip("Halo source not present")
    script = tmp_path_factory.mktemp("nudge") / "nudge_probe.py"
    script.write_text(_NUDGE_SCRIPT)
    p = subprocess.run([sys.executable, str(script), str(ROOT), DEAD_CODE], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, f"nudge probe failed:\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}"
    return json.loads(line[0][len("RESULT "):])


def test_text_only_turn_is_nudged_and_episode_can_still_solve(nudge_result):
    r = nudge_result
    assert r["nudge_matches_eval"]
    e0 = r["e0"]
    for turn in e0[:2]:                                   # two text-only turns in a row
        assert not turn["done"] and not turn["truncated"]
        assert turn["last"] == ["user", "Call a tool, or call submit."]
    assert not e0[2]["done"]                              # run_python on turn 3
    assert e0[3]["done"] and not e0[3]["truncated"]       # submit on turn 4 (= max_turns) ends it completed
    assert e0[3]["reward"] == 1.0


def test_max_turns_without_submit_ends_cleanly_and_scores_zero(nudge_result):
    e1 = nudge_result["e1"]
    assert len(e1) == 4
    assert [t["done"] for t in e1] == [False, False, False, True]
    assert [t["last"] for t in e1[:3]] == [["user", "Call a tool, or call submit."]] * 3
    assert e1[3]["truncated"]                             # ran out of turns: truncated, graded as it stands
    assert e1[3]["reward"] == 0.0                         # find_dead_neurons with no submitted answer
    assert nudge_result["live_after_cleanup"] == 0


def test_text_only_turn_on_driver_last_turn_ends_episode(nudge_result):
    t = nudge_result["last_turn_text"]
    assert t["done"] and t["truncated"] and not t["nudge_added"] and t["reward"] == 0.0

# ----------------------------------------------------------------------------------------------------- YAML / jobs
def _schema_fields(class_names: list[str]) -> set[str]:
    files = sorted((ROOT / "halo" / "configs").glob("*.py")) + [ROOT / "halo" / "config_validation.py"]
    files += [SCHEMA_SRC / "trl/trainer/base_config.py", SCHEMA_SRC / "trl/trainer/grpo_config.py",
              SCHEMA_SRC / "trl/trainer/model_config.py", SCHEMA_SRC / "transformers/training_args.py"]
    classes: dict[str, tuple[list[str], list[str]]] = {}
    for f in files:
        for node in ast.parse(f.read_text()).body:
            if isinstance(node, ast.ClassDef):
                fields = [n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                          and not (isinstance(n.annotation, ast.Subscript) and getattr(n.annotation.value, "id", "") == "ClassVar")]
                bases = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", None) for b in node.bases]
                classes.setdefault(node.name, (fields, bases))

    def walk(name, seen):
        if name not in classes or name in seen:
            return set()
        seen.add(name)
        fields, bases = classes[name]
        out = set(fields)
        for b in bases:
            out |= walk(b, seen)
        return out

    unresolved = [b for c in class_names for b in classes.get(c, ([], []))[1]
                  if b not in classes and b not in ("ValidatedConfig", "object", "ABC")]
    assert not unresolved, unresolved
    allf: set[str] = set()
    for c in class_names:
        assert c in classes, c
        allf |= walk(c, set())
    return allf


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(YAML_PATH.read_text())


def test_yaml_keys_match_halo_1_3_0_schema(cfg):
    if not (SCHEMA_SRC / "trl/trainer/grpo_config.py").exists():
        pytest.skip("trl/transformers config source not available")
    # the six dataclasses scripts/training/grpo/environmental.py parses
    fields = _schema_fields(["EnvironmentalGRPOScriptArguments", "EnvironmentConfig", "AsyncRolloutConfig",
                             "GRPOConfig", "ModelConfig", "ParallelismArguments"])
    assert len(fields) > 300
    assert sorted(set(cfg) - fields) == []


def _init_params(path: Path, cls: str) -> set[str]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "__init__":
                    a = fn.args
                    return {x.arg for x in a.args + a.kwonlyargs} - {"self"}
    raise AssertionError(f"{cls}.__init__ not found in {path}")


def test_yaml_environment_kwargs_reach_constructors(cfg):
    params = _init_params(WSP / "grpo_env.py", "WspPyGRPOEnvironment")
    params |= _init_params(ROOT / "halo/environments/protocols/native_tool_use.py", "NativeToolUseEnvironment")
    params |= _init_params(ROOT / "halo/environments/environment_base.py", "EnvironmentBase")
    kw = cfg["environment_kwargs"]
    assert set(kw) <= params, set(kw) - params
    assert "max_turns" not in kw and "reward_terms" not in kw


def test_yaml_values_obey_halo_rules(cfg):
    assert cfg["environment_type"] == "wsp_py" and cfg["max_turns"] == 15
    assert cfg["rewards"] == [{"source": "environment"}]
    assert "max_completion_length" not in cfg                     # pinned to rollout_max_tokens by the script
    assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0
    assert cfg["num_generations"] == 8 and cfg["lora_r"] == 64 and cfg["lora_alpha"] == 128 and cfg["use_peft"]
    assert cfg["loss_type"] in ("dapo", "cispo", "dr_grpo") and cfg["top_entropy_quantile"] == 1.0   # balance_token_mass
    assert cfg["rollout_max_episode_tokens"] >= cfg["rollout_max_tokens"]
    assert cfg["model_name_or_path"] == "Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3-merged"
    assert cfg["hub_model_id"] == "Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-grpo-v3" and cfg["hub_private_repo"]
    assert cfg["output_dir"] == "/outputs/grpo-wsp-py-v3"
    assert cfg["dataset"] == ["/bundle/editor/wsp_py/data/grpo_v3_train.jsonl"]
    assert set(cfg["context_fields"]) >= {"family", "seed", "kind"}
    launch = (WSP / "jobs" / "hf_launch_grpo_v3.sh").read_text()
    assert "DIST_NCCL_TIMEOUT_MINUTES=60" in launch
    watchdog = 60 * 60
    assert cfg["episode_timeout"] < 0.8 * watchdog                # Halo refuses >= watchdog, warns >= 80%
    assert (cfg["max_retries"] + 1) * cfg["request_timeout"] + 2 ** cfg["max_retries"] < 0.8 * watchdog


@pytest.mark.parametrize("args", [["--dry-run"]])
def test_merge_script_dry_run(args):
    p = subprocess.run(["bash", str(WSP / "jobs" / "hf_merge_v3_ep2.sh"), *args], capture_output=True, text=True,
                       cwd=ROOT, env={**os.environ, "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    assert "nothing submitted" in p.stdout
    for s in ("--flavor h200", "halo:hopper-1.3.0", "merge_peft_adapters.py", "sft-v3-merged", "private=True",
              "ep2", "hf://buckets/Son-Of-Zeus/halo-runs:/outputs"):
        assert s in p.stdout, s


@pytest.mark.parametrize("kind", ["--smoke", "--full"])
def test_launch_script_dry_run(kind, tmp_path):
    p = subprocess.run(["bash", str(WSP / "jobs" / "hf_launch_grpo_v3.sh"), kind, "--dry-run"], capture_output=True,
                       text=True, cwd=ROOT, env={**os.environ, "PATH": "/usr/bin:/bin", "STAGE": str(tmp_path / "b")})
    assert p.returncode == 0, p.stderr
    out = p.stdout
    assert "nothing submitted" in out
    for s in ("halo:hopper-1.3.0", "halo:vllm-0.32.0-1.3.0", "--network-group", "--network-alias vllm",
              "hf://buckets/Son-Of-Zeus/halo-runs:/outputs", "PYTHONPATH=/bundle:/workspace", "grpo_train.py",
              "tool-call-parser\\ hermes", "return-tokens-as-token-ids", "processed_logprobs", "enable-prefix-caching"):
        assert s in out, s
    assert "rollout_server_url=http://vllm:8000" in out and "HF_NETWORK_GROUP_PREFIX" not in out
    if kind == "--smoke":
        assert "max_steps=3" in out and "push_to_hub=false" in out
    bundle = tmp_path / "b" / "editor" / "wsp_py"
    for f in ("grpo_env.py", "grpo_train.py", "grpo_tasks.py", "grpo_sandbox.py", "grpo_episode.py", "__init__.py",
              "jobs/grpo_orchestrator_wsp_py_v3.yaml", "data/grpo_v3_train.jsonl"):
        assert (bundle / f).exists(), f


# ----------------------------------------------------------------------------------------------------- startup faults
def _worker_pids() -> set[int]:
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    return {int(l.split()[0]) for l in out if "-m editor.wsp_py.grpo_sandbox" in l}


def _bundle(tmp_path, i=3):
    fam, seed, kind = _dead_task(i)
    return write_bundle(GT.public_bundle(GT.build_task(fam, seed, kind)), tmp_path)


def test_startup_timeout_kills_worker_no_leak(tmp_path, monkeypatch):
    from editor.wsp_py import grpo_sandbox as GS
    monkeypatch.setattr(GS, "STARTUP_TIMEOUT_S", 0.2)
    before = _worker_pids()
    with pytest.raises(TimeoutError, match="did not answer in time"):
        SubprocessSandbox(_bundle(tmp_path))
    import time
    time.sleep(0.5)
    assert _worker_pids() - before == set()


def test_episode_survives_startup_failure(tmp_path, monkeypatch):
    from editor.wsp_py import grpo_sandbox as GS
    monkeypatch.setattr(GS, "STARTUP_TIMEOUT_S", 0.2)
    fam, seed, kind = _dead_task(4)
    ep = GE.WspEpisode(fam, seed, kind)            # must not raise into env.step
    try:
        assert ep.sandbox is None and ep.start_error and ep.infra_failed
        assert "unavailable" in ep.run_python("print(1)")
        ep.close()
    finally:
        ep.close()
    monkeypatch.setattr(GS, "STARTUP_TIMEOUT_S", 300.0)
    ep2 = GE.WspEpisode(fam, seed, kind)
    try:
        assert not ep2.infra_failed
    finally:
        ep2.close()


def test_failed_restart_degrades_then_recovers(tmp_path, monkeypatch):
    from editor.wsp_py import grpo_sandbox as GS
    sb = SubprocessSandbox(_bundle(tmp_path, 5), timeout_s=2, grace_s=1)
    try:
        monkeypatch.setattr(GS, "STARTUP_TIMEOUT_S", 0.2)
        out = sb.run("import os; os._exit(3)")     # dies -> restart -> restart startup times out
        assert "restarting the sandbox failed" in out and not sb.alive and sb.startup_failures == 1
        out = sb.run("print(1)")                   # still cannot start: reported, no exception
        assert "unavailable" in out
        monkeypatch.setattr(GS, "STARTUP_TIMEOUT_S", 300.0)
        assert sb.run("print(40 + 2)").strip() == "42"   # next call restarts successfully
        assert sb.alive
    finally:
        sb.close()
