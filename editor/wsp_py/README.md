# wsp_py — Python-sandbox weight-surgery task suite (Halo ft-nemotron)

Alternative SFT approach for `nvidia/Nemotron-Orchestrator-8B`: move off the 11-tool IWI
interface to a **two-tool Python sandbox** (`run_python` + `submit`) over **synthetic,
auto-graded** weight-surgery tasks. CPU-only, deterministic, zero external downloads at
runtime (the tokenizer and sklearn digits are the only inputs, both local/cached).

Nothing here is committed; it is all untracked for your review. `editor/weditor/` is untouched.

## Layout
- `networks.py`  — small deterministic MLP / Linear / tiny-CNN builders + synthetic data.
- `sandbox.py`   — persistent exec namespace, 5s SIGALRM timeout, 4k-char output cap,
                   autograd-state isolation.
- `env.py`       — `Episode` wrapping a task; `TOOL_SCHEMAS` (OpenAI/Qwen3 tool defs).
- `tasks.py`     — all 13 families (+ `repair_compound` hard variant), each with a
                   deterministic generator and a hidden [0,1] grader.
- `solver.py`    — scripted multi-turn solver whose reasoning is parsed from real stdout;
                   ~15% error-recovery traces; emits SFT traces.
- `build_dataset.py` — builds + replay-verifies train/eval/transfer sets (`--help` for knobs).
- `transfer_eval.py` — real CNN (Conv2d+BatchNorm+MaxPool) on real digits; OOD transfer eval.
- `check_overlap.py` — proves 0 shared seeds / weight-hashes / prompts across splits.
- `tests/`       — pytest suite (families, sandbox, schema, overlap, transfer).
- `data/`        — generated JSONL + `manifest.json` (stats). Rebuildable; large.

## Reproduce (CPU, ~15–20 min)
```
PY=/workspace/wsp_py_env/.venv/bin/python   # torch-cpu venv (not committed)
cd /workspace/repos/halo-private
$PY -m editor.wsp_py.build_dataset
$PY -m editor.wsp_py.check_overlap
$PY -m pytest editor/wsp_py/tests/ -q
```

## JSONL schema (matches scripts/training/sft.py / sft_orchestrator_brev.yaml)
Each train row has `prompt` (list of role messages; assistant turns carry
`reasoning_content` and wire-form `tool_calls`) and `tools` (the two tool schemas),
so set `conversation_field: prompt`, `tools_field: tools`. Eval rows store
`{task_id, family, seed, split, prompt, tools}`; rebuild the grader with
`tasks.make_task(family, seed, split)` / `transfer_eval.make_transfer_task(family, seed)`.

NOTE: no training/GPU/Modal was run here. SFT itself still needs your explicit go-ahead.
