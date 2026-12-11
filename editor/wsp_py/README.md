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
- `modelzoo_eval.py` — third-party transfer split: real pretrained ModelZoo MNIST CNNs (see "ModelZoo split" below).
- `assets/`      — the 20 ModelZoo checkpoints (~220 KB `.npz` + manifest, CC-BY 4.0) so a fresh clone needs no big download.
- `eval_runner.py` — stdlib-HTTP evaluator for any OpenAI-compatible vLLM endpoint (Step 2 / Step 3).
- `compare_summaries.py` — before/after table from `summary.json` files.
- `jobs/`        — `sft_orchestrator_wsp_py.yaml` (LoRA SFT config) + GPU helper scripts (not run by the agent), incl. `run_modelzoo_eval.sh`.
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



## Step 2 — base-model eval (GPU box, before any SFT)
Runs untrained `nvidia/Nemotron-Orchestrator-8B` on `test` (130) + `hard` (34) + `transfer` (28) = 192 tasks x 3 seeds.
```
bash editor/wsp_py/jobs/run_step2_base_eval.sh --dry-run        # prints the exact commands
bash editor/wsp_py/jobs/run_step2_base_eval.sh                  # noreason (enable_thinking=false)
MODES="noreason reason" bash editor/wsp_py/jobs/run_step2_base_eval.sh
LIMIT=13 SEEDS=0 bash editor/wsp_py/jobs/run_step2_base_eval.sh # quick smoke: 13 tasks/split, 1 seed
```
It starts vLLM (hermes tool parser, qwen3 reasoning parser, 40960 context, same flags as `editor/jobs/eval_sft_local.sh`),
waits for `/health`, runs `eval_runner.py`, prints the summary and stops vLLM. Results land in
`editor/wsp_py/results/eval/base_<mode>/` (gitignored): per-episode traces `<split>_<mode>_seed<S>.jsonl` and
`summary.json` (mean reward, solved rate >=0.95, per split/family/seed, stop reasons, tool-error rate, wall time).
Re-running resumes. Needs `scikit-learn` on the GPU box (the script installs it if missing) for the transfer split.

`--mode noreason|reason` sets `chat_template_kwargs.enable_thinking` false/true; `--send-reasoning auto|0|1` separately
controls whether earlier-turn `reasoning_content` is sent back in history (weditor's `WEDITOR_SEND_REASONING`).
Each episode runs in its own worker process (`--concurrency`), because the sandbox uses SIGALRM and process-wide stdout capture.
Transfer CNNs are rebuilt with a fixed torch thread count (`--build-threads 1`); summaries carry a `task_set_hash_per_split`
so two runs can be checked to have seen identical networks (`compare_summaries` prints this).

## Step 3 — LoRA SFT + same eval (GPU box)
```
bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh smoke   # 3 steps, decoded samples: check <think>/<tool_call>/loss mask
bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh train   # 2 epochs, per-epoch checkpoints
bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh eval    # serve base + ep1 + ep2 (LoRA), same eval_runner flags, compare
```
Add `--dry-run` as the 2nd argument to print commands only. Config: `jobs/sft_orchestrator_wsp_py.yaml` (r=64, alpha=128,
lr 1e-4 cosine, warmup 0.1, 2 epochs, max_length 4096, no packing, grad-accum 16). ep1 = lowest `checkpoint-N`, ep2 = highest.
Nothing here has been run on a GPU; SFT needs your explicit go-ahead.

## ModelZoo split — third-party checkpoints (`--splits modelzoo`)
`transfer` trains its own CNN on sklearn digits; **`modelzoo`** instead edits CNNs that someone else trained: the MNIST-seed zoo of the
ModelZoo dataset (Schuerholt et al., NeurIPS 2022, CC-BY 4.0, Zenodo record 6632087, `mnist_seed.zip`). Each net is the zoo's CNN-s
(2,464 params, 3 conv + 2 fc, tanh; layer indices `net.0/3/6/9/11` are the zoo's own `module_list.N`). 20 held-out nets (the same 20
`weditor` kept out of training; clean MNIST test accuracy 0.89-0.93). **7 families** (same as `transfer`): `repair_unit` (fc2),
`repair_noisy_layer` (fc1), `prune_sparsity` (40/50/60% over all 5 weight tensors), `suppress_class`, `remap_class`,
`diagnose_corruption` (5 layers x negated/scaled/zeroed/noisy), `find_dead_neurons` (conv1 or conv2). Default 8 tasks per family = 56 tasks
(x3 eval seeds = 168 episodes per model/mode), task seeds `50000+1000*family+i` (disjoint from every other split).

Same interface as `transfer_eval`: `Task` -> `Episode` -> `run_python`/`submit`, the same `SYSTEM` prompt, a 256-image `probe_x/probe_y`
(drawn per task from a 2,000-image pool of the MNIST *test* set) and a separate 2,000-image hidden split used only by the grader (never in
the sandbox). Repair / remap / prune are scored relative to what a probe-only reference fit reaches (so "solved" = as good as a sane
probe-only fix, not "as good as the original net"); suppress = kept accuracy on the other digits; diagnose / dead = exact answer.
A deterministic oracle solves every task through the sandbox from inspection only (it never reads ground truth).

Where the checkpoints come from (first hit wins, each verified against the zoo's recorded accuracy): `assets/modelzoo_mnist_pool.npz`
(tracked) -> `data/cache/modelzoo/` -> a local `mnist_seed.zip` (`editor/data/raw/` or the cache dir) -> Zenodo via HTTP range
requests (only the 20 needed members, ~1 MB, not the 649 MB zip). MNIST test images come from `editor/data/vision_datasets`, the cache, or
a public mirror (md5-checked). Needs only `torch` + `numpy` (no torchvision / safetensors / sklearn).
```
PY=/workspace/wsp_py_env/.venv/bin/python
$PY -m editor.wsp_py.modelzoo_eval fetch --source zenodo    # prove the download path works (writes data/cache/)
$PY -m editor.wsp_py.modelzoo_eval build                    # data/eval_modelzoo.jsonl (+ manifest) after verifying no-op / oracle / grade time
$PY -m editor.wsp_py.modelzoo_eval verify                   # just the checks
bash editor/wsp_py/jobs/run_modelzoo_eval.sh --dry-run      # GPU box: base + ep1 + ep2 on --splits modelzoo (MODES="reason" by default)
```
`run_modelzoo_eval.sh` uses local `checkpoints/sft-orchestrator-8b-wsp-py/checkpoint-*` if present, else downloads `ep1/` and `ep2/` from
`Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft` (private: needs your own `hf auth login` / `HF_TOKEN`), builds `eval_modelzoo.jsonl` if
missing, serves base+LoRAs in vLLM, runs `eval_runner --splits modelzoo --resume`, then prints `compare_summaries`.
`--splits all` still means `test,hard,transfer`; use `--splits modelzoo` or `--splits all,modelzoo`. `--resume` works per split, so a
`modelzoo` run re-runs nothing that is already in the output folder.
