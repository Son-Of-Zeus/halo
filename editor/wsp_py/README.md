# Gradient-Free Weight-Space Programming with Nemotron-Orchestrator-8B

In gradient-free weight-space programming, the agent writes Python to change a target network’s behavior by editing its weights directly. It tests candidate edits on probe examples and can solve for new weights with linear algebra. The target network needs no backpropagation or gradient descent.

We used gradient-based training to teach Nemotron this skill. “Gradient-free” describes how the agent edits the target network. For repair tasks, the evaluator checks the edited network on hidden inputs.

## Reproduce checkpoint 64

Run from the checkout root in a disposable environment without credentials, private mounts or access to other workloads. The evaluator executes model-written Python with full builtins. Its timeout does not isolate the process.

The scoring command uses Python 3.12, PyTorch, NumPy and scikit-learn. Local serving also requires vLLM 0.32.0, an H200 and the Hugging Face CLI. The Halo training image does not include vLLM. In that image, use an existing isolated vLLM endpoint with `--base-url http://HOST:8000/v1`. The endpoint must serve `nvidia/Nemotron-Orchestrator-8B` for base or `grpo-v4` for trained. Use the model revisions and server settings in `score.py`. An external server operator must verify its weights.

Stage the data directory of the release outside the checkout. Set `DATA` to that directory. Use the [public release](https://huggingface.co/datasets/Son-Of-Zeus/halo-wsp-py-v4) for the local files.

```bash
python -m editor.wsp_py.score base --data-dir "$DATA"
python -m editor.wsp_py.score trained --data-dir "$DATA"
```

Alternatively, omit `--data-dir` to fetch the three evaluation inputs. The launcher checks SHA-256 digests, then scores 118 tasks with seeds 0, 1 and 2. Each invocation prints a fresh output directory containing `summary.json` and per-seed logs. The headline is the fraction of all 354 episodes with reward at least 0.95. Compare task hashes across runs. Do not report a run that failed verification.

### Frozen benchmark and fresh tasks

The release scorer fetches [the frozen evaluation weights](https://huggingface.co/datasets/Son-Of-Zeus/halo-wsp-py-v4/blob/6ea581e8cce36710f7c8b7f5604cfb3efbbdae7e/assets/eval_weights.zip) even when using local JSONL files. Pass `--weights-file /path/to/eval_weights.zip` to use a local copy. The scorer checks the archive SHA-256 and compares each task's initial network hash with the original CSV. Keep `competition/artifacts/paired-h200/paired-results.csv` in the checkout. Missing or invalid weights fail the evaluation.

For new tasks, generate new rows with the same schema and different task seeds. Put them under the corresponding split filenames in a separate directory. Use the standalone runner with an isolated endpoint for each model. For example, for a new Hard split use

```bash
python -m editor.wsp_py.eval_runner --base-url "$URL" --model "$MODEL" --data-dir "$FRESH" --output-dir "$OUT" --splits hard --mode reason --seeds 0,1,2
```

This path uses the generator directly and never reads the frozen archive. Use the same generated rows and environment for both models.

### Select sampling seeds

Both commands accept `--seeds` with one seed or a comma-separated list of distinct nonnegative integers.
The default is `0,1,2`. Use the same list for both models. For example, run
`python -m editor.wsp_py.score base --seeds 7` and
`python -m editor.wsp_py.score trained --seeds 7` for 118 episodes each.
Sampling seeds control model responses. Task seeds come from the evaluation rows.
Use `editor.wsp_py.eval_runner` with a separate `--data-dir` and a running endpoint for fresh generated rows.
The release scorer verifies the published files.

### Verify both runs

Run both models in the same environment on the same host. Set `BASE_DIR` and
`TRAINED_DIR` to the output directories printed by the two commands.

```bash
python -m editor.wsp_py.compare_summaries --check-pair "$BASE_DIR" "$TRAINED_DIR"
python -m editor.wsp_py.compare_summaries "$BASE_DIR" "$TRAINED_DIR"
```

Use the first command only for the archived seed set (0, 1, 2). For other seed sets, use the second command to compare summaries. The first command checks every task ID, sampling seed and initial weight hash.
It exits with an error if any episode is missing, duplicated or unpaired.
It separately reports differences from the archived H200 run. Matching weights
do not guarantee identical sampled model responses.

The following observation applies to fresh generation. Hard and Transfer train small networks on the host CPU during task generation.
Seeded training can produce different tensor bytes across CPU and library builds.
With PyTorch 2.13.0+cpu on emulated Linux x86-64 (AVX2), initial weights matched
the archive for 2/34 Hard, 0/28 Transfer and 56/56 ModelZoo tasks. The original
base and trained runs matched for all 354 episodes. A locally matched pair
with archive differences is a new paired evaluation. Report it separately.

## What the splits measure

Training and evaluation use disjoint task seeds. For the standard synthetic classifier, the hard split changes the input dimension from 6 to 8, the hidden widths from 16 and 12 to 28, 20 and 14, and the output count from 4 to 5. Some hard tasks use familiar instructions and objectives, but different network weights can require different repairs.

The majority and parity tasks use familiar truth tables. The two refusal tasks ask about familiar constraints. The hard split also contains two repair requests with the same scaled network at seed 30001. Both count in the original episode totals.

Transfer tests edits on networks trained on real digits. ModelZoo tests edits on independently pretrained MNIST networks. Both retain the training tool interface.

## Training stages

1. Supply the released training files at `editor/wsp_py/data/sft_v3_train.jsonl` and `editor/wsp_py/data/grpo_v3_train.jsonl` in a scratch checkout. The generators are `build_dataset_v2.py` and `grpo_tasks.py`.
2. In Halo 1.3.0 run `bash editor/wsp_py/jobs/run_sft_v3.sh train`. Merge the epoch-two adapter using `python scripts/after_training/merge_peft_adapters.py --adapter_dir "$EP2" --output_dir "$MERGED"`, with EP2 pointing to the saved adapter and MERGED to an empty scratch directory.
3. Start the rollout server and trainer on separate GPUs. The launch definitions are in `jobs/hf_launch_grpo_v4.sh` and `jobs/grpo_orchestrator_wsp_py_v4.yaml`. Mount the project bundle at `/bundle`. The trainer uses a fresh LoRA on the merged SFT model. Use step 64. For independent retraining, use your own storage and disable Hub pushes on the trainer with `--push_to_hub=false`. The original cloud launcher targets the team's storage.

## Sources

See [the project notice](../NOTICE) for model and dataset credits, the ModelZoo conversion, and earlier pilot dependencies.

## Earlier experiments and tools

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
- `assets/` holds the manifest for 20 ModelZoo networks (CC BY 4.0). The [HF dataset](https://huggingface.co/datasets/Son-Of-Zeus/halo-wsp-py-v4/tree/main/assets) hosts the weights.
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

The loader checks the cache, then downloads the pinned HF archive (229 KB) and verifies its SHA-256.
If unavailable, it tries a local `mnist_seed.zip` (`editor/data/raw/` or the cache dir), then Zenodo via HTTP range
requests (only the 20 needed members, ~1 MB, not the 649 MB zip). MNIST test images come from `editor/data/vision_datasets`, the cache, or
a public mirror (md5-checked). Needs only `torch` + `numpy` (no torchvision / safetensors / sklearn).

For the published hashes, use the frozen release scorer. During fresh generation, hardware can affect the noise samples. On macOS with
PyTorch 2.15.0, both loaders produced identical task weights for all 56 tasks.
Eight tasks that use `torch.randn` differed from the archived Linux run after
noise was applied. The 20 source networks matched byte for byte.

```
PY=/workspace/wsp_py_env/.venv/bin/python
$PY -m editor.wsp_py.modelzoo_eval fetch --source hf        # download and verify all 20 networks
$PY -m editor.wsp_py.modelzoo_eval build                    # data/eval_modelzoo.jsonl (+ manifest) after verifying no-op / oracle / grade time
$PY -m editor.wsp_py.modelzoo_eval verify                   # just the checks
bash editor/wsp_py/jobs/run_modelzoo_eval.sh --dry-run      # GPU box: base + ep1 + ep2 on --splits modelzoo (MODES="reason" by default)
```
`run_modelzoo_eval.sh` uses local `checkpoints/sft-orchestrator-8b-wsp-py/checkpoint-*` if present, else downloads `ep1/` and `ep2/` from
`Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft` (private: needs your own `hf auth login` / `HF_TOKEN`), builds `eval_modelzoo.jsonl` if
missing, serves base+LoRAs in vLLM, runs `eval_runner --splits modelzoo --resume`, then prints `compare_summaries`.
`--splits all` still means `test,hard,transfer`; use `--splits modelzoo` or `--splits all,modelzoo`. `--resume` works per split, so a
`modelzoo` run re-runs nothing that is already in the output folder.
