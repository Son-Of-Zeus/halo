# Legacy WEDITOR pilot evaluation

For the submitted evaluation, see [WSP-Python](wsp_py/README.md).
The pilot uses local network files under `editor/data/nets/`. With those files
available, run `PYTHONPATH=. python -m weditor.pilot build` from `editor/`
to regenerate the pilot tasks before running the pilot tests.

Launch vLLM exactly as in the pilot job:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve nvidia/Nemotron-Orchestrator-8B \
  --dtype bfloat16 --max-model-len 40960 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

Run:

```bash
python -m weditor.eval run --server-url $VLLM_SERVER_URL --model orchestrator-8b \
  --seed S --tasks test --concurrency 16 --out results/eval/seedS
```

Use `--tasks fresh:N` after generating it with `python -m weditor.eval fresh --seed N`.
