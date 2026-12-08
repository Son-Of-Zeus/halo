# Halo competition workspace

- `HALO-NOTES.md`: working notes. `HALO-CONTEXT-README.md`: full source text of the competition guide and Halo docs.
- `calibration/`: IWIBench task-set work (Gemma 3 1B calibration, concept split, teacher edits, 4B harness check).

## Preferences (Pranav)

- Do web searches through the Firecrawl MCP.
- Compute for the IWIBench calibration and checks: Hugging Face Jobs only. Do not use Modal for it.
- Explanations: about 80% ASD-STE100 style.

## calibration/ commands

IWIBench source is pinned in `calibration/halo_iwi/__init__.py` (dataset revision and GitHub commit). It needs Python 3.11-3.13.

Local tests (CPU, stub target). First get the pinned source: `hf download hcltech-robotics/iwibench --repo-type dataset --revision <IWIBENCH_REVISION> --include "src/**" "data/*.json" --local-dir /tmp/iwibench`, and `scripts/development_baseline.py` from the GitHub commit.

```bash
cd calibration
IWI_BASELINE_SCRIPT=/path/to/development_baseline.py PYTHONPATH=/tmp/iwibench/src:. \
  uv run --no-project --python 3.12 --with pytest --with httpx pytest tests -q
```

GPU runs (need `hf auth login` with a write token that has the Gemma licence and Jobs credits):

```bash
calibration/jobs/launch.sh calib-1b            # l4x1: calibration + split + teacher on the 1B
calibration/jobs/launch.sh check-4b            # l4x1: official 4B set, no OpenAI key; use `check-4b l40sx1` on out-of-memory
hf jobs logs <job_id>                          # the summary is between SUMMARY_JSON_BEGIN / SUMMARY_JSON_END
```

Results upload to the private dataset `<user>/halo-iwi-calibration`.

## editor/ commands (weight-editing project, Dec 7)

Python: `cd editor && PYTHONPATH=. uv run --no-project --python 3.12 --with torch --with torchvision --with safetensors --with numpy --with pytest --with gymnasium --with httpx --with transformers <cmd>`.

- Tests: `pytest tests -q`
- Pilot tasks / solvers: `python -m weditor.pilot build`, `python -m weditor.pilot solve --solver scripted|noop|random|probefit|probefit64|probefit256`
- LLM runs: `python -m weditor.pilot run --model mistral-large-4|glm-5.4 [--reasoning-effort medium] [--tasks-file tasks/train/tasks.jsonl]`, then `python -m weditor.pilot report`
- Eval (judges' interface): `python -m weditor.eval run --server-url $VLLM_SERVER_URL --model <name> --seed S --tasks test|fresh:<N>`; vLLM launch command in `editor/EVAL.md`; fresh tasks: `python -m weditor.eval fresh --seed N`
- Base Orchestrator on HF Jobs: `editor/jobs/launch_orchestrator.sh` (clean bundle, never mount editor/ — it holds `.env`)
- `editor/.env` holds MISTRAL_API_KEY (chmod 600, gitignored). Never print, upload or commit it.
- Teacher: mistral-large-4, reasoning_effort medium. Checklist system prompt in `weditor/prompts.py` is fixed; do not edit without the lead.
