#!/usr/bin/env bash
# SFT v3 (gradient-free) — LoRA SFT on editor/wsp_py/data/sft_v3_train.jsonl into a DISTINCT
# checkpoint dir so the v1 and v2 checkpoints are never overwritten.
# NOT run by the agent: needs a GPU box. From the repo root:
#   bash editor/wsp_py/jobs/run_sft_v3.sh smoke [--dry-run]   # 3 training steps + decoded samples
#   bash editor/wsp_py/jobs/run_sft_v3.sh train [--dry-run]   # full 2-epoch SFT
#   bash editor/wsp_py/jobs/run_sft_v3.sh all   [--dry-run]   # train only (eval via run_step3 / run_modelzoo with CKPT_DIR)
#
# After train, compare base vs v1 vs v2 by pointing eval scripts at the two checkpoint dirs, e.g.:
#   CKPT_DIR=checkpoints/sft-orchestrator-8b-wsp-py \
#     bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh eval
#   CKPT_DIR=checkpoints/sft-orchestrator-8b-wsp-py-v3 MODELS="base ep1 ep2" \
#     bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh eval
# (or run_modelzoo_eval.sh with the same CKPT_DIR / MODELS overrides)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO"
STAGE="${1:-}"; DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
case "$STAGE" in smoke|train|all) ;; *) echo "usage: $0 {smoke|train|all} [--dry-run]" >&2; exit 2 ;; esac
if [ -z "${PY:-}" ]; then
  if [ -x /workspace/vllm-venv/bin/python ]; then PY=/workspace/vllm-venv/bin/python; else PY=python; fi
fi
CFG=editor/wsp_py/jobs/sft_orchestrator_wsp_py_v3.yaml
CKPT_DIR=${CKPT_DIR:-checkpoints/sft-orchestrator-8b-wsp-py-v3}
DATA=editor/wsp_py/data/sft_v3_train.jsonl
say() { echo "$*"; }
die() { echo "ERROR: $*" >&2; exit 2; }
[ "$DRY" = 1 ] && say "DRY RUN: nothing below is executed."

do_smoke() {
  local cmd=("$PY" scripts/training/sft.py "$CFG" --report_to=none --max_steps=3 --log_decoded_samples=true
             --output_dir=checkpoints/sft-orchestrator-8b-wsp-py-v3-smoke)
  say "+ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${cmd[*]}"
  [ "$DRY" = 1 ] || { [ -f "$DATA" ] || die "$DATA missing (run: python -m editor.wsp_py.build_dataset_v2 --version v3)"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}"; }
  say "CHECK the decoded samples: <think> blocks present, <tool_call> tags present, loss only on assistant turns."
  say "Confirm no torch.optim / .backward appear in the decoded tool calls."
}
do_train() {
  local cmd=("$PY" scripts/training/sft.py "$CFG" --report_to=none --output_dir="$CKPT_DIR")
  say "+ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${cmd[*]}"
  [ "$DRY" = 1 ] || { [ -f "$DATA" ] || die "$DATA missing (run: python -m editor.wsp_py.build_dataset_v2 --version v3)"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}"; }
  say "Checkpoints written under $CKPT_DIR (distinct from v1 and v2)."
}

case "$STAGE" in
  smoke) do_smoke ;;
  train) do_train ;;
  all)   do_train ;;
esac
exit 0
