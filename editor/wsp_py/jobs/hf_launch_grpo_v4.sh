#!/usr/bin/env bash
# HF Jobs launch of wsp_py GRPO v4 (reward v4; PREPARED, NOT RUN) (Halo 1.3.0 grpo/environmental, environment_type wsp_py).
#
# Layout = Halo's documented online-GRPO pattern (human-docs/huggingface-jobs.md "Online GRPO in a network group"):
# the hopper training image ships NO vLLM, so it is TWO jobs in one --network-group, 1 GPU each (= 1 vLLM + 1 trainer):
#   job A  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0   vllm serve <merged v3 ep2>   (alias "vllm", port 8000)
#   job B  public.ecr.aws/whitecircle/halo:hopper-1.3.0        torchrun grpo_train.py <yaml> (reaches http://vllm:8000, the bare network-group alias)
# Our code reaches job B as a read-only bundle (-v <staged dir>:/bundle:ro, uploaded by `hf jobs run`):
#   /bundle/editor/wsp_py/{*.py, jobs/grpo_orchestrator_wsp_py_v4.yaml, data/grpo_v3_train.jsonl}
# with PYTHONPATH=/bundle:/workspace, so `editor.wsp_py.grpo_env` imports next to the image's Halo 1.3.0 and registers
# environment_type "wsp_py" before Halo's stock environmental.main runs (grpo_train.py). Ray actors inherit PYTHONPATH.
# When the trainer exits it writes /outputs/<run>/TRAINER_DONE; job A polls the shared bucket for it and stops vLLM, so
# the server does not idle until its timeout (fallback: its own --timeout, or `hf jobs cancel <id>`).
#
# Usage (repo root; HF_TOKEN in env, never printed). The merged v3 ep2 repo (hf_merge_v3_ep2.sh) already exists; v4 starts from it, not from the v3 GRPO adapter.
#   bash editor/wsp_py/jobs/hf_launch_grpo_v4.sh --smoke --dry-run   # print both commands for a 3-step smoke
#   bash editor/wsp_py/jobs/hf_launch_grpo_v4.sh --full  --dry-run   # print both commands for the 64-step run
#   bash editor/wsp_py/jobs/hf_launch_grpo_v4.sh --smoke --submit    # really submit (2x h200)
set -euo pipefail
# hf CLI: PATH first, else this box's venv copy (HF_BIN overrides).
HF_BIN="${HF_BIN:-$(command -v hf || echo /workspace/wsp_py_env/.venv/bin/hf)}"

RUN_KIND=""; MODE="--dry-run"
for a in "$@"; do
  case "$a" in
    --smoke|--full) RUN_KIND="${a#--}" ;;
    --dry-run|--submit) MODE="$a" ;;
    *) echo "usage: $0 --smoke|--full [--dry-run|--submit]" >&2; exit 2 ;;
  esac
done
[ -n "$RUN_KIND" ] || { echo "usage: $0 --smoke|--full [--dry-run|--submit]" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
FLAVOR="${FLAVOR:-h200}"
BUCKET="${BUCKET:-hf://buckets/Son-Of-Zeus/halo-runs}"
MODEL="${MODEL:-Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3-merged}"
YAML_REL="editor/wsp_py/jobs/grpo_orchestrator_wsp_py_v4.yaml"
DATA_REL="editor/wsp_py/data/grpo_v3_train.jsonl"
STAMP="$(date +%Y%m%d-%H%M%S)"
GROUP="wsp-grpo-v4-${RUN_KIND}-${STAMP}"

if [ "$RUN_KIND" = smoke ]; then
  RUN_DIR="/outputs/${GROUP}"   # unique per launch (GROUP carries the timestamp): retries never collide
  TIMEOUT="${TIMEOUT:-2h}"
  EXTRA="--max_steps=3 --save_steps=3 --warmup_steps=0 --push_to_hub=false --output_dir=${RUN_DIR}"
else
  RUN_DIR="/outputs/grpo-wsp-py-v4"; TIMEOUT="${TIMEOUT:-14h}"
  EXTRA="--output_dir=${RUN_DIR}"
fi

# ---- stage the bundle (only what the trainer needs; no secrets, no checkpoints)
STAGE="${STAGE:-${TMPDIR:-/tmp}/wsp-grpo-v4-bundle}"   # outside the repo: never committed
[ -f "$REPO_ROOT/$DATA_REL" ] || { echo "missing $DATA_REL: run python -m editor.wsp_py.grpo_tasks build" >&2; exit 1; }
rm -rf "$STAGE"; mkdir -p "$STAGE/editor/wsp_py/jobs" "$STAGE/editor/wsp_py/data"
cp "$REPO_ROOT"/editor/wsp_py/*.py "$STAGE/editor/wsp_py/"
cp "$REPO_ROOT/$YAML_REL" "$STAGE/$YAML_REL"
cp "$REPO_ROOT/$DATA_REL" "$STAGE/$DATA_REL"
echo "== staged bundle: $STAGE ($(du -sh "$STAGE" | cut -f1), $(find "$STAGE" -type f | wc -l) files)"

VLLM_INNER="vllm serve ${MODEL} --port 8000 --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.90 \
--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
--weight-transfer-config '{\"backend\":\"nccl\"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
--enable-prefix-caching & P=\$!; \
while kill -0 \$P 2>/dev/null; do [ -f ${RUN_DIR}/TRAINER_DONE ] && { echo 'trainer done: stopping vLLM'; kill \$P; }; sleep 60; done; wait \$P || true"

TRAIN_INNER="set -uo pipefail; mkdir -p ${RUN_DIR}; rm -f ${RUN_DIR}/TRAINER_DONE; \
trap 'date -u > ${RUN_DIR}/TRAINER_DONE' EXIT; cd /workspace && \
torchrun --nproc_per_node=1 /bundle/editor/wsp_py/grpo_train.py /bundle/${YAML_REL} \
--rollout_server_url=http://vllm:8000 ${EXTRA}"

VLLM_CMD=("$HF_BIN" jobs run --detach --name "${GROUP}-vllm" --flavor "$FLAVOR" --timeout "$TIMEOUT"
  --network-group "$GROUP" --network-alias vllm
  --secrets HF_TOKEN -e VLLM_SERVER_DEV_MODE=1 -e HF_HOME=/outputs/hf
  -v "$BUCKET:/outputs"
  "$VLLM_IMAGE" -- bash -lc "$VLLM_INNER")
TRAIN_CMD=("$HF_BIN" jobs run --detach --name "${GROUP}-trainer" --flavor "$FLAVOR" --timeout "$TIMEOUT"
  --network-group "$GROUP"
  --secrets HF_TOKEN
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/outputs/hf
  -e PYTHONPATH=/bundle:/workspace -e DIST_NCCL_TIMEOUT_MINUTES=60
  -v "$STAGE:/bundle:ro"
  -v "$BUCKET:/outputs"
  "$TRAIN_IMAGE" -- bash -lc "$TRAIN_INNER")

echo "== wsp_py GRPO v4 [$RUN_KIND] ($MODE) network group $GROUP, 2 x $FLAVOR, timeout $TIMEOUT each, output $RUN_DIR"
echo "-- job A (vLLM rollout server):"; printf '%q ' "${VLLM_CMD[@]}"; echo
echo "-- job B (Halo trainer):";        printf '%q ' "${TRAIN_CMD[@]}"; echo
if [ "$MODE" = "--submit" ]; then
  [ -x "$HF_BIN" ] || command -v "$HF_BIN" >/dev/null || { echo "hf CLI not found (set HF_BIN)" >&2; exit 1; }
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN not set in env (needed for --secrets HF_TOKEN)" >&2; exit 1; }
  "${VLLM_CMD[@]}"
  "${TRAIN_CMD[@]}"
  echo "submitted. Monitor: hf jobs ls; hf jobs logs <id>. Stop both: hf jobs cancel <id>"
else
  echo "(dry run: nothing submitted)"
fi
