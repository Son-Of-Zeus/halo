#!/usr/bin/env bash
# STEP 3 — LoRA SFT on editor/wsp_py/data/sft_train.jsonl, then serve base + ep1 + ep2 and run the SAME
# eval_runner comparison as Step 2.
# NOT run by the agent: this needs a GPU box. From anywhere:
#   bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh smoke [--dry-run]   # 3 training steps + decoded samples
#   bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh train [--dry-run]   # full 2-epoch SFT (~94 steps)
#   bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh eval  [--dry-run]   # base + ep1 + ep2, same flags as Step 2
#   bash editor/wsp_py/jobs/run_step3_sft_and_eval.sh all   [--dry-run]   # train, then eval (no smoke)
# Recommended order: Step 2 (base eval) -> smoke -> look at the decoded samples -> train -> eval.
#
# Environment (all optional):
#   PY, MODES (default "noreason reason"), SEEDS, SPLITS, TEMPERATURE, REP_PENALTY, MAX_TURNS, CONCURRENCY,
#   LIMIT, OUT_ROOT, PORT, GPU_UTIL  -- same meaning/defaults as run_step2_base_eval.sh
#   MODELS        default "base ep1 ep2"; base is skipped for free if Step 2 already finished with the same OUT_ROOT/modes
#   CKPT_DIR      default checkpoints/sft-orchestrator-8b-wsp-py  (ep1 = lowest checkpoint-N, ep2 = highest)
#   CKPT_EP1/EP2  override one adapter directory
#   SERVER_URL    use an already running server (it must serve the names base/ep1/ep2 you ask for)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO"
STAGE="${1:-}"; DRY=0; [ "${2:-}" = "--dry-run" ] && DRY=1
case "$STAGE" in smoke|train|eval|all) ;; *) echo "usage: $0 {smoke|train|eval|all} [--dry-run]" >&2; exit 2 ;; esac
if [ -z "${PY:-}" ]; then
  if [ -x /workspace/vllm-venv/bin/python ]; then PY=/workspace/vllm-venv/bin/python; else PY=python; fi
fi
BASE_MODEL=nvidia/Nemotron-Orchestrator-8B
CFG=editor/wsp_py/jobs/sft_orchestrator_wsp_py.yaml
CKPT_DIR=${CKPT_DIR:-checkpoints/sft-orchestrator-8b-wsp-py}
MODELS=${MODELS:-"base ep1 ep2"}
MODES=${MODES:-"noreason reason"}
SEEDS=${SEEDS:-0,1,2}
SPLITS=${SPLITS:-test,hard,transfer}
TEMPERATURE=${TEMPERATURE:-0.6}
MAX_TURNS=${MAX_TURNS:-15}
CONCURRENCY=${CONCURRENCY:-8}
OUT_ROOT=${OUT_ROOT:-editor/wsp_py/results/eval}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.90}
SERVER_URL=${SERVER_URL:-}
VLLM_PID=""
trap 'if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then echo "stopping vLLM"; kill "$VLLM_PID" 2>/dev/null || true; fi' EXIT
say() { echo "$*"; }
die() { echo "ERROR: $*" >&2; exit 2; }
[ "$DRY" = 1 ] && say "DRY RUN: nothing below is executed."
EXTRA=()
[ -n "${REP_PENALTY:-}" ] && EXTRA+=(--repetition-penalty "$REP_PENALTY")
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")

do_smoke() {
  local cmd=("$PY" scripts/training/sft.py "$CFG" --report_to=none --max_steps=3 --log_decoded_samples=true
             --output_dir=checkpoints/sft-orchestrator-8b-wsp-py-smoke)
  say "+ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${cmd[*]}"
  [ "$DRY" = 1 ] || { [ -f editor/wsp_py/data/sft_train.jsonl ] || die "editor/wsp_py/data/sft_train.jsonl missing"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}"; }
  say "CHECK the decoded samples: <think> blocks present, <tool_call> tags present, loss only on assistant turns."
}
do_train() {
  local cmd=("$PY" scripts/training/sft.py "$CFG" --report_to=none)
  say "+ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${cmd[*]}"
  [ "$DRY" = 1 ] || { [ -f editor/wsp_py/data/sft_train.jsonl ] || die "editor/wsp_py/data/sft_train.jsonl missing"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${cmd[@]}"; }
}

ckpt_for() { # ep1 -> lowest checkpoint-N, ep2 -> highest
  local which=$1 var="CKPT_${1^^}"
  [ -n "${!var:-}" ] && { echo "${!var}"; return; }
  local list; list=$(ls -d "$CKPT_DIR"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n) || true
  [ -n "$list" ] || return 1
  if [ "$which" = ep1 ]; then echo "$CKPT_DIR/checkpoint-$(echo "$list" | head -1)"; else echo "$CKPT_DIR/checkpoint-$(echo "$list" | tail -1)"; fi
}

do_eval() {
  local lora=() m d
  for m in $MODELS; do
    case "$m" in
      base) ;;
      ep1|ep2)
        if [ "$DRY" = 1 ]; then lora+=("$m=$CKPT_DIR/<checkpoint-N for $m>"); continue; fi
        d=$(ckpt_for "$m") || die "no checkpoints under $CKPT_DIR (run the train stage first)"
        [ -f "$d/adapter_config.json" ] && [ -f "$d/adapter_model.safetensors" ] || die "$m: $d has no adapter files"
        "$PY" - "$d" <<'PYEOF' || die "$m: adapter check failed"
import json, sys
c = json.load(open(sys.argv[1] + "/adapter_config.json"))
assert c.get("peft_type") == "LORA", c.get("peft_type")
assert c.get("r", 0) <= 64, "rank > 64: raise --max-lora-rank"
assert not c.get("use_dora") and not c.get("modules_to_save") and not c.get("lora_bias"), "adapter features vLLM rejects"
print("adapter ok:", sys.argv[1], "r=%s alpha=%s" % (c["r"], c["lora_alpha"]))
PYEOF
        lora+=("$m=$d") ;;
      *) die "bad model '$m' (base|ep1|ep2)" ;;
    esac
  done
  if [ -z "$SERVER_URL" ]; then
    SERVER_URL="http://127.0.0.1:$PORT"
    local cmd=("$PY" -m vllm.entrypoints.openai.api_server --model "$BASE_MODEL" --dtype bfloat16 --max-model-len 40960
               --gpu-memory-utilization "$GPU_UTIL" --enable-auto-tool-choice --tool-call-parser hermes
               --reasoning-parser qwen3 --port "$PORT")
    if [ "${#lora[@]}" -gt 0 ]; then cmd+=(--enable-lora --max-lora-rank 64 --max-loras "${#lora[@]}" --lora-modules "${lora[@]}"); fi
    say "+ VLLM_USE_FLASHINFER_SAMPLER=0 ${cmd[*]} > $OUT_ROOT/vllm_sft.log &"
    if [ "$DRY" = 0 ]; then
      mkdir -p "$OUT_ROOT"
      if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then die "port $PORT already in use"; fi
      "$PY" -c "import sklearn" 2>/dev/null || "$PY" -m pip install -q scikit-learn
      VLLM_USE_FLASHINFER_SAMPLER=0 "${cmd[@]}" >"$OUT_ROOT/vllm_sft.log" 2>&1 &
      VLLM_PID=$!
      local ok=0 i
      for i in $(seq 1 600); do
        kill -0 "$VLLM_PID" 2>/dev/null || { tail -40 "$OUT_ROOT/vllm_sft.log"; die "vLLM exited during startup"; }
        if curl -sf "$SERVER_URL/health" >/dev/null 2>&1; then ok=1; break; fi
        sleep 3
      done
      [ "$ok" = 1 ] || die "vLLM not healthy after 30 min"
      for m in $MODELS; do   # one tiny request per served name proves each LoRA resolves
        local name="$m"; [ "$m" = base ] && name="$BASE_MODEL"
        code=$(curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
          -d "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":8}" "$SERVER_URL/v1/chat/completions")
        [ "$code" = 200 ] || die "model '$name' is not served (HTTP $code)"
        echo "smoke ok: $name"
      done
    fi
  fi
  local dirs=()
  for m in $MODELS; do
    local name="$m"; [ "$m" = base ] && name="$BASE_MODEL"
    for mode in $MODES; do
      case "$mode" in noreason|reason) ;; *) die "bad mode '$mode'" ;; esac
      local cmd=("$PY" -m editor.wsp_py.eval_runner --base-url "$SERVER_URL/v1" --model "$name" --splits "$SPLITS"
                 --seeds "$SEEDS" --mode "$mode" --temperature "$TEMPERATURE" --max-turns "$MAX_TURNS"
                 --concurrency "$CONCURRENCY" --output-dir "$OUT_ROOT/${m}_${mode}" --resume ${EXTRA[@]+"${EXTRA[@]}"})
      say "+ ${cmd[*]}"
      [ "$DRY" = 1 ] || "${cmd[@]}"
      dirs+=("$OUT_ROOT/${m}_${mode}")
    done
  done
  for mode in $MODES; do
    local d2=(); for m in $MODELS; do d2+=("$OUT_ROOT/${m}_${mode}"); done
    say "+ $PY -m editor.wsp_py.compare_summaries ${d2[*]}"
    [ "$DRY" = 1 ] || "$PY" -m editor.wsp_py.compare_summaries "${d2[@]}"
  done
}

case "$STAGE" in
  smoke) do_smoke ;;
  train) do_train ;;
  eval)  do_eval ;;
  all)   do_train; do_eval ;;
esac
exit 0
