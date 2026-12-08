#!/usr/bin/env bash
# Evaluate the SFT LoRA checkpoints (and optionally the base model) on the weditor TEST set, on ONE local GPU.
#
# One vLLM server serves the base model plus the LoRA adapters; weditor.eval then runs for every
# model x mode x seed you ask for. Nothing is uploaded and no HF Job / Modal is used.
#
#   models: base | ep1 | ep2 | ep3     (ep1/2/3 = checkpoint-15/30/45 = end of SFT epoch 1/2/3)
#   modes:  noreason  = WEDITOR_SEND_REASONING=0  (earlier-turn reasoning NOT sent back)
#           reasoning = WEDITOR_SEND_REASONING=1  (earlier-turn reasoning sent back; the weditor default and
#                       the format the SFT rows were rendered in)
#
# Environment (all optional):
#   MODELS           default "ep3 ep2 ep1"   (run in that order; add "base" for a same-hardware baseline; the earlier
#                    base baselines are printed under the table)
#   MODES            default "reasoning noreason"
#   SEEDS            default "0 1 2"         (commas also fine)
#   CKPT_DIR         default /workspace/checkpoints/sft-orchestrator-8b-weditor
#   CKPT_EP1/2/3     override one adapter directory (default $CKPT_DIR/checkpoint-15 / -30 / -45)
#   OUT_ROOT         default results/sft_eval (relative to editor/)
#   PY               python that has vllm + weditor deps (default /workspace/vllm-venv/bin/python if present)
#   SEED_PARALLEL    default 3: seeds of one (model, mode) run at the same time against the server. Use 1 to run
#                    seeds one after another like the HF job (slower, but exactly the old load pattern).
#   CONCURRENCY      default 16 (per weditor.eval process, as in the earlier runs)
#   GPU_UTIL         default 0.90 (--gpu-memory-utilization)
#   PORT             default 8000
#   SERVER_URL       if set (e.g. http://127.0.0.1:8000), do NOT start vLLM; use that server (it must serve the names
#                    nvidia/Nemotron-Orchestrator-8B, ep1, ep2, ep3 as needed)
#   FORCE=1          re-run (model, mode, seed) combos that already have a complete rows.jsonl (default: skip them)
#   DRY_RUN=1        print what would run and exit
#
# Examples:
#   bash jobs/eval_sft_local.sh                              # ep3, ep2, ep1 x both modes x 3 seeds
#   MODELS=ep3 MODES=reasoning SEEDS=0 bash jobs/eval_sft_local.sh    # quick first check, one seed
#   MODELS="base ep3" bash jobs/eval_sft_local.sh
#   bash jobs/eval_sft_local.sh assets                       # fetch the test nets (data/ is not in git); run once
#   bash jobs/eval_sft_local.sh summary                      # only print the summary table
set -uo pipefail
cd "$(dirname "$0")/.."   # editor/ : weditor.eval resolves tasks/ and data/ relative to it

BASE_MODEL="nvidia/Nemotron-Orchestrator-8B"
MODELS=${MODELS:-"ep3 ep2 ep1"}
MODES=${MODES:-"reasoning noreason"}
SEEDS=${SEEDS:-"0 1 2"}
CKPT_DIR=${CKPT_DIR:-/workspace/checkpoints/sft-orchestrator-8b-weditor}
OUT_ROOT=${OUT_ROOT:-results/sft_eval}
SEED_PARALLEL=${SEED_PARALLEL:-3}
CONCURRENCY=${CONCURRENCY:-16}
GPU_UTIL=${GPU_UTIL:-0.90}
PORT=${PORT:-8000}
SERVER_URL=${SERVER_URL:-}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}
if [ -z "${PY:-}" ]; then
  if [ -x /workspace/vllm-venv/bin/python ]; then PY=/workspace/vllm-venv/bin/python; else PY=python; fi
fi
MODELS=${MODELS//,/ }; MODES=${MODES//,/ }; SEEDS=${SEEDS//,/ }

if [ "${1:-}" = "summary" ]; then exec "$PY" jobs/eval_sft_summary.py "$OUT_ROOT"; fi
if [ "${1:-}" = "assets" ]; then
  # editor/data/ is gitignored, so a fresh clone lacks the test nets. Fetch them from the private HF dataset
  # (needs HF_TOKEN in the environment or a prior `hf auth login`): generated_nets/test + the CartPole test policies/states.
  EVAL_ASSETS_REPO=${EVAL_ASSETS_REPO:-Son-Of-Zeus/halo-weditor-eval} "$PY" - <<'PYEOF'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
d = Path(snapshot_download(os.environ["EVAL_ASSETS_REPO"], repo_type="dataset",
                           allow_patterns=["generated_nets_test/*", "test_pool_nets/cartpole/*"]))
shutil.copytree(d / "generated_nets_test", "data/generated_nets/test", dirs_exist_ok=True)
shutil.copytree(d / "test_pool_nets" / "cartpole", "data/nets/cartpole", dirs_exist_ok=True)
print("assets ready:", len(list(Path("data/generated_nets/test").glob("*"))), "test nets,",
      len(list(Path("data/nets/cartpole").glob("*"))), "cartpole files")
PYEOF
  exit $?
fi

die() { echo "ERROR: $*" >&2; exit 2; }
command -v curl >/dev/null || die "curl is needed"

ckpt_for() {
  case "$1" in
    ep1) echo "${CKPT_EP1:-$CKPT_DIR/checkpoint-15}" ;;
    ep2) echo "${CKPT_EP2:-$CKPT_DIR/checkpoint-30}" ;;
    ep3) echo "${CKPT_EP3:-$CKPT_DIR/checkpoint-45}" ;;
  esac
}
served_name() { if [ "$1" = base ]; then echo "$BASE_MODEL"; else echo "$1"; fi; }

# ---- validate the request -------------------------------------------------------------------------------------
[ -n "$MODELS" ] && [ -n "$MODES" ] && [ -n "$SEEDS" ] || die "MODELS, MODES and SEEDS must not be empty"
for s in $SEEDS; do case "$s" in ''|*[!0-9]*) die "bad seed '$s'" ;; esac; done
for m in $MODES; do case "$m" in reasoning|noreason) ;; *) die "bad mode '$m' (reasoning|noreason)" ;; esac; done
LORA_ARGS=()
for m in $MODELS; do
  case "$m" in
    base) ;;
    ep1|ep2|ep3)
      d=$(ckpt_for "$m")
      [ -f "$d/adapter_config.json" ] && [ -f "$d/adapter_model.safetensors" ] || die "$m: $d has no adapter_config.json / adapter_model.safetensors"
      "$PY" - "$d" <<'PYEOF' || die "$m: adapter check failed"
import json, sys
c = json.load(open(sys.argv[1] + "/adapter_config.json"))
assert c.get("peft_type") == "LORA", f"peft_type={c.get('peft_type')}"
assert c.get("r", 0) <= 64, f"rank {c.get('r')} > 64: raise --max-lora-rank"
assert not c.get("use_dora") and not c.get("modules_to_save") and not c.get("lora_bias"), "adapter has features vLLM rejects"
from safetensors import safe_open
with safe_open(sys.argv[1] + "/adapter_model.safetensors", "pt") as f:
    keys = list(f.keys())
bad = [k for k in keys if not (k.startswith("base_model.model.model.layers.") and (".lora_A.weight" in k or ".lora_B.weight" in k))]
assert not bad, f"unexpected adapter key names, e.g. {bad[:3]}"
print(f"adapter ok: {sys.argv[1]} r={c['r']} alpha={c['lora_alpha']} tensors={len(keys)} base={c.get('base_model_name_or_path')}")
PYEOF
      LORA_ARGS+=("$m=$d")
      ;;
    *) die "bad model '$m' (base|ep1|ep2|ep3)" ;;
  esac
done

# ---- plan: skip combos that are already complete -----------------------------------------------------------
complete() { # rows.jsonl exists and has 60 rows (the test set size)
  [ -f "$1/rows.jsonl" ] && [ "$(grep -c . "$1/rows.jsonl")" -ge 60 ]
}
PLAN=()
for m in $MODELS; do for mode in $MODES; do for s in $SEEDS; do   # model outermost: the first model finishes both modes before the next starts
  out="$OUT_ROOT/${m}_${mode}/seed${s}"
  if [ "$FORCE" != 1 ] && complete "$out"; then echo "skip (complete): $out"; else PLAN+=("$m $mode $s"); fi
done; done; done
echo "to run: ${#PLAN[@]} (model mode seed) runs, 60 episodes each:"; printf '  %s\n' "${PLAN[@]:-}"
if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN=1: stopping."; exit 0; fi
if [ "${#PLAN[@]}" -eq 0 ]; then "$PY" jobs/eval_sft_summary.py "$OUT_ROOT"; exit 0; fi
mkdir -p "$OUT_ROOT"

# ---- data the eval needs (MNIST is downloaded once here so parallel runs do not race) ------------------------------
for p in tasks/test/tasks.jsonl data/generated_nets/test data/nets/cartpole/manifest.jsonl; do [ -e "$p" ] || die "missing editor/$p: run  bash jobs/eval_sft_local.sh assets"; done
"$PY" -c "from weditor.data import load_mnist; load_mnist(); print('MNIST ready')" || die "could not load MNIST"

# ---- vLLM server ---------------------------------------------------------------------------------------------------
VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "stopping vLLM (pid $VLLM_PID)"; kill "$VLLM_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
    kill -9 "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'echo interrupted; exit 130' INT TERM

if [ -z "$SERVER_URL" ]; then
  SERVER_URL="http://127.0.0.1:$PORT"
  if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then die "port $PORT is already in use"; fi
  cmd=("$PY" -m vllm.entrypoints.openai.api_server
       --model "$BASE_MODEL" --dtype bfloat16 --max-model-len 40960
       --gpu-memory-utilization "$GPU_UTIL"
       --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
       --port "$PORT")
  if [ "${#LORA_ARGS[@]}" -gt 0 ]; then
    cmd+=(--enable-lora --max-lora-rank 64 --max-loras "${#LORA_ARGS[@]}" --lora-modules "${LORA_ARGS[@]}")
  fi
  echo "starting vLLM: ${cmd[*]}"
  VLLM_USE_FLASHINFER_SAMPLER=0 "${cmd[@]}" >"$OUT_ROOT/vllm.log" 2>&1 &
  VLLM_PID=$!
  echo "waiting for vLLM (log: $OUT_ROOT/vllm.log) ..."
  ready=0
  for i in $(seq 1 600); do   # up to 30 min
    kill -0 "$VLLM_PID" 2>/dev/null || { tail -40 "$OUT_ROOT/vllm.log"; die "vLLM exited during startup"; }
    if curl -sf "$SERVER_URL/v1/models" >"$OUT_ROOT/models.json" 2>/dev/null; then ready=1; break; fi
    sleep 3
  done
  [ "$ready" = 1 ] || { tail -40 "$OUT_ROOT/vllm.log"; die "vLLM did not become ready in 30 min"; }
  echo "vLLM ready after ~$((i*3)) s"
fi

# every requested name must be served; one tiny request per name proves the LoRA actually resolves
for m in $MODELS; do
  name=$(served_name "$m")
  code=$(curl -s -o "$OUT_ROOT/smoke_$m.json" -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "{\"model\":\"$name\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":16}" \
    "$SERVER_URL/v1/chat/completions")
  [ "$code" = 200 ] || { cat "$OUT_ROOT/smoke_$m.json"; echo; die "model '$name' is not served (HTTP $code)"; }
  echo "smoke ok: $name"
done

# ---- the runs --------------------------------------------------------------------------------------------------------
FAILED=0
run_one() { # model mode seed
  local m=$1 mode=$2 s=$3 out="$OUT_ROOT/${1}_${2}/seed${3}" send=1 t0=$SECONDS
  [ "$mode" = noreason ] && send=0
  mkdir -p "$out"; rm -f "$out/rows.jsonl" "$out/summary.json"
  WEDITOR_SEND_REASONING=$send "$PY" -m weditor.eval run --server-url "$SERVER_URL" --model orchestrator-8b \
    --model-id "$(served_name "$m")" --seed "$s" --tasks test --concurrency "$CONCURRENCY" --out "$out" >"$out/eval.log" 2>&1
  local code=$?
  echo "EVAL model=$m mode=$mode seed=$s exit=$code WALL_TIME_SEC=$((SECONDS-t0))"
  return $code
}

i=0
while [ "$i" -lt "${#PLAN[@]}" ]; do
  # take up to SEED_PARALLEL consecutive plan entries that share (model, mode), and run them together
  read -r m mode s <<<"${PLAN[$i]}"; batch=("$s"); j=$((i+1))
  while [ "$j" -lt "${#PLAN[@]}" ] && [ "${#batch[@]}" -lt "$SEED_PARALLEL" ]; do
    read -r m2 mode2 s2 <<<"${PLAN[$j]}"
    [ "$m2" = "$m" ] && [ "$mode2" = "$mode" ] || break
    batch+=("$s2"); j=$((j+1))
  done
  echo "=== $(date '+%H:%M:%S') $m / $mode / seeds ${batch[*]} ==="
  pids=()
  for s in "${batch[@]}"; do run_one "$m" "$mode" "$s" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || FAILED=1; done
  "$PY" jobs/eval_sft_summary.py "$OUT_ROOT" | sed -n '1,12p'
  i=$j
done

echo
echo "================ SUMMARY ($OUT_ROOT) ================"
"$PY" jobs/eval_sft_summary.py "$OUT_ROOT"
[ "$FAILED" = 0 ] || { echo "SOME RUNS FAILED: see $OUT_ROOT/*/seed*/eval.log" >&2; exit 1; }
