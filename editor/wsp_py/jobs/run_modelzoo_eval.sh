#!/usr/bin/env bash
# MODELZOO TRANSFER EVAL — score base / ep1 / ep2 on the `modelzoo` split: real third-party ModelZoo MNIST CNNs
# (Schuerholt et al., NeurIPS 2022), see editor/wsp_py/modelzoo_eval.py.
# NOT run by the agent: this needs a GPU box with vLLM. From the repo root:
#   bash editor/wsp_py/jobs/run_modelzoo_eval.sh --dry-run   # print every command, execute nothing
#   bash editor/wsp_py/jobs/run_modelzoo_eval.sh             # fetch adapters if missing -> build split if missing -> vLLM -> eval -> compare
# Steps (each is skipped when already done, so re-running resumes):
#   1. ep1/ep2 LoRA adapters: use local $CKPT_DIR/checkpoint-N (ep1 = lowest N, ep2 = highest N, needs >= 2) if present,
#      else download ep1/* and ep2/* from the private HF repo $HF_REPO (uses your existing `hf auth login` / $HF_TOKEN; never printed).
#   2. editor/wsp_py/data/eval_modelzoo.jsonl: built with `python -m editor.wsp_py.modelzoo_eval build` if missing
#      (CPU only, downloads the 20 checkpoints from the pinned HF dataset on first use).
#   3. vLLM (same flags as run_step3_sft_and_eval.sh) serving base + ep1 + ep2 as LoRA modules.
#   4. eval_runner --splits modelzoo for each model/mode with --resume, then compare_summaries.
#
# Environment (all optional):
#   PY, MODELS (default "base ep1 ep2"), MODES (default "reason"; e.g. MODES="noreason reason"), SEEDS (0,1,2), TEMPERATURE (0.6),
#   MAX_TURNS (15), CONCURRENCY (8), LIMIT, REP_PENALTY, PORT (8000), GPU_UTIL (0.90), SERVER_URL (use a running server),
#   OUT_ROOT (editor/wsp_py/results/eval_modelzoo), CKPT_DIR (checkpoints/sft-orchestrator-8b-wsp-py), CKPT_EP1/CKPT_EP2,
#   HF_REPO (Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft), HF_DIR (checkpoints/sft-orchestrator-8b-wsp-py-hf),
#   PER_FAMILY (8, tasks per family when building), VERIFY=1 (also run the oracle/no-op verification after building).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO"
DRY=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
  esac
done
if [ -z "${PY:-}" ]; then
  if [ -x /workspace/vllm-venv/bin/python ]; then PY=/workspace/vllm-venv/bin/python; else PY=python; fi
fi
BASE_MODEL=nvidia/Nemotron-Orchestrator-8B
MODELS=${MODELS:-"base ep1 ep2"}
MODES=${MODES:-"reason"}
SEEDS=${SEEDS:-0,1,2}
TEMPERATURE=${TEMPERATURE:-0.6}
MAX_TURNS=${MAX_TURNS:-15}
CONCURRENCY=${CONCURRENCY:-8}
OUT_ROOT=${OUT_ROOT:-editor/wsp_py/results/eval_modelzoo}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.90}
SERVER_URL=${SERVER_URL:-}
CKPT_DIR=${CKPT_DIR:-checkpoints/sft-orchestrator-8b-wsp-py}
HF_REPO=${HF_REPO:-Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft}
HF_DIR=${HF_DIR:-checkpoints/sft-orchestrator-8b-wsp-py-hf}
PER_FAMILY=${PER_FAMILY:-8}
EVAL_FILE=editor/wsp_py/data/eval_modelzoo.jsonl
VLLM_PID=""
trap 'if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then echo "stopping vLLM"; kill "$VLLM_PID" 2>/dev/null || true; fi' EXIT
say() { echo "$*"; }
die() { echo "ERROR: $*" >&2; exit 2; }
[ "$DRY" = 1 ] && say "DRY RUN: nothing below is executed."
EXTRA=()
[ -n "${REP_PENALTY:-}" ] && EXTRA+=(--repetition-penalty "$REP_PENALTY")
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
for m in $MODELS; do case "$m" in base|ep1|ep2) ;; *) die "bad model '$m' (base|ep1|ep2)" ;; esac; done
for mode in $MODES; do case "$mode" in noreason|reason) ;; *) die "bad mode '$mode'" ;; esac; done
NEED_ADAPTERS=0
for m in $MODELS; do [ "$m" = base ] || NEED_ADAPTERS=1; done

local_ckpt() { # $1 = ep1|ep2 -> prints the local adapter dir, or nothing (also nothing if fewer than 2 checkpoints exist)
  local var=CKPT_EP1
  if [ "$1" = ep2 ]; then var=CKPT_EP2; fi
  if [ -n "${!var:-}" ]; then echo "${!var}"; return 0; fi
  local list; list=$(ls -d "$CKPT_DIR"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n) || true
  [ "$(echo "$list" | grep -c .)" -ge 2 ] || return 1
  if [ "$1" = ep1 ]; then echo "$CKPT_DIR/checkpoint-$(echo "$list" | head -1)"; else echo "$CKPT_DIR/checkpoint-$(echo "$list" | tail -1)"; fi
}

resolve_adapters() { # sets D_EP1 / D_EP2 (downloading from HF only when local ones are absent)
  D_EP1=""; D_EP2=""
  [ "$NEED_ADAPTERS" = 1 ] || return 0
  D_EP1=$(local_ckpt ep1) || D_EP1=""
  D_EP2=$(local_ckpt ep2) || D_EP2=""
  if [ "$DRY" = 1 ]; then
    if [ -z "$D_EP1" ] || [ -z "$D_EP2" ]; then
      say "+ $PY -c \"from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', allow_patterns=['ep1/*','ep2/*'], local_dir='$HF_DIR')\"   # only if the adapters are not found under $CKPT_DIR"
    fi
    [ -n "$D_EP1" ] || D_EP1="$HF_DIR/ep1"
    [ -n "$D_EP2" ] || D_EP2="$HF_DIR/ep2"
    return 0
  fi
  if [ -z "$D_EP1" ] || [ -z "$D_EP2" ]; then
    say "local adapters not found under $CKPT_DIR -> downloading ep1/ep2 from $HF_REPO into $HF_DIR"
    "$PY" - "$HF_REPO" "$HF_DIR" <<'PYEOF' || die "could not download adapters from $HF_REPO (private repo: run 'hf auth login' or export HF_TOKEN first)"
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], allow_patterns=["ep1/*", "ep2/*"], local_dir=sys.argv[2])
print("downloaded to", p)
PYEOF
    [ -n "$D_EP1" ] || D_EP1="$HF_DIR/ep1"
    [ -n "$D_EP2" ] || D_EP2="$HF_DIR/ep2"
  fi
}

check_adapter() { # $1 = name, $2 = dir
  [ -f "$2/adapter_config.json" ] && [ -f "$2/adapter_model.safetensors" ] || die "$1: $2 has no adapter files"
  "$PY" - "$2" <<'PYEOF' || die "$1: adapter check failed"
import json, sys
c = json.load(open(sys.argv[1] + "/adapter_config.json"))
assert c.get("peft_type") == "LORA", c.get("peft_type")
assert c.get("r", 0) <= 64, "rank > 64: raise --max-lora-rank"
assert not c.get("use_dora") and not c.get("modules_to_save") and not c.get("lora_bias"), "adapter features vLLM rejects"
print("adapter ok:", sys.argv[1], "r=%s alpha=%s" % (c["r"], c["lora_alpha"]))
PYEOF
}

ensure_split() {
  if [ -f "$EVAL_FILE" ]; then say "$EVAL_FILE exists (not rebuilding)"; else
    local cmd=("$PY" -m editor.wsp_py.modelzoo_eval build --per-family "$PER_FAMILY" --skip-verify)
    say "+ ${cmd[*]}"
    [ "$DRY" = 1 ] || "${cmd[@]}"
  fi
  if [ "${VERIFY:-0}" = 1 ]; then
    say "+ $PY -m editor.wsp_py.modelzoo_eval verify --per-family $PER_FAMILY"
    [ "$DRY" = 1 ] || "$PY" -m editor.wsp_py.modelzoo_eval verify --per-family "$PER_FAMILY"
  fi
}

do_eval() {
  local lora=() m
  for m in $MODELS; do
    case "$m" in
      ep1) [ "$DRY" = 1 ] || check_adapter ep1 "$D_EP1"; lora+=("ep1=$D_EP1") ;;
      ep2) [ "$DRY" = 1 ] || check_adapter ep2 "$D_EP2"; lora+=("ep2=$D_EP2") ;;
    esac
  done
  if [ -z "$SERVER_URL" ]; then
    SERVER_URL="http://127.0.0.1:$PORT"
    local cmd=("$PY" -m vllm.entrypoints.openai.api_server --model "$BASE_MODEL" --dtype bfloat16 --max-model-len 40960
               --gpu-memory-utilization "$GPU_UTIL" --enable-auto-tool-choice --tool-call-parser hermes
               --reasoning-parser qwen3 --port "$PORT")
    if [ "${#lora[@]}" -gt 0 ]; then cmd+=(--enable-lora --max-lora-rank 64 --max-loras "${#lora[@]}" --lora-modules "${lora[@]}"); fi
    say "+ VLLM_USE_FLASHINFER_SAMPLER=0 ${cmd[*]} > $OUT_ROOT/vllm_modelzoo.log &"
    if [ "$DRY" = 0 ]; then
      mkdir -p "$OUT_ROOT"
      if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then die "port $PORT already in use"; fi
      VLLM_USE_FLASHINFER_SAMPLER=0 "${cmd[@]}" >"$OUT_ROOT/vllm_modelzoo.log" 2>&1 &
      VLLM_PID=$!
      local ok=0 i
      for i in $(seq 1 600); do
        kill -0 "$VLLM_PID" 2>/dev/null || { tail -40 "$OUT_ROOT/vllm_modelzoo.log"; die "vLLM exited during startup"; }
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
  for m in $MODELS; do
    local name="$m"; [ "$m" = base ] && name="$BASE_MODEL"
    for mode in $MODES; do
      local cmd=("$PY" -m editor.wsp_py.eval_runner --base-url "$SERVER_URL/v1" --model "$name" --splits modelzoo
                 --seeds "$SEEDS" --mode "$mode" --temperature "$TEMPERATURE" --max-turns "$MAX_TURNS"
                 --concurrency "$CONCURRENCY" --output-dir "$OUT_ROOT/${m}_${mode}" --resume ${EXTRA[@]+"${EXTRA[@]}"})
      say "+ ${cmd[*]}"
      [ "$DRY" = 1 ] || "${cmd[@]}"
    done
  done
  for mode in $MODES; do
    local d2=(); for m in $MODELS; do d2+=("$OUT_ROOT/${m}_${mode}"); done
    say "+ $PY -m editor.wsp_py.compare_summaries ${d2[*]}"
    [ "$DRY" = 1 ] || "$PY" -m editor.wsp_py.compare_summaries "${d2[@]}"
  done
}

resolve_adapters
ensure_split
do_eval
exit 0
