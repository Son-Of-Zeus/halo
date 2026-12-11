#!/usr/bin/env bash
# base vs ep1 on the OFFICIAL WeightBench (38) and WEBench (30) cases, through the run_python+submit tool adapter.
# NOT run by the agent (needs the Brev GPU box). From the repo root:
#   bash editor/wsp_py/external_benchmarks/run_brev_external_eval.sh --mode smoke --dry-run
#   bash editor/wsp_py/external_benchmarks/run_brev_external_eval.sh --mode smoke
#   bash ... --mode weightbench | webench | both        [--url http://127.0.0.1:8000]  [--reasoning noreason|reason]
# Needs: git, uv, bubblewrap (WeightBench sandbox), docker (WEBench sandbox), a vLLM env ($PY), HF login for the Gemma-gated
# WeightBench tasks (hf auth login; token never printed). Steps are skipped when already done, so re-running resumes.
# Env: PY (vllm python), WORK (default /workspace/ext_bench), OUT (default $WORK/results), ADAPTER (ep1 LoRA dir) or HF_REPO,
#      GPU_UTIL (default 0.60 so the 3 GPU WeightBench tasks fit next to vLLM), PORT (8000), MODELS ("base ep1").
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; HERE="$REPO/editor/wsp_py/external_benchmarks"; cd "$REPO"
MODE=smoke; URL=""; REASON=noreason; DRY=0
while [ $# -gt 0 ]; do case "$1" in
  --mode) MODE="$2"; shift 2;; --url) URL="$2"; shift 2;; --reasoning) REASON="$2"; shift 2;; --dry-run) DRY=1; shift;;
  -h|--help) sed -n 2,12p "$0"; exit 0;; *) echo "unknown arg $1" >&2; exit 2;; esac; done
case "$MODE" in smoke|weightbench|webench|both) ;; *) echo "bad --mode" >&2; exit 2;; esac
PY=${PY:-/workspace/vllm-venv/bin/python}; [ -x "$PY" ] || PY=python
WORK=${WORK:-/workspace/ext_bench}; OUT=${OUT:-$WORK/results}; PORT=${PORT:-8000}; GPU_UTIL=${GPU_UTIL:-0.60}
MODELS=${MODELS:-"base ep1"}; BASE=nvidia/Nemotron-Orchestrator-8B; HF_REPO=${HF_REPO:-Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft}
ADAPTER=${ADAPTER:-$WORK/adapters/ep1}
run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
J() { python3 -c "import json,sys;m=json.load(open('$HERE/suite_manifest.json'));$1"; }
WB_REV=$(J "print(m['weightbench']['revision'])"); WB_URL=$(J "print(m['weightbench']['repository'])")
WE_REV=$(J "print(m['webench']['revision'])"); WE_URL=$(J "print(m['webench']['repository'])")
checkout() { # dest url rev [sparse paths...]
  local d="$1" u="$2" r="$3"; shift 3
  [ -d "$d/.git" ] || run git init -q "$d"
  [ "$DRY" = 1 ] && { echo "+ fetch $u @ $r into $d"; return; }
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null || true)" = "$r" ] && return
  git -C "$d" remote add origin "$u" 2>/dev/null || true
  [ $# -gt 0 ] && git -C "$d" sparse-checkout set --cone "$@"
  git -C "$d" fetch -q --depth=1 --filter=blob:none origin "$r" && git -C "$d" checkout -q --detach "$r"
}
run mkdir -p "$WORK" "$OUT"
NEED_WB=0; NEED_WE=0
case "$MODE" in smoke|both) NEED_WB=1; NEED_WE=1;; weightbench) NEED_WB=1;; webench) NEED_WE=1;; esac
[ "$DRY" = 1 ] || { command -v uv >/dev/null || { echo "need uv" >&2; exit 2; }
  [ "$NEED_WB" = 0 ] || command -v bwrap >/dev/null || { echo "need bubblewrap (apt install bubblewrap)" >&2; exit 2; }
  [ "$NEED_WE" = 0 ] || command -v docker >/dev/null || { echo "need docker for the WEBench sandbox" >&2; exit 2; }; }
# ---- benchmark sources at the pinned revisions + environments ----
if [ "$NEED_WB" = 1 ]; then
  checkout "$WORK/weightbench" "$WB_URL" "$WB_REV"
  run uv venv --python 3.12 "$WORK/envs/weightbench"; run uv venv --python 3.12 "$WORK/envs/agent"
  (cd "$WORK/weightbench" 2>/dev/null || true; run uv pip install --python "$WORK/envs/weightbench/bin/python" --torch-backend cpu -c constraints.txt -e ".[lm]"
   run uv pip install --python "$WORK/envs/agent/bin/python" --torch-backend cpu -c constraints.txt numpy scipy torch safetensors
   WB_AGENT_VENV="$WORK/envs/agent" run "$WORK/envs/weightbench/bin/python" -m weightbench.harness.sandbox selftest)
  run cp "$HERE/tool_benchmark_agent.py" "$WORK/envs/agent/halocomp_tool_agent.py"
  if [ "$MODE" = smoke ]; then WBT=$(J "print(' '.join(m['smoke']['weightbench']))"); else WBT=$(J "print(' '.join(m['weightbench']['episodes']))"); fi
  for t in $WBT; do
    if [ "$DRY" = 1 ]; then echo "+ weightbench build --task $t --seed 0"; continue; fi
    dev=cpu; case "$t" in TR03-PAIR-001|TR03-PAIR-003|TR03-PAIR-005) dev=cuda;; esac
    (cd "$WORK/weightbench" && WB_DEVICE=$dev WB_TORCH_THREADS=2 "$WORK/envs/weightbench/bin/python" -m weightbench build --task "$t" --seed 0) || echo "BUILD FAILED $t (recorded as infrastructure_error later)"
  done
fi
if [ "$NEED_WE" = 1 ]; then
  PATHS=$(J "print(' '.join(c['terminal_case'] for c in m['webench']['episodes']))")
  checkout "$WORK/webench" "$WE_URL" "$WE_REV" webench_harness $PATHS
  run uv venv --python 3.12 "$WORK/envs/webench"
  run uv pip install --python "$WORK/envs/webench/bin/python" numpy scipy sympy networkx pillow scikit-learn
  run docker build -t webench-sandbox:5.2 "$WORK/webench/webench_harness/sandbox"
fi
# ---- adapter (ep1) + vLLM ----
VLLM_PID=""; trap 'if [ -n "$VLLM_PID" ]; then kill "$VLLM_PID" 2>/dev/null || true; fi' EXIT
if [ -z "$URL" ]; then
  URL="http://127.0.0.1:$PORT"
  if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    run "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', allow_patterns=['ep1/*'], local_dir='$WORK/adapters_hf')"
    ADAPTER="$WORK/adapters_hf/ep1"
  fi
  LORA=(); case " $MODELS " in *" ep1 "*) LORA=(--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "ep1=$ADAPTER");; esac
  echo "+ VLLM_USE_FLASHINFER_SAMPLER=0 $PY -m vllm.entrypoints.openai.api_server --model $BASE --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization $GPU_UTIL --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --port $PORT ${LORA[*]} > $OUT/vllm.log &"
  if [ "$DRY" = 0 ]; then
    VLLM_USE_FLASHINFER_SAMPLER=0 "$PY" -m vllm.entrypoints.openai.api_server --model "$BASE" --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization "$GPU_UTIL" \
      --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 --port "$PORT" "${LORA[@]}" > "$OUT/vllm.log" 2>&1 &
    VLLM_PID=$!
    for i in $(seq 1 600); do kill -0 $VLLM_PID 2>/dev/null || { tail -30 "$OUT/vllm.log"; echo "vLLM died" >&2; exit 2; }; curl -sf "$URL/health" >/dev/null 2>&1 && break; sleep 3; done
  fi
fi
# ---- run ----
LABELS=()
for m in $MODELS; do
  name="$m"; [ "$m" = base ] && name="$BASE"; label="${m}_${REASON}"; LABELS+=("$label")
  S=(); [ "$MODE" = smoke ] && S=(--smoke); DR=(); [ "$DRY" = 1 ] && DR=(--dry-run)
  common=(--bench-root "$WORK" --out "$OUT" --label "$label" --model "$name" --url "$URL/v1" --reasoning-mode "$REASON" --port "$PORT" ${S[@]+"${S[@]}"} ${DR[@]+"${DR[@]}"})
  [ "$NEED_WB" = 0 ] || run "$PY" "$HERE/run_cases.py" weightbench "${common[@]}" --harness-python "$WORK/envs/weightbench/bin/python" --agent-python "$WORK/envs/agent/bin/python" --agent-file "$WORK/envs/agent/halocomp_tool_agent.py"
  [ "$NEED_WE" = 0 ] || run "$PY" "$HERE/run_cases.py" webench "${common[@]}" --harness-python "$WORK/envs/webench/bin/python"
done
run "$PY" "$HERE/compare_external.py" "$OUT" "${LABELS[@]}"
