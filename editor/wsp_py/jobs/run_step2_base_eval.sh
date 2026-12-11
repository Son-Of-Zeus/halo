#!/usr/bin/env bash
# STEP 2 — base-model eval (BEFORE any SFT): serve nvidia/Nemotron-Orchestrator-8B with vLLM, run
# editor/wsp_py/eval_runner.py on test,hard,transfer x 3 seeds, print the summary.
# NOT run by the agent: this needs a GPU box. Run it yourself from anywhere:
#   bash editor/wsp_py/jobs/run_step2_base_eval.sh --dry-run     # print the commands only
#   bash editor/wsp_py/jobs/run_step2_base_eval.sh               # noreason (default)
#   MODES="noreason reason" bash editor/wsp_py/jobs/run_step2_base_eval.sh
#
# Environment (all optional):
#   PY            python with vllm + torch + numpy + scikit-learn (default /workspace/vllm-venv/bin/python, else python)
#   MODEL         default nvidia/Nemotron-Orchestrator-8B
#   MODES         default "noreason"; add "reason" to also run with thinking on (enable_thinking=true)
#   SEEDS         default 0,1,2        SPLITS default test,hard,transfer
#   TEMPERATURE   default 0.6          REP_PENALTY default unset (e.g. 1.05)
#   MAX_TURNS     default 15           CONCURRENCY default 8 (worker processes; each needs ~1 CPU core)
#   LIMIT         default unset (e.g. LIMIT=13 for a smoke run: 13 tasks per split)
#   OUT_ROOT      default editor/wsp_py/results/eval   (gitignored; one folder per <model>_<mode>)
#   PORT          default 8000         GPU_UTIL default 0.90
#   SERVER_URL    if set (e.g. http://127.0.0.1:8000), do NOT start vLLM; use that server
#   Re-running resumes: finished (split,family,task_seed,eval_seed) rows are skipped.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
if [ -z "${PY:-}" ]; then
  if [ -x /workspace/vllm-venv/bin/python ]; then PY=/workspace/vllm-venv/bin/python; else PY=python; fi
fi
MODEL=${MODEL:-nvidia/Nemotron-Orchestrator-8B}
MODES=${MODES:-noreason}
SEEDS=${SEEDS:-0,1,2}
SPLITS=${SPLITS:-test,hard,transfer}
TEMPERATURE=${TEMPERATURE:-0.6}
MAX_TURNS=${MAX_TURNS:-15}
CONCURRENCY=${CONCURRENCY:-8}
OUT_ROOT=${OUT_ROOT:-editor/wsp_py/results/eval}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.90}
SERVER_URL=${SERVER_URL:-}
LABEL=base

say() { echo "$*"; }
[ "$DRY" = 1 ] && say "DRY RUN: nothing below is executed."

EXTRA=()
[ -n "${REP_PENALTY:-}" ] && EXTRA+=(--repetition-penalty "$REP_PENALTY")
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")

if [ "$DRY" = 0 ]; then
  command -v curl >/dev/null || { echo "ERROR: curl is needed" >&2; exit 2; }
  [ -f editor/wsp_py/data/eval_test.jsonl ] || { echo "ERROR: editor/wsp_py/data/ missing; run: $PY -m editor.wsp_py.build_dataset" >&2; exit 2; }
  "$PY" -c "import sklearn" 2>/dev/null || { echo "installing scikit-learn (needed for the transfer split's digits)"; "$PY" -m pip install -q scikit-learn; }
fi

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "stopping vLLM (pid $VLLM_PID)"; kill "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
    kill -9 "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'echo interrupted; exit 130' INT TERM

[ "$DRY" = 1 ] || mkdir -p "$OUT_ROOT"
if [ -z "$SERVER_URL" ]; then
  SERVER_URL="http://127.0.0.1:$PORT"
  cmd=("$PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --dtype bfloat16 --max-model-len 40960
       --gpu-memory-utilization "$GPU_UTIL" --enable-auto-tool-choice --tool-call-parser hermes
       --reasoning-parser qwen3 --port "$PORT")
  say "+ VLLM_USE_FLASHINFER_SAMPLER=0 ${cmd[*]} > $OUT_ROOT/vllm_base.log &"
  if [ "$DRY" = 0 ]; then
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then echo "ERROR: port $PORT already in use" >&2; exit 2; fi
    VLLM_USE_FLASHINFER_SAMPLER=0 "${cmd[@]}" >"$OUT_ROOT/vllm_base.log" 2>&1 &
    VLLM_PID=$!
    echo "waiting for $SERVER_URL/health (log: $OUT_ROOT/vllm_base.log) ..."
    ok=0
    for i in $(seq 1 600); do   # up to 30 min
      kill -0 "$VLLM_PID" 2>/dev/null || { tail -40 "$OUT_ROOT/vllm_base.log"; echo "ERROR: vLLM exited during startup" >&2; exit 2; }
      if curl -sf "$SERVER_URL/health" >/dev/null 2>&1; then ok=1; break; fi
      sleep 3
    done
    [ "$ok" = 1 ] || { tail -40 "$OUT_ROOT/vllm_base.log"; echo "ERROR: vLLM not healthy after 30 min" >&2; exit 2; }
    echo "vLLM healthy after ~$((i*3)) s"
  fi
else
  say "using existing server $SERVER_URL"
fi

for mode in $MODES; do
  case "$mode" in noreason|reason) ;; *) echo "ERROR: bad mode '$mode'" >&2; exit 2 ;; esac
  cmd=("$PY" -m editor.wsp_py.eval_runner --base-url "$SERVER_URL/v1" --model "$MODEL" --splits "$SPLITS"
       --seeds "$SEEDS" --mode "$mode" --temperature "$TEMPERATURE" --max-turns "$MAX_TURNS"
       --concurrency "$CONCURRENCY" --output-dir "$OUT_ROOT/${LABEL}_${mode}" --resume ${EXTRA[@]+"${EXTRA[@]}"})
  say "+ ${cmd[*]}"
  [ "$DRY" = 0 ] && "${cmd[@]}"
done
if [ "$DRY" = 0 ]; then
  echo; echo "== summaries =="; for mode in $MODES; do echo "-- ${LABEL}_${mode}: $OUT_ROOT/${LABEL}_${mode}/summary.json"; done
  say "+ compare: $PY -m editor.wsp_py.compare_summaries $OUT_ROOT/${LABEL}_<mode> ..."
fi
exit 0
