#!/usr/bin/env bash
# HF Jobs PREP job (h200): merge the wsp_py SFT v3 ep2 LoRA into nvidia/Nemotron-Orchestrator-8B and push the merged
# checkpoint to a PRIVATE repo, the start point of GRPO v3 (editor/wsp_py/jobs/grpo_orchestrator_wsp_py_v3.yaml).
#
# Inside the job (public.ecr.aws/whitecircle/halo:hopper-1.3.0, Halo 1.3.0 at /workspace):
#   1. snapshot_download  Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3  allow ep2/*  -> /outputs/merge-v3-ep2/adapter
#   2. check adapter_config.json base_model_name_or_path == nvidia/Nemotron-Orchestrator-8B
#   3. python scripts/after_training/merge_peft_adapters.py --adapter_dir .../ep2 --output_dir /outputs/merged/<name>
#      (Halo's merge: loads the base named in adapter_config, folds the LoRA, saves model + tokenizer/chat template)
#   4. checks: config.json, *.safetensors, tokenizer chat_template present
#   5. create_repo(private=True, exist_ok=True) + upload_folder -> Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3-merged
#   The merged copy also stays cached in the bucket at /outputs/merged/<name> (hf://buckets/Son-Of-Zeus/halo-runs).
#
# Usage (from the repo root; needs `hf` CLI >= jobs support and HF_TOKEN in your env — never printed):
#   bash editor/wsp_py/jobs/hf_merge_v3_ep2.sh --dry-run     # print the exact hf jobs command, submit nothing
#   bash editor/wsp_py/jobs/hf_merge_v3_ep2.sh --submit      # actually submit (costs GPU time: ~20-30 min of h200)
set -euo pipefail
# hf CLI: PATH first, else this box's venv copy (HF_BIN overrides).
HF_BIN="${HF_BIN:-$(command -v hf || echo /workspace/wsp_py_env/.venv/bin/hf)}"

MODE="${1:---dry-run}"
case "$MODE" in --dry-run|--submit) ;; *) echo "usage: $0 [--dry-run|--submit]" >&2; exit 2 ;; esac

IMAGE="${IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
FLAVOR="${FLAVOR:-h200}"
TIMEOUT="${TIMEOUT:-1h}"
BUCKET="${BUCKET:-hf://buckets/Son-Of-Zeus/halo-runs}"
BASE_MODEL="nvidia/Nemotron-Orchestrator-8B"
ADAPTER_REPO="${ADAPTER_REPO:-Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3}"
ADAPTER_SUBDIR="${ADAPTER_SUBDIR:-ep2}"
MERGED_REPO="${MERGED_REPO:-Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft-v3-merged}"
WORK="/outputs/merge-v3-ep2"
MERGED_DIR="/outputs/merged/${MERGED_REPO##*/}"

read -r -d '' INNER <<INNER_EOF || true
set -euo pipefail
cd /workspace
python - <<'PY'
import json, os, sys
from huggingface_hub import snapshot_download
p = snapshot_download("${ADAPTER_REPO}", allow_patterns=["${ADAPTER_SUBDIR}/*"], local_dir="${WORK}/adapter")
cfg = json.load(open(os.path.join(p, "${ADAPTER_SUBDIR}", "adapter_config.json")))
base = cfg.get("base_model_name_or_path")
print("adapter base_model_name_or_path:", base, "| r:", cfg.get("r"), "| alpha:", cfg.get("lora_alpha"))
if base != "${BASE_MODEL}":
    sys.exit(f"adapter base {base!r} != ${BASE_MODEL}; refusing to merge")
PY
python scripts/after_training/merge_peft_adapters.py \\
  --adapter_dir "${WORK}/adapter/${ADAPTER_SUBDIR}" \\
  --output_dir "${MERGED_DIR}"
python - <<'PY'
import glob, json, os, sys
d = "${MERGED_DIR}"
shards = glob.glob(os.path.join(d, "*.safetensors"))
tok = json.load(open(os.path.join(d, "tokenizer_config.json"))) if os.path.exists(os.path.join(d, "tokenizer_config.json")) else {}
has_template = bool(tok.get("chat_template")) or os.path.exists(os.path.join(d, "chat_template.jinja"))
print("merged:", d, "| shards:", len(shards), "| config.json:", os.path.exists(os.path.join(d, "config.json")), "| chat template:", has_template)
if not shards or not os.path.exists(os.path.join(d, "config.json")) or not has_template:
    sys.exit("merged checkpoint incomplete; not uploading")
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("${MERGED_REPO}", private=True, exist_ok=True, repo_type="model")
api.upload_folder(repo_id="${MERGED_REPO}", folder_path=d,
                  commit_message="merge wsp_py SFT v3 ${ADAPTER_SUBDIR} into ${BASE_MODEL} (Halo merge_peft_adapters.py)")
print("pushed private repo ${MERGED_REPO}")
PY
INNER_EOF

CMD=("$HF_BIN" jobs run --detach
  --name wsp-py-merge-v3-ep2
  --flavor "$FLAVOR"
  --timeout "$TIMEOUT"
  --secrets HF_TOKEN
  -e HF_HOME=/outputs/hf
  -v "$BUCKET:/outputs"
  "$IMAGE" -- bash -lc "$INNER")

echo "== hf_merge_v3_ep2.sh ($MODE)"
echo "   $ADAPTER_REPO/$ADAPTER_SUBDIR  +  $BASE_MODEL  ->  $MERGED_REPO (private)  [cached: $BUCKET -> $MERGED_DIR]"
printf '%q ' "${CMD[@]}"; echo
if [ "$MODE" = "--submit" ]; then
  [ -x "$HF_BIN" ] || command -v "$HF_BIN" >/dev/null || { echo "hf CLI not found (set HF_BIN)" >&2; exit 1; }
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN not set in env (needed for --secrets HF_TOKEN)" >&2; exit 1; }
  "${CMD[@]}"
else
  echo "(dry run: nothing submitted)"
fi
