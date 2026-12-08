#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
flavor=${1:-h200}
seeds=${2:-0,1,2}
hf() { if type -P hf >/dev/null; then command hf "$@"; else uvx --from "huggingface_hub[cli]" hf "$@"; fi; }
export HF_TOKEN=${HF_TOKEN:-$(hf auth token 2>/dev/null | tail -1)}
bundle=$(mktemp -d /tmp/weditor-job-bundle.XXXXXX)
trap 'rm -rf "$bundle"' EXIT
mkdir -p "$bundle/data" "$bundle/data/nets" "$bundle/jobs"
cp -R weditor "$bundle/weditor"
cp -R tasks "$bundle/tasks"
cp -R data/generated_nets "$bundle/data/generated_nets"
cp -R data/nets/cartpole "$bundle/data/nets/cartpole"
cp -R data/nets/cnn135 "$bundle/data/nets/cnn135"
cp -R data/nets/mlp "$bundle/data/nets/mlp"
cp jobs/orchestrator_eval.py "$bundle/jobs/orchestrator_eval.py"
if find "$bundle" -name .env -print -quit | grep -q .; then echo "bundle contains .env" >&2; exit 3; fi
if [ -e "$bundle/data/raw" ]; then echo "bundle contains data/raw" >&2; exit 3; fi
hf jobs uv run --detach --flavor "$flavor" --timeout 180m --secrets HF_TOKEN -e SEEDS="$seeds" -v "$bundle:/work:ro" \
  --name "halo-weditor-orchestrator-eval-seed${seeds//,/-}" jobs/orchestrator_eval.py
