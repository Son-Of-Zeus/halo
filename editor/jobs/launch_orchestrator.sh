#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
flavor=${1:-l40sx1}
hf() { if type -P hf >/dev/null; then command hf "$@"; else uvx --from "huggingface_hub[cli]" hf "$@"; fi; }
export HF_TOKEN=${HF_TOKEN:-$(hf auth token 2>/dev/null | tail -1)}
bundle=$(mktemp -d /tmp/weditor-job-bundle.XXXXXX)
trap 'rm -rf "$bundle"' EXIT
mkdir -p "$bundle/data" "$bundle/data/nets" "$bundle/jobs"
cp -R weditor "$bundle/weditor"
cp -R tasks "$bundle/tasks"
cp -R data/pilot_nets "$bundle/data/pilot_nets"
cp -R data/nets/cartpole "$bundle/data/nets/cartpole"
cp jobs/orchestrator_pilot.py "$bundle/jobs/orchestrator_pilot.py"
if find "$bundle" -name .env -print -quit | grep -q .; then echo "bundle contains .env" >&2; exit 3; fi
if [ -e "$bundle/data/raw" ]; then echo "bundle contains data/raw" >&2; exit 3; fi
hf jobs uv run --detach --flavor "$flavor" --timeout 180m --secrets HF_TOKEN -v "$bundle:/work:ro" \
  --name "halo-weditor-orchestrator-pilot" jobs/orchestrator_pilot.py
