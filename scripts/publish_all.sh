#!/usr/bin/env bash
set -euo pipefail

# Publish verified zero-duplication StrataMoE repos to https://huggingface.co/Asystemoffields
# and add each to the StrataMoE collection.
# Prerequisites:
#   1. Run once:  .venv/bin/hf auth login
#      (or export HF_TOKEN=hf_...)
#   2. Pass --dry-run to validate without uploading.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
PUB="$ROOT/scripts/hf_publish.py"
COLL="Asystemoffields/stratamoe-6b3608edd9d592ee743082ca"
EXTRA_ARGS=("$@")

publish_one() {
  local repo="$1" card="$2" spine="$3" pack="$4"
  if [[ ! -f "$spine" || ! -f "$pack" ]]; then
    echo "[skip] $repo (local weights not present at $spine)"
    return 0
  fi
  echo "=== $repo ==="
  "$PY" "$PUB" \
    --repo "$repo" \
    --card "$card" \
    --spine "$spine" \
    --pack "$pack" \
    --collection "$COLL" \
    "${EXTRA_ARGS[@]}"
  echo ""
}

publish_one "Asystemoffields/gemma-4-26B-A4B-it-StrataMoE" \
  "$ROOT/hf_cards/gemma-4-26B-A4B-it-StrataMoE/README.md" \
  "/data/models/gemma-4-26B_q4_0-it.spine.gguf" \
  "/data/models/gemma-4-26B_q4_0-it.v2.stmoe"

publish_one "Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE" \
  "$ROOT/hf_cards/GLM-4.7-Flash-30B-A3B-StrataMoE/README.md" \
  "/data/models/GLM-4.7-Flash-Q4_K_M.spine.gguf" \
  "/data/models/GLM-4.7-Flash-Q4_K_M.v2.stmoe"

publish_one "Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE" \
  "$ROOT/hf_cards/Qwen3-Coder-Next-80B-A3B-StrataMoE/README.md" \
  "/data/models/Qwen3-Coder-Next-Q4_K_M.spine.gguf" \
  "/data/models/Qwen3-Coder-Next-Q4_K_M.v2.stmoe"

publish_one "Asystemoffields/Qwen4-35B-A3B-StrataMoE" \
  "$ROOT/hf_cards/Qwen4-35B-A3B-StrataMoE/README.md" \
  "/data/models/Qwen4-35B-A3B-Q4_K_M.spine.gguf" \
  "/data/models/Qwen4-35B-A3B-Q4_K_M.v2.stmoe"

publish_one "Asystemoffields/Qwen3.6-35B-A3B-StrataMoE" \
  "$ROOT/hf_cards/Qwen3.6-35B-A3B-StrataMoE/README.md" \
  "/data/models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf" \
  "/data/models/Qwen3.6-35B-A3B-Q4_K_M.v2.stmoe"

publish_one "Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE" \
  "$ROOT/hf_cards/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE/README.md" \
  "/data/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.spine.gguf" \
  "/data/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.v2.stmoe"

publish_one "Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE" \
  "$ROOT/hf_cards/DeepSeek-V2-Lite-Chat-StrataMoE/README.md" \
  "/data/models/DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf" \
  "/data/models/DeepSeek-V2-Lite-Chat.Q4_K_M.v2.stmoe"

echo "Done!"
