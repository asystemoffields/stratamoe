#!/usr/bin/env bash
set -euo pipefail

# Publish all 3 verified zero-duplication StrataMoE repos to https://huggingface.co/Asystemoffields
# Prerequisites:
#   1. Run once:  .venv/bin/hf auth login
#      (or export HF_TOKEN=hf_...)
#   2. Pass --dry-run to validate without uploading.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
PUB="$ROOT/scripts/hf_publish.py"
EXTRA_ARGS=("$@")

echo "=== [1/3] Asystemoffields/gemma-4-26B-A4B-it-StrataMoE (14.46 GB) ==="
"$PY" "$PUB" \
  --repo Asystemoffields/gemma-4-26B-A4B-it-StrataMoE \
  --card "$ROOT/hf_cards/gemma-4-26B-A4B-it-StrataMoE/README.md" \
  --spine /data/models/gemma-4-26B_q4_0-it.spine.gguf \
  --pack  /data/models/gemma-4-26B_q4_0-it.v2.stmoe \
  "${EXTRA_ARGS[@]}"

echo ""
echo "=== [2/3] Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE (18.31 GB) ==="
"$PY" "$PUB" \
  --repo Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE \
  --card "$ROOT/hf_cards/GLM-4.7-Flash-30B-A3B-StrataMoE/README.md" \
  --spine /data/models/GLM-4.7-Flash-Q4_K_M.spine.gguf \
  --pack  /data/models/GLM-4.7-Flash-Q4_K_M.v2.stmoe \
  "${EXTRA_ARGS[@]}"

echo ""
echo "=== [3/3] Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE (48.53 GB) ==="
"$PY" "$PUB" \
  --repo Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE \
  --card "$ROOT/hf_cards/Qwen3-Coder-Next-80B-A3B-StrataMoE/README.md" \
  --spine /data/models/Qwen3-Coder-Next-Q4_K_M.spine.gguf \
  --pack  /data/models/Qwen3-Coder-Next-Q4_K_M.v2.stmoe \
  "${EXTRA_ARGS[@]}"

echo ""
echo "All 3 StrataMoE Hugging Face repos processed cleanly!"
