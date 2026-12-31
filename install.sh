#!/usr/bin/env bash
# StrataMoE One-Command Installer (Linux x86_64, no sudo required)
# Builds stmoe_pack + StrataMoE-powered llama.cpp (llama-cli, llama-server, llama-bench, llama-perplexity)
# and installs `stratamoe` into ~/.local/bin/stratamoe.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LCPP="$ROOT/third_party/llama.cpp"
CORES="$(nproc --all 2>/dev/null || echo 4)"
BUILD_JOBS="$(( CORES > 2 ? CORES / 2 : 1 ))"

echo "================================================================"
echo "StrataMoE Installer (root=$ROOT, jobs=$BUILD_JOBS)"
echo "================================================================"

# 1. Check compiler & git
for cmd in g++ git python3; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "Error: '$cmd' is required."; exit 1; }
done

# 2. Ensure CMake & Ninja (install user-local into .venv if missing from system PATH)
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  echo ">>> Installing user-local cmake + ninja into $ROOT/.venv ..."
  if [ ! -d "$ROOT/.venv" ]; then
    python3 -m venv "$ROOT/.venv"
  fi
  "$ROOT/.venv/bin/pip" install -q --upgrade pip cmake ninja
  export PATH="$ROOT/.venv/bin:$PATH"
fi

# 3. Clone tested llama.cpp revision & apply StrataMoE patch if not already present
LLAMA_CPP_REV="d2b107c85f86c8d1c287da126690b0e99f4fad22"
if [ ! -d "$LCPP" ]; then
  echo ">>> Fetching ggml-org/llama.cpp ($LLAMA_CPP_REV) ..."
  mkdir -p "$LCPP"
  git -C "$LCPP" init -q
  git -C "$LCPP" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$LCPP" fetch --depth 1 origin "$LLAMA_CPP_REV"
  git -C "$LCPP" checkout -q FETCH_HEAD
  if [ -f "$ROOT/patches/llama-cpp-stratamoe.patch" ]; then
    echo ">>> Applying StrataMoE ggml-cpu backend patch..."
    git -C "$LCPP" apply "$ROOT/patches/llama-cpp-stratamoe.patch"
  fi
fi

# 4. Build stmoe_pack + correctness tests
echo ">>> Building stmoe_pack & running unit tests..."
make -C "$ROOT" test

# 5. Build StrataMoE-powered llama.cpp
echo ">>> Building StrataMoE-powered llama.cpp (CPU_STRATAMOE + CPU_REPACK)..."
cmake -S "$LCPP" -B "$ROOT/build/llama-stratamoe" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_OPENSSL=OFF
cmake --build "$ROOT/build/llama-stratamoe" \
  --target llama-cli llama-server llama-bench llama-perplexity \
  -j "$BUILD_JOBS"

# 6. Install user-local CLI symlink
chmod +x "$ROOT/stratamoe"
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/stratamoe" "$HOME/.local/bin/stratamoe"

echo ""
echo "================================================================"
echo "StrataMoE installed successfully!"
echo "  CLI: $HOME/.local/bin/stratamoe"
echo ""
echo "Quick start:"
echo "  stratamoe doctor"
echo "  stratamoe pull gemma4-26b --dir /data/models"
echo "  stratamoe run  /data/models/gemma-4-26B_q4_0-it.gguf"
echo "  stratamoe serve /data/models/gemma-4-26B_q4_0-it.gguf --port 8080"
echo "================================================================"
