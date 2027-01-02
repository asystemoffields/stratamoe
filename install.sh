#!/usr/bin/env bash
# StrataMoE One-Command Installer (Linux x86_64/ARM64 & macOS Apple Silicon/Intel, no sudo required)
# Builds stmoe_pack + StrataMoE-powered llama.cpp (llama-cli, llama-server, llama-bench, llama-perplexity)
# and installs `stratamoe` into ~/.local/bin/stratamoe.
#
# Usage:
#   ./install.sh              # Linux: CPU-only | macOS Apple Silicon: Metal Spine + NEON CPU_STRATAMOE
#   ./install.sh --cpu        # Force CPU-only build (8 GB+ laptops, zero dGPU)
#   ./install.sh --metal      # macOS Apple Metal 3-tier hybrid (Spine+KV in GPU, experts in RAM+NVMe)
#   ./install.sh --cuda       # NVIDIA CUDA 3-tier hybrid (Spine+KV in VRAM, experts in RAM+NVMe)
#   ./install.sh --vulkan     # Vulkan 3-tier hybrid (NVIDIA / AMD / Intel)
#   ./install.sh --rocm       # AMD ROCm/HIP 3-tier hybrid
#   ./install.sh --clean      # Wipe CMake build directory before configuring
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LCPP="$ROOT/third_party/llama.cpp"
BUILD_DIR="$ROOT/build/llama-stratamoe"
UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

if [ "$UNAME_S" = "Darwin" ]; then
  CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  GPU_BACKEND="metal"
else
  CORES="$(nproc --all 2>/dev/null || echo 4)"
  GPU_BACKEND="cpu"
fi
BUILD_JOBS="$(( CORES > 2 ? CORES / 2 : 1 ))"
CLEAN_BUILD=0

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu)    GPU_BACKEND="cpu" ;;
    --metal)  GPU_BACKEND="metal" ;;
    --cuda)   GPU_BACKEND="cuda" ;;
    --vulkan) GPU_BACKEND="vulkan" ;;
    --rocm|--hip) GPU_BACKEND="rocm" ;;
    --clean)  CLEAN_BUILD=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--cpu | --metal | --cuda | --vulkan | --rocm] [--clean]"
      echo "  --cpu     CPU-only build (default on Linux; works on x86_64 AVX2, older x86_64, & ARM64)"
      echo "  --metal   Apple Metal 3-tier hybrid (default on macOS Apple Silicon)"
      echo "  --cuda    Enable NVIDIA CUDA for 3-tier VRAM (Spine+KV) -> RAM (Hot Experts) -> NVMe"
      echo "  --vulkan  Enable Vulkan for 3-tier GPU hybrid (NVIDIA / AMD / Intel)"
      echo "  --rocm    Enable AMD ROCm/HIP for 3-tier GPU hybrid"
      echo "  --clean   Remove build/llama-stratamoe before configuring"
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1' (run ./install.sh --help)"
      exit 1
      ;;
  esac
  shift
done

CMAKE_GPU_ARGS=(
  -DGGML_CUDA=OFF
  -DGGML_VULKAN=OFF
  -DGGML_HIP=OFF
  -DGGML_METAL=OFF
)
BACKEND_LABEL="CPU_STRATAMOE + CPU_REPACK"

case "$GPU_BACKEND" in
  metal)
    if [ "$UNAME_S" != "Darwin" ]; then
      echo "Error: --metal is only supported on macOS."
      exit 1
    fi
    CMAKE_GPU_ARGS=(-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON)
    BACKEND_LABEL="Apple Metal (Spine+KV) + CPU_STRATAMOE (NEON/F_NOCACHE Experts)"
    ;;
  cuda)
    if ! command -v nvcc >/dev/null 2>&1; then
      if [ -x /usr/local/cuda/bin/nvcc ]; then
        export PATH="/usr/local/cuda/bin:$PATH"
      else
        echo "Error: --cuda requested but 'nvcc' was not found in PATH or /usr/local/cuda/bin."
        echo "Install the NVIDIA CUDA toolkit (or try './install.sh --vulkan' for driver-only GPU offload)."
        exit 1
      fi
    fi
    CMAKE_GPU_ARGS=(-DGGML_CUDA=ON -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_METAL=OFF)
    BACKEND_LABEL="CUDA (Spine+KV) + CPU_STRATAMOE (Experts) + CPU_REPACK"
    ;;
  vulkan)
    # llama.cpp d2b107c8 fetches & builds Shaderc automatically (no glslc required);
    # only Vulkan C/C++ headers + loader (e.g. libvulkan-dev / vulkan-headers) are needed.
    if [ ! -f /usr/include/vulkan/vulkan.h ] \
       && [ ! -f /usr/local/include/vulkan/vulkan.h ] \
       && [ ! -f "${VULKAN_SDK:-/nonexistent}/include/vulkan/vulkan.h" ] \
       && ! (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists vulkan 2>/dev/null); then
      echo "Error: --vulkan requested but Vulkan development headers (vulkan/vulkan.h) were not found."
      echo "Install Vulkan dev headers (e.g. 'sudo apt install libvulkan-dev' or set VULKAN_SDK) and re-run."
      exit 1
    fi
    CMAKE_GPU_ARGS=(-DGGML_CUDA=OFF -DGGML_VULKAN=ON -DGGML_HIP=OFF -DGGML_METAL=OFF)
    BACKEND_LABEL="Vulkan (Spine+KV) + CPU_STRATAMOE (Experts) + CPU_REPACK"
    ;;
  rocm)
    if ! command -v hipcc >/dev/null 2>&1; then
      echo "Error: --rocm requested but 'hipcc' was not found in PATH."
      echo "Install ROCm/HIP dev tools (or try './install.sh --vulkan') and re-run."
      exit 1
    fi
    CMAKE_GPU_ARGS=(-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=ON -DGGML_METAL=OFF)
    BACKEND_LABEL="ROCm/HIP (Spine+KV) + CPU_STRATAMOE (Experts) + CPU_REPACK"
    ;;
esac

echo "================================================================"
echo "StrataMoE Installer (os=$UNAME_S/$UNAME_M, backend=$GPU_BACKEND, jobs=$BUILD_JOBS)"
echo "================================================================"

# 1. Check compiler & git
CXX_REQ="g++"
[ "$UNAME_S" = "Darwin" ] && CXX_REQ="clang++"
for cmd in "$CXX_REQ" git python3; do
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
    echo ">>> Applying StrataMoE cross-platform backend patch..."
    git -C "$LCPP" apply "$ROOT/patches/llama-cpp-stratamoe.patch"
  fi
fi

# 4. Build stmoe_pack + correctness tests
echo ">>> Building stmoe_pack & running all 7 unit tests..."
make -C "$ROOT" test

# 5. Build StrataMoE-powered llama.cpp
if [ "$CLEAN_BUILD" -eq 1 ] && [ -d "$BUILD_DIR" ]; then
  echo ">>> Cleaning $BUILD_DIR ..."
  rm -rf "$BUILD_DIR"
elif [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
  PREV_BACKEND="cpu"
  if grep -q "^GGML_CUDA:BOOL=ON" "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then PREV_BACKEND="cuda"
  elif grep -q "^GGML_METAL:BOOL=ON" "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then PREV_BACKEND="metal"
  elif grep -q "^GGML_VULKAN:BOOL=ON" "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then PREV_BACKEND="vulkan"
  elif grep -q "^GGML_HIP:BOOL=ON" "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then PREV_BACKEND="rocm"
  fi
  if [ "$PREV_BACKEND" != "$GPU_BACKEND" ]; then
    echo ">>> Backend changed ($PREV_BACKEND -> $GPU_BACKEND); resetting $BUILD_DIR ..."
    rm -rf "$BUILD_DIR"
  fi
fi

if [ "$UNAME_S" = "Darwin" ]; then
  CMAKE_RPATH='@loader_path'
else
  CMAKE_RPATH='$ORIGIN'
fi

echo ">>> Building StrataMoE-powered llama.cpp ($BACKEND_LABEL)..."
cmake -S "$LCPP" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_RPATH="$CMAKE_RPATH" \
  -DCMAKE_INSTALL_RPATH="$CMAKE_RPATH" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DGGML_NATIVE=ON \
  "${CMAKE_GPU_ARGS[@]}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_OPENSSL=OFF
cmake --build "$BUILD_DIR" \
  --target llama-cli llama-server llama-bench llama-perplexity \
  -j "$BUILD_JOBS"

# 6. Install user-local CLI symlink
chmod +x "$ROOT/stratamoe"
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/stratamoe" "$HOME/.local/bin/stratamoe"

echo ""
echo "================================================================"
echo "StrataMoE installed successfully! (os: $UNAME_S/$UNAME_M, backend: $GPU_BACKEND)"
echo "  CLI: $HOME/.local/bin/stratamoe"
echo ""
echo "Quick start:"
echo "  stratamoe doctor"
echo "  stratamoe pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir ./models"
if [ "$GPU_BACKEND" != "cpu" ]; then
  echo "  # 3-Tier GPU Hybrid (Spine + KV in GPU/VRAM, hot experts in RAM, cold tail on NVMe):"
  echo "  stratamoe run   ./models/gemma-4-26B_q4_0-it.spine.gguf --ngl auto"
  echo "  stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf --ngl auto --port 8080"
else
  echo "  stratamoe run   ./models/gemma-4-26B_q4_0-it.spine.gguf"
  echo "  stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf --port 8080"
fi
echo "================================================================"
