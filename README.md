# StrataMoE

**Run 16B–80B+ Mixture-of-Experts LLMs locally on 8–16 GB Windows, macOS, and Linux machines — without `mmap` swap thrashing, disk duplication, or needing a 24+ GB GPU.**

[![Latest Release v0.5.0](https://img.shields.io/github/v/release/asystemoffields/stratamoe?label=Pre-Built%20Releases)](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-StrataMoE%20Collection%20(8%20Models)-ffd21e)](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)

Measured live on an **8 GB RAM consumer laptop with no dGPU** (AMD Ryzen 5 7530U, `7.03 GiB` usable RAM, PCIe Gen3 NVMe): up to **`8.75 tok/s`** (`Qwen3.6-35B` `adaptive`, **`6.59 tok/s`** 100% `exact`, **`21.51 tok/s`** Vulkan iGPU prefill), **`7.66 tok/s`** (`Gemma 4 26B`), **`4.70 tok/s`** (`Kvark-Sparkle-2.2 56.4B` w/ NVMe PLE + built-in `MTP-3`), **`4.40 tok/s`** (`Qwen3-Coder-Next 80B`), and **`3.75 tok/s`** (`Qwen4-35B 55.5B`) — with **`0 MiB` swap growth**, **0% disk duplication**, and **lossless weight reconstruction**.

---

## Why StrataMoE (instead of stock `mmap` offloading)?

If you've ever tried running a 26B–80B MoE GGUF in stock `llama.cpp`, Ollama, or LM Studio on an 8–16 GB laptop or a modest 4–8 GB VRAM desktop, you know what happens: `mmap` fills the OS page cache until your browser and desktop swap out, speeds collapse to 1–2 tok/s (or the machine OOM-hangs), and new PLE/Engram models like `Qwen4-35B` won't even boot on 8 GB RAM.

StrataMoE is a drop-in **`CPU_STRATAMOE` `ggml-cpu` backend** for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) paired with a zero-dependency CLI (`stratamoe`) built specifically around how NVMe SSDs, system RAM, and sparse MoEs actually behave:

- **2–3× faster streaming with zero OS page-cache bloat:** Keeps only the compact **~0.8–3.0 GB Resident Spine** (attention, routers, embeddings, shared layers) in RAM — or in VRAM if you have a GPU — while streaming cold expert weights straight from NVMe via direct OS-bypass I/O (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS). Swap stays flat (`0 MiB` delta) and an Elastic Memory Governor releases cache pages immediately if you open heavy apps.
- **Zero disk duplication, lossless bitplanes:** Pre-packed bundles match the original GGUF file size (1× disk, 0s pack wait). Pick `--preset exact` for 100% bit-exact reconstruction of the upstream GGUF, `--preset bitaudit` for logit-margin certified lossless rollback (100% token-identical on coding), or `--preset adaptive` for maximum speed with **zero skipped experts**.
- **Unlocks PLE/Engram architectures on 8 GB RAM:** Offloads giant `per_layer_token_embd.weight` tables (`10.73 GiB` on `Qwen4-35B` / `Kvark-Sparkle-2.2`, `194.9 GiB` on `DeepSeek-V4.1`) to NVMe behind a bounded `64 MiB` direct page cache (`~0.3 ms/tok` overhead).
- **Scales cleanly with better hardware:** Starts smoothly on an 8 GB laptop with no dGPU; automatically expands its hot-expert RAM cache on 16–32 GB machines (`10–25+ tok/s`); and puts the Spine + KV cache onto any **4–8 GB VRAM GPU** (Apple Metal, CUDA, Vulkan, ROCm) in 3-tier hybrid mode while freeing system RAM for experts.
- **Works with the tools you already use:** Built-in **Web Chat UI**, **OpenAI `/v1/chat/completions`**, **Anthropic `/v1/messages`** (point **Claude Code** directly at localhost), **`stratamoe code`** (built-in terminal coding agent), and `--kv-type q4_0` long context (32K–256K).
- **Pre-built releases — including Vulkan GPU & Apple Metal (no compiler required):** Grab a standalone binary bundle from **[GitHub Releases (`v0.5.0`)](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)** (zero VC++ redistributables on Windows, `GLIBC <= 2.35` on Linux, `macOS 13.3+` embedded Metal), pull a pre-packed model, and run.

---

## Supported Systems & Pre-Built Releases (`v0.5.0`)

Pre-built, CI-verified bundles (no C++ compiler, Visual Studio, CUDA Toolkit, VC++ Redistributable, or `sudo` required — only Python 3.9+ for the `stratamoe` CLI wrapper) are on the **[`v0.5.0` Releases page](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)**:

| Platform | Pre-Built Archive (`v0.5.0`) | Direct Storage Engine | CPU / GPU Compute | Target Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **Windows 10/11 + GPU (Vulkan)** | `stratamoe-windows-x64-vulkan.zip` | Win32 IOCP + `FILE_FLAG_NO_BUFFERING` | **3-Tier Vulkan GPU Spine + AVX2 Experts** (static `/MT`, zero DLLs) | **NVIDIA, AMD Radeon, & Intel Arc/iGPU** Windows PCs (zero CUDA Toolkit!) |
| **Windows 10/11 (CPU AVX2)** | `stratamoe-windows-x64-avx2.zip` | Win32 IOCP + `FILE_FLAG_NO_BUFFERING` | AVX2/FMA (static `/MT`, zero VC++/OpenMP DLLs) | Standard Intel/AMD Windows laptops & desktops |
| **Windows 10/11 (No-AVX2 Compat)** | `stratamoe-windows-x64-compat.zip` | Win32 IOCP + `FILE_FLAG_NO_BUFFERING` | SSE4.2 / scalar (`AVX=OFF`, `BMI2=OFF`, static `/MT`) | Budget Celeron, Pentium, Atom, and pre-2013 x64 PCs |
| **macOS 13.3+ Apple Silicon (`M1`–`M4`)** | `stratamoe-macos-arm64-metal.tar.gz` | `fcntl(F_NOCACHE)` + QD=8 `preadv` pool | **Embedded Apple Metal Spine + Vectorized NEON (`SDOT`)** | 8 GB / 16 GB+ MacBook Air, MacBook Pro, Mac mini |
| **Linux x64 + GPU (Vulkan)** | `stratamoe-linux-x64-vulkan.tar.gz` | Native `io_uring` + `O_DIRECT` (auto `preadv` fallback) | **3-Tier Vulkan GPU Spine + AVX2 Experts** (`GLIBC <= 2.35`, `$ORIGIN`) | **NVIDIA, AMD RADV (incl. Ryzen iGPU / Steam Deck), & Intel** Linux boxes |
| **Linux x64 (CPU AVX2)** | `stratamoe-linux-x64-avx2.tar.gz` | Native `io_uring` + `O_DIRECT` (auto `preadv` fallback) | AVX2/FMA (`GLIBC <= 2.35`, `$ORIGIN`, zero `libgomp`) | Ubuntu 22.04+, Debian 12+, Arch, Fedora, WSL2, SteamOS |
| **Linux ARM64 (NEON)** | `stratamoe-linux-arm64.tar.gz` | Native `io_uring` + `O_DIRECT` (auto `preadv` fallback) | **Vectorized ARM64 NEON (`SDOT`)** (`GLIBC <= 2.35`, `$ORIGIN`) | Raspberry Pi 5, ARM SBCs, Linux on Apple Silicon, ARM servers |

> **Have a GPU on Windows or Linux?** Start with **`stratamoe-windows-x64-vulkan.zip`** or **`stratamoe-linux-x64-vulkan.tar.gz`** — works out of the box on NVIDIA, AMD, and Intel GPUs with `--ngl auto` and zero SDK install. Prefer native CUDA or ROCm? Build from source with `./install.sh --cuda` / `--rocm` (Linux) or `.\install.ps1 -Cuda` (Windows). On **macOS Apple Silicon**, embedded Metal GPU offloading is already included in `stratamoe-macos-arm64-metal.tar.gz`.

---

## Pre-Packed Zero-Duplication Models ([Hugging Face Collection](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca))

Every model below is pre-packed as a 1×-size `.spine.gguf` + `.v2.stmoe` pair (**0 seconds local packing wait**, **0% disk duplication**), booted and benchmarked live on an **8 GB RAM laptop with no dGPU** (`GovShrinks=0`, `0 MiB` swap growth):

| Model | Params (Active) | License | Bundle Size (Spine + Pack) | Live 8 GB Laptop Speed (`pp128` / `tg64`) | Best For & Realistic 8 GB Context | One-Command Pull |
|---|---:|---|---:|---|---|---|
| **[Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE)** | **`34.7B / 3.0B`** | `Apache-2.0` | **`21.17 GB`** (`1.55` + `18.16 GiB`) | **`18.98` / `8.75 t/s`** (`6.59` exact, `21.51` Vulkan `pp128`) | **Best daily driver & coding agent.** Fast, Apache-2.0, supports `--spec ngram` (+28% code edits), **32K–128K** ctx (`q4_0` KV) | `stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE` |
| **[Gemma 4 26B-A4B-it](https://huggingface.co/Asystemoffields/gemma-4-26B-A4B-it-StrataMoE)** | `25.2B / 3.8B` | `Apache-2.0` | **`14.46 GB`** (`1.48` + `11.98 GiB`, `CLIQ0001`) | **`17.73` / `7.66 t/s`** (`6.05` exact, `6.5–7.2` `bitaudit`) | **Best compact all-rounder.** Official Google QAT `Q4_0`, native `bitaudit` lossless certification, **32K–64K (`q8_0`) / 128K–256K (`q4_0`)** ctx | `stratamoe pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE` |
| **[Qwen3-Coder-Next 80B-A3B](https://huggingface.co/Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE)** | **`79.7B / 3.0B`** | `Apache-2.0` | **`48.53 GB`** (`1.60` + `43.59 GiB`) | **`8.96` / `4.40 t/s`** (`2.96` exact) | **Maximum coding depth.** Direct non-thinking 80B coder; tiny `1.60 GiB` Spine leaves ~3 GiB free on 8 GB and scales to `8–15+ t/s` on 16–32 GB | `stratamoe pull Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE` |
| **[Kvark-Sparkle-2.2-35B-A3B](https://huggingface.co/Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE)** | **`56.4B / 3.0B`** | `Apache-2.0` | **`36.62 GB`** (`2.94` + `31.17 GiB`, PLE + `MTP-3`) | **`15.04` / `4.70 t/s`** (**`4.6 t/s` coding w/ `--spec mtp` (+24.3%)**) | **Next-gen Qwen4 agent fine-tune.** Higher-bit `UD-Q4_K_XL` (`Q5_K`/`Q6_K`), built-in zero-RAM `MTP-3`, `1M` native ctx, optional vision (`--mmproj`); 4K ctx on 8 GB, huge on 16 GB+ | `stratamoe pull Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE` |
| **[Qwen4-35B-A3B](https://huggingface.co/Asystemoffields/Qwen4-35B-A3B-StrataMoE)** | **`55.5B / 3.0B`** | `Apache-2.0` | **`32.90 GB`** (`3.03` + `27.60 GiB`, `10.73 GiB` PLE) | **`15.31` / `3.75 t/s`** (`2.84` exact, `0.35 ms/tok` PLE) | **Stock Alibaba Qwen4 w/ PLE offload.** Normally OOMs 8 GB laptops (`13.75 GiB` Spine); StrataMoE v4 offloads its `10.73 GiB` PLE table to NVMe cleanly | `stratamoe pull Asystemoffields/Qwen4-35B-A3B-StrataMoE` |
| **[GLM-4.7-Flash 30B-A3B](https://huggingface.co/Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE)** | `29.9B / 3.0B` | `MIT` | **`18.31 GB`** (`1.44` + `15.62 GiB`) | **`11.84` / `3.30 t/s`** (`2.74` exact) | **Permissive MIT-licensed reasoning & tool use.** `91.6` AIME 25 / `59.2` SWE-bench Verified, MLA compact KV, native `bitaudit`, scales fast on 16 GB+ | `stratamoe pull Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE` |
| **[DeepSeek-Coder-V2-Lite-Instruct](https://huggingface.co/Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE)** | `15.7B / 2.4B` | `DeepSeek` | **`10.36 GB`** (`0.78` + `8.87 GiB`, MLA) | **`17.37` / `5.97 t/s`** (`4.76` exact, `bitaudit` 95.7%) | **Lightest dedicated coder.** `799 MiB` Spine & `10.36 GB` disk — leaves ~2.5+ GiB free on 8 GB for heavy IDE/browser multitasking; 338 languages, 128K MLA ctx | `stratamoe pull Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE` |
| **[DeepSeek-V2-Lite-Chat](https://huggingface.co/Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE)** | `15.7B / 2.4B` | `DeepSeek` | **`10.36 GB`** (`0.78` + `8.87 GiB`, MLA) | **`18.50` / `5.28 t/s`** (`4.10` exact) | **Lightest general chat assistant.** Same `799 MiB` Spine & `10.36 GB` footprint; leaves `~3 GiB` free OS RAM on 8 GB laptops, strong EN/ZH chat | `stratamoe pull Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE` |

> **Not sure where to start?** Pick **`Qwen3.6-35B-A3B`** if you have ~22 GB free disk space and want the fastest all-around coding and agentic model, or **`Gemma 4 26B-A4B-it`** if you want a smaller `14.5 GB` download with strong general writing/coding and certified lossless `bitaudit`. Have 16 GB+ RAM or a 4–8 GB GPU and 50 GB free? Try **`Qwen3-Coder-Next 80B`** or **`Kvark-Sparkle-2.2-35B`**.

---

## Quick Start (No Sudo Required)

### Option A — Pre-Built Zero-Compiler Download (Fastest, All OSes + Vulkan/Metal GPU)

Download the matching archive from **[GitHub Release `v0.5.0`](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)** and extract it (only Python 3.9+ is needed for the `stratamoe` CLI):

**Windows (PowerShell or Command Prompt):**
```powershell
# Unzip stratamoe-windows-x64-vulkan.zip (any NVIDIA/AMD/Intel GPU),
# stratamoe-windows-x64-avx2.zip (CPU), or stratamoe-windows-x64-compat.zip (Celeron/Pentium)
cd stratamoe-windows-x64-vulkan
.\stratamoe.bat doctor
.\stratamoe.bat pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir .\models
.\stratamoe.bat serve .\models\Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --port 8080
```

**macOS (Apple Silicon — Metal GPU Spine + NEON) & Linux (`x86_64` Vulkan/AVX2 & `ARM64`):**
```bash
tar -xzf stratamoe-macos-arm64-metal.tar.gz   # or stratamoe-linux-x64-vulkan.tar.gz / stratamoe-linux-x64-avx2.tar.gz / stratamoe-linux-arm64.tar.gz
cd stratamoe-macos-arm64-metal
./stratamoe doctor
./stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir ./models
./stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --port 8080
```

### Option B — Build from Source (or Enable CUDA / Vulkan / ROCm GPU Hybrid)

```bash
# Linux / macOS: clones pinned llama.cpp, applies patch, builds, and verifies all 7 unit tests
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh              # Linux: CPU-only | macOS Apple Silicon: Metal Spine + NEON auto-enabled
# Optional 3-tier GPU+RAM+NVMe hybrid (offloads ~1.5 GB Spine + KV to 4 GB+ VRAM):
#   ./install.sh --cuda   # NVIDIA GPU (requires nvcc)
#   ./install.sh --vulkan # NVIDIA / AMD / Intel GPU (or use pre-built *-vulkan release)
#   ./install.sh --rocm   # AMD ROCm GPU (requires hipcc)

# Windows PowerShell (requires CMake + Visual Studio Build Tools):
#   .\install.ps1         # Add -Compat (no-AVX2), -Cuda, or -Vulkan as needed
```

### Common Workflows (Chat, APIs, Coding Agents, Long Context, Custom GGUFs)

```bash
# 1. Interactive terminal chat (use --preset bitaudit for Gemma 4 / GLM / DeepSeek, or --preset adaptive / exact)
stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf --preset bitaudit

# 2. Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --agent --port 8080

# 3. StrataCode — built-in Claude-Code-style local terminal coding agent
#    (Auto-starts server if needed, loads CLAUDE.md/AGENTS.md, 6 tools, diff previews, /undo, 2-stage /compact)
stratamoe code --workspace /path/to/your/repo

#    Or point official Claude Code directly at your local --agent server:
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=stratamoe claude --model qwen3.6-35b

# 4. Stretch context to 64K–128K+ on 8 GB RAM / 4 GB VRAM with q4_0 KV cache (auto-enables Flash Attention)
stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --agent --ctx 131072 --kv-type q4_0
stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf --ctx 131072 --kv-type q4_0

# 5. Zero-RAM speculative acceleration (+28% on Qwen3.6 code edits, +24% on Kvark-Sparkle w/ built-in MTP-3)
stratamoe run ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --spec ngram
stratamoe run ./models/Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf --preset adaptive --spec mtp --ctx 4096

# 6. Convert ANY upstream MoE GGUF (single or multi-shard) into a 0%-duplication bundle
stratamoe pack ./models/my-moe.gguf --spine
# Or pull upstream GGUF aliases directly:
#   stratamoe pull kvark-sparkle-2.2 | qwen4-35b | qwen3.6-35b | qwen3-coder-next | gemma4-26b | glm-4.7-flash | deepseek-coder-v2-lite | gpt-oss-20b | olmoe-7b

# 7. Benchmark exact / bitaudit / adaptive on your own machine
stratamoe bench ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf
```

---

## 3-Tier GPU + RAM + NVMe Hybrid (4–8 GB VRAM Desktops, Ryzen iGPUs, & Apple Silicon)

Have a discrete GPU (e.g., **GTX 1650 4 GB**, RTX 3050/4060 6–8 GB, AMD Radeon, or Intel Arc), a **Ryzen iGPU / Steam Deck**, or an **8–16 GB Apple Silicon Mac**? StrataMoE `v0.5.0` ships **pre-built Vulkan GPU bundles** for Windows and Linux (`stratamoe-windows-x64-vulkan.zip`, `stratamoe-linux-x64-vulkan.tar.gz`) and **embedded Metal** for macOS (`stratamoe-macos-arm64-metal.tar.gz`) — zero CUDA Toolkit or compiler required — and splits inference across all three memory tiers:

- **Tier 1 — VRAM (`--ngl auto` or `--ngl 99`):** Holds the compact **~1.5–1.6 GB Resident Spine** (embeddings, attention, shared MLPs, routers, `lm_head`) **+ KV cache** — accelerating prompt prefill (**`21.51 t/s`** `pp128` on `Qwen3.6-35B` even on an integrated AMD Radeon Vega iGPU) while pinning only the tiny MoE router tail and post-`down` weighted sum to CPU (8× less PCIe upload, real router probabilities on every GPU backend, and true **GPU Shared-MLP ∥ NVMe DMA overlap**, cutting exposed NVMe wait to **`22.4 ms/tok`**).
- **Tier 2 — System RAM (`CPU_STRATAMOE`):** With the Spine and KV cache moved to VRAM, nearly all free system RAM feeds StrataMoE's dual-pool `BitplaneCache` — automatically scaling its RAM ceiling from `62%` on 8 GB hosts up to **`78–85%`** on 16–32 GB machines to pin almost the entire active expert working set in RAM.
- **Tier 3 — NVMe SSD (Direct I/O):** Streams only cold tail bitplanes (or cold experts on 80B+ MoEs) with zero OS page-cache bloat.

Packed `.v2.stmoe` experts and v4 PLE tables automatically route to `CPU_STRATAMOE` — no manual `--cpu-moe` or `--no-host` flags needed:

```bash
# Example: any 4 GB+ NVIDIA/AMD/Intel GPU (using pre-built *-vulkan release, macOS Metal, or ./install.sh --cuda)
./stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf --ngl auto --ctx 32768
```

### Realistic Context Windows on 8 GB RAM (`--kv-type`)

Modern hybrid/SWA MoEs (`Gemma 4 26B`, `Qwen3.6-35B`, `Qwen3-Coder-Next`, `GLM-4.7-Flash`, `DeepSeek-V2-Lite`) have remarkably compact KV caches:
- **Gemma 4 26B (`25` SWA layers at fixed O(1) cost + `5` Global layers):** Comfortable daily driver at **`32K–64K` (`--kv-type q8_0`)**, or **`128K–256K` (`--kv-type q4_0`)** on 8 GB RAM (keep sliding-window attention enabled — never pass `--swa-full`).
- **Qwen3.6-35B & Qwen3-Coder-Next (Gated DeltaNet + sparse 2-head Gated Attention):** Comfortable at **`16K–32K` (`q8_0`)** and **`64K–128K` (`q4_0`)** on 8 GB RAM.
- **Qwen4-35B & Kvark-Sparkle-2.2 (`~3.0 GiB` Spine):** Start at **`4K–8K`** on 8 GB RAM; scales to **`32K–128K+`** on 16 GB+ RAM or with a 4–8 GB VRAM Spine offload.

---

## Choosing a Preset & Memory Safety

### Presets
- **`--preset bitaudit`** *(default on standard-attention models)*: Runs progressive `b=2/3/4` bitplanes first, inspects the top-1/top-2 logit margin (`--audit-tau 1.20`), and transparently rolls back uncertain tokens (`2.2–4.9%` on real code) to lossless `b=4` — delivering **100% token-for-token exactness** on coding and math (`6.5–7.2 t/s` on Gemma 4). *(Hybrid DeltaNet models automatically run `adaptive` when `bitaudit` is requested.)*
- **`--preset adaptive`** *(fastest, 0 skipped experts)*: Allocates progressive `b=2/3/4` bitplanes by routing weight without dropping a single routed expert — cuts NVMe traffic roughly in half (`71–107 MiB/tok`) for maximum interactive throughput (`8.75 t/s` on Qwen3.6-35B, `7.66 t/s` on Gemma 4 26B).
- **`--preset exact`**: Always executes 100% bit-exact lossless `b=4` (`Base+P1+P0`) matching the original upstream GGUF weights with zero bitplane truncation (`6.59 t/s` on Qwen3.6-35B, `6.05 t/s` on Gemma 4 26B).
- **Legacy v1 presets (`--preset hobbit` / `--preset turbo`)**: Still supported on legacy v1 `.stmoe` packs (`stratamoe pack --v1`).

### Memory Safety
- `--cache auto` (default) sizes `BitplaneCache` dynamically from available RAM (`62%` cap on 8 GB hosts, scaling to `78%` on 16 GB and `85%` on 32 GB+) while enforcing `--reserve` (`900 MiB` default OS headroom floor + `140 MiB` live safety cushion) and automatically deducting MTP drafter memory when `--mtp` is enabled.
- The **Suffix-First Elastic Memory Governor** polls OS available memory (`MemAvailable` / `GlobalMemoryStatusEx` / `host_statistics64`) every 8 tokens and sheds `P0 → P1 → Base` slabs (`madvise(MADV_DONTNEED)` on Linux, `MADV_FREE_REUSABLE` on macOS, `DiscardVirtualMemory` on Windows) immediately if desktop memory tightens.
- `stratamoe` automatically blocks `--no-repack` / `-nr` (which disables `ggml` extra buffer types including `CPU_STRATAMOE`) so an 8 GB host can never accidentally try to load a 14–48 GB model directly into RAM.

---

## Under the Hood: Architecture & Systems Engineering

For systems and ML engineers looking at how StrataMoE v4 achieves these numbers:

- **NVMe PLE / Engram Table Offloading (`GGML_OP_GET_ROWS`, Zone 3):** Automatically detects giant `per_layer_token_embd.weight` lookup tables (default `>= 256 MiB`, `--ple-min-mb`), streams them verbatim into 4 KiB-aligned Zone 3 of `.v2.stmoe`, strips them from `.spine.gguf`, and executes `GGML_OP_GET_ROWS` through a **bounded `64 MiB` 4-way set-associative direct 4 KiB page cache** (`--ple-cache-mb`, straddle-safe across page boundaries, supports all GGML quant types including `IQ4_NL`, `F8_E4M3`, `Q4_0`, `BF16`, `Q8_0`):
  - **`Qwen4-35B-A3B` (`55.52B`):** Slashes Resident Spine **`13.75 GiB → 3.03 GiB`** (`10.73 GiB` `IQ4_NL` PLE offloaded to NVMe, **`103.5 ms` across 8,322 lookups** = `0.35 ms/tok` on real decode, `0 MiB` swap growth).
  - **`DeepSeek-V4.1-Flash` (`1T`-class):** Slashes Resident Spine **`203.09 GiB → 8.22 GiB`** (`194.87 GiB` Engram table offloaded to NVMe, unlocking 1T-class models on 16 GB+ hosts with fast NVMe).
- **Universal Multi-GGUF 3-Plane Lossless Bitplane Container (`.stmoe` v2/v3/v4, 0% Disk Duplication):** Slices routed MoE experts into `4 KiB`-aligned progressive bitplanes directly from standard GGUFs (including mixed per-layer/per-role quants, dense leading/alternating layers, and multi-shard split GGUFs `*-00001-of-0000N.gguf` including 0-tensor metadata shards):
  - **`Q4_0` (`MSB-Q4_0`, `2.5/3.5/4.5 bpw`):** `9.47 dB` (`b=2`) → `16.78 dB` (`b=3`) → **`∞ dB` lossless (`b=4`)** — Gemma 4 26B QAT (`-35.6%` smaller than v1: `19.99 GB → 12.87 GB`, packed in `29.4 s`).
  - **`Q4_K` (`MSB-Q4_K`, `2.5/3.5/4.5 bpw`):** **`10.48 dB`** (`b=2`) → **`17.49 dB`** (`b=3`) → **`∞ dB` lossless (`b=4`)** — Qwen3/3.6/4, Qwen3-Coder-Next, OLMoE, Mixtral, DeepSeek, GLM-4.
  - **`Q5_K` (`MSB-Q5_K`, `2.5/3.5/5.5 bpw`):** `80 B Base [b4,b3]` + `32 B P1 [b2]` + `64 B P0 [b1,b0]` = `176 B` (**0% dup**, **`∞ dB` bit-exact 5-bit at `b=4`**) — unlocks 100% 3-plane streaming on Unsloth Dynamic `UD-Q4_K_XL` / `Q5_K_M` models like `Kvark-Sparkle-2.2-35B-A3B`.
  - **`Q6_K` (`MSB-Q6_K`, `2.56/4.56/6.56 bpw`):** **`10.15 dB`** (`b=2`) → **`22.70 dB`** (`b=3`, 4-bit) → **`∞ dB` lossless (`b=4`, 6-bit)** — unlocks full 3-plane streaming on mixed `Q4_K_M` / `UD-Q4_K_XL` `down_exps` tensors.
  - **`MXFP4` (`MSB-MXFP4`, `2.25/3.25/4.25 bpw`):** 2-bit → 3-bit E2M0 → **`∞ dB` lossless E2M1** (`err = 0.00e+00`) — OpenAI `gpt-oss-20b` / `gpt-oss-120b`.
  - **All Other 30+ GGML Quant Types (`RAW` Lossless Fallback):** `IQ4_XS`, `IQ4_NL`, `Q3_K`, `Q2_K`, `Q8_0`, `Q5_0`, `F16`, `BF16`, and custom mixed quants stream losslessly via direct I/O + `BitplaneCache` + Elastic OS Memory Governor (even mixed per-layer alongside 3-plane tensors).
- **All 40+ MoE Architectures in `llama.cpp` + Universal Shared-Expert DMA Overlap (CPU & GPU):** Automatically hooks `ffn_moe_argsort` and `ffn_moe_weights*` across fused (`gate_up + down`) and separate (`gate + up + down`) MoE models — Gemma 4, Qwen3/3.5/3.6/Next/4, GPT-OSS, OLMoE, DeepSeek V2/V3/R1, Mixtral, Llama 4, GLM-4 MoE, Granite, MiniMax, and more — and overlaps Shared-Expert / Shared-MLP GEMVs behind in-flight expert DMA across `gemma4`, `qwen35moe`, `qwen3next`, `qwen4exp`, `deepseek2`, and `glm4-moe` (on both CPU and GPU hybrid backends).
- **Portable Hardware-Tuned Bitplane Microkernels (AVX2, ARM64 NEON, Scalar):** Template-specialized 2-row sequential `dot2` `<DEPTH>` microkernels across all 5 progressive formats (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`) with AVX2 memory-form 2-bit unpack + `vpshufb`/`vpmaddwd` scale fusion, fused decode `UP+GATE` dispatch, true vectorized 128-bit ARM64 NEON (`vqtbl1q_u8` + `SDOT` `vdotq_s32`) kernels, and portable scalar fallbacks for older no-AVX2 CPUs — pushing **`Qwen3.6-35B-A3B` to `8.75 t/s` (`adaptive`) / `6.59 t/s` (`exact`)** and **`OLMoE-1B-7B` (`--cache 900`) to `20.06 t/s` (`adaptive`) / `10.58 t/s` (`exact`)**.
- **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor:** Splits RAM into **Pool A (`Base`)** and **Pool B (`P1/P0` suffixes)** with a strict prefix invariant (`P0 ⇒ P1 ⇒ Base`). Holding `Base` planes (`1.77 MiB` vs `3.19 MiB`) expands RAM expert capacity by **+30% (`~935` experts = `24.3%` of a 26B model in ~1.6 GiB)**, driving **`74–83%` Base hit rates** and cutting NVMe reads down to **`71–107 MiB/tok`**.
- **Co-Activation Clique Disk Ordering (`CLIQ0001`):** Optional routing-trace clique builder (`scripts/build_cliques.py`) reorders experts on disk so co-activated experts sit adjacent, cutting contiguous disk runs/layer by **`-42.2%` (`7.60 → 4.39`)** and tightening LBA span **`2.31×`**.
- **Speculative Decoding (DeltaNet O(1) `rs_replay` + Zero-RAM `--spec ngram` + `MissStop`):** Extends `llama.cpp` bounded recurrent snapshot rollback (`rs_replay`) to `ngram-*` and `draft-simple` across hybrid DeltaNet models (`Qwen3.6-35B`, `Qwen3-Coder-Next`, `Qwen4-35B`) and raises batch-verify decode limits (`n_tokens <= 12`, `MAX_DECODE_UNIQUE=60`). Pass `--spec ngram` (`0 MiB` extra RAM) for **`+28.3%` (`6.0 → 7.7 t/s`)** on `Qwen3.6-35B` code edits, `--spec mtp` for built-in MTP heads (`+24.3%` on `Kvark-Sparkle-2.2`), or `--mtp <file>` + live miss-rate **`MissStop`** for external Gemma 4 MTP drafters (`+20.5%` to `+67%` over naive MTP).

---

## Measured Real-Weights Benchmarks (8 GB Consumer Laptop)

Tested live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3, **8 GiB soldered LPDDR4X-4266** / `7.03 GiB` usable, no dGPU, **KIOXIA BG5 DRAM-less PCIe Gen3 x4 NVMe**) running official **`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`** (`14.44 GB`, `25.23 B` params, Apache-2.0, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `CLIQ0001` `.v2.stmoe` = `12.87 GB`)

| Configuration | Sidecar Size | `pp128` Prefill | `tg64` Decode | Base Hit | NVMe / tok | Exposed I/O | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `llama.cpp` default (`-lm mmap`)** | — | OOM / Hang | OOM / Hang | — | Saturated | — | Swap-locks host |
| **Stock `llama.cpp` safe (`-lm mmap --repack 0`)** | — | `9.22 t/s` | `3.96 t/s` | — | OS blind | — | `+314 MiB` (`5.95 GiB` cache) |
| **StrataMoE v1 `hobbit`** *(legacy `Q4+Q2`)* | `19.99 GB` | `15.15 t/s` | `6.95 t/s` | `79.9%` | ~`175 MiB` | `34.2 ms` | Clean |
| **StrataMoE v1 `turbo`** *(skips tail experts)* | `19.99 GB` | `16.43 t/s` | `7.52 t/s` | `80.8%` | `144 MiB` | `28.4 ms` | Clean |
| **StrataMoE v2 `exact`** *(100% lossless `b=4`)* | **`12.87 GB`** | **`17.10 t/s`** (`1.85×`) | **`6.05 t/s`** (`1.53×`) | `73.5%` | `203.4 MiB` | `30.1 ms` | **`0 MiB`** (`GovShrinks=0`) |
| **StrataMoE v2 `adaptive`** *(0 skipped experts!)* | **`12.87 GB`** | **`17.73 t/s`** (`1.92×`) | **`7.66 t/s`** (`1.93×`) | **`79.9%`** | **`107.4 MiB`** | **`18.3 ms`** | **`0 MiB`** (`GovShrinks=0`) |

> **Note on `bitaudit` in `llama-bench`:** `llama-bench tg64` feeds repeated dummy `<pad>` tokens with no prompt context, producing flat random logits that trigger `BitAudit` on `53.5%` of steps (`4.40 t/s` synthetic; `17.20 t/s` `pp128`). On real user prompts below, `BitAudit` triggers only **`2.2–4.9%`** of tokens and runs at **`6.5–7.2 t/s`**.

### 2. Real Natural-Language & Coding Generation (`llama-cli`, `--temp 0 --seed 42 --reasoning off`)

| Workload & Configuration | Prompt | Decode | Speedup vs Stock | NVMe / tok | Audits / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stock `llama.cpp` safe (`--no-repack`)** | `3.1 t/s` | `2.3 t/s` | `1.00×` | OS thrash | `+847 MiB` swap in 64 toks! |
| **Coding (`M=1`) — v2 `bitaudit`** *(default)* | **`8.2 t/s`** | **`6.5 t/s`** | **`2.83×`** | `137.7 MiB` | `Audit=4/182 (2.2%)`, **100% token-identical to `exact`** |
| **Coding (`M=1`) — v2 `adaptive`** | `7.5 t/s` | **`6.7 t/s`** | **`2.91×`** | `136.8 MiB` | `GovShrinks=0`, **100% token-identical to `exact`** |
| **Refactoring — v2 `bitaudit` + `ngram-simple`** *(0 MiB draft)* | `14.4–16.3 t/s` | **`7.1–7.2 t/s`** | **`3.13×`** | `126.7 MiB` | `Audit=5/103 (4.9%)`, **100% token-identical**, 0 MB draft RAM |
| **Refactoring — v2 `adaptive` + `ngram-simple`** *(0 MiB draft)* | `14.3 t/s` | **`7.3 t/s`** | **`3.17×`** | `125.9 MiB` | `AvgBits=2.96b`, `IO=27.7 ms/tok`, `GovShrinks=0` |
| **Coding + Official MTP (`Q4_K_M`, NO `MissStop`)** | — | `3.9 t/s` | `1.70×` | — | Wasted 132 rejected drafts (`312` tokens evaluated) |
| **Coding + Official MTP (`Q4_K_M` + `MissStop`)** | — | **`4.7 t/s`** | `2.04×` | — | **`+20.5%`** pure `MissStop` gain (`312 → 207` evals) |
| **Coding + Official MTP (`Q2_K` + `MissStop` + `adaptive`)** | `7.6 t/s` | **`6.5 t/s`** | `2.83×` | `138.4 MiB` | **`+67%`** vs naive MTP (`IO=28.2 ms/tok`, `GovShrinks=0`) |

**Per-token decode latency breakdown (`v2 adaptive` `tg64`, `131.2 ms/tok` = `7.66 t/s`):**
- Resident Spine (`1.5 GiB` Attention + Shared MLP + `Q6_K` `lm_head`): `70.4 ms`
- Routed MoE AVX2 Bitplane Compute (all 8/8 experts/layer, `AvgBits=3.21b`): `42.5 ms`
- Exposed NVMe `io_uring READV` Wait (after Shared-MLP overlap + `79.9%` Base hit): **`18.3 ms`**

### 3. Verified Multi-GGUF Real-Weights Matrix (Forced Streaming `--cache 900`, `OLMoE-1B-7B`, Separate `gate/up/down`)

| Real GGUF Format / Layout | v3 Encoding (0% Dup) | Pack Time | `exact` | `bitaudit` | `adaptive` | Exactness / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Q4_K_M`** *(mixed `Q4_K` + `Q6_K`)* | `Q4_K(3p)x40, Q6_K(3p)x8` | `7.5 s` | **`10.58 t/s`** | **`12.1 t/s`** *(code)* | **`20.06 t/s`** | `56.46 t/s` `pp128` (`14.5 ms/tok` MoE compute); `61.8 MiB/tok` NVMe (`adaptive`) |
| **`MXFP4`** *(`gpt-oss` format)* | `MXFP4(3p)x48` | `7.8 s` | `11.4 t/s` | **`13.1 t/s`** | **`16.0 t/s`** | **100% char-identical to stock** (`exact` & `bitaudit`); `-46%` to `-53%` NVMe (`54–63 MiB/tok`) |
| **`IQ4_XS` + `Q5_K`** *(universal `RAW`)* | `IQ4_XS(raw)x46, Q5_K(raw)x2` | `6.6 s` | — | **`12.4 t/s`** | — | Auto 100% Pool A (`PoolB=0`), `GovShrinks=0`, lossless native `ggml` SIMD |
| **2-Shard Split GGUF** *(`-00001-of-00002`)* | `Q4_K(3p)x40, Q6_K(3p)x8` | `7.5 s` | — | **`11.0 t/s`** | — | Auto-merges all shards into one `.v2.stmoe` sidecar (`97 MiB/tok`) |

---

## Advanced Packing & Optimization

```bash
# Build Co-Activation Cliques (CLIQ0001) to cut disk runs -42% on any GGUF
STRATAMOE_TRACE_OUT=/tmp/trace.bin stratamoe run ./models/gemma-4-26B_q4_0-it.gguf -p "Your prompts..." -n 256
python3 scripts/build_cliques.py /tmp/trace.bin -o /tmp/gemma4.cliques
stratamoe pack ./models/gemma-4-26B_q4_0-it.gguf --cliques /tmp/gemma4.cliques --spine

# Extract .spine.gguf from an already-packed model in ~2–4s
stratamoe pack ./models/my-moe.gguf --spine-only

# Optional: External Gemma 4 MTP speculative drafter + MissStop (shines on 12–16 GB+ hosts)
stratamoe pull gemma4-26b-mtp --dir ./models
stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf --preset adaptive \
  --mtp ./models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --draft-max 4
```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [stratamoe](stratamoe) / [stratamoe.bat](stratamoe.bat) | Cross-platform zero-dependency Python 3 CLI (`doctor`, `pull`, `pack`, `run`, `serve`, `code`, `bench`) |
| [scripts/strata_code.py](scripts/strata_code.py) | StrataCode — zero-dependency Claude-Code-style local terminal coding agent (`CLAUDE.md`, 6 tools, diffs, `/undo`, `/compact`) |
| [install.sh](install.sh) / [install.ps1](install.ps1) | One-command no-sudo source installers for Linux, macOS (Metal auto-enabled), and Windows (AVX2 / compat / CUDA / Vulkan) |
| [CMakeLists.txt](CMakeLists.txt) | Cross-platform CMake build for `stmoe_pack` and `test_correctness` (MSVC, Clang, GCC) |
| [.github/workflows/build.yml](.github/workflows/build.yml) | 7-target CI matrix building and verifying Windows (Vulkan + AVX2 + compat), macOS Apple Silicon (Metal), and Linux (Vulkan + x64 AVX2 + ARM64) releases |
| [patches/llama-cpp-stratamoe.patch](patches/llama-cpp-stratamoe.patch) | Clean upstream `llama.cpp` patch (`stratamoe.h` + `stratamoe.cpp` v4 + GPU hybrid + `BitAudit`, 0-fuzz apply) |
| [include/strata_platform.hpp](include/strata_platform.hpp) | Cross-platform OS abstraction (VM alloc/reset, OS RAM queries, 64-bit file I/O, portable FP16/SIMD helpers) |
| [include/stmoe_format.hpp](include/stmoe_format.hpp) | `.stmoe` v1/v2/v3/v4 universal container (`MSB-Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`MXFP4` + `RAW` + `CLIQ0001` + Zone 3 PLE/Engram) |
| [include/bitplane_kernels.hpp](include/bitplane_kernels.hpp) | Exact lossless 3-plane slicers + AVX2/FMA, ARM64 NEON, and scalar `b=2/3/4` kernels for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4` |
| [include/bitplane_cache.hpp](include/bitplane_cache.hpp) | Dual-Pool Suffix-First Gated-CRF `BitplaneCache` + Suffix-First Elastic OS Memory Governor |
| [include/io_uring_engine.hpp](include/io_uring_engine.hpp) | Cross-platform direct async storage engine (Linux `io_uring`+`O_DIRECT` / `pread` fallback, Win32 IOCP, macOS `F_NOCACHE`) |
| [include/expert_cache.hpp](include/expert_cache.hpp) / [include/quant_kernels.hpp](include/quant_kernels.hpp) | Legacy v1 global zero-copy slab-swap `StrataCache` and `Q4_0` / `Q2_S` kernels |
| [tools/stmoe_pack.cpp](tools/stmoe_pack.cpp) | Streaming low-RAM universal GGUF (single & split shards) → `.v2.stmoe` + zero-dup `.spine.gguf` packer |
| [scripts/build_cliques.py](scripts/build_cliques.py) | Greedy co-activation clique LBA optimizer (`STRATAMOE_TRACE_OUT` → `CLIQ0001`) |
| [scripts/hf_publish.py](scripts/hf_publish.py) | Validator & chunked Hugging Face Hub uploader for zero-duplication `.spine.gguf` + `.v2.stmoe` releases |
| [hf_cards/](hf_cards/) | Hugging Face Model Cards (`README.md`) for all 8 published bundles |
| [tests/test_correctness.cpp](tests/test_correctness.cpp) | 7-suite automated correctness, multi-quant lossless bitplane, split-GGUF, `.spine.gguf` & v4 PLE/Engram test runner |
| [DESIGN.md](DESIGN.md) | Full hardware physics audit, v1 & v2 architecture spec, ablations, and cross-hardware scaling matrix |

---

## License

MIT License — see [LICENSE](LICENSE). Upstream `llama.cpp` components retain their MIT license; model weights retain their respective upstream licenses (Apache-2.0, MIT, or DeepSeek Model License).
