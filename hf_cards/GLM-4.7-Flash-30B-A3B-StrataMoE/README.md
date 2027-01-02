---
license: mit
base_model:
  - zai-org/GLM-4.7-Flash
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - glm4
  - glm
  - deepseek2
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
  - conversational
  - code-generation
  - reasoning
  - windows
  - macos
  - apple-silicon
  - local-llm
language:
  - en
  - zh
---

# GLM-4.7-Flash 30B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Zhipu's MIT-licensed 30B-A3B reasoning & coding MoE (`zai-org/GLM-4.7-Flash`, `29.94B` total / `3B` active, `91.6` AIME 25 / `59.2` SWE-bench Verified, 131K context)** locally at **`3.0–3.3 tok/s` decode (`11.84 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — with pre-built bundles for **Windows 10/11 (Vulkan GPU, AVX2, & Celeron/Pentium compat)**, **macOS Apple Silicon (embedded Metal + NEON)**, and **Linux (Vulkan GPU, `x86_64`, & `ARM64`)**, **`>2.5 GiB` RAM still free for your OS**, **0 MiB page-cache bloat**, **0.00% disk duplication**, and **100% bit-exact lossless `Q4_K`/`Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE bundle** (`.spine.gguf` + `.v2.stmoe`): **`18.31 GB` total** — byte-for-byte the exact same disk & download footprint as the upstream `Q4_K_M` GGUF, with **zero local repacking wait**.

- **Pre-built releases (`v0.5.0`, no compiler needed — incl. Vulkan GPU & Metal):** [github.com/asystemoffields/stratamoe/releases/tag/v0.5.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`unsloth/GLM-4.7-Flash-GGUF`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) (`GLM-4.7-Flash-Q4_K_M.gguf`, MIT) from [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)

---

## Why choose this model?

If you want a **MIT-licensed 30B reasoning, math, coding, and tool-use MoE** with compact MLA context and native `BitAudit` lossless rollback:

- **Strong upstream reasoning benchmarks (`MIT` license):** Scores `91.6` AIME 25, `75.2` GPQA, `59.2` SWE-bench Verified, and `79.5` τ²-Bench under an unrestricted MIT license.
- **Compact `1.44 GiB` Spine + Multi-Head Latent Attention (MLA):** `47` layers (dense Layer 0 + `46` MoE layers × `64` routed experts, `top-4` active + shared expert) with MLA's compressed KV cache keep memory footprint lean — leaving **`>2.5 GiB` free OS RAM** on an 8 GB laptop and supporting long context (`32K–64K+` with `--kv-type q4_0`, 131K native).
- **Full native `BitAudit` lossless rollback:** Because MLA uses standard rewindable KV cache, `--preset bitaudit` verifies logit margins dynamically and rolls back uncertain tokens to lossless 4-bit/6-bit automatically.
- **Big jump on 16 GB+ laptops & 4–8 GB VRAM desktops:** Because GLM-4.7-Flash has only `64` experts per layer (`15.62 GiB` total), a **16 GB laptop**, **Apple Silicon Mac**, or **4–8 GB VRAM GPU hybrid** (`--ngl auto` offloads the `1.44 GiB` Spine + KV to VRAM) caches **`>60%` of all experts in RAM** automatically (`--cache auto`), pushing decode well past **`10–18+ tok/s`**.

> **Comparing the collection:** Prioritize raw 8 GB decode speed (`7.7–8.75 t/s`) over MIT licensing / GLM's reasoning style? Try [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE) or [Gemma 4 26B](https://huggingface.co/Asystemoffields/gemma-4-26B-A4B-it-StrataMoE).

---

## How StrataMoE runs it cleanly on 8 GB hardware

Instead of thrashing OS `mmap` page cache on an 8 GB laptop, **StrataMoE** strips all `15.62 GiB` of routed experts (`138 / 138` tensors) into a 4 KiB-aligned progressive bitplane container (`.v2.stmoe`) with **0.00% disk overhead**:

| Expert Tensor Format | Tensors | `Base` (`b=2`) | `+ P1` (`b=3`) | `+ P0` (`b=4`, Lossless) |
|---|---:|---|---|---|
| **`MSB-Q4_K`** (`gate/up/down`) | `116` | `2.5 bpw` (`10.48 dB` SNR) | `3.5 bpw` (`17.49 dB` SNR) | **`4.5 bpw` bit-exact `Q4_K`** (`err < 1e-4`) |
| **`MSB-Q6_K`** (`down` layers) | `22` | `2.56 bpw` (`10.15 dB` SNR) | `4.56 bpw` (`22.70 dB` SNR) | **`6.56 bpw` bit-exact `Q6_K`** (`err < 1e-4`) |

Combined with **direct OS-bypass storage I/O** (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS), **`top_k`-normalized bitplane allocation** (calibrated so `top-4` MoEs get full progressive savings), **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor**, **zero-reread sparse-coalesced prefill**, and **`BitAudit`**, GLM-4.7-Flash runs smoothly on 8 GB laptops without freezing the desktop.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`)

| Mode | `pp128` Prefill | `tg64` Decode | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM (`Swap` Δ) |
|---|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(0 skipped experts, `3.43b` avg)* | **`11.70 t/s`** | **`3.30 t/s`** | **`51.5%`** *(19.8% cached)* | **`348.8 MiB`** (`-23%`) | **`0`** | `2,530 MiB` (`0 MiB` swap Δ) |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`11.84 t/s`** | **`2.74 t/s`** | `46.1%` *(15.3% cached)* | `451.2 MiB` | **`0`** | `2,542 MiB` (`0 MiB` swap Δ) |

### 2. Real Interactive Coding (`llama-cli`, `--reasoning off --temp 0 --seed 42`)

| Mode | Prompt Prefill | Decode Speed | Base Hit | NVMe / tok | Audits / Fidelity | Free OS RAM |
|---|---:|---:|---:|---:|---|---:|
| **`adaptive`** | **`4.9 t/s`** | **`3.0 t/s`** | **`55.9%`** | `370.0 MiB` | `AvgBits=3.27b`, clean typed Python LRU cache | `2,555 MiB` |
| **`bitaudit`** *(margin-certified)* | **`5.0 t/s`** | **`2.6 t/s`** | `55.7%` | `390.3 MiB` | `Audit=17/129`, full MLA KV rollback verified | `2,526 MiB` |
| **`exact`** *(100% lossless)* | **`5.0 t/s`** | **`2.3 t/s`** | `49.2%` | `520.3 MiB` | 100% bit-exact `Q4_K`/`Q6_K` | `2,585 MiB` |

---

## Which files?

Both files belong in the **same directory** (zero duplication — total size is `18.31 GB`):

1. **`GLM-4.7-Flash-Q4_K_M.spine.gguf`** (`1.437 GiB` / `1.542 GB`) — Complete GGUF v3 header, tokenizer, embeddings, dense Layer 0, MLA attention, norms, shared experts, and routers (`706` tensors), tagged `stratamoe.spine_only = true`.
2. **`GLM-4.7-Flash-Q4_K_M.v2.stmoe`** (`15.618 GiB` / `16.770 GB`) — All `46 × 64` routed experts (`138` tensors: `116 × MSB-Q4_K`, `22 × MSB-Q6_K`) pre-packed into 4 KiB-aligned lossless 3-plane bitplanes.

> **Note:** Because routed experts live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Supported systems & quick start

### 1. Get StrataMoE (Pre-built zero-compiler downloads, or build from source)

Download the matching bundle from **[GitHub Release `v0.5.0`](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)** (no compiler, CUDA Toolkit, or VC++ Redistributable required — only Python 3.9+ for the CLI wrapper):

- **Windows 10/11 + GPU (NVIDIA / AMD / Intel):** `stratamoe-windows-x64-vulkan.zip` *(3-tier Vulkan GPU Spine + AVX2 experts out of the box with `--ngl auto`)*
- **Windows 10/11 (CPU):** `stratamoe-windows-x64-avx2.zip` *(or `stratamoe-windows-x64-compat.zip` for Celeron/Pentium/older x64 CPUs without AVX2/BMI2)*
- **macOS 13.3+ Apple Silicon (`M1`–`M4`):** `stratamoe-macos-arm64-metal.tar.gz` *(embedded Apple Metal GPU Spine + vectorized NEON experts out of the box)*
- **Linux x64 + GPU (NVIDIA / AMD RADV / Intel):** `stratamoe-linux-x64-vulkan.tar.gz` *(3-tier Vulkan GPU Spine + AVX2 experts, `GLIBC <= 2.35`)*
- **Linux (CPU `x86_64` / `ARM64`):** `stratamoe-linux-x64-avx2.tar.gz` / `stratamoe-linux-arm64.tar.gz` *(`GLIBC <= 2.35`, vectorized NEON on ARM64)*
- **Prefer native CUDA or ROCm?** Clone the repo and run `./install.sh --cuda` / `--rocm` (Linux) or `.\install.ps1 -Cuda` (Windows).

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
# macOS / Linux (inside the extracted release folder, or after ./install.sh)
./stratamoe pull Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE --dir .\models
```

### 3. Chat or serve locally (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/GLM-4.7-Flash-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 16384 --reserve 900 --temp 0.7 --top-p 0.95

# Margin-certified lossless BitAudit mode in CLI
./stratamoe run ./models/GLM-4.7-Flash-Q4_K_M.spine.gguf \
  --preset bitaudit --ctx 16384 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\GLM-4.7-Flash-Q4_K_M.spine.gguf --preset adaptive --ctx 16384 --temp 0.7 --top-p 0.95
```

> **Tip for 16 GB+ laptops & 4–8 GB VRAM desktops:** leave `--cache auto` and `--ngl auto` — StrataMoE offloads the `1.44 GiB` Spine + KV to VRAM (on pre-built Vulkan GPU / macOS Metal / CUDA builds) and expands RAM cache to hold `>60%` of experts, pushing decode well past **`10–18+ tok/s`**.

---

## Footprint & integrity

| File | Exact Bytes | Size | SHA-256 |
|---|---:|---:|---|
| `GLM-4.7-Flash-Q4_K_M.spine.gguf` | `1,542,463,872` | `1.437 GiB` (`1.542 GB`) | `54cc692c7f1f3a4b1cf57ad232bed4a6139d1f8c08fbc090332d2a033490d712` |
| `GLM-4.7-Flash-Q4_K_M.v2.stmoe` | `16,769,900,544` | `15.618 GiB` (`16.770 GB`) | `fde375284764442a868e1308cf818ce1e4bcf4e655d8d470536bf054e8217e68` |
| **Total bundle** | **`18,312,364,416`** | **`17.055 GiB` (`18.312 GB`)** | **0.00% expert duplication vs upstream `18.31 GB` GGUF!** |

- **Spine tensors:** `706` (including dense Layer 0, exact bytes from `unsloth/GLM-4.7-Flash-GGUF`)
- **Routed expert tensors:** `138` (`46 × [gate, up, down]`, `64` experts/layer, `116 × MSB-Q4_K` + `22 × MSB-Q6_K`, 100% 3-plane lossless)
- **Verified against:** StrataMoE v3+ (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash)
- **Source GGUF:** [https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF)
- **License:** MIT (matching upstream `zai-org/GLM-4.7-Flash`).
