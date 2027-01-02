---
license: other
license_name: deepseek
license_link: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/LICENSE
base_model:
  - deepseek-ai/DeepSeek-V2-Lite-Chat
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - deepseek
  - deepseek2
  - chat
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
  - windows
  - macos
  - apple-silicon
  - local-llm
language:
  - en
  - zh
---

# DeepSeek-V2-Lite-Chat 16B-A2.4B · StrataMoE Zero-Duplication Bundle

Run **DeepSeek's 16B conversational MoE (`deepseek-ai/DeepSeek-V2-Lite-Chat`, `15.71B` total / `2.4B` active, Multi-head Latent Attention, 32K context)** locally at **`4.10–5.28 tok/s` decode (`18.52 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — with pre-built bundles for **Windows 10/11 (Vulkan GPU, AVX2, & Celeron/Pentium compat)**, **macOS Apple Silicon (embedded Metal + NEON)**, and **Linux (Vulkan GPU, `x86_64`, & `ARM64`)**, **`2.7–3.1 GiB` RAM still free for your OS**, **0 MiB page-cache bloat**, **0 MiB swap growth**, **0.00% disk duplication**, and **100% bit-exact lossless `Q4_K`/`Q5_0`/`Q8_0` reconstruction**.

This repository ships the **zero-duplication StrataMoE bundle** (`.spine.gguf` + `.v2.stmoe`): **`10.36 GB` total** — matching the upstream `Q4_K_M` GGUF with **zero local repacking wait**.

- **Pre-built releases (`v0.5.0`, no compiler needed — incl. Vulkan GPU & Metal):** [github.com/asystemoffields/stratamoe/releases/tag/v0.5.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`mradermacher/DeepSeek-V2-Lite-Chat-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF) (`DeepSeek-V2-Lite-Chat.Q4_K_M.gguf`) from [`deepseek-ai/DeepSeek-V2-Lite-Chat`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat)

---

## Why choose this model?

If you want a **minimal-footprint 16B general chat and English/Chinese MoE** that leaves maximum RAM free on an 8 GB machine:

- **Maximum multitasking headroom (`799 MiB` Spine, `10.36 GB` total):** Leaves **`~2.7–3.1 GiB` of RAM free for your OS** while actively generating on an 8 GB laptop — easy to keep running in the background without swap stalls.
- **Fast prefill & compact MLA KV cache (`18.50 t/s` `pp128`):** `27` layers (Layer 0 dense + `26` MoE layers × `64` routed experts `top-6` + `2` shared experts) with Multi-head Latent Attention keep 32K context tight and support full `--preset bitaudit` dynamic lossless token certification.
- **Near-native speed on 16 GB+ laptops & 4 GB VRAM GPUs:** With just `8.87 GiB` of routed experts, a **16 GB machine**, **Apple Silicon Mac**, or **4 GB VRAM GPU hybrid** (`--ngl auto` puts the `799 MiB` Spine + KV into VRAM) holds nearly the whole model hot in RAM automatically.

> **Comparing the collection:** Focused primarily on software engineering? Try [DeepSeek-Coder-V2-Lite-Instruct](https://huggingface.co/Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE). Have `15–21 GB` of disk space and want newer-generation quality and faster decode? Try [Gemma 4 26B](https://huggingface.co/Asystemoffields/gemma-4-26B-A4B-it-StrataMoE) or [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE).

---

## How StrataMoE runs it cleanly on 8 GB hardware

- **Ultra-lean Resident Spine (`0.78 GiB`):** Layer 0 dense FFN, all 27 MLA attention layers, shared experts, routers, norms, and embeddings stay in RAM (or VRAM in GPU-hybrid mode) — leaving **`~2.3 GiB`** for the hot-expert `BitplaneCache` (`21.5%` of all experts pinned in RAM) plus **`~2.7–3.1 GiB`** free for the OS.
- **Universal Mixed-Quant Container:** Handles DeepSeek-V2's mixed expert quantization seamlessly — `52 × Q4_K` tensors (`gate`/`up`) in lossless 3-plane `MSB-Q4_K` bitplanes (`2.5 / 3.5 / 4.5 bpw`) + `14 × Q5_0` and `12 × Q8_0` (`down` projections) in bit-exact lossless `RAW` streaming.
- **Direct OS-bypass storage I/O + Elastic Memory Governor:** Streams cold weights directly from NVMe (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS) with zero OS page-cache bloat and automatic RAM release under desktop load.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`18.50 ± 1.68 t/s`** | **`5.28 ± 0.70 t/s`** | `3.30b` | **`55.7%`** *(21.5% cached)* | **`257.7 MiB`** (`-33%`) | **`0`** | `2,694 MiB` |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`18.26 ± 1.51 t/s`** | **`4.10 ± 0.52 t/s`** | `4.00b` | `48.9%` *(16.6% cached)* | `384.5 MiB` | **`0`** | `3,143 MiB` |
| **`bitaudit`** *(logit-margin certified lossless)* | **`18.52 ± 1.80 t/s`** | `3.03 ± 0.22 t/s` *(random bench)* | `3.17b` *(chat)* | `62.2%` *(21.5% cached)* | `255.0 MiB` | **`0`** | `2,726 MiB` |

---

## Which files?

Both files belong in the **same directory** (zero duplication — `10.36 GB` total, matching the upstream `Q4_K_M` GGUF):

1. **`DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf`** (`0.780 GiB` / `0.837 GB`) — Complete GGUF v3 header, tokenizer, embeddings, Layer 0 dense FFN, MLA attention, shared experts, norms, and routers (`299` tensors), tagged `stratamoe.spine_only = true`.
2. **`DeepSeek-V2-Lite-Chat.Q4_K_M.v2.stmoe`** (`8.873 GiB` / `9.527 GB`) — All `26 × 64` routed experts (`78` tensors: `52 × MSB-Q4_K`, `14 × Q5_0`, `12 × Q8_0`) pre-packed into a 4 KiB-aligned StrataMoE v3 container.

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
./stratamoe pull Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE --dir .\models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf \
  --preset adaptive --ctx 16384 --reserve 900

# Interactive terminal chat (certified lossless bitaudit or 100% exact)
./stratamoe run ./models/DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf \
  --preset bitaudit --ctx 16384 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf --preset adaptive --ctx 16384
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf` | `837,055,264 B` (`0.780 GiB`) | `15cbd77f12870f111c426a439a362c8cd99f6dfbc4726edb83ee8cd438fe0055` |
| `DeepSeek-V2-Lite-Chat.Q4_K_M.v2.stmoe` | `9,527,377,920 B` (`8.873 GiB`) | `3aaf94bac656932d9303245ff1b2cf2d3151a964f6ddbccf43f9b1e23d3ced5a` |

## License & Attribution

- Model weights: **DeepSeek Model License** (original model by DeepSeek-AI: [`deepseek-ai/DeepSeek-V2-Lite-Chat`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat); GGUF conversion by [`mradermacher/DeepSeek-V2-Lite-Chat-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF)).
- StrataMoE container repacking & runtime: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
