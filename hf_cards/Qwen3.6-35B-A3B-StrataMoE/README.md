---
license: apache-2.0
base_model:
  - Qwen/Qwen3.6-35B-A3B
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - qwen3
  - qwen3.6
  - qwen35moe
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

# Qwen3.6-35B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Alibaba's `Qwen3.6-35B-A3B` (`34.66B` total / `3B` active, 262K context, Apache-2.0)** locally at **`5.97–8.51 tok/s` decode (`18.94 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — across **Windows 10/11 (AVX2 & Celeron/Pentium no-AVX2 compat)**, **macOS Apple Silicon (Metal + NEON)**, and **Linux (`x86_64` / `ARM64`)**, with **`2.64 GiB` RAM still free for your OS**, **0 MiB page-cache bloat**, **0% disk duplication**, and **100% lossless `Q4_K`/`Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE bundle** (`.spine.gguf` + `.v2.stmoe`): **`21.17 GB` total** — identical in size to the upstream `Q4_K_M` GGUF, ready to run with **zero local repacking wait**.

- **Pre-built releases (`v0.4.0`, no compiler needed):** [github.com/asystemoffields/stratamoe/releases/tag/v0.4.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.4.0)
- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`lmstudio-community/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF) (`Qwen3.6-35B-A3B-Q4_K_M.gguf`, Apache-2.0) from [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

---

## Why choose this model?

If you want one strong, fast, private daily-driver model for **coding, agentic tool use, technical analysis, and general work** on standard hardware, start here:

- **35B knowledge at 3B compute cost:** `Qwen3.6-35B-A3B` packs `34.7B` parameters across 40 MoE layers (`256` experts/layer) while activating only `3.0B` per token. You get substantially stronger coding accuracy, instruction following, and multi-step reasoning than 3B–8B dense models that normally fit in 8 GB RAM — with zero cloud API fees and zero data leaving the machine.
- **Fastest 30B+ MoE in the StrataMoE collection:** Compact `0.945 MiB` expert Base planes let StrataMoE pin `1,761` hot experts in RAM on an 8 GB laptop (`82.6%` Base hit rate), cutting cold NVMe traffic to **`71.4 MiB/tok`** (`8.51 t/s` `adaptive`, `5.97 t/s` 100% lossless `exact`).
- **Built for real coding agents & long context:** Pairs directly with StrataMoE's **`--agent`** server (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` for **Claude Code**) and built-in **`stratamoe code`** terminal agent. Its hybrid DeltaNet + sparse 2-head attention layout keeps KV cache lean — comfortable at **`16K–32K` (`q8_0`)** or **`64K–128K` (`q4_0` KV)** on 8 GB RAM, and native **262K** on 16 GB+ hosts. Add `--spec ngram` (`0 MiB` extra RAM) for **`+28.3%`** faster code editing (`6.0 → 7.7 t/s`).
- **Scales effortlessly up your hardware:** On a **16 GB+ laptop** or **8–16 GB Apple Silicon Mac**, the hot-expert cache expands automatically for `12–20+ t/s`. On a **4–8 GB VRAM desktop** (CUDA/Vulkan/ROCm), the `1.55 GiB` Spine + KV cache offload directly to VRAM (`--ngl auto`) while system RAM holds nearly the entire active expert working set.
- **Permissive Apache-2.0 license:** Safe for commercial, internal small-business, and offline workstation use.

> **Comparing the collection:** Need a smaller `14.5 GB` download or native `bitaudit` rollback? Try [Gemma 4 26B](https://huggingface.co/Asystemoffields/gemma-4-26B-A4B-it-StrataMoE). Want heavyweight 80B coding depth? Try [Qwen3-Coder-Next 80B](https://huggingface.co/Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE). Want next-gen Qwen4 with built-in `MTP-3`? Try [Kvark-Sparkle-2.2-35B](https://huggingface.co/Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE).

---

## How StrataMoE runs it without freezing your machine

Standard `mmap` loads a `21.2 GB` GGUF through the OS page cache, evicting desktop apps into swap and grinding an 8 GB laptop to a halt. StrataMoE separates the model cleanly:

- **Ultra-lean Resident Spine (`1.55 GiB`):** All `613` non-expert tensors (embeddings, hybrid DeltaNet/attention, shared experts, routers, `lm_head`) stay in RAM (or VRAM in GPU-hybrid mode), leaving **`~2.1 GiB`** for the hot-expert `BitplaneCache` and **`2.64 GiB` free for the OS** (`GovShrinks=0`, `0 MiB` swap growth).
- **100% Native 3-Plane Lossless Coverage (`120 / 120` expert tensors):** `100 × MSB-Q4_K` (`2.5 / 3.5 / 4.5 bpw`) + `20 × MSB-Q6_K` (`2.56 / 4.56 / 6.56 bpw`) — zero skipped experts, zero storage overhead, powered by SIMD bitplane microkernels (`18.5 ms/tok` pure MoE compute across all 40 layers on Zen 3 AVX2).
- **Direct OS-bypass storage I/O + Elastic Memory Governor:** Streams cold bitplanes directly from NVMe (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS) overlapped behind the parallel Shared-Expert GEMV. If you open heavy browser tabs or compilers, the Elastic Governor immediately releases cache pages back to the OS.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`18.94 ± 0.80 t/s`** | **`8.51 ± 0.09 t/s`** | `2.98b` | **`82.6%`** *(17.2% cached)* | **`71.4 MiB`** (`-57%`) | **`0`** | `2,706 MiB` |
| **`bitaudit`** *(hybrid-safe adaptive fallback)* | **`18.94 ± 0.66 t/s`** | **`8.37 ± 0.15 t/s`** | `2.96b` | **`82.0%`** *(16.7% cached)* | **`74.0 MiB`** | **`0`** | `2,724 MiB` |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`18.61 ± 1.05 t/s`** | **`5.97 ± 0.10 t/s`** | `4.00b` | **`74.6%`** *(11.3% cached)* | `167.6 MiB` | **`0`** | `2,764 MiB` |

**Per-token latency breakdown (`adaptive` `tg64`, `118.9 ms/tok` = `8.51 t/s`):**
- Resident Spine (`1.55 GiB` hybrid recurrent/attention + shared expert + `lm_head`): `69.3 ms`
- Routed MoE AVX2 Bitplane Compute (all 8/8 experts/layer × 40 layers): **`18.5 ms`**
- Exposed NVMe `io_uring READV` Wait (`71.4 MiB/tok`, overlapped w/ Shared Expert): **`31.0 ms`**

---

## Which files?

Both files belong in the **same directory** (zero duplication — `21.17 GB` total, matching the upstream `Q4_K_M` GGUF):

1. **`Qwen3.6-35B-A3B-Q4_K_M.spine.gguf`** (`1.549 GiB` / `1.663 GB`) — Complete GGUF v3 header, tokenizer, embeddings, hybrid attention/recurrent layers, shared experts, norms, and routers (`613` tensors), tagged `stratamoe.spine_only = true`.
2. **`Qwen3.6-35B-A3B-Q4_K_M.v2.stmoe`** (`18.164 GiB` / `19.504 GB`) — All `40 × 256` routed experts (`120` tensors: `100 × MSB-Q4_K`, `20 × MSB-Q6_K`) pre-packed into 4 KiB-aligned lossless 3-plane bitplanes.

> **Note:** Because routed experts live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Supported systems & quick start

### 1. Get StrataMoE (Pre-built zero-compiler downloads, or build from source)

Download the matching `10–13 MiB` bundle from **[GitHub Release `v0.4.0`](https://github.com/asystemoffields/stratamoe/releases/tag/v0.4.0)** (only Python 3 needed for the CLI wrapper):

- **Windows 10/11 (x64):** `stratamoe-windows-x64-avx2.zip` *(or `stratamoe-windows-x64-compat.zip` for Celeron/Pentium/older x64 CPUs without AVX2)*
- **macOS Apple Silicon (`M1`–`M4`):** `stratamoe-macos-arm64-metal.tar.gz` *(Apple Metal GPU Spine + NEON experts enabled out of the box)*
- **Linux (`x86_64` / `ARM64`):** `stratamoe-linux-x64-avx2.tar.gz` / `stratamoe-linux-arm64.tar.gz`
- **4–8 GB VRAM GPU Hybrid (NVIDIA/AMD/Intel on Linux or Windows):** Clone the repo and run `./install.sh --cuda` (`--vulkan` / `--rocm`) or `.\install.ps1 -Cuda` (`-Vulkan`). Spine + KV offload automatically to VRAM with `--ngl auto`.

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
# macOS / Linux (inside the extracted release folder, or after ./install.sh)
./stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir .\models
```

### 3. Run, serve, or launch a local coding agent (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf \
  --preset adaptive --agent --ctx 32768 --reserve 900

# Built-in terminal coding agent (StrataCode — CLAUDE.md, 6 repo tools, diffs, /undo, /compact)
./stratamoe code --workspace /path/to/your/repo

# Or point official Claude Code directly at localhost:
#   ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=stratamoe claude --model qwen3.6-35b

# Long-context server (64K–128K cleanly on 8 GB RAM / 4 GB VRAM with q4_0 KV + auto Flash Attention)
./stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 131072 --kv-type q4_0 --reserve 900

# Interactive terminal chat (100% bit-exact lossless mode at ~6.0 t/s, or add --spec ngram for +28% code edits!)
./stratamoe run ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf \
  --preset exact --spec ngram --ctx 16384 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --agent --ctx 32768
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `Qwen3.6-35B-A3B-Q4_K_M.spine.gguf` | `1,663,244,160 B` (`1.549 GiB`) | `a1b2a624efefd3c3f2761e9a1f623cfb8c63c43b6660377159a558d4f2c3870d` |
| `Qwen3.6-35B-A3B-Q4_K_M.v2.stmoe` | `19,503,550,464 B` (`18.164 GiB`) | `bbddd6d9ee2a49663b813bd8cf8e35c635a7ef7c1e5f0e52a2809dd2457a23c5` |

## License & Attribution

- Model weights: **Apache-2.0** (original model by Alibaba Qwen team: [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B); GGUF conversion by [`lmstudio-community/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF)).
- StrataMoE container repacking & runtime: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
