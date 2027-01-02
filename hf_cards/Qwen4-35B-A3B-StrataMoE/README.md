---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - qwen4
  - qwen4exp
  - ple
  - engram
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

# Qwen4-35B-A3B · StrataMoE v4 Zero-Duplication Bundle (NVMe PLE Offload + 3-Plane Experts)

Run **Alibaba's flagship `Qwen4-35B-A3B` (`55.52B` total parameters including its `160M`-row Per-Layer Embedding table / `3B` active, Apache-2.0)** locally at **`2.84–3.75 tok/s` decode (`15.31 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — with pre-built bundles for **Windows 10/11 (Vulkan GPU, AVX2, & Celeron/Pentium compat)**, **macOS Apple Silicon (embedded Metal + NEON)**, and **Linux (Vulkan GPU, `x86_64`, & `ARM64`)**, **0 MiB OS page-cache bloat**, **0 MiB swap growth**, **0.00% disk duplication**, and **100% bit-exact lossless `Q4_K` + `IQ4_NL` reconstruction**.

This repository ships the **zero-duplication StrataMoE v4 bundle** (`.spine.gguf` + `.v2.stmoe` in a single `< 50 GB` file): **`32.90 GB` total** — matching the upstream 3-shard `Q4_K_M` GGUF with **zero local repacking wait**.

- **Pre-built releases (`v0.5.0`, no compiler needed — incl. Vulkan GPU & Metal):** [github.com/asystemoffields/stratamoe/releases/tag/v0.5.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
- **Runtime & source code (StrataMoE v4):** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-Q4_K_M-0000{1..3}-of-00003.gguf`, Apache-2.0) from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)

---

## Why choose this model?

`Qwen4-35B-A3B` is Alibaba's next-generation hybrid MoE architecture — pairing a `35B` sparse expert backbone with a massive `160M`-row Per-Layer Embedding (PLE / Engram) lookup table (`55.52B` total parameters, `3.0B` active per token):

- **Boots cleanly on 8 GB RAM where stock MoE offloaders OOM:** Because its `10.73 GiB` PLE lookup table sits outside the routed experts, stock runtimes and conventional MoE offloaders demand `13.75 GiB` just to load the non-expert Spine — crashing 8 GB machines instantly. StrataMoE v4 offloads both routed experts *and* the PLE table to NVMe (`0.35 ms/tok` lookup overhead), bringing stock Alibaba Qwen4 to everyday 8 GB machines.
- **Zero-wait single-pull bundle:** Upstream `Qwen4-35B-A3B` ships as a 3-shard split GGUF; this bundle merges and pre-packs everything into one `.spine.gguf` + `.v2.stmoe` pair at identical 1× disk size.
- **Full tool & API support:** Serves a built-in Web Chat UI, OpenAI `/v1/chat/completions`, and Anthropic `/v1/messages` (`--agent`) out of the box with native `<think>` reasoning.
- **Scales cleanly on 16 GB+ laptops & 4–8 GB VRAM desktops:** On an 8 GB laptop, use `--ctx 2048` to `--ctx 4096` to leave headroom alongside the `3.03 GiB` Spine. On **16 GB+ RAM**, **Apple Silicon Macs**, or **4–8 GB VRAM GPU-hybrid desktops** (`--ngl auto` puts the `3.03 GiB` Spine + KV into VRAM), `--cache auto` expands expert caching dramatically and unlocks large context windows.

> **Comparing the collection:** Want a Qwen4 coding-agent fine-tune with higher-bit `UD-Q4_K_XL` weights and built-in `MTP-3` acceleration (`+24.3%` faster coding)? Try [Kvark-Sparkle-2.2-35B-A3B](https://huggingface.co/Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE). Want `2×` higher speed and `32K–128K` context on 8 GB RAM? Try [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE).

---

## How StrataMoE v4 runs `Qwen4-35B-A3B` in 8 GB RAM

Unlike Qwen3 MoEs (whose Resident Spine is `~1.5 GiB`), **`Qwen4-35B-A3B`** introduces **`per_layer_token_embd.weight`** (`160,003,584 rows × 128 elements`, `10.73 GiB` in `IQ4_NL`). On stock runtimes, that single lookup table bloats the "non-expert" Spine to **`13.75 GiB`**, making 8 GB laptops OOM immediately at model load.

**StrataMoE v4** offloads **both** routed experts **and** `per_layer_token_embd.weight` out of RAM into 4 KiB-aligned zones inside `.v2.stmoe` using direct OS-bypass storage I/O (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS):

1. **Resident Spine slashed `13.75 GiB → 3.03 GiB`:** Only attention/recurrent layers, norms, routers, shared experts, and token embeddings live in RAM (`761` tensors) — or in VRAM in GPU-hybrid mode.
2. **Zone 3 NVMe PLE/Engram Offload (`GGML_OP_GET_ROWS`):** All `10.73 GiB` of `per_layer_token_embd.weight` stays on NVMe and streams through a **bounded `64 MiB` 4-way set-associative direct 4 KiB page cache** (with exact 2-page boundary straddle reconstruction). Across 8,322 page lookups in `llama-bench`, total PLE NVMe wait is just **`103.5 ms` (`~0.35 ms/tok` during real decode = ~0.1% of step time)** — eliminating `10.73 GiB` of RAM at virtually zero latency cost.
3. **100% Native 3-Plane Lossless Experts (`120 / 120` tensors):** Every routed expert tensor across all 40 MoE layers (`256` experts/layer, `top-8`, `16.88 GiB`) slices losslessly into progressive `MSB-Q4_K` bitplanes (`Base 2.5 bpw | P1 +1.0 bpw | P0 +1.0 bpw`).

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit | NVMe / tok | PLE I/O (8,322 lookups) | GovShrinks | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`15.31 ± 0.79 t/s`** | **`3.75 ± 0.05 t/s`** | `2.66b` | `38.4%` | `208.3 MiB` | `104.0 ms` total | **`0`** | **`0 MiB`** |
| **`bitaudit`** *(hybrid-safe adaptive fallback)* | **`15.25 ± 0.75 t/s`** | **`3.63 ± 0.03 t/s`** | `2.63b` | `35.1%` | `219.7 MiB` | `103.5 ms` total | **`0`** | **`0 MiB`** |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`14.85 ± 0.88 t/s`** | **`2.84 ± 0.03 t/s`** | `4.00b` | `26.7%` | `393.6 MiB` | `103.5 ms` total | **`0`** | **`0 MiB`** |

### 2. Real Interactive Generation (`llama-cli`, `--ctx 2048 --temp 0 --seed 1`)

- **Coding prompt (`adaptive`, 128 toks):** **`5.8 t/s` prefill | `3.3 t/s` decode** — coherent `<think>` reasoning + clean Python binary tree code; PLE I/O **`47.2 ms` across 135 tokens (`0.35 ms/tok`)**, `13.0%` PLE page hit rate, `GovShrinks=0`, **`0 MiB` swap growth**.
- **Factual prompt (`exact`, 100% lossless):** **`5.6 t/s` prefill | `2.6 t/s` decode** — coherent `<think>` + exact answer; PLE I/O **`45.9 ms` across 71 tokens**, `GovShrinks=0`, **`0 MiB` swap growth**.

> **RAM tip for 8 GB laptops:** Because the Resident Spine is `3.03 GiB`, close heavy browser tabs before launching or use `--ctx 2048` / `--ctx 4096` with `--reserve 900` so the hot expert cache and `64 MiB` PLE cache have comfortable headroom. On 16 GB+ laptops or 4–8 GB VRAM desktops (`--ngl auto`), StrataMoE automatically expands the hot expert cache (`--cache auto`) and scales even faster.

---

## Which files?

Both files belong in the **same directory** (zero duplication — `32.90 GB` total, matching the upstream 3-shard `Q4_K_M` GGUF):

1. **`Qwen4-35B-A3B-Q4_K_M.spine.gguf`** (`3.034 GiB` / `3.258 GB`) — Merged GGUF v3 header, tokenizer, embeddings, hybrid recurrent/attention layers, norms, routers, and shared experts (`761` tensors), tagged `stratamoe.spine_only = true`.
2. **`Qwen4-35B-A3B-Q4_K_M.v2.stmoe`** (`27.604 GiB` / `29.640 GB`) — All `40 × 256` routed experts (`120 × MSB-Q4_K`, `16.88 GiB`) in Zone 1 + verbatim 4 KiB-aligned `per_layer_token_embd.weight` (`160,003,584 × 128` `IQ4_NL`, `10.73 GiB`) in Zone 3.

> **Requires StrataMoE v4 PLE engine (`v0.5.0` recommended):** Because both routed experts and `per_layer_token_embd.weight` live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE `v0.5.0`+** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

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
./stratamoe pull Asystemoffields/Qwen4-35B-A3B-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/Qwen4-35B-A3B-StrataMoE --dir .\models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/Qwen4-35B-A3B-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 4096 --reserve 900

# Interactive terminal chat (100% lossless exact mode, or add --spec ngram for faster code edits)
./stratamoe run ./models/Qwen4-35B-A3B-Q4_K_M.spine.gguf \
  --preset exact --ctx 4096 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\Qwen4-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --ctx 4096
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-Q4_K_M.spine.gguf` | `3,258,186,880 B` (`3.034 GiB`) | `400db7c45dc386aa7e83ce84bc738b79cf8a7487b830bb4a32a0b7db05877c13` |
| `Qwen4-35B-A3B-Q4_K_M.v2.stmoe` | `29,639,688,192 B` (`27.604 GiB`) | `f491071240031cc68cd97c632c85380bea4f7ac2b932937c2905f30a6f90e007` |

## License & Attribution

- Model weights: **Apache-2.0** (original model by Alibaba Qwen team: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); GGUF conversion by [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)).
- StrataMoE v4 container repacking & runtime: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
