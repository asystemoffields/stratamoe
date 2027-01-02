---
license: apache-2.0
base_model:
  - Egzakta/Kvark-Sparkle-2.2-35B-A3B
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
  - kvark
  - mtp
  - ple
  - engram
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
  - coding-agents
  - windows
  - macos
  - apple-silicon
  - local-llm
language:
  - en
  - sr
  - hr
  - bs
  - bg
  - mk
  - sl
---

# Kvark-Sparkle-2.2-35B-A3B · StrataMoE v4 Zero-Duplication Bundle (100% 3-Plane `Q4_K`/`Q5_K`/`Q6_K` + NVMe PLE + Built-in `MTP-3`)

Run **Egzakta AI Lab's `Kvark-Sparkle-2.2-35B-A3B` (`56.38B` total parameters including its `160M`-row Per-Layer Embedding table / `3B` active, `1M` native context, coding-agent fine-tune of `Qwen4-35B-A3B` with built-in `MTP-3`, Apache-2.0)** locally at **`4.6–4.70 tok/s` decode (`15.04 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — with pre-built bundles for **Windows 10/11 (Vulkan GPU, AVX2, & Celeron/Pentium compat)**, **macOS Apple Silicon (embedded Metal + NEON)**, and **Linux (Vulkan GPU, `x86_64`, & `ARM64`)**, **0 MiB OS page-cache bloat**, **0 MiB swap growth**, **0.00% disk duplication**, and **100% bit-exact lossless `Q4_K` + `Q5_K` + `Q6_K` + `IQ4_NL` reconstruction**.

This repository ships the **zero-duplication StrataMoE v4 bundle** (`.spine.gguf` + `.v2.stmoe` in a single `< 50 GB` file): **`36.62 GB` total** — matching the upstream `UD-Q4_K_XL` GGUF byte-for-byte with **zero local repacking wait**.

- **Pre-built releases (`v0.5.0`, no compiler needed — incl. Vulkan GPU & Metal):** [github.com/asystemoffields/stratamoe/releases/tag/v0.5.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
- **Runtime & source code (StrataMoE v4):** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF) (`Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.gguf`, Apache-2.0) from [`Egzakta/Kvark-Sparkle-2.2-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B) (fine-tune of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B))

---

## Why choose this model?

`Kvark-Sparkle-2.2-35B-A3B` combines **Qwen4's next-generation 56B PLE architecture** with **higher-precision Unsloth Dynamic `UD-Q4_K_XL` weights**, **coding-agent tuning**, and a **built-in `MTP-3` speculative head**:

- **Zero-RAM built-in `MTP-3` acceleration (`--spec mtp`):** Unlike external draft models that eat precious RAM, `Kvark-Sparkle-2.2` ships its own `38.4 MiB` `MTP-3` head. Paired with StrataMoE's O(1) DeltaNet rollback and live `MissStop` confidence gating, real coding decode jumps **`+24.3%` (`3.7 → 4.6 t/s`)** while cutting NVMe reads **`-24.2%`** (`2.86` tokens verified per step).
- **Higher-precision `UD-Q4_K_XL` (`Q5_K`/`Q6_K` experts + `Q8_0` Spine):** Preserves sharper coding and tool-call precision than standard `Q4_K_M`, with 100% lossless progressive 3-plane bitplane support across all `Q4_K`, `Q5_K`, and `Q6_K` expert tensors.
- **1M native context, strong multilingual + optional vision:** Tuned for agentic coding workflows (works directly with `stratamoe serve --agent` / `stratamoe code` / Claude Code), strong across English and South Slavic languages (`sr`, `hr`, `bs`, `bg`, `mk`, `sl`), and supports vision inputs by pairing with upstream `mmproj-Kvark-Sparkle-2.2-35B-A3B-BF16.gguf` (`--mmproj`).
- **Runs on 8 GB RAM, shines on 16 GB+ RAM & 4–8 GB VRAM:** Because its high-precision `Q8_0` Resident Spine is `2.94 GiB`, use `--ctx 4096 --reserve 900` on 8 GB laptops. On a **16 GB+ laptop**, **Apple Silicon Mac**, or **4–8 GB VRAM GPU hybrid** (`--ngl auto` puts the `2.94 GiB` Spine + KV into VRAM), you unlock much larger context windows and faster expert caching automatically.

> **Comparing the collection:** Want stock Alibaba Qwen4 behavior? Try [Qwen4-35B-A3B](https://huggingface.co/Asystemoffields/Qwen4-35B-A3B-StrataMoE). Need `32K–128K` context and `8.75 t/s` speed specifically on 8 GB RAM? Try [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE).

---

## How StrataMoE v4 runs a `56.4B` `UD-Q4_K_XL` Qwen4 model + `MTP-3` in 8 GB RAM

Standard runtimes OOM immediately on 8 GB machines because Qwen4's `10.73 GiB` Per-Layer Embedding table bloats the non-expert Spine to `13.67 GiB`. StrataMoE v4 solves all three bottlenecks cleanly:

1. **Resident Spine slashed `13.67 GiB → 2.94 GiB` (`930` tensors):** Keeps attention, Gated DeltaNet, routers, shared experts, `Q8_0` `lm_head`/embeddings, and the **`38.4 MiB` built-in `MTP-3` head (`blk.40`)** in RAM (or VRAM in GPU-hybrid mode).
2. **Zone 3 NVMe PLE/Engram Offload (`GGML_OP_GET_ROWS`):** All **`10.73 GiB`** of `per_layer_token_embd.weight` (`160,003,584 rows × 128`, `IQ4_NL`) stays on NVMe and streams through a **bounded `64 MiB` direct 4 KiB page cache** (`45.4 ms` total across 4,005 lookups during real generation = **`0.28 ms/tok`**, `0 MiB` OS page-cache bloat).
3. **100% Native 3-Plane Lossless Experts (`123 / 123` tensors across all 41 MoE layers, incl. `blk.40` MTP):** Every routed expert tensor — **`48 × MSB-Q4_K`**, **`51 × MSB-Q5_K`**, and **`24 × MSB-Q6_K`** (`20.44 GiB`, `256` experts/layer, `top-8`) — slices losslessly into progressive `Base (0.945 MiB/exp)` + `P1` + `P0` bitplanes with **0% disk duplication**.
4. **Zero-RAM Built-in `MTP-3` + `MissStop` (`--spec mtp`):** Uses the bundled `MTP-3` head with O(1) DeltaNet `rs_replay` rollback and live miss-rate confidence gating (`MissStop`) for **`+24.3%` real coding decode speedup (`3.7 → 4.6 t/s`)** and **`-24.2%` NVMe traffic** with **`0 MiB` extra draft weights**.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit | NVMe / tok | PLE I/O (8,322 lookups) | GovShrinks | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`15.04 ± 1.01 t/s`** | **`4.70 ± 0.10 t/s`** | `2.65b` | `64.9%` | `142.1 MiB` | `166.2 ms` total | **`0`** | **`0 MiB`** |
| **`exact`** *(100% bit-exact lossless 4/5/6b)* | **`15.00 ± 0.96 t/s`** | **`2.82 ± 0.10 t/s`** | `4.00b` | `53.9%` | `387.4 MiB` | `169.2 ms` total | **`0`** | **`0 MiB`** |

### 2. Real Coding Generation (`llama-cli`, `--ctx 4096 --temp 0 --reasoning-budget 0`)

| Configuration | Prompt | Decode | Speedup | NVMe / tok | Steps (160 toks) | PLE I/O | `GovShrinks` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`adaptive` baseline** (`M=1`) | `6.4 t/s` | `3.7 t/s` | `1.00×` | `219.6 MiB` | `162` | `62.4 ms` | `2` |
| **`adaptive` + Built-in `MTP-3` (`--spec mtp`, `MissStop ON`)** | `6.2 t/s` | **`4.6 t/s`** | **`+24.3%`** | **`166.5 MiB`** (`-24.2%`) | `56` (**`2.86` tok/step**) | **`45.4 ms`** (`0.28 ms/tok`) | **`0`** |
| **`bitaudit` + Built-in `MTP-3` (`--spec mtp`)** | `5.7 t/s` | **`4.1 t/s`** | `+10.8%` | `184.8 MiB` | `56` | `79.2 ms` | `2` |
| **`exact` baseline → + Built-in `MTP-3`** *(100% lossless)* | `6.1 → 5.6 t/s` | **`2.7 → 3.1 t/s`** | **`+14.8%`** | `418.7 → 338.4 MiB` | `130 → 43` (`2.98` tok/step) | `65.7 ms` | `9 → 6` |

> **RAM tip for 8 GB laptops:** Because the high-precision `Q8_0` Resident Spine is `2.94 GiB`, close heavy browser tabs before launching or use `--ctx 4096 --reserve 900`. On 16 GB+ laptops or 4–8 GB VRAM desktops (`--ngl auto`), StrataMoE automatically expands `BitplaneCache` and supports larger contexts seamlessly.

---

## Which files?

Both files belong in the **same directory** (zero duplication — `36.62 GB` total):

1. **`Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf`** (`2.935 GiB` / `3.152 GB`) — GGUF v3 header, tokenizer, `Q8_0` embeddings/attention/DeltaNet/routers/shared experts/`lm_head`, and bundled `MTP-3` head (`930` tensors), tagged `stratamoe.spine_only = true`.
2. **`Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.v2.stmoe`** (`31.167 GiB` / `33.465 GB`) — All `41 × 256` routed experts (`48 × MSB-Q4_K`, `51 × MSB-Q5_K`, `24 × MSB-Q6_K`, `20.44 GiB`) in Zone 1 + verbatim 4 KiB-aligned `per_layer_token_embd.weight` (`160,003,584 × 128` `IQ4_NL`, `10.73 GiB`) in Zone 3.

> **Requires StrataMoE v4 engine (`v0.5.0` recommended — `MSB-Q5_K` & PLE offload):** Because routed experts (including `MSB-Q5_K`) and `per_layer_token_embd.weight` live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE `v0.5.0`+**. For vision inputs, download `mmproj-Kvark-Sparkle-2.2-35B-A3B-BF16.gguf` from the upstream GGUF repo and pass `--mmproj`.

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
./stratamoe pull Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE --dir .\models
```

### 3. Run or serve locally with built-in `MTP-3` (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080 (built-in MTP-3 + MissStop!)
./stratamoe serve ./models/Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf \
  --preset adaptive --spec mtp --agent --ctx 4096 --reserve 900

# Launch StrataCode (built-in terminal coding agent) against the running server:
./stratamoe code --workspace /path/to/your/repo

# Interactive terminal chat (100% lossless exact mode + built-in MTP-3)
./stratamoe run ./models/Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf \
  --preset exact --spec mtp --ctx 4096 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf --preset adaptive --spec mtp --ctx 4096
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.spine.gguf` | `3,151,962,688 B` (`2.935 GiB`) | `c5e11ee1abb88bca67c21aad03a9e30d62918681edb26d467e7d78510a4c6b38` |
| `Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.v2.stmoe` | `33,464,897,536 B` (`31.167 GiB`) | `64c14a9b559d8b2241e4c0cc905f616757de3ee687b5e474ef550dcc331df620` |

## License & Attribution

- Model weights: **Apache-2.0** (fine-tune & GGUF by **Egzakta AI Lab**: [`Egzakta/Kvark-Sparkle-2.2-35B-A3B`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B) / [`Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF); base model by Alibaba Qwen team: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- StrataMoE runtime & `.v2.stmoe` container format: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
