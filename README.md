# StrataMoE

**Run 16B–80B+ Sparse Mixture-of-Experts LLMs (including PLE/Engram architectures like `Qwen4-35B-A3B` & `DeepSeek-V4.1`) painlessly on 8 GB consumer laptops — up to `8.51 tok/s` (35B!), `7.66 tok/s` (26B), `4.40 tok/s` (80B!), and `3.75 tok/s` (55.5B `Qwen4` w/ 10.7 GiB PLE!) with 0% disk duplication, 0 skipped experts, and zero OS page-cache bloat.**

StrataMoE v4 is a drop-in **`CPU_STRATAMOE` `ggml-cpu` backend** for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) paired with a zero-dependency CLI (`stratamoe`). It replaces kernel `mmap` page-fault thrashing with a bitplane-progressive, storage-native tiered engine built for commodity NVMe SSDs and 8 GiB laptops:

### Pre-Packed Zero-Duplication Bundles on Hugging Face ([`StrataMoE` Collection](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca))

Every bundle below was packed, booted, and live-benchmarked on an **8 GB RAM laptop with zero dGPU** (`GovShrinks=0`, `0 MiB` swap growth, 1× disk size, 0s pack wait):

| Model | Params (Active) | License | Bundle Size (`.spine.gguf` + `.v2.stmoe`) | Live 8 GB Laptop Speed (`pp128` / `tg64`) | One-Command Pull |
|---|---:|---|---:|---|---|
| **Kvark-Sparkle-2.2-35B-A3B** *(v4 PLE + `MTP-3`!)* | **`56.4B / 3.0B`** | `Apache-2.0` | **`36.62 GB`** (`2.94` + `31.17 GiB`, `Q4_K`/`Q5_K`/`Q6_K` 3-plane + `10.73 GiB` PLE) | **`15.04` / `4.70 t/s`** (**`4.6 t/s` coding w/ `--spec mtp` (+24.3%)**, `0.28 ms/tok` PLE!) | `stratamoe pull Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE` |
| **Qwen4-35B-A3B** *(v4 NVMe PLE!)* | **`55.5B / 3.0B`** | `Apache-2.0` | **`32.90 GB`** (`3.03` + `27.60 GiB`, `10.73 GiB` PLE offloaded!) | **`15.31` / `3.75 t/s`** (`2.84` exact, **`0.35 ms/tok`** PLE!) | `stratamoe pull Asystemoffields/Qwen4-35B-A3B-StrataMoE` |
| **Qwen3.6-35B-A3B** | **`34.7B / 3.0B`** | `Apache-2.0` | **`21.17 GB`** (`1.55` + `18.16 GiB`, 100% 3-plane) | **`18.94` / `8.51 t/s`** (**`5.97` exact!** `82.6%` hit!) | `stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE` |
| **Qwen3-Coder-Next 80B-A3B** | **`79.7B / 3.0B`** | `Apache-2.0` | **`48.53 GB`** (`1.60` + `43.59 GiB`, 100% 3-plane) | **`8.96` / `4.40 t/s`** (`2.96` exact) | `stratamoe pull Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE` |
| **Gemma 4 26B-A4B-it** | `25.2B / 3.8B` | `Apache-2.0` | **`14.46 GB`** (`1.48` + `11.98 GiB`, `CLIQ0001`) | **`17.73` / `7.66 t/s`** (`6.05` exact) | `stratamoe pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE` |
| **GLM-4.7-Flash 30B-A3B** | `29.9B / 3.0B` | `MIT` | **`18.31 GB`** (`1.44` + `15.62 GiB`, 100% 3-plane) | **`11.84` / `3.30 t/s`** (`2.74` exact) | `stratamoe pull Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE` |
| **DeepSeek-Coder-V2-Lite-Instruct** | `15.7B / 2.4B` | `DeepSeek` | **`10.36 GB`** (`0.78` + `8.87 GiB`, MLA) | **`17.37` / `5.97 t/s`** (`4.76` exact, `bitaudit` 95.7%) | `stratamoe pull Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE` |
| **DeepSeek-V2-Lite-Chat** | `15.7B / 2.4B` | `DeepSeek` | **`10.36 GB`** (`0.78` + `8.87 GiB`, MLA) | **`18.50` / `5.28 t/s`** (`4.10` exact) | `stratamoe pull Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE` |

- **NEW in StrataMoE v4 — NVMe PLE / Engram Table Offloading (`GGML_OP_GET_ROWS`, Zone 3):** Automatically detects giant `per_layer_token_embd.weight` lookup tables (default `>= 256 MiB`, `--ple-min-mb`), streams them verbatim into 4 KiB-aligned Zone 3 of `.v2.stmoe`, strips them from `.spine.gguf`, and executes `GGML_OP_GET_ROWS` through a **bounded `64 MiB` 4-way set-associative `O_DIRECT` + `io_uring` 4 KiB page cache** (`--ple-cache-mb`, straddle-safe across 4 KiB page boundaries, supports all GGML quant types including `IQ4_NL`, `F8_E4M3`, `Q4_0`, `BF16`, `Q8_0`):
  - **`Qwen4-35B-A3B` (`55.52B`):** Slashes Resident Spine **`13.75 GiB → 3.03 GiB`** (`10.73 GiB` `IQ4_NL` PLE offloaded to NVMe, **`103.5 ms` across 8,322 lookups** = `0.35 ms/tok` on real decode, `0 MiB` OS bloat, `0 MiB` swap growth — runs live on 8 GB RAM!).
  - **`DeepSeek-V4.1-Flash` (`1T`-class):** Slashes Resident Spine **`203.09 GiB → 8.22 GiB`** (`194.87 GiB` Engram table offloaded to NVMe, unlocking 1T-class DeepSeek-V4.1 on 16 GB+ hosts with fast NVMe!).
- **Universal Multi-GGUF 3-Plane Lossless Bitplane Container (`.stmoe` v2/v3/v4, 0% Disk Duplication):** Slices routed MoE experts into `4 KiB`-aligned progressive bitplanes directly from standard GGUFs (including **mixed per-layer/per-role quants**, **dense leading/alternating layers**, and **multi-shard split GGUFs `*-00001-of-0000N.gguf`**, including 0-tensor metadata shards):
  - **`Q4_0` (`MSB-Q4_0`, `2.5/3.5/4.5 bpw`):** `9.47 dB` (`b=2`) → `16.78 dB` (`b=3`) → **`∞ dB` lossless (`b=4`)** — Gemma 4 26B QAT (`-35.6%` smaller than v1: `19.99 GB → 12.87 GB`, packed in `29.4 s`).
  - **`Q4_K` (`MSB-Q4_K`, `2.5/3.5/4.5 bpw`):** **`10.48 dB`** (`b=2`) → **`17.49 dB`** (`b=3`) → **`∞ dB` lossless (`b=4`)** — Qwen3-30B-A3B, Qwen3-Next-80B, OLMoE, Mixtral, DeepSeek, GLM-4 (`Q4_K_S` / `Q4_K_M`).
  - **`Q5_K` (`MSB-Q5_K`, `2.5/3.5/5.5 bpw`):** `80 B Base [b4,b3]` + `32 B P1 [b2]` + `64 B P0 [b1,b0]` = `176 B` (**0% dup**, **`∞ dB` bit-exact 5-bit at `b=4`**) — unlocks 100% 3-plane streaming on Unsloth Dynamic `UD-Q4_K_XL` / `Q5_K_M` models like **`Kvark-Sparkle-2.2-35B-A3B`** (`56.4B / 3B active`, **`15.04` / `4.70 t/s` bench**, **`4.6 t/s` real coding with built-in `MTP-3` + `MissStop` (+24.3%)**, `0 MiB` extra RAM!).
  - **`Q6_K` (`MSB-Q6_K`, `2.56/4.56/6.56 bpw`):** **`10.15 dB`** (`b=2`) → **`22.70 dB`** (`b=3`, 4-bit) → **`∞ dB` lossless (`b=4`, 6-bit)** — unlocks full 3-plane streaming on mixed `Q4_K_M` / `UD-Q4_K_XL` `down_exps` tensors!
  - **`MXFP4` (`MSB-MXFP4`, `2.25/3.25/4.25 bpw`):** 2-bit → 3-bit E2M0 → **`∞ dB` lossless E2M1** (`err = 0.00e+00`) — OpenAI `gpt-oss-20b` / `gpt-oss-120b`.
  - **All Other 30+ GGML Quant Types (`RAW` Lossless Fallback):** `IQ4_XS`, `IQ4_NL`, `Q3_K`, `Q2_K`, `Q8_0`, `Q5_0`, `F16`, `BF16`, and custom mixed quants stream losslessly via `io_uring` `O_DIRECT` + `BitplaneCache` + Elastic OS Memory Governor (even mixed per-layer alongside 3-plane tensors!).
- **All 40+ MoE Architectures in `llama.cpp` + Universal Shared-Expert DMA Overlap:** Automatically hooks `ffn_moe_argsort` (non-empty compute node) and `ffn_moe_weights*` across fused (`gate_up + down`) and separate (`gate + up + down`) MoE models — Gemma 4, Qwen3-MoE, Qwen3.5/3.6, Qwen3-Next, Qwen4, GPT-OSS, OLMoE, DeepSeek V2/V3/R1, Mixtral, Llama 4, GLM-4 MoE, Granite, MiniMax, and more — and schedules Shared Expert GEMVs concurrently with in-flight `io_uring` expert DMA across `qwen35moe`, `qwen3next`, `qwen4exp`, `deepseek2`, and `glm4-moe`.
- **Hardware-Tuned Sequential AVX2 Bitplane Microkernels:** Template-specialized 1-row sequential `<DEPTH>` AVX2 kernels across all 5 progressive formats (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`) with 3-instruction `vpbroadcastq + vpsrlvq + vpand` 2-bit unpack, 1-cycle `vpmaddwd` scale fusion, branchless hoisted SIMD `Q4_K`/`Q5_K`/`Q6_K` scale & bsum decoding, `src1` `Q8_K`/`Q8_0` quantization reuse across `ROLE_UP → ROLE_GATE`, and fast-path barrier skipping — cutting pure MoE compute by **`-41.6%` on `Qwen3.6-35B-A3B`** (`31.7 → 18.5 ms/tok`, **`7.45 → 8.51 t/s`**) and **`-54.1%` on `OLMoE-1B-7B`** (`30.5 → 14.0 ms/tok`, **`14.14 → 17.53 t/s`**) with zero re-packing of existing `.v2.stmoe` bundles.
- **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor:** Splits RAM into **Pool A (`Base`)** and **Pool B (`P1/P0` suffixes)** with a strict prefix invariant (`P0 ⇒ P1 ⇒ Base`). Holding `Base` planes (`1.77 MiB` vs `3.19 MiB`) increases RAM capacity by **+30% (`~935` experts = `24.3%` of a 26B model in ~1.6 GiB!)**, driving **`74–80%` Base hit rates** and slashing NVMe reads to **`107 MiB/tok` (`18.3 ms/tok` exposed I/O)**. Under OS pressure, the Elastic Governor sheds `P0 → P1 → Base` via `madvise(MADV_DONTNEED)` before touching desktop apps.
- **`BitAudit` Certified Lossless Rollback (`--preset bitaudit`):** Computes adaptive `b=2/3/4` bitplanes first, inspects the output logit margin $z_{(1)} - z_{(2)}$, and transparently rolls back only uncertain low-margin tokens (`2.2–4.9%` on real code) to lossless `b=4` — delivering **100% token-for-token exactness** on coding tasks at `6.5–7.2 t/s`.
- **Co-Activation Clique Disk Ordering (`CLIQ0001`):** Optional routing-trace clique builder (`scripts/build_cliques.py`) reorders experts on disk so co-activated experts sit adjacent, cutting contiguous disk runs/layer by **`-42.2%` (`7.60 → 4.39`)** and tightening LBA span **`2.31×`**.
- **Async `io_uring` `READV` + Zero OS Page-Cache Bloat:** Streams cold bitplane ranges via scatter-gather `IORING_OP_READV` + `O_DIRECT` directly into 4 KiB-aligned user-space slabs, overlapped behind Gemma 4's dense Shared MLP, with `POSIX_FADV_DONTNEED` loader hygiene so Linux page cache stays `<1 GiB` and swap delta stays `0 MiB`.
- **Speculative Decoding (DeltaNet O(1) `rs_replay` + Zero-RAM `--spec ngram` + `MissStop`):** Extends `llama.cpp` bounded recurrent snapshot rollback (`rs_replay`, eliminating 62.8 MiB checkpoint 2× replay!) to `ngram-*` and `draft-simple` across hybrid DeltaNet models (`Qwen3.6-35B`, `Qwen3-Coder-Next`, `Qwen4-35B`) and raises batch-verify decode limits (`n_tokens <= 12`, `MAX_DECODE_UNIQUE=60`). Pass `--spec ngram` (`n=4, m=6`, `0 MiB` extra RAM) for **`+28.3%` (`6.0 → 7.7 t/s` `adaptive`)** and **`+16.7%` (`4.2 → 4.9 t/s` `exact`)** on `Qwen3.6-35B-A3B` code editing, `--spec ngram-strict` (`n=5, m=6`) for mixed workloads, `--spec mtp` for built-in MTP heads, or `--mtp <file>` + live miss-rate **`MissStop`** for external Gemma 4 MTP drafters (`+20.5%` to `+67%` over naive MTP).
- **Full `llama.cpp` Ecosystem:** Drop-in support for `llama-cli`, `llama-server` (OpenAI `/v1/chat/completions` + built-in Web Chat UI), `llama-bench`, and `llama-perplexity`.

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

> **Note on `bitaudit` in `llama-bench`:** `llama-bench tg64` feeds repeated dummy `<pad>` tokens with no prompt context, producing flat random logits that trigger `BitAudit` on `53.5%` of steps (`4.40 t/s` synthetic; `17.20 t/s` `pp128`). On real user prompts below, `BitAudit` triggers only **`2.2–4.9%`** of tokens and runs at **`6.5–7.2 t/s`**!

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
| **`Q4_K_M`** *(mixed `Q4_K` + `Q6_K`)* | `Q4_K(3p)x40, Q6_K(3p)x8` | `7.5 s` | `8.89 t/s` | **`9.4 t/s`** | **`17.53 t/s`** | `53.3 t/s` `pp128` (`14.0 ms/tok` MoE compute); `64.7 MiB/tok` NVMe (`adaptive`) |
| **`MXFP4`** *(`gpt-oss` format)* | `MXFP4(3p)x48` | `7.8 s` | `11.4 t/s` | **`13.1 t/s`** | **`16.0 t/s`** | **100% char-identical to stock** (`exact` & `bitaudit`); `-46%` to `-53%` NVMe (`54–63 MiB/tok`) |
| **`IQ4_XS` + `Q5_K`** *(universal `RAW`)* | `IQ4_XS(raw)x46, Q5_K(raw)x2` | `6.6 s` | — | **`12.4 t/s`** | — | Auto 100% Pool A (`PoolB=0`), `GovShrinks=0`, lossless native `ggml` SIMD |
| **2-Shard Split GGUF** *(`-00001-of-00002`)* | `Q4_K(3p)x40, Q6_K(3p)x8` | `7.5 s` | — | **`11.0 t/s`** | — | Auto-merges all shards into one `.v2.stmoe` sidecar (`97 MiB/tok`) |

---

## Quick Start (Windows, macOS, & Linux — No Sudo Required)

StrataMoE now runs natively across **Windows 10/11 (x64 AVX2 + no-AVX2 Celeron/Pentium compat)**, **macOS (Apple Silicon Metal+NEON & Intel)**, and **Linux (x86_64 AVX2, older x86_64, & ARM64 NEON)** — with native direct NVMe I/O on every OS (`io_uring` + `O_DIRECT` on Linux with automatic `pread`-pool fallback, Win32 IOCP + `FILE_FLAG_NO_BUFFERING` on Windows, and `F_NOCACHE` + `pread`-pool on macOS).

| Platform | Direct Storage Backend | SIMD / GPU Spine | How to Install |
| :--- | :--- | :--- | :--- |
| **Windows 10/11 (x64)** | Win32 IOCP + `FILE_FLAG_NO_BUFFERING` | AVX2 (`compat` SSE4.2 for Celeron/Pentium!) + optional CUDA/Vulkan Spine | Grab pre-built `.zip` from **GitHub Releases / Actions**, or run `.\install.ps1` |
| **macOS Apple Silicon** | `fcntl(F_NOCACHE)` + parallel `pread` pool | **ARM64 NEON (`SDOT`) + Apple Metal Spine** (8 GB MacBook Airs!) | Grab pre-built `.tar.gz`, or run `./install.sh` (Metal auto-enabled) |
| **Linux (x86_64 / ARM64)** | Native `io_uring` + `O_DIRECT` (auto-fallback for Docker/WSL/old kernels) | AVX2 / ARM64 NEON / scalar + optional CUDA/Vulkan/ROCm Spine | Grab pre-built `.tar.gz`, or run `./install.sh` |

```bash
# Linux / macOS: clone & install (fetches pinned llama.cpp, applies patch, runs all 7 unit tests)
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh              # Linux: CPU-only | macOS Apple Silicon: Metal Spine + NEON Experts
# Optional 3-tier GPU+RAM+NVMe hybrid (offloads Spine + KV to 4 GB+ VRAM, keeps experts in RAM + NVMe):
#   ./install.sh --cuda   # NVIDIA GPU (requires nvcc)
#   ./install.sh --vulkan # NVIDIA / AMD / Intel GPU (requires glslc)
#   ./install.sh --rocm   # AMD ROCm GPU (requires hipcc)

# Windows PowerShell (or unzip a pre-built release and run .\stratamoe.bat directly!):
#   .\install.ps1         # Standard AVX2 build (add -Compat for Celeron/Pentium, -Cuda or -Vulkan for GPU Spine)
#   .\stratamoe.bat doctor
#   .\stratamoe.bat pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir .\models
#   .\stratamoe.bat serve .\models\gemma-4-26B_q4_0-it.spine.gguf --port 8080

# 2. Check your laptop's RAM, SIMD flags, NVMe drive, and recommended settings
stratamoe doctor

# 3. Pull any pre-packed zero-duplication StrataMoE bundle from Hugging Face (1x size, 0s pack wait!)
stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir /data/models
# Or Kvark-Sparkle-2.2-35B-A3B (v4 PLE + built-in MTP-3!), Qwen4-35B-A3B, Qwen3-Coder-Next-80B, Gemma 4 26B, GLM-4.7-Flash, DeepSeek-Coder-V2-Lite, DeepSeek-V2-Lite-Chat
# Or pull any upstream GGUF (alias, `org/repo:file.gguf` incl. multi-shard auto-pull, or URL):
#   stratamoe pull kvark-sparkle-2.2 | qwen4-35b | qwen3.6-35b | qwen3-coder-next | gemma4-26b | glm-4.7-flash | deepseek-coder-v2-lite | gpt-oss-20b | olmoe-7b

# 4. Run interactive chat! (Zero pack wait for `.spine.gguf`, or auto-packs once for raw `.gguf`!)
stratamoe run /data/models/gemma-4-26B_q4_0-it.spine.gguf --preset bitaudit

# 5. Or maximize interactive speed (7.66 t/s bench / 6.7-7.3 t/s real, 0 skipped experts)
stratamoe run /data/models/gemma-4-26B_q4_0-it.spine.gguf --preset adaptive

# 6. Zero-RAM speculative acceleration for code editing & refactoring (+28% on Qwen3.6, +11-14% on Gemma 4, 0 MiB extra RAM)
stratamoe run /data/models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --spec ngram
# (Or `--spec ngram-strict` for n=5,m=6 mixed chat/code, or `--spec mtp` for models with built-in MTP heads!)

# 7. Launch an OpenAI + Anthropic `/v1/messages` API + Web Chat UI server at http://127.0.0.1:8080
stratamoe serve /data/models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --preset adaptive --agent --port 8080

# 7b. Launch StrataCode — built-in Claude-Code-style local terminal coding agent!
#     (Auto-starts server if needed, loads CLAUDE.md/AGENTS.md, 6 tools, diff previews, /undo, 2-stage /compact!)
stratamoe code --workspace /path/to/your/repo
# Or point official Claude Code directly at your local StrataMoE `--agent` server:
#   ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=stratamoe claude --model qwen3.6-35b

# 8. Convert ANY MoE GGUF into a 0%-duplication `.spine.gguf` + `.v2.stmoe` bundle (reclaim half your SSD!)
stratamoe pack /data/models/my-moe.gguf --spine
# (Or extract `.spine.gguf` from an already-packed model in ~2-4s: `stratamoe pack my-moe.gguf --spine-only`)

# 9. Optional: Build Co-Activation Cliques (CLIQ0001) to cut disk runs -42%
STRATAMOE_TRACE_OUT=/tmp/trace.bin stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf -p "Your prompts..." -n 256
python3 scripts/build_cliques.py /tmp/trace.bin -o /tmp/gemma4.cliques
stratamoe pack /data/models/gemma-4-26B_q4_0-it.gguf --cliques /tmp/gemma4.cliques --spine

# 10. Optional: Official Gemma 4 MTP speculative drafter + MissStop (shines on 12-16 GB+ hosts)
stratamoe pull gemma4-26b-mtp --dir /data/models
stratamoe run /data/models/gemma-4-26B_q4_0-it.spine.gguf --preset adaptive \
  --mtp /data/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --draft-max 4

# 11. Run benchmarks on your hardware (exact / bitaudit / adaptive)
stratamoe bench /data/models/gemma-4-26B_q4_0-it.spine.gguf
```

### 3-Tier GPU + RAM + NVMe Hybrid (4–8 GB VRAM Desktops & Laptops)

Have a modest GPU (e.g., **GTX 1650 4 GB**, RTX 3050 6–8 GB, or AMD/Intel GPU) paired with **16 GB+ system RAM**? Build with `./install.sh --cuda` (or `--vulkan` / `--rocm`):

- **Tier 1 — VRAM (`--ngl auto` or `--ngl 99`):** Automatically holds the compact **~1.5–1.6 GB Resident Spine** (embeddings, attention, shared MLPs, routers, `lm_head`) **+ KV cache** — accelerating prompt prefill and taking attention/shared-MLP/lm_head off the CPU.
- **Tier 2 — System RAM (`CPU_STRATAMOE`):** With Spine + KV offloaded to VRAM, almost all free system RAM goes straight to StrataMoE's dual-pool `BitplaneCache` (automatically pinning nearly the entire active expert working set of 26B–35B MoEs in RAM).
- **Tier 3 — NVMe SSD (`io_uring` + `O_DIRECT`):** Streams only cold tail bitplanes (or cold experts on 80B+ MoEs) with zero OS page-cache bloat.

Packed `.v2.stmoe` experts and v4 PLE tables route to `CPU_STRATAMOE` automatically — no manual `--cpu-moe` or `--no-host` flags needed:

```bash
./install.sh --cuda
stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf --ngl auto --ctx 32768
# Stretch context to 128K-256K cleanly on 8 GB RAM / 4 GB VRAM with q4_0 KV cache (auto-enables Flash Attention):
stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf --agent --ctx 131072 --kv-type q4_0
```

### Choosing a Preset

- **`--preset bitaudit`** *(default, `6.4–7.2 t/s`)*: Progressive `b=2/3/4` bitplanes with live logit-margin **`BitAudit`** (`--audit-tau 1.20`). Low-margin tokens transparently roll back to lossless `b=4` — **100% token-for-token exact** on coding and math.
- **`--preset adaptive`** *(fastest, `6.7–7.7 t/s`)*: Progressive `b=2/3/4` bitplanes with zero rollback overhead and **zero skipped experts** — halves NVMe traffic (`107 MiB/tok`, `18.3 ms` exposed I/O) and beats v1 `turbo` while keeping every routed expert active.
- **`--preset exact`** (`6.05 t/s`): Always runs 100% lossless `b=4` (`Base+P1+P0`) with zero bitplane truncation and zero audit overhead.
- **Legacy v1 presets (`--preset hobbit` / `--preset turbo`)**: Still 100% supported on v1 `.stmoe` packs (`stratamoe pack --v1`).

### Safety Flags & Memory Protection

- `--cache auto` (default) caps `BitplaneCache` at **52% of physical RAM** minus `--reserve` (`900 MiB` default OS headroom floor + `140 MiB` live safety cushion) and automatically deducts MTP drafter footprint (`STRATAMOE_MTP_RESERVE_MB`) when `--mtp` is enabled.
- The Suffix-First Elastic Memory Governor monitors `/proc/meminfo` `MemAvailable` every 8 tokens and immediately frees `P0 → P1 → Base` slabs via `madvise(MADV_DONTNEED)` if you open heavy browser tabs or compilers.
- `stratamoe` automatically blocks `--no-repack` / `-nr` (which disables `ggml` extra buffer types including `CPU_STRATAMOE`) so an 8 GB host can never accidentally try to load a 14+ GB model into RAM.

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [stratamoe](stratamoe) | Zero-dependency Python 3 CLI (`doctor`, `pull`, `pack`, `run`, `serve`, `code`, `bench`) |
| [scripts/strata_code.py](scripts/strata_code.py) | StrataCode — zero-dependency Claude-Code-style local terminal agent (6 tools, `CLAUDE.md` memory, diff + `/undo`, 2-stage `/compact`, live KV cache bar) |
| [install.sh](install.sh) | One-command no-sudo installer (pins `llama.cpp` `d2b107c`, applies patch, verifies all 7 unit tests) |
| [patches/llama-cpp-stratamoe.patch](patches/llama-cpp-stratamoe.patch) | Clean upstream `llama.cpp` patch (`stratamoe.h` + `stratamoe.cpp` v4 + `llama-model-loader` + `BitAudit`, 0-fuzz apply) |
| [include/stmoe_format.hpp](include/stmoe_format.hpp) | `.stmoe` v1/v2/v3/v4 universal container (`MSB-Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`MXFP4` + `RAW` + `CLIQ0001` + Zone 3 PLE/Engram) |
| [include/bitplane_kernels.hpp](include/bitplane_kernels.hpp) | Exact lossless 3-plane slicers + sign-free AVX2/FMA `b=2/3/4` GEMV & `B=4` GEMM for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4` |
| [include/bitplane_cache.hpp](include/bitplane_cache.hpp) | Dual-Pool Suffix-First Gated-CRF `BitplaneCache` + Suffix-First Elastic OS Memory Governor |
| [include/expert_cache.hpp](include/expert_cache.hpp) | Legacy v1 global zero-copy slab-swap `StrataCache` |
| [include/io_uring_engine.hpp](include/io_uring_engine.hpp) | Raw Linux `io_uring` (`IORING_OP_READ` + scatter-gather `IORING_OP_READV`) + `O_DIRECT` LBA-sorted async DMA |
| [include/quant_kernels.hpp](include/quant_kernels.hpp) | Legacy v1 AVX2/FMA `Q4_0` & basis-matched `Q2_S` (2.5 bpw) kernels |
| [tools/stmoe_pack.cpp](tools/stmoe_pack.cpp) | Streaming low-RAM universal GGUF (single & split shards) → `.v2.stmoe` + zero-dup `.spine.gguf` packer |
| [scripts/build_cliques.py](scripts/build_cliques.py) | Greedy co-activation clique LBA optimizer (`STRATAMOE_TRACE_OUT` → `CLIQ0001`) |
| [scripts/hf_publish.py](scripts/hf_publish.py) | Validator & chunked Hugging Face Hub uploader for zero-duplication `.spine.gguf` + `.v2.stmoe` releases |
| [hf_cards/](hf_cards/) | Ready-to-publish Hugging Face Model Cards (`README.md`) with verified 8 GB laptop benchmarks |
| [tests/test_correctness.cpp](tests/test_correctness.cpp) | 7-suite automated correctness, multi-quant lossless bitplane, split-GGUF, `.spine.gguf` & v4 PLE/Engram test runner (`make test`) |
| [DESIGN.md](DESIGN.md) | Full hardware physics audit, v1 & v2 architecture spec, ablations, and cross-hardware scaling matrix |

---

## License

MIT License — see [LICENSE](LICENSE). Upstream `llama.cpp` components retain their MIT license; Gemma 4 weights retain Google's Apache-2.0 license.
