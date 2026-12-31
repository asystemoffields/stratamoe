# StrataMoE

**Run 25B–35B+ Sparse Mixture-of-Experts LLMs painlessly on 8 GB consumer laptops — up to 7.66 tok/s with 0% disk duplication, 0 skipped experts, and zero OS page-cache bloat.**

StrataMoE v2 is a drop-in **`CPU_STRATAMOE` `ggml-cpu` backend** for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) paired with a zero-dependency CLI (`stratamoe`). It replaces kernel `mmap` page-fault thrashing with a bitplane-progressive, storage-native tiered engine built for commodity NVMe SSDs and 8 GiB laptops:

- **Progressive 3-Plane Lossless `MSB-Q4_0` Container (`.v2.stmoe`, 0% Disk Duplication):** Slices every `Q4_0` expert weight into three `4 KiB`-aligned bitplanes: **`Base` (`2.5 bpw`, `1.77 MiB`) + `P1` (`+1 bpw`, `+0.71 MiB`) + `P0` (`+1 bpw`, `+0.71 MiB` = `3.19 MiB`)**. Compared to v1's shadow-copy layout, `.v2.stmoe` shrinks SSD footprint by **`-35.6%` (`19.99 GB → 12.87 GB`, packed in `29.4 s`)**, beats 16-level Gaussian Lloyd-Max at every bit depth (`9.47 dB` vs `8.26 dB` at `b=2`; `16.78 dB` vs `14.92 dB` at `b=3`), and is **100% bit-exact lossless at `b=4`** (zero double-quantization error!).
- **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor:** Splits RAM into **Pool A (`Base`)** and **Pool B (`P1/P0` suffixes)** with a strict prefix invariant (`P0 ⇒ P1 ⇒ Base`). Holding `Base` planes (`1.77 MiB` vs `3.19 MiB`) increases RAM capacity by **+30% (`~935` experts = `24.3%` of a 26B model in ~1.6 GiB!)**, driving **`74–80%` Base hit rates** and slashing NVMe reads to **`107 MiB/tok` (`18.3 ms/tok` exposed I/O)**. Under OS pressure, the Elastic Governor sheds `P0 → P1 → Base` via `madvise(MADV_DONTNEED)` before touching desktop apps.
- **`BitAudit` Certified Lossless Rollback (`--preset bitaudit`):** Computes adaptive `b=2/3/4` bitplanes first, inspects the output logit margin $z_{(1)} - z_{(2)}$, and transparently rolls back only uncertain low-margin tokens (`2.2–4.9%` on real code) to lossless `b=4` — delivering **100% token-for-token exactness** on coding tasks at `6.5–7.2 t/s`.
- **Co-Activation Clique Disk Ordering (`CLIQ0001`):** Optional routing-trace clique builder (`scripts/build_cliques.py`) reorders experts on disk so co-activated experts sit adjacent, cutting contiguous disk runs/layer by **`-42.2%` (`7.60 → 4.39`)** and tightening LBA span **`2.31×`**.
- **Async `io_uring` `READV` + Zero OS Page-Cache Bloat:** Streams cold bitplane ranges via scatter-gather `IORING_OP_READV` + `O_DIRECT` directly into 4 KiB-aligned user-space slabs, overlapped behind Gemma 4's dense Shared MLP, with `POSIX_FADV_DONTNEED` loader hygiene so Linux page cache stays `<1 GiB` and swap delta stays `0 MiB`.
- **Speculative Decoding (`MissStop` + Zero-RAM `ngram-simple`):** Supports official Gemma 4 MTP drafters (`--mtp`) gated by live miss-rate **`MissStop`** (`+20.5%` to `+67%` over naive MTP) AND zero-RAM `--spec-type ngram-simple` for **`7.1–7.3 t/s`** code editing/refactoring with `0 MiB` draft memory.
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

---

## Quick Start (One-Command No-Sudo Install)

**Requirements:** Linux x86_64 with AVX2/FMA + `io_uring` (kernel ≥ 5.10), `g++` ≥ 11, `git`, `python3`. No `sudo` or GPU/Vulkan SDK required.

```bash
# 1. Clone & install (fetches pinned llama.cpp, applies 116 KB patch, runs all 5 unit tests, installs ~/.local/bin/stratamoe)
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh

# 2. Check your laptop's RAM, SIMD flags, NVMe drive, and recommended settings
stratamoe doctor

# 3. Pull official Gemma 4 26B A4B (14.44 GB, Apache-2.0) into a fast NVMe folder
stratamoe pull gemma4-26b --dir /data/models

# 4. Run interactive chat! (First run auto-packs a 12.87 GB .v2.stmoe 3-plane sidecar once in ~30s)
stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf --preset bitaudit

# 5. Or maximize interactive speed (7.66 t/s bench / 6.7-7.3 t/s real, 0 skipped experts)
stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf --preset adaptive

# 6. Zero-RAM speculative acceleration for code editing & refactoring (+11-14%, 0 MiB extra RAM)
stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf --preset bitaudit \
  --spec-type ngram-simple --spec-ngram-simple-size-n 5 --spec-ngram-simple-size-m 6

# 7. Launch an OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve /data/models/gemma-4-26B_q4_0-it.gguf --preset bitaudit --port 8080

# 8. Optional: Build Co-Activation Cliques (CLIQ0001) to cut disk runs -42%
STRATAMOE_TRACE_OUT=/tmp/trace.bin stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf -p "Your prompts..." -n 256
python3 scripts/build_cliques.py /tmp/trace.bin -o /tmp/gemma4.cliques
stratamoe pack /data/models/gemma-4-26B_q4_0-it.gguf --cliques /tmp/gemma4.cliques

# 9. Optional: Official Gemma 4 MTP speculative drafter + MissStop (shines on 12-16 GB+ hosts)
stratamoe pull gemma4-26b-mtp --dir /data/models
stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf --preset adaptive \
  --mtp /data/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --draft-max 4

# 10. Run benchmarks on your hardware (exact / bitaudit / adaptive)
stratamoe bench /data/models/gemma-4-26B_q4_0-it.gguf
```

### Choosing a Preset

- **`--preset bitaudit`** *(default, `6.4–7.2 t/s`)*: Progressive `b=2/3/4` bitplanes with live logit-margin **`BitAudit`** (`--audit-tau 1.20`). Low-margin tokens transparently roll back to lossless `b=4` — **100% token-for-token exact** on coding and math.
- **`--preset adaptive`** *(fastest, `6.7–7.7 t/s`)*: Progressive `b=2/3/4` bitplanes with zero rollback overhead and **zero skipped experts** — halves NVMe traffic (`107 MiB/tok`, `18.3 ms` exposed I/O) and beats v1 `turbo` while keeping every routed expert active.
- **`--preset exact`** (`6.05 t/s`): Always runs 100% lossless `b=4` (`Base+P1+P0`) with zero bitplane truncation and zero audit overhead.
- **Legacy v1 presets (`--preset hobbit` / `--preset turbo`)**: Still 100% supported on v1 `.stmoe` packs (`stratamoe pack --v1`).

### Safety Flags & Memory Protection

- `--cache auto` (default) caps `BitplaneCache` at **32% of physical RAM** (`~2.3 GiB` on 8 GB hosts) minus `--reserve` (`900 MiB` default OS headroom floor) and automatically deducts MTP drafter footprint (`STRATAMOE_MTP_RESERVE_MB`) when `--mtp` is enabled.
- The Suffix-First Elastic Memory Governor monitors `/proc/meminfo` `MemAvailable` every 8 tokens and immediately frees `P0 → P1 → Base` slabs via `madvise(MADV_DONTNEED)` if you open heavy browser tabs or compilers.
- `stratamoe` automatically blocks `--no-repack` / `-nr` (which disables `ggml` extra buffer types including `CPU_STRATAMOE`) so an 8 GB host can never accidentally try to load a 14+ GB model into RAM.

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [stratamoe](stratamoe) | Zero-dependency Python 3 CLI (`doctor`, `pull`, `pack`, `run`, `serve`, `bench`) |
| [install.sh](install.sh) | One-command no-sudo installer (pins `llama.cpp` `d2b107c`, applies patch, verifies all 5 unit tests) |
| [patches/llama-cpp-stratamoe.patch](patches/llama-cpp-stratamoe.patch) | Clean upstream `llama.cpp` patch (`8` files `+313/-7` + `stratamoe.h` + `stratamoe.cpp`, `116 KB`, 0-fuzz apply) |
| [include/stmoe_format.hpp](include/stmoe_format.hpp) | `.stmoe` v1 & v2 (`MSB-Q4_0` 3-plane + `CLIQ0001`) 4 KiB-aligned container spec |
| [include/bitplane_kernels.hpp](include/bitplane_kernels.hpp) | Exact `MSB-Q4_0` 3-plane slicer + sign-free 4-row AVX2/FMA `b=2/3/4` GEMV & `B=4` GEMM kernels |
| [include/bitplane_cache.hpp](include/bitplane_cache.hpp) | Dual-Pool Suffix-First Gated-CRF `BitplaneCache` + Suffix-First Elastic OS Memory Governor |
| [include/expert_cache.hpp](include/expert_cache.hpp) | Legacy v1 global zero-copy slab-swap `StrataCache` |
| [include/io_uring_engine.hpp](include/io_uring_engine.hpp) | Raw Linux `io_uring` (`IORING_OP_READ` + scatter-gather `IORING_OP_READV`) + `O_DIRECT` LBA-sorted async DMA |
| [include/quant_kernels.hpp](include/quant_kernels.hpp) | Legacy v1 AVX2/FMA `Q4_0` & basis-matched `Q2_S` (2.5 bpw) kernels |
| [tools/stmoe_pack.cpp](tools/stmoe_pack.cpp) | Streaming low-RAM multi-threaded GGUF v3 → `.v2.stmoe` / `.stmoe` packer (`--v2`, `--cliques`) |
| [scripts/build_cliques.py](scripts/build_cliques.py) | Greedy co-activation clique LBA optimizer (`STRATAMOE_TRACE_OUT` → `CLIQ0001`) |
| [tests/test_correctness.cpp](tests/test_correctness.cpp) | 5-suite automated correctness & lossless bitplane test runner (`make test`) |
| [DESIGN.md](DESIGN.md) | Full hardware physics audit, v1 & v2 architecture spec, ablations, and cross-hardware scaling matrix |

---

## License

MIT License — see [LICENSE](LICENSE). Upstream `llama.cpp` components retain their MIT license; Gemma 4 weights retain Google's Apache-2.0 license.
