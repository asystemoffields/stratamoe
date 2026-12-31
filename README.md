# StrataMoE

**Run 25B–35B+ Sparse Mixture-of-Experts LLMs painlessly on 8 GB consumer laptops — at 6.0–7.5 tok/s with zero OS page-cache bloat or swap storms.**

StrataMoE is a drop-in **`CPU_STRATAMOE` `ggml-cpu` backend** for [`llama.cpp`](https://github.com/ggml-org/llama.cpp) paired with a zero-dependency CLI (`stratamoe`). It replaces kernel `mmap` page-fault thrashing with a storage-native tiered architecture built for commodity NVMe SSDs and 8 GiB laptops:

- **Zero OS Page-Cache Bloat:** Cold routed MoE experts stream asynchronously via Linux **`io_uring` + `O_DIRECT`** directly into 4 KiB-aligned user-space slabs — your browser, editor, and desktop stay completely responsive.
- **Resident Spine in `CPU_REPACK` RAM:** Embeddings, attention, shared dense MLP, and routers stay pinned in fast RAM (`~1.5 GiB` for Gemma 4 26B A4B) while routed expert tensors (`12.25 GiB`) live in a 4 KiB-aligned `.stmoe` sidecar.
- **Global Scan-Resistant `StrataCache` + Elastic OS Memory Governor:** Unbiased xorshift64-sampled W-TinyLFU/EMA cache automatically discovers non-uniform per-layer hot sets across all 30 layers (~70–81% hit rate using ~2.2–3.0 GiB RAM), pre-warms hot experts during prompt prefill for free, and sheds slabs via `madvise(MADV_DONTNEED)` whenever `/proc/meminfo` `MemAvailable` dips below `--reserve` (default `900 MiB`).
- **Parallel Shared-MLP DMA Overlap:** Computes Gemma 4's MoE router + top-k *before* the dense Shared MLP so `io_uring` NVMe DMA overlaps with CPU compute.
- **Sign-Free 4-Row-Unrolled AVX2/FMA Kernels:** Algebraic `sum((u4-8)*x) = sum(u4*x) - 8*sum(x)` eliminates `sub_epi8` + `2× sign_epi8` (`max abs error = 8.96e-06` vs FP64 reference), plus zero-reread prefill down-projection stashing that cuts long-prompt NVMe reads in half.
- **Adaptive Mixed-Precision Cold Tail (`hobbit`):** Hot, cached, and top-2 experts stay 100% full `Q4_0`; only genuinely unpromotable cold tail misses fetch `Q2_S` (2.5 bpw, half the NVMe bytes).
- **Full `llama.cpp` Ecosystem:** Works out of the box with `llama-cli`, `llama-server` (built-in Web Chat UI + OpenAI-compatible `/v1/chat/completions`), `llama-bench`, and `llama-perplexity`.

---

## Measured Real-Weights Benchmarks (8 GB Consumer Laptop)

Tested live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3, **8 GiB soldered LPDDR4X-4266** / `7.03 GiB` usable, no dGPU, **KIOXIA BG5 DRAM-less PCIe Gen3 x4 NVMe**) running official **`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`** (`14.44 GB`, `25.23 B` params, Apache-2.0, `-t 6 -ctk q8_0 -ctv q8_0`):

### 1. Official `llama-bench` (`pp128` + `tg64`)

| Configuration | `pp128` Prefill | `tg64` Decode | Cache Hit | Linux `buff/cache` | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stock `llama.cpp` default (`-lm mmap`)** | OOM / Hang | OOM / Hang | — | Saturated | Swap-locks loading `CPU_REPACK` |
| **Stock `llama.cpp` safe (`-lm mmap --repack 0`)** | `9.22 t/s` | `3.96 t/s` | — | **`5,951 MiB`** (evicts desktop) | `+314 MiB` |
| **StrataMoE `--preset exact`** *(100% lossless `Q4_0`)* | **`16.51 t/s`** (`1.79×`) | **`7.05 t/s`** (`1.78×`) | **`80.9%`** | **`784 MiB`** (`7.6×` cleaner) | **`-255 MiB`** (`GovShrinks=6`) |
| **StrataMoE `--preset hobbit`** *(adaptive `Q2_S` tail)* | **`15.15 t/s`** | **`6.95 t/s`** | **`79.9%`** | **`1,063 MiB`** | Clean |
| **StrataMoE `--preset turbo`** *(`+` cold-tail skip)* | **`16.43 t/s`** (`1.78×`) | **`7.52 t/s`** (`1.90×`) | **`80.8%`** | **`814 MiB`** | **`-289 MiB`** |

### 2. Real Natural-Language Generation (`llama-cli`, `-n 160 --temp 0 --seed 42`) & Quality Verification

| Configuration | Load Time | Prompt | Decode | Speedup vs Stock | Exactness / `-b 1` Decode Quality |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stock `llama.cpp` safe (`-lm mmap --no-repack`)** | `~18 s` | `3.1 t/s` | `2.3 t/s` | `1.00×` | Reference (`+847 MiB` swap in 64 toks!) |
| **StrataMoE `--preset exact`** | **`~1.7 s`** | **`5.9 t/s`** | **`6.0 t/s`** | **`2.61×`** | **100% token-for-token identical to stock** (`KLD=0.050` vs `--no-repack` due to `CPU_REPACK` Spine) |
| **StrataMoE `--preset hobbit`** *(default)* | **`~1.7 s`** | **`6.8–7.5 t/s`** | **`6.1–6.4 t/s`** | **`2.65–2.78×`** | **50–58% cold misses in `Q2_S`**, `-24%` NVMe I/O, **near-zero PPL delta** (`143.9` vs `146.2`, `KLD=0.220`) |
| **StrataMoE `--preset turbo`** | **`~1.7 s`** | **`6.0 t/s`** | **`7.1 t/s`** | **`3.09×`** | Fastest conversational speed (`144 MiB/tok` NVMe); modest `KLD=0.698` from skipping ~15 cold tail experts/tok |

**Per-token decode latency breakdown (`turbo`, `133.4 ms/tok` = `7.52 t/s`):**
- Resident Spine (`1.5 GiB` Attention + Shared MLP + `Q6_K` `lm_head`): `72.6 ms`
- Routed MoE AVX2 Compute (240 experts/tok): `32.4 ms`
- Exposed NVMe `io_uring` Wait (after Shared-MLP overlap + 80.8% cache hit): `28.4 ms`

---

## Quick Start (One-Command No-Sudo Install)

**Requirements:** Linux x86_64 with AVX2/FMA + `io_uring` (kernel ≥ 5.10), `g++` ≥ 11, `git`, `python3`. No `sudo` or GPU/Vulkan SDK required.

```bash
# 1. Clone & install (fetches pinned llama.cpp, applies 74 KB patch, runs unit tests, installs ~/.local/bin/stratamoe)
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh

# 2. Check your laptop's RAM, SIMD flags, NVMe drive, and recommended settings
stratamoe doctor

# 3. Pull official Gemma 4 26B A4B (14.44 GB, Apache-2.0) into a fast NVMe folder
stratamoe pull gemma4-26b --dir /data/models

# 4. Run interactive chat! (First run auto-packs a 4 KiB-aligned .stmoe sidecar once in ~65s)
stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf --preset hobbit

# 5. Or launch an OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve /data/models/gemma-4-26B_q4_0-it.gguf --preset hobbit --port 8080

# 6. Run benchmarks on your hardware
stratamoe bench /data/models/gemma-4-26B_q4_0-it.gguf
```

### Choosing a Preset

- **`--preset exact`** (`6.0–7.1 t/s`): **100% lossless full `Q4_0` precision** — recommended for coding, math, and exact reproducibility. Already **2.6× faster** than safe stock `llama.cpp`. Pass `--no-q2` during `pack` to save `6.65 GB` of SSD space if you only use `exact`.
- **`--preset hobbit`** *(default, `6.1–7.0 t/s`)*: Keeps 100% of cached, hot, and top-2 experts in full `Q4_0`, using `Q2_S` (2.5 bpw) exclusively for unpromotable cold tail misses. Cuts NVMe reads by ~24% with near-zero perplexity impact.
- **`--preset turbo`** (`7.1–7.5 t/s`): Adds conservative cold-tail expert skipping (`--turbo-beta 0.28`) for maximum conversational throughput.

### Safety Flags & Memory Protection

- `--cache auto` (default) caps `StrataCache` at **32% of physical RAM** (`~2.3 GiB` on 8 GB hosts) minus `--reserve` (`900 MiB` default OS headroom floor).
- The Elastic Memory Governor monitors `/proc/meminfo` `MemAvailable` every 8 tokens and immediately frees cold slabs via `madvise(MADV_DONTNEED)` if you open heavy browser tabs or compilers.
- `stratamoe` automatically blocks `--no-repack` / `-nr` (which disables `ggml` extra buffer types including `CPU_STRATAMOE`) so an 8 GB host can never accidentally try to allocate a 14+ GB model into RAM.

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [stratamoe](stratamoe) | Zero-dependency Python 3 CLI (`doctor`, `pull`, `pack`, `run`, `serve`, `bench`) |
| [install.sh](install.sh) | One-command no-sudo installer (pins `llama.cpp` `d2b107c`, applies patch, verifies tests) |
| [patches/llama-cpp-stratamoe.patch](patches/llama-cpp-stratamoe.patch) | Clean upstream `llama.cpp` patch (`6` files `+76/-7` + `stratamoe.h` + `stratamoe.cpp`) |
| [include/stmoe_format.hpp](include/stmoe_format.hpp) | `.stmoe` v1 4 KiB-aligned fused-expert container specification |
| [include/expert_cache.hpp](include/expert_cache.hpp) | Global zero-copy slab-swap `StrataCache`, adaptive `evict_floor_`, Elastic OS Governor |
| [include/io_uring_engine.hpp](include/io_uring_engine.hpp) | Raw Linux `io_uring` syscall + `O_DIRECT` LBA-sorted async DMA engine |
| [include/quant_kernels.hpp](include/quant_kernels.hpp) | AVX2/FMA `Q4_0` & basis-matched `Q2_S` (2.5 bpw) quantization & GEMV/GEMM kernels |
| [tools/stmoe_pack.cpp](tools/stmoe_pack.cpp) | Streaming low-RAM multi-threaded GGUF v3 → `.stmoe` sidecar packer |
| [tests/test_correctness.cpp](tests/test_correctness.cpp) | Automated correctness suite (`make test`) |
| [DESIGN.md](DESIGN.md) | Full hardware physics audit, architecture spec, ablations, and cross-hardware scaling matrix |

---

## License

MIT License — see [LICENSE](LICENSE). Upstream `llama.cpp` components retain their MIT license; Gemma 4 weights retain Google's Apache-2.0 license.
