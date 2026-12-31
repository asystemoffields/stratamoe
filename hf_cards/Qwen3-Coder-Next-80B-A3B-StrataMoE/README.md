---
license: apache-2.0
base_model:
  - Qwen/Qwen3-Coder-Next
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - qwen3
  - qwen3next
  - coding
  - code-generation
  - bitplanes
  - lossless
  - 8gb-ram
  - 80b
  - io-uring
language:
  - en
---

# Qwen3-Coder-Next 80B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Alibaba's 80B frontier coding MoE (`Qwen/Qwen3-Coder-Next`, 79.67B total / 3B active, 512 experts/layer, 256K context)** at **3.0–4.4 tok/s decode (`8.96 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB of OS page-cache bloat**, **0.00% weight duplication** (`+65 KB` across `48.53 GB`!), and **100% bit-exact lossless `Q4_K` / `Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE v3 pair** (`.spine.gguf` + `.v2.stmoe` in a single `< 50 GB` file): **48.53 GB total** — byte-for-byte the exact same disk & download footprint as the upstream `Q4_K_M` GGUF, with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`unsloth/Qwen3-Coder-Next-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) (`Qwen3-Coder-Next-Q4_K_M.gguf`, Apache-2.0) from [`Qwen/Qwen3-Coder-Next`](https://huggingface.co/Qwen/Qwen3-Coder-Next)

---

## The model

**Qwen3-Coder-Next** is Alibaba's open-weight 80B agentic coding model (**79.67B total / 3B active parameters**, **48 layers**, **512 routed experts per layer with top-10 active + 1 shared expert**, **262,144 native context**, non-thinking direct-code output). Its hybrid architecture (`12 × [3 × Gated DeltaNet → MoE + 1 × Gated Attention (2 KV heads) → MoE]`) makes it uniquely suited for constrained RAM:

- **Tiny Resident Spine (`1.60 GiB`):** Embeddings, norms, routers, shared experts, Gated DeltaNet, and Gated Attention all stay permanently resident in `CPU_REPACK` RAM with **`~3 GiB` still free for the OS** on an 8 GB laptop.
- **Tiny per-expert footprint (`1.82 MiB` full / `0.945 MiB` Base):** 36 of 48 layers use O(1) constant-memory linear Gated DeltaNet state, and only 12 layers hold 2-head Gated Attention KV cache.
- **100% native 3-plane lossless coverage:** Every single routed expert tensor (`120 × Q4_K` + `24 × Q6_K` = `144 / 144` tensors) slices cleanly into exact-lossless progressive 3-plane bitplanes (`MSB-Q4_K` + `MSB-Q6_K`).

---

## Why this build (StrataMoE v3)

Standard `llama.cpp` `mmap` cannot run a `48.53 GB` GGUF on an 8 GB laptop without thrashing kernel page cache and locking up the OS. **StrataMoE v3** strips all `43.59 GiB` of routed experts out of the GGUF into a 4 KiB-aligned progressive bitplane container (`.v2.stmoe`) with **0.00% storage overhead**:

| Expert Tensor Format | Tensors | `Base` (`b=2`) | `+ P1` (`b=3`) | `+ P0` (`b=4`, Lossless) |
|---|---:|---|---|---|
| **`MSB-Q4_K`** (`gate/up/down`) | `120` | `2.5 bpw` (`10.48 dB` SNR) | `3.5 bpw` (`17.49 dB` SNR) | **`4.5 bpw` bit-exact `Q4_K`** (`err < 1e-4`) |
| **`MSB-Q6_K`** (`down` layers) | `24` | `2.56 bpw` (`10.15 dB` SNR) | `4.56 bpw` (`22.70 dB` SNR) | **`6.56 bpw` bit-exact `Q6_K`** (`err < 1e-4`) |

At runtime, **Linux `io_uring` `READV` + `O_DIRECT`** bypasses the OS page cache entirely, a **Dual-Pool Suffix-First `BitplaneCache`** exploits extreme MoE power-law skew (caching just **`5.3%`** of the 24,576 experts delivers **`68.8%` Base hit rate**!), and **zero-reread sparse-coalesced Path B prefill** reads only active experts once per prompt.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`)

| Mode | `pp128` Prefill | `tg64` Decode | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM (`Swap` Δ) |
|---|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(0 skipped experts, `2.93b` avg)* | **`8.92 t/s`** | **`4.40 t/s`** | **`68.8%`** *(5.3% cached)* | **`166.0 MiB`** (`-53%`) | **`0`** | `2,963 MiB` (`0 MiB` swap Δ) |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`8.96 t/s`** | **`2.96 t/s`** | `63.0%` *(3.8% cached)* | `353.5 MiB` | **`0`** | `3,028 MiB` (`0 MiB` swap Δ) |

**Per-token latency breakdown (`adaptive` `tg64`, `231.0 ms/tok` = `4.40 t/s`):**
- Resident Spine (`1.60 GiB` Gated DeltaNet + Gated Attention + Shared Expert + `lm_head`): `97.2 ms`
- Routed MoE AVX2 Bitplane Compute (all 10/10 experts/layer across 48 layers): `50.8 ms`
- Exposed NVMe `io_uring READV` Wait (`166.0 MiB/tok`): `83.1 ms`

### 2. Real Interactive Coding (`llama-cli`, `--temp 0 --seed 42`)

| Coding Workload | Prompt Prefill | Decode Speed | Prefill NVMe | GovShrinks | Notes |
|---|---:|---:|---:|---:|---|
| **Python LRU Cache from scratch** (`adaptive`, 200 toks) | **`4.0 t/s`** | **`3.1–3.2 t/s`** | `9.62 GB` | `0` | Clean typed doubly-linked-list implementation |
| **Class Refactoring (`RingBuf` → `Generic[T]` + `RLock`)** (`adaptive`) | **`8.9 t/s`** | **`2.9 t/s`** | `24.20 GB` | **`0`** | Full type annotations, `RLock`, docstrings |

> **Note on `--preset bitaudit` for hybrid Gated DeltaNet models:** Because `Qwen3-Coder-Next` uses recurrent Gated DeltaNet state (which cannot rewind individual tokens via `seq_rm`), StrataMoE automatically runs `--preset adaptive` bitplanes if `--preset bitaudit` is passed. Use **`--preset adaptive`** for maximum speed (`4.4 t/s`) or **`--preset exact`** for 100% bit-exact lossless `Q4_K`/`Q6_K` (`3.0 t/s`).

---

## Which files?

Both files belong in the **same directory** (zero duplication — total size is `48.53 GB`, matching the upstream GGUF to within `65 KB`):

1. **`Qwen3-Coder-Next-Q4_K_M.spine.gguf`** (`1.602 GiB` / `1.720 GB`) — Complete GGUF v3 header, tokenizer, embeddings, Gated DeltaNet, Gated Attention, shared experts, norms, and routers (`699` tensors), tagged `stratamoe.spine_only = true`.
2. **`Qwen3-Coder-Next-Q4_K_M.v2.stmoe`** (`43.594 GiB` / `46.808 GB`) — All `48 × 512` routed experts (`144` tensors: `120 × MSB-Q4_K`, `24 × MSB-Q6_K`) pre-packed into 4 KiB-aligned lossless 3-plane bitplanes.

> **Note:** Because routed experts live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Quick start

### 1. Install StrataMoE (Linux x86_64 AVX2, builds patched `llama.cpp` in ~2 min)

```bash
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh
```

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
stratamoe pull Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE --dir ./models
```

### 3. Run or serve an 80B coding agent locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/Qwen3-Coder-Next-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 8192 --reserve 900 --temp 0.6 --top-p 0.95

# Or 100% bit-exact lossless Q4_K/Q6_K in CLI
stratamoe run ./models/Qwen3-Coder-Next-Q4_K_M.spine.gguf \
  --preset exact --ctx 8192 --reserve 900
```

> **Tip for 16 GB–32 GB laptops:** leave `--cache auto` — Pool A + Pool B automatically expand into your available RAM to cache 25–60% of the 512 experts, pushing decode well past **`8–15+ tok/s`** on an 80B model!

---

## Footprint & integrity

| File | Exact Bytes | Size | SHA-256 |
|---|---:|---:|---|
| `Qwen3-Coder-Next-Q4_K_M.spine.gguf` | `1,719,887,968` | `1.602 GiB` (`1.720 GB`) | `358d53a8d482b07e18de7fc991a327672dcb1f5ff0b9bd0e2fade80c03e153b0` |
| `Qwen3-Coder-Next-Q4_K_M.v2.stmoe` | `46,808,498,176` | `43.594 GiB` (`46.808 GB`) | `4776148da9827574cd0b292aaa3fe68db743f95b722d6ea919ee008b827cbbf4` |
| **Total bundle** | **`48,528,386,144`** | **`45.196 GiB` (`48.528 GB`)** | **+0.0001% vs upstream `48,528,320,544` B GGUF (0% dup!)** |

- **Spine tensors:** `699` (exact bytes from `unsloth/Qwen3-Coder-Next-GGUF`)
- **Routed expert tensors:** `144` (`48 × [gate, up, down]`, `512` experts/layer, `120 × MSB-Q4_K` + `24 × MSB-Q6_K`, 100% 3-plane lossless)
- **Verified against:** StrataMoE v3 (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)
- **Source GGUF:** [https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF)
- **License:** Apache-2.0 (matching upstream `Qwen/Qwen3-Coder-Next`).
