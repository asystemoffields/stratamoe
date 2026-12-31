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
language:
  - en
  - zh
---

# Qwen4-35B-A3B · StrataMoE v4 Zero-Duplication Bundle (NVMe PLE Offload + 3-Plane Experts)

Run **Alibaba's flagship `Qwen4-35B-A3B` (`55.52B` total parameters including its `160M`-row Per-Layer Embedding table / `3B` active)** at **2.84–3.75 tok/s decode (`15.31 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB OS page-cache bloat**, **0 MiB swap growth**, **0.00% weight duplication**, and **100% bit-exact lossless `Q4_K` + `IQ4_NL` reconstruction**.

This repository ships the **zero-duplication StrataMoE v4 pair** (`.spine.gguf` + `.v2.stmoe` in a single `< 50 GB` file): **`32.90 GB` total** — matching the upstream 3-shard `Q4_K_M` GGUF with **zero local repacking wait**.

- **Runtime & source code (StrataMoE v4):** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-Q4_K_M-0000{1..3}-of-00003.gguf`, Apache-2.0) from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)

---

## Why Qwen4-35B-A3B couldn't fit on 8 GB RAM — and how StrataMoE v4 solves it

Unlike Qwen3 MoEs (whose Resident Spine is `~1.5 GiB`), **`Qwen4-35B-A3B`** introduces a massive **`per_layer_token_embd.weight` PLE (Per-Layer Embedding / Engram) lookup table**: **`160,003,584 rows × 128 elements` (`10.73 GiB` in `IQ4_NL`)**. On stock runtimes (and earlier MoE offloaders that only offload routed FFN experts), that single lookup table bloats the "non-expert" Spine to **`13.75 GiB`**, making 8 GB laptops OOM immediately at model load.

**StrataMoE v4** offloads **both** routed experts **and** `per_layer_token_embd.weight` out of RAM into 4 KiB-aligned zones inside `.v2.stmoe`:

1. **Resident Spine slashed `13.75 GiB → 3.03 GiB`:** Only attention/recurrent layers, norms, routers, shared experts, and token embeddings live in `CPU_REPACK` RAM (`761` tensors).
2. **Zone 3 NVMe PLE/Engram Offload (`GGML_OP_GET_ROWS`):** All `10.73 GiB` of `per_layer_token_embd.weight` stays on NVMe and streams through a **bounded `64 MiB` 4-way set-associative `O_DIRECT` + `io_uring` 4 KiB page cache** (with exact 2-page boundary straddle reconstruction). Across 8,322 page lookups in `llama-bench`, total PLE NVMe wait is just **`103.5 ms` (`~0.35 ms/tok` during real decode = 0.1% of step time!)** — eliminating `10.73 GiB` of RAM at practically zero latency cost.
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

> **RAM tip for 8 GB laptops:** Because the Resident Spine is `3.03 GiB`, close heavy browser tabs before launching or use `--ctx 2048` / `--ctx 4096` with `--reserve 900` so the hot expert cache and `64 MiB` PLE cache have comfortable headroom. On 16 GB+ laptops, StrataMoE automatically expands the hot expert cache (`--cache auto`) and scales even faster.

---

## Which files?

Both files belong in the **same directory** (zero duplication — `32.90 GB` total, matching the upstream 3-shard `Q4_K_M` GGUF):

1. **`Qwen4-35B-A3B-Q4_K_M.spine.gguf`** (`3.034 GiB` / `3.258 GB`) — Merged GGUF v3 header, tokenizer, embeddings, hybrid recurrent/attention layers, norms, routers, and shared experts (`761` tensors), tagged `stratamoe.spine_only = true`.
2. **`Qwen4-35B-A3B-Q4_K_M.v2.stmoe`** (`27.604 GiB` / `29.640 GB`) — All `40 × 256` routed experts (`120 × MSB-Q4_K`, `16.88 GiB`) in Zone 1 + verbatim 4 KiB-aligned `per_layer_token_embd.weight` (`160,003,584 × 128` `IQ4_NL`, `10.73 GiB`) in Zone 3.

> **Requires StrataMoE v4+:** Because both routed experts and `per_layer_token_embd.weight` live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE v4+** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Quick start

### 1. Install StrataMoE v4 (Linux x86_64 AVX2, builds patched `llama.cpp` in ~2 min)

```bash
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh
```

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
stratamoe pull Asystemoffields/Qwen4-35B-A3B-StrataMoE --dir ./models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/Qwen4-35B-A3B-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 4096 --reserve 900

# Interactive terminal chat (100% lossless exact mode)
stratamoe run ./models/Qwen4-35B-A3B-Q4_K_M.spine.gguf \
  --preset exact --ctx 4096 --reserve 900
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
