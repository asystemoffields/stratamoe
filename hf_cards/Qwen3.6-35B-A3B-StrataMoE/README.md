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
language:
  - en
  - zh
---

# Qwen3.6-35B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Alibaba's `Qwen3.6-35B-A3B` (`34.66B` total / `3B` active, 40 MoE layers × 256 experts `top-8`, 262K context)** at **5.48–7.45 tok/s decode (`16.73 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **`2.91 GiB` RAM still free for the OS**, **0 MiB page-cache bloat**, **0.00% weight duplication**, and **100% bit-exact lossless `Q4_K` / `Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE v3 pair** (`.spine.gguf` + `.v2.stmoe`): **`21.17 GB` total** — byte-for-byte matching the upstream `Q4_K_M` GGUF with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`lmstudio-community/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3.6-35B-A3B-GGUF) (`Qwen3.6-35B-A3B-Q4_K_M.gguf`, Apache-2.0) from [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

---

## Why Qwen3.6-35B-A3B is the fastest 35B MoE on 8 GB RAM

- **Ultra-lean Resident Spine (`1.55 GiB`):** All `613` non-expert tensors stay in clean `CPU_REPACK` RAM, leaving **`~2.2 GiB`** for the hot-expert `BitplaneCache` (`16.2%` of all `10,240` experts pinned in RAM!) while still keeping **`2.91 GiB` free for the OS**.
- **Extreme cache hit rate (`81.5%` Base hit from `16.2%` cached!):** Tiny per-expert Base slabs (`0.945 MiB`) let StrataMoE pin `1,664` hot experts in RAM, slashing cold NVMe traffic down to just **`71.2 MiB/tok`** (`34.5 ms` I/O wait per token!).
- **100% Native 3-Plane Lossless Coverage (`120 / 120` tensors):** `100 × MSB-Q4_K` (`2.5 / 3.5 / 4.5 bpw`) + `20 × MSB-Q6_K` (`2.56 / 4.56 / 6.56 bpw`) — zero skipped experts, zero storage overhead.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`16.73 ± 0.80 t/s`** | **`7.45 ± 0.09 t/s`** | `3.14b` | **`81.5%`** *(16.2% cached)* | **`71.2 MiB`** (`-55%`) | **`0`** | `2,909 MiB` |
| **`bitaudit`** *(hybrid-safe adaptive fallback)* | **`16.69 ± 0.79 t/s`** | **`7.39 ± 0.07 t/s`** | `3.11b` | **`81.2%`** *(15.9% cached)* | **`72.6 MiB`** | **`0`** | `2,915 MiB` |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`16.25 ± 1.20 t/s`** | **`5.48 ± 0.12 t/s`** | `4.00b` | **`76.0%`** *(12.1% cached)* | `159.0 MiB` | **`0`** | `2,911 MiB` |

**Per-token latency breakdown (`adaptive` `tg64`, `135.8 ms/tok` = `7.45 t/s`):**
- Resident Spine (`1.55 GiB` hybrid recurrent/attention + shared expert + `lm_head`): `69.6 ms`
- Routed MoE AVX2 Bitplane Compute (all 8/8 experts/layer × 40 layers): `31.7 ms`
- Exposed NVMe `io_uring READV` Wait (`71.2 MiB/tok`): **`34.5 ms`**

---

## Which files?

Both files belong in the **same directory** (zero duplication — `21.17 GB` total, matching the upstream `Q4_K_M` GGUF):

1. **`Qwen3.6-35B-A3B-Q4_K_M.spine.gguf`** (`1.549 GiB` / `1.663 GB`) — Complete GGUF v3 header, tokenizer, embeddings, hybrid attention/recurrent layers, shared experts, norms, and routers (`613` tensors), tagged `stratamoe.spine_only = true`.
2. **`Qwen3.6-35B-A3B-Q4_K_M.v2.stmoe`** (`18.164 GiB` / `19.504 GB`) — All `40 × 256` routed experts (`120` tensors: `100 × MSB-Q4_K`, `20 × MSB-Q6_K`) pre-packed into 4 KiB-aligned lossless 3-plane bitplanes.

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
stratamoe pull Asystemoffields/Qwen3.6-35B-A3B-StrataMoE --dir ./models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 8192 --reserve 900

# Interactive terminal chat (100% lossless exact mode at 5.5 t/s!)
stratamoe run ./models/Qwen3.6-35B-A3B-Q4_K_M.spine.gguf \
  --preset exact --ctx 8192 --reserve 900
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
