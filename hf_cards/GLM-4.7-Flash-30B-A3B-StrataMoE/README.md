---
license: mit
base_model:
  - zai-org/GLM-4.7-Flash
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - glm4
  - glm
  - deepseek2
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
  - conversational
  - code-generation
  - reasoning
language:
  - en
  - zh
---

# GLM-4.7-Flash 30B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Zhipu's 30B-A3B frontier reasoning & coding MoE (`zai-org/GLM-4.7-Flash`, 29.94B total / 3B active, MIT license, `91.6` AIME 25 / `59.2` SWE-bench Verified)** at **3.0–3.3 tok/s decode (`11.84 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB of OS page-cache bloat**, **0.00% weight duplication**, and **100% bit-exact lossless `Q4_K` / `Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE v3 pair** (`.spine.gguf` + `.v2.stmoe`): **18.31 GB total** — byte-for-byte the exact same disk & download footprint as the upstream `Q4_K_M` GGUF, with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`unsloth/GLM-4.7-Flash-GGUF`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) (`GLM-4.7-Flash-Q4_K_M.gguf`, MIT) from [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)

---

## The model

**GLM-4.7-Flash** is Zhipu AI's MIT-licensed 30B-A3B Mixture-of-Experts model (**29.94B total / 3B active parameters**, **47 layers** — dense Layer 0 + **46 MoE layers × 64 routed experts, `top-4` active + shared expert**, **Multi-Head Latent Attention (MLA)** for compact KV cache, **131K context**).

- **Ultra-light Resident Spine (`1.44 GiB`):** Embeddings, dense Layer 0, MLA attention, norms, shared experts, and routers all fit cleanly in `CPU_REPACK` RAM with **`> 2.5 GiB` OS RAM still free** on an 8 GB laptop.
- **100% native 3-plane lossless coverage:** Every single routed expert tensor (`116 × Q4_K` + `22 × Q6_K` = `138 / 138` tensors) slices cleanly into progressive 3-plane bitplanes (`MSB-Q4_K` + `MSB-Q6_K`).
- **Strong reasoning & agentic benchmarks (upstream):** `91.6` AIME 25, `75.2` GPQA, `59.2` SWE-bench Verified, `79.5` τ²-Bench.

---

## Why this build (StrataMoE v3)

Instead of thrashing Linux `mmap` page cache on an 8 GB laptop, **StrataMoE v3** strips all `15.62 GiB` of routed experts out of the GGUF into a 4 KiB-aligned progressive bitplane container (`.v2.stmoe`) with **0.00% disk overhead**:

| Expert Tensor Format | Tensors | `Base` (`b=2`) | `+ P1` (`b=3`) | `+ P0` (`b=4`, Lossless) |
|---|---:|---|---|---|
| **`MSB-Q4_K`** (`gate/up/down`) | `116` | `2.5 bpw` (`10.48 dB` SNR) | `3.5 bpw` (`17.49 dB` SNR) | **`4.5 bpw` bit-exact `Q4_K`** (`err < 1e-4`) |
| **`MSB-Q6_K`** (`down` layers) | `22` | `2.56 bpw` (`10.15 dB` SNR) | `4.56 bpw` (`22.70 dB` SNR) | **`6.56 bpw` bit-exact `Q6_K`** (`err < 1e-4`) |

Combined with **Linux `io_uring` `READV` + `O_DIRECT`** (zero OS page-cache bloat), **`top_k`-normalized bitplane allocation** (calibrated specifically so `top-4` MoEs achieve full progressive savings!), **Dual-Pool Suffix-First `BitplaneCache`**, **zero-reread sparse-coalesced prefill**, and **`BitAudit` certified lossless rollback** (fully supported on GLM's MLA KV cache), GLM-4.7-Flash runs smoothly on 8 GB laptops without freezing the desktop.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`)

| Mode | `pp128` Prefill | `tg64` Decode | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM (`Swap` Δ) |
|---|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(0 skipped experts, `3.43b` avg)* | **`11.70 t/s`** | **`3.30 t/s`** | **`51.5%`** *(19.8% cached)* | **`348.8 MiB`** (`-23%`) | **`0`** | `2,530 MiB` (`0 MiB` swap Δ) |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`11.84 t/s`** | **`2.74 t/s`** | `46.1%` *(15.3% cached)* | `451.2 MiB` | **`0`** | `2,542 MiB` (`0 MiB` swap Δ) |

### 2. Real Interactive Coding (`llama-cli`, `--reasoning off --temp 0 --seed 42`)

| Mode | Prompt Prefill | Decode Speed | Base Hit | NVMe / tok | Audits / Fidelity | Free OS RAM |
|---|---:|---:|---:|---:|---|---:|
| **`adaptive`** | **`4.9 t/s`** | **`3.0 t/s`** | **`55.9%`** | `370.0 MiB` | `AvgBits=3.27b`, clean typed Python LRU cache | `2,555 MiB` |
| **`bitaudit`** *(margin-certified)* | **`5.0 t/s`** | **`2.6 t/s`** | `55.7%` | `390.3 MiB` | `Audit=17/129`, full MLA KV rollback verified | `2,526 MiB` |
| **`exact`** *(100% lossless)* | **`5.0 t/s`** | **`2.3 t/s`** | `49.2%` | `520.3 MiB` | 100% bit-exact `Q4_K`/`Q6_K` | `2,585 MiB` |

---

## Which files?

Both files belong in the **same directory** (zero duplication — total size is `18.31 GB`):

1. **`GLM-4.7-Flash-Q4_K_M.spine.gguf`** (`1.437 GiB` / `1.542 GB`) — Complete GGUF v3 header, tokenizer, embeddings, dense Layer 0, MLA attention, norms, shared experts, and routers (`706` tensors), tagged `stratamoe.spine_only = true`.
2. **`GLM-4.7-Flash-Q4_K_M.v2.stmoe`** (`15.618 GiB` / `16.770 GB`) — All `46 × 64` routed experts (`138` tensors: `116 × MSB-Q4_K`, `22 × MSB-Q6_K`) pre-packed into 4 KiB-aligned lossless 3-plane bitplanes.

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
stratamoe pull Asystemoffields/GLM-4.7-Flash-30B-A3B-StrataMoE --dir ./models
```

### 3. Chat or serve locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/GLM-4.7-Flash-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 8192 --reserve 900 --temp 0.7 --top-p 0.95

# Or margin-certified lossless BitAudit mode in CLI
stratamoe run ./models/GLM-4.7-Flash-Q4_K_M.spine.gguf \
  --preset bitaudit --ctx 8192 --reserve 900
```

> **Tip for 16 GB+ laptops:** leave `--cache auto` — StrataMoE automatically expands Pool A + Pool B to cache >60% of the 64 experts per layer in RAM, pushing decode well past **`10–18+ tok/s`**!

---

## Footprint & integrity

| File | Exact Bytes | Size | SHA-256 |
|---|---:|---:|---|
| `GLM-4.7-Flash-Q4_K_M.spine.gguf` | `1,542,463,872` | `1.437 GiB` (`1.542 GB`) | `54cc692c7f1f3a4b1cf57ad232bed4a6139d1f8c08fbc090332d2a033490d712` |
| `GLM-4.7-Flash-Q4_K_M.v2.stmoe` | `16,769,900,544` | `15.618 GiB` (`16.770 GB`) | `fde375284764442a868e1308cf818ce1e4bcf4e655d8d470536bf054e8217e68` |
| **Total bundle** | **`18,312,364,416`** | **`17.055 GiB` (`18.312 GB`)** | **0.00% expert duplication vs upstream `18.31 GB` GGUF!** |

- **Spine tensors:** `706` (including dense Layer 0, exact bytes from `unsloth/GLM-4.7-Flash-GGUF`)
- **Routed expert tensors:** `138` (`46 × [gate, up, down]`, `64` experts/layer, `116 × MSB-Q4_K` + `22 × MSB-Q6_K`, 100% 3-plane lossless)
- **Verified against:** StrataMoE v3 (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash)
- **Source GGUF:** [https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF)
- **License:** MIT (matching upstream `zai-org/GLM-4.7-Flash`).
