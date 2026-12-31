---
license: other
license_name: deepseek
license_link: https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct/blob/main/LICENSE
base_model:
  - deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - deepseek
  - deepseek2
  - coding
  - code-generation
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
language:
  - en
  - zh
---

# DeepSeek-Coder-V2-Lite-Instruct 16B-A2.4B · StrataMoE Zero-Duplication Bundle

Run **DeepSeek's 16B coding MoE (`deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct`, `15.71B` total / `2.4B` active, Multi-head Latent Attention, 128K context)** at **4.76–5.97 tok/s decode (`17.37 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB of OS page-cache bloat**, **0 MiB swap growth**, **0.00% weight duplication**, and **100% bit-exact lossless `Q4_K`/`Q5_0`/`Q8_0` reconstruction**.

This repository ships the **zero-duplication StrataMoE v3 pair** (`.spine.gguf` + `.v2.stmoe`): **`10.36 GB` total** — matching the upstream `Q4_K_M` GGUF with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF`](https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF) (`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`) from [`deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct`](https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct)

---

## The model

**DeepSeek-Coder-V2-Lite-Instruct** is DeepSeek-AI's lightweight sparse MoE coding model (**15.71B total / 2.4B active parameters**, **27 layers**: Layer 0 dense + 26 MoE layers with **64 routed experts (`top-6`) + 2 shared experts**, **Multi-head Latent Attention (MLA)**, **128K context**, 338 programming languages):

- **Ultra-lean Resident Spine (`0.78 GiB`):** Layer 0 dense FFN, all 27 MLA attention layers, shared experts, routers, norms, and embeddings fit in just `799 MiB` of `CPU_REPACK` RAM — leaving **`~2.3 GiB`** for the hot-expert `BitplaneCache` (`21.5%` of all experts pinned in RAM!) plus **`~2.5+ GiB`** free for the OS on an 8 GB laptop.
- **Universal v3 Mixed-Quant Container:** Handles DeepSeek-V2's mixed expert quantization seamlessly — `52 × Q4_K` tensors (`gate`/`up`) in lossless 3-plane `MSB-Q4_K` bitplanes (`2.5 / 3.5 / 4.5 bpw`) + `14 × Q5_0` and `12 × Q8_0` (`down` projections) in bit-exact lossless `RAW` streaming.
- **True `bitaudit` Logit-Margin Certification:** Because MLA uses standard rewindable KV cache, `--preset bitaudit` certifies lossless top-1 tokens dynamically (`95.7%` single-pass certified on real coding prompts!).

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM (`Swap` Δ) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`17.37 ± 0.80 t/s`** | **`5.97 ± 0.50 t/s`** | `3.29b` | **`56.9%`** *(21.5% cached)* | **`260.7 MiB`** (`-32%`) | **`0`** | `2,417 MiB` (`0 MiB` swap Δ) |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`17.36 ± 0.47 t/s`** | **`4.76 ± 0.31 t/s`** | `4.00b` | `50.5%` *(16.6% cached)* | `384.2 MiB` | **`0`** | `2,856 MiB` (`0 MiB` swap Δ) |
| **`bitaudit`** *(logit-margin certified lossless)* | **`17.21 ± 0.81 t/s`** | `3.34 ± 0.01 t/s` *(random bench)* / **`3.7+ t/s`** *(real code)* | `2.85b` *(code)* | `63.2%` *(21.5% cached)* | `257.0 MiB` | **`0`** | `2,439 MiB` (`0 MiB` swap Δ) |

### 2. Real Interactive Coding (`llama-cli`, `--preset bitaudit --temp 0 --seed 1`)

- **Binary tree height-balance function (`160` toks):** **`7.4 t/s` prefill | `3.7 t/s` decode**, `Audit=7/161` (`95.7%` single-pass certified lossless at `2.85b` avg), `GovShrinks=0`, **`0 MiB` swap growth**.

---

## Which files?

Both files belong in the **same directory** (zero duplication — `10.36 GB` total, matching the upstream `Q4_K_M` GGUF):

1. **`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.spine.gguf`** (`0.780 GiB` / `0.837 GB`) — Complete GGUF v3 header, tokenizer, embeddings, Layer 0 dense FFN, MLA attention, shared experts, norms, and routers (`299` tensors), tagged `stratamoe.spine_only = true`.
2. **`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.v2.stmoe`** (`8.873 GiB` / `9.527 GB`) — All `26 × 64` routed experts (`78` tensors: `52 × MSB-Q4_K`, `14 × Q5_0`, `12 × Q8_0`) pre-packed into a 4 KiB-aligned StrataMoE v3 container.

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
stratamoe pull Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE --dir ./models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.spine.gguf \
  --preset adaptive --ctx 8192 --reserve 900

# Interactive terminal chat (certified lossless bitaudit or 100% exact)
stratamoe run ./models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.spine.gguf \
  --preset bitaudit --ctx 8192 --reserve 900
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.spine.gguf` | `837,055,264 B` (`0.780 GiB`) | `60aaee72c248002e57cdb2b57dca749b33a87772fe97dd5950528f761e7d87b7` |
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.v2.stmoe` | `9,527,377,920 B` (`8.873 GiB`) | `7be128e05537044379318fe813dbbdbef5adc6245fb8034a3af336c13952f026` |

## License & Attribution

- Model weights: **DeepSeek Model License** (original model by DeepSeek-AI: [`deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct`](https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct); GGUF conversion by [`bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF`](https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF)).
- StrataMoE container repacking & runtime: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
