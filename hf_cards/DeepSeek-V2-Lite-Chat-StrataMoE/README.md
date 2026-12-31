---
license: other
license_name: deepseek
license_link: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/LICENSE
base_model:
  - deepseek-ai/DeepSeek-V2-Lite-Chat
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
  - chat
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
language:
  - en
  - zh
---

# DeepSeek-V2-Lite-Chat 16B-A2.4B · StrataMoE Zero-Duplication Bundle

Run **DeepSeek's 16B conversational MoE (`deepseek-ai/DeepSeek-V2-Lite-Chat`, `15.71B` total / `2.4B` active, Multi-head Latent Attention, 32K context)** at **4.10–5.28 tok/s decode (`18.52 tok/s` prefill)** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB of OS page-cache bloat**, **0 MiB swap growth**, **0.00% weight duplication**, and **100% bit-exact lossless `Q4_K`/`Q5_0`/`Q8_0` reconstruction**.

This repository ships the **zero-duplication StrataMoE v3 pair** (`.spine.gguf` + `.v2.stmoe`): **`10.36 GB` total** — matching the upstream `Q4_K_M` GGUF with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`mradermacher/DeepSeek-V2-Lite-Chat-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF) (`DeepSeek-V2-Lite-Chat.Q4_K_M.gguf`) from [`deepseek-ai/DeepSeek-V2-Lite-Chat`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat)

---

## The model

**DeepSeek-V2-Lite-Chat** is DeepSeek-AI's general-purpose lightweight sparse MoE (**15.71B total / 2.4B active parameters**, **27 layers**: Layer 0 dense + 26 MoE layers with **64 routed experts (`top-6`) + 2 shared experts**, **Multi-head Latent Attention (MLA)**):

- **Ultra-lean Resident Spine (`0.78 GiB`):** Layer 0 dense FFN, all 27 MLA attention layers, shared experts, routers, norms, and embeddings fit in just `799 MiB` of `CPU_REPACK` RAM — leaving **`~2.3 GiB`** for the hot-expert `BitplaneCache` (`21.5%` of all experts pinned in RAM!) plus **`~2.7–3.1 GiB`** free for the OS on an 8 GB laptop.
- **Universal v3 Mixed-Quant Container:** Handles DeepSeek-V2's mixed expert quantization seamlessly — `52 × Q4_K` tensors (`gate`/`up`) in lossless 3-plane `MSB-Q4_K` bitplanes (`2.5 / 3.5 / 4.5 bpw`) + `14 × Q5_0` and `12 × Q8_0` (`down` projections) in bit-exact lossless `RAW` streaming.
- **True `bitaudit` Logit-Margin Certification:** Full MLA KV-cache rewind support certifies lossless top-1 tokens dynamically.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured live on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux, `-t 6 -ctk q8_0 -ctv q8_0 --reserve 900`):

### 1. Official `llama-bench` (`pp128` + `tg64`, `r=2`)

| Mode | `pp128` Prefill | `tg64` Decode | Avg Bits | Base Hit (from Cache %) | NVMe Read / tok | GovShrinks | Free OS RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`adaptive`** *(recommended, 0 skipped experts)* | **`18.50 ± 1.68 t/s`** | **`5.28 ± 0.70 t/s`** | `3.30b` | **`55.7%`** *(21.5% cached)* | **`257.7 MiB`** (`-33%`) | **`0`** | `2,694 MiB` |
| **`exact`** *(100% bit-exact lossless `4.00b`)* | **`18.26 ± 1.51 t/s`** | **`4.10 ± 0.52 t/s`** | `4.00b` | `48.9%` *(16.6% cached)* | `384.5 MiB` | **`0`** | `3,143 MiB` |
| **`bitaudit`** *(logit-margin certified lossless)* | **`18.52 ± 1.80 t/s`** | `3.03 ± 0.22 t/s` *(random bench)* | `3.17b` *(chat)* | `62.2%` *(21.5% cached)* | `255.0 MiB` | **`0`** | `2,726 MiB` |

---

## Which files?

Both files belong in the **same directory** (zero duplication — `10.36 GB` total, matching the upstream `Q4_K_M` GGUF):

1. **`DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf`** (`0.780 GiB` / `0.837 GB`) — Complete GGUF v3 header, tokenizer, embeddings, Layer 0 dense FFN, MLA attention, shared experts, norms, and routers (`299` tensors), tagged `stratamoe.spine_only = true`.
2. **`DeepSeek-V2-Lite-Chat.Q4_K_M.v2.stmoe`** (`8.873 GiB` / `9.527 GB`) — All `26 × 64` routed experts (`78` tensors: `52 × MSB-Q4_K`, `14 × Q5_0`, `12 × Q8_0`) pre-packed into a 4 KiB-aligned StrataMoE v3 container.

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
stratamoe pull Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE --dir ./models
```

### 3. Run or serve locally (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf \
  --preset adaptive --ctx 8192 --reserve 900

# Interactive terminal chat (certified lossless bitaudit or 100% exact)
stratamoe run ./models/DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf \
  --preset bitaudit --ctx 8192 --reserve 900
```

---

## File integrity (SHA-256)

| File | Size | SHA-256 |
|---|---:|---|
| `DeepSeek-V2-Lite-Chat.Q4_K_M.spine.gguf` | `837,055,264 B` (`0.780 GiB`) | `15cbd77f12870f111c426a439a362c8cd99f6dfbc4726edb83ee8cd438fe0055` |
| `DeepSeek-V2-Lite-Chat.Q4_K_M.v2.stmoe` | `9,527,377,920 B` (`8.873 GiB`) | `3aaf94bac656932d9303245ff1b2cf2d3151a964f6ddbccf43f9b1e23d3ced5a` |

## License & Attribution

- Model weights: **DeepSeek Model License** (original model by DeepSeek-AI: [`deepseek-ai/DeepSeek-V2-Lite-Chat`](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat); GGUF conversion by [`mradermacher/DeepSeek-V2-Lite-Chat-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V2-Lite-Chat-GGUF)).
- StrataMoE container repacking & runtime: **MIT** ([github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)).
