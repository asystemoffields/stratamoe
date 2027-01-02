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
  - windows
  - macos
  - apple-silicon
  - local-llm
language:
  - en
---

# Qwen3-Coder-Next 80B-A3B · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Alibaba's 80B frontier coding MoE (`Qwen/Qwen3-Coder-Next`, `79.67B` total / `3B` active, 512 experts/layer, 256K context, Apache-2.0)** locally at **`2.96–4.40 tok/s` decode (`8.96 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — with pre-built bundles for **Windows 10/11 (Vulkan GPU, AVX2, & Celeron/Pentium compat)**, **macOS Apple Silicon (embedded Metal + NEON)**, and **Linux (Vulkan GPU, `x86_64`, & `ARM64`)**, **`~3 GiB` RAM still free for your OS**, **0 MiB page-cache bloat**, **0.00% disk duplication** (`+65 KB` across `48.53 GB`), and **100% bit-exact lossless `Q4_K`/`Q6_K` reconstruction**.

This repository ships the **zero-duplication StrataMoE bundle** (`.spine.gguf` + `.v2.stmoe` in a single `< 50 GB` file): **`48.53 GB` total** — matching the upstream `Q4_K_M` GGUF footprint with **zero local repacking wait**.

- **Pre-built releases (`v0.5.0`, no compiler needed — incl. Vulkan GPU & Metal):** [github.com/asystemoffields/stratamoe/releases/tag/v0.5.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.5.0)
- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`unsloth/Qwen3-Coder-Next-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) (`Qwen3-Coder-Next-Q4_K_M.gguf`, Apache-2.0) from [`Qwen/Qwen3-Coder-Next`](https://huggingface.co/Qwen/Qwen3-Coder-Next)

---

## Why choose this model?

When **code quality, architectural reasoning, and multi-file refactoring depth** matter more than maximum tok/s — and you want an 80B coding heavyweight running locally without a multi-GPU rig:

- **Direct non-thinking 80B coder:** `Qwen3-Coder-Next` packs `79.67B` parameters across `48` layers (`512` routed experts/layer, `top-10` active + shared expert) with direct code output — no waiting through long `<think>` traces before code starts streaming.
- **Surprisingly tiny `1.60 GiB` Resident Spine:** `36` of its `48` layers use constant-memory O(1) Gated DeltaNet state and only `12` layers hold 2-head Gated Attention KV cache. That leaves **`~3 GiB` free for your OS** on an 8 GB laptop and lets you push **`32K–64K+` context** with `--kv-type q4_0` for multi-file coding sessions.
- **Built for local coding agents:** Drop straight into **`stratamoe serve --agent`** (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` for **Claude Code**), **`stratamoe code`** (built-in terminal coding agent), or IDE extensions like Continue and Cline. Add `--spec ngram` (`0 MiB` extra RAM) to accelerate code edits and refactoring.
- **Huge scaling on 16–32 GB RAM & 4–8 GB VRAM:** On 8 GB RAM it already achieves a `68.8%` Base cache hit rate from just `5.3%` of experts cached (`4.40 t/s`). Give it **16–32 GB RAM** or a **4–8 GB VRAM GPU** (`--ngl auto` moves the `1.60 GiB` Spine + KV to VRAM) and `--cache auto` expands into free RAM to cache `25–60%` of experts, pushing decode to **`8–15+ tok/s`** on an 80B model.

> **Comparing the collection:** Need `2×` faster interactive decode or a smaller `21.2 GB` download? Try [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE) (`8.75 t/s` on 8 GB). Want a next-gen Qwen4 agent fine-tune with built-in `MTP-3`? Try [Kvark-Sparkle-2.2-35B](https://huggingface.co/Asystemoffields/Kvark-Sparkle-2.2-35B-A3B-StrataMoE).

---

## How StrataMoE runs an 80B model in 8 GB RAM

Standard `llama.cpp` `mmap` cannot run a `48.53 GB` GGUF on an 8 GB laptop without thrashing kernel page cache and locking up the OS. **StrataMoE** strips all `43.59 GiB` of routed experts (`144 / 144` tensors) into a 4 KiB-aligned progressive bitplane container (`.v2.stmoe`) with **0.00% storage overhead**:

| Expert Tensor Format | Tensors | `Base` (`b=2`) | `+ P1` (`b=3`) | `+ P0` (`b=4`, Lossless) |
|---|---:|---|---|---|
| **`MSB-Q4_K`** (`gate/up/down`) | `120` | `2.5 bpw` (`10.48 dB` SNR) | `3.5 bpw` (`17.49 dB` SNR) | **`4.5 bpw` bit-exact `Q4_K`** (`err < 1e-4`) |
| **`MSB-Q6_K`** (`down` layers) | `24` | `2.56 bpw` (`10.15 dB` SNR) | `4.56 bpw` (`22.70 dB` SNR) | **`6.56 bpw` bit-exact `Q6_K`** (`err < 1e-4`) |

At runtime, **direct OS-bypass storage I/O** (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS) keeps the OS page cache untouched, a **Dual-Pool Suffix-First `BitplaneCache`** exploits MoE power-law skew (`5.3%` cached → `68.8%` Base hit rate), **zero-reread sparse-coalesced prefill** reads active experts once per prompt, and the **Elastic OS Memory Governor** yields RAM immediately under desktop pressure.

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
./stratamoe pull Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE --dir .\models
```

### 3. Run or serve an 80B coding agent locally (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/Qwen3-Coder-Next-Q4_K_M.spine.gguf \
  --preset adaptive --agent --ctx 32768 --kv-type q4_0 --reserve 900 --temp 0.6 --top-p 0.95

# Launch StrataCode (built-in Claude-Code-style terminal coding agent) against the running server:
./stratamoe code --workspace /path/to/your/repo

# Or 100% bit-exact lossless Q4_K/Q6_K in CLI (+ zero-RAM --spec ngram for faster code edits)
./stratamoe run ./models/Qwen3-Coder-Next-Q4_K_M.spine.gguf \
  --preset exact --spec ngram --ctx 16384 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\Qwen3-Coder-Next-Q4_K_M.spine.gguf --preset adaptive --agent --ctx 32768 --kv-type q4_0
```

---

## Footprint & integrity

| File | Exact Bytes | Size | SHA-256 |
|---|---:|---:|---|
| `Qwen3-Coder-Next-Q4_K_M.spine.gguf` | `1,719,887,968` | `1.602 GiB` (`1.720 GB`) | `358d53a8d482b07e18de7fc991a327672dcb1f5ff0b9bd0e2fade80c03e153b0` |
| `Qwen3-Coder-Next-Q4_K_M.v2.stmoe` | `46,808,498,176` | `43.594 GiB` (`46.808 GB`) | `4776148da9827574cd0b292aaa3fe68db743f95b722d6ea919ee008b827cbbf4` |
| **Total bundle** | **`48,528,386,144`** | **`45.196 GiB` (`48.528 GB`)** | **+0.0001% vs upstream `48,528,320,544` B GGUF (0% dup!)** |

- **Spine tensors:** `699` (exact bytes from `unsloth/Qwen3-Coder-Next-GGUF`)
- **Routed expert tensors:** `144` (`48 × [gate, up, down]`, `512` experts/layer, `120 × MSB-Q4_K` + `24 × MSB-Q6_K`, 100% 3-plane lossless)
- **Verified against:** StrataMoE v3+ (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)
- **Source GGUF:** [https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF)
- **License:** Apache-2.0 (matching upstream `Qwen/Qwen3-Coder-Next`).
