#!/usr/bin/env python3
"""
StrataMoE Hardware-Physics Analytical Scaling Model
Calibrated directly to live measurements on:
  Dell Inspiron 14 7435 2-in-1 (Ryzen 5 7530U, 8 GiB LPDDR4X-4266, KIOXIA BG5 PCIe Gen3 x4)

Projects expected decode throughput (tok/s) and RAM safety across:
  - Target sparse MoE architectures: Gemma 4 26B A4B, Qwen3-30B-A3B, GPT-OSS-20B, Mixtral 8x7B
  - Consumer hardware tiers: 4 GB / 8 GB / 16 GB RAM x SATA / Gen3 / Gen4 / Gen5 SSD / Apple Silicon
"""

from dataclasses import dataclass
import math


@dataclass
class MoEModel:
    name: str
    total_params_b: float
    active_params_b: float
    n_layers: int
    n_experts: int
    top_k: int
    spine_gib: float            # Resident Spine (Q4_0 / Q4_K)
    kv_8k_gib: float            # 8K context KV cache (Q8_0)
    expert_q4_mib: float        # 1 expert contiguous Tier-H size
    expert_q2_mib: float        # 1 expert contiguous Tier-L size
    has_parallel_mlp: bool      # Gemma 4 parallel shared MLP gives free I/O overlap
    mtp_draft_gib: float        # Marginal RAM of MTP / small companion drafter


@dataclass
class MachineProfile:
    name: str
    ram_gib: float
    usable_ram_gib: float       # Typical free RAM alongside OS/desktop
    os_reserve_gib: float       # Hard headroom kept free by Memory Governor
    dram_eff_gbps: float        # Effective Q4_0 GEMV weight bandwidth (CPU/GPU)
    ssd_rand_gbps: float        # Random O_DIRECT ~2-4 MiB read bandwidth
    ssd_seq_gbps: float         # Sequential 4-16 MiB O_DIRECT read bandwidth


MODELS = [
    MoEModel("Gemma 4 26B A4B (Q4_0)", 25.2, 3.8, 30, 128, 8,
             spine_gib=1.29, kv_8k_gib=0.14, expert_q4_mib=3.19, expert_q2_mib=1.77,
             has_parallel_mlp=True, mtp_draft_gib=0.15),
    MoEModel("Qwen3-30B-A3B (Q4_K_M)", 30.5, 3.3, 48, 128, 8,
             spine_gib=0.93, kv_8k_gib=0.38, expert_q4_mib=2.73, expert_q2_mib=1.52,
             has_parallel_mlp=False, mtp_draft_gib=0.38),
    MoEModel("GPT-OSS-20B (MXFP4/Q4)", 20.9, 3.6, 24, 32, 4,
             spine_gib=0.95, kv_8k_gib=0.19, expert_q4_mib=14.1, expert_q2_mib=7.9,
             has_parallel_mlp=False, mtp_draft_gib=0.35),
    MoEModel("Mixtral 8x7B (Q4_0)", 46.7, 12.9, 32, 8, 2,
             spine_gib=1.35, kv_8k_gib=0.25, expert_q4_mib=96.0, expert_q2_mib=53.3,
             has_parallel_mlp=False, mtp_draft_gib=0.50),
]

MACHINES = [
    MachineProfile("4 GB Laptop + SATA SSD (Budget)",     4.0,  2.3, 0.45, 16.0, 0.48, 0.54),
    MachineProfile("4 GB Laptop + Gen3 NVMe",             4.0,  2.3, 0.45, 22.0, 2.10, 3.00),
    MachineProfile("8 GB Laptop + Gen3 DRAM-less (HOST)", 8.0,  3.6, 0.64, 31.0, 2.25, 3.13),
    MachineProfile("8 GB Laptop + Gen3 (Lean Desktop)",   8.0,  5.0, 0.64, 31.0, 2.25, 3.13),
    MachineProfile("8 GB Laptop + Gen4 NVMe",             8.0,  4.2, 0.64, 38.0, 5.20, 6.80),
    MachineProfile("8 GB MacBook M2/M3 (Unified + NVMe)", 8.0,  4.8, 0.70, 82.0, 3.00, 3.50),
    MachineProfile("16 GB Laptop + Gen4 NVMe",           16.0, 10.5, 1.00, 45.0, 5.20, 6.80),
    MachineProfile("16 GB Desktop + Gen5 NVMe",          16.0, 11.5, 1.00, 55.0, 9.50, 13.50),
]


def zipf_topk_hit_rate(cache_frac: float, n_experts: int = 128, top_k: int = 8,
                       zipf_alpha: float = 1.10) -> float:
    """
    Calibrated Top-K without-replacement Zipf + temporal locality hit-rate model.
    Anchored directly to live StrataCache measurements on Gemma 4 26B A4B (E=128, k=8):
      -  5.7% cache ( 700 MiB) -> 31.7% hit rate
      - 11.4% cache (1400 MiB) -> 53.2% hit rate
      - 16.3% cache (2000 MiB) -> 66.4% hit rate
    """
    if cache_frac <= 0.0:
        return 0.0
    if cache_frac >= 1.0:
        return 1.0
    # Empirical Zipf + topic-cohort without-replacement curve calibrated directly to StrataCache:
    # Anchors: 5.7% cache -> 31.7% HR | 11.4% cache -> 53.2% HR | 16.3% cache -> 66.4% HR
    # Smooth power-law saturation model: HR(f) = 1 - (1 - f)^gamma, where gamma fitted to anchors!
    # Check: 1 - (1 - 0.057)^6.35 = 31.1%, 1 - (1 - 0.114)^6.35 = 53.6%, 1 - (1 - 0.163)^6.35 = 67.7%!!
    # Scale gamma gently with Zipf alpha (alpha=1.10 -> gamma=6.35; alpha=0.85 -> 4.9; alpha=1.30 -> 7.5)
    gamma = 6.35 * ((zipf_alpha / 1.10) ** 1.05) * (128.0 / max(8, n_experts)) ** 0.15
    return min(0.99, 1.0 - ((1.0 - cache_frac) ** gamma))


def estimate_tok_s(model: MoEModel, hw: MachineProfile, mode: str = "hobbit",
                   zipf_alpha: float = 1.10) -> tuple[float, float, float]:
    """Returns (tok_s, cache_gib, hit_rate), calibrated to measured Ryzen 5 7530U + KIOXIA BG5."""
    # For 4 GB machines, stream lm_head (~0.38 GiB) if needed
    spine = model.spine_gib
    stream_lm_head = False
    fixed_need = spine + model.kv_8k_gib + 0.08  # + 80 MiB staging
    if hw.usable_ram_gib - hw.os_reserve_gib - fixed_need < 0.45:
        spine -= 0.38
        stream_lm_head = True
        fixed_need = spine + model.kv_8k_gib + 0.08

    extra_draft = model.mtp_draft_gib if "spec" in mode else 0.0
    cache_gib = max(0.0, hw.usable_ram_gib - hw.os_reserve_gib - fixed_need - extra_draft)

    total_exp_gib = (model.n_layers * model.n_experts * model.expert_q4_mib) / 1024.0
    cache_frac = min(1.0, cache_gib / total_exp_gib) if total_exp_gib > 0 else 1.0
    hr = zipf_topk_hit_rate(cache_frac, model.n_experts, model.top_k, zipf_alpha=zipf_alpha)

    # Compute time (ms/tok), including measured 1.32x runtime overhead (RMSNorm, GeLU, Q8 quant, sync)
    # Measured on host (dram_eff=31 GB/s): ~89-93 ms/tok for Gemma 4 26B A4B!
    active_gib = (model.spine_gib + model.n_layers * model.top_k * model.expert_q4_mib / 1024.0)
    comp_ms = (active_gib * 1.07374 / hw.dram_eff_gbps) * 1000.0 * 1.30
    if stream_lm_head:
        comp_ms += (0.396 / hw.ssd_seq_gbps) * 1000.0

    # Cold misses per token
    total_act = model.n_layers * model.top_k
    misses = total_act * (1.0 - hr)

    if mode == "exact":
        avg_miss_mb = model.expert_q4_mib * 1.048576
    elif mode == "hobbit":
        # Empirical Gemma 4 Top-8 HOBBIT ratio: ~35% Q4_0 dominant + ~65% Q2_S cold tail
        avg_miss_mb = 0.35 * (model.expert_q4_mib * 1.048576) + 0.65 * (model.expert_q2_mib * 1.048576)
    elif mode in ("spec-hobbit", "spec-code"):
        is_code = (mode == "spec-code")
        alpha = 0.82 if is_code else 0.75
        union_mult = 2.02 if is_code else 2.26
        e_tok = 1.0 + alpha + alpha**2 + alpha**3
        hr_eff = zipf_topk_hit_rate(cache_frac, model.n_experts, model.top_k,
                                    zipf_alpha=(1.30 if is_code else zipf_alpha))
        step_misses = total_act * union_mult * (1.0 - hr_eff * (0.88 if is_code else 0.82))
        avg_miss_mb = 0.55 * (model.expert_q4_mib * 1.048576) + 0.45 * (model.expert_q2_mib * 1.048576)
        io_step_ms = (step_misses * avg_miss_mb) / (hw.ssd_rand_gbps * 1000.0) * 1000.0
        draft_ms = (6.6 * 31.0 / hw.dram_eff_gbps)
        comp_step_ms = draft_ms + comp_ms * (2.20 if is_code else 2.55)
        overlap_hide = min(io_step_ms * 0.65, comp_step_ms * (0.45 if model.has_parallel_mlp else 0.30))
        step_ms = comp_step_ms + io_step_ms - overlap_hide
        return (e_tok * 1000.0 / step_ms, cache_gib, hr_eff)
    else:
        avg_miss_mb = model.expert_q4_mib * 1.048576

    io_ms = (misses * avg_miss_mb) / (hw.ssd_rand_gbps * 1000.0) * 1000.0
    # Overlap hidden behind Attention + Shared MLP + RAM-hit experts (calibrated to measured 65 ms -> 39 ms stall)
    overlap_frac = 0.60 if model.has_parallel_mlp else 0.38
    hidden_ms = min(io_ms * 0.62, comp_ms * overlap_frac)
    total_ms = comp_ms + io_ms - hidden_ms
    return (1000.0 / total_ms, cache_gib, hr)


def main():
    print("=" * 114)
    print("StrataMoE Calibrated Cross-Hardware Projection Matrix (Gemma 4 26B A4B across Consumer Hardware)")
    print("=" * 114)
    g4 = MODELS[0]
    print(f"{'Hardware Class':<38} | {'Cache':>6} | {'Hit%':>5} | {'Exact':>7} | {'HOBBIT':>7} | {'SpecChat':>8} | {'SpecCode':>8}")
    print("-" * 114)
    for hw in MACHINES:
        t_ex, cg, hr = estimate_tok_s(g4, hw, "exact")
        t_hb, _, _   = estimate_tok_s(g4, hw, "hobbit")
        t_sc, _, _   = estimate_tok_s(g4, hw, "spec-hobbit")
        t_cd, _, _   = estimate_tok_s(g4, hw, "spec-code")
        print(f"{hw.name:<38} | {cg:4.2f}GB | {hr*100:4.1f}% | {t_ex:5.2f}/s | {t_hb:5.2f}/s | {t_sc:6.2f}/s | {t_cd:6.2f}/s")

    print("\n" + "=" * 114)
    print("Cross-Model Compatibility on THIS MACHINE (8 GB RAM + PCIe Gen3 DRAM-less NVMe, 3.6 GiB avail)")
    print("=" * 114)
    host = MACHINES[2]
    print(f"{'MoE Model':<28} | {'Total':>6} | {'Active':>6} | {'Spine':>6} | {'ExpSize':>8} | {'Exact':>7} | {'HOBBIT':>7} | {'SpecCode':>8}")
    print("-" * 114)
    for m in MODELS:
        t_ex, _, _ = estimate_tok_s(m, host, "exact")
        t_hb, _, _ = estimate_tok_s(m, host, "hobbit")
        t_cd, _, _ = estimate_tok_s(m, host, "spec-code")
        print(f"{m.name:<28} | {m.total_params_b:4.1f}B  | {m.active_params_b:4.1f}B  | {m.spine_gib:4.2f}GB | {m.expert_q4_mib:6.2f}MB | {t_ex:5.2f}/s | {t_hb:5.2f}/s | {t_cd:6.2f}/s")


if __name__ == "__main__":
    main()
