#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="/data/.stratamoe_bench_tmp"
MODEL="$TMP_DIR/gemma4_26b_a4b_full.stmoe"
LOG="$ROOT/bench/benchmark_results.txt"

mkdir -p "$TMP_DIR" "$ROOT/bench"

# Remove previous 2 GiB microbench file to keep /data tidy
rm -f "$TMP_DIR/nvme_test.bin"

echo "========================================================================" | tee "$LOG"
echo "StrataMoE Full-Scale Gemma 4 26B A4B Live Hardware Benchmark Suite" | tee -a "$LOG"
echo "Date: $(date -Is)" | tee -a "$LOG"
echo "Host: $(uname -a)" | tee -a "$LOG"
echo "========================================================================" | tee -a "$LOG"

if [ ! -f "$MODEL" ]; then
  echo -e "\n>>> Generating full-scale 30-layer Gemma 4 26B A4B exact-geometry .stmoe (Tier-H Q4_0 + Tier-L Q2_S)..." | tee -a "$LOG"
  "$ROOT/bin/stmoe_pack" gen-gemma4-26b "$MODEL" | tee -a "$LOG"
fi
ls -lh "$MODEL" | tee -a "$LOG"

run_case() {
  local desc="$1"
  shift
  echo -e "\n------------------------------------------------------------------------" | tee -a "$LOG"
  echo "CASE: $desc" | tee -a "$LOG"
  "$ROOT/bin/stratamoe_engine" --model "$MODEL" "$@" | tee -a "$LOG"
}

# 1. Baselines (on full 13.5+ GiB model)
run_case "1. Baseline: mmap MADV_NORMAL (llama.cpp default style)" \
  --mode baseline-mmap --profile realistic --warmup 3 --tokens 12 --threads 6

run_case "2. Baseline: Uncached O_DIRECT GGUF split-read layout" \
  --mode direct-gguf-split --profile realistic --warmup 0 --tokens 10 --threads 6

# 2. Incremental StrataMoE Ablations (realistic profile, 1.4 GiB live cache keeping OS desktop safe!)
run_case "3. StrataMoE Stage 1: Contiguous .stmoe + io_uring O_DIRECT + Parallel MLP Overlap (No Cache)" \
  --mode strata-io --profile realistic --warmup 2 --tokens 12 --threads 6

run_case "4. StrataMoE Stage 2: + Global Non-Uniform StrataCache (1400 MiB) + Memory Governor" \
  --mode strata-cache --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 30 --threads 6

run_case "5. StrataMoE Stage 3: + Cross-Layer Lookahead Prefetch (Self-Tuning Precision Guard)" \
  --mode strata-prefetch --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 30 --threads 6

run_case "6. StrataMoE Stage 4: + HOBBIT Mixed-Precision Cold Tail (Q4_0 Hot + Q2_S Cold Tail)" \
  --mode strata-hobbit --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 30 --threads 6

run_case "7. StrataMoE Stage 5: + Conservative Beta-Tail Skip (Turbo Mode)" \
  --mode strata-turbo --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 30 --threads 6

run_case "8. StrataMoE Stage 6a: + Speculative B=4 Batched Verify (Lossless Exact Q4_0, 153 MiB MTP)" \
  --mode strata-spec-exact --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 24 --tokens 36 --threads 6

run_case "9. StrataMoE Stage 6b: + Speculative B=4 Batched Verify + HOBBIT Cold Tail (153 MiB MTP)" \
  --mode strata-spec-hobbit --profile realistic --cache-mb 1400 --os-reserve-mb 640 --warmup 24 --tokens 36 --threads 6

# 3. Routing Locality Sensitivity Sweep (Pessimistic vs Realistic vs Specialized)
run_case "10. Sensitivity: Pessimistic routing (weak Zipf 0.85) — HOBBIT decode" \
  --mode strata-hobbit --profile pessimistic --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 25 --threads 6

run_case "11. Sensitivity: Pessimistic routing (weak Zipf 0.85) — Spec-HOBBIT B=4" \
  --mode strata-spec-hobbit --profile pessimistic --cache-mb 1400 --os-reserve-mb 640 --warmup 24 --tokens 36 --threads 6

run_case "12. Sensitivity: Specialized coding/domain (Zipf 1.30) — HOBBIT decode" \
  --mode strata-hobbit --profile specialized --cache-mb 1400 --os-reserve-mb 640 --warmup 25 --tokens 25 --threads 6

run_case "13. Sensitivity: Specialized coding/domain (Zipf 1.30) — Spec-HOBBIT B=4" \
  --mode strata-spec-hobbit --profile specialized --cache-mb 1400 --os-reserve-mb 640 --warmup 24 --tokens 36 --threads 6

# 4. Cache Budget Sweep (Simulating 4 GB RAM laptop [700 MiB cache] vs 8 GB desktop [1400 MiB] vs 8 GB lean [2200 MiB])
run_case "14. Cache Sweep: 700 MiB cache (simulates 4 GB RAM laptop!)" \
  --mode strata-hobbit --profile realistic --cache-mb 700 --os-reserve-mb 640 --warmup 25 --tokens 25 --threads 6

run_case "15. Cache Sweep: 2000 MiB cache (8 GB laptop with lighter desktop)" \
  --mode strata-hobbit --profile realistic --cache-mb 2000 --os-reserve-mb 512 --warmup 25 --tokens 25 --threads 6

# 5. Layer-Streaming Sequential Prefill (B=128 prompt tokens!)
run_case "16. Prefill: Layer-Streaming Sequential O_DIRECT (B=128 prompt tokens, 25.5 MiB staging RAM)" \
  --mode prefill --profile realistic --prefill-batch 128 --threads 6

echo -e "\n========================================================================" | tee -a "$LOG"
echo "Benchmark suite complete! Saved full results to $LOG" | tee -a "$LOG"
echo "========================================================================" | tee -a "$LOG"
