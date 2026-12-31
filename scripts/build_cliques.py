#!/usr/bin/env python3
"""
Build a CLIQ0001 Co-Activation Clique disk-ordering map from a StrataMoE routing trace.

Usage:
  1. Collect a routing trace during normal inference:
     STRATAMOE_TRACE_OUT=/tmp/gemma4_trace.bin stratamoe run /data/models/gemma-4-26B_q4_0-it.gguf ...
  2. Build greedy co-activation clique ordering:
     python3 scripts/build_cliques.py /tmp/gemma4_trace.bin /tmp/gemma4_cliques.bin
  3. Pack .stmoe v2 with clique ordering:
     ./bin/stmoe_pack pack model.gguf model.v2.stmoe --v2 --sidecar --cliques /tmp/gemma4_cliques.bin

Trace binary format (STRATAMOE_TRACE_OUT):
  Records of: uint16_t layer, uint16_t n_used, int32_t expert_ids[n_used]
Output binary format (CLIQ0001):
  char magic[8] = "CLIQ0001"
  uint32_t n_layers, uint32_t n_experts
  uint16_t lba_map[n_layers * n_experts]  # logical_expert -> disk_slot
"""

import argparse
import struct
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description="Build CLIQ0001 co-activation clique disk map from routing trace.")
    ap.add_argument("trace_in", help="Input binary routing trace from STRATAMOE_TRACE_OUT")
    ap.add_argument("cliques_out", help="Output CLIQ0001 binary file")
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--experts", type=int, default=128)
    args = ap.parse_args()

    L, E = args.layers, args.experts
    coact = [defaultdict(int) for _ in range(L)]
    freq = [[0] * E for _ in range(L)]
    records = 0

    with open(args.trace_in, "rb") as f:
        while True:
            hdr = f.read(4)
            if len(hdr) < 4:
                break
            layer, n_used = struct.unpack("<HH", hdr)
            body = f.read(4 * n_used)
            if len(body) < 4 * n_used:
                break
            ids = struct.unpack(f"<{n_used}i", body)
            if layer < L:
                valid = [e for e in ids if 0 <= e < E]
                for e in valid:
                    freq[layer][e] += 1
                for i in range(len(valid)):
                    for j in range(i + 1, len(valid)):
                        a, b = valid[i], valid[j]
                        if a > b:
                            a, b = b, a
                        coact[layer][(a, b)] += 1
                records += 1

    if records == 0:
        sys.exit("Error: trace file contained 0 records.")

    # Greedy co-activation clique chain per layer (places frequently co-activated experts adjacently!)
    lba_map = [0] * (L * E)
    runs_before, runs_after = 0, 0
    span_before, span_after = 0, 0
    sample_events = 0

    for layer in range(L):
        adj = [defaultdict(int) for _ in range(E)]
        for (a, b), w in coact[layer].items():
            adj[a][b] = w
            adj[b][a] = w

        unplaced = set(range(E))
        order = []
        while unplaced:
            # Start each chain at the highest-frequency unplaced expert
            cur = max(unplaced, key=lambda e: (freq[layer][e], -e))
            unplaced.remove(cur)
            order.append(cur)
            while unplaced:
                # Pick unplaced expert with strongest co-activation affinity to recent window (last 3 placed)
                window = order[-3:]
                best_e, best_score = None, 0
                for cand in unplaced:
                    sc = sum(adj[w].get(cand, 0) for w in window)
                    if sc > best_score:
                        best_score = sc
                        best_e = cand
                if best_e is None:
                    break
                unplaced.remove(best_e)
                order.append(best_e)

        for disk_slot, logical_e in enumerate(order):
            lba_map[layer * E + logical_e] = disk_slot

    # Re-scan trace to measure contiguous run & span reduction!
    with open(args.trace_in, "rb") as f:
        while True:
            hdr = f.read(4)
            if len(hdr) < 4:
                break
            layer, n_used = struct.unpack("<HH", hdr)
            body = f.read(4 * n_used)
            if len(body) < 4 * n_used:
                break
            if layer < L:
                ids = sorted(set(e for e in struct.unpack(f"<{n_used}i", body) if 0 <= e < E))
                if len(ids) >= 2:
                    slots = sorted(lba_map[layer * E + e] for e in ids)
                    runs_before += 1 + sum(1 for i in range(1, len(ids)) if ids[i] != ids[i - 1] + 1)
                    runs_after  += 1 + sum(1 for i in range(1, len(slots)) if slots[i] != slots[i - 1] + 1)
                    span_before += ids[-1] - ids[0]
                    span_after  += slots[-1] - slots[0]
                    sample_events += 1

    with open(args.cliques_out, "wb") as out:
        out.write(b"CLIQ0001")
        out.write(struct.pack("<II", L, E))
        out.write(struct.pack(f"<{len(lba_map)}H", *lba_map))

    rb = runs_before / max(1, sample_events)
    ra = runs_after / max(1, sample_events)
    sb = span_before / max(1, sample_events)
    sa = span_after / max(1, sample_events)
    print(f"[build_cliques] Processed {records} routing events ({L} layers x {E} experts) -> {args.cliques_out}")
    print(f"  Contiguous runs/layer: {rb:.2f} -> {ra:.2f} ({100.0*(rb-ra)/max(rb,1e-6):+.1f}%)")
    print(f"  Mean LBA span/layer  : {sb:.1f} -> {sa:.1f} ({sb/max(sa,1e-6):.2f}x tighter!)")


if __name__ == "__main__":
    main()
