#!/usr/bin/env python3
"""
StrataMoE Hugging Face Hub Publisher (Zero-Duplication .spine.gguf + .v2.stmoe)

Validates and publishes a StrataMoE model repository to Hugging Face Hub
(e.g. Asystemoffields/Qwen3-Coder-Next-80B-A3B-StrataMoE or
Asystemoffields/gemma-4-26B-A4B-it-StrataMoE) using chunked resumable Xet/LFS uploads.

Usage:
  # Dry-run validation (checks GGUF spine tag, .v2.stmoe magic, sizes, HF 50 GB limit):
  .venv/bin/python scripts/hf_publish.py \
      --repo Asystemoffields/gemma-4-26B-A4B-it-StrataMoE \
      --card hf_cards/gemma-4-26B-A4B-it-StrataMoE/README.md \
      --spine /data/models/gemma-4-26B_q4_0-it.spine.gguf \
      --pack /data/models/gemma-4-26B_q4_0-it.v2.stmoe \
      --dry-run

  # Live upload (run `.venv/bin/hf auth login` first, or set HF_TOKEN=...):
  .venv/bin/python scripts/hf_publish.py \
      --repo Asystemoffields/gemma-4-26B-A4B-it-StrataMoE \
      --card hf_cards/gemma-4-26B-A4B-it-StrataMoE/README.md \
      --spine /data/models/gemma-4-26B_q4_0-it.spine.gguf \
      --pack /data/models/gemma-4-26B_q4_0-it.v2.stmoe
"""

import argparse
import os
import struct
import sys
from pathlib import Path

# Keep hf_xet upload memory bounded on 8 GB laptops (default ac_max_upload_concurrency=64
# buffers up to ~4 GiB of 64 MB xorbs in RAM+zram; 2 keeps ~40+ MB/s under ~300 MiB RAM!).
os.environ.setdefault("HF_XET_CLIENT_ENABLE_ADAPTIVE_CONCURRENCY", "false")
os.environ.setdefault("HF_XET_CLIENT_AC_INITIAL_UPLOAD_CONCURRENCY", "2")
os.environ.setdefault("HF_XET_CLIENT_AC_MAX_UPLOAD_CONCURRENCY", "2")
os.environ.setdefault("HF_XET_CLIENT_MAX_IDLE_CONNECTIONS", "4")
os.environ.setdefault("HF_XET_DATA_MAX_CONCURRENT_FILE_INGESTION", "1")
os.environ.setdefault("HF_XET_DATA_SESSION_XORB_METADATA_FLUSH_MAX_COUNT", "8")
os.environ.setdefault("HF_XET_SHARD_CHUNK_INDEX_TABLE_MAX_SIZE", "16777216")

HF_SINGLE_FILE_LIMIT = 50 * 1000 * 1000 * 1000  # 50 GB


def validate_spine_gguf(path: Path):
    if not path.exists():
        sys.exit(f"[hf_publish] Missing spine GGUF: {path}")
    if not path.name.endswith(".spine.gguf"):
        print(f"[hf_publish] WARNING: '{path.name}' does not end with '.spine.gguf' (required for `stratamoe pull <org>/<repo>` auto-detect!)")
    with open(path, "rb") as f:
        head = f.read(32 * 1024 * 1024)
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
    if head[:4] != b"GGUF":
        sys.exit(f"[hf_publish] Invalid GGUF magic in {path}")
    if b"stratamoe.spine_only" not in head:
        sys.exit(f"[hf_publish] '{path}' is missing 'stratamoe.spine_only' KV tag! Re-generate with `stratamoe pack --spine-only`.")
    sz = path.stat().st_size
    print(f"  [OK] Spine : {path.name} ({sz / 1024**3:.3f} GiB / {sz / 1e9:.3f} GB)")
    return sz


def validate_stmoe_pack(path: Path):
    if not path.exists():
        sys.exit(f"[hf_publish] Missing .v2.stmoe pack: {path}")
    with open(path, "rb") as f:
        hdr = f.read(64)
    magic, ver = struct.unpack_from("<II", hdr, 0)
    flags = struct.unpack_from("<I", hdr, 12)[0]
    if hdr[:4] != b"SMOE" or ver not in (1, 2, 3):
        sys.exit(f"[hf_publish] Invalid .stmoe header in {path}: magic={hdr[:4]!r} ver={ver}")
    sz = path.stat().st_size
    if sz > HF_SINGLE_FILE_LIMIT:
        sys.exit(f"[hf_publish] {path.name} is {sz / 1e9:.2f} GB, exceeding Hugging Face's 50 GB single-file limit!")
    ple_note = " + v4 PLE/Engram Zone 3" if (flags & (1 << 6)) else ""
    print(f"  [OK] Pack  : {path.name} (ver={ver}{ple_note}, {sz / 1024**3:.3f} GiB / {sz / 1e9:.3f} GB)")
    return sz


def main():
    p = argparse.ArgumentParser(description="Validate & upload a zero-duplication StrataMoE repo to Hugging Face Hub.")
    p.add_argument("--repo", required=True, help="Target HF repo id, e.g. Asystemoffields/gemma-4-26B-A4B-it-StrataMoE")
    p.add_argument("--card", required=True, help="Path to Model Card README.md")
    p.add_argument("--spine", required=True, help="Path to <model>.spine.gguf")
    p.add_argument("--pack", required=True, help="Path to <model>.v2.stmoe")
    p.add_argument("--private", action="store_true", help="Create repo as private")
    p.add_argument("--dry-run", action="store_true", help="Validate files and print plan without uploading")
    p.add_argument("--card-only", action="store_true", help="Only upload README.md (skip large weight files)")
    p.add_argument("--collection", default=None, help="Optional HF collection slug to add this repo to after publishing")
    args = p.parse_args()

    card_path = Path(args.card).resolve()
    spine_path = Path(args.spine).resolve()
    pack_path = Path(args.pack).resolve()

    if not card_path.exists():
        sys.exit(f"[hf_publish] Missing Model Card: {card_path}")

    print(f"[hf_publish] Validating StrataMoE HF release for `{args.repo}`...")
    print(f"  [OK] Card  : {card_path} ({card_path.stat().st_size:,} bytes)")
    sp_sz = validate_spine_gguf(spine_path)
    pk_sz = validate_stmoe_pack(pack_path)

    sp_stem = spine_path.name[:-len(".spine.gguf")] if spine_path.name.endswith(".spine.gguf") else spine_path.stem
    pk_stem = pack_path.name[:-len(".v2.stmoe")] if pack_path.name.endswith(".v2.stmoe") else pack_path.stem
    if sp_stem != pk_stem:
        print(f"  [WARN] Filename stems differ ('{sp_stem}' vs '{pk_stem}'); matching stems recommended for auto-pair!")
    else:
        print(f"  [OK] Pair  : stem '{sp_stem}' matches cleanly for `stratamoe pull {args.repo}`")

    total = sp_sz + pk_sz
    print(f"  [OK] Total : {total / 1024**3:.3f} GiB ({total / 1e9:.3f} GB) — 0% expert duplication")

    if args.dry_run:
        print("\n[hf_publish] Dry-run passed! To publish:")
        print("  1. Authenticate once:  .venv/bin/hf auth login")
        print(f"  2. Run without --dry-run to push to https://huggingface.co/{args.repo}")
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("[hf_publish] huggingface_hub not installed. Run `.venv/bin/pip install huggingface_hub` and retry.")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    who = api.whoami()
    print(f"\n[hf_publish] Authenticated to Hugging Face as: {who.get('name', 'unknown')}")

    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    print(f"[hf_publish] Repo ready: https://huggingface.co/{args.repo}")

    print("[hf_publish] Uploading README.md...")
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="model",
        commit_message="Upload StrataMoE model card",
    )

    if not args.card_only:
        print(f"[hf_publish] Uploading {spine_path.name} ({sp_sz / 1e9:.2f} GB)...")
        api.upload_file(
            path_or_fileobj=str(spine_path),
            path_in_repo=spine_path.name,
            repo_id=args.repo,
            repo_type="model",
            commit_message=f"Upload zero-duplication Spine GGUF ({spine_path.name})",
        )
        print(f"[hf_publish] Uploading {pack_path.name} ({pk_sz / 1e9:.2f} GB)...")
        api.upload_file(
            path_or_fileobj=str(pack_path),
            path_in_repo=pack_path.name,
            repo_id=args.repo,
            repo_type="model",
            commit_message=f"Upload lossless 3-plane StrataMoE expert pack ({pack_path.name})",
        )

    if args.collection:
        print(f"[hf_publish] Adding {args.repo} to collection `{args.collection}`...")
        api.add_collection_item(
            collection_slug=args.collection,
            item_id=args.repo,
            item_type="model",
            exists_ok=True,
        )

    print(f"\n[hf_publish] Published! https://huggingface.co/{args.repo}")
    print(f"  Users can pull & run in 2 commands:")
    print(f"    stratamoe pull {args.repo}")
    print(f"    stratamoe serve /data/models/{spine_path.name}")


if __name__ == "__main__":
    main()
