#!/usr/bin/env python3
"""Rebuild a BORD GPT-2 workspace from the Hugging Face Hub after the container lost /dev/shm.

Restores
  * offline assets (teacher, init student, gpt2-base, Dolly/OpenWebText processed data, eval sets)
    under --assets-dir, laid out the way tools/os_block_prepare.py checks them;
  * the finished Phase 1 + bridge of --run-tag from sonspeed/bord-gpt2 (best Phase-1 step, final,
    experts, Subspace Sums, TIES) and its logs / manifest / selection / dev-validation logs from
    sonspeed/bord-results, then writes the phase1/.done and cache/.merged markers so run_bord.sh
    resumes directly at dev selection -> Phase 2.

Usage:
  python tools/restore_bord_run.py --assets-dir /dev/shm/x/os_vdkl --base-dir /dev/shm/x/bord \
      --results-root /dev/shm/x/bord_results --run-tag B_bord_main_k3_r128_fullvocab_g0p5_mu0p5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import snapshot_download  # noqa: E402

ASSETS = [
    # (repo, repo_type, local dir under assets, allow_patterns)
    ("MiniLLM/teacher-gpt2-1.5B", "model", "models/teacher-gpt2-1.5B", ["*.json", "*.txt", "*.bin"]),
    ("MiniLLM/init-gpt2-120M", "model", "models/init-gpt2-120M", ["*.json", "*.txt", "model.safetensors"]),
    ("openai-community/gpt2", "model", "models/gpt2-base",
     ["config.json", "generation_config.json", "tokenizer*.json", "vocab.json", "merges.txt", "model.safetensors"]),
    ("MiniLLM/dolly-processed", "dataset", "processed_data/dolly", ["full/gpt2/*"]),
    ("MiniLLM/openwebtext-processed", "dataset", "processed_data/openwebtext/gpt2/512/10M",
     ["train_0.bin", "train_0.idx", "valid_0.bin", "valid_0.idx"]),
    ("MiniLLM/dolly", "dataset", "data/dolly", ["*.jsonl"]),
    ("MiniLLM/self-inst", "dataset", "data/self-inst", ["*.jsonl"]),
    ("MiniLLM/Vicuna", "dataset", "data/vicuna", ["*.jsonl"]),
    ("MiniLLM/sinst", "dataset", "data/sinst", ["11_/*.jsonl"]),
    ("MiniLLM/uinst", "dataset", "data/uinst", ["11_/*.jsonl"]),
]


def fetch(repo, repo_type, local_dir, patterns):
    print(f"[restore] {repo} -> {local_dir}", flush=True)
    snapshot_download(repo, repo_type=repo_type, local_dir=str(local_dir), allow_patterns=patterns, max_workers=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets-dir", required=True)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--results-root", required=True)
    p.add_argument("--run-tag", required=True)
    p.add_argument("--rel-prefix", default="0.1B_1.5B#bord")
    p.add_argument("--model-repo", default="sonspeed/bord-gpt2")
    p.add_argument("--log-repo", default="sonspeed/bord-results")
    p.add_argument("--family-prefix", default="gpt2")
    p.add_argument("--skip-assets", action="store_true")
    args = p.parse_args()

    assets = Path(args.assets_dir)
    if not args.skip_assets:
        for repo, rtype, sub, pats in ASSETS:
            fetch(repo, rtype, assets / sub, pats)

    tag = args.run_tag
    train_parent = Path(args.base_dir) / "results" / "gpt2" / "train" / args.rel_prefix
    run_dir = train_parent / tag

    # Which Phase-1 step was used for the bridge?
    stage = Path(args.results_root) / ".restore_stage" / tag
    fetch(args.log_repo, "dataset", stage, [f"{args.family_prefix}/{tag}/*"])
    logs = stage / args.family_prefix / tag
    live = logs / "live"
    step = (live / "cache" / "phase1_step.txt").read_text().strip()
    print(f"[restore] Phase-1 bridge step = {step}", flush=True)

    # Checkpoints: best Phase-1 step, final, experts and every merge candidate
    fetch(args.model_repo, "model", train_parent,
          [f"{tag}/phase1/{step}/*", f"{tag}/phase1/final/*", f"{tag}/cache/expert*/*", f"{tag}/cache/merged_*/*"])

    # Live run files (Phase-1 logs, manifest, selection, bridge diagnostics, dev-validation logs)
    for src in live.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(live)
        if rel.parts[0] == "phase1" and len(rel.parts) > 2:   # per-step json duplicated from checkpoints
            continue
        if rel.parts[0] == "cache" and len(rel.parts) > 2 and rel.parts[1] != "val":  # expert/merge configs
            continue
        dst = run_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Manifest paths must point at this machine's checkpoints
    manifest = json.loads((run_dir / "cache" / "manifest.json").read_text())
    missing = []
    for sec in ("experts", "merged_sums"):
        for name, info in manifest.get(sec, {}).items():
            info["path"] = str(run_dir / "cache" / name)
            if not (Path(info["path"]) / "config.json").is_file():
                missing.append(info["path"])
    if "merged_ties" in manifest:
        manifest["merged_ties"]["path"] = str(run_dir / "cache" / "merged_ties")
        if not (run_dir / "cache" / "merged_ties" / "config.json").is_file():
            missing.append(manifest["merged_ties"]["path"])
    manifest["phase1_ckpt"] = str(run_dir / "phase1" / step)
    if not (run_dir / "phase1" / step / "bord_lora.pt").is_file():
        missing.append(manifest["phase1_ckpt"])
    if missing:
        raise SystemExit(f"[restore] missing checkpoints: {missing}")
    (run_dir / "cache" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    (run_dir / "phase1" / ".done").touch()
    (run_dir / "cache" / ".merged").touch()

    # Small results dir (logs, metrics) so later pushes / reports keep the full history
    results_dir = Path(args.results_root) / tag
    for src in logs.rglob("*"):
        if src.is_file() and "live" not in src.relative_to(logs).parts:
            dst = results_dir / src.relative_to(logs)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    shutil.rmtree(stage.parent, ignore_errors=True)
    print(f"[restore] done: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
