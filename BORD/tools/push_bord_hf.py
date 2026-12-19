#!/usr/bin/env python3
"""Upload BORD analysis logs and training checkpoints to Hugging Face.

Training itself stays offline. This helper is the only process that talks to the Hub.

Default repos:
  logs/metrics/reports -> dataset sonspeed/bord-results
  GPT-2 checkpoints    -> model   sonspeed/bord-gpt2
  Qwen checkpoints     -> model   sonspeed/bord-qwen

Auth: HF_TOKEN / HUGGING_FACE_HUB_TOKEN, else the cached huggingface-cli login.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

LOG_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".log", ".csv"}
SKIP_DIR_NAMES = {"resume", "tmp", "__pycache__", ".cache"}
MODEL_MARKERS = ("config.json", "bord_lora.pt", "pytorch_model.bin", "model.safetensors")


def _enable_hub_network():
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _token():
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value:
            return value
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _family_prefix(family: str) -> str:
    return "qwen" if family == "qwen_coder" else "gpt2"


def _default_model_repo(family: str) -> str:
    if family == "qwen_coder":
        return os.environ.get("BORD_HF_QWEN_MODEL_REPO", "sonspeed/bord-qwen")
    return os.environ.get("BORD_HF_GPT2_MODEL_REPO", "sonspeed/bord-gpt2")


def _is_log_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in LOG_SUFFIXES and path.stat().st_size > 0


def _iter_log_files(root: Path):
    if not root.exists():
        return
    for path in root.rglob("*"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if _is_log_file(path):
            yield path


def _looks_like_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / marker).exists() for marker in MODEL_MARKERS)


def _iter_checkpoint_dirs(run_dir: Path, saved_model_dir: Path | None):
    candidates = []
    if run_dir and run_dir.exists():
        phase1 = run_dir / "phase1"
        phase2 = run_dir / "phase2"
        cache = run_dir / "cache"
        for parent in (phase1, phase2):
            if not parent.is_dir():
                continue
            for child in sorted(parent.iterdir()):
                if child.name in SKIP_DIR_NAMES or child.name.startswith("."):
                    continue
                if _looks_like_checkpoint(child):
                    candidates.append(child)
        if cache.is_dir():
            for child in sorted(cache.iterdir()):
                if child.name.startswith("expert") or child.name.startswith("merged_"):
                    if _looks_like_checkpoint(child):
                        candidates.append(child)
    if saved_model_dir and saved_model_dir.exists():
        best = saved_model_dir / "best"
        if _looks_like_checkpoint(best):
            candidates.append(best)
        elif _looks_like_checkpoint(saved_model_dir):
            candidates.append(saved_model_dir)
    # Keep order, drop duplicates / nested resume leftovers.
    seen = set()
    for path in candidates:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            yield path


def _stable(path: Path, min_age_sec: float) -> bool:
    try:
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return False
    return age >= min_age_sec


def collect_log_uploads(results_dir: Path, extra_files: list[Path], family: str, run_tag: str):
    prefix = f"{_family_prefix(family)}/{run_tag}"
    items = []
    if results_dir and results_dir.exists():
        for path in _iter_log_files(results_dir):
            rel = path.relative_to(results_dir).as_posix()
            items.append((path, f"{prefix}/{rel}"))
    for path in extra_files:
        if path and path.is_file() and _is_log_file(path):
            items.append((path, f"{_family_prefix(family)}/jobs/{path.name}"))
    return items


def collect_model_uploads(run_dir: Path, saved_model_dir: Path | None, run_tag: str):
    items = []
    for ckpt in _iter_checkpoint_dirs(run_dir, saved_model_dir):
        if run_dir and run_dir in ckpt.parents:
            rel = ckpt.relative_to(run_dir).as_posix()
        elif saved_model_dir and (ckpt == saved_model_dir or saved_model_dir in ckpt.parents or ckpt == saved_model_dir / "best"):
            rel = "saved_best" if ckpt.name == "best" else ckpt.name
        else:
            rel = ckpt.name
        items.append((ckpt, f"{run_tag}/{rel}"))
    return items


def _ensure_repo(api, repo_id: str, repo_type: str, private: bool):
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)


def _upload_file(api, repo_id: str, repo_type: str, local: Path, remote: str, dry_run: bool):
    print(f"[hf] {repo_type} {repo_id}:{remote} <= {local}", flush=True)
    if dry_run:
        return
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        repo_type=repo_type,
    )


def _upload_folder(api, repo_id: str, local: Path, remote: str, dry_run: bool):
    print(f"[hf] model {repo_id}:{remote} <= {local}", flush=True)
    if dry_run:
        return
    api.upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["resume/**", "**/resume/**", "*.tmp"],
    )


def push_once(args, api, uploaded_logs: dict, uploaded_models: set):
    log_items = collect_log_uploads(
        Path(args.results_dir) if args.results_dir else Path(),
        [Path(p) for p in args.extra_file],
        args.family,
        args.run_tag,
    )
    if args.run_dir:
        run_dir = Path(args.run_dir)
        prefix = f"{_family_prefix(args.family)}/{args.run_tag}"
        for sub in ("phase1", "phase2", "cache"):
            subdir = run_dir / sub
            if not subdir.exists():
                continue
            for path in _iter_log_files(subdir):
                rel = path.relative_to(run_dir).as_posix()
                log_items.append((path, f"{prefix}/live/{rel}"))
    n_logs = 0
    for local, remote in log_items:
        if not _stable(local, args.min_age_sec):
            continue
        stamp = (local.stat().st_mtime, local.stat().st_size)
        if uploaded_logs.get(remote) == stamp:
            continue
        _upload_file(api, args.log_repo, "dataset", local, remote, args.dry_run)
        uploaded_logs[remote] = stamp
        n_logs += 1

    n_models = 0
    if args.run_dir:
        for local, remote in collect_model_uploads(
            Path(args.run_dir),
            Path(args.saved_model_dir) if args.saved_model_dir else None,
            args.run_tag,
        ):
            marker = local / "config.json"
            probe = marker if marker.exists() else local
            if not _stable(probe, args.min_age_sec):
                continue
            key = f"{remote}:{probe.stat().st_mtime}:{probe.stat().st_size}"
            if key in uploaded_models:
                continue
            _upload_folder(api, args.model_repo, local, remote, args.dry_run)
            uploaded_models.add(key)
            n_models += 1
    print(f"[hf] pushed logs={n_logs} models={n_models} dry_run={int(args.dry_run)}", flush=True)
    return n_logs, n_models


def parse_args():
    parser = argparse.ArgumentParser(description="Push BORD logs and checkpoints to Hugging Face")
    parser.add_argument("--family", required=True, choices=["gpt2", "qwen_coder"])
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--results-dir", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--saved-model-dir", default="")
    parser.add_argument("--extra-file", action="append", default=[])
    parser.add_argument("--log-repo", default=os.environ.get("BORD_HF_LOG_REPO", "sonspeed/bord-results"))
    parser.add_argument("--model-repo", default="")
    parser.add_argument("--private", action="store_true", default=os.environ.get("BORD_HF_PRIVATE", "0") == "1")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-sec", type=int, default=int(os.environ.get("BORD_HF_INTERVAL_SEC", "90")))
    parser.add_argument("--min-age-sec", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-file", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.model_repo:
        args.model_repo = _default_model_repo(args.family)

    if os.environ.get("BORD_HF_PUSH", "1") != "1":
        print("[hf] BORD_HF_PUSH!=1, skip upload", flush=True)
        return 0

    _enable_hub_network()
    token = _token()
    if not token and not args.dry_run:
        print("[hf] no HF token found (set HF_TOKEN or huggingface-cli login); skip upload", flush=True)
        return 0

    api = None
    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        _ensure_repo(api, args.log_repo, "dataset", args.private)
        _ensure_repo(api, args.model_repo, "model", args.private)

    uploaded_logs = {}
    uploaded_models = set()
    if not args.watch:
        push_once(args, api, uploaded_logs, uploaded_models)
        return 0

    stop_file = Path(args.stop_file) if args.stop_file else None
    print(
        f"[hf] watching logs={args.results_dir} models={args.run_dir} "
        f"every {args.interval_sec}s -> {args.log_repo} / {args.model_repo}",
        flush=True,
    )
    while True:
        try:
            push_once(args, api, uploaded_logs, uploaded_models)
        except Exception as exc:
            print(f"[hf] watch push failed: {exc}", flush=True)
        if stop_file and stop_file.exists():
            break
        time.sleep(max(15, args.interval_sec))
    try:
        push_once(args, api, uploaded_logs, uploaded_models)
    except Exception as exc:
        print(f"[hf] final watch push failed: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
