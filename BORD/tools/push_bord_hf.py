#!/usr/bin/env python3
"""Upload BORD analysis logs and training checkpoints to Hugging Face (and logs to git).

Training itself stays offline. This helper is the only process that talks to the Hub.

Default repos:
  logs/metrics/reports -> dataset sonspeed/bord-results
  GPT-2 checkpoints    -> model   sonspeed/bord-gpt2
  Qwen checkpoints     -> model   sonspeed/bord-qwen

Commit budget (the Hub allows ~128 commits/hour per repo):
  * one push = at most ONE commit per repo: all new/changed checkpoint files go in one
    model-repo commit, all new/changed logs in one dataset-repo commit;
  * checkpoints are pushed BEFORE logs, and a failed log commit never blocks checkpoints;
  * files already pushed (same mtime+size) are remembered in a small state file and skipped;
  * run_bord.sh calls this once per stage milestone. The old 90 s ``--watch`` loop is
    disabled unless BORD_HF_WATCH=1 (then it pushes every BORD_HF_INTERVAL_SEC, default 900 s).

Git (BORD_GIT_PUSH=1, default): logs, metrics and eval summaries (no checkpoints) are also
copied into a separate worktree of this repo on branch BORD_GIT_BRANCH (default
``bord-results``), committed and pushed. The main working tree is never touched.

Auth: HF_TOKEN / HUGGING_FACE_HUB_TOKEN, else the cached huggingface-cli login.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LOG_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".log", ".csv"}
SKIP_DIR_NAMES = {"resume", "tmp", "__pycache__", ".cache"}
MODEL_MARKERS = ("config.json", "bord_lora.pt", "pytorch_model.bin", "model.safetensors")
GIT_MAX_FILE_BYTES = 50 * 1024 * 1024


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


def _iter_log_files(root: Path, recursive: bool = True):
    if not root.exists():
        return
    for path in (root.rglob("*") if recursive else root.iterdir()):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIR_NAMES or part.startswith(".") for part in rel_parts):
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
        # The "master" push only carries the top-level summaries; each run pushes its own dir.
        for path in _iter_log_files(results_dir, recursive=(run_tag != "master")):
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


def collect_model_files(run_dir: Path, saved_model_dir: Path | None, run_tag: str, min_age_sec: float):
    """Flatten every checkpoint dir into (local file, remote path); skip dirs still being written."""
    files = []
    for ckpt, remote_dir in collect_model_uploads(run_dir, saved_model_dir, run_tag):
        ckpt_files = []
        for path in sorted(ckpt.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ckpt)
            if "resume" in rel.parts or path.suffix == ".tmp":
                continue
            ckpt_files.append((path, f"{remote_dir}/{rel.as_posix()}"))
        if ckpt_files and all(_stable(p, min_age_sec) for p, _ in ckpt_files):
            files.extend(ckpt_files)
    return files


# ---------------------------------------------------------------------------- push state
def _state_file(args) -> Path:
    base = Path(args.results_dir) if args.results_dir else Path(args.run_dir or ".")
    root = base.parent if args.run_tag != "master" else base
    return root / ".push_state" / f"{args.family}_{args.run_tag}.json"


def _load_state(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _save_state(path: Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    os.replace(tmp, path)


def _stamp(path: Path):
    st = path.stat()
    return [st.st_mtime, st.st_size]


def _pending(items, state: dict, repo_id: str, min_age_sec: float):
    out = []
    for local, remote in items:
        if not _stable(local, min_age_sec):
            continue
        if state.get(f"{repo_id}:{remote}") == _stamp(local):
            continue
        out.append((local, remote))
    return out


def _commit(api, repo_id: str, repo_type: str, items, message: str, dry_run: bool):
    print(f"[hf] {repo_type} {repo_id}: 1 commit with {len(items)} file(s) - {message}", flush=True)
    for local, remote in items:
        print(f"[hf]   {remote} <= {local}", flush=True)
    if dry_run or not items:
        return
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for local, remote in items]
    api.create_commit(repo_id=repo_id, repo_type=repo_type, operations=ops, commit_message=message)


def push_once(args, api):
    state_path = _state_file(args)
    state = _load_state(state_path)
    when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    n_logs = 0
    n_models = 0

    # 1) checkpoints first: one commit to the model repo
    if args.run_dir:
        try:
            model_items = _pending(
                collect_model_files(
                    Path(args.run_dir),
                    Path(args.saved_model_dir) if args.saved_model_dir else None,
                    args.run_tag,
                    args.min_age_sec,
                ),
                state, args.model_repo, args.min_age_sec,
            )
            if model_items:
                stamps = {remote: _stamp(local) for local, remote in model_items}
                _commit(api, args.model_repo, "model", model_items,
                        f"BORD {args.run_tag}: checkpoints @ {when}", args.dry_run)
                if not args.dry_run:
                    for remote, stamp in stamps.items():
                        state[f"{args.model_repo}:{remote}"] = stamp
                    _save_state(state_path, state)
                n_models = len({remote.rsplit("/", 1)[0] for _, remote in model_items})
        except Exception as exc:
            print(f"[hf] checkpoint push failed (logs still attempted): {exc}", flush=True)

    # 2) logs: one commit to the dataset repo
    try:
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
        log_items = _pending(log_items, state, args.log_repo, args.min_age_sec)
        if log_items:
            stamps = {remote: _stamp(local) for local, remote in log_items}
            _commit(api, args.log_repo, "dataset", log_items,
                    f"BORD {args.run_tag}: logs & results @ {when}", args.dry_run)
            if not args.dry_run:
                for remote, stamp in stamps.items():
                    state[f"{args.log_repo}:{remote}"] = stamp
                _save_state(state_path, state)
            n_logs = len(log_items)
    except Exception as exc:
        print(f"[hf] log push failed: {exc}", flush=True)

    print(f"[hf] pushed logs={n_logs} model_dirs={n_models} dry_run={int(args.dry_run)}", flush=True)
    return n_logs, n_models


# ---------------------------------------------------------------------------- git (logs only)
def _git(cwd, *cmd, check=True, timeout=600):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    res = subprocess.run(["git", *cmd], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(cmd)} failed: {res.stderr.strip() or res.stdout.strip()}")
    return res


def _ensure_worktree(repo: Path, wt: Path, branch: str):
    if (wt / ".git").exists():
        return
    _git(repo, "worktree", "prune", check=False)
    _git(repo, "fetch", "origin", branch, check=False)
    has_local = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False).returncode == 0
    has_remote = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{branch}", check=False).returncode == 0
    wt.parent.mkdir(parents=True, exist_ok=True)
    if has_local:
        _git(repo, "worktree", "add", str(wt), branch)
    elif has_remote:
        _git(repo, "worktree", "add", "-b", branch, str(wt), f"origin/{branch}")
    else:
        _git(repo, "worktree", "add", "--orphan", "-b", branch, str(wt))


def git_sync(args):
    if os.environ.get("BORD_GIT_PUSH", "1") != "1":
        return
    branch = os.environ.get("BORD_GIT_BRANCH", "bord-results")
    repo = Path(_git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel").stdout.strip())
    wt = Path(os.environ.get("BORD_GIT_WORKTREE", str(repo.parent / f"{repo.name}-bord-results")))
    _ensure_worktree(repo, wt, branch)

    items = collect_log_uploads(
        Path(args.results_dir) if args.results_dir else Path(),
        [Path(p) for p in args.extra_file],
        args.family,
        args.run_tag,
    )
    copied = 0
    for local, remote in items:
        if local.stat().st_size > GIT_MAX_FILE_BYTES:
            print(f"[git] skip large file {local} ({local.stat().st_size >> 20} MiB)", flush=True)
            continue
        dst = wt / "BORD" / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, dst)
        copied += 1

    _git(wt, "add", "-A", "-f", "BORD")
    if _git(wt, "diff", "--cached", "--quiet", check=False).returncode == 0:
        print(f"[git] {branch}: nothing new to commit", flush=True)
        return
    ident = []
    if _git(wt, "config", "user.name", check=False).returncode != 0:
        name = _git(repo, "log", "-1", "--format=%an", check=False).stdout.strip() or "bord-bot"
        email = _git(repo, "log", "-1", "--format=%ae", check=False).stdout.strip() or "bord-bot@localhost"
        ident = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
    when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    _git(wt, *ident, "commit", "-q", "-m", f"BORD {_family_prefix(args.family)} {args.run_tag}: logs & eval results @ {when}")
    push = _git(wt, "push", "-u", "origin", branch, check=False)
    if push.returncode != 0:
        _git(wt, *ident, "pull", "--rebase", "origin", branch)
        _git(wt, "push", "-u", "origin", branch)
    print(f"[git] pushed {copied} file(s) -> origin/{branch} ({wt})", flush=True)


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
    parser.add_argument("--interval-sec", type=int, default=int(os.environ.get("BORD_HF_INTERVAL_SEC", "900")))
    parser.add_argument("--min-age-sec", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-git", action="store_true", help="skip the git logs push for this call")
    parser.add_argument("--stop-file", default="")
    return parser.parse_args()


def _push_all(args, api):
    push_once(args, api)
    if not args.no_git and not args.dry_run:
        try:
            git_sync(args)
        except Exception as exc:
            print(f"[git] push failed: {exc}", flush=True)


def main():
    args = parse_args()
    if not args.model_repo:
        args.model_repo = _default_model_repo(args.family)

    if args.watch and os.environ.get("BORD_HF_WATCH", "0") != "1":
        print("[hf] periodic watch disabled (BORD_HF_WATCH!=1): pushing once per stage milestone instead", flush=True)
        return 0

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

    if not args.watch:
        # One-shot pushes run at stage milestones right after sync_small_results copied the files;
        # nothing is being written concurrently, so do not skip freshly copied files.
        args.min_age_sec = 0.0
        _push_all(args, api)
        return 0

    stop_file = Path(args.stop_file) if args.stop_file else None
    print(
        f"[hf] watching logs={args.results_dir} models={args.run_dir} "
        f"every {args.interval_sec}s -> {args.log_repo} / {args.model_repo}",
        flush=True,
    )
    while True:
        try:
            push_once(args, api)
        except Exception as exc:
            print(f"[hf] watch push failed: {exc}", flush=True)
        if stop_file and stop_file.exists():
            break
        time.sleep(max(60, args.interval_sec))
    return 0


def _ensure_repo(api, repo_id: str, repo_type: str, private: bool):
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)


if __name__ == "__main__":
    sys.exit(main())
