"""Select best BORD Subspace Sum lambda* and Phase-2 anchor from dev validation logs.

Usage:
  python tools/bord_select.py --cache <cache dir> --student-init sum \
      --p2-anchor group_mix --metric rougeL|loss [--sft-init <base path>]

Writes ``<cache>/selection.json`` with:
  - best_sum_name / best_sum_lambda / best_sum_path
  - best_expert_name / best_expert_path
  - student_init_path (merged_sum_<lam*>, merged_ties, best of both [best_merge], or sft_init)
  - rkl_target_path (phase1_ckpt for group_mix, best_expert for single_expert, "" for teacher)
  - dev_delta_sum_vs_mean_expert, dev_delta_sum_vs_ties
"""

import argparse
import json
import os
import re
import sys

ROUGE = re.compile(r"test\s*\|.*?['\"]rougeL['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)")
AVG_LOSS = re.compile(r"test\s*\|\s*avg_loss:\s*([0-9]+(?:\.[0-9]+)?)")


def read_score(log_path, metric="rougeL"):
    pattern = AVG_LOSS if metric == "loss" else ROUGE
    score = None
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                score = float(match.group(1))
    return score


def _pick_best(names, scores, metric):
    return min(names, key=lambda n: scores[n]) if metric == "loss" else max(names, key=lambda n: scores[n])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--student-init", choices=["sum", "ties", "best_merge", "sft"], default="sum")
    parser.add_argument("--p2-anchor", choices=["group_mix", "single_expert", "teacher"], default="group_mix")
    parser.add_argument("--sft-init", default=None)
    parser.add_argument("--metric", choices=["rougeL", "loss"], default="rougeL")
    args = parser.parse_args()

    with open(os.path.join(args.cache, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)

    candidates = {}
    for name, info in manifest["experts"].items():
        candidates[name] = info["path"]
    for name, info in manifest.get("merged_sums", {}).items():
        candidates[name] = info["path"]
    if "merged_ties" in manifest:
        candidates["merged_ties"] = manifest["merged_ties"]["path"]

    scores = {}
    for name in candidates:
        log_path = os.path.join(args.cache, "val", name, "log.txt")
        if not os.path.exists(log_path):
            sys.exit(f"[bord_select] missing validation log for {name}: {log_path}")
        score = read_score(log_path, metric=args.metric)
        if score is None:
            sys.exit(f"[bord_select] no {args.metric} line in {log_path}")
        scores[name] = score

    expert_names = sorted(n for n in scores if n.startswith("expert"))
    sum_names = sorted(n for n in scores if n.startswith("merged_sum_"))
    best_expert = _pick_best(expert_names, scores, args.metric)
    best_sum = _pick_best(sum_names, scores, args.metric) if sum_names else None
    best_sum_lambda = (
        manifest["merged_sums"][best_sum]["lambda"] if best_sum is not None else None
    )

    if args.student_init == "sum":
        if best_sum is None:
            sys.exit("[bord_select] no merged_sum_* candidates found in manifest.json")
        init_name = best_sum
        init_path = candidates[best_sum]
    elif args.student_init == "ties":
        init_name = "merged_ties"
        init_path = candidates["merged_ties"]
    elif args.student_init == "best_merge":
        # Best dev score among ALL Subspace Sums (every lambda) + TIES; experts are never chosen.
        merge_names = sum_names + (["merged_ties"] if "merged_ties" in scores else [])
        if not merge_names:
            sys.exit("[bord_select] best_merge: no merged_sum_* / merged_ties candidates found")
        init_name = _pick_best(merge_names, scores, args.metric)
        init_path = candidates[init_name]
    else:
        if not args.sft_init:
            sys.exit("[bord_select] --student-init sft requires --sft-init")
        init_name = "sft_init"
        init_path = os.path.abspath(args.sft_init)

    if args.p2_anchor == "group_mix":
        rkl_target_name = "group_mix_P1"
        rkl_target_path = manifest["phase1_ckpt"]
    elif args.p2_anchor == "single_expert":
        rkl_target_name = best_expert
        rkl_target_path = candidates[best_expert]
    else:
        rkl_target_name = "teacher"
        rkl_target_path = ""

    mean_exp = sum(scores[n] for n in expert_names) / max(1, len(expert_names))
    dev_summary = {
        "experts_mean": round(mean_exp, 4),
        "experts_best": round(scores[best_expert], 4),
        "experts_spread": round(max(scores[n] for n in expert_names) - min(scores[n] for n in expert_names), 4),
    }
    if best_sum is not None:
        dev_summary["best_sum_score"] = round(scores[best_sum], 4)
        # Positive means better for rougeL; negative means better for loss
        dev_summary["delta_best_sum_vs_mean_expert"] = round(scores[best_sum] - mean_exp, 4)
        if "merged_ties" in scores:
            dev_summary["delta_best_sum_vs_ties"] = round(scores[best_sum] - scores["merged_ties"], 4)

    selection = {
        "metric": args.metric,
        "scores": scores,
        "best_expert": best_expert,
        "best_expert_path": candidates[best_expert],
        "best_sum": best_sum,
        "best_sum_lambda": best_sum_lambda,
        "best_sum_path": candidates[best_sum] if best_sum else None,
        "student_init": args.student_init,
        "student_init_name": init_name,
        "student_init_path": init_path,
        "p2_anchor": args.p2_anchor,
        "rkl_target_name": rkl_target_name,
        "rkl_target_path": rkl_target_path,
        "dev_summary": dev_summary,
    }
    with open(os.path.join(args.cache, "selection.json"), "w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
        handle.write("\n")

    label = "val loss (lower=better)" if args.metric == "loss" else "val rougeL (higher=better)"
    print(f"[bord_select] Candidate validation scores [{label}]:")
    for name in expert_names + sum_names + (["merged_ties"] if "merged_ties" in scores else []):
        tags = []
        if name == best_expert:
            tags.append("best-expert")
        if name == best_sum:
            tags.append(f"best-sum lam*={best_sum_lambda:.4f}")
        if name == init_name:
            tags.append("<- P2 INIT")
        suffix = f"  [{', '.join(tags)}]" if tags else ""
        print(f"  {name:<22} {scores[name]:.4f}{suffix}")
    print(f"[bord_select] P2 anchor ({args.p2_anchor}): {rkl_target_name} ({rkl_target_path or 'raw teacher'})")
    print(f"[bord_select] dev_summary: {dev_summary}")


if __name__ == "__main__":
    main()
