"""Fold BORD Phase-1 bi-orthogonal experts and build Subspace Sum + TIES merge candidates.

Usage:
  python tools/bord_merge.py --phase1-ckpt <phase1 run>/<best step> --out <cache dir> \
      [--sum-lambdas "inv_k,inv_sqrt_k,0.8,1.0"] [--include-ties] \
      [--ties-density 0.5] [--ties-lambda 0.8] [--save-dtype fp32|bf16]

Writes to --out:
  expert<k>/                  exact fold of expert k: W_0 + s * A_k^T B_k^T
  merged_sum_<tag>/           BORD Scaled Subspace Sum: W_0 + lam * sum_k tau_k
  merged_ties/                optional TIES merge ablation baseline (A6)
  manifest.json               paths, LoRA config, lambda values, fold accuracy
  bridge_diagnostics.json     Theorem 4.6 verification:
                                - a_ortho_mean, b_ortho_mean, bi_ortho_total
                                - pythagoras_norm_ratio: ||sum dW_k||_F^2 / sum ||dW_k||_F^2
                                - svd_rank_retention: effective rank of sum vs sum of ranks
                                - expert norms, pairwise cosines, TIES sign conflicts
"""

import argparse
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from bord.block_lora import (  # noqa: E402
    _get_module,
    attach_block_experts,
    bi_ortho_stats_from_state,
    fold_into_model,
    load_sidecar,
    route,
    subspace_sum_merge,
    task_vectors,
    ties_merge,
)


def parse_sum_lambdas(spec, num_experts):
    """Parse comma-separated lambda specs into ordered list of ``(tag, float_val)``."""
    out = []
    seen = set()
    for raw in str(spec).split(","):
        tok = raw.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in ("inv_k", "1/k"):
            tag, val = "invK", 1.0 / float(num_experts)
        elif low in ("inv_sqrt_k", "1/sqrt_k", "1/sqrt(k)"):
            tag, val = "invSqrtK", 1.0 / math.sqrt(float(num_experts))
        else:
            val = float(tok)
            tag = tok.replace(".", "p")
        name = f"merged_sum_{tag}"
        if name not in seen:
            seen.add(name)
            out.append((name, val))
    return out


def flat_ties(vectors, names, density, lam):
    """TIES over all modules at once, returning merged deltas and conflict stats."""
    shapes = [vectors[n].shape[1:] for n in names]
    flat = torch.cat([vectors[n].reshape(vectors[n].size(0), -1).float() for n in names], dim=1)
    num = flat.size(0)

    signs_before = torch.sign(flat)
    conflict_before = ((signs_before > 0).any(0) & (signs_before < 0).any(0)).float().mean().item()

    if density < 1.0:
        keep = max(1, int(round(density * flat.size(1))))
        thresh = flat.abs().kthvalue(flat.size(1) - keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat

    signs_after = torch.sign(trimmed)
    active_any = (trimmed != 0).any(0)
    conflict_after = (
        ((signs_after > 0).any(0) & (signs_after < 0).any(0)).float().sum().item()
        / max(1.0, active_any.float().sum().item())
    )
    kept_union_frac = active_any.float().mean().item()

    merged_flat = ties_merge(flat, density=density, lam=lam).double()
    out, offset = {}, 0
    for name, shape in zip(names, shapes):
        size = int(torch.tensor(shape).prod().item())
        out[name] = merged_flat[offset:offset + size].reshape(shape)
        offset += size

    stats = {
        "sign_conflict_fraction_before_trim": round(conflict_before, 6),
        "sign_conflict_fraction_after_trim_on_active": round(conflict_after, 6),
        "active_union_fraction_after_trim": round(kept_union_frac, 6),
        "num_experts": int(num),
        "total_task_vector_params": int(flat.size(1)),
    }
    return out, stats


def _cosine_matrix(mat):
    # Compute in float64 to avoid ~0.3% fp32 summation drift over 40M+ elements.
    normed = F.normalize(mat.double(), p=2, dim=1, eps=1e-12)
    sim = (normed @ normed.transpose(0, 1)).cpu().tolist()
    return [[round(float(v), 6) for v in row] for row in sim]


def _mean_offdiag(mat_list):
    k = len(mat_list)
    if k < 2:
        return 0.0
    vals = [mat_list[i][j] for i in range(k) for j in range(i + 1, k)]
    return round(sum(vals) / len(vals), 6)


def _effective_rank_from_singular_values(sv):
    sv = sv[sv > 1e-9]
    if sv.numel() == 0:
        return 0.0
    p = (sv ** 2)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum().item()
    return float(math.exp(ent))


def compute_bridge_diagnostics(base_model, state, vectors, names, ties_deltas=None, ties_stats=None):
    """Compute geometric diagnostics verifying Theorem 4.6 (bi-orthogonality, Pythagoras norm, SVD rank)."""
    num_experts = next(iter(vectors.values())).size(0)
    flat_experts = torch.cat([vectors[n].reshape(num_experts, -1).float() for n in names], dim=1)
    flat_sum_vec = flat_experts.sum(dim=0)

    base_flat_norms = []
    for n in names:
        mod = _get_module(base_model, n)
        base_flat_norms.append(mod.weight.detach().float().norm().item() ** 2)
    base_total_norm = max(1e-12, sum(base_flat_norms) ** 0.5)

    expert_norms = [float(flat_experts[k].norm().item()) for k in range(num_experts)]
    expert_rel_norms = [round(v / base_total_norm, 6) for v in expert_norms]
    sum_sq_norms = sum(v * v for v in expert_norms)
    norm_sum = float(flat_sum_vec.norm().item())
    pythagoras_ratio = (norm_sum * norm_sum) / max(1e-12, sum_sq_norms)

    cos_global = _cosine_matrix(flat_experts)
    flat_sum_f64 = flat_sum_vec.double()
    cos_sum_vs_experts = [
        round(float(F.cosine_similarity(flat_sum_f64.unsqueeze(0), flat_experts[k].double().unsqueeze(0)).item()), 6)
        for k in range(num_experts)
    ]

    bi_stats = bi_ortho_stats_from_state(state)

    # Sample up to 6 hooked modules evenly for SVD effective-rank retention check (fast on CPU)
    sample_idx = sorted({int(round(i * (len(names) - 1) / max(1, min(5, len(names) - 1)))) for i in range(min(6, len(names)))})
    rank_ratios = []
    for idx in sample_idx:
        n = names[idx]
        v = vectors[n].float()  # [K, in, out]
        sum_mat = v.sum(dim=0)
        # Compute SVD on the smaller Gram side for speed
        if sum_mat.size(0) <= sum_mat.size(1):
            sv_sum = torch.linalg.svdvals(sum_mat)
            er_each = sum(_effective_rank_from_singular_values(torch.linalg.svdvals(v[k])) for k in range(num_experts))
        else:
            sv_sum = torch.linalg.svdvals(sum_mat.transpose(0, 1))
            er_each = sum(_effective_rank_from_singular_values(torch.linalg.svdvals(v[k].transpose(0, 1))) for k in range(num_experts))
        er_sum = _effective_rank_from_singular_values(sv_sum)
        rank_ratios.append(er_sum / max(1e-6, er_each))

    by_layer = {}
    layer_re = re.compile(r"\.(\d+)\.")
    for n in names:
        m = layer_re.search(n)
        lid = m.group(1) if m else "unknown"
        by_layer.setdefault(lid, []).append(n)

    per_layer = {}
    for lid, mod_names in sorted(by_layer.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 9999):
        fe = torch.cat([vectors[n].reshape(num_experts, -1).float() for n in mod_names], dim=1)
        fsum = fe.sum(dim=0)
        en = [float(fe[k].norm().item()) for k in range(num_experts)]
        pyth_l = float(fsum.norm().item() ** 2) / max(1e-12, sum(v * v for v in en))
        cmat = _cosine_matrix(fe)
        per_layer[lid] = {
            "expert_norms": [round(v, 6) for v in en],
            "pythagoras_norm_ratio": round(pyth_l, 6),
            "mean_pairwise_cosine": _mean_offdiag(cmat),
        }

    diag = {
        "num_experts": int(num_experts),
        "num_hooked_modules": len(names),
        "base_hooked_frobenius_norm": round(base_total_norm, 6),
        "a_ortho_mean": bi_stats["a_ortho_mean"],
        "b_ortho_mean": bi_stats["b_ortho_mean"],
        "bi_ortho_total": bi_stats["bi_ortho_total"],
        "pythagoras_norm_ratio": round(pythagoras_ratio, 6),
        "svd_effective_rank_retention": round(sum(rank_ratios) / max(1, len(rank_ratios)), 6),
        "expert_norms": [round(v, 6) for v in expert_norms],
        "expert_rel_norms": expert_rel_norms,
        "sum_frobenius_norm": round(norm_sum, 6),
        "sum_rel_norm": round(norm_sum / base_total_norm, 6),
        "pairwise_cosine_global": cos_global,
        "mean_pairwise_cosine_global": _mean_offdiag(cos_global),
        "cos_sum_vs_experts": cos_sum_vs_experts,
        "per_layer": per_layer,
    }
    if ties_deltas is not None:
        flat_ties_vec = torch.cat([ties_deltas[n].reshape(-1).float() for n in names], dim=0)
        norm_ties = float(flat_ties_vec.norm().item())
        diag["merged_ties_norm"] = round(norm_ties, 6)
        diag["merged_ties_rel_norm"] = round(norm_ties / base_total_norm, 6)
        flat_ties_f64 = flat_ties_vec.double()
        diag["cos_ties_vs_experts"] = [
            round(float(F.cosine_similarity(flat_ties_f64.unsqueeze(0), flat_experts[k].double().unsqueeze(0)).item()), 6)
            for k in range(num_experts)
        ]
        diag["ties_stats"] = ties_stats or {}
    return diag


def save_folded(base_dir, deltas, out_dir, tokenizer, save_dtype="fp32"):
    dtype = torch.bfloat16 if save_dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=dtype)
    fold_into_model(model, deltas)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    return model


def verify_fold(base_dir, state, folded, expert_id):
    routed = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    attach_block_experts(routed, 1, 1, 1.0, state=state)
    routed.eval()
    folded_fp32 = folded.float() if next(folded.parameters()).dtype != torch.float32 else folded
    folded_fp32.eval()
    torch.manual_seed(0)
    vocab = int(getattr(routed.config, "vocab_size", 1000))
    ids = torch.randint(0, min(vocab, 1000), (2, 16))
    with torch.no_grad():
        with route(routed, expert_id):
            a = routed(input_ids=ids).logits
        b = folded_fp32(input_ids=ids).logits
    return float((a - b).abs().max().item())


def main():
    # CPU SVD/LAPACK with torch's default thread count (=all 128 cores here) spins for 15+ min
    # on a single 768x3072 svdvals; a small pool finishes in seconds.
    torch.set_num_threads(max(1, min(int(os.environ.get("BORD_MERGE_THREADS", "16")), torch.get_num_threads())))
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sum-lambdas", default="inv_k,inv_sqrt_k,0.8,1.0",
                        help="Comma-separated lambdas for BORD Subspace Sum (supports inv_k, inv_sqrt_k, floats)")
    parser.add_argument("--include-ties", action="store_true", default=True,
                        help="Also export merged_ties for ablation A6")
    parser.add_argument("--no-ties", action="store_false", dest="include_ties")
    parser.add_argument("--ties-density", type=float, default=0.5)
    parser.add_argument("--ties-lambda", type=float, default=0.8)
    parser.add_argument("--save-dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()

    t0 = time.time()
    state = load_sidecar(args.phase1_ckpt)
    cfg = state["config"]
    num_experts = cfg["num_experts"]
    names = list(state["modules"].keys())
    vectors = task_vectors(state)
    tokenizer = AutoTokenizer.from_pretrained(args.phase1_ckpt)
    os.makedirs(args.out, exist_ok=True)

    sum_specs = parse_sum_lambdas(args.sum_lambdas, num_experts)

    # 1. Fold individual experts 0..K-1
    manifest = {
        "phase1_ckpt": os.path.abspath(args.phase1_ckpt),
        "config": cfg,
        "save_dtype": args.save_dtype,
        "experts": {},
        "merged_sums": {},
    }
    for k in range(num_experts):
        deltas = {n: vectors[n][k] for n in names}
        out_dir = os.path.join(args.out, f"expert{k}")
        folded = save_folded(args.phase1_ckpt, deltas, out_dir, tokenizer, save_dtype=args.save_dtype)
        diff = verify_fold(args.phase1_ckpt, state, folded, k) if k == 0 else None
        manifest["experts"][f"expert{k}"] = {"path": os.path.abspath(out_dir), "max_logit_diff": diff}
        del folded

    # 2. Fold BORD Scaled Subspace Sum candidates: W_0 + lam * sum_k Delta W_k
    for name, lam in sum_specs:
        deltas = subspace_sum_merge(vectors, lam=lam)
        out_dir = os.path.join(args.out, name)
        save_folded(args.phase1_ckpt, deltas, out_dir, tokenizer, save_dtype=args.save_dtype)
        manifest["merged_sums"][name] = {"path": os.path.abspath(out_dir), "lambda": round(float(lam), 6)}

    # 3. Optional TIES baseline (ablation A6)
    ties_deltas, ties_stats = None, None
    if args.include_ties:
        ties_deltas, ties_stats = flat_ties(vectors, names, args.ties_density, args.ties_lambda)
        ties_dir = os.path.join(args.out, "merged_ties")
        save_folded(args.phase1_ckpt, ties_deltas, ties_dir, tokenizer, save_dtype=args.save_dtype)
        manifest["merged_ties"] = {
            "path": os.path.abspath(ties_dir),
            "density": args.ties_density,
            "lam": args.ties_lambda,
        }

    # 4. Rich Theorem 4.6 bridge diagnostics
    base_model = AutoModelForCausalLM.from_pretrained(args.phase1_ckpt, torch_dtype=torch.float32)
    diagnostics = compute_bridge_diagnostics(base_model, state, vectors, names, ties_deltas, ties_stats)
    diagnostics["elapsed_sec"] = round(time.time() - t0, 2)
    del base_model

    diag_path = os.path.join(args.out, "bridge_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
        handle.write("\n")

    manifest["bridge_diagnostics"] = os.path.abspath(diag_path)
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    diff0 = manifest["experts"]["expert0"]["max_logit_diff"]
    print(f"[bord_merge] wrote {num_experts} experts + {len(sum_specs)} Subspace Sum candidates"
          + (" + merged_ties" if args.include_ties else "")
          + f" to {args.out} ({diagnostics['elapsed_sec']}s)")
    print(f"[bord_merge] exact fold check (expert0 max logit diff): {diff0:.2e}")
    print(f"[bord_merge] Theorem 4.6 diagnostics:"
          f" a_ortho={diagnostics['a_ortho_mean']:.5f} |"
          f" b_ortho={diagnostics['b_ortho_mean']:.5f} |"
          f" pythagoras_ratio={diagnostics['pythagoras_norm_ratio']:.4f} (ideal ~1.0) |"
          f" svd_rank_retention={diagnostics['svd_effective_rank_retention']:.4f}")
    print(f"[bord_merge] mean_pairwise_cos={diagnostics['mean_pairwise_cosine_global']:.4f} |"
          f" expert_rel_norms={diagnostics['expert_rel_norms']}")


if __name__ == "__main__":
    main()
