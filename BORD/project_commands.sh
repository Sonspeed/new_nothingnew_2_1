#!/usr/bin/env bash
# BORD GPT-2 XL (1.5B) -> GPT-2 Base (0.1B) (WASD Table 3 / Protocol B) offline job entrypoint.
# Mirrors OS_VDKL/project_commands.sh structure; by default runs FULL main BORD + ALL ablations
# (including Full-Vocab A3 and Reviewer-2 B1/B2), evaluating ALL experts, merges, and finals.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
# Reuse already-downloaded OS-VDKL models/datasets; keep BORD checkpoints separated under BASE_DIR
ASSETS_DIR="${BORD_ASSETS_DIR:-${OS_VDKL_BASE:-/mnt/local/${PROJECT_NAME}/os_vdkl}}"
BASE_DIR="${BORD_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/bord}}"
VENV="${BORD_VENV:-${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os-vdkl}}}"
RESULTS_ROOT="${BORD_RESULTS_ROOT:-${ROOT}/results}"

GPU_IDS="${BORD_GPU_IDS:-${OS_VDKL_GPU_IDS:-6,7}}"
MIN_FREE_MB="${BORD_MIN_FREE_MB:-${OS_VDKL_MIN_FREE_MB:-20000}}"
RUN_ABLATIONS="${RUN_ABLATIONS:-1}"
EVAL_ALL_CANDIDATES="${EVAL_ALL_CANDIDATES:-1}"
EVAL_ALL_SUMS="${EVAL_ALL_SUMS:-0}"

if [ "${VENV}" != "none" ]; then
    if [ ! -f "${VENV}/bin/activate" ]; then
        echo "ERROR: ${VENV} does not exist. Run the env job first: header '#i os-vdkl.txt' in commands.sh" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export OS_VDKL_NO_PUSH=1
export WANDB_DISABLED=True
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export HF_HOME="${HF_HOME:-${ASSETS_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
GPUS=$(( $(tr -cd ',' <<< "${GPU_IDS}" | wc -c) + 1 ))
export PROJECT_NAME ASSETS_DIR BASE_DIR RESULTS_ROOT GPUS EVAL_ALL_CANDIDATES EVAL_ALL_SUMS

mkdir -p "${RESULTS_ROOT}/logs" "${BASE_DIR}" "${TMPDIR}"
JOB_LOG="${RESULTS_ROOT}/logs/job_bord_gpt2_$(date +%Y%m%d_%H%M%S).log"
export JOB_LOG
export BORD_HF_PUSH="${BORD_HF_PUSH:-1}"
export BORD_HF_LOG_REPO="${BORD_HF_LOG_REPO:-sonspeed/bord-results}"
export BORD_HF_GPT2_MODEL_REPO="${BORD_HF_GPT2_MODEL_REPO:-sonspeed/bord-gpt2}"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== BORD GPT-2 FULL job start: $(date '+%F %T') ==="
echo "ROOT=${ROOT} | ASSETS_DIR=${ASSETS_DIR} | BASE_DIR=${BASE_DIR} | RESULTS_ROOT=${RESULTS_ROOT}"
echo "GPU_IDS=${GPU_IDS} (GPUS=${GPUS}) | RUN_ABLATIONS=${RUN_ABLATIONS} | EVAL_ALL_CANDIDATES=${EVAL_ALL_CANDIDATES}"
echo "VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"

if command -v nvidia-smi >/dev/null 2>&1 && [ "${MIN_FREE_MB}" -gt 0 ]; then
    for g in ${GPU_IDS//,/ }; do
        FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${g}" | tr -d ' ')
        echo "GPU ${g}: ${FREE_MB} MiB free"
        if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
            echo "ERROR: GPU ${g} has only ${FREE_MB} MiB free (need >= ${MIN_FREE_MB} MiB)" >&2
            nvidia-smi
            exit 1
        fi
    done
fi

python -c '
import torch, transformers
print(f"env: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
if torch.cuda.is_available():
    _ = torch.empty(1, device="cuda").normal_()
    print(f"cuda kernel ok: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
'

# ============================================================================
# 0. PRE-FLIGHT UNIT TESTS (verify P1/Bridge/P2 gradients & invariants)
# ============================================================================
echo; echo ">>> [0/9] Running BORD unit tests (tools/test_bord.py)"
python "${ROOT}/tools/test_bord.py"

# ============================================================================
# 1. MAIN BORD RUN (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, Protocol B, WASD Table 3)
#    Full-Vocab RKL + Full-Vocab JSD (no Top-64), K=3, r=128, alpha=128,
#    gamma=0.5, mu=0.5, Subspace Sum lam* init, Phase-2 Group-Mixture Q_bar_P1.
# ============================================================================
MAIN_RUN="bord_main_k3_r128_fullvocab_g0p5_mu0p5"
echo; echo ">>> [1/9] MAIN BORD (Protocol B, Full-Vocab + Full JSD, K=3 r=128, Bi-Ortho mu=0.5, Q_bar_P1)"
VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
    RUN_NAME="${MAIN_RUN}" \
    bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

if [ "${RUN_ABLATIONS}" = "1" ]; then
    # ------------------------------------------------------------------------
    # 2. Ablation A1: Single-LoRA matched total rank (K=1, r=384 = K*r, Full-Vocab)
    # ------------------------------------------------------------------------
    echo; echo ">>> [2/9] ABLATION A1: Single-LoRA matched rank (K=1, r=384, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full \
        K=1 RANK=384 ALPHA=384 INIT_SCALE=0.01 GAMMA_MAX=0.0 MU_ORTHO=0.0 ORTHO_MODE=none \
        SUM_LAMBDAS="1.0" INCLUDE_TIES=0 P2_INIT=sum P2_ANCHOR=group_mix \
        RUN_NAME="bord_abl_A1_single_lora_r384_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 3-4. Ablation A4: Gamma sweep (gamma=0.0 no splitting; gamma=1.0 boundary check)
    # ------------------------------------------------------------------------
    echo; echo ">>> [3/9] ABLATION A4a: gamma_max=0.0 (no JSD repulsion, r=128, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        GAMMA_MAX=0.0 \
        RUN_NAME="bord_abl_A4a_gamma0p0_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    echo; echo ">>> [4/9] ABLATION A4b: gamma_max=1.0 (Theorem 4.3 boundary check, r=128, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        GAMMA_MAX=1.0 \
        RUN_NAME="bord_abl_A4b_gamma1p0_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 5. Ablation A5: B-only ortho (like old OS-VDKL) vs Bi-ortho (A+B)
    # ------------------------------------------------------------------------
    echo; echo ">>> [5/9] ABLATION A5: B-only orthogonality (no A-ortho, r=128, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        ORTHO_MODE=b_only \
        RUN_NAME="bord_abl_A5_b_only_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 6. Ablation A6: TIES Merge init vs BORD Subspace Sum init (controlled P1 from MAIN)
    # ------------------------------------------------------------------------
    echo; echo ">>> [6/9] ABLATION A6: TIES merge init for Phase 2 (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_INIT=ties \
        RUN_NAME="bord_abl_A6_ties_init_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 7. Ablation A7: Phase-2 single best expert p_E anchor vs Group Mixture Q_bar_P1
    # ------------------------------------------------------------------------
    echo; echo ">>> [7/9] ABLATION A7: Phase-2 single expert p_E anchor (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_ANCHOR=single_expert \
        RUN_NAME="bord_abl_A7_p2_single_expert_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    # ------------------------------------------------------------------------
    # 8-9. Reviewer-2 Ablations B1 & B2 (vs direct raw Teacher RKL)
    # ------------------------------------------------------------------------
    echo; echo ">>> [8/9] ABLATION B1: Direct 1-Phase FKL(p_T||q_S) + beta*RKL(q_S||p_T)"
    SKIP_PHASE1=1 P2_ANCHOR=teacher \
        RUN_NAME="bord_abl_B1_direct_1phase_teacher_v2" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b

    echo; echo ">>> [9/9] ABLATION B2: Phase-1 Subspace Sum Init + Phase-2 RKL(q_S||p_T) (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=128 ALPHA=128 INIT_SCALE=0.01 MU_ORTHO=0.5 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_ANCHOR=teacher \
        RUN_NAME="bord_abl_B2_p2_anchor_teacher_r128_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset gpt2_0.1b
fi

# Print AND persist master summary across all completed GPT-2 runs (Markdown + JSON)
python - "${RESULTS_ROOT}" <<'PY'
import glob, json, os, sys
root = sys.argv[1]
paths = sorted(glob.glob(os.path.join(root, "*", "analysis_metrics.json")))
if paths:
    rows = []
    md_lines = [
        "# BORD GPT-2 Master Summary (Full-Vocab, r=128)",
        "",
        "| Run | Base | ExpMean | ExpBest | SubspaceSum | TIES | Final (P2) | P2-Merge | Dolly | SelfInst | Vicuna | S-NI | UnNI | P2 SGO Mean / MaxThr | P2 FKL Delta | b_ortho | Pyth | q_rest | Verdicts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    print("\n================ BORD GPT-2 MASTER SUMMARY ================")
    print(f"{'Run':<44} | {'Base':>5} | {'ExpM':>5} | {'Merge':>5} | {'Final':>5} | {'dP2':>6} | {'SGO':>5} | {'dFKL':>6} | {'Verdicts'}")
    print("-" * 126)
    for p in paths:
        tag = os.path.basename(os.path.dirname(p))
        d = json.load(open(p, encoding="utf-8"))
        by_role = {r["role"]: r for r in d.get("runs", [])}
        g = d.get("gain_breakdown", {})
        br = d.get("bridge_diagnostics") or {}
        p1m = d.get("phase1_selected_step_metrics") or d.get("phase1_tail_metrics") or {}
        p2h = d.get("phase2_health") or {}
        vs = ",".join(f"{v['status']}" for v in d.get("theorem_verdicts", []))

        def _f(v, fmt="{:.2f}"):
            return fmt.format(v) if isinstance(v, (int, float)) else "-"

        base_v = by_role["base"]["avg"] if "base" in by_role else None
        em_v = g.get("experts_mean_avg_rougeL")
        eb_v = g.get("experts_best_avg_rougeL")
        ms_v = by_role["merged_sum_best"]["avg"] if "merged_sum_best" in by_role else None
        mt_v = by_role["merged_ties"]["avg"] if "merged_ties" in by_role else None
        fin_r = by_role.get("final")
        fin_v = fin_r["avg"] if fin_r else None
        fin_m = fin_r["mean"] if fin_r else [None] * 5
        dp2_v = g.get("delta_phase2_refine_vs_subspace_sum")
        sgo_v = p2h.get("sgo_mean_frac")
        thr_v = p2h.get("adaptive_threshold_max")
        dfkl_v = p2h.get("fkl_teacher_delta")
        bo_v = br.get("b_ortho_mean")
        py_v = br.get("pythagoras_norm_ratio")
        qr_v = p1m.get("q_rest_mean")

        m_disp = ms_v if ms_v is not None else mt_v
        print(
            f"{tag:<44} | {_f(base_v):>5} | {_f(em_v):>5} | {_f(m_disp):>5} | {_f(fin_v):>5} | "
            f"{_f(dp2_v, '{:+.2f}'):>6} | {_f(sgo_v, '{:.2f}'):>5} | {_f(dfkl_v, '{:+.2f}'):>6} | {vs}"
        )
        sgo_str = f"{_f(sgo_v, '{:.3f}')} / {_f(thr_v, '{:.2f}')}" if sgo_v is not None else "-"
        md_lines.append(
            f"| `{tag}` | {_f(base_v)} | {_f(em_v)} | {_f(eb_v)} | {_f(ms_v)} | {_f(mt_v)} | **{_f(fin_v)}** | "
            f"{_f(dp2_v, '{:+.2f}')} | {_f(fin_m[0])} | {_f(fin_m[1])} | {_f(fin_m[2])} | {_f(fin_m[3])} | {_f(fin_m[4])} | "
            f"{sgo_str} | {_f(dfkl_v, '{:+.3f}')} | {_f(bo_v, '{:.4f}')} | {_f(py_v, '{:.3f}')} | {_f(qr_v, '{:.4f}')} | {vs} |"
        )
        rows.append({
            "run": tag, "base": base_v, "exp_mean": em_v, "exp_best": eb_v,
            "subspace_sum": ms_v, "ties": mt_v, "final_avg": fin_v, "final_per_bench": fin_m,
            "delta_p2_vs_merge": dp2_v, "p2_sgo_mean": sgo_v, "p2_max_thr": thr_v,
            "p2_fkl_delta": dfkl_v, "b_ortho": bo_v, "pythagoras": py_v, "q_rest": qr_v,
            "verdicts": d.get("theorem_verdicts", []),
        })
    with open(os.path.join(root, "master_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines) + "\n")
    with open(os.path.join(root, "master_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")
    print(f"\nSaved master summary -> {os.path.join(root, 'master_summary.md')} & master_summary.json")
PY
if [ "${BORD_HF_PUSH:-1}" = "1" ]; then
    HF_HUB_OFFLINE=0 python "${ROOT}/tools/push_bord_hf.py" \
        --family gpt2 --run-tag master \
        --results-dir "${RESULTS_ROOT}" \
        --extra-file "${JOB_LOG}" \
        --log-repo "${BORD_HF_LOG_REPO}" \
        --model-repo "${BORD_HF_GPT2_MODEL_REPO}" \
        || echo "[hf] master summary push failed"
fi
echo "=== BORD GPT-2 FULL job finished: $(date '+%F %T') ==="
