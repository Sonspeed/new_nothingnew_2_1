#!/usr/bin/env bash
# BORD Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct (WASD Table 8) offline job entrypoint.
# Mirrors OS_VDKL/project_commands_qwen_coder.sh structure; by default runs FULL main BORD + ALL ablations,
# evaluating Base Student, ALL Experts 0..K-1, Expert Oracle (Union pass@1), Subspace Sum, TIES, and Phase-2 Final.
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
# Reuse already-downloaded OS-VDKL Qwen2.5-Coder models & Teacher-7B WizardCoder data
ASSETS_DIR="${BORD_QWEN_ASSETS_DIR:-${OS_VDKL_QWEN_BASE:-/mnt/local/${PROJECT_NAME}/os_vdkl_qwen_coder}}"
BASE_DIR="${BORD_QWEN_BASE:-${BASE_DIR:-/mnt/local/${PROJECT_NAME}/bord_qwen_coder}}"
VENV="${BORD_VENV:-${OS_VDKL_VENV:-${ENV_DIR:-/mnt/local/uvenvs/os-vdkl}}}"
RESULTS_ROOT="${BORD_QWEN_RESULTS_ROOT:-${ROOT}/results_qwen_coder}"

GPU_IDS="${BORD_GPU_IDS:-${OS_VDKL_GPU_IDS:-6,7}}"
MIN_FREE_MB="${BORD_MIN_FREE_MB:-${OS_VDKL_MIN_FREE_MB:-50000}}"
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
JOB_LOG="${RESULTS_ROOT}/logs/job_bord_qwen_coder_$(date +%Y%m%d_%H%M%S).log"
export JOB_LOG
export BORD_HF_PUSH="${BORD_HF_PUSH:-1}"
export BORD_HF_LOG_REPO="${BORD_HF_LOG_REPO:-sonspeed/bord-results}"
export BORD_HF_QWEN_MODEL_REPO="${BORD_HF_QWEN_MODEL_REPO:-sonspeed/bord-qwen}"
exec > >(tee -a "${JOB_LOG}") 2>&1

echo "=== BORD Qwen2.5-Coder FULL job start: $(date '+%F %T') ==="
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
# 1. MAIN BORD RUN (Qwen2.5-Coder 7B -> 1.5B, WASD Table 8)
#    Full-Vocab RKL + Full-Vocab JSD (same loss as GPT-2 full), K=3, r=16,
#    gamma=0.5, mu=0.02, Subspace Sum lam* init, Phase-2 Group-Mixture Q_bar_P1.
# ============================================================================
MAIN_RUN="bord_qwen_main_k3_r16_fullvocab_g0p5_mu0p02"
echo; echo ">>> [1/9] MAIN BORD Qwen2.5-Coder (Full-Vocab + Full JSD, K=3 r=16, Bi-Ortho mu=0.02, Q_bar_P1)"
VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
    RUN_NAME="${MAIN_RUN}" \
    bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

if [ "${RUN_ABLATIONS}" = "1" ]; then
    # ------------------------------------------------------------------------
    # 2. Ablation A1: Single-LoRA matched total rank (K=1, r=48 = K*r, Full-Vocab)
    # ------------------------------------------------------------------------
    echo; echo ">>> [2/9] ABLATION A1: Single-LoRA matched rank (K=1, r=48, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full \
        K=1 RANK=48 ALPHA=192 INIT_SCALE=0.01 GAMMA_MAX=0.0 MU_ORTHO=0.0 ORTHO_MODE=none \
        SUM_LAMBDAS="1.0" INCLUDE_TIES=0 P2_INIT=sum P2_ANCHOR=group_mix \
        RUN_NAME="bord_qwen_abl_A1_single_lora_r48_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    # ------------------------------------------------------------------------
    # 3-4. Ablation A4: Gamma sweep (gamma=0.0 no splitting; gamma=1.0 boundary check)
    # ------------------------------------------------------------------------
    echo; echo ">>> [3/9] ABLATION A4a: gamma_max=0.0 (no JSD repulsion, r=16, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        GAMMA_MAX=0.0 \
        RUN_NAME="bord_qwen_abl_A4a_gamma0p0_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    echo; echo ">>> [4/9] ABLATION A4b: gamma_max=1.0 (Theorem 4.3 boundary check, r=16, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        GAMMA_MAX=1.0 \
        RUN_NAME="bord_qwen_abl_A4b_gamma1p0_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    # ------------------------------------------------------------------------
    # 5. Ablation A5: B-only ortho (like old OS-VDKL) vs Bi-ortho (A+B)
    # ------------------------------------------------------------------------
    echo; echo ">>> [5/9] ABLATION A5: B-only orthogonality (no A-ortho, r=16, Full-Vocab)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        ORTHO_MODE=b_only \
        RUN_NAME="bord_qwen_abl_A5_b_only_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    # ------------------------------------------------------------------------
    # 6. Ablation A6: TIES Merge init vs BORD Subspace Sum init (controlled P1 from MAIN)
    # ------------------------------------------------------------------------
    echo; echo ">>> [6/9] ABLATION A6: TIES merge init for Phase 2 (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_INIT=ties \
        RUN_NAME="bord_qwen_abl_A6_ties_init_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    # ------------------------------------------------------------------------
    # 7. Ablation A7: Phase-2 single best expert p_E anchor vs Group Mixture Q_bar_P1
    # ------------------------------------------------------------------------
    echo; echo ">>> [7/9] ABLATION A7: Phase-2 single expert p_E anchor (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_ANCHOR=single_expert \
        RUN_NAME="bord_qwen_abl_A7_p2_single_expert_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    # ------------------------------------------------------------------------
    # 8-9. Reviewer-2 Ablations B1 & B2 (vs direct raw Teacher RKL)
    # ------------------------------------------------------------------------
    echo; echo ">>> [8/9] ABLATION B1: Direct 1-Phase FKL(p_T||q_S) + beta*RKL(q_S||p_T)"
    SKIP_PHASE1=1 P2_ANCHOR=teacher \
        RUN_NAME="bord_qwen_abl_B1_direct_1phase_teacher_v2" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b

    echo; echo ">>> [9/9] ABLATION B2: Phase-1 Subspace Sum Init + Phase-2 RKL(q_S||p_T) (reuses MAIN P1)"
    VOCAB_MODE=full_vocab JSD_SCOPE=full K=3 RANK=16 ALPHA=64 INIT_SCALE=0.01 MU_ORTHO=0.02 \
        REUSE_P1_RUN="${MAIN_RUN}" P2_ANCHOR=teacher \
        RUN_NAME="bord_qwen_abl_B2_p2_anchor_teacher_r16_fullvocab" \
        bash "${ROOT}/scripts/run_bord.sh" --preset qwen25_coder_1.5b
fi

# Print master summary across all completed Qwen2.5-Coder runs
python - "${RESULTS_ROOT}" <<'PY'
import glob, json, os, sys
root = sys.argv[1]
paths = sorted(glob.glob(os.path.join(root, "*", "analysis_metrics.json")))
if paths:
    print("\n================ BORD QWEN2.5-CODER MASTER SUMMARY ================")
    print(f"{'Run':<44} | {'Base':>6} | {'ExpMean':>7} | {'Oracle':>6} | {'Merge':>6} | {'Final':>6} | {'Verdicts'}")
    print("-" * 112)
    for p in paths:
        tag = os.path.basename(os.path.dirname(p))
        d = json.load(open(p, encoding="utf-8"))
        def _avg(r): return 0.5 * (r["humaneval"]["pass@1"] + r["mbpp_full"]["pass@1"])
        runs = {}
        for r in d.get("runs", []):
            low = r["label"].lower()
            role = "base" if "base" in low else ("merged_sum_best" if "merged" in low and "sum" in low else ("merged_ties" if "ties" in low else ("final" if "phase-2" in low or "final" in low else "other")))
            runs[role] = _avg(r)
        g = d.get("gain_breakdown", {})
        ora = d.get("expert_oracle", {}).get("avg_union_pass@1")
        vs = ",".join(f"{v['status']}" for v in d.get("theorem_verdicts", []))
        base = f"{runs['base']:.2f}" if "base" in runs else "-"
        emean = f"{g['experts_mean_avg_pass1']:.2f}" if "experts_mean_avg_pass1" in g else "-"
        ostr = f"{ora:.2f}" if ora is not None else "-"
        mval = runs.get("merged_sum_best", runs.get("merged_ties"))
        mstr = f"{mval:.2f}" if mval is not None else "-"
        fstr = f"{runs['final']:.2f}" if "final" in runs else "-"
        print(f"{tag:<44} | {base:>6} | {emean:>7} | {ostr:>6} | {mstr:>6} | {fstr:>6} | {vs}")
PY
if [ "${BORD_HF_PUSH:-1}" = "1" ]; then
    HF_HUB_OFFLINE=0 python "${ROOT}/tools/push_bord_hf.py" \
        --family qwen_coder --run-tag master \
        --results-dir "${RESULTS_ROOT}" \
        --extra-file "${JOB_LOG}" \
        --log-repo "${BORD_HF_LOG_REPO}" \
        --model-repo "${BORD_HF_QWEN_MODEL_REPO}" \
        || echo "[hf] master summary push failed"
fi
echo "=== BORD Qwen2.5-Coder FULL job finished: $(date '+%F %T') ==="
