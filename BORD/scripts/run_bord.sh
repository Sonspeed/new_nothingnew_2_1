#!/usr/bin/env bash
# Unified Offline BORD (Bi-Orthogonal Reverse-KL Distillation) End-to-End Pipeline.
#
# Usage:
#   bash scripts/run_bord.sh --preset gpt2_0.1b
#   bash scripts/run_bord.sh --preset gpt2_0.1b_nolm
#   bash scripts/run_bord.sh --preset qwen25_coder_1.5b
#
# Stages (all resumable, strictly offline, torchrun --standalone with zero fixed ports):
#   0. Verify offline assets (+ optional offline Teacher-7B response gen for Qwen2.5-Coder)
#   1. Phase 1: Frozen-backbone K Bi-Orthogonal LoRA experts (L_RKL^(65) - gamma(t)*JSD + mu*R_bi_ortho)
#   2. Bridge: Fold expert0..K-1, Scaled Subspace Sum W_0 + lam*sum(Delta W_k), optional TIES + Theorem 4.6 diagnostics
#   3. Dev validation of ALL candidates -> select best lambda* & Phase-2 anchor (default: Q_bar_P1 group_mix)
#   4. Phase 2: Full-parameter refinement from W_merged(lam*) anchored to Q_bar_P1 + export best ckpt
#   5. Fair multi-candidate evaluation of Base, ALL Experts 0..K-1, Merged Subspace Sum (lam*), TIES, and Phase-2 Final
#   6. Unified report + BORD Theorem 1-5 Verification & Conclusion Dashboard + analysis_metrics.json

set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${ROOT}"

PRESET="${PRESET:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --preset)
            PRESET="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1 (expected --preset <name>)" >&2
            exit 1
            ;;
    esac
done

if [ -z "${PRESET}" ]; then
    echo "ERROR: pass --preset <gpt2_0.1b|gpt2_0.1b_nolm|qwen25_coder_1.5b|/path/to/preset.env>" >&2
    exit 1
fi

PROJECT_NAME="${PROJECT_NAME:-aiskylimit_new_nothingnew_2}"
GPUS="${GPUS:-1}"
TOTAL_ITERS="${TOTAL_ITERS:-}"

if [ -f "${PRESET}" ]; then
    PRESET_FILE="${PRESET}"
elif [ -f "${ROOT}/configs/presets/${PRESET}.env" ]; then
    PRESET_FILE="${ROOT}/configs/presets/${PRESET}.env"
else
    echo "ERROR: preset not found: ${PRESET}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${PRESET_FILE}"

LR_P1="${LR_P1:-${LR:-1e-4}}"
LR_P2="${LR_P2:-${LR:-5e-5}}"
ASSETS_DIR="${ASSETS_DIR:-${BASE_DIR}}"

compute_grad_acc() {
    local target_batch=$1 gpus=$2 micro_hint=$3 explicit_acc=$4
    if [ -n "${explicit_acc}" ]; then
        if [ $((target_batch % (gpus * explicit_acc))) -ne 0 ]; then
            echo "ERROR: BATCH=${target_batch} not divisible by GPUS*GRAD_ACC=$((gpus * explicit_acc))" >&2
            exit 1
        fi
        echo "${explicit_acc} $((target_batch / gpus / explicit_acc))"
        return
    fi
    local m="${micro_hint}"
    while [ "${m}" -ge 1 ]; do
        if [ $((target_batch % (gpus * m))) -eq 0 ]; then
            echo "$((target_batch / (gpus * m))) ${m}"
            return
        fi
        m=$((m / 2))
    done
    echo "ERROR: BATCH=${target_batch} not divisible by GPUS=${gpus}" >&2
    exit 1
}

read -r GRAD_ACC_P1 MICRO_BS_P1 <<< "$(compute_grad_acc "${BATCH}" "${GPUS}" "${MICRO_BS_P1}" "${GRAD_ACC_P1:-${GRAD_ACC:-}}")"
read -r GRAD_ACC_P2 MICRO_BS_P2 <<< "$(compute_grad_acc "${BATCH}" "${GPUS}" "${MICRO_BS_P2}" "${GRAD_ACC_P2:-${GRAD_ACC:-}}")"

# ---- Strict offline enforcement & vLLM spawn safety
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
export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONPATH="${ROOT}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CODE_BASE=HF
export HF_HOME="${HF_HOME:-${ASSETS_DIR}/.cache/huggingface}"
export TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"

MODELS_DIR="${ASSETS_DIR}/models"
DATA_ROOT="${ASSETS_DIR}/data"
DS_CONFIG="${ROOT}/configs/deepspeed/ds_config_zero1_bf16.json"
PROTOCOL_OPTS=()

if [ "${FAMILY}" = "gpt2" ]; then
    PROCESSED_DATA_ROOT="${ASSETS_DIR}/processed_data"
    TRAIN_ROOT="${BASE_DIR}/results/gpt2/train"
    EVAL_SAVE_ROOT="${RESULTS_ROOT}/gpt2/eval_main"
    export DATA_ROOT TRAIN_ROOT EVAL_SAVE_ROOT

    TEACHER="${TEACHER_PATH:-${MODELS_DIR}/teacher-gpt2-1.5B}"
    DATA_DIR="${PROCESSED_DATA_ROOT}/dolly/full/gpt2"
    LM_DATA_DIR="${LM_DATA_DIR:-${PROCESSED_DATA_ROOT}/openwebtext/gpt2/512/10M}"
    REL="0.1B_1.5B#bord/${PROTOCOL}_${RUN_NAME}"
    RUN_TAG="${PROTOCOL}_${RUN_NAME}"

    if [ "${PROTOCOL}" = "B" ]; then
        STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/init-gpt2-120M}"
        P1_TYPE="adaptive-bord-p1"
        P2_TYPE="adaptive-bord-p2"
        PROTOCOL_OPTS=(--lm-data-dir "${LM_DATA_DIR}" --student-gen --gen-num-beams 1 --gen-top-p 1.0
                       --init-threshold 0.0 --loss-eps 0.1 --capacity 1000)
    elif [ "${PROTOCOL}" = "A" ]; then
        STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/gpt2-base}"
        P1_TYPE="bord-p1"
        P2_TYPE="bord-p2"
    else
        echo "ERROR: GPT-2 PROTOCOL must be A or B (got: ${PROTOCOL})" >&2
        exit 1
    fi
elif [ "${FAMILY}" = "qwen_coder" ]; then
    TRAIN_ROOT="${BASE_DIR}/results/qwen_coder/train"
    TEACHER="${TEACHER_PATH:-${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct}"
    STUDENT_INIT="${STUDENT_INIT_PATH:-${MODELS_DIR}/Qwen2.5-Coder-1.5B-Instruct}"
    RAW_SPLIT_DIR="${ASSETS_DIR}/processed_data/wizardcoder"
    TEACHER_DATA_DIR="${ASSETS_DIR}/processed_data/wizardcoder_teacher7b"
    if [ "${USE_TEACHER_GEN}" = "1" ]; then
        DATA_DIR="${TEACHER_DATA_DIR}"
    else
        DATA_DIR="${RAW_SPLIT_DIR}"
    fi
    P1_TYPE="bord-p1"
    P2_TYPE="bord-p2"
    REL="1.5B_7B#bord/${RUN_NAME}"
    RUN_TAG="${RUN_NAME}"
else
    echo "ERROR: unsupported FAMILY=${FAMILY}" >&2
    exit 1
fi

RUN_DIR="${TRAIN_ROOT}/${REL}"
P1_DIR="${RUN_DIR}/phase1"
CACHE="${RUN_DIR}/cache"
P2_DIR="${RUN_DIR}/phase2"
SAVED_MODEL_DIR="${BASE_DIR}/saved_models/${RUN_TAG}"
RUN_RESULTS_DIR="${RESULTS_ROOT}/${RUN_TAG}"
LOG_DIR="${RUN_RESULTS_DIR}/logs"
mkdir -p "${P1_DIR}" "${CACHE}" "${P2_DIR}" "${SAVED_MODEL_DIR}" "${LOG_DIR}" "${TMPDIR}"

BORD_HF_PUSH="${BORD_HF_PUSH:-1}"
BORD_HF_LOG_REPO="${BORD_HF_LOG_REPO:-sonspeed/bord-results}"
if [ "${FAMILY}" = "qwen_coder" ]; then
    BORD_HF_MODEL_REPO="${BORD_HF_MODEL_REPO:-${BORD_HF_QWEN_MODEL_REPO:-sonspeed/bord-qwen}}"
else
    BORD_HF_MODEL_REPO="${BORD_HF_MODEL_REPO:-${BORD_HF_GPT2_MODEL_REPO:-sonspeed/bord-gpt2}}"
fi
HF_WATCH_PID=""
HF_STOP_FILE="${TMPDIR}/bord_hf_stop_${RUN_TAG}_$$"
export BORD_HF_PUSH BORD_HF_LOG_REPO BORD_HF_MODEL_REPO

hf_push_args() {
    HF_PUSH_ARGS=(
        --family "${FAMILY}"
        --run-tag "${RUN_TAG}"
        --results-dir "${RUN_RESULTS_DIR}"
        --run-dir "${RUN_DIR}"
        --saved-model-dir "${SAVED_MODEL_DIR}"
        --log-repo "${BORD_HF_LOG_REPO}"
        --model-repo "${BORD_HF_MODEL_REPO}"
    )
    if [ -n "${JOB_LOG:-}" ]; then
        HF_PUSH_ARGS+=(--extra-file "${JOB_LOG}")
    fi
}

hf_push_now() {
    if [ "${BORD_HF_PUSH}" != "1" ]; then
        return 0
    fi
    hf_push_args
    HF_HUB_OFFLINE=0 python "${ROOT}/tools/push_bord_hf.py" "${HF_PUSH_ARGS[@]}" || echo "[hf] push failed; training continues"
}

start_hf_watch() {
    if [ "${BORD_HF_PUSH}" != "1" ]; then
        echo "[hf] BORD_HF_PUSH=0, skip Hub upload"
        return 0
    fi
    rm -f "${HF_STOP_FILE}"
    hf_push_args
    HF_HUB_OFFLINE=0 python "${ROOT}/tools/push_bord_hf.py" \
        "${HF_PUSH_ARGS[@]}" --watch --stop-file "${HF_STOP_FILE}" \
        > >(tee -a "${LOG_DIR}/hf_push.log") 2>&1 &
    HF_WATCH_PID=$!
    echo "[hf] watching train logs/models -> ${BORD_HF_LOG_REPO} and ${BORD_HF_MODEL_REPO} (pid ${HF_WATCH_PID})"
}

stop_hf_watch() {
    if [ -n "${HF_WATCH_PID}" ]; then
        touch "${HF_STOP_FILE}"
        wait "${HF_WATCH_PID}" || true
        HF_WATCH_PID=""
    fi
    hf_push_now || true
}

T0=$(date +%s)
stage() { echo; echo "==================== [$(date '+%F %T') | +$(( $(date +%s) - T0 ))s] $* ===================="; }

sync_small_results() {
    mkdir -p "${RUN_RESULTS_DIR}/phase1" "${RUN_RESULTS_DIR}/cache" "${RUN_RESULTS_DIR}/phase2" "${RUN_RESULTS_DIR}/eval_summary"
    for f in log.txt train_metrics.jsonl val_metrics.jsonl val_scores.json time_estimate.json args.json; do
        [ -f "${P1_DIR}/${f}" ] && cp -f "${P1_DIR}/${f}" "${RUN_RESULTS_DIR}/phase1/${f}" || true
        [ -f "${P2_DIR}/${f}" ] && cp -f "${P2_DIR}/${f}" "${RUN_RESULTS_DIR}/phase2/${f}" || true
    done
    [ -f "${SAVED_MODEL_DIR}/best/best_step.txt" ] && cp -f "${SAVED_MODEL_DIR}/best/best_step.txt" "${RUN_RESULTS_DIR}/phase2/best_step.txt" || true
    for f in manifest.json bridge_diagnostics.json selection.json phase1_step.txt; do
        [ -f "${CACHE}/${f}" ] && cp -f "${CACHE}/${f}" "${RUN_RESULTS_DIR}/cache/${f}" || true
    done
    if [ -d "${CACHE}/val" ]; then
        for d in "${CACHE}"/val/*; do
            [ -d "${d}" ] || continue
            local cname
            cname=$(basename "${d}")
            mkdir -p "${RUN_RESULTS_DIR}/cache/val/${cname}"
            for vf in log.txt val_metrics.jsonl; do
                [ -f "${d}/${vf}" ] && cp -f "${d}/${vf}" "${RUN_RESULTS_DIR}/cache/val/${cname}/${vf}" || true
            done
        done
    fi
    if [ -n "${EVAL_SAVE_ROOT:-}" ] && [ -d "${EVAL_SAVE_ROOT}/_summary" ]; then
        for sf in "${EVAL_SAVE_ROOT}/_summary"/*"${RUN_TAG}"*.txt; do
            [ -f "${sf}" ] && cp -f "${sf}" "${RUN_RESULTS_DIR}/eval_summary/$(basename "${sf}")" || true
        done
    fi
    hf_push_now || true
}

on_exit() {
    local code=$?
    sync_small_results || true
    stop_hf_watch || true
    echo
    if [ "${code}" != "0" ]; then
        echo "=== FAILED/STOPPED (exit ${code}) after $(( $(date +%s) - T0 ))s ==="
        echo "Logs & partial results: ${RUN_RESULTS_DIR}"
        echo "Checkpoints (resumable): ${RUN_DIR}"
    fi
}
trap on_exit EXIT
trap 'exit 143' TERM INT
start_hf_watch

launch_finetune() {
    local log=$1
    shift 1
    torchrun --standalone --nproc_per_node "${GPUS}" \
        "${ROOT}/finetune.py" "$@" 2>&1 | tee -a "${log}"
}

build_common_args() {
    local lr=$1 micro_bs=$2 grad_acc=$3 warmup_ratio=$4
    COMMON_ARGS=(
        --base-path "${ROOT}"
        --teacher-model-path "${TEACHER}"
        --ckpt-name "${CKPT_NAME}"
        --teacher-ckpt-name "${TEACHER_CKPT_NAME}"
        --n-gpu "${GPUS}"
        --model-type "${MODEL_TYPE}"
        --data-dir "${DATA_DIR}"
        --num-workers 4
        --dev-num "${DEV_NUM}"
        --train-num "${TRAIN_NUM}"
        --lr "${lr}"
        --batch-size "${micro_bs}"
        --gradient-accumulation-steps "${grad_acc}"
        --warmup-iters 0
        --warmup-ratio "${warmup_ratio}"
        --lr-decay-style cosine
        --weight-decay 1e-2
        --clip-grad 1.0
        --kd-ratio 1.0
        --max-length "${MAX_LENGTH}"
        --max-prompt-length "${MAX_PROMPT_LENGTH}"
        --do-train
        --do-valid
        --save-interval -1
        --eval-interval -1
        --log-interval "${LOG_INTERVAL}"
        --mid-log-num -1
        --seed "${SEED}"
        --deepspeed
        --deepspeed_config "${DS_CONFIG}"
        --student-temp "${STUDENT_TEMP}"
        --resume
        --tqdm
    )
    if [ "${TEACHER_FP16}" = "1" ]; then
        COMMON_ARGS+=(--teacher-model-fp16)
    fi
    if [ "${USE_CHAT_JSONL}" = "1" ]; then
        COMMON_ARGS+=(--json-data)
    fi
    if [ "${USE_GRAD_CKPT}" = "1" ]; then
        COMMON_ARGS+=(--gradient-checkpointing)
    fi
    if [ "${EVAL_GEN_DURING_TRAIN}" = "1" ]; then
        COMMON_ARGS+=(--eval-gen --do-sample --top-k 0 --top-p 1.0 --temperature 1.0)
    fi
    if [ -n "${TOTAL_ITERS}" ]; then
        COMMON_ARGS+=(--total-iters "${TOTAL_ITERS}")
    fi
    if [ ${#PROTOCOL_OPTS[@]} -gt 0 ]; then
        COMMON_ARGS+=("${PROTOCOL_OPTS[@]}")
    fi
}

echo "BORD Unified Pipeline | preset=${PRESET_FILE##*/} | family=${FAMILY} | run=${REL}"
echo "ASSETS_DIR=${ASSETS_DIR} | BASE_DIR=${BASE_DIR} | RESULTS_ROOT=${RESULTS_ROOT}"
echo "P1: freeze_base=${P1_FREEZE_BASE} | K=${K} r=${RANK} alpha=${ALPHA} layers=${LAYERS}"
echo "    vocab_mode=${VOCAB_MODE} (top_m=${TOP_M}, jsd_scope=${JSD_SCOPE}) | gamma_max=${GAMMA_MAX} (warmup=${GAMMA_WARMUP_RATIO}) | ortho=${ORTHO_MODE} (mu=${MU_ORTHO})"
echo "    batch=${BATCH} (${GPUS}x${MICRO_BS_P1}x${GRAD_ACC_P1}) | lr=${LR_P1} | epochs=${P1_EPOCHS}"
echo "Bridge: Subspace Sum lambdas=${SUM_LAMBDAS} | include_ties=${INCLUDE_TIES} | init=${P2_INIT} | anchor=${P2_ANCHOR}"
echo "P2: full-param | batch=${BATCH} (${GPUS}x${MICRO_BS_P2}x${GRAD_ACC_P2}) | lr=${LR_P2} | epochs=${P2_EPOCHS} | beta=${RKL_BETA} (${RKL_SCHEDULE})"
echo "Eval: suite=${EVAL_SUITE} | all_candidates=${EVAL_ALL_CANDIDATES} | all_sums=${EVAL_ALL_SUMS} | VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD}"

# Save complete self-contained run_config.json for reproducible analysis
python - "${RUN_RESULTS_DIR}/run_config.json" <<PY
import json, os, subprocess, sys
def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None
cfg = {
    "run_name": "${RUN_NAME}",
    "run_tag": "${RUN_TAG}",
    "rel": "${REL}",
    "preset": "${PRESET_FILE##*/}",
    "family": "${FAMILY}",
    "protocol": "${PROTOCOL}",
    "git_rev": _git_rev(),
    "gpus": int("${GPUS}"),
    "seed": int("${SEED}"),
    "batch": int("${BATCH}"),
    "skip_phase1": "${SKIP_PHASE1:-0}" == "1",
    "reuse_p1_run": "${REUSE_P1_RUN:-}",
    "phase1": {
        "freeze_base": "${P1_FREEZE_BASE}" == "1",
        "K": int("${K}"),
        "rank": int("${RANK}"),
        "alpha": float("${ALPHA}"),
        "dropout": float("${LORA_DROPOUT}"),
        "init_scale": float("${INIT_SCALE}"),
        "layers": "${LAYERS}",
        "targets": "${TARGETS}",
        "vocab_mode": "${VOCAB_MODE}",
        "top_m": int("${TOP_M}"),
        "jsd_scope": "${JSD_SCOPE}",
        "gamma_max": float("${GAMMA_MAX}"),
        "gamma_warmup_ratio": float("${GAMMA_WARMUP_RATIO}"),
        "ortho_mode": "${ORTHO_MODE}",
        "mu_ortho": float("${MU_ORTHO}"),
        "lr": float("${LR_P1}"),
        "epochs": int("${P1_EPOCHS}"),
    },
    "bridge": {
        "sum_lambdas": "${SUM_LAMBDAS}",
        "include_ties": "${INCLUDE_TIES}" == "1",
        "ties_density": float("${TIES_DENSITY}"),
        "ties_lambda": float("${TIES_LAMBDA}"),
        "p2_init": "${P2_INIT}",
        "p2_anchor": "${P2_ANCHOR}",
    },
    "phase2": {
        "lr": float("${LR_P2}"),
        "epochs": int("${P2_EPOCHS}"),
        "rkl_beta": float("${RKL_BETA}"),
        "rkl_schedule": "${RKL_SCHEDULE}",
        "expert_temp": float("${EXPERT_TEMP}"),
        "student_temp": float("${STUDENT_TEMP}"),
    },
}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(cfg, handle, indent=2)
    handle.write("\n")
PY

# ------------------------------------------------------------------ 0. verify & prepare offline assets
stage "0/6 verify offline assets & prepare data (${FAMILY})"
if [ "${FAMILY}" = "gpt2" ]; then
    python tools/os_block_prepare.py --protocol "${PROTOCOL}" --base-dir "${ASSETS_DIR}" \
        2>&1 | tee -a "${LOG_DIR}/0_prepare.log"
elif [ "${FAMILY}" = "qwen_coder" ]; then
    python tools/prepare_wizardcoder.py --base-dir "${ASSETS_DIR}" --dev-num "${DEV_NUM}" --seed "${SEED}" \
        2>&1 | tee -a "${LOG_DIR}/0_prepare.log"
    if [ "${USE_TEACHER_GEN}" = "1" ]; then
        stage "0b/6 offline Teacher-7B response generation (reuses cache if already generated)"
        torchrun --standalone --nproc_per_node "${GPUS}" "${ROOT}/tools/generate_teacher_data.py" \
            --teacher-model "${TEACHER}" \
            --in-dir "${RAW_SPLIT_DIR}" \
            --out-dir "${TEACHER_DATA_DIR}" \
            --batch-size "${TEACHER_GEN_BS}" \
            --max-prompt-length "${MAX_PROMPT_LENGTH}" \
            --max-new-tokens "${TEACHER_GEN_MAX_NEW}" \
            --temperature "${TEACHER_GEN_TEMP}" \
            --top-p "${TEACHER_GEN_TOP_P}" \
            --seed "${SEED}" \
            --max-samples "${TEACHER_GEN_MAX_SAMPLES}" \
            2>&1 | tee -a "${LOG_DIR}/0b_teacher_gen.log"
    fi
fi

# ------------------------------------------------------------------ 1. phase 1 (BORD K Bi-Orthogonal LoRAs)
SKIP_PHASE1="${SKIP_PHASE1:-0}"
REUSE_P1_RUN="${REUSE_P1_RUN:-}"
if [ "${SKIP_PHASE1}" = "1" ]; then
    stage "1-3/6 SKIP_PHASE1=1 (direct 1-phase baseline B1)"
    P2_MODEL="${STUDENT_INIT}"
    RKL_TARGET=""
    P2_ANCHOR="teacher"
else
    # Optional: reuse an identical completed Phase-1 + Bridge from a source run (e.g. A6/A7/B2 reusing MAIN)
    if [ -n "${REUSE_P1_RUN}" ] && [ ! -f "${CACHE}/.merged" ]; then
        if [ "${FAMILY}" = "gpt2" ]; then
            SRC_REL="0.1B_1.5B#bord/${PROTOCOL}_${REUSE_P1_RUN}"
            SRC_RUN_TAG="${PROTOCOL}_${REUSE_P1_RUN}"
        else
            SRC_REL="1.5B_7B#bord/${REUSE_P1_RUN}"
            SRC_RUN_TAG="${REUSE_P1_RUN}"
        fi
        SRC_RUN_DIR="${TRAIN_ROOT}/${SRC_REL}"
        if [ -f "${SRC_RUN_DIR}/phase1/.done" ] && [ -f "${SRC_RUN_DIR}/cache/.merged" ] && [ -f "${SRC_RUN_DIR}/cache/phase1_step.txt" ]; then
            stage "1-2/6 reusing identical Phase-1 & Bridge cache from ${SRC_RUN_TAG}"
            SRC_STEP=$(tr -d '[:space:]' < "${SRC_RUN_DIR}/cache/phase1_step.txt")
            for f in log.txt train_metrics.jsonl val_metrics.jsonl val_scores.json time_estimate.json args.json; do
                [ -f "${SRC_RUN_DIR}/phase1/${f}" ] && cp -f "${SRC_RUN_DIR}/phase1/${f}" "${P1_DIR}/${f}" || true
            done
            ln -sfn "${SRC_RUN_DIR}/phase1/${SRC_STEP}" "${P1_DIR}/${SRC_STEP}"
            [ -d "${SRC_RUN_DIR}/phase1/final" ] && ln -sfn "${SRC_RUN_DIR}/phase1/final" "${P1_DIR}/final" || true
            touch "${P1_DIR}/.done"

            cp -f "${SRC_RUN_DIR}/cache/bridge_diagnostics.json" "${CACHE}/bridge_diagnostics.json"
            cp -f "${SRC_RUN_DIR}/cache/phase1_step.txt" "${CACHE}/phase1_step.txt"
            if [ -d "${SRC_RUN_DIR}/cache/val" ]; then
                mkdir -p "${CACHE}/val"
                cp -a "${SRC_RUN_DIR}/cache/val/." "${CACHE}/val/"
            fi
            python - "${SRC_RUN_DIR}/cache/manifest.json" "${CACHE}" "${P1_DIR}/${SRC_STEP}" <<'PY'
import json, os, sys
src_manifest, dst_cache, dst_p1_ckpt = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
m = json.load(open(src_manifest, encoding="utf-8"))
m["phase1_ckpt"] = dst_p1_ckpt
m["bridge_diagnostics"] = os.path.join(dst_cache, "bridge_diagnostics.json")
for sec in ("experts", "merged_sums"):
    for name, info in m.get(sec, {}).items():
        src_p = info["path"]
        dst_p = os.path.join(dst_cache, name)
        if os.path.islink(dst_p) or os.path.exists(dst_p):
            if os.path.islink(dst_p):
                os.unlink(dst_p)
        if not os.path.exists(dst_p):
            os.symlink(src_p, dst_p)
        info["path"] = dst_p
if "merged_ties" in m:
    src_p = m["merged_ties"]["path"]
    dst_p = os.path.join(dst_cache, "merged_ties")
    if os.path.islink(dst_p):
        os.unlink(dst_p)
    if not os.path.exists(dst_p):
        os.symlink(src_p, dst_p)
    m["merged_ties"]["path"] = dst_p
with open(os.path.join(dst_cache, "manifest.json"), "w", encoding="utf-8") as handle:
    json.dump(m, handle, indent=2)
    handle.write("\n")
PY
            touch "${CACHE}/.merged"
            # Also copy cached GPT-2 eval summaries for identical Phase-1 candidates (Base/Experts/Sums/TIES)
            if [ "${FAMILY}" = "gpt2" ] && [ -d "${EVAL_SAVE_ROOT}/_summary" ]; then
                SRC_SUM_PREFIX="${SRC_REL//\//_}"
                DST_SUM_PREFIX="${REL//\//_}"
                for suffix in base_student cache_expert0 cache_expert1 cache_expert2 cache_merged_sum_invK cache_merged_sum_invSqrtK cache_merged_sum_0p8 cache_merged_sum_1p0 cache_merged_ties; do
                    if [ -f "${EVAL_SAVE_ROOT}/_summary/${SRC_SUM_PREFIX}_${suffix}.txt" ] && [ ! -f "${EVAL_SAVE_ROOT}/_summary/${DST_SUM_PREFIX}_${suffix}.txt" ]; then
                        cp -f "${EVAL_SAVE_ROOT}/_summary/${SRC_SUM_PREFIX}_${suffix}.txt" "${EVAL_SAVE_ROOT}/_summary/${DST_SUM_PREFIX}_${suffix}.txt"
                    fi
                    if [ -f "${RESULTS_ROOT}/${SRC_RUN_TAG}/logs/5_eval_${SRC_SUM_PREFIX}_${suffix}.log" ] && [ ! -f "${LOG_DIR}/5_eval_${DST_SUM_PREFIX}_${suffix}.log" ]; then
                        cp -f "${RESULTS_ROOT}/${SRC_RUN_TAG}/logs/5_eval_${SRC_SUM_PREFIX}_${suffix}.log" "${LOG_DIR}/5_eval_${DST_SUM_PREFIX}_${suffix}.log"
                    fi
                done
            fi
        else
            echo "[warn] REUSE_P1_RUN=${REUSE_P1_RUN} source not completed yet (${SRC_RUN_DIR}); running Phase 1 from scratch."
        fi
    fi

    if [ ! -f "${P1_DIR}/.done" ]; then
        stage "1/6 phase 1: BORD K=${K} Bi-Orthogonal LoRA experts (vocab=${VOCAB_MODE}, gamma=${GAMMA_MAX}, mu=${MU_ORTHO})"
        build_common_args "${LR_P1}" "${MICRO_BS_P1}" "${GRAD_ACC_P1}" "${WARMUP_RATIO_P1}"
        P1_EXTRA=()
        if [ "${P1_FREEZE_BASE}" = "1" ]; then
            P1_EXTRA+=(--os-freeze-base)
        fi
        launch_finetune "${LOG_DIR}/1_phase1.log" "${COMMON_ARGS[@]}" \
            --model-path "${STUDENT_INIT}" --save "${P1_DIR}" --epochs "${P1_EPOCHS}" \
            --eval-batch-size "${P1_EVAL_BS}" --type "${P1_TYPE}" \
            --os-block "${P1_EXTRA[@]}" \
            --os-num-branches "${K}" --os-lora-rank "${RANK}" --os-lora-alpha "${ALPHA}" \
            --os-lora-dropout "${LORA_DROPOUT}" --os-init-scale "${INIT_SCALE}" \
            --os-block-layers "${LAYERS}" --os-block-targets "${TARGETS}" \
            --os-top-m "${TOP_M}" --os-mu-ortho "${MU_ORTHO}" \
            --bord-gamma-max "${GAMMA_MAX}" --bord-gamma-warmup-ratio "${GAMMA_WARMUP_RATIO}" \
            --bord-vocab-mode "${VOCAB_MODE}" --bord-jsd-scope "${JSD_SCOPE}" \
            --bord-ortho-mode "${ORTHO_MODE}" \
            --os-chunk-tokens "${CHUNK_TOKENS}" --os-teacher-temp 1.0
        test -f "${P1_DIR}/final/bord_lora.pt"
        touch "${P1_DIR}/.done"
    else
        stage "1/6 phase 1 already finished"
    fi
    sync_small_results

    # -------------------------------------------------------------- 2. bridge fold + Subspace Sum + diagnostics
    if [ ! -f "${CACHE}/.merged" ]; then
        stage "2/6 bridge: fold expert0..$((K - 1)) + Subspace Sum (${SUM_LAMBDAS}) + Theorem 4.6 diagnostics"
        P1_BEST=$(python tools/find_best_ckpt.py "${P1_DIR}" --metric "${VAL_METRIC}")
        echo "phase-1 best checkpoint (${VAL_METRIC}): step ${P1_BEST}"
        MERGE_EXTRA=()
        if [ "${INCLUDE_TIES}" = "1" ]; then
            MERGE_EXTRA+=(--include-ties --ties-density "${TIES_DENSITY}" --ties-lambda "${TIES_LAMBDA}")
        else
            MERGE_EXTRA+=(--no-ties)
        fi
        python tools/bord_merge.py \
            --phase1-ckpt "${P1_DIR}/${P1_BEST}" \
            --out "${CACHE}" \
            --sum-lambdas "${SUM_LAMBDAS}" \
            "${MERGE_EXTRA[@]}" \
            --save-dtype "${SAVE_DTYPE}" \
            2>&1 | tee -a "${LOG_DIR}/2_merge.log"
        echo "${P1_BEST}" > "${CACHE}/phase1_step.txt"
        touch "${CACHE}/.merged"
    else
        stage "2/6 merged checkpoints already cached"
    fi
    sync_small_results

    # -------------------------------------------------------------- 3. validate ALL candidates on dev split
    stage "3/6 validate ALL Phase-1 candidates (experts + Subspace Sums + TIES) on dev split (${VAL_METRIC})"
    CANDIDATES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));cs=sorted(m['experts'])+list(m.get('merged_sums',{}));cs+=['merged_ties'] if 'merged_ties' in m else [];print(' '.join(cs))")
    for name in ${CANDIDATES}; do
        out="${CACHE}/val/${name}"
        if [ -f "${out}/log.txt" ] && grep -q "test |" "${out}/log.txt"; then
            echo "${name}: cached"
            continue
        fi
        mkdir -p "${out}"
        VAL_OPTS=(
            --base-path "${ROOT}" --model-path "${CACHE}/${name}" --ckpt-name "${CKPT_NAME}"
            --n-gpu "${GPUS}" --model-type "${MODEL_TYPE}" --data-dir "${DATA_DIR}"
            --num-workers 2 --dev-num "${DEV_NUM}" --eval-batch-size "${EVAL_BS}"
            --max-length "${MAX_LENGTH}" --max-prompt-length "${MAX_PROMPT_LENGTH}"
            --do-eval --save "${out}" --seed "${SEED}" --type bord-val
            --deepspeed --deepspeed_config "${DS_CONFIG}"
        )
        if [ "${USE_CHAT_JSONL}" = "1" ]; then
            VAL_OPTS+=(--json-data)
        fi
        if [ "${EVAL_GEN_DURING_TRAIN}" = "1" ]; then
            VAL_OPTS+=(--eval-gen --do-sample --top-k 0 --top-p 1.0 --temperature 1.0)
        fi
        launch_finetune "${LOG_DIR}/3_val_${name}.log" "${VAL_OPTS[@]}"
    done

    python tools/bord_select.py \
        --cache "${CACHE}" --student-init "${P2_INIT}" --p2-anchor "${P2_ANCHOR}" \
        --sft-init "${STUDENT_INIT}" --metric "${VAL_METRIC}" \
        2>&1 | tee -a "${LOG_DIR}/3_select.log"
    RKL_TARGET=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['rkl_target_path'])")
    P2_MODEL=$(python -c "import json;print(json.load(open('${CACHE}/selection.json'))['student_init_path'])")
    BEST_SUM_NAME=$(python -c "import json;print(json.load(open('${CACHE}/selection.json')).get('best_sum') or '')")
    BEST_SUM_LAM=$(python -c "import json;print(json.load(open('${CACHE}/selection.json')).get('best_sum_lambda') or '')")
    sync_small_results
fi

# STOP_AFTER_P1=1: stop after Phase 1 -> bridge -> dev validation, evaluate the Phase-1 candidates
# (Base + Experts + best Subspace Sum + TIES) on the full benchmark suite, push, and skip Phase 2.
# Re-running later without it resumes at Phase 2 and reuses every cached Phase-1 eval.
P1_ONLY=0
if [ "${STOP_AFTER_P1:-0}" = "1" ] && [ "${SKIP_PHASE1}" != "1" ]; then
    P1_ONLY=1
fi

# ------------------------------------------------------------------ 4. phase 2 (full-param refinement anchored to Q_bar_P1)
if [ "${P1_ONLY}" = "1" ]; then
    stage "4/6 phase 2 SKIPPED (STOP_AFTER_P1=1; P2 init would be ${P2_MODEL##*/})"
elif [ ! -f "${P2_DIR}/.done" ]; then
    stage "4/6 phase 2: full-param refinement from ${P2_MODEL##*/} (anchor=${P2_ANCHOR}, beta=${RKL_BETA}, lr=${LR_P2})"
    build_common_args "${LR_P2}" "${MICRO_BS_P2}" "${GRAD_ACC_P2}" "${WARMUP_RATIO_P2}"
    P2_ANCHOR_ARGS=(--bord-p2-anchor "${P2_ANCHOR}" --expert-rkl-coef "${RKL_BETA}"
                    --expert-rkl-schedule "${RKL_SCHEDULE}" --expert-temp "${EXPERT_TEMP}"
                    --os-chunk-tokens "${CHUNK_TOKENS}")
    if [ -n "${RKL_TARGET}" ]; then
        P2_ANCHOR_ARGS+=(--expert-model-path "${RKL_TARGET}")
    fi
    launch_finetune "${LOG_DIR}/4_phase2.log" "${COMMON_ARGS[@]}" \
        --model-path "${P2_MODEL}" --save "${P2_DIR}" --epochs "${P2_EPOCHS}" \
        --eval-batch-size "${EVAL_BS}" --type "${P2_TYPE}" \
        "${P2_ANCHOR_ARGS[@]}"
    test -f "${P2_DIR}/final/config.json"
    touch "${P2_DIR}/.done"
else
    stage "4/6 phase 2 already finished"
fi
sync_small_results

P2_BEST=""
BEST_MODEL_EXPORT="${SAVED_MODEL_DIR}/best"
if [ "${P1_ONLY}" != "1" ]; then
    P2_BEST=$(python tools/find_best_ckpt.py "${P2_DIR}" --metric "${VAL_METRIC}")
fi
if [ "${P1_ONLY}" != "1" ] && [ ! -f "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}" ]; then
    stage "export best phase-2 model (step ${P2_BEST}) -> ${BEST_MODEL_EXPORT}"
    rm -rf "${BEST_MODEL_EXPORT}"
    mkdir -p "${BEST_MODEL_EXPORT}"
    cp -a "${P2_DIR}/${P2_BEST}/." "${BEST_MODEL_EXPORT}/"
    echo "${P2_BEST}" > "${BEST_MODEL_EXPORT}/best_step.txt"
    touch "${BEST_MODEL_EXPORT}/.saved_step_${P2_BEST}"
fi

# ------------------------------------------------------------------ 5 & 6. Full multi-candidate evaluation + Theorem Verification Report
EXPERT_NAMES=""
SUM_NAMES=""
if [ "${SKIP_PHASE1}" != "1" ] && [ -f "${CACHE}/manifest.json" ]; then
    EXPERT_NAMES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(sorted(m['experts'].keys())))")
    SUM_NAMES=$(python -c "import json;m=json.load(open('${CACHE}/manifest.json'));print(' '.join(m.get('merged_sums',{}).keys()))")
fi

if [ "${EVAL_SUITE}" = "gpt2_5bench" ]; then
    stage "5/6 fair GPT-2 evaluation (5 benchmarks x 5 seeds, Base + ALL Experts + Subspace Sum + TIES + Phase-2 Final)"
    mkdir -p "${EVAL_SAVE_ROOT}"
    REPORT_RUN_ARGS=()

    eval_gpt2_candidate() {
        local label=$1 model_dir=$2 tag=$3
        local summary_name
        summary_name=$(python -c '
import sys
parts = sys.argv[1].strip("/").split("/")
if parts[-1].isdigit():
    print(("_".join(parts[:-1]) + "#" + parts[-1]) if len(parts) > 1 else parts[-1])
else:
    print("_".join(parts))
' "${tag}")
        local summary="${EVAL_SAVE_ROOT}/_summary/${summary_name}.txt"
        if [ ! -f "${summary}" ]; then
            echo "--- evaluating [${label}] (${model_dir}) on ${GPUS} GPU(s) ---"
            VLLM_WORKER_MULTIPROC_METHOD=spawn MODEL_PATH_OVERRIDE="${model_dir}" \
                EVAL_GPUS="${GPUS}" EVAL_BATCH_SIZE="${FINAL_EVAL_BS}" \
                EVAL_BACKEND="${EVAL_BACKEND:-auto}" \
                bash "${ROOT}/scripts/gpt2/eval/run_eval.sh" "${tag}" \
                2>&1 | tee -a "${LOG_DIR}/5_eval_${tag//\//_}.log"
        else
            echo "--- cached [${label}]: ${summary} ---"
        fi
        test -f "${summary}"
        REPORT_RUN_ARGS+=(--run "${label}=${summary}")
    }

    if [ "${EVAL_ALL_CANDIDATES}" = "1" ]; then
        eval_gpt2_candidate "Base Student (${CKPT_NAME})" "${STUDENT_INIT}" "${REL}/base_student"
        if [ "${SKIP_PHASE1}" != "1" ]; then
            for exp in ${EXPERT_NAMES}; do
                eval_gpt2_candidate "Phase-1 Expert ${exp#expert}" "${CACHE}/${exp}" "${REL}/cache/${exp}"
            done
            if [ "${EVAL_ALL_SUMS}" = "1" ]; then
                for sname in ${SUM_NAMES}; do
                    if [ "${sname}" = "${BEST_SUM_NAME:-}" ]; then
                        eval_gpt2_candidate "Phase-1 Merged Subspace Sum (best lam*=${BEST_SUM_LAM})" "${CACHE}/${sname}" "${REL}/cache/${sname}"
                    else
                        eval_gpt2_candidate "Phase-1 Merged Subspace Sum (${sname#merged_sum_})" "${CACHE}/${sname}" "${REL}/cache/${sname}"
                    fi
                done
            elif [ -n "${BEST_SUM_NAME:-}" ] && [ -d "${CACHE}/${BEST_SUM_NAME}" ]; then
                eval_gpt2_candidate "Phase-1 Merged Subspace Sum (best lam*=${BEST_SUM_LAM})" "${CACHE}/${BEST_SUM_NAME}" "${REL}/cache/${BEST_SUM_NAME}"
            fi
            if [ -d "${CACHE}/merged_ties" ]; then
                eval_gpt2_candidate "Phase-1 Merged (TIES)" "${CACHE}/merged_ties" "${REL}/cache/merged_ties"
            fi
        fi
    fi
    if [ "${P1_ONLY}" != "1" ]; then
        eval_gpt2_candidate "Phase-2 Final (${RUN_TAG})" "${P2_DIR}/${P2_BEST}" "${REL}/phase2/${P2_BEST}"
    fi

    stage "6/6 unified BORD report & Theorem 1-5 Verification Dashboard (GPT-2 vs WASD)"
    REPORT_EXTRA=()
    [ -f "${CACHE}/bridge_diagnostics.json" ] && REPORT_EXTRA+=(--bridge-diagnostics "${CACHE}/bridge_diagnostics.json")
    [ -f "${CACHE}/selection.json" ] && REPORT_EXTRA+=(--selection-json "${CACHE}/selection.json")
    [ -f "${CACHE}/phase1_step.txt" ] && REPORT_EXTRA+=(--phase1-step-file "${CACHE}/phase1_step.txt")
    [ -f "${P1_DIR}/train_metrics.jsonl" ] && REPORT_EXTRA+=(--phase1-metrics "${P1_DIR}/train_metrics.jsonl")
    [ -f "${P1_DIR}/val_scores.json" ] && REPORT_EXTRA+=(--phase1-val-scores "${P1_DIR}/val_scores.json")
    [ -f "${P2_DIR}/train_metrics.jsonl" ] && REPORT_EXTRA+=(--phase2-metrics "${P2_DIR}/train_metrics.jsonl")
    [ -f "${P2_DIR}/val_scores.json" ] && REPORT_EXTRA+=(--phase2-val-scores "${P2_DIR}/val_scores.json")
    [ -n "${P2_BEST:-}" ] && REPORT_EXTRA+=(--phase2-best-step "${P2_BEST}")
    [ -d "${LOG_DIR}" ] && REPORT_EXTRA+=(--eval-logs-dir "${LOG_DIR}")
    [ -f "${RUN_RESULTS_DIR}/run_config.json" ] && REPORT_EXTRA+=(--run-config "${RUN_RESULTS_DIR}/run_config.json")

    python tools/bord_report.py \
        --protocol "${PROTOCOL}" \
        --out "${RUN_RESULTS_DIR}/report" \
        --analysis-out "${RUN_RESULTS_DIR}/analysis_metrics.json" \
        "${REPORT_EXTRA[@]}" \
        "${REPORT_RUN_ARGS[@]}" \
        2>&1 | tee -a "${LOG_DIR}/6_report.log"
    cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
    cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"
    cp -f "${RUN_RESULTS_DIR}/analysis_metrics.json" "${RUN_DIR}/analysis_metrics.json"

elif [ "${EVAL_SUITE}" = "code_pass1" ]; then
    stage "5/6 fair Code Generation pass@1 evaluation (Base + ALL Experts + Subspace Sum + TIES + Phase-2 Final)"
    CODE_EVAL_DIR="${RUN_RESULTS_DIR}/eval_code"
    mkdir -p "${CODE_EVAL_DIR}"

    CODE_RUN_ARGS=(--run "Base Student (Qwen2.5-Coder-1.5B)=${STUDENT_INIT}")
    if [ "${EVAL_ALL_CANDIDATES}" = "1" ] && [ "${SKIP_PHASE1}" != "1" ]; then
        for exp in ${EXPERT_NAMES}; do
            CODE_RUN_ARGS+=(--run "Phase-1 Expert ${exp#expert}=${CACHE}/${exp}")
        done
        if [ "${EVAL_ALL_SUMS}" = "1" ]; then
            for sname in ${SUM_NAMES}; do
                if [ "${sname}" = "${BEST_SUM_NAME:-}" ]; then
                    CODE_RUN_ARGS+=(--run "Phase-1 Merged Subspace Sum (best lam*=${BEST_SUM_LAM})=${CACHE}/${sname}")
                else
                    CODE_RUN_ARGS+=(--run "Phase-1 Merged Subspace Sum (${sname#merged_sum_})=${CACHE}/${sname}")
                fi
            done
        elif [ -n "${BEST_SUM_NAME:-}" ] && [ -d "${CACHE}/${BEST_SUM_NAME}" ]; then
            CODE_RUN_ARGS+=(--run "Phase-1 Merged Subspace Sum (best lam*=${BEST_SUM_LAM})=${CACHE}/${BEST_SUM_NAME}")
        fi
        if [ -d "${CACHE}/merged_ties" ]; then
            CODE_RUN_ARGS+=(--run "Phase-1 Merged (TIES)=${CACHE}/merged_ties")
        fi
    fi
    if [ "${P1_ONLY}" != "1" ]; then
        CODE_RUN_ARGS+=(--run "Phase-2 Final (${RUN_TAG})=${BEST_MODEL_EXPORT}")
    fi

    CODE_EVAL_PY="python"
    if [ "${EVAL_BACKEND:-auto}" != "hf" ]; then
        if ! python -c "import vllm, transformers, datasets" >/dev/null 2>&1; then
            for cand in "${OS_VDKL_EVAL_VENV:-}/bin/python" \
                        "/mnt/local/uvenvs/contra/bin/python" \
                        "/mnt/local/uvenvs/opsd/bin/python" \
                        "/mnt/local/uvenvs/grit/bin/python" \
                        "/mnt/local/uvenvs/fai/bin/python"; do
                if [ -x "${cand}" ] && "${cand}" -c "import vllm, transformers, datasets" >/dev/null 2>&1; then
                    CODE_EVAL_PY="${cand}"
                    break
                fi
            done
        fi
    fi

    CODE_EXTRA=()
    [ -f "${CACHE}/bridge_diagnostics.json" ] && CODE_EXTRA+=(--bridge-diagnostics "${CACHE}/bridge_diagnostics.json")
    [ -f "${CACHE}/selection.json" ] && CODE_EXTRA+=(--selection-json "${CACHE}/selection.json")
    [ -f "${P1_DIR}/train_metrics.jsonl" ] && CODE_EXTRA+=(--phase1-metrics "${P1_DIR}/train_metrics.jsonl")
    [ -f "${P2_DIR}/train_metrics.jsonl" ] && CODE_EXTRA+=(--phase2-metrics "${P2_DIR}/train_metrics.jsonl")

    VLLM_WORKER_MULTIPROC_METHOD=spawn "${CODE_EVAL_PY}" tools/eval_code_pass1.py \
        "${CODE_RUN_ARGS[@]}" \
        --data-root "${DATA_ROOT}" \
        --out-dir "${CODE_EVAL_DIR}" \
        --report-out "${RUN_RESULTS_DIR}/report" \
        --analysis-out "${RUN_RESULTS_DIR}/analysis_metrics.json" \
        "${CODE_EXTRA[@]}" \
        --batch-size "${FINAL_EVAL_BS}" \
        --max-new-tokens "${CODE_MAX_NEW_TOKENS}" \
        --timeout "${CODE_TIMEOUT}" \
        --workers "${CODE_WORKERS}" \
        --max-samples "${CODE_EVAL_MAX_SAMPLES}" \
        --backend "${EVAL_BACKEND:-auto}" \
        --gpu-memory-utilization "${EVAL_GPU_MEM_UTIL:-0.60}" \
        2>&1 | tee -a "${LOG_DIR}/5_eval_code.log"

    cp -f "${RUN_RESULTS_DIR}/report.md" "${RUN_DIR}/report.md"
    cp -f "${RUN_RESULTS_DIR}/report.json" "${RUN_DIR}/report.json"
    cp -f "${RUN_RESULTS_DIR}/analysis_metrics.json" "${RUN_DIR}/analysis_metrics.json"
else
    echo "ERROR: unsupported EVAL_SUITE=${EVAL_SUITE}" >&2
    exit 1
fi

sync_small_results
echo
if [ "${P1_ONLY}" = "1" ]; then
    echo "PHASE-1 ONLY DONE (STOP_AFTER_P1=1, Phase 2 not run) - $(( $(date +%s) - T0 ))s"
fi
echo "ALL DONE - $(( $(date +%s) - T0 ))s"
echo "report:           ${RUN_RESULTS_DIR}/report.md"
echo "analysis metrics: ${RUN_RESULTS_DIR}/analysis_metrics.json"
echo "logs & results:   ${RUN_RESULTS_DIR}"
echo "saved best model: ${BEST_MODEL_EXPORT}"
