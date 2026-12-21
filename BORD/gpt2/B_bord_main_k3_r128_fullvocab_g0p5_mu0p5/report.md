# BORD ROUGE-L vs WASD Table 3 (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, protocol B)

Mean ± std over evaluation seeds 10, 20, 30, 40, 50. Paper rows from WASD (arXiv:2610.07706).

| Method | Dolly | SelfInst | Vicuna | S-NI | UnNI | Avg |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (paper) | 26.93 | 14.77 | 16.43 | 27.19 | 31.43 | 23.35 |
| GKD (paper) | 23.86 | 11.21 | 14.63 | 19.43 | 22.28 | 18.28 |
| TAID (paper) | 25.44 | 12.55 | 16.65 | 24.45 | 26.70 | 21.16 |
| DistiLLM (SKL) (paper) | 25.39 | 12.42 | 16.21 | 25.13 | 26.94 | 21.22 |
| DistiLLM (SRKL) (paper) | 25.10 | 12.01 | 17.40 | 25.39 | 26.40 | 21.26 |
| ABKD (paper) | 26.15 | 12.56 | 17.24 | 27.07 | 29.03 | 22.41 |
| CSD (paper) | 25.91 | 12.97 | 16.80 | 26.90 | 28.51 | 22.22 |
| AMiD (paper) | 26.39 | 14.18 | 16.81 | 29.11 | 30.78 | 23.45 |
| WASD (paper) | 27.07 | 14.34 | 17.25 | 29.60 | 31.86 | 24.02 |
| **Phase-2 Final (B_bord_main_k3_r128_fullvocab_g0p5_mu0p5)** | **23.37** ± 0.34 | **11.71** ± 0.58 | **14.32** ± 0.16 | **23.51** ± 0.38 | **25.19** ± 0.13 | **19.62** |

## Difference from WASD (paper)

| Method | Dolly | SelfInst | Vicuna | S-NI | UnNI | Avg |
|---|---:|---:|---:|---:|---:|---:|
| Phase-2 Final (B_bord_main_k3_r128_fullvocab_g0p5_mu0p5) | -3.70 | -2.63 | -2.93 | -6.09 | -6.67 | -4.40 |

## BORD Theorem Verification & Conclusion Dashboard

| Check | Status | Measured Evidence |
|---|---|---|
| Theorem 4.3 (Anti-Tail Bound) | **WARN** | `q_rest_mean=0.0683 vs p_rest=0.0019; q_rest_max=0.1014 vs bound=0.0019; rkl_expert_gap=0.1036` |
| Theorem 4.1 & Prop 4.5 (Mode Splitting) | **PASS** | `jsd=0.11689, entropy_gain=0.11689, gamma=0.500` |
| Theorem 4.6 (Bi-Orthogonal Merge) | **PASS** | `a_ortho=0.00156, b_ortho=0.00747, pythagoras_ratio=1.4123 (ideal ~1.0), svd_rank_retention=0.4667` |
| Phase-2 Optimization & SGO Health | **PASS** | `fkl_delta=-1.3224, sgo_mean=0.065, max_thr=0.10, student_H_end=1.4007` |

## Phase-1 Bridge & Bi-Orthogonal Subspace Sum Diagnostics

- `a_ortho_mean=0.001558`, `b_ortho_mean=0.007474`, `bi_ortho_total=0.009031`
- `pythagoras_norm_ratio=1.412342` (ideal ~1.0 = zero cancellation), `svd_effective_rank_retention=0.466694`
- Mean pairwise expert cosine (global): `0.206213`
- Expert relative norms `||dW_k||/||W_0||`: `[0.037965, 0.036053, 0.037781]` | `cos(sum, experts)=[0.685836, 0.677421, 0.694902]`
- Selected Bridge init: `merged_ties` (`lam*=0.333333`), Phase-2 anchor: `group_mix`

## Phase-1 Selected Checkpoint Diagnostics (step 1785)

```json
{
  "num_logged_steps": 486,
  "tail_window": 20,
  "selected_step": 1785,
  "step_range": [
    1708,
    1784
  ],
  "loss": 7.581985,
  "ds_loss": 4.240181,
  "lm_loss": 0.0,
  "pt_loss": 3.341804,
  "grad_norm": 1.186598,
  "sgo_frac": 0.19375,
  "adaptive_threshold": 0.2,
  "l_group_rkl": 4.235665,
  "l_rkl": 4.294112,
  "jsd_top": 0.116894,
  "gamma": 0.5,
  "r_bi_ortho": 0.009032,
  "a_ortho": 0.001558,
  "b_ortho": 0.007474,
  "q_rest_mean": 0.068329,
  "q_rest_max": 0.101432,
  "p_rest_mean": 0.001896,
  "rkl_expert_min": 4.242342,
  "rkl_expert_max": 4.345971,
  "rkl_expert_gap": 0.103629,
  "entropy_gain": 0.116894,
  "student_entropy": 0.674493,
  "teacher_entropy": 0.138147,
  "lora_delta_rms": 0.005117
}
```

## Phase-1 Training Tail-Window Diagnostics

```json
{
  "num_logged_steps": 486,
  "tail_window": 20,
  "step_range": [
    1708,
    1784
  ],
  "loss": 7.581985,
  "ds_loss": 4.240181,
  "lm_loss": 0.0,
  "pt_loss": 3.341804,
  "grad_norm": 1.186598,
  "sgo_frac": 0.19375,
  "adaptive_threshold": 0.2,
  "l_group_rkl": 4.235665,
  "l_rkl": 4.294112,
  "jsd_top": 0.116894,
  "gamma": 0.5,
  "r_bi_ortho": 0.009032,
  "a_ortho": 0.001558,
  "b_ortho": 0.007474,
  "q_rest_mean": 0.068329,
  "q_rest_max": 0.101432,
  "p_rest_mean": 0.001896,
  "rkl_expert_min": 4.242342,
  "rkl_expert_max": 4.345971,
  "rkl_expert_gap": 0.103629,
  "entropy_gain": 0.116894,
  "student_entropy": 0.674493,
  "teacher_entropy": 0.138147,
  "lora_delta_rms": 0.005117
}
```

## Phase-1 Whole-Run Health & SGO Summary

```json
{
  "num_logged_windows": 486,
  "max_global_step": 1784,
  "sgo_mean_frac": 0.138117,
  "sgo_max_frac": 0.625,
  "sgo_nonzero_windows": 269,
  "adaptive_threshold_init": 0.0,
  "adaptive_threshold_max": 0.2,
  "grad_norm_mean": 1.1936,
  "grad_norm_max": 1.7595,
  "loss_start": 9.3799,
  "loss_end": 7.582,
  "loss_delta": -1.7979,
  "ds_loss_start": 5.908,
  "ds_loss_end": 4.2402,
  "ds_loss_delta": -1.6678,
  "pt_loss_start": 3.4719,
  "pt_loss_end": 3.3418,
  "pt_loss_delta": -0.1301,
  "l_rkl_start": 6.0578,
  "l_rkl_end": 4.2941,
  "l_rkl_delta": -1.7637,
  "jsd_top_start": 0.0856,
  "jsd_top_end": 0.1169,
  "jsd_top_delta": 0.0313,
  "student_entropy_start": 1.824,
  "student_entropy_end": 0.6745,
  "student_entropy_delta": -1.1495,
  "teacher_entropy_start": 0.0162,
  "teacher_entropy_end": 0.1381,
  "teacher_entropy_delta": 0.1219
}
```

## Phase-2 Selected Checkpoint Diagnostics (step 1428)

```json
{
  "num_logged_steps": 1785,
  "tail_window": 20,
  "selected_step": 1428,
  "step_range": [
    1352,
    1428
  ],
  "loss": 5.491803,
  "ds_loss": 2.152936,
  "lm_loss": 1.897061,
  "pt_loss": 3.338867,
  "grad_norm": 2.220992,
  "sgo_frac": 0.0,
  "adaptive_threshold": 0.0,
  "student_entropy": 1.307353,
  "teacher_entropy": 0.016687,
  "fkl_teacher": 1.902723,
  "rkl_anchor": 0.621101,
  "rkl_teacher": 5.021621,
  "beta": 0.402871
}
```

## Phase-2 Training Tail-Window Diagnostics

```json
{
  "num_logged_steps": 1785,
  "tail_window": 20,
  "step_range": [
    7064,
    7140
  ],
  "loss": 4.77126,
  "ds_loss": 1.444307,
  "lm_loss": 2.378296,
  "pt_loss": 3.326953,
  "grad_norm": 1.926742,
  "sgo_frac": 0.075,
  "adaptive_threshold": 0.1,
  "student_entropy": 1.400747,
  "teacher_entropy": 0.072889,
  "fkl_teacher": 1.441659,
  "rkl_anchor": 0.926335,
  "rkl_teacher": 4.30423,
  "beta": 0.002871
}
```

## Phase-2 Whole-Run Health & SGO Summary

```json
{
  "num_logged_windows": 1785,
  "max_global_step": 7140,
  "sgo_mean_frac": 0.064776,
  "sgo_max_frac": 0.625,
  "sgo_nonzero_windows": 631,
  "adaptive_threshold_init": 0.0,
  "adaptive_threshold_max": 0.1,
  "grad_norm_mean": 2.2412,
  "grad_norm_max": 9.6451,
  "loss_start": 6.2491,
  "loss_end": 4.7713,
  "loss_delta": -1.4779,
  "ds_loss_start": 2.8605,
  "ds_loss_end": 1.4443,
  "ds_loss_delta": -1.4162,
  "pt_loss_start": 3.3887,
  "pt_loss_end": 3.327,
  "pt_loss_delta": -0.0617,
  "fkl_teacher_start": 2.764,
  "fkl_teacher_end": 1.4417,
  "fkl_teacher_delta": -1.3224,
  "rkl_anchor_start": 0.3545,
  "rkl_anchor_end": 0.9263,
  "rkl_anchor_delta": 0.5718,
  "rkl_teacher_start": 5.0662,
  "rkl_teacher_end": 4.3042,
  "rkl_teacher_delta": -0.762,
  "student_entropy_start": 0.7453,
  "student_entropy_end": 1.4007,
  "student_entropy_delta": 0.6554,
  "teacher_entropy_start": 0.0162,
  "teacher_entropy_end": 0.0729,
  "teacher_entropy_delta": 0.0567
}
```

## Evaluation Generation Lengths (tokens)

```json
{
  "5_eval_0.1B_1.5B#bord_B_bord_main_k3_r128_fullvocab_g0p5_mu0p5_phase2_1428.log": {
    "dolly": 53.14,
    "self_inst": 51.27,
    "vicuna": 93.6,
    "sinst_11_": 34.24,
    "uinst_11_": 33.45,
    "avg": 53.14
  }
}
```
