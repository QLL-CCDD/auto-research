# W2-02 (`DS-FG`: De-Shortcut Flow Guidance) — Honest Falsification Archive (`FALS-23` / `L0`)

- **Date**: 2026-12-12
- **Pilot Queue ID**: `p87_w202_dsfg_pilot` (`P87`, early-stopped cleanly after 11 conditions / 330 strict FP32 paired CRN episodes, saving ~95 min L40S compute)
- **Backbone & Benchmark**: `pi05_libero_base` (3.3B, strict `torch.float32`, parameter-level verified) on public 3D `LIBERO-Object` (all 10 semantically unique tasks × 3 init states = `n = 30` paired CRN episodes per condition)
- **Raw Evidence Files**:
  - `experiments/w202_ds_fg/results/p84_dsfg_pi05.json` (`346,312` bytes, BOM-free UTF-8)
  - `experiments/w202_ds_fg/results/p84_preflight_physics.json` (`60/60` preflight verified: `S01 = 10.00 cm`, `S04 = 17.17 cm`, `min_clearance = 10.60 cm`, `max_bounce = 0.000 cm`)
- **Verdict**: **`STOP_FALSIFIED_L0` (`Veto 4` statistically significant degradation: `-40.00 pp`, exact McNemar `p = 0.001831`)**

## 1. Startup Sensitivity Audit (`pi05_libero_base`, 3.3B FP32)
- `state_l2_sensitivity = 0.057720` (`state_sensitive = True`)
- `vision_l2_sensitivity = 4.233359`
- `v_full_l2_norm = 8.6437` | `v_blind_l2_norm = 8.0102` | `cos(v_full, v_blind) = 0.8735`

## 2. Exact Verified Closed-Loop Results (`n = 30` Paired CRN per Condition)

| Regime | Method | SR (%) | Wins / Losses vs Vanilla | Exact McNemar `p` | Mean Replan (ms) | Mean Min EEF Dist New / Old (cm) |
|---|---|---:|---:|---:|---:|---:|
| `clean` | `vanilla_k10` | **100.00%** (30/30) | — | 1.000000 | 281.1 | 0.48 / 0.48 |
| `clean` | `blind_vision_probe` | 0.00% (0/30) | 0W / 30L | 0.000000 | 283.1 | 23.47 / 23.47 |
| `clean` | `state_frozen_veto1` | 96.67% (29/30) | 0W / 1L | 1.000000 | 282.6 | 0.39 / 0.39 |
| `clean` | `dsfg_pose6_w1.0_k5_iso` | 90.00% (27/30) | 0W / 3L | 0.250000 | 472.7 | 1.15 / 1.15 |
| `clean` | `dsfg_w1.0_k5_iso` | 86.67% (26/30) | 0W / 4L | 0.125000 | 474.2 | 1.12 / 1.12 |
| `s01_shift` (10.0 cm) | `vanilla_k10` | **70.00%** (21/30) | — | 1.000000 | 282.8 | 1.08 / 2.34 |
| `s01_shift` (10.0 cm) | `vanilla_k20` | 60.00% (18/30) | 2W / 5L | 0.453125 | 376.7 | 1.08 / 2.31 |
| `s01_shift` (10.0 cm) | `state_frozen_veto1` | 53.33% (16/30) | 3W / 8L | 0.226562 | 279.5 | 1.06 / 2.31 |
| `s01_shift` (10.0 cm) | `wrist_only_veto1` | 0.00% (0/30) | 0W / 21L | 0.000001 | 281.3 | 26.54 / 20.18 |
| `s01_shift` (10.0 cm) | `dsfg_pose6_w1.0_k5_iso` | **30.00%** (9/30) | **1W / 13L** | **0.001831** | 472.9 | 1.46 / 2.43 |
| `s04_swap` (17.2 cm) | `vanilla_k10` | **26.67%** (8/30) | — | 1.000000 | 284.0 | **6.40 / 3.90** |

## 3. Mechanistic Root Cause & Reusable Lesson (`FALS-23`)
1. **Spatial Memorization Phenomenon Confirmed**: Under `S04` planar swap (`17.2 cm`), 3.3B `Pi0.5` drops from `100.0%` to `26.67%` (`-73.33 pp`) and physically approaches the old memorized slot closer than the true target (`3.90 cm` vs `6.40 cm`).
2. **Why Vision-Blind Contrastive Flow Subtraction Fails (`-40.00 pp`, `p = 0.001831`)**:
   - The `blind_vision_probe` (`0/30`, `minDist = 23.47 cm`) and `wrist_only_veto1` (`0/30`, `minDist = 26.54 cm`) jointly prove that 3.3B `Pi0.5`'s spatial memorization is encoded inside the **third-person visual layout `(Agentview, Lang)`**, NOT in the vision-blind `(State, Lang)` branch.
   - Instead, `v_blind` encodes the generic average downward-approach skeleton (`cos(v_full, v_blind) = 0.8735`). Applying `v_full + w(v_full - v_blind)` strips out the core approach dynamics, degrades clean SR (`-10.0 pp`), slows replanning (`473 ms` vs `281 ms`), and causes off-manifold collapse on shifted targets (`70.0% -> 30.0%`, `1W / 13L`).
3. **Permanent Rule**: Do NOT apply blind-image CFG subtraction (`v_full - v_blind`) to flow-matching VLAs; in single-workspace manipulation models, the unconditioned-image velocity field is dominated by shared kinematic approach structure rather than target-specific spatial priors.
