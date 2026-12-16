# NV9-05 Stop Note (`L0_FALSIFIED` — `STAGE0_CORE_HYPOTHESIS_FALSIFIED`)

## 1. Idea Summary
- **ID**: `NV9-05` (`CP-HER`: Persistence-Certified Hindsight Relabeling for Sparse 24-DoF Dexterous In-Hand Manipulation)
- **Public 3D Benchmarks**: `Gymnasium-Robotics` 24-DoF Shadow Hand (`HandManipulatePenRotate-v1` 120k steps & `HandManipulateEggRotate-v1` 200k steps), unmodified sparse binary reward `r in {-1, 0}`, single GPU `Colab Tesla T4`, strict `torch.float32`, `allow_tf32=False`, `n=60` paired CRN evaluation.

## 2. Empirical Results & Forensic Autopsy

### A. `HandManipulatePenRotate-v1` (`120k` steps, v1 with `0.015` uniform floor)
- `Veto-0 Classic 10-line PD`: `SR = 0.0%`, `Ret = -100.0`
- `sac_her_standard`: `SR = 5.0%`, `Ret = -91.9`, `BallisticRelab = 40.0%`
- `ours_cp_her` (v1 leaky floor): `SR = 11.7%`, `Ret = -87.2`, `BallisticRelab = 35.6%` (both stuck in floor deadzone at 120k).

### B. `HandManipulateEggRotate-v1` (`200k` steps, v2 clean sharp persistence filter, floor `1e-5`)
| Arm (`n=60` paired CRN) | `40k` | `80k` | `120k` | `160k` | **`200k` Final `SR`** | `Hold5 SR` | `Mean Ret` | `BallisticRelab` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Veto-0` 10-line PD | — | — | — | — | `0.0%` | `0.0%` | `-100.0` | — |
| **`sac_her_standard`** (unfiltered future HER) | `0.0%` | `6.7%` | `11.7%` | `10.0%` | **`20.0%`** | **`15.0%`** | **`-85.4`** | `33.8%` |
| **`ours_cp_her`** (sharp persistence filter) | `0.0%` | `0.0%` | `1.7%` | `0.0%` | **`3.3%`** (`-16.7 pp`) | `1.7%` | `-98.7` | `20.7%` |
| `veto1_vel_filter` (through `80k`) | `0.0%` | `0.0%` | — | — | — | `0.0%` | `-99.4` | `30.4%` |

## 3. Structural Lesson (Permanent Tombstone)
- **Active-rotation starvation kills persistence/velocity filtering in sparse dexterous GCRL**: Any meaningful in-hand finger-gaiting rotation necessarily exhibits non-zero angular displacement `da_max` over the next `h=5` steps. Penalizing forward-window motion (`exp(-25 dp - 5 da)`) or instantaneous velocity (`veto1_vel_filter`) strips away the dense intermediate kinematic scaffolding (`0° -> 30° -> 60° -> 120°`) that standard uniform `future` HER relies on to bootstrap learning, causing `EggRotate-v1` SR to collapse from **`20.0%` down to `3.3%` (`-16.7 pp`)**.

## 4. Artifacts Preserved
- `experiments/nv9_05_cp_her/stage0a_shadow_cpher_probe.py`
- `experiments/nv9_05_cp_her/results/stage0a.log` (`PenRotate-v1` 120k)
- `experiments/nv9_05_cp_her/results/stage0a_v2.log` (`EggRotate-v1` 200k)
