# NV9-06 Stop Note (`L0_FALSIFIED` — `PHYSICS_FALSIFIED_PRE_GPU`)

## 1. Idea Summary
- **ID**: `NV9-06` (`CCSC`: Complementarity-Stratified Piecewise-Smooth Critics for Contact-Rich Precision Assembly RL)
- **Public 3D Benchmarks**: `robosuite NutAssemblySquare` (7-DoF Panda) & `robosuite TwoArmPegInHole` (14-DoF bimanual Panda), strict FP32 (`qianlei-2` RTX 5090 32G & `Colab T4`).

## 2. Empirical Results & Forensic Pre-Check Autopsy

### A. Observable Wrist F/T Chattering / Inertia Contamination (`TwoArmPegInHole`, `Colab T4`)
- Raw zero-calibrated Panda wrist `ee_force / ee_torque` is dominated by link/tool acceleration inertia during free-space motion, misclassifying **`92.3%`** of free-air steps as high-torque wedging (`m=3`, `Modes% = [0.2, 7.5, 0.0, 92.3]`), yielding `TD_VarRatio(cross/in) = 0.98x`.

### B. Exact MuJoCo Physical Contact-Mode Fig.1 Phenomenon Pre-Check (`qianlei-2` RTX 5090, `10k` steps each)
| Benchmark | Contact Mode Distribution `[Free, Light, Mod, HighForce]` | Cross-Mode Rate | **`Var(TD_cross) / Var(TD_within)`** | `AbsTD Ratio` | Diagnosis |
|---|---|---:|---:|---:|---|
| **`TwoArmPegInHole`** | `[98.0%, 0.0%, 0.1%, 2.0%]` | `3.09%` | **`1.00x`** (`0.0122` vs `0.0121`) | `1.04x` | **No TD variance spike across LCP boundaries** |
| **`NutAssemblySquare`** | `[99.4%, 0.2%, 0.3%, 0.2%]` | `0.67%` | `2.36x` (`0.0033` vs `0.0014`) | `1.72x` | **99.4% free-space -> severe dead-head starvation (`0.2%` per contact head)** |

## 3. Structural Lesson (Permanent Tombstone)
- Running a 3.8-minute Fig.1 phenomenon check directly invalidated both premises before spending hours on 4-arm training: (1) on `TwoArmPegInHole`, even with exact MuJoCo `peg-hole` contact labels, standard `SAC+LN` shows **zero cross-boundary TD variance spike (`1.00x`)**; (2) on `NutAssemblySquare`, online exploration spends `99.4%` of steps in free space, starving mode-isolated contact heads (`0.2%` samples/head); (3) uncompensated wrist F/T sensors cannot separate free-air tool inertia from real contact forces.

## 4. Artifacts Preserved
- `experiments/nv9_06_ccsc/stage0a_twoarm_ccsc_probe.py`
- `experiments/nv9_06_ccsc/results/stage0a.log`
