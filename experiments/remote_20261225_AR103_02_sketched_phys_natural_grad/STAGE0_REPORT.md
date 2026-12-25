# AR103-02 (`PhysNG`) Stage-0a → Stage-0b Experimental Report & Verdict

- **Idea ID**: `AR103-02` (`PhysNG`: Sketched Gauss-Newton Policy Optimization for Differentiable Physics Control)
- **Date**: `2026-12-25`
- **Verdict**: **STOP (Honest Empirical Falsification at Stage-0b)**
- **Hardware & Precision**: Single physical GPU `NVIDIA GeForce RTX 4090` (48 GiB, `autodl-4090-48g-2`, admitted via `a2r` per-GPU queue), strict JAX FP32 (`jax_default_matmul_precision="highest"`, `jax_enable_x64=False`), `jax 0.12.2`, `brax 0.14.2`, `mujoco 3.17.0`.
- **Pre-run Assertions**: `tier1_harness.assert_arm_parity` (5 equal keys) and `tier1_harness.assert_zero_t0_leakage(atol=1e-6)` verified across all scripts.

---

## Cold-Water Four Questions (Stage-0b Closure)

- **Q1 (Net Gain $\Delta_{\text{net}}$ vs Strongest Steelman)**: **Negative on both contact-rich showcase tasks.**
  - `Brax positional/ant` ($B=2048, 6.55\text{M}$ env-steps, strict FP32):
    - At $H=32$: `Global-PhysNG_r2_TR` (`907.5`, `163.1s`) trails `SHAC_H16` (`4582.1`, `137.1s`, **$-80.2\%$**), `Veto-1B_DiagSketch` (`1326.1`), `Veto-1C_PerJointRMSNorm` (`1058.2`, peak `2090.3`), and `Veto-1A_nablaPO` (`1049.1`).
    - At matched $H=16$ (G20 anti-false-negative check, `lr_tr` $\in\{5\times 10^{-2}, 2\times 10^{-1}\}$): `Global-PhysNG_r2_TR_H16` (`2118.8` / `2190.7`, best `2857.4`, `161.6s`) still trails `SHAC_H16` (`4582.1`, **$-52.2\%$**), `SHAC_H8` (`3289.9`, **$-33.4\%$**), `Veto-1C_H16` (`3044.2`, **$-28.0\%$**), and the identical-solver zero-physics-VJP `PolicyFisher_NPG_H16` (`3031.0`, best `4267.0`, `143.0s`, **$-27.7\%$**).
  - `Brax positional/humanoid` ($B=2048, 6.55\text{M}$ env-steps, strict FP32):
    - At $H=32$: `Global-PhysNG_r2_TR` (`540.1`, `192.8s`) is beaten by `PolicyFisher_NPG` (`657.7`, `170.2s`, **$-17.9\%$** in more wall-clock) and only $+8.5\%$ over `SHAC_H16` (`498.0`, `164.7s`).
    - At matched $H=16$ (`lr_tr=2e-1`): `Global-PhysNG_r2_TR_H16` peaks at `5865.0` then collapses to `1335.7` (`192.0s`), whereas `PolicyFisher_NPG_H16` (identical PCG+TR solver, **zero physics VJP sketches**) reaches `5842.5` stably without collapse in `168.8s` ($14\%$ faster wall-clock).
- **Q2 (Main Evidence Zone vs Guardrail Zone)**:
  - High-$\kappa$ articulated rigid-body contact zone (`Ant` $\kappa_{\text{med}}=6.00\times 10^6$, `Humanoid` $\kappa_{\text{med}}=6.55\times 10^{20}$): Stage-0a confirmed extreme rank-1 contact anisotropy (`eff_rk = 1.00–1.07`) and fast wall-clock (`1.12x–1.26x SHAC`, `10.7x–12.0x` faster than `PODS`), but Stage-0b falsified the policy-optimization payoff of the sketched physics Gramian $U_{i,t} U_{i,t}^\top$ against zero-physics-VJP steelmen (`SHAC_H16/H8`, `Veto-1C`, `PolicyFisher_NPG`).
  - Low/moderate-$\kappa$ guardrail zone (`Hopper` $\kappa_{\text{med}}=21.2$, `Walker2d` $\kappa_{\text{med}}=73.7$): `SHAC` gradients already align with exact Gauss-Newton (`cos_GN = 0.83–0.91`), leaving no anisotropy headroom.
- **Q3 (Where It Fails — Mechanistic Root Cause)**:
  1. **Original `Local-PhysNG (r=4)`** (independent external review warning empirically confirmed): violates ascent direction (`25%` negative cosine with $\nabla_\theta J$ on `Humanoid`, `min = -0.077`) and diverges catastrophically on all 3 microscope regimes (`J = -1728` to `-3480`).
  2. **Upgraded `Global-PhysNG (r=1..2, Jacobi-PCG + Trust-Region)`**: succeeds on the clean 2-DOF analytic microscope (`#1` on `30deg_coupled` and `0deg_uncoupled`), but fails on chaotic real articulated RL (`Brax positional Ant & Humanoid`) because: (a) shortening SHAC horizon ($H=16/8$) suppresses chaotic gradient compounding while doubling/quadrupling critic+actor update frequency at equal env-steps and lower wall-clock; (b) on `Humanoid` ($\kappa = 6.55\times 10^{20}$), the dominant singular vector $u_t$ of $Q_{aa}^{\text{CL}}$ tracks chaotic Lyapunov divergence rather than useful control curvature—removing the physics sketch $U_{i,t} U_{i,t}^\top$ from the identical PCG+TR solver (`PolicyFisher_NPG`) strictly improves both stability and final return in less wall-clock.
- **Q4 (Measured Independent Sample Sizes)**:
  - Stage-0a Part 1 Microscope: 14 arms $\times$ 3 disjoint probe seeds `[0, 1, 2]` $\times$ 3 regimes (`30deg_coupled`, `0deg_uncoupled`, `pm30deg_mode_switch`), $B=2048$, per-arm LR sweep.
  - Stage-0a Part 2 Engine/Spectrum/Wall-Clock: 4 Brax envs $\times$ 2 backends (`positional`, `spring`) + 3 MJX envs (`hopper`, `ant`, `humanoid`), $N_{\text{probe}}=64$ exact Jacobians, $B=2048, H=32$ timed benchmarks.
  - Stage-0b Pilot + G20 H=16/H=8 Decisive Check: `positional/ant` (15 arm-config runs) and `positional/humanoid` (12 arm-config runs), $B=2048$, $6.55\text{M}$ env-steps each, 64 held-out CRN deterministic eval rollouts (`max_steps=1000`). Multi-seed (`seeds=[1, 2]`) and MJX training were intentionally halted upon decisive Stage-0b falsification to conserve GPU hours.

---

## 1. Stage-0a Empirical Results (`PASS` on Mechanics, Spectrum & Wall-Clock)

### 1.1 Simulator `jax.vjp` Medical Checkup (`results/stage0a_part2_real_probe.json`)
- **Brax `positional` & `spring`** (`hopper`, `walker2d`, `ant`, `humanoid`): `0.0% NaN`, `0.0% zero-grad`, central finite-difference cosine `+0.900` to `+1.000`.
- **State-Dimension Trap Confirmed**: `Humanoid` default `obs` (`244D`) contains `31–32` near-constant dimensions (`var < 1e-6`), whereas strict generalized physical state `(q, qd)` (`47D`) has only `1` near-constant dim (handled via `var` floor `1e-2`).
- **MuJoCo MJX (`3.17.0`)**: `hopper` defaults to `iterations=4` (`def_ok=False`), passing at `iterations=1` (`0% NaN, FD_cos=+1.000`); `ant` and `humanoid` default to `iterations=1`, yielding `0% NaN` over full $H=32$ with `FD_cos=+1.000` (`ant`) and `+0.916` (`humanoid`, min `+0.864`).

### 1.2 Exact Closed-Loop Contact Spectrum & Hardware Wall-Clock (`B=2048, H=32`, RTX 4090 Strict FP32)

| Env (`Brax positional`, strict `(q, qd)`) | $\kappa_{\text{med}}(Q_{aa}^{\text{CL}})$ | Eff. Rank | $r=2$ Subspace Capture | Exact-GN Cos (`SHAC` / `V1C` / `V1D` / `PhysNG`) | `SHAC` (`ms`) | `Glob-PCG r=1 / r=2` vs `SHAC` | `PODS` ($d_s$ LB) vs `SHAC` |
|---|---:|---:|---:|---|---:|---:|---:|
| `hopper` (12D, 3D) | `2.12e+01` | `1.81 / 3` | `89%` | `0.911 / 0.301 / 0.745 / 0.600` | `339.6` | `1.11x / 1.10x` | `3.9x` (`3.5x>G1`) |
| `walker2d` (18D, 6D) | `7.37e+01` | `3.73 / 6` | `64%` | `0.832 / 0.681 / 0.548 / 0.754` | `400.9` | `1.13x / 1.22x` | `5.7x` (`5.0x>G1`) |
| `ant` (29D, 8D) | **`6.00e+06`** | **`1.07 / 8`** | **`98%`** | `0.349 / 0.360 / 0.380 /` **`0.955`** | `926.0` | **`1.14x / 1.21x`** | `8.0x` (`7.0x>G1`) |
| `humanoid` (47D, 17D) | **`6.55e+20`** | **`1.00 / 17`** | **`98%`** | `0.382 / 0.376 / 0.298 /` **`0.873`** | `1030.1` | **`1.13x / 1.26x`** | `13.5x` (`12.0x>G1`) |

- **FP32 Scaling Fix (`results/stage0a_fp32_safe_pcg_check.json`)**: Dimensionless `U / s_U` scaling + matched per-env weighting eliminated `Humanoid` FP32 `U^T U` overflow (`0% NaN`, `0%` negative cosine vs weighted RHS), though 20-step Jacobi-PCG residual remained `1.36–1.85` at $\kappa=6.55\times 10^{20}$ before per-frame soft capping.

### 1.3 2-DOF Coupled Microscope (`results/stage0a_part1_microscope.json`, 3 seeds, best-LR per arm, matched 9600 env-steps)
- **`30deg_coupled` (primary)**: `Global-PhysNG_r2_TR` ranked **#1** (`J = -19.91 ± 2.28`, `eq1 = 0.062`, `eq2 = 0.187`, `w80 = 2.02s`), outperforming `SHAC_H8` (`-20.61`, `eq2 = 0.526`), `AHAC` (`-23.41`, `eq2 = 0.640`), `Veto-1C_Clip` (`-29.70`), `Veto-1D_p05` (`-29.96`), `Veto-1A/1B` (`-379.7 / -592.4`), `SHAC_H32` (`-162.3`), and `Local-PhysNG_r4` (`-2145.0`).
- **`0deg_uncoupled`**: `Global-PhysNG_r2_TR` ranked **#1** (`J = -18.06 ± 0.86`, `eq1 = 0.046`, `eq2 = 0.257`).
- **`pm30deg_mode_switch`**: `Global-PhysNG_r2_TR` (`-23.40`) outperformed all $H=32$ baselines (`Veto-1D -32.97`, `Veto-1C -62.2/-829.9`, `SHAC_H32 -616.9`), while short-horizon `SHAC_H8` (`-20.10`) already emerged as the strongest steelman.

---

## 2. Stage-0b Decisive Falsification (`results/stage0b_pilot.json` + `results/stage0b_g20_h16_check.json`)

All arms trained with identical strict FP32 Actor-Critic (`LayerNorm + 128-64 ELU`, Twin `TD(lambda=0.95)` Critic, $B=2048$, $6.55\text{M}$ env-steps, 64 CRN held-out eval rollouts, `max_steps=1000`) on `autodl-4090-48g-2`.

| Arm | Horizon | `lr` | `positional/ant` Final IQM (Best) | `Ant` Wall (`s`) | `positional/humanoid` Final IQM (Best) | `Humanoid` Wall (`s`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SHAC_H16` (Tuned Horizon)** | `16` | `2e-3` | **`4582.1`** (`4582.1`) | `137.1` | `498.0` (`498.0`) | `164.7` |
| **`SHAC_H8` (Tuned Horizon)** | `8` | `2e-3` | `3289.9` (`3289.9`) | `137.2` | `628.8` (`783.9`) | `163.0` |
| **`Veto-1C_PerJointRMSNorm_H16`** | `16` | `2e-3` | `3044.2` (`3044.2`) | `135.8` | — | — |
| **`PolicyFisher_NPG_H16` (0 physics VJP)** | `16` | `5e-2` | `3031.0` (`3031.0`) | `143.0` | — | — |
| **`PolicyFisher_NPG_H16` (0 physics VJP)** | `16` | `2e-1` | `2828.2` (**`4267.0`**) | `143.2` | **`5842.5`** (**`5842.5`**) | `168.8` |
| `PolicyFisher_NPG_H32` (0 physics VJP) | `32` | `5e-2` | `706.5` (`706.5`) | `144.4` | `657.7` (`657.7`) | `170.2` |
| **`Global-PhysNG_r2_TR_H16` (Ours)** | `16` | `5e-2` | `2118.8` (`2857.4`) | `161.6` | — | — |
| **`Global-PhysNG_r2_TR_H16` (Ours)** | `16` | `2e-1` | `2190.7` (`2190.7`) | `161.6` | `1335.7` (`5865.0`) | `192.0` |
| `Global-PhysNG_r2_TR_H32` (Ours) | `32` | `5e-2` | `907.5` (`907.5`) | `163.1` | `540.1` (`540.1`) | `192.8` |
| `Veto-1B_DiagSketch` | `32` | `2e-3` | `1326.1` (`1326.1`) | `154.9` | `458.0` (`458.0`) | `186.2` |
| `Veto-1C_PerJointRMSNorm` | `32` | `2e-3` | `1058.2` (`2090.3`) | `138.0` | `465.0` (`465.0`) | `166.1` |
| `Veto-1A_nablaPO` | `32` | `2e-3` | `1049.1` (`1049.1`) | `137.9` | `493.1` (`493.1`) | `165.6` |
| `Veto-1D_EmpActCov` | `32` | `2e-3` | `713.0` (`943.0`) | `136.3` | `392.8` (`469.7`) | `164.3` |
| `AHAC` | `32` | `2e-3` | `180.8` (`573.4`) | `137.0` | `488.3` (`488.3`) | `165.3` |
| `SHAC_H32` | `32` | `2e-3` | `26.4` (`573.1`) | `136.5` | `454.6` (`589.1`) | `165.5` |

---

## 3. Literature Attribution Notes & Spin-Off Lead

- **Literature Lineage (honest attribution per external review)**: Second-order Hessian-Free / Gauss-Newton BPTT and sketched/Woodbury curvature methods build on Martens & Sutskever (ICML 2010, ICML 2011), Levine & Koltun (GPS/iLQR, ICML 2013), Frantar et al. (M-FAC, NeurIPS 2021), Yang et al. (SENG, 2022), Frangella et al. (SketchySGD, 2023), Mora et al. (PODS, ICML 2021), and RAT (ICML 2026).
- **Spin-Off Research Lead (`lead` for coordinator triage, NOT claimed under `AR103-02`)**: On `Brax positional/humanoid` (17D), our zero-physics-VJP control arm **`PolicyFisher_NPG_H16`** (matrix-free Jacobi-PCG pullback metric $G_\theta = \frac{1}{B}\sum J_{\pi,i,t}^\top J_{\pi,i,t}$ + Trust-Region Polyak momentum on first-order SHAC BPTT, only `1.02x SHAC` wall-clock) jumped from `498.0` (`SHAC_H16` Adam) to **`5842.5` IQM** ($11.7\times$) in `168.8s` with zero collapse. Evaluating whether action-manifold trust-region NPG for first-order differentiable physics generalizes across `Brax`/`MJX` (and its delta vs RAT/TRPO/PPO) is a clean candidate for a separate deduplicated idea check.

## 4. Artifact Inventory (G35 Compliant — All Generating `.py` Scripts Preserved)
- `run_stage0a_real_probe.py` $\rightarrow$ `results/stage0a_part2_real_probe.json`
- `run_stage0a_humanoid_fp32_fix.py` $\rightarrow$ `results/stage0a_fp32_safe_pcg_check.json`
- `run_stage0a_microscope.py` $\rightarrow$ `results/stage0a_part1_microscope.json`
- `run_stage0b_duel.py` $\rightarrow$ `results/stage0b_pilot.json`
- `run_stage0b_h16_g20_check.py` $\rightarrow$ `results/stage0b_g20_h16_check.json`
