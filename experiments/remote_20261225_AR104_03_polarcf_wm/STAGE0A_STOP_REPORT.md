# AR104-03 (`PolarCF-WM`) Stage-0a Surgical Microscope Report — Honest STOP Proposal

- **Date**: 2026-12-25
- **Hardware & Precision**: `beijin-4090D-8-node-01` (`NVIDIA GeForce RTX 4090 D`, `machine-beijin8n1-gpu6.yaml`), strict `torch.float32` (`allow_tf32=False`, `cudnn_deterministic=True`), all 13 arms executed on the same physical GPU; wall-clock `1288.0s` (`0.36 GPUh` $\ll 1.5$ GPUh budget).
- **Primary Result JSON**: `results/stage0a_microscope.json` (`sha256=51a2e44ddce614e0`)
- **Hard Assertions**:
  - `assert_zero_t0_leakage(atol=1e-6)`: **PASS** (`max|Δobs(t=0)| = 0.00e+00` across `cheetah-run`, `reacher-hard`, `pendulum-swingup`, `finger-spin`).
  - `assert_arm_parity` (5 keys: `action_dim`, `obs_dim`, `max_steps`, `action_limit`, `control_hz`): **PASS** across all 13 arms.
  - Real MuJoCo `body_mass`/`body_inertia`/`geom_friction`/`dof_damping`/`actuator_gear` modifications followed by `mj_setConst`; counterfactual branch restores use `mj_resetData` + zeroed `qacc_warmstart` and contact cache; zero simulator resets and zero $u_t$ labels in training; `probe_seeds=[101, 102, 103]` disjoint from `holdout_seeds=[201..205]`.
- **Honest Theoretical Attribution**: Polarization / quadratic covariance identification builds on joint diagonalization (Pham & Cardoso, IEEE TSP 2001) and auxiliary-conditioned factor identifiability (iVAE, Khemakhem et al. AISTATS 2020; ICE-BeeM, Khemakhem et al. NeurIPS 2020); offline counterfactual augmentation and rapid domain adaptation relate to MoCoDA (NeurIPS 2022) and RMA (RSS 2021).

---

## Cold-Water Four Questions (Q1–Q4)

- **Q1 ($\Delta_{\text{net}}$ vs Strongest Baselines)**: **NEGATIVE / FAIL** on Stage-0a stop criteria. Across 15 `(task × regime)` cells under Path A (episode-constant physical parameters), `PolarCF-WM` (`Orig` and `Hybrid`) **loses to `CaDM_Context_K5` on 13/15 cells**, **fails to beat `Unconstrained_Hetero_MLP` by $\ge 5$ pp on every single clean regime** (`reacher-hard | anisotropic_mult`: `85.4%` vs `82.1%` = `+3.3 pp`; `pendulum | shared_mass_friction`: `62.2%` vs `70.1%` = `-7.9 pp`; `reacher-hard | pure_additive`: `78.5%` vs `91.9%` = `-13.4 pp`), **loses or ties the 3-line `PerCoord_MultiActionRatio` baseline** on `cheetah-run | anisotropic_mult` (`0.2%` vs `18.0%`) and `pendulum-swingup` (`73.1%` vs `73.5%`), and produces **0 / negative hindsight planning return gain**.
- **Q2 (Main-Claim vs Guardrail Separation)**:
  - *Confirmed Prerequisite (Theorem 1)*: On `anisotropic_mult`, `Additive_RR_2611_24778` suffers catastrophic sign inversion on opposing actions ($\cos(a', a_t) < -0.5$): `cheetah-run -179.6%`, `reacher-hard -280.9%`, `pendulum-swingup -269.2%` (far below Nominal `0.0%`).
  - *Falsified Core Claim (Theorem 2)*: Smooth SiLU+LayerNorm+AdamW `Unconstrained_Hetero_MLP` does **not** collapse under $Q(a)$ gauge ambiguity in practice; its smoothness/minimum-norm inductive bias preserves cross-action covariance while avoiding the commuting-diagonal expressivity bottleneck.
  - *Violated Guardrails*: (a) `pure_additive` guardrail violated on `reacher-hard` (`PolarCF_Orig 78.5%` vs `RR2611 92.7%`, `-14.2 pp`, exceeding `<= 1.0 pp` limit by 14×); (b) `finger-spin` unilateral contact withdrawal (`a' = -a_t`, $n=580$) confirms suction hallucination (`Orig -19.5%`, `Hyb -17.9%`, spinner velocity MSE `12.44 / 13.08` vs Nominal `10.85`).
- **Q3 (Where It Fails — Root Causes)**:
  1. **Smoothness bias invalidates Theorem 2 motivation**: `Unconstrained_Hetero_MLP` matches/beats `PolarCF-WM` (`Orig` & `Hybrid`) without needing the polarization constraint.
  2. **Contact discontinuities & nominal error amplification**: On hybrid-contact `cheetah-run` and `finger-spin`, single-step residual transport amplifies nominal $f_0$ approximation error and mode switches (`-90%` to `-560%` $R^2$), whereas multi-step context `CaDM (K=5)` remains positive (`+7.9%` to `+35.5%`).
  3. **Narrow behavior policy collapse**: At $\sigma_\pi \in \{0.1, 0.2\}$ on `reacher-hard`, `PolarCF_WM_Orig` collapses to `-56.0%` / `-31.3%` (fourth-moment variance collapse), far worse than `Nominal (0.0%)` and `Unconstrained_Hetero_MLP (-4.5% / +18.4%)`.
  4. **White observation noise (`noisy_obs_lag`)**: Single-step residual transport fails to recover positive $R^2$ (`-79.9%` to `-368.1%`), whereas `CaDM (K=5)` achieves `+15.1%` / `+78.5%` / `+52.1%`.
- **Q4 (Independent Sample Size)**: `3` probe seeds (`[101, 102, 103]`) × `15` `(task × regime)` cells × `24` eval episodes × `12` counterfactual actions per eval state (`~360` eval states × `12` = `4,320` counterfactual queries per seed/cell), plus `8` narrow-policy sweep cells (`× 3` seeds) and `580` `finger-spin` unilateral contact queries.

---

## Summary Table — Block 1: DMControl Rung-3 Counterfactual $R^2$ (% mean over `probe_seeds=[101, 102, 103]`)

| Task | Regime | `RR 2611` (`opp`) | `PCMulti` (3-Line) | `ZeroTrain Jac3` | `Unconst MLP` | `CaDM (K=5)` | `PolarCF Orig` | `PolarCF Hybrid` | `PolarCF JacAnc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cheetah-run` | `pure_additive` | -50.5 (-75.0) | -36.5 | -142.0 | -61.4 | **35.5** | -108.2 | -97.0 | -64.1 |
| `cheetah-run` | `anisotropic_mult` | -90.8 (-179.6) | 18.0 | 4.5 | -90.4 | **18.5** | 0.2 | -14.7 | 15.0 |
| `cheetah-run` | `shared_mass_friction` | -86.3 (-134.0) | -10.8 | -132.8 | -101.6 | **26.9** | -390.4 | -248.8 | -560.1 |
| `cheetah-run` | `mixed_add_mult` | -90.9 (-141.0) | -4.5 | -117.1 | -87.8 | **7.9** | -131.8 | -129.4 | -78.7 |
| `cheetah-run` | `noisy_obs_lag` | -129.5 (-173.9) | -67.2 | -11.3 | -680.0 | **15.1** | -172.3 | -695.4 | -105.8 |
| `reacher-hard` | `pure_additive` | 92.7 (89.5) | 90.9 | -86.2 | 91.9 | **99.1** | 78.5 | 77.9 | 67.5 |
| `reacher-hard` | `anisotropic_mult` | -137.2 (-280.9) | 43.0 | 67.9 | 82.1 | 83.3 | 85.0 | **85.4** | 83.4 |
| `reacher-hard` | `shared_mass_friction` | -70.0 (-120.7) | 6.5 | 13.3 | 12.9 | **19.1** | 13.4 | 14.9 | 14.0 |
| `reacher-hard` | `mixed_add_mult` | -30.5 (-59.9) | -4.5 | -88.6 | -27.3 | **34.7** | -29.8 | -29.8 | -18.9 |
| `reacher-hard` | `noisy_obs_lag` | -139.8 (-159.4) | -118.2 | -40.7 | -95.8 | **78.5** | -79.9 | -89.1 | -87.6 |
| `pendulum-swingup` | `pure_additive` | 64.2 (62.6) | 67.6 | 21.6 | 71.2 | **87.3** | 66.0 | 63.4 | 56.1 |
| `pendulum-swingup` | `anisotropic_mult` | -133.1 (-269.2) | 73.5 | 28.2 | 63.8 | **76.5** | 73.1 | 72.5 | 75.5 |
| `pendulum-swingup` | `shared_mass_friction` | -133.0 (-255.8) | 36.2 | 23.7 | 70.1 | **79.4** | 62.2 | 60.1 | 63.4 |
| `pendulum-swingup` | `mixed_add_mult` | -88.1 (-191.2) | 42.2 | 37.7 | **47.0** | 43.8 | 45.4 | 42.1 | 43.0 |
| `pendulum-swingup` | `noisy_obs_lag` | -690.3 (-800.6) | -544.6 | -296.3 | -508.0 | **52.1** | -368.1 | -368.5 | -367.9 |

---

## Block 2: Narrow Behavior Policy Sweep (`mixed_add_mult`, `reacher-hard`, $R^2$ %)

| $\sigma_\pi$ | `RR 2611` | `ZeroTrain Jac3` | `Unconst MLP` | `PolarCF Orig` | `PolarCF Hybrid` | `PolarCF JacAnc` |
|---|---:|---:|---:|---:|---:|---:|
| `0.1` | **+0.1** | -4.2 | -4.5 | -56.0 | -22.8 | -35.0 |
| `0.2` | +12.2 | -22.4 | **+18.4** | -31.3 | -24.2 | -15.1 |
| `0.5` | +17.3 | -48.8 | +32.8 | +20.1 | **+33.3** | +26.4 |
| `1.0` | +13.1 | -33.3 | +30.4 | **+32.8** | +29.5 | +22.0 |

## Block 3: Unilateral Contact & Withdrawal Suction Check (`DMControl finger-spin`, $n=580$)

| Slice | `Nominal f_0` spMSE | `RR 2611` spMSE | `ZeroTrain Jac3` R2 (spMSE) | `PolarCF Orig` R2 (spMSE) | `PolarCF Hybrid` R2 (spMSE) |
|---|---:|---:|---:|---:|---:|
| `in_contact` | **10.76** | 12.30 | -10.0% (12.13) | -14.8% (12.08) | -11.4% (12.16) |
| `in_contact_withdraw` ($a'=-a_t$) | **10.85** | 12.89 | -12.7% (12.65) | -19.5% (12.44) | -17.9% (13.08) |

*(Note: `MetaWorld push-v2` was skipped because `metaworld 3.1.2` uses `-v3` task IDs; `finger-spin` already decisively confirmed unilateral contact withdrawal hallucination.)*

---

## Proposal to Coordinator

**PROPOSAL: HONEST STOP at Stage-0a (`0.36 GPUh` spent; do NOT spend Stage-0b `2.5 GPUh` or Tier-1 `16 GPUh`).**
Multiple independent Stage-0a hard stop gates triggered simultaneously: (1) `Unconstrained_Hetero_MLP` matches or beats `PolarCF-WM` without polarization gauge locking (falsifying the practical need for Theorem 2); (2) 3-line `PerCoord_MultiActionRatio` and `CaDM (K=5)` beat or tie `PolarCF-WM` across almost all realistic episode-constant settings; (3) `pure_additive` guardrail regressed `-14.2 pp` (> `1.0 pp` limit); (4) severe collapse under narrow behavior policies ($\sigma_\pi \le 0.2$) and hybrid/unilateral contact (`cheetah-run`, `finger-spin`); (5) zero hindsight planning gain.
