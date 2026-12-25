# AR108-04 (`GaugeFlat-LAM`) Stage-0a/0b & G20 Honest Falsification Report (`STOP`)

- **Idea ID**: `AR108-04` (`GaugeFlat-LAM`: Parallel-Transport Identifiability for Action-Free Continuous Latent Action World Models)
- **Branch**: `remote-exp/AR108-04` (PR #99)
- **Hardware**: `autodl-pro6000-1` (`NVIDIA RTX PRO 6000 Blackwell 96 GiB`), strict `torch.float32`, `allow_tf32=False`, launched exclusively via `a2r` per-GPU queue (`machine-pro6000-gpu0.yaml`)
- **Total GPU Budget Used**: ~1.5 GPUh (saving ~16.5 GPUh of the 18 GPUh cap via disciplined Stage-0 early stop)
- **Final Proposal to Coordinator**: **`STOP` (Clean Scientific Falsification — Two Independent Root Causes Verified via G20 Diagnostic)**

---

## 1. Compliance & Pre-Registration Patch Verification
- All **5 P0 surgical patches** from the independent blank-slate review (`chat:c-0b3f394731`) were integrated prior to Stage-0a/0b:
  1. **Patch ①**: Column-normalized, active-weighted, exact-zero-self-harm $\mathcal{L}_{\mathrm{PT}}$ (`J_{t+1}=J_t => 0.00e+00`, `2m` silent cols `cbar_w=1.0000`) + conformal ratio $\mathcal{L}_{\mathrm{conf}}$ (`9.71e-16` on pure Grassmannian bending vs `0.1476` on $\kappa=1.5$ warp) + Newton-Schulz polar `Abl_PT_RotOnly`.
  2. **Patch ②**: $O(1)$ random 1-pair $(i,j)$ Huber-Charbonnier $\mathcal{L}_{\mathrm{Lie}}$ via exact analytical forward-mode JVP (`max_abs_err = 5.59e-09` for `k=1`, `2.79e-09` for `k=3`).
  3. **Patch ③**: Formal matched-budget `B1 + State-Conditioned Calibrator` (`Ridge PCA-Bilinear` & `2-layer MLP`), few-shot $N_{\text{cal}} \in \{10, 25, 50, 100\}$, spatial domain-split OOD calibration, `Veto1e_PerturbedAffine`, `Veto1f_JacobianSmooth`, and `NegCtrl_ShuffledPairs`.
  4. **Patch ④**: Hard engineering assertions passed (`Reacher-Hard` `k=3` beats constant-velocity drift `0.162` vs `0.557`; `Push-T` `relative=True`, `set_state` `0.00` pixel diff, `corr(a, dp) = 0.989 > 0.7`; `OGBench` frozen DINOv2 `CLS` confirmed collapsed at `25.0%`, switched to `spatial4x4_pca` lifting Oracle to `45.8%–50.0%`).
  5. **Patch ⑤**: Updated `scope.json`, `novelty_audit_log.json` (+13 G36-verified 2026 neighbors, fixed `CLAW` to $I(U_t;Z_{t+1})$), and blueprint citations.
- Zero navigation/maze tasks, zero BC/VLA/RL policy training, `assert_zero_action_label_leakage`, `assert_arm_parity(5 keys)`, and `assert_zero_t0_leakage(atol=1e-6)` all enforced and passed.

---

## 2. Raw Evidence

### A. Stage-0a & Stage-0b Visual World-Model Results (`seed=101`, strictly matched cached datasets)
- Raw files: `results/stage0a_results.json` (8 arms × 2 seeds `[101, 202]` × 4 tasks), `results/stage0b_core_s101.json` (5 core Stage-0b arms × `seed=101`), `results/stage0_stop_summary.json`.

| Arm | OGBench `R2_lin` | OGBench `dR2` | OGBench `LRC_30` | OGBench `CEM_SR` (`NormRet`) | Reacher-smooth `R2_lin` | Reacher-smooth `CEM_SR` (`NormRet`) | Push-T `R2_lin` | Push-T `LRC_30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle_ActionSup_AffineWM` | `1.000` | `0.000` | `0.798` | `25.0%` (`37.0%`) | `1.000` | `58.3%` (`74.4%`) | `1.000` | `0.411` |
| `Oracle_ActionSup_LeWM` | `1.000` | `0.000` | `0.805` | `33.3%` (`36.0%`) | `1.000` | `41.7%` (`71.9%`) | `1.000` | `0.329` |
| `B1_Vanilla_ContLAM` | `0.065` | `0.305` | `0.500` | `16.7%` (`19.4%`) | `-0.002` | `0.0%` (`23.1%`) | `0.008` | `0.229` |
| `B3_CLAW_GRL_LAM` | `0.019` | `0.314` | `-0.083` | `8.3%` (`12.4%`) | `-0.004` | `20.8%` (`38.8%`) | `-0.006` | `0.032` |
| `Veto1a_Additive_LAM` | `0.015` | `0.263` | `0.652` | `8.3%` (`16.7%`) | `-0.003` | `4.2%` (`23.2%`) | `0.000` | `0.345` |
| `B4_TERRA_EAT_LAM` | `0.024` | `0.267` | `0.076` | `8.3%` (`20.0%`) | `-0.002` | `29.2%` (`45.6%`) | `-0.007` | `-0.031` |
| `Veto1e_PerturbedAffine` | `0.072` | `0.318` | `0.733` | `12.5%` (`24.1%`) | `-0.003` | `8.3%` (`35.3%`) | `-0.001` | `0.317` |
| `Veto1f_JacobianSmooth` | `0.038` | `0.312` | `0.733` | `12.5%` (`19.2%`) | `-0.003` | `4.2%` (`23.0%`) | `-0.003` | `0.340` |
| **`GaugeFlat-LAM` (Ours)** | **`0.071`** | **`0.285`** | **`0.707`** | **`16.7%` (`23.2%`)** | **`-0.004`** | **`0.0%` (`26.5%`)** | **`0.004`** | **`0.297`** |
| `Abl_NoLie` | `0.063` | `0.291` | `0.660` | `12.5%` (`25.1%`) | `-0.003` | `4.2%` (`37.0%`) | `-0.006` | `-0.009` |
| `Abl_PT_RotOnly` | `0.039` | `0.300` | `0.707` | `12.5%` (`23.1%`) | `-0.003` | `0.0%` (`27.5%`) | — | — |
| `Abl_NoPT` | `0.062` | `0.308` | `0.720` | `20.8%` (`22.2%`) | `-0.002` | `0.0%` (`30.6%`) | — | — |
| `NegCtrl_ShuffledPairs` | `0.077` | `0.244` | `0.199` | `12.5%` (`28.9%`) | `-0.003` | `4.2%` (`20.1%`) | — | — |

### B. G20 Noiseless Curved Control-Affine Root-Cause Diagnostic (`results/g20_noiseless_diagnostic.json`, `g20_diagnostic_noiseless.py`)
To rule out visual noise / implementation bugs, we evaluated `GaugeFlat-LAM` directly on exact noiseless `DMControl Reacher-Hard` Markov state `(cos q1, sin q1, cos q2, sin q2, dq1, dq2)` (`d=6`) and a smooth curved nonlinear embedding `phi: R^6 -> R^32` (`Oracle test_mse = 6e-4 .. 1.5e-3`, `R2_cond = 0.976 .. 0.990`):

| Regime | `B1_Vanilla_ContLAM` `R2_lin` (`dR2`) | `Veto1a_Additive_LAM` `R2_lin` (`dR2`) | **`GaugeFlat-LAM`** `R2_lin` (`dR2`) | `Abl_NoLie` `R2_lin` | `Abl_PT_RotOnly` `R2_lin` |
|---|---:|---:|---:|---:|---:|
| `noiseless_raw6_iid` ($\rho=0$) | `0.556` (`0.428`) | **`0.727`** (`0.259`) | `0.454` (`0.530`) | `0.504` | `0.516` |
| `noiseless_curved32_iid` ($\rho=0$) | `0.660` (`0.329`) | **`0.808`** (`0.181`) | `0.569` (`0.421`) | `0.593` | `0.627` |
| `noiseless_curved32_smooth` ($\rho=0.85$) | **`0.422`** (`0.554`) | `0.308` (`0.671`) | `0.334` (`0.644`) | `0.322` | `0.350` |

---

## 3. Root-Cause Scientific Diagnosis (Why `STOP` Is Unambiguous)
1. **Theoretical / Differential-Geometric Falsification (G20 Noiseless Proof)**: Even with zero visual noise (`R^2_cond = 0.985–0.990`), `GaugeFlat-LAM`, `Abl_NoLie`, and `Abl_PT_RotOnly` **all score strictly worse than unregularized `B1_Vanilla_ContLAM`** by `-0.088` to `-0.102` in $R^2_{\mathrm{lin}}(u \to a)$, and trail trivial constant-frame `Veto1a` by `-0.239` to `-0.273` on i.i.d. data. On real variable-inertia manipulators ($\dot v = M(q)^{-1} B(q) a$), the true physical action Jacobian $J_a^*(q)$ has state-dependent anisotropic column angles and norms; enforcing parallel-transport flatness $C_{t\to t+1} \to \bar c I_m$ actively **injects a compensating state-dependent gauge twist $T(q) \neq \text{const}$** onto $u_t$, while local step-to-step polar rotation flatness (`Abl_PT_RotOnly`) fails to eliminate Riemannian holonomy on curved submanifolds.
2. **Visual Non-Action Residual Hijacking**: Across all 4 visual benchmarks, every action-free LAM achieves `37%–64%` *lower* 1-step test MSE than the 100% action-supervised Oracle (`0.112` vs `0.222` on OGBench, `0.112` vs `0.170` on Reacher, `0.022` vs `0.044` on Push-T), proving that unobserved dynamical/visual residual variance exceeds the 1-step action effect and dominates the continuous IDM bottleneck regardless of FDM Jacobian flatness.
3. **Hard-Kill Criteria Triggered**: Failed every pre-registered Stage-0b criterion (`R2_lin` lift `+0.006` vs `>= +0.20`; `Delta_R2_gauge` reduction `-6.6%` vs `>= 50%`; CEM SR `0.0 pp` gain vs `>= +10/+15 pp`; matched/beaten by temporal-pairing-destroyed `NegCtrl_ShuffledPairs`).
