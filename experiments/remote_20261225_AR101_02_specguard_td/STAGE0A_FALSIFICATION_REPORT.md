# AR101-02 (`SpecGuard-TD`) Stage-0a Honest Falsification Report (`STOP`)

- **Idea ID**: `AR101-02` (`SpecGuard-TD`: One-Sided Spectral Feature-Shift Guardrails)
- **Verdict**: **`STOP` (Falsified at Stage-0a Microscope — Stage-0b Aborted to Save ~3.8 GPUh)**
- **Hardware & Precision**: Single physical `NVIDIA GeForce RTX 5090` (`autodl-czh-2`, registered via `a2r` per-GPU queue `machine-5090czh-gpu0.yaml`), strict `torch.float32`, `allow_tf32 = False`, `cudnn.deterministic = True` (`G12`).
- **Seed Isolation**: `probe_seeds = [101]` (`holdout_seeds = [1001, 1002, 1003, 1004, 1005]` strictly untouched, `G5`).

---

## 1. Blind Strategy Review (`strategy HOLD`) P0 Fixes Implemented & Verified

All three P0 blind-review fixes were implemented in `specguard_td.py` and verified before Stage-0a execution:

1. **Plan 1A Exact Symmetrized TD Operator + Calibrated Shrinkage + `T_chol=4` + Block Krylov**:
   - Confirmed the reviewer's exact two-sample **Wachter F-matrix** noise floor on $d=512, B=256, \beta=0.05$ over 200 steps: unshrunk Dual-EMA F-matrix hits $\hat\rho = 1.841\text{--}1.912$ (`loss = 5.47 >> 1e-4`), while single-batch ratio explodes (`rho = 3510.4, loss = 242.16`).
   - Switched to **Plan 1A** exact symmetrized cross-moment operator $\rho_{\text{sym}} = \lambda_{\max}(\tilde\Sigma_{\mathcal{D}}^{-1/2}\operatorname{Sym}(\bar\Sigma_{\mathcal{D},\bar\pi})\tilde\Sigma_{\mathcal{D}}^{-1/2})$ using true target-network features $\tilde\phi_{\bar\psi}(s',a')$ when $\tau < 1$, block-covariant shrinkage $\alpha_{\text{shr}} = 0.05$, amortized Cholesky refresh `T_chol = 4` with subspace re-orthonormalization, and Residual Block Krylov Rayleigh-Ritz (handles indefinite $M_{\text{sym}}$ with zero shift hyperparameter).
   - **Pre-flight Mathematical Assertions (`ALL PASSED`)**:
     - Scale invariance ($\phi \mapsto 7.3\phi$): loss rel err `6.51e-8`, grad rel err `1.97e-6` (`< 1e-5`);
     - Orthogonal rotation invariance ($\phi \mapsto Q\phi$): $\tilde\mu_1$ rel err `6.59e-7` (`< 1e-5`);
     - Residual Block Krylov vs exact `eigh` (indefinite test matrix with $\lambda_{\min} = -2.582$): Top-1 rel err `0.058%` (`< 2%`);
     - Null zero-shift check ($d=512, B=256, \beta=0.05$, fixed $\tau_{\text{sym}} = 1.05$): independent stream `loss = 0.0` (`rho = 1.0256`), AR(1) $\rho=0.7$ stream `loss = 0.0` (`rho = 1.0282`);
     - Exact 5-key arm parity (`action_dim=8, obs_dim=16, max_steps=15000, action_limit=1.0, control_hz=1`) & zero $t=0$ leakage (`max_abs_diff = 0.0`).
   - **Dual-EMA Basis Drift & Denominator Audit**:
     - Across training checkpoints vs exact $B=8192$ `eigh`: Pearson $r = 0.9954$, mean bias `-0.0269`, MAE `0.0269`;
     - Split denominator monitoring: `top1_den_q = 1.0039 -> 0.9990`, `max_v_norm = 1.41 - 1.94` (zero denominator noise-injection cheating).
2. **All 9 Fair Comparator Arms Tested**: Added all 3 lethal `Veto-1` baselines requested (`Veto1d-JointZCA-FullCov`, `Veto1e-DeepLogCORAL` with scale-adaptive ridge + FP64 `eigh` fallback, and `SpectralNorm-TD` Gogianu ICML'21).

---

## 2. Stage-0a Empirical Results (`rotated_mean_skewed` & `null_zero_shift`, `seed=101`, 15k steps)

### A. Cold-Water 4Q Disclosure

| Cold-Water 4Q | Empirical Evidence |
|---|---|
| **Q1. Net gain vs strongest fair baseline** | **FALSIFIED (NEGATIVE)**. Unscaled (`lambda=0.2`): `Ours-SpecGuard-TD` MSE `12,695.4` (`tau=1.0`) / `2,448.4` (`tau=0.1`) loses **`21×` / `5.0×`** to `Hypersphere-TD` (`605.8` / `485.3`). Under fair TD-scale-matched weighting (`--td-scale-match`): 3-line **`Veto1b-DeepCORAL`** achieves **`132.5`** (`tau=1.0`, **`45×` better than `Ours` `5,955.2`**) and `426.0` (`tau=0.1`, `Ours` `306.2` = only `1.39× < 2×` gate, with `2.9×` lower rank). |
| **Q2. Benchmark regime & stratum** | Controlled continuous nonlinear Baird-style MDP ($d_s=16, d_a=8, \gamma=0.99$, exact analytical $Q^*$): `rotated_mean_skewed` (Haar rotation + mean shift + Truncated Geometric $\alpha=3.0$) & `null_zero_shift` (stationary AR(1) on-policy). |
| **Q3. Where It Fails (Primary Failure Modes)** | (1) Unscaled dimensionless `SpecGuard` penalty (`reg_loss = 0.19-0.85`) is drowned `50-1000×` by `[Value^2]` `td_loss (41-562)`; (2) Even with fair `--td-scale-match`, penalizing only top-$r$ whitened generalized eigenvectors induces non-stationary spectral chasing across tail directions (`minReA` stays negative `-0.0910 / -0.0449`, `rSym` stays `1.173 / 1.822 > 1.12`, `erank` drops to `15.3 / 20.1`), losing `45×` to 3-line full-matrix `DeepCORAL` (`erank=80.3`); (3) On `null_zero_shift (tau=1.0)`, dynamic feature evolution raises `rSym` to `1.07 > 1.05`, causing **`4.5×` MSE regression** (`2.957` vs `Vanilla-LN-TD` `0.658`). |
| **Q4. Sample size & stopping discipline** | 15k steps × 9 arms × 2 `tau` modes + fair `--td-scale-match` ablation + `null_zero_shift` check on `probe_seed=101`; stopped immediately per Stage-0a falsifier rule before touching `holdout_seeds` or Stage-0b (saving ~3.8 GPUh). |

### B. Unscaled 9-Arm Showdown on `rotated_mean_skewed` (`seed=101`)

| Arm | `tau=1.0` MSE | `tau=1.0` $\rho_{\text{sym}}$ | `tau=1.0` $\min\mathrm{Re}(\lambda(A))$ | `tau=1.0` `erank` | `tau=0.1` MSE | `tau=0.1` $\rho_{\text{sym}}$ | `tau=0.1` $\min\mathrm{Re}(\lambda(A))$ | `tau=0.1` `erank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vanilla-LN-TD` | `84,155.4` | `1.669` | `-0.0791` | `6.1` | `9,433.6` | `2.120` | `-0.0778` | `16.2` |
| **`Hypersphere-TD`** | **`605.8`** | `1.356` | `-0.0469` | `1.3` | **`485.3`** | `1.376` | `-0.0521` | `1.3` |
| `Veto1a-JointBN-CrossQ` | `129,062.3` (`div`) | `2.813` | `-0.2654` | `2.4` | `113,403.6` (`div`) | `3.340` | `-0.2495` | `1.9` |
| `Veto1b-DeepCORAL` | `7,693.2` | `1.607` | `-0.0978` | `16.0` | `54,683.8` | `1.398` | `-0.0449` | `11.7` |
| `Veto1c-DR3` | `4,215.5` | `2.443` | `-0.0616` | `10.1` | `30,016.4` | `2.088` | `-0.0745` | `8.6` |
| `Veto1d-JointZCA-FullCov` | `112,204.7` (`div`) | `3.322` | `-0.4283` | `5.9` | `55,892.2` | `2.846` | `-0.1437` | `13.3` |
| `Veto1e-DeepLogCORAL` | `div` (`6.7s`) | — | — | `0.0` | `div` (`1.5s`) | — | — | `0.0` |
| `SpectralNorm-TD` (ICML'21) | `93,366.6` | `1.790` | `-0.0682` | `5.7` | `4,338.2` | `1.859` | `-0.0741` | `12.7` |
| `Ours-SpecGuard-TD` (`λ=0.2`) | `12,695.4` | `1.521` | `-0.0770` | `12.0` | `2,448.4` | `2.625` | `-0.0600` | `41.6` |

### C. Fair TD-Scale-Matched Showdown (`--td-scale-match`, identical `sg(max(1, ema_td))` on all regularizers)

| Arm (`--td-scale-match`) | `rotated` `tau=1.0` MSE | `rSym` | `minReA` | `erank` | `rotated` `tau=0.1` MSE | `rSym` | `minReA` | `erank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Veto1b-DeepCORAL` (3-line)** | **`132.5`** | `1.485` | `-0.0379` | **`80.3`** | `426.0` | `1.449` | `-0.0393` | **`57.8`** |
| `Veto1c-DR3` | `2,790.5` | `2.910` | `-0.1178` | `49.8` | `1,142.9` | `2.949` | `-0.0396` | `64.7` |
| `Ours-SpecGuard-TD` (`λ=0.2`) | `5,955.2` (`45×` worse) | `1.173` | `-0.0910` | `15.3` | `306.2` (`1.39× < 2×`) | `1.822` | `-0.0449` | `20.1` |

### D. Zero-Shift On-Policy Null Control (`null_zero_shift`, `--td-scale-match`, `seed=101`)

| Arm | `tau=1.0` MSE | `tau=1.0` `rSym` | `tau=1.0` `erank` | `tau=0.1` MSE | `tau=0.1` `rSym` | `tau=0.1` `erank` |
|---|---:|---:|---:|---:|---:|---:|
| `Vanilla-LN-TD` | **`0.6578`** | `1.072` | `103.3` | `1.3492` | `1.093` | `104.0` |
| `Ours-SpecGuard-TD` | **`2.9567`** (`4.5×` worse!) | `1.069` | `98.0` | `0.9348` | `1.097` | `40.6` (`-61%` rank!) |

---

## 3. Reusable Scientific Lessons & Leads for Ledger

1. **Confirmed Impossibility of Joint Full-Cov Whitening (`JointZCA`)**: Both `Veto1a-JointBN-CrossQ` (`129k div`) and `Veto1d-JointZCA-FullCov` (`112k div`) diverge on rotated tail shift because any invertible joint linear transform leaves generalized eigenvalues $(\Sigma_{\mathcal{D},\pi}, \Sigma_{\mathcal{D}})$ mathematically invariant.
2. **Confirmed Instability of Direct `eigh` Backprop (`DeepLogCORAL`)**: Even with scale-adaptive ridge and FP64 fallback, `DeepLogCORAL` crashes/diverges within `< 7s` due to ill-conditioned/degenerate eigenspace backprop.
3. **Why Top-$r$ Whitened Spectral Guardrails Fail vs Full-Matrix `DeepCORAL` (Core Falsification Lesson)**:
   - Under TD-scale-matched weighting, **3-line full-matrix Euclidean `DeepCORAL`** outperforms top-$r$ whitened spectral guarding by **`45×`** (`MSE 132.5` vs `5,955.2`) while maintaining **`5.2×` higher effective rank** (`80.3` vs `15.3`).
   - Top-$r$ generalized eigenvector penalties chase rotating unstable directions step-by-step without stabilizing the full spectrum simultaneously, and suffer `4.5×` regression even on stationary on-policy `null_zero_shift` due to transient finite-step feature evolution crossing $\tau_{\text{sym}} = 1.05$.
4. **Raw Artifacts Preserved (`G35` compliant — all generator `.py` scripts retained)**:
   - `specguard_td.py`, `run_stage0a_microscope.py`, `run_stage0b_dmc.py`
   - `results/stage0a_rot_t1_rest.json`, `results/stage0a_rot_t01.json`, `results/stage0a_dimfix_rot.json`, `results/stage0a_dimfix_null.json`
