# AR109-05 (`DR-RepVal`) — Pause Snapshot & Part 0 Complete Archive

- **Pause Timestamp (UTC)**: `2026-12-26T07:40Z` (per Lei Qian's pause & archival directive)
- **Branch / Draft PR**: `remote-exp/AR109-05` · Draft PR `#161` (baseline `e99905d27e06c22aafcd2db66cb0539a23394b0e`; Part 0 data commit `1096b080db62325b1407dc46507fb87c7785be5e`)
- **Stage Reached**: **Part 0 Complete (All External Review `#88` P0-1..P0-6 + P1 patches applied)** — paused cleanly before Stage-0a (`0.0 GPUh` spent on Stage-0a)
- **External Codebase & Numerical Policy**: Official `NM512/r2dreamer` (`becf3387a495e5291d2fc7af94763bebc2f9afef`), strict `torch.float32`, `allow_tf32=False`, `cudnn.allow_tf32=False`, `float32_matmul_precision="highest"`, `COMPUTE_DTYPE=torch.float32`, `compile=False`, `probe_seed=101`, strictly non-maze discrete-action suites (`Atari-100k Seaquest/Breakout`, `Crafter` unit test only).

---

## 1. Saved Artifacts (All Pushed to `remote-exp/AR109-05`, All `< 5 MiB`)

| File | Purpose |
|---|---|
| `experiments/remote_20261226_AR109_05_dr_repval/dr_repval_core.py` | Core `DR-RepVal` + all 12 Veto-1/steelman arms (`StratTopK2Tail`, action-independent stride `S2`, P0-3 episode-boundary zeroing `valid_t=(1-is_last[:,t])*(1-is_first[:,t+1])`, locked `V_bar=_frozen_value` + `_frozen_slow_value` ablation, P1 soft/hard prior switch) |
| `experiments/remote_20261226_AR109_05_dr_repval/run_part0_dr_repval_checks.py` | Full Part 0 verification & microscope runner (Sections 1–4) |
| `experiments/remote_20261226_AR109_05_dr_repval/verify_part0_stored_latent_alignment.py` | Standalone stored-latent vs resampled-posterior off-by-1 alignment unit test |
| `experiments/remote_20261226_AR109_05_dr_repval/results/part0_dr_repval_checks.json` | Raw Part 0 results JSON (`83 KB`, `0.2897 GPUh` on `autodl4090b-gpu0`) |
| `experiments/remote_20261226_AR109_05_dr_repval/results/part0_stored_latent_alignment.json` | Raw stored-latent alignment addendum JSON (`3.2 KB`, `0.0084 GPUh` on `autodl4090b-gpu0`) |

---

## 2. Raw Evidence Summary (Separated from Conclusions)

### A. Section 1 — Exact FP64 Theory (All `< 1e-13`, PASS)
- `theorem1_general_max_err = 1.33e-15`; `theorem1_on_policy_bad_wm_max_err = 1.33e-14`; `theorem1_off_policy_exact_wm_dr_max_err = 5.55e-17` (vs `Veto1b` clipping bias `-0.1030` mean / `0.2409` max abs; `B0` bias `-3.5807` mean / `5.6607` max abs).
- **P0-2 `StratTopK2Tail` (`K=2, |A|=18`)**: exact expectation bias `1.42e-14`; variance ratio vs `K1Reuse` = **`0.0763x`** (`13.1x` lower); abolished biased Top-K renorm had **`8.97x`** worse near-on-policy bias than `Veto1b`.
- **Theorem 2 (action-independent $\Delta(s)$)**: 1-step adv invariance `1.42e-14`, 32-step recursion invariance `7.11e-15`, multi-step fixed point `0.0` (off-policy exact WM) & `1.42e-14` (on-policy bad WM), vs `Veto1b` `0.2237` and `B0` `36.75`.
- **P0-1 Corrected Theorem 3**: 4-term exact conditional variance decomposition error `2.22e-16`; fixed-point ($c_0=0$) variance ratio `0.763x`.

### B. Section 2 — Buffer Off-by-1 Alignment, P0-3 Boundary Safety & RSSM Stochastic-Latent Discovery
- **Stored collection-time `(stoch, deter)` alignment** (`results/part0_stored_latent_alignment.json`): `max |log_pi - log_prob_mu|` = **`1.91e-6`** (`Seaquest`), **`9.54e-7–1.43e-6`** (`Breakout`), **`1.43e-6`** (`Crafter`) — ALL `< 1e-5` (deliberate off-by-1 bug = `2.68–3.39`).
- **P0-3 Boundary & Parity** (`results/part0_dr_repval_checks.json`): `boundary_rho_max = 0.0`, `boundary_c_max = 0.0`, `boundary_delta_max = 0.0`, `cross_episode_leak_max = 0.0`, `cached_deter_vs_loop = 1.19e-7–1.79e-7`, `exact_Epi_Ahat = 0.0`, `zero_t0_leakage = 0.0`, 5-key parity verified across all 12 arms.
- **New Structural Finding (RSSM Stochastic-$z_t$ IS-Ratio Noise)**: Re-running `rssm.observe` on *frozen identical weights* ($\pi \equiv \mu$) resamples stochastic `z_t ~ q(z_t | h_t, e_t)`, causing `max |log_pi - log_mu| = 0.68–0.99`, spurious `w_t in [0.37, 2.22]`, and artificial on-policy `E[rho_t] = 0.837–0.936 < 1.0`.

### C. Section 3 — Real `NM512/r2dreamer` Microscope (`Atari-100k Seaquest` & `Breakout`, 18k frames / 555 updates each, `stale_replay = 99.28%`)
- **$\rho_t$ Survival & Effective Horizon (`P0-6`)**:
  - `Seaquest`: `E[rho_t] = 0.980`, `P(rho > 0.1) = 100.0%` (`> 35%` PASS), `Kish ESS = 0.999`, `H_eff = 13.91` (vs `B0` `18.92`), 15-step trace product median `0.333`.
  - `Breakout`: `E[rho_t] = 0.970`, `P(rho > 0.1) = 100.0%` (`> 35%` PASS), `Kish ESS = 0.997`, `H_eff = 12.24` (vs `B0` `18.92`), 15-step trace product median `0.305`.
- **`repval_grad` & `Veto1a` Attribution (`P0-6`)**:
  - Critic loss share of `0.3 * L_repval`: `27.4%` (`Seaquest`), `28.5%` (`Breakout`), **YET RSSM+encoder gradient norm from `repval` is `0.0183 / 40.82 = 0.045%` (`Seaquest`, `cos = -0.136`) and `0.0351 / 179.01 = 0.020%` (`Breakout`, `cos = -0.405`)** of WM gradient!
  - Matched `9k`-frame `Breakout` live probe (`273` updates, `seed=101`): `Veto1a_NoRepVal` `1.73` (`last10 = 1.70`) vs `B0_Default_RepVal` `1.55` (`last10 = 1.50`).
- **Fixed-State Exact All-Action Conditional Variance (`P0-1`) & Soft/Hard Prior (`P1`)**:
  - `Seaquest`: `Var_pi(delta_DR)/Var_pi(delta_B) = 1.0022` (45.8% states reduced), `corr(true A_B^pi, model A_hat_soft) = -0.041`, `corr(soft, hard) = 0.582`, `corr(frozen_val, slow_val) = 0.976`.
  - `Breakout`: `Var_pi(delta_DR)/Var_pi(delta_B) = 0.9944` (50.0% states reduced), `corr(true A_B^pi, model A_hat_soft) = +0.114`, `corr(soft, hard) = 0.397`, `corr(frozen_val, slow_val) = 0.903`.
- **True Ground-Truth MC Return Calibration (`M=6` ALE rollouts, 24 aged states/game)**:
  - `Seaquest` (`V_MC mean = 37.25`): `B0` RMSE `37.41` (bias `-33.93`, `mean(G_B0-B) = +2.47`) < `Veto1b` `38.27027` $\approx$ `DR_ExactCached` `38.27036` (`+9e-5` vs `Veto1b`) $\approx$ `DR_StratTopK2Tail` `38.27044` < `Veto1c` `38.55` < `Veto1b2` `39.33` < `Veto1a` `39.64` $\approx$ `Veto1e_RecentOnly` `39.65`.
  - `Breakout` (`V_MC mean = 0.704`): `B0` RMSE `0.7545` (`mean(G_B0-B) = +0.098`) < `Veto1b` `0.769577` $\approx$ `DR_ExactCached` `0.769579` (`+2e-6` vs `Veto1b`) < `Veto1c` `0.7832` < `Veto1b2` `0.7985` < `Veto1e_RecentOnly` `0.8508` < `Veto1a` `0.9077`.

### D. Section 4 — Strict FP32 Wall-Clock Benchmark (All `<= 1.08x`, `StratTopK2Tail <= 1.024x` PASS)
- `seaquest_A18_r2dreamer`: `B0 = 344.32 ms` | `StratTopK2Tail = 1.016x` | `StratTopK2Tail_S2 = 1.042x` | `ExactCached = 1.050x` | `K1Reuse = 1.031x`
- `seaquest_A18_dreamer`: `B0 = 412.33 ms` | `StratTopK2Tail = 1.016x` | `StratTopK2Tail_S2 = 1.005x` | `ExactCached = 1.070x` | `K1Reuse = 1.018x`
- `breakout_A4_r2dreamer`: `B0 = 342.03 ms` | `ExactCached = 1.003x` | `StratTopK2Tail = 1.024x` | `StratTopK2Tail_S2 = 1.017x`

---

## 3. Compute Accounting, Remote Checkpoint Inventory & Zero-Residual Confirmation

- **Total GPUh Consumed**: `0.566 GPUh` cumulative (`0.290h` clean Part 0 run + `0.008h` stored-latent alignment addendum + `0.194h` aborted v1 run + `0.074h` 5090 compile/speed probes).
- **Trained Model Checkpoints**: **NONE** (`0` `.pt`/`.ckpt`/`.safetensors` files created; Part 0 was strictly diagnostic). Nothing to upload to Hugging Face.
- **Remote Residual Disk & Processes**:
  - `autodl-4090-48g-2` (`/root/qll/ar-exp/AR109-05`): `~94 MB` (`pydeps` + scripts/logs/JSON), **0 running GPU/CPU processes, 0 queued jobs**.
  - `autodl-5090-hsy` (`/root/qll/ar-exp/AR109-05`): `< 1 MB` (`venv` deleted; scripts/logs only), **0 running GPU/CPU processes, 0 queued jobs**.

---

## 4. Proposal for Leader Decision Upon Resume

1. **Primary Recommendation — `STOP_FALSIFIED` (or Mandatory Late-Stage 100k Gate Before Any Stage-0a)**:
   - While all math (FP64 `< 1e-13`), engineering alignment (`< 2e-6` on stored latents), P0-3 boundary safety (`0.0` leak), and strict FP32 wall-clock (`1.005x–1.024x`) gates **PASS**, the real `NM512/r2dreamer` microscope exposes **four severe empirical challenges**:
     1. 1-step world-model advantage $\hat{A}$ yields **essentially zero gain over 5-line `Veto1b_Plain_BootVTrace`** (`+9e-5` RMSE on Seaquest, `+2e-6` on Breakout; `corr(true A_B^pi, model A_hat) = -0.041` on Seaquest, `+0.114` on Breakout; fixed-state conditional variance ratio `1.002x` / `0.994x`).
     2. In early training (`555` updates, inside `warmup=1000`), `mean(G_B0 - B_t) > 0` (real replay rewards pull critic *up* toward $V_{\text{MC}}$, not down), so clipping $\rho_t \le 1$ actually makes **both** `Veto1b` and `DR-RepVal` worse than `B0` on MC RMSE (`38.27` vs `37.41` on Seaquest; `0.770` vs `0.755` on Breakout).
     3. `repval` gradients into RSSM/encoder are tiny (`0.02%–0.045%` of WM gradient) and anti-correlated (`cos = -0.14` to `-0.40`).
     4. Re-sampling stochastic `z_t` in `rssm.observe` injects substantial IS-weight noise (`w_t in [0.37, 2.22]`, `E[rho] = 0.84–0.94`) even on frozen identical weights.
   - **Honest Caveat**: Because `env_steps=18k` (`555` updates) stayed inside LR `warmup=1000` (`E[rho_t] = 0.97–0.98`, near on-policy), late-stage (`200k–400k` frames / `6k–12k` updates) off-policy drift was not yet reached. If the leader prefers one final falsification test before closing `AR109-05`, run **1 single `400k`-frame (`12.5k`-update, `~0.7h` on 5090) `Seaquest` B0 checkpoint** and re-evaluate `Veto1b` vs `DR-RepVal` + `corr(true A_B^pi, A_hat)` at converged policy sharpness; otherwise **close `AR109-05` cleanly as `STOP_FALSIFIED`** and avoid spending `4.5 GPUh` on Stage-0a.
