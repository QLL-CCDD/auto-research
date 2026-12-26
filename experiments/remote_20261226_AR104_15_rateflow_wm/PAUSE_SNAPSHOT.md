# AR104-15 (`RateFlow-WM`) Pause Snapshot (2026-12-26 07:41 UTC)

Paused cleanly on instruction from Lead Orchestrator / Lei Qian (`2026-12-26 07:37 UTC`). All GPU jobs terminated by exact PID, GPU queue slots verified empty, and all code & first-hand JSON evidence archived on branch `remote-exp/AR104-15` (Draft PR `#163`, `main` and `MASTER_IDEA_LEDGER.md` untouched).

---

## 1. Completed & Verified Artifacts

1. **Audit #90 P0-1..P0-4 Full Code Implementation** (`experiments/remote_20261226_AR104_15_rateflow_wm/`):
   - `envs_multirate.py`: DMControl multi-rate + unmodified `metaworld 3.1.2` standard `action_repeat=dt` wrapper (P0-4, zero custom `dx` clipping distortion, exact `any_substep_success` & `terminal_success`, constant physical duration $T_{\text{phys}}$).
   - `models_rateflow.py`: Strict FP32 (`allow_tf32=False`, `.sum(dim=-1)` joint log-prob) unified `TD-MPC2`/`MRS.Q` backbone implementing `rateflow_wm` (contiguous-halves JIT-fused Helmert-CESI with exact $\Delta t=0$ identity & P0-2 radial overshoot guard, $\omega_{\max}=0.8\pi$, safe $\mathcal{L}_{\text{semi}}$ on $\Delta t\ge 4$), `rateflow_wm_split2` (adaptive 2-pass split CESI for $\Delta t > 4$), P0-1A state intercept head $c_\theta(z)$, P0-1B same-member paired difference $k^*$, P0-1C exact distributional expectation $\sum_i p_i \operatorname{symexp}(b_i)$, P0-3 single-pass MPPI $w(\Delta t)\hat\rho$ + batched $S=2, K=2$ DAU centering, and all steelmen (`veto1a_fixed_mrsq`, `veto1b_tawm_dau`, `veto1c_tawm_res_dau`, `veto1d_cesi_omega0`, `veto1e_rk4_dau`, `veto1f_dau_sac`, `veto1h_substep_chained`, `veto1g_*`).
   - `run_part0a_invariants_timing.py` & `run_part0b_multirate_crucible.py`.
2. **Part 0A Raw JSON (`results/part0a_cesi_invariants_timing.json`, SHA-256 `0ea98de012a6`, `PASS_PROCEED_PART0B_MICRO`)**:
   - Hardware: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, strict `torch.float32`, `allow_tf32=False` (`tf32_matmul=False, tf32_cudnn=False`), wall time `48.24s` (`0.0134 GPUh`).
   - **Theorem 1 / P0-2 Invariants**: Helmert zero-sum max err `4.77e-7 < 1e-6` (`fp64: 1.11e-16`), exact $\Delta t=0$ identity `0.0` (`eta` & `z`), adversarial box-overshoot guard `max|eta|=5.752` & `min_simnorm_entropy=1.159` (eliminating `22.971 / 7.57e-10` deadlock), $\Delta t=1000$ finite & contractive (`simplex_sum_err=2.38e-7`), damped oscillator exact `0.0` vs Euler divergence across all $\Delta t \ge 0.25$.
   - **P0-1 / P1-3 Off-Policy DAU Unit Test**:
     - `da=4`: unpatched `a_mse=33.35, actor_grad_cos=-0.9908, v_progress=0.074` → patched `a_mse=9.27e-5, actor_grad_cos=+1.0000, v_progress=0.9984`.
     - `da=6`: unpatched `a_mse=34.10, actor_grad_cos=-0.9910, v_progress=0.052` → patched `a_mse=0.0105, actor_grad_cos=+1.0000, v_progress=0.9829`.
     - P0-1C Two-Hot exact expectation abs err `1.56e-6`.
   - **P0-4 Simulator Invariance & Zero `t=0` Leakage**: `assert_zero_t0_leakage` `max_abs_diff = 0.0` across `acrobot-swingup`, `walker-run`, `cheetah-run`, `drawer-close-v3`; unmodified `metaworld 3.1.2` `action_repeat=dt` achieves `0.0 mm` TCP/drawer error and `0.0` reward diff across `dt in {1, 2, 4, 6, 8}` (`100%` success).
   - **P0-3 Strict FP32 5M-Scale Wall-Clock Timing**:
     - MPPI `RateFlow-WM / MRS.Q` = **`1.019x`** (`<= 1.05x` PASS).
     - Pure H=3 dynamics `RateFlow-WM / RK4` = **`0.287x`** (`<= 0.35x` PASS; full-MPPI `0.527x` due to non-dynamics Amdahl floor).
     - Training step `RateFlow-WM / MRS.Q` = **`1.626x`** (within `1.4–1.8x` target).
     - `Veto-1h Substep-Chained` MPPI latency vs single-pass `RateFlow-WM`: `2.01x` at `dt=6`, `2.48x` at `dt=8` (`rateflow_wm_split2` is `1.48x` at `dt=8`).

---

## 2. Partial Part 0B-micro First-Hand Evidence Captured Before Pause

Part 0B-micro (`pro6000-1`, `coprime_train={2,3,4}`, `25,000` primitive steps, `utd=0.30`, `eval_episodes=3`, seed `101`) completed the full 9-arm `acrobot-swingup` evaluation and was paused cleanly right at the start of `drawer-close-v3` (so `results/part0b_multirate_crucible.json` was not yet written).

### Verbatim `acrobot-swingup` 9-Arm Raw Log (`part0b_micro.log`)

| Arm | Train Time / Last-5 Ret | OOD168J | Coarse68 | Sub13 | Lat1 | MSE168 (H=3 Rew) | `dt=8` ms/dec (ep ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rateflow_wm` (single-pass CESI) | `112.4s / 52.6` | `33.8` | `26.6` | `42.3` | `43.6` | `0.0020` | `5.44 (688)` |
| `rateflow_wm_split2` (2-pass `dt>4`) | `0.0s (reused)` | `23.2` | `27.1` | `28.7` | `36.4` | `0.0014` | `8.89 (1521)` |
| `veto1a_fixed_mrsq` (`dt=2` fixed) | `121.6s / 77.4` | `49.8` | `51.4` | `51.5` | `70.8` | `0.0185` | `15.26 (1600)` |
| `veto1b_tawm_dau` (TAWM + DAU) | `108.5s / 73.5` | **`67.7`** | **`97.2`** | `53.2` | `69.6` | **`0.0007`** | `9.30 (2031)` |
| `veto1c_tawm_res_dau` (Euler Res) | `154.2s / 36.6` | `17.8` | `14.0` | `40.5` | `24.6` | `0.0096` | `5.41 (1181)` |
| `veto1d_cesi_omega0` (`omega=0`) | `128.9s / 35.8` | `24.9` | `19.5` | `31.0` | `10.8` | `0.0111` | `10.24 (1177)` |
| `veto1f_dau_sac` (`H=0` model-free) | `75.5s / 5.0` | `6.5` | `6.9` | `5.5` | `5.8` | `0.0008` | `4.21 (494)` |
| `veto1h_substep_chained` (`dt=2` chain) | `0.0s (reused)` | `45.9` | `28.8` | `38.1` | `43.2` | `0.0010` | `14.88 (1881)` |
| `veto1g_indexshift_warmstart` (ablation) | `0.0s (reused)` | `42.4` | `34.8` | `57.7` | `55.1` | `0.0020` | `5.50 (704)` |

> **Critical Honest Early Signal (for Lead Orchestrator upon resume)**:
> On `acrobot-swingup` (`25k` primitive steps, seed `101`), while `rateflow_wm` beat `veto1c_tawm_res_dau` (`33.8` vs `17.8`, `MSE 0.0020` vs `0.0096`) and `veto1d_cesi_omega0` (`33.8` vs `24.9`, `Lat1 43.6` vs `10.8`), **`rateflow_wm` trailed BOTH `veto1b_tawm_dau` (`33.8` vs `67.7`, `MSE 0.0020` vs `0.0007`) and `veto1a_fixed_mrsq` (`33.8` vs `49.8`) / `veto1h_substep_chained` (`33.8` vs `45.9`)**, and `veto1g_indexshift_warmstart` beat physical-time warm-start (`42.4` vs `33.8`). Note also that `veto1a` ran `3,750` grad updates (`dt=2` fixed) vs `2,704` grad updates for `{2,3,4}` arms (`utd` scaled by macro steps instead of primitive steps). Upon resume, decide whether to (a) equalize gradient steps across fixed-rate vs multi-rate (`grad_steps` per primitive step) and finish `drawer-close-v3` + `cheetah-run`, or (b) treat `veto1b_tawm_dau` (`67.7` vs `33.8`, identical `2,704` grad steps) as a strong falsification signal for `STOP_FALSIFIED` after completing `drawer-close-v3`.

---

## 3. Weight Inventory & Residual Process Audit

- **Model Checkpoints (`.pt/.pth/.ckpt/.safetensors`)**: **NONE (`0` files)** on both `autodl-pro6000-1` (`/root/qll/ar-exp/AR104-15`, `42M` total = `pydeps/metaworld` + scripts/logs/JSON) and `autodl-5090-hsy` (`/root/qll/ar-exp/AR104-15`, `42M` total). Nothing requires Hugging Face upload.
- **Residual Processes & GPU Queue Reservations**: Verified `0` running `AR104-15` processes and `0` GPU queue reservations on both `autodl-pro6000-1` (PIDs `257522`, `257515` stopped; stale `257515-257522.json` cleared) and `autodl-5090-hsy`.
