# AR109-05 (`DR-RepVal`) — Part 0b Post-Warmup `Seaquest 200k` Final Binary Falsification Report (`STOP_FALSIFIED`)

- **Verdict**: **`STOP_FALSIFIED`** (`0 / 3` unconditional binary gates passed at `200,000` frames / `6,242` updates, `6.24x` past `warmup=1000`; Stage-0a `4.5+ GPUh` cleanly saved)
- **Branch / Draft PR**: `remote-exp/AR109-05` · Draft PR `#161`
- **Raw Data JSON**: `experiments/remote_20261226_AR109_05_dr_repval/results/part0b_postwarmup_seaquest_200k.json`
- **Generator Script**: `experiments/remote_20261226_AR109_05_dr_repval/run_part0b_postwarmup_seaquest_200k.py`
- **Preserved 200k Checkpoint (for Hugging Face `Lei9999` archival, excluded from Git)**:
  - Host: `autodl-5090-hsy` (`5090hsy-gpu0`)
  - Path: `/root/qll/ar-exp/AR109-05/checkpoints/seaquest_200k_s101_b0.pt`
  - Size: `48.50 MiB` (`50,858,644` bytes)
- **Compute**: `1817.1s` = **`0.5047 GPUh <= 0.55 GPUh`** on `NVIDIA GeForce RTX 5090` (strict `torch.float32`, `allow_tf32=False`, `cudnn.allow_tf32=False`, `COMPUTE_DTYPE=torch.float32`, `compile=False`, `probe_seed=101`, official `NM512/r2dreamer` `becf3387a495e5291d2fc7af94763bebc2f9afef`).

---

## 1. Unconditional Binary Gate Results (`0 / 3 PASS` -> `STOP_FALSIFIED`)

| Gate | Threshold | Measured (`Seaquest 200k`, `6,242` updates) | Result |
|---|---|---|---|
| **Gate (a)**: `corr(true A_B^pi, model A_hat_soft)` | `>= 0.25` | **`+0.0667`** (hard prior `+0.0519`, slow value `+0.0626`) | **FAIL** |
| **Gate (b)**: `DR-RepVal` MC RMSE net reduction vs 5-line `Veto1b` (and `< B0`) | `>= 3.0%` vs `Veto1b` & `< B0` | **`+0.173%`** (`ExactCached`: `24.2288` vs `Veto1b` `24.2708`; `StratTopK2Tail`: `+0.172%` / `24.2291`; beats `B0` `24.8680` ONLY because V-trace clipping in `Veto1b` already takes `93%` of the gain; worse than `Veto1b2_2611.19969` `23.4445`!) | **FAIL** |
| **Gate (c)**: Fixed-state `Var_pi(delta_DR) / Var_pi(delta_B)` | `< 0.95` | **`1.0769`** (`+7.69%` **WORSE**; only `43.8%` states reduced; off-policy `Var_mu_rho` ratio `1.0275`) | **FAIL** |

---

## 2. Mechanistic Post-Mortem (Why `DR-RepVal` Failed Even After Converged Post-Warmup Drift)

1. **The off-policy replay staleness diagnosis IS real, but 1-step RSSM advantage $\hat{A}$ fails to predict real 1-step action advantages on Atari pixels**:
   - At `200k` frames (`71` episodes, `ret_all = 176.3`, `ret_last10 = 224.0`, `ret_max = 540.0`, `stale_replay = 99.23%`), the policy is genuinely sharp (`top2_mass = 0.836`, `E[rho_t] = 0.342`, `E[rho_stored] = 0.384`, `P(rho > 0.1) = 53.9%`, `Kish ESS = 0.436`), `mean(G_B0 - B_t)` turns negative (`-0.083` overall, `-1.262` on oldest 75–100% quartile), and `repval` RSSM+encoder gradient reaches `55.3%` of WM gradient (`cos = +0.217`).
   - Despite `6,242` updates, the 1-step deterministic-prior world model's action-advantage correlation with exact real-ALE 1-step $A_B^\pi(s, a)$ is only **`+0.0667`** (so subtracting $\hat{A}$ adds uncorrelated noise, increasing fixed-state variance by **`+7.69%`**!).
2. **Effective-Horizon Collapse Catch-22 (`P0-6`) Confirmed**:
   - At converged `E[rho_t] = 0.342`, clipped V-trace collapses effective horizon from `18.92` steps down to **`H_eff = 1.48` steps** (vs `H = 15` imagination), and the **15-step trace product median collapses to `2.18e-15`** (only `1.47%` of 15-step windows exceed `0.01`).
3. **Existing Simpler Baselines Capture All Gain Without World-Model CV**:
   - On `M=6` real ALE MC rollouts (`32` aged states, `V_MC mean = 70.05`):
     - `Veto1b2_2611.19969` (`arXiv:2611.19969`): **`23.4445`** overall / **`18.6929`** faithful 75%-recent-20-ep weighted (BEST!)
     - `DR_RepVal_ExactCached` / `StratTopK2Tail`: `24.2288` / `24.2291` (`0.17%` over `Veto1b`)
     - `Veto1b_Plain_BootVTrace`: `24.2708`
     - `Veto1a_NoRepVal`: `24.3151`
     - `Veto1f_BootVTrace_Recent`: `24.3766`
     - `Veto1c_Recency_RepVal`: `24.4952`
     - `Veto1e_RecentOnly_RepVal`: `24.7118`
     - `B0_Default_RepVal`: `24.8680`

---

## 3. Final Clean Closure
- Do **NOT** launch Stage-0a (`4.5 GPUh` saved).
- Keep all historical JSONs untouched (`part0_dr_repval_checks.json`, `part0_stored_latent_alignment.json`, `part0b_postwarmup_seaquest_200k.json`).
- Keep `/root/qll/ar-exp/AR109-05/checkpoints/seaquest_200k_s101_b0.pt` (`48.50 MiB` on `autodl-5090-hsy`) available for Hugging Face (`Lei9999`) archival.
