# AR101-03 (`CoherentMoE`) Stage-0 Empirical Report — Proposal: `STOP`

## 1. Executive Conclusions & Proposal (Separated from Raw Evidence)

- **Formal Proposal to Leader**: **`STOP` immediately at Stage-0a (do NOT advance to full Stage-0b or Tier-2).**
- **Cold-Water Verdict (Q1–Q4)**:
  - **Q1 ($\Delta_{\text{net}}$)**: **Negative** against the strongest $K=1$ comparator and against `Equal-WallClock Dense` (`Veto-1h`) in both 0D (`0.77×` vs `Veto1e_SmoothSMoE`, `0.70×` vs `Dense H=2048`) and 16D (`0.93×` vs `Veto1a_StateOnly_Detach`, `0.63×` vs `Dense H=1536`). Even against the 3-line `Veto1g_SphericalKMeans_ALFLB` baseline in 16D, `CoherentMoE-K1` achieved only `1.19×` overall MSE gain (`1.00×` boundary MSE) at `3.8×` slower real GPU wall-clock.
  - **Q2 (Primary Mechanism vs Failure Mode)**: Pillar 1 (Swapped-Sinkhorn temporal slowness, explicitly crediting **Proto-RL**, Yarats et al. ICML 2021 `arXiv:2102.11271`, and **SwAV**, Caron et al. NeurIPS 2020 `arXiv:2006.09882`, alongside **S-BASE** `2202.01169`, **SSR** `2511.08972`, **Jacobs 1991**, **DeepSeek ALF-LB** `2408.15664`, and **SmoothSMoE** `2606.19036`) **did** successfully filter out the 16D fast-oscillating nuisance velocities (`p_cross` dropped `12.8×` from `0.827` on HashMoE to `0.065`, and `NMI=0.341` led all Bellman-free routers). However, **four independent falsifications** killed the full method:
    1. **Sample-splitting penalty of balanced $K=1$ outweighs specialization**: Every balanced $K=1$ arm (`ScaleMoE_K1_Renorm`, `Veto1b/1c/1d/1f/1g/1i`, `CoherentMoE_K1`) suffers an $N$-way reduction in per-expert TD updates and underperforms even `Dense_FLOP_Matched (H=128)` (`31.68–32.21` MSE vs `39.97–66.48`), whereas `ScaleMoE_K2` (`24.13` in 0D / `30.34` in 16D) already closely matches `ScaleMoE_K8` (`21.38` / `26.60`) because TD gradients yield higher regime-aligned NMI (`0.41–0.51`) and $K=2$ smooths boundaries.
    2. **Pillar 3 boundary stitching fails causal ablation**: In 0D, increasing $\lambda_{\text{stitch}} \in \{0.0, 0.05, 0.20, 0.50\}$ monotonically **degraded** both overall MSE (`39.75 -> 39.97 -> 42.97 -> 47.66`) and boundary MSE (`77.36 -> 78.92 -> 85.34 -> 94.10`) despite cutting `p_cross * eps_bdy^2` (`5.50 -> 2.82`), because anchoring adjacent experts to lagging target networks smears true cross-regime curvature. In 16D, `lam=0.05` gave only `2.9%` net MSE gain (`42.67 -> 41.44`) before reversing at `lam >= 0.20`.
    3. **Hard dead-expert and jump-variance gates failed**: `CoherentMoE_K1` retained `15.6%` (0D) / `12.5%` (16D) dead experts (vs `0%` threshold) and `1.50×` (0D) / `2.88×` (16D) `p_cross * eps_bdy^2` reduction vs `HashMoE` (vs `>= 5×` threshold).
    4. **Real GPU wall-clock mirror (`Veto-1h`) refutes "$O(1)$ efficiency"**: On RTX 4090 D (`strict fp32`, `allow_tf32=False`), `CoherentMoE_K1` ran at **`60–64 steps/s`** (`15.7–16.7 ms/step`) — **`3.6×` slower than 8×-heavier `ScaleMoE_K8` (`219–234 steps/s`)** and **`7.0×` slower than `Veto1h_Dense_EqualWC_H1536/2048` (`443–446 steps/s`, MSE `26.24–27.78`)**. Partial `MetaWorld-MT10 (Task-ID-Blind)` headroom runs on `beijin8n1-gpu7` corroborated the same GPU wall-clock reality: wide `Veto1h_Dense_EqualWC_H1024` ran faster (`16.63s/10k`, `601 env_s/s`) than both `Dense_FLOP_Matched` (`17.28s/10k`) and `ScaleMoE_K1_RawProb` (`22.24s/10k`, `81.2%` dead at 100k) while achieving higher return (`2062.5` vs `1748.6`) and SR (`36.7%` peak / `30.0%` final vs `33.3%` / `23.3%`).
  - **Q3 (Where It Fails)**: Fails across both noise-free (0D) and high-noise (16D) switching MDPs on accuracy, boundary MSE, dead-expert elimination, and real GPU wall-clock throughput.
  - **Q4 (Sample Size & Provenance)**: Stage-0a ran all 19 arms × 2 disjoint `probe_seeds=[101, 202]` × 2 noise regimes (76 full training runs, 2048 general + 1024 boundary exact MC test states with 256 rollouts each) on a single physical RTX 4090 D (`beijin8n1-gpu2`); `holdout_seeds=[1001..1005]` were strictly untouched.

---

## 2. Raw Evidence

### 2.1 Pre-GPU 10s Hard Assertions (All 4 PASSED on RTX 4090 D)

| Assertion | Result | Measured Evidence (`stage0a_results.json`) |
|---|---|---|
| 1. `assert_zero_t0_leakage` | **PASS** | `max_abs_diff = 0.0 < 1e-6` across all 8 regimes |
| 2. `assert_arm_parity` | **PASS** | 5 keys (`act_dim, obs_dim, max_steps, action_limit, control_hz`) identical across all 19 arms + exact params/FLOPs/ms registered |
| 3. `assert_sinkhorn_balance_and_bias_dual` | **PASS** | `B256_N16`: `col_err_conv=8.94e-8`, `H=0.701 < 1.386`, `dual_err=9.22e-8 < 1e-5`; `B512_N64`: `col_err_conv=9.97e-8`, `H=1.218 < 2.079`, `dual_err=8.89e-8 < 1e-5`; hard bias excluded from Adam (`|mean(b)| <= 3.5e-10`) |
| 4. `assert_mass_norm_and_zero_td_leak` | **PASS** | Router TD/stitch grad `== 0.0`; per-expert grad norm `N4/N16/N64 = 17.70/20.52/23.87` (ratio `1.348 < 2.0`); stateless `batch=1` no-Sinkhorn trap passed; active FLOPs ratio vs Dense `N4/N16/N64 = 1.147×/1.165×/1.239× <= 1.25×` |

### 2.2 Stage-0a Complete 19-Arm Table — `noise_0d` (0D Noise-Free, RTX 4090 D `beijin8n1-gpu2`, Mean of `probe_seeds=[101, 202]`)

`GenVar = 254.08`, `BdyVar = 321.12`, `true_switch = 0.2621`.

| Arm | Overall MSE | Bdy MSE | Dead % | `p_cross` | `p*eps^2` | Grad Cos | NMI | `K_eff` | Active FLOPs | `train_ms` | `steps/s` | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_FLOP_Matched (H=128)` | 32.21 ± 0.01 | 55.41 | 0.0% | 0.000 | 0.00 | 1.000 | 0.000 | 1.0 | 74,752 | 2.27 | 442 | 38 |
| `Veto1h_Dense_EqualWC_H2048` | **27.78 ± 0.89** | **52.57** | 0.0% | 0.000 | 0.00 | 1.000 | 0.000 | 1.0 | 16,924,672 | **2.26** | **443** | 229 |
| `ScaleMoE_K1_RawProb` | 31.95 ± 0.68 | 56.97 | 84.4% | 0.020 | 1.07 | 0.324 | 0.189 | 1.0 | 87,168 | 4.19 | 238 | 81 |
| `ScaleMoE_K1_Renorm` | 56.98 ± 2.96 | 91.29 | 0.0% | 0.332 | 4.17 | 0.485 | 0.101 | 1.0 | 87,168 | 4.15 | 241 | 55 |
| `ScaleMoE_K2` | **24.13 ± 1.88** | 48.21 | 59.4% | 0.044 | 7.29 | 0.191 | 0.510 | 2.0 | 161,920 | 4.31 | 232 | 74 |
| `ScaleMoE_K8` | **21.38 ± 0.72** | **38.78** | 40.6% | 0.073 | 50.95 | 0.074 | 0.519 | 8.0 | 610,432 | 4.28 | 234 | 88 |
| `Veto1a_StateOnly_Detach` | 34.89 ± 1.59 | 70.98 | 65.6% | 0.039 | 2.58 | 0.300 | 0.472 | 1.0 | 86,656 | 4.31 | 232 | 65 |
| `Veto1b_TD_Shared_ALFLB` | 48.46 ± 3.39 | 77.93 | 9.4% | 0.085 | 5.02 | 0.331 | 0.302 | 1.0 | 86,656 | 5.05 | 198 | 58 |
| `Veto1f_FrozenRand_MassNorm_ALFLB` | 51.48 ± 0.68 | 83.13 | 9.4% | 0.081 | 4.83 | 0.310 | 0.158 | 1.0 | 86,656 | 3.94 | 254 | 53 |
| `Veto1c_HashMoE` | 46.50 ± 1.19 | 86.03 | 0.0% | 0.075 | 6.95 | 0.249 | 0.221 | 1.0 | 75,008 | 3.66 | 273 | 53 |
| `Veto1d_SinkhornOnly` | 46.11 ± 3.70 | 76.24 | 9.4% | 0.068 | 6.12 | 0.261 | 0.315 | 1.0 | 86,400 | 9.58 | 104 | 54 |
| `Veto1e_SmoothSMoE` | 30.59 ± 1.52 | 49.98 | 9.4% | 0.090 | 16.83 | 0.155 | 0.460 | 3.5 | 282,734 | 6.22 | 161 | 77 |
| `Veto1g_SphericalKMeans_ALFLB` | 49.19 ± 3.04 | 80.63 | 6.2% | 0.069 | 5.87 | 0.337 | 0.343 | 1.0 | 75,008 | 4.24 | 236 | 54 |
| `Veto1i_TempSmooth_ALFLB` | 56.81 ± 3.85 | 95.90 | 12.5% | 0.106 | 5.51 | 0.397 | 0.211 | 1.0 | 86,656 | 6.01 | 166 | 55 |
| `CoherentMoE_NoStitch_K1` | 39.75 ± 0.63 | 77.36 | 15.6% | 0.063 | 5.50 | 0.312 | 0.357 | 1.0 | 86,400 | 9.61 | 104 | 53 |
| `CoherentMoE_K1_lam005` | 39.97 ± 0.33 | 78.92 | 15.6% | 0.063 | 4.62 | 0.310 | 0.357 | 1.0 | 86,400 | 15.73 | 64 | 55 |
| `CoherentMoE_K1_lam020` | 42.97 ± 0.55 | 85.34 | 15.6% | 0.063 | 3.67 | 0.318 | 0.357 | 1.0 | 86,400 | 16.04 | 62 | 55 |
| `CoherentMoE_K1_lam050` | 47.66 ± 1.03 | 94.10 | 15.6% | 0.063 | 2.82 | 0.316 | 0.357 | 1.0 | 86,400 | 15.82 | 63 | 55 |
| `CoherentMoE_K2_lam020` | 33.87 ± 1.15 | 66.79 | 15.6% | 0.063 | 2.30 | 0.381 | 0.357 | 2.0 | 161,152 | 16.58 | 60 | 59 |

### 2.3 Stage-0a Complete 19-Arm Table — `noise_16d` (+16D Fast-Oscillating Nuisance Velocities, Same RTX 4090 D)

`GenVar = 267.03`, `BdyVar = 330.32`, `true_switch = 0.2549`.

| Arm | Overall MSE | Bdy MSE | Dead % | `p_cross` | `p*eps^2` | Grad Cos | NMI | `K_eff` | Active FLOPs | `train_ms` | `steps/s` | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dense_FLOP_Matched (H=128)` | 31.68 ± 0.11 | 65.32 | 0.0% | 0.000 | 0.00 | 1.000 | 0.000 | 1.0 | 82,944 | 2.26 | 442 | 48 |
| `Veto1h_Dense_EqualWC_H1536` | **26.24 ± 0.41** | **54.85** | 0.0% | 0.000 | 0.00 | 1.000 | 0.000 | 1.0 | 9,646,080 | **2.24** | **446** | 159 |
| `ScaleMoE_K1_RawProb` | 163.85 ± 37.01 | 216.81 | 93.8% | 0.000 | 0.00 | 1.000 | 0.000 | 1.0 | 97,408 | 4.25 | 235 | 100 |
| `ScaleMoE_K1_Renorm` | 66.48 ± 0.24 | 112.95 | 0.0% | 0.883 | 6.20 | 0.647 | 0.041 | 1.0 | 97,408 | 4.18 | 239 | 64 |
| `ScaleMoE_K2` | 30.34 ± 0.41 | 63.18 | 68.8% | 0.071 | 14.31 | 0.025 | 0.411 | 2.0 | 180,352 | 4.34 | 230 | 87 |
| `ScaleMoE_K8` | **26.60 ± 2.14** | 57.55 | 28.1% | 0.116 | 51.53 | 0.086 | 0.443 | 8.0 | 678,016 | 4.58 | 219 | 101 |
| `Veto1a_StateOnly_Detach` | **38.37 ± 1.82** | **75.28** | 71.9% | 0.111 | 3.02 | 0.406 | 0.165 | 1.0 | 96,896 | 4.23 | 237 | 90 |
| `Veto1b_TD_Shared_ALFLB` | 53.53 ± 0.04 | 97.74 | 0.0% | 0.437 | 7.65 | 0.497 | 0.262 | 1.0 | 96,896 | 4.93 | 203 | 70 |
| `Veto1f_FrozenRand_MassNorm_ALFLB` | 61.69 ± 0.66 | 108.52 | 0.0% | 0.874 | 12.07 | 0.534 | 0.064 | 1.0 | 96,896 | 3.95 | 253 | 65 |
| `Veto1c_HashMoE` | 59.87 ± 1.87 | 104.20 | 0.0% | 0.827 | 14.31 | 0.482 | 0.084 | 1.0 | 83,712 | 3.70 | 271 | 66 |
| `Veto1d_SinkhornOnly` | 51.63 ± 0.25 | 91.20 | 0.0% | 0.652 | 12.65 | 0.464 | 0.204 | 1.0 | 96,640 | 10.08 | 100 | 68 |
| `Veto1e_SmoothSMoE` | 121.71 ± 83.02 | 177.07 | 28.1% | 0.149 | 17.29 | 0.169 | 0.340 | 3.8 | 366,707 | 6.27 | 160 | 102 |
| `Veto1g_SphericalKMeans_ALFLB` | 49.37 ± 0.19 | 92.12 | 0.0% | 0.540 | 11.03 | 0.560 | 0.264 | 1.0 | 83,712 | 4.28 | 234 | 69 |
| `Veto1i_TempSmooth_ALFLB` | 61.42 ± 3.94 | 108.04 | 3.1% | 0.661 | 8.98 | 0.483 | 0.111 | 1.0 | 96,896 | 6.10 | 164 | 64 |
| `CoherentMoE_NoStitch_K1` | 42.67 ± 0.75 | 95.46 | 12.5% | 0.065 | 6.32 | 0.289 | 0.341 | 1.0 | 96,640 | 9.62 | 104 | 66 |
| `CoherentMoE_K1_lam005` | 41.44 ± 0.77 | 91.75 | 12.5% | 0.065 | 4.97 | 0.322 | 0.341 | 1.0 | 96,640 | 16.25 | 62 | 67 |
| `CoherentMoE_K1_lam020` | 43.67 ± 0.88 | 93.98 | 12.5% | 0.065 | 3.55 | 0.366 | 0.341 | 1.0 | 96,640 | 16.71 | 60 | 67 |
| `CoherentMoE_K1_lam050` | 51.49 ± 1.01 | 103.46 | 12.5% | 0.065 | 2.60 | 0.402 | 0.341 | 1.0 | 96,640 | 16.66 | 60 | 67 |
| `CoherentMoE_K2_lam020` | 37.68 ± 0.50 | 79.02 | 12.5% | 0.065 | 2.31 | 0.428 | 0.341 | 2.0 | 179,584 | 16.58 | 60 | 72 |

### 2.4 Partial `MetaWorld-MT10 (Task-ID-Blind)` Headroom Pre-Check (`beijin8n1-gpu7`, Stopped Upon Stage-0a STOP)

| Arm (`seed=101`, `400k` steps, `10` parallel envs) | Peak SR | Final SR | Final Return | `s / 10k steps` | `env_s/s` | `train_ms` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dense_FLOP_Matched (H=256)` | 33.3% | 23.3% | 1748.6 | 17.28 s | 578.9 | 2.09 ms | 177.9 MiB |
| `Veto1h_Dense_EqualWC_H1024` | **36.7%** | **30.0%** | **2062.5** | **16.63 s** | **601.3** | 2.12 ms | 289.6 MiB |
| `ScaleMoE_K1_RawProb` *(100k checkpoint before STOP)* | 10.0% | — | 1028.4 | 22.24 s | 450.0 | — | (`dead=81.2%`) |

### 2.5 Preserved Artifacts (G35 Compliant)
- `coherent_moe_core.py`: Core modules, all 19 arms (`ScaleMoE`, `Veto1a..1i`, `CoherentMoE`), 4 pre-GPU assertions, wall-clock/VRAM/FLOPs profiler.
- `stage0a_microscope.py` -> `stage0a_results.json` (`sha256=5d9e0429b461e45a`).
- `stage0b_headroom_and_rl.py` -> `stage0b_headroom_partial.json`.
- `results.json`, `stage0_report.md`.
