# AR104-02 (`CertVeto-RL`) Stage-0a & Stage-0b Experimental Report

- **Idea ID**: `AR104-02` (`certveto_rl`: *Certified Counterfactual Dominance and Anti-Censorship Action Verification*)
- **Stage Verdict**: **`STOP_FALSIFIED`** (Honest Early Stop per Pre-Registered Stage-0b Contract in `scope.json` & Strategy Audit Patch `168b4c92`)
- **Date**: `2026-12-25`
- **Hardware & Compliance**: All runs executed on `beijin-4090D-8-node-02` (`NVIDIA GeForce RTX 4090 D`) via official `a2r` per-GPU queue (`--job_class other`); strict `torch.float32` (`allow_tf32=False`, `cudnn.deterministic=True`); `assert_zero_t0_leakage(atol=1e-6)` verified; 5-key `assert_arm_parity` verified; 100% same physical GPU per task across all arms & all 3 seeds (`gpu3` for `walker-run`, `gpu4` for `cartpole-swingup-sparse`, `gpu6` for `soccer-v2` & `push-v2`, `gpu7` for `hammer-v2`); disjoint `probe_seeds=[101, 102, 103]` (`holdout_seeds=[201..205]` untouched, SHA-256 initial-state overlap = `0`).

---

## Cold-Water Four Questions (Q1–Q4)

1. **Q1 — Net Gain ($\Delta_{\text{net}}$ vs Strongest Prior Baseline `VETO + Q_min (MRS.Q)`)**:
   - **All 4 Primary Stage-0b Tasks (DMControl 2 + MetaWorld 2, 3 seeds each)**:
     - `Veto-ON` normalized score: `veto_qmin (MRS.Q) = 52.73%` vs `certveto_rl = 48.20%` (**`-4.54 pp` net loss**).
     - `Veto-OFF` (Zero-Veto Deployment) normalized score: `veto_qmin = 45.26%` vs `certveto_rl = 46.48%` (**`+1.22 pp`**; `certveto_rl` reduces Zero-Veto deployment drop from `7.48 pp` to `1.71 pp`, and beats Vanilla `veto` OFF `32.91%` by `+13.57 pp`).
   - **By Suite**:
     - **DMControl (2 tasks, 10 arms × 3 seeds)**: `certveto_rl = 69.72% ON / 67.96% OFF` vs `veto_qmin = 63.80% ON / 62.18% OFF` (`+5.92 pp ON / +5.78 pp OFF`), `veto = 56.64% ON / 62.49% OFF`, `veto_thompson = 55.54%`, `veto_ucb = 53.19%`, `veto_uncond_hinge = 35.84%`, `sac = 34.02%`, `veto_decaying_bc = 24.85%`, `veto_bc = 1.92%`.
     - **MetaWorld (2 primary tasks, 9 arms × 3 seeds)**: `certveto_rl = 26.67% SR ON / 25.00% SR OFF` vs `veto_qmin = 41.67% SR ON / 28.33% SR OFF` (**`-15.00 pp ON / -3.33 pp OFF`**), `sac = 21.67%`, `veto_thompson = 21.67% ON / 21.67% OFF`, `veto_decaying_bc = 16.67%`, `veto_bc = 11.67%`, `veto_cql_random = 10.00%`, `veto = 6.67%`, `veto_uncond_hinge = 6.67%`.
   - **Contract Gate Count**: `0 / 4` primary tasks pass all pre-registered Stage-0b gates (`walker-run`: `10/11`, `hammer-v2`: `10/11`, `cartpole-swingup-sparse`: `9/11`, `soccer-v2`: `3/11`).

2. **Q2 — Primary Proof Zone vs Guard Zone Separation**:
   - **Verified Positive Mechanism Zone (DMControl smooth locomotion / non-myopic sparse swingup)**:
     - On `walker-run`, `certveto_rl` (`613.2 ON / 576.3 OFF`) beats `veto_qmin` (`494.0 / 457.6`) by `+24.1% ON / +25.9% OFF`, beats `veto` (`455.7 / 453.9`) by `+34.6% ON / +27.0% OFF`, and beats `veto_uncond_hinge` (`381.0`) by `+60.9%` while avoiding the severe entropy collapse of `veto_bc` (`38.3`) and `veto_decaying_bc` (`167.2, H=-27.20`).
     - On `cartpole-swingup-sparse`, `certveto_rl` (`781.3 ON / 782.9 OFF`) solves 3/3 seeds `>750`, eliminates the `N`-candidate OOD Winner's Curse visible in `veto_ucb` (`OOD_exec 4->16->64 = 8.5% -> 19.5% -> 35.5%`), and beats `veto_uncond_hinge` (`335.8`) by `+132.7%` (proving live re-certification prevents stale-veto critic poisoning), **but ties `veto_qmin` (`782.0 ON / 786.0 OFF`)**.
   - **Guard / Failure Zone (MetaWorld contact manipulation)**:
     - Fails decisively on both calibrated MetaWorld tasks (`hammer-v2`: `46.7% vs 70.0%` `veto_qmin`; `soccer-v2`: `6.7% vs 13.3%` `veto_qmin` & `16.7%/23.3%` `veto_bc`) as well as Stage-0a `push-v2` (`0% vs 6.7%` `veto`).

3. **Q3 — Where It Fails & Root-Cause Mechanism**:
   - **Failure Mode 1 (High-Variance Contact Manipulation Breaks Tri-Partition Certification)**: On MetaWorld (`soccer-v2`, `hammer-v2`, `push-v2`), contact-rich dense rewards are `O(10^2–10^3)`, pushing world-model ensemble return spread `std_j_hat` to **`1.01–2.13`** (an order of magnitude larger than DMControl's `0.10–0.27`). Wide `[L_cert, U_cert]` intervals collapse the live-recertified dominance rate `recert_keep_rate` to **`6.8%` on `soccer-v2` and `7.1%` on `push-v2`** (vs `34.0%–45.8%` on DMControl), while inflating the uncertain Survivor Set so `certveto_rl` executes poor exploratory actions (`OOD_exec = 22.8%–27.5%` on `hammer-v2`, `10.6%–15.4%` on `soccer-v2`) instead of greedy `Q_min`.
   - **Failure Mode 2 (`MRS.Q` / `VETO+Q_min` Already Absorbs Most Non-Myopic Benefit on Sparse Swingup)**: On `cartpole-swingup-sparse`, simple deterministic `VETO + Q_min` achieves `782.0 ON / 786.0 OFF` (zero deployment gap), matching `certveto_rl` (`781.3 / 782.9`) without tri-partition or counterfactual critic hinges.
   - **Failure Mode 3 (Vanilla `VETO` Zero-Veto Gap Is Task-Dependent)**: While `VETO+Q_min` exhibits clear Zero-Veto Deployment Collapse on manipulation (`hammer-v2`: `-20.0 pp SR / -23.9% ret`; `soccer-v2`: `-6.7 pp SR / -51.4% ret`), Vanilla `VETO` on `cartpole-swingup-sparse` actually has *higher* `Veto-OFF` (`795.9`) than `Veto-ON` (`677.2`) because short-horizon `H=3` execution hurts sparse swingup while real-data `Q` remains longer-horizon.

4. **Q4 — Independent Sample Size**:
   - **4 primary Stage-0b tasks × 3 independent probe seeds (`[101, 102, 103]`) × 10 evaluation episodes per seed** (`n = 30` episodes/arm/task, `n = 120` paired evaluation episodes per arm across the 4 primary tasks; `10` arms on DMControl, `9` arms on MetaWorld, plus `8` arms × 3 seeds on auxiliary `push-v2` and `13` tasks in single-seed floor calibration). Total independent training runs executed: **`146` full RL training runs** on `RTX 4090 D`.

---

## 1. Stage-0a Floor Calibration (`SAC-LN UTD=4`, `seed=101`)

All 13 candidate tasks were calibrated under `SAC-LN (UTD=4, action_repeat=2, strict float32)` to avoid 0%-floor deadzones and >75% saturated ceilings (`results/stage0_floor_calibration.json`):

| Task | Physics Steps | Final Return | Final SR (%) | Calibration Band | Selected for Stage-0b |
|---|---:|---:|---:|---|---|
| `dmcontrol:walker-run` | 120k | 577.6 | — | **IN_HEADROOM (57.8%)** | **Yes** |
| `dmcontrol:cartpole-swingup-sparse` | 150k | 272.8 | — | **IN_HEADROOM (27.3%)** | **Yes** |
| `dmcontrol:hopper-hop` | 150k | 66.0 | — | BELOW_20 (6.6%) | No |
| `dmcontrol:acrobot-swingup` | 150k | 25.8 | — | BELOW_20 (2.6%) | No |
| `dmcontrol:quadruped-run` | — | — | — | ENV_ERROR (`np.in1d` removed in NumPy 2.x) | No |
| `metaworld:soccer-v2` | 100k | 543.4 | 20.0% | **IN_HEADROOM (20.0%)** | **Yes (100k)** |
| `metaworld:hammer-v2` | 100k (60k ramp) | 4481.2 (60k: ~1474) | 100% (3-seed 60k: 30.0%) | **IN_HEADROOM at 60k (30.0% 3-seed SAC)** | **Yes (60k)** |
| `metaworld:push-v2` | 150k | 116.0 | 10.0% (3-seed: 0.0%) | BELOW_20 | Stage-0a aux probe only |
| `metaworld:pick-place-v2` | 150k | 7.2 | 0.0% | BELOW_20 | No |
| `metaworld:peg-insert-side-v2` | 120k | 277.1 | 0.0% | BELOW_20 | No |
| `metaworld:basketball-v2` | 120k | 10.7 | 0.0% | BELOW_20 | No |
| `metaworld:sweep-v2` / `coffee-push-v2` | 100k | 296.7 / 19.1 | 0.0% / 0.0% | BELOW_20 | No |
| `metaworld:door/drawer/window-open, reach-wall` | 100k | 4120–4813 | 100.0% | SATURATED_ABOVE_75 | No |

---

## 2. Full Stage-0b Head-to-Head Tables (3 Seeds `[101, 102, 103]`, Same Physical GPU per Task)

### 2.1 `dmcontrol:walker-run` (`beijin8n2-gpu3`, 120k physics steps, 10 arms × 3 seeds)

| Arm | Veto-ON Return | Veto-OFF Return | Zero-Veto Gap | Late `Q_overest` | Entropy `H` | `bar_sigma_pi` (0–20k → late) | `std_j_hat` | `recert_keep` | `OOD(4/16/64)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `certveto_rl` | **613.2 ± 26.2** | **576.3 ± 39.6** | +6.1% | 47.1% | -6.01 | 0.58 → 0.20 | 0.105 | 34.0% | 2.7 / 2.0 / 2.3% |
| `veto_thompson` | 569.3 ± 8.3 | 539.9 ± 20.9 | +5.1% | 51.8% | -6.00 | 0.58 → 0.19 | 0.108 | — | 3.5 / 2.7 / 2.1% |
| `veto_ucb` | 553.3 ± 4.9 | 543.4 ± 11.6 | +1.8% | 54.1% | -6.00 | 0.60 → 0.18 | 0.081 | — | 3.1 / 3.3 / 2.9% |
| `veto_qmin` (`MRS.Q`) | 494.0 ± 80.9 | 457.6 ± 97.5 | +8.2% | 49.6% | -6.02 | 0.57 → 0.20 | 0.100 | — | — |
| `veto_cql_random` | 460.4 ± 32.5 | 488.9 ± 25.4 | -6.5% | 50.0% | -6.00 | 0.74 → 0.20 | 0.008 | — | — |
| `veto` (Vanilla) | 455.7 ± 94.1 | 453.9 ± 79.2 | -0.5% | 53.1% | -6.02 | 0.66 → 0.18 | 0.009 | — | 2.9 / 2.7 / 2.6% |
| `sac` (`SAC-LN`) | 429.8 ± 66.4 | 429.8 ± 66.4 | 0.0% | 0.0% | -6.01 | 0.60 → 0.17 | 0.000 | — | — |
| `veto_uncond_hinge` | 381.0 ± 14.2 | 389.6 ± 30.9 | -2.2% | 52.5% | -6.00 | 0.69 → 0.19 | 0.008 | — | — |
| `veto_decaying_bc` | 167.2 ± 41.7 | 168.1 ± 42.1 | -0.5% | 52.8% | **-27.20** | 0.50 → 0.21 | 0.001 | — | — |
| `veto_bc` | 38.3 ± 3.5 | 35.2 ± 4.0 | +8.1% | 36.1% | -4.34 | 0.58 → 0.41 | 0.001 | — | — |

- Gates (`10/11` PASS): Beats `veto` (`+34.6%`), `veto_qmin` (`+24.1%`), `veto_cql_random` (`+33.2%`), `veto_uncond_hinge` (`+60.9%`), `veto_bc`, `veto_decaying_bc`, and `sac`; beats `veto_thompson` by `+7.7%` (0.3% below the `+8.0%` gate).

### 2.2 `dmcontrol:cartpole-swingup-sparse` (`beijin8n2-gpu4`, 150k physics steps, 10 arms × 3 seeds)

| Arm | Veto-ON Return | Veto-OFF Return | Zero-Veto Gap | Late `Q_overest` | Entropy `H` | `bar_sigma_pi` (0–20k → late) | `std_j_hat` | `recert_keep` | `OOD(4/16/64)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `veto_qmin` (`MRS.Q`) | **782.0 ± 50.1** | 786.0 ± 49.2 | -0.5% | 72.5% | -1.00 | 0.71 → 0.22 | 0.471 | — | — |
| `certveto_rl` | 781.3 ± 35.5 | 782.9 ± 36.2 | -0.2% | 64.4% | -0.99 | 0.77 → 0.17 | 0.270 | 45.8% | 2.5 / 4.6 / 7.5% |
| `veto` (Vanilla) | 677.2 ± 142.0 | **795.9 ± 21.9** | -24.8% | 74.1% | -0.99 | 0.84 → 0.20 | 0.024 | — | 4.3 / 7.4 / 8.3% |
| `veto_thompson` | 541.5 ± 357.6 | 539.4 ± 356.9 | +1.3% | 52.7% | -1.00 | 0.85 → 0.32 | 0.509 | — | 5.7 / 4.3 / 4.6% |
| `veto_ucb` | 510.4 ± 341.0 | 484.1 ± 319.3 | -0.5% | 45.9% | -1.00 | 0.87 → 0.31 | 0.250 | — | **8.5 / 19.5 / 35.5%** |
| `veto_cql_random` | 509.8 ± 340.5 | 502.0 ± 336.0 | +2.5% | 77.0% | -1.00 | 0.88 → 0.24 | 0.014 | — | — |
| `veto_uncond_hinge` | 335.8 ± 303.2 | 360.4 ± 295.3 | -19.0% | 65.8% | -1.00 | 0.74 → 0.21 | 0.011 | — | — |
| `veto_decaying_bc` | 329.8 ± 331.1 | 344.3 ± 311.4 | -10.4% | 84.1% | -1.03 | 1.17 → 1.40 | 0.005 | — | — |
| `sac` (`SAC-LN`) | 250.7 ± 354.5 | 250.7 ± 354.5 | 0.0% | 0.0% | -0.91 | 0.89 → 0.45 | 0.000 | — | — |
| `veto_bc` | 0.2 ± 0.2 | 14.8 ± 20.9 | — | 58.0% | -0.99 | 1.68 → 1.93 | 0.001 | — | — |

- Gates (`9/11` PASS): Fails `G1_on_vs_veto_qmin` (tie `-0.09%` vs required `+10%`) and `G3_off_vs_veto` (`782.9` vs `795.9`, `-1.6%`).

### 2.3 `metaworld:hammer-v2` (`beijin8n2-gpu7`, 60k physics steps, 9 arms × 3 seeds)

| Arm | Veto-ON Return (SR) | Veto-OFF Return (SR) | Zero-Veto Gap (Ret / SR) | Late `Q_overest` | Entropy `H` | `std_j_hat` | `recert_keep` | `OOD(4/16/64)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `veto_qmin` (`MRS.Q`) | **1990.6 ± 637.1 (70.0%)** | **1459.2 ± 313.0 (50.0%)** | +23.9% / +20.0 pp | 57.2% | -3.97 | 1.377 | — | — |
| `certveto_rl` | 1728.8 ± 1261.6 (46.7%) | 1454.5 ± 981.4 (43.3%) | +12.6% / +3.3 pp | 50.2% | -4.03 | 1.007 | 32.1% | 22.8 / 27.5 / 24.8% |
| `veto_thompson` | 1953.2 ± 977.2 (33.3%) | 1579.5 ± 606.7 (26.7%) | +14.9% / +6.7 pp | 53.8% | -4.01 | 1.435 | — | 18.2 / 12.8 / 18.0% |
| `sac` (`SAC-LN`) | 1474.4 ± 678.3 (30.0%) | 1474.4 ± 678.3 (30.0%) | 0.0% / 0.0 pp | 0.0% | -4.07 | 0.000 | — | — |
| `veto_decaying_bc` | 782.3 ± 207.6 (33.3%) | 780.0 ± 184.8 (26.7%) | -0.7% / +6.7 pp | 52.3% | **-10.41** | 0.020 | — | — |
| `veto_cql_random` | 1394.5 ± 821.5 (10.0%) | 1340.7 ± 797.7 (10.0%) | +5.5% / 0.0 pp | 49.9% | -4.02 | 0.057 | — | — |
| `veto_uncond_hinge` | 1227.2 ± 821.6 (10.0%) | 1342.2 ± 862.9 (20.0%) | -10.7% / -10.0 pp | 50.3% | -4.06 | 0.054 | — | — |
| `veto_bc` | 740.2 ± 209.2 (6.7%) | 793.4 ± 312.9 (0.0%) | -7.5% / +6.7 pp | 65.3% | -0.77 | 0.039 | — | — |
| `veto` (Vanilla) | 1512.3 ± 314.8 (3.3%) | 1303.2 ± 263.4 (0.0%) | +13.2% / +3.3 pp | 55.8% | -4.03 | 0.035 | — | 8.6 / 5.0 / 13.5% |

- Gates (`10/11` PASS): Passes every gate **except `G1_on_vs_veto_qmin`** (`46.7%` vs `70.0%`, `-23.3 pp` behind `MRS.Q`).

### 2.4 `metaworld:soccer-v2` (`beijin8n2-gpu6`, 100k physics steps, 9 arms × 3 seeds)

| Arm | Veto-ON Return (SR) | Veto-OFF Return (SR) | Zero-Veto Gap (Ret / SR) | Late `Q_overest` | Entropy `H` | `std_j_hat` | `recert_keep` | `OOD(4/16/64)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `veto_bc` | **462.8 ± 212.0 (16.7%)** | **583.5 ± 233.4 (23.3%)** | -30.9% / -6.7 pp | 55.9% | -3.90 | 0.079 | — | — |
| `veto_qmin` (`MRS.Q`) | 435.3 ± 95.3 (13.3%) | 204.9 ± 109.3 (6.7%) | **+51.4% / +6.7 pp** | 49.0% | -3.94 | 2.126 | — | — |
| `sac` (`SAC-LN`) | 411.2 ± 219.2 (13.3%) | 411.2 ± 219.2 (13.3%) | 0.0% / 0.0 pp | 0.0% | -3.97 | 0.000 | — | — |
| `veto_thompson` | 374.3 ± 167.5 (10.0%) | 394.3 ± 236.9 (16.7%) | +3.1% / -6.7 pp | 45.7% | -4.00 | 2.147 | — | 9.4 / 7.6 / 9.0% |
| `veto` (Vanilla) | 277.1 ± 270.5 (10.0%) | 293.2 ± 275.7 (6.7%) | -14.6% / +3.3 pp | 55.9% | -3.98 | 0.040 | — | 10.1 / 6.9 / 3.3% |
| `veto_cql_random` | 269.9 ± 164.2 (10.0%) | 219.2 ± 224.9 (6.7%) | +28.4% / +3.3 pp | 52.4% | -4.02 | 0.036 | — | — |
| `certveto_rl` | 248.1 ± 311.6 (6.7%) | 272.1 ± 301.5 (6.7%) | -97.6% / 0.0 pp | 53.3% | -3.97 | 1.983 | **6.8%** | 10.6 / 15.4 / 12.7% |
| `veto_uncond_hinge` | 187.6 ± 99.3 (3.3%) | 108.1 ± 43.5 (0.0%) | +29.7% / +3.3 pp | 47.7% | -3.96 | 0.035 | — | — |
| `veto_decaying_bc` | 98.9 ± 21.4 (0.0%) | 85.1 ± 26.5 (0.0%) | +15.1% / 0.0 pp | 54.1% | -4.03 | 0.049 | — | — |

- Gates (`3/11` PASS): Clear failure across `veto`, `veto_qmin`, `veto_thompson`, `veto_cql_random`, `veto_bc`, and `sac`.

### 2.5 Auxiliary Stage-0a Probe: `metaworld:push-v2` (`beijin8n2-gpu6`, 120k physics steps, 8 arms × 3 seeds; SAC 0%-floor)
- `veto`: `468.3 (6.7% ON) / 452.4 (6.7% OFF)` vs `certveto_rl`: `106.9 (0.0% ON) / 174.1 (6.7% OFF)` (`recert_keep = 7.1%`, `std_j_hat = 1.776`), `veto_uncond_hinge`: `62.9 (0%)`, `veto_decaying_bc`: `60.5 (0%)`, `veto_ucb`: `48.4 (3.3%)`, `veto_bc`: `34.9 (0%)`, `sac`: `32.5 (0%)`, `veto_thompson`: `26.1 (0%)`.

---

## 3. Conclusion & Actionable Leads for Ledger

- **Decision**: **`STOP_FALSIFIED` at Stage-0b**. Do **not** spend 20 GPUh on Tier-1/Tier-2 confirmation for the current `CertVeto-RL` formulation.
- **What Held Scientifically (Reusable Findings / Leads)**:
  1. **Stale-Veto Critic Poisoning Is Real**: Across all 4 primary tasks, naive 2-line unconditional hinge (`veto_uncond_hinge`) degrades sharply below Vanilla `veto` (`-16%` on `walker-run`, `-50%` on `cartpole-sparse`, `-32%` on `soccer-v2`), whereas live re-certification rescues DMControl performance (`+61%` to `+133%` over `veto_uncond_hinge`).
  2. **Zero-Veto Deployment Collapse Is Real in `MRS.Q` (`VETO+Q_min`) on Manipulation**: `veto_qmin` suffers `-20.0 pp SR / -23.9% return` drop on `hammer-v2` and `-51.4% return` drop on `soccer-v2` when the verifier is turned off at deployment.
  3. **Actionable Lead (`scale-invariant quantile/rank certification`)**: Replacing raw return-scale confidence intervals (`std_j_hat` explodes `10×` on MetaWorld contact rewards) with **rank/quantile-normalized epistemic gating + greedy `Q_min` execution with counterfactual critic distillation only for deployment** (decoupling execution conservatism from critic Zero-Veto grounding) could directly resolve the MetaWorld failure boundary, if pursued as a separate follow-up idea.
