# SUMMARY: AR101-04 (`LapEq-AC`) Stage-0a & Natural `MT10-v3` Pre-Check Results

**Status**: Proposed **STOP** after Stage-0a + Natural `MT10-v3` Pre-Check (see `STOP_NOTE.md`).

## 1. Pre-GPU Hard Assertions (`results/stage0a_lqr_v2_results.json`)

| Assertion | Pass | Measured Evidence (RTX 4090 D, strict fp32, `allow_tf32=False`) |
|---|---|---|
| `A1` Zero $t=0$ Leakage | **PASS** | `max_abs_diff = 0.0` (`atol = 1e-6`) |
| `A2` 5-Key Parity + Wall-Clock (`<= 1.12x`) | **FAIL** | Parity OK; SAC `LapEq-AC = 1.0915x`, **TD3 `LapEq-AC = 1.3069x` (> `1.12x`)** vs `Veto1i = 0.9267x` (SAC) / `1.0058x` (TD3) |
| `A3` Cold-Start Unit Scale | **PASS** | `mu = [0.0, 0.0]`, `S = [1.7836, 1.7836]` (vs naive uniform init `S = 800,620.88`) |
| `A4` Scale Recovery & Same-Ep Contraction | **FAIL** | `R^2 = 0.9843`, `E[r^2] = 0.9982 < 1.1080`, but `p95(|log(S'/S)|) = 0.1549 > 0.08`, `c_0=0.01` bin-floor error `402.7%` (`est_S=0.431` vs `0.086`), `grad_ratio = 5.24x` |
| `A5` High-DoF ($d_a=38, r\equiv 0$) P0 #1 Fix | **PASS** | Old bootstrapped target `S`: `[1.784, 23.334, 26.086, 323.689]`; Patched exogenous MC `S`: `[1.7834, 0.9888, 0.2245, 0.211]` |

## 2. Stage-0a 6-Task $10^5\times$ Heterogeneous LQR Microscope (`probe_seeds = [101, 202]`)

| Arm | Dense SAC Opt | Dense SAC Low ($c_k\le 0.1$) | Dense TD3 Opt | Sparse SAC Opt | Sparse TD3 Opt | SAC `steps/s` |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_mt_popart` (Task-ID Upper Bound) | **+0.9406** | **+0.9638** | **+0.0905** | **+0.9842** | **+0.2303** | 136.9 |
| `veto1j_state_alpha` (5-line $\alpha_\omega(s)$ + `symlog(Q)`) | **+0.8526** | +0.8694 | — | +0.4371 | — | 125.5 |
| `veto1i_ep_traj_norm` (3-line EpTrajNorm, 0 NN) | **+0.8446** | +0.8595 | -9.3030 | **+0.9524** | -1.2517 | **170.4** |
| `veto1h_symlog_q` (1-line `symlog(Q)` Actor) | **+0.8414** | +0.6913 | -3.3475 | +0.6969 | -1.4137 | 122.8 |
| `veto1b_simbav2_global` | +0.4506 | +0.3173 | -8.1967 | -0.0751 | -1.5019 | 157.2 |
| `veto1c_td3bc_qnorm` | +0.2823 | +0.4534 | -6.3493 | — | — | 164.4 |
| `veto1d_dreamerv3_pct` | +0.2379 | +0.0497 | -11.3611 | — | — | 133.2 |
| `veto1a_wide2048` (`H=2048` Dense) | -2.7398 | -5.5328 | -5.7230 | — | — | 145.5 |
| `veto1a_wide1536` (`H=1536` Dense) | -3.8786 | -9.7953 | -4.7150 | — | — | 138.1 |
| `veto1f_smooth` ($\nabla_a Q/\sqrt{\|\nabla_a Q\|^2+c^2}$) | -4.5446 | -9.6986 | -3.2313 | -1.0324 | -1.3455 | 149.2 |
| `vanilla` (`H=1024` Dense) | -5.0731 | -10.8282 | -3.6165 | -1.1794 | -1.4439 | 138.7 |
| `veto1e_hlgauss_only` (BRC/DySEL w/o task_id) | -5.9644 | -10.8776 | -10.5986 | — | — | 132.2 |
| `veto1f_grad_norm` (raw $\nabla_a Q/\|\nabla_a Q\|$) | -7.4500 | -4.5869 | -5.4381 | — | — | 167.5 |
| `veto1g_pointwise_no_js` ($\lambda_{\text{tr}}=0$) | -25.9182 | -19.3806 | -34.7551 | -1.2068 | -1.7693 | 143.2 |
| **`lapeq_ac` ($\lambda_{\text{tr}}=4.0$, patched)** | **-17.7665** | **-23.5705** | **-41.2920** | **-1.5085** | **-1.7816** | 136.3 |
| `lapeq_ac_no_ent` (ablation) | -34.4064 | -24.6475 | — | — | — | 140.6 |

## 3. Causal Root-Cause Isolation (`results/stage0a_postmortem_diag.json`, Dense SAC seed 101)

| Variant | Mean Opt | Low-Scale Opt | `p95(|log(S'/S)|)` | `max gamma*S'/S` | `R^2(log S)` |
|---|---:|---:|---:|---:|---:|
| `lapeq_ac` ($\lambda_{\text{tr}}=4$) | -17.6532 | -33.4989 | 0.1416 | 2.0739 | 0.9806 |
| `lapeq_lam20` | -0.6675 | +0.1527 | 0.1374 | 1.1371 | 0.9949 |
| `lapeq_lam100` | +0.6938 | +0.7490 | 0.0041 | **0.9579** | 0.9929 |
| `lapeq_zero_mu_lam4` | -33.2480 | -31.9730 | 0.2256 | 1.9748 | 0.9658 |
| `lapeq_const_edge_lam4` | +0.7033 | +0.8219 | 0.0249 | 1.0172 | 0.9929 |
| `lapeq_const_edge_lam20` | +0.7820 | +0.7935 | 0.0089 | **0.9616** | 0.9938 |

Even with strict contraction restored ($\lambda_{\text{tr}}=100$ or `const_edge_lam20`), `LapEq-AC` (`+0.694` / `+0.782`) trails 1-line `Veto1h` (`+0.841`), 3-line `Veto1i` (`+0.845`), and 5-line `Veto1j` (`+0.853`).

## 4. Natural Unmodified `MetaWorld MT10-v3` Pre-Check (`results/mt10_v3_natural_precheck_v2.json` & `mt10_v3_lapeq100_check.json`)

- **Pure 39-dim `obs` Task Decodability (200 episodes, 160/40 disjoint split)**: Full-rollout Linear `89.55%`, MLP256 `89.65%` (`t=0` Linear `90.00%`, MLP256 `87.50%`). Eight tasks decode at `100.0%`; aliasing is confined to `reach-v3` (`33.0%`) and `pick-place-v3` (`63.5%`).
- **Unmodified Natural `MT10-v3` (pure 39-dim, SAC 200k steps, seed `101`)**:

| Arm | 100k SR | 200k SR | 200k Mean Return | 200k `Q_ratio` | 200k `grad_ratio` |
|---|---:|---:|---:|---:|---:|
| `oracle_mt_popart` (Task-ID + per-task $\alpha_k$) | 0.220 | **0.230** | 1144.8 | 95.31x | 113.79x |
| `veto1b_simbav2_global` | 0.200 | **0.190** | **1306.9** | 15.72x | 9.16x |
| `veto1j_state_alpha` | 0.110 | 0.180 | 1245.0 | 6.96x | 4.90x |
| `vanilla` (`H=1024` Dense) | 0.150 | 0.160 | 1322.9 | 53.63x | 13.53x |
| `veto1h_symlog_q` | 0.190 | 0.140 | 1114.2 | 8.58x | 6.07x |
| **`lapeq_ac` ($\lambda_{\text{tr}}=1.0$)** | 0.080 | **0.110** | **440.7** | 3046.75x | 2272.92x |
| `veto1i_ep_traj_norm` | 0.020 | 0.030 | 325.4 | 2755.66x | 1797.24x |
| **`lapeq_ac` ($\lambda_{\text{tr}}=100.0$)** | 0.000 | **0.020** | **237.6** | 26302.84x | 7266.26x |
