# AR102-02 (`TruncAdj-MPC`) Stage-0a De-Confounded Falsification Report

- **Verdict**: **`STOP_STAGE0A_FALSIFIED`** (both hard kill triggers failed decisively; Stage-0b / MuJoCo NOT launched)
- **Date**: `2026-12-25`
- **Hardware & Precision**: Single `NVIDIA GeForce RTX 4090` (48 GiB, `autodl-4090-48g-1`, `torch 2.8.0+cu128`), strict `torch.float32` (`allow_tf32=False`) for all accuracy/timing/VRAM/learning arms + `torch.float64` analytical exactness check; `elapsed = 361.8 s` (`0.10 GPUh`).
- **Evidence**:
  - Code: `truncadj_osqp.py`, `benchmarks_qp_mpc.py`, `run_stage0a_probe.py`
  - Raw JSON: `results/stage0a_deconfounded_results.json`
  - Raw Log: `results/stage0a_run_stdout.txt`
  - Guardrails: `assert_zero_t0_leakage(atol=1e-6)` PASS, 5-key `assert_arm_parity` PASS, `probe_seeds=[101, 102]` strictly disjoint from `holdout_seeds=[201..205]`.

---

## Cold-Water Four Questions

| Question | First-Hand Empirical Answer |
|---|---|
| **Q1. Net Gain ($\Delta_{\text{net}}$)** | **Negative / Null against de-confounded baselines.** vs `Veto1f_HandWritten_uint8` (identical hand-written cached-$L$ reverse sweep, 1-byte `uint8` mask, no bit-packing): end-to-end speedup is **`0.952x–1.000x`** (zero speedup or up to 4.8% slower), batched MPC total layer VRAM (`static_AL + tape`) drops by only **`0.89%–1.43%`** (`18.5 MiB` out of `2080 MiB`). On `Portfolio-250` (`K=80`, near equal hard feasibility), `TruncAdj-2Bit` test regret (`0.1202`) **loses** to `BPQP (2411.19285)` (`0.1135`, `-5.95%`), **loses** to `Veto1h_SPO+` (`0.0749`, `-60.56%`, `2.1x` faster), **loses** to `Two-Stage MSE` (`0.0603`), and **ties** `HandWritten_uint8` (`0.1202`, `0.00%`) at slower wall-clock (`11.35s` vs `10.92s`). |
| **Q2. Primary vs Guardrail Scope** | **Primary claim falsified.** While the algebraic identity holds to machine precision (`3.4e-16`–`1.63e-15` in FP64; `1.2e-7`–`1.4e-6` in FP32), the claimed system and end-to-end learning advantages collapse once confounded baselines are stripped away. |
| **Q3. Where It Fails (Root Causes)** | 1) **Memory claim inflated ~40x**: actual `Unrolled FP32` saved activation at `B=512, n=512, m=1024, K=50` is **`154.9 MiB`** (full 4-vector tape `350 MiB`, `uint8` `31.9 MiB`, `2-bit` `13.4 MiB`), NOT `~6 GB+`; in batched MPC, static `(P, A, L)` takes **`2048 MiB`**, drowning out the `18.5 MiB` saving (`0.89%`). 2) **Speedup was 100% confounded**: the `2.02x–2.40x` backward gain vs `SqrtK_Checkpoint` comes entirely from writing a custom `autograd.Function` without recomputation (`HandWritten_uint8` gets `2.02x–2.40x`; `2-bit` gets `2.02x–2.37x`), and `Unrolled FP32` backward (`212.8 ms` / `13.47 ms`) already matches `2-bit` (`214.9 ms` / `13.40 ms`). 3) **"Zero forward feasibility bias" is self-contradictory**: with fixed $\rho$, at $K \in \{5, 10, 20, 40\}$ primal splitting residual $\|Ax^{(K)}-w^{(K)}\|_\infty$ is `1.4e-3` to `1.13` with **`98.4%–100.0%` hard violation rate (`>1e-4`)** across all 3 benchmarks. 4) **When $K$ is raised toward feasibility (`K=80` on Portfolio-250)**, `BPQP` and `SPO+` both beat `TruncAdj-2Bit` in regret AND run faster. |
| **Q4. Independent Sample Size** | Stage-0a probe: FP64 check on 2 benchmarks (`B=16`, 4 `K` values), FP32 gradient/feasibility microscope on 3 benchmarks (`B=64`, 4 `K` values, 9 arms), GPU VRAM/wall-clock profiling across 5 `(n, m, B, K, shared/batched)` regimes (25 timed runs each), and `Portfolio-250` neural learning across `probe_seeds=[101, 102]` (`n_train=512, n_test=256`, 7 arms + Two-Stage MSE). |

---

## Key Empirical Tables

### 1. De-Confounded VRAM (`total_vram = static_AL + saved_act`) & Wall-Clock (`chol + fwd + bwd`, RTX 4090 FP32 `allow_tf32=False`)

| Regime `(n, m, B, K)` | Static `(P,A,L)` | Arm | Saved Act (MiB) | Total VRAM (MiB) | `chol` (ms) | `fwd` (ms) | `bwd` (ms) | `total` (ms) | `2-bit` vs `uint8` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `(512, 1024, 512, 50)` **Batched MPC** | `2048.0` | `Unrolled_FP32` | `154.93` | `2202.93` | `21.57` | `212.9` | `212.79` | `447.3` | — |
| | `2048.0` | `SqrtK_Checkpoint` | `41.93` | `2089.93` | `21.57` | `214.5` | `434.29` | `670.4` | — |
| | `2048.0` | `HandWritten_uint8` | `31.93` | `2079.93` | `21.57` | `214.49` | `215.13` | `451.18` | baseline |
| | `2048.0` | **`TruncAdj_2Bit`** | **`13.43`** | **`2061.43`** | `21.57` | `214.72` | `214.91` | `451.20` | **`1.000x` speed / `-0.89%` VRAM** |
| | `2048.0` | `BPQP (2411.19285)` | `7.93` | `2055.93` | `21.57` | `214.5` | `214.03` | `450.1` | faster & smaller |
| | `2048.0` | `JFB-1` | `7.93` | `2055.93` | `21.57` | `214.5` | `2.21` | `238.3` | `97x` faster bwd |
| `(512, 1024, 512, 50)` **Shared QP** | `4.0` | `Unrolled_FP32` | `154.00` | `158.00` | `0.25` | `13.6` | `13.47` | `27.3` | — |
| | `4.0` | `SqrtK_Checkpoint` | `41.00` | `45.00` | `0.25` | `13.6` | `31.78` | `45.6` | — |
| | `4.0` | `HandWritten_uint8` | `32.00` | `36.00` | `0.25` | `13.60` | `13.22` | `27.08` | baseline |
| | `4.0` | **`TruncAdj_2Bit`** | **`12.50`** | **`16.50`** | `0.25` | `13.67` | `13.40` | `27.32` | **`0.991x` speed (slower) / `-19.5 MiB`** |

### 2. Forward Primal Feasibility Residual $\|A x^{(K)} - w^{(K)}\|_\infty$ (Fixed $\rho$, Hard Violation Rate `> 1e-4`)

| Benchmark | `K=5` | `K=10` | `K=20` | `K=40` |
|---|---|---|---|---|
| `IEEE57_DCOPF` (`n=146, m=325`) | `2.46e-1` (`100%`) | `1.49e-1` (`100%`) | `6.11e-2` (`100%`) | `1.77e-2` (`100%`) |
| `CartPole_MPC` (`n=150, m=210`) | `1.13e+0` (`100%`) | `3.77e-1` (`100%`) | `2.09e-1` (`100%`) | `1.18e-1` (`100%`) |
| `Portfolio_250` (`n=250, m=277`) | `1.63e-1` (`100%`) | `1.18e-2` (`100%`) | `3.28e-3` (`100%`) | `1.39e-3` (`98.4%`) |

### 3. `Portfolio-250` Learning Gate (`K=80`, `probe_seeds=[101, 102]`, Mean Across 2 Seeds)

| Arm | Mean Test Regret ($\downarrow$) | Max Constraint Viol | Mean Wall (s) | Peak VRAM (MiB) | `TruncAdj-2Bit` Gain vs Arm |
|---|---:|---:|---:|---:|---:|
| `Two-Stage MSE` (no diff QP) | `0.0603` | `~3e-4` | — | — | `-99.3%` (worse) |
| `Veto1h_SPO+` (convex surrogate) | **`0.0749`** | `3.20e-4` | **`5.45`** | `29.5` | **`-60.56%` (worse)** |
| `BPQP (2411.19285)` | **`0.1135`** | `2.96e-4` | `9.80` | `28.9` | **`-5.95%` (worse)** |
| `Veto1f_HandWritten_uint8` | `0.1202` | `3.01e-4` | `10.92` | `30.2` | `0.00%` (tie, slower) |
| **`Ours_TruncAdj_2Bit`** | `0.1202` | `3.01e-4` | `11.35` | `28.9` | — |
| `Veto1g_JFB1` | `0.2908` | `3.68e-2` | `5.60` | `28.9` | `+58.65%` |
| `Veto1h_STE` | `0.5281` | `4.09e-2` | `5.70` | `29.5` | `+77.23%` |
| `SmoothedTurboMPC` ($\mu=10^{-3}$) | `-0.1757`* | `9.58e-3`* (`32x` infeasible) | `40.11` | `197.3` | infeasible forward* |

*\*Note: `SmoothedTurboMPC` attains negative nominal regret only because its forward log-barrier violates the budget/box constraints by `~1.0e-2` (`32x` larger than feasible methods).*

---

## Conclusion
`AR102-02` (`TruncAdj-MPC`) is cleanly **falsified at Stage-0a** on both de-confounded system value (`Gate 1 FAIL`) and equal-feasibility end-to-end learning value (`Gate 2 FAIL`). Recommend closing as a documented negative empirical finding without spending Stage-0b / MuJoCo compute.
