# AR102-09 (`FactoredNash-GPU`) — Pause Snapshot (2026-12-26 07:40 UTC)

> **Paused per Lei Qian's 07:37 UTC directive.** All GPU jobs and background watchers have been cleanly terminated with zero residual processes. This file preserves the exact pre-pause state, archived evidence, and two high-priority engineering defects diagnosed from the partial native FP64 A100 log so resumption is immediate and clean.

## 1. Branch, PR & Archived Files
- **Repository / Branch / PR**: `QLL-CCDD/auto-research` · `remote-exp/AR102-09` · Draft PR `#159` (base commit `aa729ccf40f15fb3d4fb348b790b2532087e423d`).
- **Experiment directory**: `experiments/remote_20261226_AR102_09_factorednash_gpu/`
- **Archived code (all Review `#86` `P0-1..P0-5` patches integrated; `g2` `audit_preflight.py --strict --stage probe` passed `0 ERROR / 0 WARN`)**:
  - `run_part0_factorednash.py`
  - `src/charnes_ipm.py` (2-pass $O(AB)$ strict dominance pruning, bare Cholesky first + per-diagonal multiplicative ridge on failure, 1-step unregularized IR, best-iterate tracking, tail fallback, `spawn` warmed 32-core HiGHS & Charnes-IPM CPU baselines, OMWU)
  - `src/cuda_charnes_kernel.py` (fused SMEM-resident FP64 CUDA kernel v2 + hybrid dispatcher)
  - `src/benchmarks.py` (Regime A ordinary slow-mixing vs Regime B strongly mixed-strategy coupled slow-mixing, Low-Interaction-Rank CP bilinear $\Phi_U, \Phi_W$ with ANOVA $L_1$ non-additivity metric, `(1e4*Phi, 1e-4*Psi)` scale-invariance stress, multi-scale/degenerate stage games, coupled $r$-rectangular RMDP generators incl. sparse-support large-radius KL)
  - `src/factored_solvers.py` (Dual-Monotone Cached Woodbury-Danskin with `pi_hk_next` reuse, `Plain-Factored-HK`, `AA-10/25`, `AA-10-OMWU`, `GPU-Extragradient-PDHG`, `VI`, dense RCPI, `FactoredNash-CPU32`, and RMDP equivalents)
  - `src/rmdp_oracles.py` (batched FP64 KL / TV-$L_1$ / $L_2$ exact oracles with KL $\lambda \to 0^+$ guard)
  - `src/part0_suite.py` (Sections 1–5 Part 0 suite + gate checks)
- **Archived raw evidence**:
  - `results/part0_a100_partial_20261226.txt` (3.2 KB — raw stdout from native FP64 `NVIDIA A100-SXM4-80GB` run `PID 1271019`/`2206466` before safe pause mid-Section 2; full `results/part0_factorednash_checks.json` had not yet been written at pause time).

## 2. Verified Findings Before Pause

### A. Pre-A100 Hardware-Independent Numerical Precheck (`pro6000-gpu0`, `hardware_wallclock_valid: false`, PyTorch FP64 path)
Used solely for numerical exactness, non-additivity, and iteration-count phase-boundary verification (wall-clock main table remains locked to native 1:2 FP64 A100):
- **`P0-1` exactness (0 Cholesky failures)**: `multiscale_act1_dom1e6` `gap=2.78e-16` (`vs_HiGHS=0.00e+00`), `multiscale_2pass_dom1e6` `gap=4.33e-13` (`vs_HiGHS=5.79e-15`), `multiscale_unprunable_1e5` `gap=3.61e-16`, all duplicate/rank-1/skew degenerate cases `<= 9.71e-12`; random `scale=100` `max_gap <= 9.76e-10`, `vs_HiGHS <= 4.87e-10`.
- **`P0-2` / `P0-3` iteration phase boundary (`|S|=2048, A=B=16, r=64, gamma=0.999`)**:
  - Regime A (ordinary slow-mixing): `FactoredNash` **3 outer iters** (4 stage evals, 0 HK fallbacks) vs `Plain-Factored-HK` 10 outer iters (+34 BR inner).
  - Regime B (strongly coupled mixed-strategy slow-mixing): `FactoredNash` **3 outer iters** (4 evals, 0 fallbacks) vs `Plain-Factored-HK` 14 outer iters (+52 BR inner).
  - Regime B CP bilinear $p=4$ (verified ANOVA non-additivity `L1 = 0.289 > 0`): `FactoredNash` **3 outer iters** (4 evals) vs `Plain-Factored-HK` 16 outer iters (+64 BR inner).
- **`P0-4` scale invariance & coupled RMDP**: `(1e4*Phi, 1e-4*Psi)` gave `res = 4.46e-12`, `max_v_diff = 1.29e-10`; TV / KL / $L_2$ / sparse-support large-radius KL (`rad=25.0`) all converged `<= 7.9e-9` ($L_2$: 4 outer / 5 oracle evals vs `Factored-RPI` 60 inner oracle evals).

### B. Partial Native FP64 A100-SXM4-80GB Log (`results/part0_a100_partial_20261226.txt`)
Admitted on `a100-gpu0` at 07:22 UTC (`172.57s` JIT compile; stopped safely at 07:40 UTC during Section 2 `|S|=65536, B=32`, ~0.30 GPUh consumed). First 6 of 10 Section 2 configs completed:
- `|S|=16384, B=8`: SMEM `904.24ms`, cuBLAS `1009.63ms` (`1.12x`) | CPU32-HiGHS `19.05s` (`21.1x`), CPU32-IPM `172.65s` (`190.9x`)
- `|S|=2048, B=16`: SMEM `476.98ms`, cuBLAS `919.76ms` (`1.93x`) | CPU32-HiGHS `1.86s` (`3.9x`), CPU32-IPM `45.86s` (`96.1x`)
- `|S|=16384, B=16`: SMEM `2302.39ms`, cuBLAS `1621.83ms` (`0.70x`, inflated by Bug #1) | CPU32-HiGHS `24.20s` (`14.9x`), CPU32-IPM `323.24s` (`199.3x`)
- `|S|=65536, B=16`: SMEM `3521.46ms (fb=4)`, cuBLAS `2438.96ms` (`0.69x`, inflated by Bug #1/#2) | CPU32-HiGHS `84.43s` (`34.6x`), CPU32-IPM `1340.78s` (`549.7x`)
- `|S|=2048, B=32`: SMEM `805.18ms`, cuBLAS `1487.32ms` (`1.85x`) | CPU32-HiGHS `1.90s` (`2.4x`), CPU32-IPM `72.60s` (`90.2x`)
- `|S|=16384, B=32`: SMEM `12022.61ms (fb=11)`, cuBLAS `26162.15ms` (`2.18x`) | CPU32-HiGHS `21.39s` (`1.8x`), CPU32-IPM `1023.12s` (`85.1x`) — **heavily contaminated by Bug #2**.

## 3. Two Critical Bugs Diagnosed Before Pause (Fix First Upon Resumption!)
1. **Bug #1 (`src/cuda_charnes_kernel.py` SMEM v2: `vs_HiGHS=5.00e+299` & `retries=877/1024`)**:
   - In A100 Section 1, `charnes_ipm_smem_cuda_v2` triggered `gpu_retry_count = 877/1024` (`16x16`), `432/512` (`32x32`), `185/256` (`64x64`), inflating SMEM timings (because `charnes_ipm_torch` ran on top of 85% of the batch!) and also emitted `v_out = ±5.00e+299` with `gap_out = 0.0` on `pure_saddle_dominant`, `binary_sparse`, and random suites (bypassing tail fallback since `gap_out == 0.0 <= 1e-9`).
   - Root causes identified:
     - **Warp race / divergent `__syncthreads()`** in `s_best_gap` update (`src/cuda_charnes_kernel.py` lines 693–702): thread 0 mutates `s_best_gap` before other warps evaluate `if (ugap < s_best_gap)`. Fix: snapshot `double old_best = s_best_gap; __syncthreads();` before branching and keep `__syncthreads()` outside divergent branches.
     - **`+inf -> NaN -> 1e300` sentinel leakage**: if either `x` or `y` overflows to `+inf`, `xv > 1e-30` passes, `inv_sx = 0`, `x * inv_sx = NaN`, `NaN < 1e300` evaluates false so `lower` stays `1e300`, `upper > lower` is false -> `ugap = 0.0` overwrites `best_x/best_y` and outputs `v_out = 0.5*(upper + 1e300) = 5.00e+299` with `gap_out = 0.0`. Fix: guard `isfinite(xv)` / `isfinite(upper)` / `isfinite(lower)` in CUDA, and catch `~torch.isfinite(v_out) | (v_out.abs() > 1e100)` in Python tail fallback. Also inspect why 85% of random games missed `1e-9` inside SMEM v2 when `charnes_ipm_torch` solved all 877 with `highs_fb = 0`.
2. **Bug #2 (`src/charnes_ipm.py` & `src/cuda_charnes_kernel.py`: `spawn` pool inside GPU timing loop)**:
   - Whenever `highs_fallback_count > 0` (even 4–11 games out of 16,384), `solve_highs_batch_cpu(..., warmup=0)` spawns up to 16 fresh Python processes (`mp_context="spawn"`) inside the GPU wall-clock timer, adding ~10–20s of pure process-spawn overhead (`|S|=16384, B=32`: `SMEM=12.0s, cuBLAS=26.2s`).
   - Fix: for small fallback batches (`highs_fallback_count <= 32`), execute `_solve_highs_chunk` sequentially in-process (`< 20ms` total, zero spawn overhead), or use a persistent pre-warmed worker pool.

## 4. Cleanup, Large-File Inventory & Zero Residual Confirmation
- **Hugging Face upload inventory**: **None needed** — pure FP64 numerical solver project with zero trained neural weights or checkpoints.
- **Remote cleanup (`czh-a100-tun:/home/ma-user/qll/ar-exp/AR102-09`)**: Deleted 4.9 MB `tmp/` CUDA JIT build cache; retained only lightweight source (`352 KB`) and logs (`20 KB`).
- **Zero residual processes**:
  - `czh-a100-tun`: `PID 1271019` (launcher), `PID 2206466` (`run_part0_factorednash.py`), and all child workers stopped cleanly by exact PID/PPID; verified `ZERO_RESIDUAL_A100`.
  - `autodl-pro6000-1` & `autodl-5090-hsy`: verified `ZERO_RESIDUAL_PRO6000` and `ZERO_RESIDUAL_5090HSY`.
  - Local `still.fail` watcher `job_4e7b5f60`: exited cleanly (`exitCode: 0`); `job_list` shows 0 running jobs.
