# AR102-07 (`QREP-GPU`) Pause Snapshot — 2026-12-26 07:40 UTC

- **Branch / Draft PR**: `remote-exp/AR102-07` / Draft PR `#147` (`[WIP]`, `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Status at Pause**: **Stage-0a Step 1b 1-Shot Bugfix Final Gate PASSED (`step1b_final_gate_passed = true`)** — cleanly paused per Qian Lei's 2026-12-26 07:37 UTC pause-and-archive directive, ready to unlock Stage-0a Step 2 (multi-seed probe -> Gate 1) upon resume.
- **Hardware / Precision**: `NVIDIA A100-SXM4-80GB`, strict native `torch.float64` / `torch.complex128`, `allow_tf32=False`, `qics 1.1.3`, equal wall-clock cap `cap_s = 45.0s`, launched via `a2r.pipelines.task_factory` per-GPU queue (`--job_class other`).
- **Cumulative Stage-0a Compute**:
  - `Part 0` (`b326aa0`): `results/part0_qrep_checks.json` (**frozen, untouched**)
  - `Stage-0a Step 1` (`531c21d`): `0.4291 GPUh` (`1544.9s`) -> `results/stage0a_step1_killgate.json` (**frozen, untouched**)
  - `Stage-0a Step 1b` (`07ad7bc`): `0.2559 GPUh` (`921.2s`, including `96.8s` CPU `QICS` calls in Suite 1; `~0.229 GPUh` pure GPU time) -> `results/stage0a_step1b_bugfix_final_gate.json`

---

## 1. Cold-Water Four Questions (Step 1b Verbatim Evidence)

- **Q1 (Net Gain $\Delta_{\text{net}}$)**:
  - **3/4 irreducible suites** cleared **`d=64` AND `d=128` at `kkt < 1e-8`** with **`weak_duality_ok = true`** (`d_obj <= p_obj`) within the `45s` equal wall-clock cap:
    1. **Suite 2 (`Irreducible REE over PPT Cone`)**: `d=64` **`9.29s, kkt=2.00e-9`** (`38it/635k`, `obj=1.0437569212` matching FISTA primal to 10 digits; `V1c` fails `8.92e-2`; `V1d` fails `7.27e-1` at `41.13s`; `QICS` returned `unknown` at `64.81s`; `Direct DK` is `1.18x` faster than `Stieltjes64` `10.97s`); `d=128` **`15.35s, kkt=4.95e-9`** (`58it/1049k`, `obj=1.0990708835` matching FISTA primal to 10 digits; `V1c` `1.63e-1`; `V1d` `7.61e-1` at `41.31s`; `QICS` $O(d^6)$ OOM/wall).
    2. **Suite 1 (`Non-Degenerate Multi-Basis QKD`, `p_obj > 0.1`)**: `d=64, p=16` **`13.57s, kkt=6.76e-9`** (`34it/1638k`, `obj=1.18000775`, **`rel_err vs QICS optimal = 5.27e-8 < 1e-7`**, **`3.42x` faster than CPU `QICS` `46.46s`**; `V1c` `1.00`; `V1d` `1.10e-2` at `36.38s`); `d=128, p=32` **`22.81s, kkt=8.06e-9`** (`45it/2528k`, `obj=1.17740414`, `dobj=1.17740413`, `wd=True`; CPU `QICS` hit timeout at `50.37s` with `status=near_optimal`, `obj=1.17730160`, `8 iters`, making `QREP-GPU` **`2.21x` faster AND converged while QICS timed out**; `V1c` `1.36`; `V1d` `8.53e-3` at `42.60s`). Note: the programmatic flag `step1b_suites_passing_d64_d128_1e8` listed `Suite 2` & `Suite 3` (`Gate=True`) because Suite 1's strict `<1e-6` diff check compared against QICS's unfinished `near_optimal` `d=128` objective (`err=8.71e-5`).
    3. **Suite 3 (`Irreducible Right-MLE Spectral-Box`)**: `d=64, p=24` **`32.98s, kkt=4.18e-9`** (`26it/2354k`; `V1c` `6.38e-2`; `V1d_Fixed` `1.47e-5` at `27.38s`, 3,500x looser); `d=128, p=32` **`31.01s, kkt=5.62e-9`** (`29it/2745k`, faster than `V1d_Fixed` `32.83s` AND **26,000x tighter KKT** `5.62e-9` vs `1.46e-4`; `V1c` `1.22e-1`).
- **Q2 (Primary Moat vs. Honest Concessions)**:
  - **Primary Moat**: Irreducible right-argument / coupled-cone QRE problems (`REE over PPT cone`, `Non-degenerate multi-basis QKD`, `Right-MLE spectral-box`), where no unconstrained exponential-family dual reduction exists and first-order / CPU `QICS` either fail to certify duality (`kkt ~ 1e-4 .. 7e-1`) or hit $O(d^6)$ memory/time walls.
  - **Honest Scope Concessions**: Fixed-$Y$ linear-equality Von Neumann projection (solved in `0.10–0.49s` to `<9e-9` by 20-line GPU Dual Smooth L-BFGS, moved out in Part 0); dense general constraints with $p > 256$ (`O(p d^3)` dual-Schur wall); non-aligned adversarial low-rank supports ($\operatorname{supp}(X^*)\not\subseteq\operatorname{supp}(Y^*)$).
- **Q3 (Where It Fails / Remaining Bottlenecks)**:
  1. **`REE 16x16 (d=256)`**: Reached `25.51s` (`60it / 1340k`, `p_res=4.92e-12`, `kkt=1.31e-2`, `wd=True`, `59x` tighter than `V1d` `7.73e-1`), stopping early only because `max_outer=60` was hit with `19.5s` left on the `45s` clock.
  2. **`Suite 4 Coupled (X, Y) Non-Commuting QREP (d=64, 128)`**: Improved 22x over Step 1 (`1.30e-4 -> 5.77e-6` at `d=64`, matching QICS `-0.368333`; `7.38e-6` at `d=128`, `117x–134x` tighter than `V1d`, `wd=True`), but still hit the `45s` cap (`3338k / 3721k` Krylov steps) before reaching `1e-8` — needs either relaxed `cap_s=90s` or stronger coupled-block preconditioning.
  3. **Triton DK Kernel at `d=1024`**: `57.0 / 74.9ms` vs cuBLAS DMMA Stieltjes `22.4 / 44.8ms` (`0.39x–0.60x`); Direct DK's verified advantage at `d >= 512` is machine precision (`3.3e-16`) + preserving Schur-complement SPD at $u \le 10^{-8}$ (where Stieltjes `Q=64` loses SPD, $\lambda_{\min}=-1348$), not raw `d=1024` FLOP throughput.
- **Q4 (Sample Size)**: Single-seed Stage-0a gate (`10` kernel benchmarks + `9` fixed-suite A100 multi-arm comparisons at `cap_s=45s`); 3-seed `probe_seeds=[101, 202, 303]` sweep is deferred to Step 2 upon resume.

---

## 2. Step 1b Verbatim Results Table (`results/stage0a_step1b_bugfix_final_gate.json`, `cap_s = 45.0s`)

| Suite / Case | `QREP-GPU` (time / `kkt` / iters / `wd` / `obj`) | `Veto-1c` Unprecond | `Veto-1d` Fair Equal-Wall | CPU `QICS 1.1.3` |
|---|---|---|---|---|
| **REE `8x8 (d=64)`** | **PASS `9.29s` `kkt=2.00e-9`** (`38it/635k`, `wd=True`, `1.04375692`; `St64=10.97s`) | `19.60s` `8.92e-2` | `41.13s` `7.27e-1` (`obj=1.043757`, `lb=0.2852`) | `64.81s` `unknown` |
| **REE `8x16 (d=128)`** | **PASS `15.35s` `kkt=4.95e-9`** (`58it/1049k`, `wd=True`, `1.09907088`) | `24.52s` `1.63e-1` | `41.31s` `7.61e-1` (`obj=1.099071`, `lb=0.2630`) | $O(d^6)$ wall |
| **REE `16x16 (d=256)`** | `25.51s` `kkt=1.31e-2` (`60it/1340k` hit `max_outer=60`, `wd=True`) | skipped | `41.33s` `7.73e-1` (`obj=1.132669`, `lb=0.2566`) | $O(d^6)$ wall |
| **QKD `d=64, p=16`** | **PASS `13.57s` `kkt=6.76e-9`** (`34it/1638k`, `wd=True`, `1.18000775`) | `45.59s` `1.00e+0` | `36.38s` `1.10e-2` (`lb=1.166698`) | `46.46s` `optimal` (`err=5.27e-8`, **`3.42x` slower**) |
| **QKD `d=128, p=32`** | **PASS `22.81s` `kkt=8.06e-9`** (`45it/2528k`, `wd=True`, `1.17740414`) | `45.39s` `1.36e+0` | `42.60s` `8.53e-3` (`lb=1.163744`) | `50.37s` `near_optimal` (timeout, **`2.21x` slower**) |
| **RightMLE `d=64, p=24`** | **PASS `32.98s` `kkt=4.18e-9`** (`26it/2354k`, `wd=True`, `3.15694305`) | `47.11s` `6.38e-2` | `27.38s` `1.47e-5` (3,500x looser) | — |
| **RightMLE `d=128, p=32`** | **PASS `31.01s` `kkt=5.62e-9`** (`29it/2745k`, `wd=True`, `3.85083566`) | `45.86s` `1.22e-1` | `32.83s` `1.46e-4` (26,000x looser) | — |
| **CoupledQREP `d=64, p=20`** | `45.35s` `kkt=5.77e-6` (`26it/3338k`, `wd=True`, `-0.36833246`) | — | `32.75s` `7.73e-4` (134x looser) | `46.17s` `optimal` (`-0.36833305`) |
| **CoupledQREP `d=128, p=32`** | `45.73s` `kkt=7.38e-6` (`30it/3721k`, `wd=True`, `-0.36870872`) | — | `45.97s` `8.65e-4` (117x looser) | `8.6GB` $O(d^6)$ wall |

---

## 3. Artifact Inventory & Remote Cleanup

- **GitHub Branch `remote-exp/AR102-07`** (all files `< 100 KB`, zero `>5 MiB`, `g2` `audit_preflight.py --strict --stage probe` = `0 ERROR`):
  - `scope.json`, `novelty_audit_log.json`, `novelty_prefetched_candidates.json`, `novelty_prefetched_digest.md`, `PAUSE_SNAPSHOT.md`
  - `results/part0_qrep_checks.json` (33 KB, frozen)
  - `results/stage0a_step1_killgate.json` (27 KB, frozen)
  - `results/stage0a_step1b_bugfix_final_gate.json` (17 KB, Step 1b final gate `Gate=True`)
  - `src/{dk_kernels,qrep_ipm,ree_mle_solvers,steelman_baselines,stage0a_solvers,stage0a_step1b_solvers,run_part0,run_part0_tail,run_part0_t45,run_stage0a_step1,run_stage0a_step1b}.py`
- **Hugging Face Check**: Pure matrix-free FP64 convex/IPM solver — **no trained weights or checkpoints** exist (nothing to upload to HF).
- **Remote `a100-4cards` (`/home/ma-user/work/qll/ar-exp/AR102-07`)**:
  - Removed `pydeps/` (`405 MB` pip wheels, reproducible via `pip install qics==1.1.3`), `tmp/` (`4.5 MB` Triton/Numba JIT cache), and `src/__pycache__`.
  - Retained only lightweight `logs/` (`84 KB`), `results/` (`88 KB`), and `src/` (`~420 KB`).
  - Verified **0 residual `AR102-07` processes**, **0 active `a2r` GPU queue slots**, and **0 running session background jobs**.

---

## 4. Resume Instructions (Stage-0a Step 2 -> Gate 1)

1. Reinstall `qics==1.1.3` into `/home/ma-user/work/qll/ar-exp/AR102-07/pydeps` on `a100-4cards`.
2. Run **Stage-0a Step 2 (`<= 0.50–0.75 GPUh`)** into a new JSON `results/stage0a_step2_multiseed.json`:
   - Raise `REE` `max_outer=90` to verify `REE 16x16 (d=256)` `< 1e-8` convergence (`~35s`);
   - 3-seed `probe_seeds=[101, 202, 303]` (disjoint from `holdout_seeds`) on Suite 1 (multi-basis QKD / DMCVQKD), Suite 2 (REE PPT `d=64, 128, 256`), and Suite 3 (`MNIST`/`CIFAR-10` empirical covariance Right-MLE spectral-box), plus honest boundary sweep on Suite 4 (`Coupled QREP`) and `d=512` scaling;
   - Update `scope.json` honest scope concessions and submit to **Gate 1 independent audit**.
