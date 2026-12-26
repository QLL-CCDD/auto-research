# PAUSE_SNAPSHOT — AR103-11 (`pLap-GPU`, Phase 0 K1–K5)

- **Pause UTC**: `2026-12-26T07:40Z` (per Lei Qian's 07:37 UTC global Auto-Research pause & archive instruction).
- **Branch / PR**: `remote-exp/AR103-11` (Draft PR `#164`, `[WIP / 完善中，暂勿合并或拆分]`, base `d3ec1e60fab7be0cb7a3fa936e8a79ac2dffde43`).
- **Trained Weights / HF Checkpoints**: None (numerical convex optimization / CUDA multigrid solver; no neural network weights trained).
- **GPU Budget Used**: `< 0.005 GPUh` (~15 s partial K1 probe on `autodl-pro6000-1`, zero Stage-0a runs started).

## 1. Archived Code Artifacts (All Ready for Instant Resume)
All Phase 0 K1–K5 CUDA/C++ kernels, solvers, baselines, and benchmark drivers are committed under `src/` (no binaries, no `>5 MiB` data files):
- `src/plap_cuda_ext.cu`: Zero-atomic hub-safe Level-0 CSR-`(row_ptr, col_idx, edge_id)` SpMV & `ipow_d`; Lemma 1 1-bit strict radius-1 Dominated-Star + Stage B1 1-bit radius-1 heavy-edge star + Stage B2 mutual pairwise cleanup; Theorem 1 CUB radix-sort/RLE zero-fill-in SDDM hierarchy + `<2ms` topology-frozen refresh; FP32 (`allow_tf32=False` scalar IEEE-754) / FP64 HEC-KCycle & V-Cycle; FP64 truncated FPCG with CUDA Event outer-tax profiling; K5 STREAM & SpMV benchmarks.
- `src/plap_mwst.cpp`: Theorem 3 $O(|V|)$ FP64 Maximum-Weight Spanning-Forest (MWST) residual flux projection and exact Fenchel-Rockafellar global duality gap certificate (Regime 1 Graph $p$-Laplacian & Regime 2 $\ell_q$-Network Flow).
- `src/plap_datasets.py`: Real graph loaders (`USpowerGrid` 4,941v/6,594e; `MNIST-10NN` 70,000v/521,708e; `com-Youtube` 1,134,890v/2,987,624e).
- `src/plap_solver.py`: Regime 1 unified $p$-continuation chord-Newton + Regime 2 precision-safe dual-flux-tracked Newton/IRLS ($p=1.1$, $q=5/11$) + GPU ablations (`pLap-GPU-FP64`, `Veto-1A/1E/1F/1G`).
- `src/plap_baselines.py`: Exact `Clarabel` PowerCone reference, `SciPy` direct sparse LU, pre-warmed multi-core CPU `PyAMG` exact reference (Iron Law #1), and `Veto-1B` constant-$\rho$ GPU ADMM.
- `src/phase0_plap_checks.py` & `src/run_phase0_pro6000.sh`: Full K1–K5 end-to-end driver writing atomic UTF-8 JSON to `results/phase0_plap_checks.json`.

## 2. Pre-Pause Diagnostic Findings (Partial Probe — Not Final K1–K5 JSON)
During the brief initial compile + smoke run on `autodl-pro6000-1` (RTX PRO 6000 Blackwell `sm_120`, 96 GB VRAM, theoretical peak BW `1597.6 GB/s`, empirical STREAM copy `1144.7 GB/s`, L2 `128 MB`), both `libplap_cuda.so` and `libplap_mwst.so` compiled cleanly on first attempt, and a partial pre-fix K1 readout was observed before the run was stopped:
- `USpowerGrid` (base): `levels=6, rho_1=0.4630, rad_viol=0, mem_ratio=1.645x, setup=13.32ms`.
- `USpowerGrid` (`kappa=1e10`): `levels=5, rho_1=0.4555, rad_viol=0, mem_ratio=1.534x, setup=8.38ms`.
- `MNIST-10NN` (base, pre-Stage-B1): `levels=17, rho_1=0.5487, rad_viol=0, mem_ratio=2.302x` (single-pass pairwise only).
- `MNIST-10NN` (`kappa=1e10`, pre-fix): `levels=11, rho_1=0.5106, rad_viol=0, mem_ratio=2.424x, setup=3126.51ms` (host dense Cholesky triggered on coarsest level `n > 384`).

**Already patched in committed `src/plap_cuda_ext.cu` (awaiting re-compile & full K1–K5 run on resume)**:
1. Added Stage B1 (1-bit strict radius-1 heavy-edge star on unassigned vertices) + unassigned `max_c` recomputation in Stage B2 to bring `MNIST-10NN` level count and `mem_ratio_vs_l0` below `1.8x` while preserving `rad_viol=0`.
2. Added `nc > 384` GPU Jacobi-CG coarsest fallback so `factor_coarsest_level` never runs $O(n^3)$ host Cholesky on an uncoarsened residual.
3. Noted `a2r.pipelines.task_factory launch` on `autodl-pro6000-1` needs a lightweight `a2r_overlay` stub for `a2r.benchmark.contact_rl.factory.admission.report.physx_log` (same pattern as sibling experiments) when invoked outside a full Isaac checkout.

## 3. Clean Resume Checklist
1. Re-provision `/root/qll/ar-exp/AR103-11` on an available GPU node via `a2r` per-GPU queue (`--job_class other`), create `venv` (`pyamg`, `clarabel`, `scikit-learn`), fetch `USpowerGrid` + `com-Youtube` (MNIST already cached at `/root/autodl-tmp/ar105_data/MNIST`).
2. Compile `libplap_mwst.so` & `libplap_cuda.so` and run `src/run_phase0_pro6000.sh` (`<= 0.08 GPUh`).
3. Pull `results/phase0_plap_checks.json`, run `audit_preflight.py --strict --stage probe` on `g2`, push to `remote-exp/AR103-11`, and submit Phase 0 K1–K5 proposal to the leader before any Stage-0a run.
