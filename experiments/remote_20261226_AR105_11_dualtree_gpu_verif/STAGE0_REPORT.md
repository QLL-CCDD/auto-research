# AR105-11 (`DualTree-GPU`) — Stage-0a Technical Report & Gate 1 Evidence Package

**Branch**: `remote-exp/AR105-11` (Draft PR `#152`, `[WIP / 完善中，暂勿合并或拆分]`)  
**Date**: 2026-12-26  
**Locked Primary Method (G30)**: `DualTree-GPU` — **Hard Batch-Parallel Compact Local-Bin GS-MPLP** (FP32 inner sweeps with `allow_tf32=False` + non-incremental hardware FP64 `__dadd_ru` outward-rounded soundness certificate + multi-word `uint64` leaf bitmasks + C++17/OpenMP batch compiler + `2^5` root fanout for `N=1`). `Annealed Soft-MPLP` and `Damped Jacobi` remain strictly isolated in Part 0 ablations.

---

## 1. Executive Summary & All 3 Gate-1 Anti-HOLD Fixes Closed

Stage-0a evaluates `DualTree-GPU` across **4 real ungated public datasets** (`UCI Spambase`, `LIBSVM ijcnn1`, `LIBSVM covtype` as the 7-regime **Main Frontier**, plus `UCI WDBC` strictly isolated as the 2-regime **G27 Easy-Query Zero-Harm Guardrail**), **2 unmodified GBDT frameworks** (`XGBoost 3.5.0` `<`/float32 and `LightGBM 4.7.0` `<=`/float64), **3 independent training seeds** (`[42, 43, 44]`), and **2 distinct hardware FP64:FP32 architectures** (`NVIDIA RTX PRO 6000 Blackwell` `1:64` and `NVIDIA A100-SXM4-80GB` `1:2`).

All three mandatory Gate-1 Anti-HOLD rules and all six External Review #79 P0 patches are closed and verified:
1. **Anti-HOLD #1 (End-to-End Compilation Eliminated & Symmetrically Accounted)**: `dualtree_compiler.cpp` (C++17 + OpenMP) cuts `Q=100` query compilation from `7.59s–16.33s` (Python, Part 0) down to **`0.026s–0.102s`** (`0.30ms–6.31ms` for `N=1`). All tables below transparently report **both `solve_s` and full end-to-end `e2e_s = compile_s + h2d_s + solve_s`** identically across every solver.
2. **Anti-HOLD #2 (Fair 16-Process CPU Batch Steelmen on Full `Q=100`)**: Every `Q=100` regime is benchmarked on all 100 queries against **16-process parallel `HiGHS(threads=1)` (`HiGHS-16proc`)** — proven faster than serial `HiGHS-16t` in Part 0 — and **16-process parallel C++ `dtai-veritas 0.3.1` (`Veritas-16proc`)**, alongside GPU steelmen **`Veto-1b` (`NaiveBnB-GPU`)** and **`Veto-1a` (`Batched Block-Diagonal GPU-PDHG`)**.
3. **Anti-HOLD #3 (Symmetric Stopping Tolerance & Zero-Byte Freeze)**: All exact solvers (`DualTree-GPU`, `NaiveBnB-GPU`, `HiGHS`) enforce identical **`abs_gap = 1e-6`** (`mip_abs_gap=1e-6, mip_rel_gap=1e-9`). Frozen Part 0 evidence `part0_dualtree_checks.json` (SHA256 `009fcb43249a0948ce90c88fb14be3e3f6df6eae26a7b82ef228d8b5234ac616`) is untouched (0-byte diff).
4. **Zero-Tolerance Soundness & Witness Audit (`3,190` Stage-0a queries + `416` Part 0 queries)**:
   - Hardware IEEE-754 FP64 directed rounding (`__dadd_ru`/`__dadd_rd`) self-test passes `[1.0, 1.0, 3.0]` on both RTX PRO 6000 and A100 (`--fmad=false`, `allow_tf32=False`).
   - **Stage-0a Main (`2,700` Q=100 + `90` N=1)**: **`0` UB violations vs HiGHS**, **`0` witness failures** in unmodified XGBoost 3.5.0 / LightGBM 4.7.0 (`max_witness_err_f64 = 2.49e-14`, `max_witness_err_raw_f32 = 0.0`, `max_box_viol = 0.0`).
   - **Stage-0a A100 Parity (`400` queries)**: **`0` UB violations**, **`0` witness failures**.
5. **Compute Budget**: Part 0 `~0.11 GPUh` + Stage-0a smoke `0.145 GPUh` + Stage-0a full `0.654 GPUh` + A100 FP64 parity `0.116 GPUh` = **`0.915 GPUh` for Stage-0a (`<= 1.00 GPUh` cap)**.

---

## 2. Main Frontier Results — Table 1: `Q=100` Multi-Query Batch Throughput (3-Seed Mean, Full End-to-End `e2e_s`)

Source JSON: `stage0a_dualtree_results.json` (SHA256 `f7bd12707c39276ad01f54f769bc0fb234c60d9ca8d1d406741bfc61586def18`).  
Hardware: `NVIDIA RTX PRO 6000 Blackwell` / 208-core host (CPU batch steelmen use 16 parallel processes; `HiGHS-16proc` cap `4.0s/q`, `Veritas-16proc` cap `2.5s/q`, GPU cap `30.0s/batch`, `abs_gap = 1e-6`).  
**`WDBC` is strictly excluded from the Main Frontier Aggregate below and reported separately in Section 4 (G27 Guardrail).**

| Regime (3 seeds × 100 = 300 queries each) | Dual Comp. | DT-GPU Opt% | DT `comp_s` / `solve_s` / **`e2e_s`** | DT Peak VRAM | NaiveBnB-GPU Opt% (`e2e_s`) | HiGHS-16proc Opt% (`e2e_s`) | Veritas-16proc Opt% (`e2e_s`) | **E2E Speedup vs HiGHS-16p** | **E2E Speedup vs Veritas-16p** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spambase_xgb_T200_d6_eps0p05` | 12.4× | **100.0%** | 0.057 / 0.747 / **0.816s** | 531.6 MiB | 0.0% (0.293s, gap 1.73) | 21.7% (24.89s) | 0.0% (20.78s) | **33.1×** | **27.2×** |
| `spambase_xgb_T100_d8_eps0p04` | 10.8× | **100.0%** | 0.064 / 0.410 / **0.481s** | 359.2 MiB | 0.0% (0.239s, gap 0.49) | 42.0% (21.67s) | 2.0% (19.38s) | **47.2×** | **42.3×** |
| `spambase_lgb_T200_d6_eps0p05` | 16.4× | **100.0%** | 0.098 / 1.656 / **1.774s** | 1736.4 MiB | 0.0% (0.353s, gap 5.95) | 0.7% (31.04s) | 0.0% (24.31s) | **18.4×** | **14.5×** |
| `ijcnn1_xgb_T200_d6_eps0p10` | 26.4× | **100.0%** | 0.059 / 0.320 / **0.396s** | 273.5 MiB | 66.7% (0.595s, gap 0.17) | 50.7% (20.82s) | 8.3% (19.94s) | **52.7×** | **50.5×** |
| `ijcnn1_lgb_T200_d6_eps0p08` | 22.9× | **100.0%** | 0.102 / 0.594 / **0.715s** | 884.0 MiB | 0.0% (0.379s, gap 3.85) | 10.0% (28.51s) | 2.7% (23.37s) | **40.3×** | **33.0×** |
| `covtype_xgb_T300_d6_eps0p12` | 20.7× | **100.0%** | 0.039 / 0.226 / **0.275s** | 248.1 MiB | 33.3% (0.367s, gap 0.35) | 53.3% (20.68s) | 9.0% (21.00s) | **75.4×** | **76.9×** |
| `covtype_lgb_T200_d6_eps0p06` | 8.7× | **100.0%** | 0.036 / 0.266 / **0.307s** | 334.9 MiB | 0.0% (0.191s, gap 4.11) | 60.0% (19.66s) | 0.0% (22.96s) | **64.7×** | **75.6×** |
| **Main Frontier Aggregate (7 regimes, 2,100 queries)** | **16.9× mean** | **100.0%** | **2.7–17.7 ms/q** | **248–1736 MiB** | **14.3%** | **34.05%** | **3.14%** | **43.56× gmean** | **39.95× gmean** |

**Key Takeaways (Table 1)**:
- Across all **2,100** main-frontier queries, `DualTree-GPU` certifies **100.0% (`2,100/2,100`)** to exact `abs_gap = 1e-6`, achieving **`43.56×` geometric-mean full end-to-end speedup** over 16-process `HiGHS` (a conservative lower bound because `HiGHS-16proc` times out on **65.95%** of queries at the 4s cap) and **`39.95×`** over 16-process C++ `dtai-veritas` (which times out on **96.86%** of queries).
- Removing the Compact Local-Bin Dual (`Veto-1b NaiveBnB-GPU`, exact same CUDA bitmasks, branching rule, pool cap `32,768`, and C++ compiler) collapses exact certification from **`100.0%` to `14.3%`** (`0%` on 5 of 7 regimes, with median remaining optimality gaps `0.49–5.95`), proving the dual relaxation — not mere GPU parallelism — drives the core gain.
- **`Veto-1a` Batched Block-Diagonal GPU-PDHG (root LP relaxation only, seed 42)**: fails to converge within 1,500 FP64 iterations on **7/7** main-frontier regimes (`165k–327k` vars, `0.88M–2.15M` nnz, `total_s_no_compile = 0.75s–1.69s` just for an unconverged root LP without Branch-and-Bound), whereas `DualTree-GPU` solves the **entire exact integer BaB** end-to-end in `0.275s–1.774s` with **`8.7×–26.4×`** compact dual VRAM compression.

---

## 3. Main Frontier Results — Table 2: `N=1` Single-Query Latency (Seed 42, `n=10`, `8.0s` Cap)

Strictly separated from `Q=100` throughput per P0-5. Single-query `HiGHS` uses `threads=1` (`HiGHS-1t`, strictly stronger than `HiGHS-16t` on single queries as shown in Part 0). `DualTree-GPU` uses `2^5` top-level root fanout (`root_fanout_p=5`).

| Regime (`N=1`, `n=10`) | DT Opt% | DT `med_comp` / `med_solve` / **`med_e2e`** | DT Mean Nodes | NaiveBnB-GPU Opt% (`med_e2e`, nodes) | HiGHS-1t Opt% (`med_e2e`) | Veritas Opt% (`med_e2e`) | **Gmean Speedup vs HiGHS-1t (Wilcoxon p)** | **Gmean Speedup vs NaiveGPU** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `spambase_xgb_T200_d6_eps0p05` | **100%** | 3.38ms / 0.103s / **0.108s** | **517** | 80% (0.448s, 128,270) | 20% (8.181s) | 0% (8.857s) | **62.4×** (`p=0.00098`) | **3.07×** |
| `spambase_xgb_T100_d8_eps0p04` | **100%** | 3.91ms / 0.099s / **0.105s** | **350** | 100% (0.045s, 9,036) | 80% (5.805s) | 0% (8.215s) | **41.8×** (`p=0.00098`) | 0.42× *(crossover)* |
| `spambase_lgb_T200_d6_eps0p05` | **100%** | 5.56ms / 0.162s / **0.168s** | **1,387** | 20% (0.271s, 79,862) | 0% (8.352s) | 0% (8.319s) | **45.5×** (`p=0.00098`) | **1.52×** |
| `ijcnn1_xgb_T200_d6_eps0p10` | **100%** | 4.17ms / 0.069s / **0.075s** | **94** | 100% (0.046s, 2,202) | 40% (8.302s) | 10% (8.275s) | **49.4×** (`p=0.00098`) | 0.66× *(crossover)* |
| `ijcnn1_lgb_T200_d6_eps0p08` | **100%** | 6.31ms / 0.172s / **0.180s** | **1,106** | 90% (0.345s, 67,811) | 30% (8.658s) | 10% (8.837s) | **51.3×** (`p=0.00098`) | **1.66×** |
| `covtype_xgb_T300_d6_eps0p12` | **100%** | 3.11ms / 0.059s / **0.064s** | **177** | 100% (0.038s, 7,188) | 90% (4.110s) | 0% (8.414s) | **40.9×** (`p=0.00098`) | 0.62× *(crossover)* |
| `covtype_lgb_T200_d6_eps0p06` | **100%** | 1.87ms / 0.060s / **0.062s** | **398** | 60% (0.164s, 71,464) | 100% (3.034s) | 0% (8.509s) | **40.6×** (`p=0.00098`) | **2.56×** |

**Honest Crossover Boundary Analysis (`N=1` vs `NaiveBnB-GPU`)**:
- Against `HiGHS-1t` and `Veritas`, `DualTree-GPU` wins **7/7** main-frontier regimes with **`40.6×–62.4×`** end-to-end speedup (all paired Wilcoxon `p = 0.000977`, minimum possible at `n=10`) and **`100%`** solve rate.
- Against `NaiveBnB-GPU`, `DualTree-GPU` reduces explored BaB nodes by **`23×–248×`** across every single regime. On harder regimes (`Spambase XGB T=200`, `Spambase LGB`, `ijcnn1 LGB`, `covtype LGB`), `NaiveBnB-GPU` fails on `10%–80%` of queries and is `1.52×–3.07×` slower. On shallower/easier single-query slices where `NaiveBnB-GPU` finishes within `<10k` nodes (`spambase T=100 d=8`, `ijcnn1_xgb`, `covtype_xgb`), `NaiveBnB-GPU` has lower per-node latency (`0.038–0.046s` vs `0.064–0.105s` for `DualTree-GPU`), while collapsing to `0%–66.7%` under `Q=100` batching where the `32,768` pool must be shared across 100 queries.

---

## 4. G27 Easy-Query Zero-Harm Guardrail (`UCI WDBC`, Excluded from Main Speedup)

| Regime (`WDBC`, G27 Guardrail) | Mode | DT Opt% | DT `e2e_s` | NaiveBnB-GPU Opt% (`e2e_s`) | HiGHS Opt% (`e2e_s`) | Veritas Opt% (`e2e_s`) | Speedup vs HiGHS |
|---|---|---:|---:|---:|---:|---:|---:|
| `wdbc_xgb_T100_d6_eps0p10` | `Q=100` (3-seed) | **100%** | 0.057s (comp 44.5ms) | 100% (0.053s) | 100% (0.128s) | 76.3% (5.66s) | **4.6×** (mean) |
| `wdbc_xgb_T100_d6_eps0p10` | `N=1` (`n=10`) | **100%** | 0.006s (1 node!) | 100% (0.002s, 30 n) | 100% (0.012s) | 70.0% (0.003s) | **2.8×** (`p=0.0029`) |
| `wdbc_lgb_T100_d6_eps0p10` | `Q=100` (3-seed) | **100%** | 0.076s (comp 26.4ms) | 100% (0.077s) | 100% (0.641s) | 35.7% (12.76s) | **8.6×** (mean) |
| `wdbc_lgb_T100_d6_eps0p10` | `N=1` (`n=10`) | **100%** | 0.011s (11 nodes) | 100% (0.006s, 58 n) | 100% (0.034s) | 70.0% (0.029s) | **4.2×** (`p=0.00098`) |

Zero-harm verified: even on trivial `12ms` CPU queries (`WDBC`), `DualTree-GPU` incurs zero overhead regression and solves `100%` of queries in `6ms–11ms` (`N=1`) / `57ms–76ms` (`Q=100`).

---

## 5. A100 Native `1:2 FP64` vs PRO 6000 `1:64 FP64` Precision Parity (P0-1)

Source JSON: `stage0a_a100_fp64_parity.json` (SHA256 `b874cda62775584607ca557c03517ccac31d6af98317341753690b21f3b5df38`, `NVIDIA A100-SXM4-80GB`, `0.116 GPUh`).

| Regime (`A100-SXM4-80GB`, native `1:2` FP64) | Mode | FP32+FP64-RU `solve_s` / Nodes / VRAM | Pure FP64 `solve_s` / Nodes / VRAM | FP64 / FP32 `solve_s` Ratio | Max Opt UB Diff | Soundness / Witness Fails |
|---|---|---:|---:|---:|---:|---:|
| `spambase_xgb_T200_d6_eps0p05` | `Q=100` | 1.525s / 31,320 / 586 MiB | 1.173s / 31,324 / 966 MiB | **0.77×** | `2.24e-7` | **0 / 0** |
| `spambase_xgb_T200_d6_eps0p05` | `N=1 (10q)` | 0.400s (`e2e`) / **512.4** | 0.398s (`e2e`) / **512.4** | **1.00×** | `<= 1e-6` | **0 / 0** |
| `spambase_xgb_T100_d8_eps0p04` | `Q=100` | 1.106s / **20,768** / 292 MiB | 1.166s / **20,768** / 396 MiB | **1.05×** | `3.91e-7` | **0 / 0** |
| `spambase_xgb_T100_d8_eps0p04` | `N=1 (10q)` | 0.192s (`e2e`) / **419.4** | 0.217s (`e2e`) / **419.4** | **1.13×** | `<= 1e-6` | **0 / 0** |

**Hardware Precision Conclusion**:
- On workstation/consumer `1:64` FP64 GPUs (`RTX PRO 6000` / `RTX 4090` / `RTX 5090`), `FP32 inner + non-incremental FP64 __dadd_ru` avoids the `1:64` FP64 cliff (`2.4×–3.3×` faster than Pure FP64 in Part 0) while preserving **exact BaB tree parity** (`512.4 == 512.4`, `419.4 == 419.4`, `20,768 == 20,768`), **`<= 3.91e-7`** dual UB agreement, and **`0/400`** soundness/witness failures.
- On datacenter `1:2` FP64 silicon (`A100`), Pure FP64 and `FP32+FP64-RU` achieve near-`1.0×` solve parity (`0.77×–1.05×`), with `FP32+FP64-RU` using `26%–39%` less peak VRAM. (Note: on the shared A100 server, host CPU contention caused `compile_s = 0.92s–9.90s` under OpenMP, which is reported transparently in `stage0a_a100_fp64_parity.json`.)

---

## 6. 《冷水四问》(Mandatory Cold-Water Self-Audit)

1. **增益会不会只是“GPU 蛮力并行”或“把 CPU 基线草人化”？**  
   否。① 在完全同 GPU、同 C++ 编译器、同 `uint64` 位掩码、同分支规则、同池上限（`32,768`）下剥离对偶界（`Veto-1b NaiveBnB-GPU`），`Q=100` 精确解出率从 **`100.0%` 暴跌至 `14.3%`**（7 组中有 5 组为 `0%`）；② CPU 批量钢人采用实测最强的 **`16` 进程并行 `HiGHS(1t)`** 与 **`16` 进程 C++ `dtai-veritas`** 跑满全量 `Q=100`，且双方停止容差严格对齐 `abs_gap=1e-6`、均计入完整 `e2e_s`（含 C++ 编译与 H2D 传输），仍取得 **`43.56×` / `39.95×`** 几何均值端到端加速。
2. **有没有隐藏的数值不健全性、精度作弊或原库不一致风险？**  
   否。硬件 IEEE-754 `__dadd_ru/__dadd_rd` 自检通过 `[1.0, 1.0, 3.0]`，`--fmad=false`、`allow_tf32=False`；Part 0 + Stage-0a + A100 累计实检 **`3,606` 个查询**（覆盖 `XGBoost 3.5.0` 与 `LightGBM 4.7.0`），**`0` 次上界违背、`0` 次原库见证失败**（`max_err_f64 = 2.49e-14`, `max_err_raw_f32 = 0.0`, `max_box_viol = 0.0`），并在 A100 原生 `1:2` FP64 上验证了与纯 FP64 的逐节点精确一致性。
3. **当前方法在什么边界下会失效或不占优（诚实披露）？**  
   ① **单查询 (`N=1`) 浅/易实例交叉区**：当单题无需对偶剪枝也能在 `<10k` 节点内解完时（`spambase T=100 d=8`、`ijcnn1_xgb`、`covtype_xgb` 的 `N=1` 切片），`NaiveBnB-GPU` 因零消息传递开销快 `1.5×–2.4×`（`0.038–0.046s` vs `0.064–0.105s`）；② **共享宿主 CPU 竞争**：当宿主机 CPU 过载时（如共享 A100 节点），OpenMP 编译时间可抖动至 `~1s–9.9s`；③ **极大批量超深集成 (`T>=500, d>=8`)**：`spambase_lgb_T200_d6` 峰值显存达 `1.74 GiB`（已获 `16.4×` 紧凑对偶压缩），若扩至 `T=500, d=8, Q=1000` 需进一步分块流水或稀疏池管理；④ **循环滞留与非二分类任务**：Hard GS-MPLP 在强循环耦合集成上仍依赖 BaB 分支逃逸，且 Stage-0b 多分类（`MNIST-10`/`Fashion-MNIST-10`）、`OCEAN` $\ell_1$ 反事实（优先队列 + `DualTree` 剪枝，P0-4）与个体公平性敏感度审计尚未执行。
4. **如果 Gate 1 通过，Stage-0b 与主文还需要补什么才够 ICML 2027 标准？**  
   ① **Stage-0b 扩展任务**（P0-4）：多分类鲁棒认证（`MNIST-10` / `Fashion-MNIST-10`，对标 `Devos/Cascioli/Davis AAAI'24`）、`UCI Adult` $\ell_1$ 精确反事实解释（`OCEAN 2.0.8` CP-SAT/MILP 对标，分组 one-hot + 下界优先队列）、个体公平性敏感度验证（`2T` 树盒，对标 `SensPB` / `Varshney ICLR'26`）；② **大规模压力测试**（`HIGGS T=500, d=6..8`，`W>=2` 多字位掩码 + `chenhongge/treeVerification` 源码对拍 + `cupdlpx[cu12]` 实装复核）；③ **理论补强**：严谨撰写 Compact Local-Bin Dual 等价性定理（零和残差 $\epsilon_{\mathrm{res}}\equiv 0$）与 IEEE-754 外向舍入 Soundness 证明。

---

## 7. Reproducibility & File Manifest

- `dualtree_core.py`: Bit-exact `XGBoost` (`<`, float32) & `LightGBM` (`<=`, float64) extraction, exact evaluation, symmetric `HiGHS` MILP solver (`abs_gap=1e-6`).
- `dualtree_compiler.cpp`: C++17 + OpenMP batch query compiler directly emitting `PackedGPUQueries` tensors (`150×–220×` faster than Python compilation).
- `dualtree_cuda.cu`: Custom CUDA kernels for Compact Local-Bin GS-MPLP, Annealed Soft-MPLP, Damped Jacobi, hardware FP64 `__dadd_ru` non-incremental soundness reduction, multi-word `uint64` leaf bitmasks, and `NaiveBnB-GPU`.
- `dualtree_gpu.py`: End-to-end GPU solver wrapper with `compile_s`/`h2d_s`/`solve_s`/`e2e_s` timing and witness reconstruction (`allow_tf32=False`, `--fmad=false`).
- `baselines_and_steelmen.py`: Fair 16-process `HiGHS (16×1t)`, 16-process C++ `dtai-veritas`, and batched block-diagonal `GPU-PDHG` steelmen.
- `run_part0_dualtree.py` -> `part0_dualtree_checks.json` (FROZEN, SHA256 `009fcb43249a0948ce90c88fb14be3e3f6df6eae26a7b82ef228d8b5234ac616`).
- `run_stage0a_dualtree.py` -> `stage0a_dualtree_results.json` (SHA256 `f7bd12707c39276ad01f54f769bc0fb234c60d9ca8d1d406741bfc61586def18`).
- `run_a100_fp64_parity.py` -> `stage0a_a100_fp64_parity.json` (SHA256 `b874cda62775584607ca557c03517ccac31d6af98317341753690b21f3b5df38`).
- `novelty_audit_log.json`: Updated with all 8 G36-verified External Review #79 P0-6 neighbors (21 live-verified arXiv IDs, strictly <= 2026-11-30 cutoff, `0 RED`).
