# AR107-07 (`CertMed`) — Stage-0a Empirical Falsification & `STOP` Proposal

- **Branch**: `remote-exp/AR107-07`
- **Hardware**: NVIDIA A100-SXM4-80GB (`czh-a100-tun`, `a100-gpu2` & `a100-gpu3` via `a2r` per-GPU queue `launch`, `allow_tf32=False` by default, native FP64 DMMA final certification)
- **Total GPU Spend**: `~0.45 GPUh` (`<= 1.0 GPUh` Stage-0a budget)
- **Proposal to Coordinator**: **`HARD STOP` at Stage-0a** (do NOT advance to Stage-0b; do NOT ship a thin wrapper around classical column generation + 10-line tiled cuBLAS + Adam).

---

## 1. Summary of All Five Stage-0a & External Review #39 Gates

| Gate / Steelman | Evidence File | Key Quantitative Measurement | Verdict |
|---|---|---|---|
| **Part 1: Exact `<1e-5` LP Match vs `HiGHS` (4/4 formulations)** | `results/stage0a_part1_highs_v1.log.txt` (`certmed_core.py:478-589`, `run_stage0a_microscope.py:88-246`) | 6/6 real `MNIST`/`FMNIST` instances (`l2`, `l2sq`, `cosine`, `z-outlier`, `UFL`): `rel_err = 3.07e-13 .. 6.81e-6`, **6/6 `sound=True`** (`g_cert_fp64 <= OPT_LP_HiGHS`); `n=200k d=128` HBM `310 MB`, single FP64 cert `7.51s`. | **PASS** |
| **Veto-1b: Deterministic $m$-Ball-Cover (`MNIST 10k/15k, k=100`)** | `results/stage0a_microscope_part23_v3.json` (`baselines_stage0a.py:394-525`) | Even at `m=4000` (27%–40% of $n$), sound gap is **`112.8%–130.4%`** (optimistic client-only upper envelope `54.1%–62.3%`, `sum_r/UB = 41.5%–48.8%`). | **PASS** (Ball-Cover defeated) |
| **P0-1a System Steelman: Triton SRAM vs 10-Line Tiled cuBLAS (`torch.mm` + epilogue)** | `results/stage0a_p0_steelmen_v4.json` (`run_stage0a_p0_steelmen.py:85-232`) | Strict FP32 (`allow_tf32=False`), $n=50\text{k}$: `d=16`: `2.91×`; `d=32`: `3.96×`; **`d=128`: `1.20×`** (`n=100k`: **`0.94×`**, `389.5ms` vs `365.6ms`); **`d=300`: `0.45×`** (`300.0ms` vs `134.0ms`); **`d=768`: `0.40×`** (`575.0ms` vs `230.8ms`). TF32: `d=128`: `4.92×–5.82×` (`rel_err=1.65e-4..3.10e-4`), `d=300`: `0.75×`, `d=768`: `1.65×`. | **FALSIFIED** (`<1.8×` at $d \ge 128$ strict FP32; cuBLAS wins `2.2×–2.5×` at $d \ge 300$) |
| **P0-1b Algorithm Steelman: Identical Stabilized AS Outer Loop (`AS+DM-LBFGS` vs `AS+Adam/Polyak/Volume`)** | `results/stage0a_p0_steelmen_v4.json` (`run_stage0a_p0_steelmen.py:299-650`) | **To `<1.0%` $\text{OPT}_{\text{LP}}$**: `AS+Adam/Polyak` beats `AS+DM-LBFGS` by **`3.0×–6.7×` on 5/5 regimes** (`MNIST k=100`: `0.90s` vs `3.63s`; `k=500`: `1.29s` vs `4.98s`; `k=1000`: `0.83s` vs `5.54s`; `Sphere d=768`: `0.59s` vs `1.81s`; `FMNIST UFL`: `0.56s` vs `2.70s`). **To `<0.1%` $\text{OPT}_{\text{LP}}$**: `AS+Adam` still beats `AS+DM-LBFGS` by **`2.4×` on `k=1000`** (`3.70s` vs `8.79s`) and **`3.2×` on `UFL`** (`0.98s` vs `3.13s`); on `Sphere d=768`, DM-LBFGS is only `1.36×` faster (`2.57s` vs `3.49s`). | **FALSIFIED** (fails `>=2×` vs `AS+Adam/Polyak` across all regimes at `<1%`, and loses on `k=1000` & `UFL` at `<0.1%`) |
| **Moat Probe A: Exact Sub-Quadratic $o(n^2 d)$ Triangle-Inequality Block-Pruned FP64 Sweep** | `results/moat_probe_v1.json` (`run_stage0a_p0_steelmen.py:660-780`) | `mnist_50k_d128_k100`, `mnist_50k_d784_k100`, `mnist_50k_d128_k500`, `sphere_20k_d768_k100`: **`0.0%` pairs pruned** across 4/4 high-$d$ datasets (`0.03×–0.13×` vs full FP64 DGEMM) due to concentration of measure. | **FALSIFIED** (zero pruning in high-$d$) |

---

## 2. Detailed First-Hand Quantitative Evidence

### 2.1 Part 1 — Exact HiGHS Verification (`results/stage0a_part1_highs_v1.log.txt`)
All 6 canonical formulations pass `<1e-5` relative error with strict zero lower-bound violation (`g_cert_fp64 <= OPT_LP_HiGHS`):
- `mnist_n300_l2_kmedian_k10`: HiGHS `2189.378029` (`14.97s`) | CertMed-FP64 `rel_err = 3.07e-13`, TritonF32+FP64Cert `3.00e-13`, `sound=True`
- `mnist_n500_l2_kmedian_k20`: HiGHS `3347.470194` (`150.06s`) | CertMed-FP64 `rel_err = 2.85e-06`, TritonF32+FP64Cert `1.73e-05`, `sound=True`
- `mnist_n500_l2sq_kmedoids_k20`: HiGHS `24430.448296` (`137.19s`) | CertMed-FP64 `rel_err = 6.81e-06`, TritonF32+FP64Cert `8.94e-06`, `sound=True`
- `mnist_n500_cosine_kmedoids_k20`: HiGHS `135.568434` (`84.40s`) | CertMed-FP64 `rel_err = 1.41e-06`, TritonF32+FP64Cert `3.76e-06`, `sound=True`
- `mnist_n500_l2_zoutlier_k20_z25`: HiGHS `3102.621836` (`98.13s`) | CertMed-FP64 `rel_err = 8.85e-07`, TritonF32+FP64Cert `1.76e-05`, `sound=True`
- `fmnist_n500_l2_ufl_hetero`: HiGHS `3968.511860` (`15.40s`) | CertMed-FP64 `rel_err = 5.39e-13`, TritonF32+FP64Cert `1.03e-07`, `sound=True`

### 2.2 P0-1a — Roofline Duel (`results/stage0a_p0_steelmen_v4.json`, same `a100-gpu2`)
| $(n, d)$ | Triton FP32 | Best 10-line cuBLAS FP32 | FP32 Ratio | Triton TF32 | cuBLAS TF32 | TF32 Ratio | PyKeOps FP32 | TF32 Rel Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(50k, 16)` | `33.3 ms` | `97.0 ms` | `2.91×` | `23.1 ms` | `94.0 ms` | `4.08×` | `61.2 ms` | `2.66e-4` |
| `(50k, 32)` | `33.3 ms` | `131.8 ms` | `3.96×` | `9.5 ms` | `127.6 ms` | `13.47×` | `98.3 ms` | `1.96e-4` |
| `(50k, 128)` | `104.3 ms` | `125.4 ms` | **`1.20×`** | `25.2 ms` | `123.7 ms` | `4.92×` | `300.0 ms` | `3.10e-4` |
| `(50k, 300)` | `300.0 ms` | **`134.0 ms`** | **`0.45×`** | `101.6 ms` | **`75.9 ms`** | **`0.75×`** | `1900.0 ms` | `5.32e-4` |
| `(50k, 768)` | `575.0 ms` | **`230.8 ms`** | **`0.40×`** | `75.5 ms` | `124.3 ms` | `1.65×` | `>560s` spill | `1.67e-3` |
| `(100k, 128)` | `389.5 ms` | **`365.6 ms`** | **`0.94×`** | `68.0 ms` | `395.6 ms` | `5.82×` | `1041.6 ms` | `1.65e-4` |

### 2.3 P0-1b — Identical Stabilized Active-Set Outer Loop (`results/stage0a_p0_steelmen_v4.json`, same `a100-gpu2`)
Measured by exact time to reach `<1.0%` and `<0.1%` of `ref_best_lp_fp64` ($\text{OPT}_{\text{LP}}$):
| Regime | `AS+DM-LBFGS` (`t@1%` / `t@0.1%` / final err) | Best `AS+Adam` (`t@1%` / `t@0.1%` / final err) | `AS+Polyak` (`t@1%` / `t@0.1%` / final err) | `AS+Volume` (`t@1%` / `t@0.1%` / final err) |
|---|---|---|---|---|
| `MNIST 15k d=128 k=100` | `3.63s` / **`5.34s`** / `0.000%` | **`0.90s`** / `FAIL` / `0.203%` | `FAIL` / `FAIL` / `1.170%` | `FAIL` / `FAIL` / `2.393%` |
| `MNIST 15k d=128 k=500` | `4.98s` / **`7.95s`** / `0.000%` | **`1.29s`** / `FAIL` / `0.138%` | `1.35s` / `FAIL` / `0.252%` | `FAIL` / `FAIL` / `1.771%` |
| `MNIST 15k d=128 k=1000` | `5.54s` / `8.79s` / `0.000%` | **`0.83s`** / **`3.70s`** / `0.012%` | `1.74s` / `FAIL` / `0.179%` | `7.51s` / `FAIL` / `0.698%` |
| `Sphere 10k d=768 k=100` | `1.81s` / **`2.57s`** / `0.000%` | `0.61s` / `4.10s` / `0.081%` | `0.62s` / `3.60s` / `0.094%` | **`0.59s`** / `3.49s` / `0.099%` |
| `FMNIST 10k d=128 UFL` | `2.70s` / `3.13s` / `0.000%` | `0.62s` / **`0.98s`** / `0.007%` | **`0.56s`** / `FAIL` / `0.123%` | `1.70s` / `FAIL` / `0.446%` |

*(Note: On `FMNIST 10k d=128 UFL`, CPU-NumPy Erlenkotter Dual-Ascent scored `lp_err = 3.531%` in `37.81s`. In `stage0a_microscope_part23_v3.json`, `Tiled Unsmoothed Polyak` and `Lei-2025` also beat `CertMed L-BFGS` in wall-clock to `<0.3%` LP error at $n=10\text{k}\text{--}15\text{k}$.)*

---

## 3. Why `HARD STOP` (Not Pivot) Is the Honest Scientific Decision
1. **System pillar collapsed**: At $d \ge 128$ strict FP32/FP64, 10 lines of tiled cuBLAS `torch.mm` + epilogue matches or outperforms Triton SRAM by `2.2×–2.5×`.
2. **Algorithm pillar collapsed**: Once P0-2 active-set stabilization (NN seeds + Top-$2k$ cap + lazy pruning) is held fixed, unsmoothed **`AS + Adam`** reaches `<1.0%` of $\text{OPT}_{\text{LP}}$ **`3.0×–6.7×` faster** than `AS + Double-Moreau L-BFGS` on all 5/5 regimes, and even reaches `<0.1%` **`2.4×–3.2×` faster** on `k=1000` and `UFL`. Double-Moreau only helps polish the last `0.1% → 0.000%` tail on `k=100/500`, which is completely drowned out by the `~0.5%–5%` primal-IP gap.
3. **Sub-quadratic backup moat collapsed**: Exact triangle-inequality ball-pair pruning skips `0.0%` of pairs across 4/4 high-$d$ datasets due to concentration of measure.
4. **Conclusion**: What actually works for large-scale GPU $k$-median/UFL certification is simply **10-line Tiled cuBLAS + Classical Stabilized Active-Set Column Generation + Adam + Native FP64 DGEMM Verification** — useful engineering, but zero ICML 2027 Main Track methodological depth. Recommend immediate **`STOP`** at Stage-0a (`~0.45 GPUh` spent, `13.55 GPUh` saved).
