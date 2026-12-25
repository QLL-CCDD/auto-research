# AR101-07 (`SG-TRL`) Stage-0a Probe & Honest STOP Report

- **Branch**: `remote-exp/AR101-07` · **Hardware**: `autodl-czh-2` (RTX 5090 32GB, strict `torch.float32`, `allow_tf32=False`, `a2r` per-GPU queue)
- **Disjoint Seeds**: `probe_seeds=[101, 202]` (`holdout_seeds=[1001..1005]` untouched)
- **Verdict**: **STOP AT STAGE-0a (Pre-Registered Falsifier Triggered; Stage-0b 12–16 GPUh Saved)**

## 1. What Passed (Engineering, 4/4 Assertions, Real 3M/5M OGBench Discovery, Wall-Clock)
1. **4/4 Pre-GPU Hard Unit Assertions (`results/pre_gpu_assertions_full.json`)**:
   - Assertion 1 (Entity & Exclusion Discovery): 4-cube `ARI=1.000`, `6/6` exclusion pairs (learned `r=0.52–0.56` vs true `0.56`); 4x5 Lights-Out `ARI=1.000` (vs asymmetric `C_ij` `0.421`), `0` false exclusions, exact `{3,4,5}` crosses.
   - Assertion 2 (`F_2` Coset Preservation): `4x4 (nullity=4)` `SG-TRL` `0.000%` coset violation across 9,987 queries vs `Naive Coord-Splice` `100.0%` violation.
   - Assertion 3 (5-Checkpoint Collision Gate): `100.0%` endpoint & midpoint rejection, `100.0%` valid retention.
   - Assertion 4 (Exact Tabular Convergence): `0` overestimation (`2.22e-16`), converges in `3 <= 6` iterations.
2. **Real 3M/5M OGBench `.npz` Unsupervised Physical Audit (`results/pre_gpu_assertions_full.json`)**:
   - `cube-triple-play-v0` (3M): `19/19` exact `I_agent`, `I_agent_ee=[12,13,14]`, `ARI=1.000` (`3/3` cubes), `3/3` exclusion pairs (`r=3.68 cm`), exact gravity axis `z_dim=[21,30,39], z_table=0.200`, single-end median error **`0.724–0.822 cm`** (vs `9.59 cm` for old 6D joint retrieval), `86.6%` valid bridges.
   - `puzzle-4x5-play-v0` (3M) & `puzzle-4x6-play-v0` (5M): `19/19` exact `I_agent`, `40/40` & `48/48` split clusters (`ARI=1.000` vs asymmetric `0.000`), `0` false exclusions, `100.0%` valid bridges, **`0.000` median & P90 match error**.
3. **RTX 5090 Strict-FP32 Wall-Clock (`results/stage0a_v6_merged_2seed.json`)**:
   - Zero-loop, zero-sync flat single-GEMM `SG-TRL` runs at **`1.051–1.071× GTRL H=512`** (cube) and **`1.079–1.094× GTRL H=512`** (puzzle), passing both `<= 1.25×` hard gate and `<= 1.15×` stretch target.

## 2. Why Stage-0a Falsified `SG-TRL` (2-Seed `probe_seeds=[101, 202]`, `results/stage0a_v6_merged_2seed.json`)

After resolving all G20 implementation issues (`v4` `torch.maximum(td1, b_graft)` drowning archived in `stage0a_crucible_v4_archive.json`, `v5` deterministic `d_mat.min` tie-breaking fixed with `1e-4` uniform jitter + cold-start Theorem 2 bias `-3.0` + separated `L_td + L_tr` + exact `k`-step realized-bridge backup + `O(log T)` halving):

| Regime (2-Seed Mean SR%) | `TRL` | `GTRL` | `CoDA-1Step + GTRL` (P0-4) | `GTRL + FactRel` (P0-4) | `Naive Splice` | `SG-TRL (NoGate)` | **`SG-TRL (Ours)`** | **Delta vs Best** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Lights-Out 4x4 (nullity=4)`** | 36.0% | 35.0% | **69.0%** | 46.0% | 20.0% (`ooc=0.858`) | 67.0% | **67.0%** (`ooc=0.200`) | **-2.0 pp** (gate `>= +20 pp`) |
| **`Lights-Out 4x5 (2^20)`** | 36.0% | 32.0% | 42.0% | **55.0%** | 33.0% | 35.0% | **35.0%** | **-20.0 pp** (gate `>= +20 pp`) |
| **`Swap Arena M=6`** | 73.75% | 77.5% | **81.25%** | 70.0% | 31.25% (`coll=97.5%`) | 51.25% | **65.0%** (`coll=1.25%`) | **-16.25 pp** (gate `>= +20 pp`) |
| **`Swap Arena M=4`** | **92.5%** | 85.0% | 87.5% | 85.0% | 23.75% (`coll=73.8%`) | 65.0% | **70.0%** (`coll=0.0%`) | **-22.5 pp** (gate `>= +20 pp`) |

### Structural Mechanisms Behind the Falsification
1. **Single-Endpoint Grafting Loses `O(log T)` Halving on `4x5 (2^20)`**: Dropping 8D `joint` retrieval (forced by its `9.59–13.44 cm` real-OGBench error & `12.9%` `4x4` coset violation) leaves single-endpoint `fwd/bwd` grafting advancing only 1 press per hop while sampling 4/5 off-optimal crosses touching `e*`. Meanwhile, simpler `GTRL + Factored Relabeling` (`55.0%`) directly supervises multi-entity intermediate goals and beats `SG-TRL` by `+20.0 pp`.
2. **Trivial `CoDA-1Step + GTRL` Subsumes `SG-TRL` on `4x4` and Multi-Cube Swaps**: Pairing 5-line `CoDA-1Step` with `GTRL`'s `O(log T)` transitive backbone already reaches `69.0%` on `4x4` (`+2.0 pp` over `SG-TRL`), `81.25%` on `M=6` (`+16.25 pp`), and `87.5%` on `M=4` (`+17.5 pp`).
3. **Continuous Alignment Residuals Hurt `SG-TRL` on `M=4, 6`**: Even with a working collision gate (which cleanly beats `NoGate` by `+13.75 pp` on `M=6` and `+5.0 pp` on `M=4`), grafting imperfectly aligned continuous segments introduces transition-distribution mismatch that drops `SG-TRL` (`65.0% / 70.0%`) below plain `GTRL` (`77.5% / 85.0%`) and `TRL` (`73.75% / 92.5%`).

## 3. Research Lead for Direction Pool
- **`CoDA-1Step + GTRL` & `GTRL + Factored Relabeling` Synergy**: While realized-segment bridge grafting (`SG-TRL`) failed Stage-0a, the two lightweight P0-4 steelmen (`CoDA-1Step + GTRL`: `+34.0 pp` over `GTRL` on `4x4`, `+10.0 pp` on `4x5`, `+3.75 pp` on `M=6`; `GTRL + Factored Relabeling`: `+23.0 pp` over `GTRL` on `4x5`) showed unexpected, complementary gains over monolithic `GTRL` at negligible complexity.
