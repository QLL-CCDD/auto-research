# STOP_NOTE — NV7-01 (`SimFixBench-72`)

- **Verdict**: `L0_FALSIFIED` (`MIRAGE_DETECTED` by Independent Cold-Water Auditor, 2026-12-15)
- **Target Venue (original)**: ICML 2027 / RSS 2027
- **Preserved Artifacts (G35)**: All scripts (`benchmark_tasks.py`, `benchmark_tasks_72.py`, `verifier.py`, `veto1_sanitizer.py`, `run_stage0a_probe.py`, `train_rlvr_grpo.py`, `analyze_multifamily_stats.py`) and raw JSONs in `results/` are retained intact for forensic traceability.

## Root-Cause Postmortem (P0 Verified Defects)

1. **Hand-Crafted Toy Primitive XML & Parametric Cloning Pseudo-Replication (G6 / Benchmark Floor Violation)**:
   - All 24 canonical tasks in `benchmark_tasks.py` were 14–29 line hand-written MJCF primitive scenes (0 `<mesh>`, 0 `<include>`, 0 public robot assets; mean 2.42 bodies, 11/24 sharing a 1-DOF slider template), violating the public 3D benchmark floor.
   - `benchmark_tasks_72.py` scaled 24 -> 72 by perturbing 1–3 numeric attributes per seed task (48/48 identical XML skeletons, 40/48 byte-identical `oracle_patch`, 46/48 unchanged `l1_declarative` items). Splitting clones across `Probe-24` and `Holdout-48` artificially inflated split-half reliability (`0.9434`) and split parity; template-disjoint L1 reliability drops to `0.4063 [-0.4866, 0.8616]`.
   - Three canonical broken tasks (`C2_02`, `C3_03`, `C3_04`) did not exhibit the claimed dynamical failure in `cpu_seed24_gate_report.json` (`C2_02`/`C3_03` had `gate1=gate2=gate4=True, gate3_controller_sr=1.0`, failing only static `Gate-0` thresholds).

2. **RLVR (`train_rlvr_grpo.py`) Implementation & Statistical Failures (G4/G5/G8/G20/G34)**:
   - **Dead KL Brake (`G34`)**: `lp_old` and `lp_new` were evaluated before `optimizer.step()` with single inner step, guaranteeing `lp_new == lp_old`, `ratio == 1.0`, `approx_kl == 0.0`, and `kl_brakes == 0` across every update; `kl_ref` used signed difference instead of non-negative Schulman $k_3$.
   - **Train/Holdout Overlap**: Empty `else` branch in `build_disjoint_train_variants` duplicated 22/40 `Seed-24` XMLs verbatim and collided on 8 `h1` parameter values.
   - **Token Truncation Bias (`G8`) & Underpowered Non-Significance**: Shrinking `eval_max_new_tokens` to 896 vs 1024 lowered `Qwen2.5-3B` `base_step0` from `52.5%` to `47.5%`; paired McNemar tests were all non-significant (`Binary vs Base` `7W/2L, p=0.1797`; `Binary vs Gate-Staged` `5W/1L, p=0.2188`); `LOCO-OOD C1` transfer for `grpo_binary` was `+0.00 pp`.

3. **Saturated L1, Disabled Gate-0 in `static_only`, Self-Sabotaging `Veto-1` & Crowded 2026 Landscape (G8/G14/G25)**:
   - `L1` had only `A/B` answers and ceiling saturation (`mean=96.14%`, 3/9 models at `100%`), making `Spearman rho=0.105` a ceiling-variance artifact.
   - Excluding `Gate-0` from `static_only_pass` inflated cheat pass rate (`75.0%` vs `20.8%` with `Gate-0`); `veto1_sanitizer.py` blindly overwrote hardware caps (`timestep`/`forcerange`) causing `7/24` self-inflicted `Gate-0` failures.
   - The 2026 executable physics simulation benchmark + RLVR niche is densely crowded (`PhysCodeBench 2604.23580`, `PhysMent 2609.13152`, `PhysEvolve 2610.34921`, `SimuGuard 2610.41857`, `MooseBench 2605.09360`, `Pufibara 2608.23653`, `WorldSolver 2610.08720`, and ICML 2026 `SimulCost`).

## Lessons Carried Forward to NV7-02
- NEVER hand-author primitive XML benchmarks or clone 24->72 by numeric tweaks; start directly on **public 3D robotics benchmarks/assets** (e.g., `MuJoCo Menagerie / Robosuite / ManiSkill3 / MetaWorld`).
- NEVER run single-step GRPO expecting `lp_old != lp_new` KL braking; always use multi-epoch PPO/GRPO updates + non-negative Schulman $k_3$ KL + 3-LR sweep + exact token parity.
- Immediately cancel queued GPU jobs (`P175/P176/P177`) upon `MIRAGE_DETECTED` to conserve shared L40S compute.
