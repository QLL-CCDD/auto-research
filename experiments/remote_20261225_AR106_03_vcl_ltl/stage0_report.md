# AR106-03 (`VCL-LTL`) Stage-0a & Stage-0b Empirical Probe Report

**Verdict: `Stage-0a PASS` / `Stage-0b HARD-STOP` — Propose `STOP` (Do NOT Proceed to Tier-2)**

- **Experiment ID**: `AR106-03` (`VCL-LTL`: Value-Coupled Lookahead Potential Shaping for Zero-Shot Multi-Stage LTL Manipulation RL)
- **Contract Source (Read-Only)**: `experiments/remote_20261225_AR106_03_vcl_ltl/scope.json` @ `d9bf0e7335162ec27c13090d49bad50a9cab193a`
- **Hardware & Precision**: `beijin-4090D-8-node-01`, identical `NVIDIA GeForce RTX 4090 D` GPUs (`gpu1/2/5/7`), strict `torch.float32` (`allow_tf32=False`, `cudnn_deterministic=True`), official `a2r.pipelines.task_factory launch` per-GPU queue (`A11: pass` on all runs).
- **Splits & Integrity Guards**: `probe_seeds = [101, 102, 103]` strictly disjoint from reserved `holdout_seeds = [201, 202, 203, 204, 205]` (G5); 12 depth-1/2 training LTL formulas strictly disjoint from 4 unseen depth-3 held-out zero-shot evaluation formulas (G5 asserted); `assert_zero_t0_leakage(atol=1e-6)` passed (`max_abs_diff = 0.0`); `assert_arm_parity` passed across all 16 arms (`action_dim=5, obs_dim=40, max_steps=250, action_limit=1.0, control_hz=20.0`); joint action log-prob uses `.sum(dim=-1)` (G20); zero navigation/gridworld environments; zero MuJoCo XML or physics modifications.
- **Total Probe Compute**: `3.543 GPUh` for the final 16-arm × 3-seed (48-run, 2,880 zero-shot evaluation episodes) matrix (`~4.8 GPUh` including Part 0, depth-1 triage, and diagnostics; well within the `12.0 GPUh` cost cap).

---

## 1. Executive Decision & Gate Evaluation

| Gate | Contract Criterion (`scope.json`) | Measured Result (Paired `seeds=[101,102,103]`) | Status |
|---|---|---|---|
| **Stage-0a: Crossing Cliff** | `Baseline_PlatoLTL` `median ΔΦ_cross <= -0.15·r_rch` (`-0.060`) | **`-0.1341`** (`-0.335·r_rch`; per-seed `-0.1418, -0.1341, -0.1279`) | **PASS** |
| **Stage-0a: Dead-End Trap** | `Veto-0a/0b/0d` dead-end rate `>= 15%` | `Veto0a = 25.6%`, `Veto0b = 43.9%`, `Veto0d = 32.8%` | **PASS** |
| **Stage-0a: SR Headroom** | Zero-shot SR headroom above strongest Veto-0 `>= 10 pp` | Best Stage-0a `Veto0d_AutomatonVI_Plato = 22.8%` (`77.2 pp` headroom) | **PASS** |
| **Stage-0b: Zero-Shot SR Gain** | `Ours_VCL_LTL` beats strongest Stage-0a by `>= +6.0 pp` | `Ours_VCL_LTL = 18.9%` vs `Veto0d = 22.8%` (**`-3.9 pp`**; short by `9.9 pp`) | **FAIL (HARD-STOP)** |
| **Stage-0b: Learning-Curve AUC** | `Ours_VCL_LTL` AUC > strongest Stage-0a | `Ours_VCL_LTL = 9.3` vs `Veto0d = 14.8`, `Veto0h = 12.4`, `Veto0c = 11.9` | **FAIL (HARD-STOP)** |
| **Stage-0b: Dead-End Reduction** | `Ours_VCL_LTL` dead-end reduced by `>= 50%` vs `Veto0a/0i` | `Ours_VCL_LTL = 42.2%` vs `Veto0a = 25.6%` (`+16.6 pp`) / `Veto0i = 42.2%` (`0%`) | **FAIL (HARD-STOP)** |
| **Stage-0b: Crossing Continuity** | Feasible crossing `median ΔΦ_cross >= -0.02·r_rch` (`-0.008`) | `Ours_VCL_LTL = +0.0613` (`>= -0.008`) | **PASS** |
| **Stage-0b: Suboptimal Lock-In** | `SubOk` does not exceed `Veto0a/0i` by `> 5 pp` | `0.0%` across all arms | **PASS** |

**Summary Conclusion**: Stage-0a confirms that both failure modes targeted by `AR106-03` (PlatoLTL's negative stage-crossing shock `-0.1341` and state-blind stage-offset dead-end entry `25.6%–43.9%`) genuinely occur on unmodified native `OGBench scene-play-v0` manipulation. However, Stage-0b **triggers the contract `HARD-STOP` on 3 of 5 criteria**: while `Ours_VCL_LTL` (`18.9% ± 17.2%`) outperforms verbatim `Baseline_PlatoLTL` (`11.1%`, `+7.8 pp`), `Veto0a_StageOffset` (`8.9%`, `+10.0 pp`), its single-variable control `Veto0i_FairStageOffset` (`6.7%`, `+12.2 pp`), and all four internal ablations (`0.0%–15.0%`), it **fails to beat the 1-line state-blind automaton-VI baseline `Veto0d_AutomatonVI_Plato` (`22.8% ± 10.3%`, `AUC = 14.8`) and trails `Veto0c_AdditiveCritic` on AUC (`11.9` vs `9.3`) and dead-end rate (`24.4%` vs `42.2%`)**. We therefore propose **`STOP`** rather than advancing to Tier-2.

---

## 2. Integration of External-Review Surgical Fixes & Literature Audit

All four methodological fixes from the independent pre-Stage-0a audit were integrated prior to running the final matrix:

1. **Non-Floor Benchmark Triage (Zero Navigation / Zero Physics Hacks)**:
   - Tested 32-env parallel PPO (`run_depth1_ppo_vs_sac_check.py`, `400k` steps, `results/stage0a_part1_ppo32_triage.json`) on depth=1 atomic tasks with verbatim PlatoLTL PBRS:
     - Native `OGBench scene-play-v0` (40D UR5e+Robotiq): `open_drawer = 100.0% SR` (88.7s; hit `100%` at 233k steps / 48.3s), `press_button0 = 100.0% SR` (91.7s; hit `100%` at 233k steps / 45.0s), `stage_cube = 49.0% final / 55.0% peak SR` (65.1s).
     - `MetaWorld V3`: `button-press-v3 = 100.0% SR`, whereas `window-open-v3 = 2.0%`, `push-v3 = 0.0%`, `drawer-open-v3 = 0.0%` (failed the `>= 70%` depth-1 gate, explicitly reported in `stage0a_part1_ppo32_triage.json`).
   - Consequently, unmodified native `OGBench scene-play-v0` was selected as the primary public manipulation probe. Coupled irreversible dead-ends arise purely from native MuJoCo button-lock mechanics (`SceneEnv._apply_button_states` sets `drawer_slide`/`window_slide` damping to `1e6` when `button_0`/`button_1 == 0`) paired with standard Safety-Avoid LTL (`F(press_any_btn & X F(open_drawer)) & G(!second_btn_press)`). Initial `drawer_slide=0.0, window_slide=0.0` at `t=0` matches native `SceneEnv.task1_open / task4_put_in_drawer` (preventing random pre-opened `play`-mode leakage where dead-end episodes could vacuously succeed).
2. **Algorithmic 3-in-1 Math Surgery & Last-Stage Boundary Discovery**:
   - Event/stage-level discounting for $\hat{V}^{\text{sparse}}$ ($\gamma_{\text{step}}=0.999$, multiplied by $\gamma_{\text{stage}}=0.92$ on stage advancement) to avoid $\gamma^{200} \approx 0.13$ collapse.
   - Strict `trunk.detach()` into the single linear $\hat{V}^{\text{sparse}}$ head (`< 0.2%` extra parameters, zero representation leakage).
   - Quasi-static per-rollout frozen target $\bar{V}^{\text{sparse}}$ (explicitly acknowledging the dynamic-potential invariance boundary of Devlin & Kudenko, AAMAS 2012, and Harutyunyan et al., AAAI 2015), annealed $\omega_0(t): 1.0 \to 0.25$ over the first 35% of updates, and side-by-side comparison of `Ours_VCL_LTL` vs `Ours_VCL_LTL_EntryFrozen`.
   - **Analytical Last-Stage Guard**: In original $\Phi_{\text{VCL}}$, at the final stage ($k=N-1, \beta_{1:}=\emptyset$, $V_{\text{gate}}(s,\emptyset)\equiv 1$), the progress term $\tilde{\rho}_{\beta_0^+}\cdot 1$ remained ungated inside a dead-end (`2.28x` suppression in Part 0, `88.0%` dead-end rate). Replacing $V_{\text{gate}}(s,\beta_{1:})$ with $\min(V_{\text{gate}}(s,\beta), V_{\text{gate}}(s,\beta_{1:}))$ preserved exact $C^0$ feasible crossing continuity while restoring `3.83x` suppression and cutting Part 0 dead-end rate from `88.0% -> 32.7%`.
3. **Expanded Stage-0a Veto-0 Suite**: Added `Veto0g_BSRS` (BSRS, AAAI 2025, `arXiv:2501.00989`), `Veto0h_NonPBRS_SubgoalBonus` (PlatoLTL + non-PBRS `+1/N` intermediate stage bonus), and `Veto0i_FairStageOffset` (exact `VCL-LTL` with $V_{\text{gate}}\equiv 1$).
4. **Corrected Literature Attribution**:
   - `PlatoLTL` (Cloete et al., `arXiv:2601.22891v3`) is cited as **arXiv 2026** (not ICLR 2027).
   - `GenZ-LTL` (`arXiv:2508.01561`) is cited as **NeurIPS 2025**.
   - Dynamic/value-based PBRS literature explicitly cited: Devlin & Kudenko (AAMAS 2012), Harutyunyan et al. (AAAI 2015), BSRS (AAAI 2025, `arXiv:2501.00989`), TAP (Task-Adaptive / Trajectory-Aware Potential shaping), and Müller & Kudenko (AAMAS 2025, `arXiv:2502.01307`).

---

## 3. Raw Empirical Evidence

### 3.1 Stage-0a Part 0: 6D Coupled Continuous-Kinematics Diagnostic MDP (`results/stage0a_part0_diag_mdp_v3.json`)

Where $V^*(s, \beta_{1:})$ varies **continuously across physical states prior to stage crossing** (kinematic basin choice `B_ok` vs `B_dead`), all three analytical theorems hold on both $N=2$ and $N=3$, and `Ours_VCL_LTL` cuts empirical dead-end entry by `-67.3%` vs `Veto0a/0i` (3 seeds × 50 eval episodes = 150 episodes/arm, SAC 20k steps, RTX 4090 D `gpu7`):

| Arm | Analytical $N=2$ $\Delta\Phi_{\text{ok}}$ | Analytical $N=2$ $\Delta\Phi_{\text{dead}}$ | Analytical Ok/Dead Suppression | Empirical SAC $N=2$ Dead-End Rate (`seeds=[101,102,103]`) |
|---|---:|---:|---:|---:|
| `Baseline_PlatoLTL` | `-0.2855` (`-0.71·r_rch`) | `-0.2777` | — (cliff) | `0.0%` (`[0, 0, 0]`) |
| `Veto0a_StageOffset` | `+0.0537` (`+0.13·r_rch`) | `+0.0577` | `1.02x` | `100.0%` (`[100, 100, 100]`) |
| `Veto0i_FairStageOffset` | `+0.0537` (`+0.13·r_rch`) | `+0.0577` | `1.02x` | `100.0%` (`[100, 100, 100]`) |
| `Veto0b_GeomLookahead` | `+0.1276` (`+0.32·r_rch`) | `+0.1297` | `1.01x` | `100.0%` (`[100, 100, 100]`) |
| `Veto0c_AdditiveCritic` | — | — | — | `100.0%` (`[100, 100, 100]`) |
| `Veto0d_AutomatonVI_Plato` | `-0.2408` (`-0.60·r_rch`) | `-0.2330` | `1.08x` | `6.7%` (`[0, 0, 20]`) |
| `Veto0h_NonPBRS_SubgoalBonus` | — | — | — | `66.7%` (`[0, 100, 100]`) |
| `Ours_VCL_LTL_Orig` (no min-guard) | `+0.0528` | `+0.0688` | `2.28x` | `88.0%` (`[66, 98, 100]`) |
| **`Ours_VCL_LTL` (min-guard)** | **`+0.0600`** (`+0.15·r_rch`) | **`+0.0284`** | **`3.83x`** | **`32.7%`** (`[0, 98, 0]`) |
| `Ours_VCL_LTL_EntryFrozen` | `+0.0600` | `+0.0284` | `3.83x` | `66.0%` (`[0, 100, 98]`) |
| `Abl1_NoSuffixHindsight` | — | — | — | `90.0%` (`[72, 100, 98]`) |
| `Abl2_FixedOmegaZero` | — | — | — | `0.0%` (frozen) |
| `Abl4_ShapedCriticLeak` | — | — | — | `55.3%` (`[72, 0, 94]`) |

*(Note: All 19 arms had `0.0%` Stage-2 completion within the 20k-step SAC diagnostic horizon due to infinite-horizon PBRS Wiewiora equivalence before first sparse success; hence Part 1 used high-throughput 32-env parallel PPO.)*

### 3.2 Stage-0a Part 1 & Stage-0b: Full 16-Arm × 3-Seed Matrix on Native `OGBench scene-play-v0` (`results/stage0_ogbench_scene_merged.json`)

- **Protocol**: 12 training LTL specs (depths 1–2) vs 4 strictly disjoint held-out zero-shot depth-3 specs (`te_d3_anybtn_drawer_cube`, `te_d3_anybtn_window_cube`, `te_d3_anybtn_drawer_dfront`, `te_d3_anybtn_window_dfront`); 800k PPO steps/seed (32 parallel spawn envs); `probe_seeds = [101, 102, 103]`; 60 fresh zero-shot eval episodes/seed (`N = 180` unique init states per arm; `2,880` total eval episodes).

#### Stage-0a Baselines & Veto-0 Controls (10 Arms)

| Arm | Zero-Shot Depth-3 SR | Per-Seed SR `[101, 102, 103]` | Dead-End Rate | Learning-Curve AUC | `median ΔΦ_cross` | `SubOk` Lock-In |
|---|---:|---|---:|---:|---:|---:|
| **`Veto0d_AutomatonVI_Plato`** | **`22.8% ± 10.3%`** | `[8.3, 31.7, 28.3]` | `32.8%` | **`14.8`** | `-0.0609` | `0.0%` |
| `Veto0c_AdditiveCritic` | `17.8% ± 15.7%` | `[6.7, 6.7, 40.0]` | `24.4%` | `11.9` | `+0.1080` | `0.0%` |
| `Veto0h_NonPBRS_SubgoalBonus` | `16.1% ± 8.2%` | `[6.7, 26.7, 15.0]` | `43.3%` | `12.4` | `-0.1296` | `0.0%` |
| `Baseline_PlatoLTL` | `11.1% ± 3.4%` | `[11.7, 6.7, 15.0]` | `23.9%` | `7.8` | **`-0.1341`** | `0.0%` |
| `Veto0b_GeomLookahead` | `9.4% ± 12.2%` | `[26.7, 1.7, 0.0]` | `43.9%` | `6.3` | `+0.0676` | `0.0%` |
| `Veto0a_StageOffset` | `8.9% ± 11.4%` | `[25.0, 0.0, 1.7]` | `25.6%` | `3.7` | `+0.0585` | `0.0%` |
| `Veto0i_FairStageOffset` (`V_gate≡1`) | `6.7% ± 8.3%` | `[18.3, 1.7, 0.0]` | `42.2%` | `4.1` | `+0.0621` | `0.0%` |
| `Veto0e_DeepLTL_Sparse` | `0.0% ± 0.0%` | `[0.0, 0.0, 0.0]` | `0.0%` | `0.0` | `+0.0000` | `0.0%` |
| `Veto0f_PPO_GRU` | `0.0% ± 0.0%` | `[0.0, 0.0, 0.0]` | `3.9%` | `0.0` | `+0.0000` | `0.0%` |
| `Veto0g_BSRS` (AAAI 2025) | `0.0% ± 0.0%` | `[0.0, 0.0, 0.0]` | `0.0%` | `0.0` | `+0.0089` | `0.0%` |

#### Stage-0b Method Variants & Ablations (6 Arms)

| Arm | Zero-Shot Depth-3 SR | Per-Seed SR `[101, 102, 103]` | Dead-End Rate | Learning-Curve AUC | `median ΔΦ_cross` | `SubOk` Lock-In |
|---|---:|---|---:|---:|---:|---:|
| **`Ours_VCL_LTL`** | **`18.9% ± 17.2%`** | `[15.0, 41.7, 0.0]` | `42.2%` | `9.3` | `+0.0613` | `0.0%` |
| `Abl1_NoSuffixHindsight` | `15.0% ± 10.6%` | `[0.0, 23.3, 21.7]` | `21.7%` | `9.4` | `+0.0827` | `0.0%` |
| `Ours_VCL_LTL_EntryFrozen` | `4.4% ± 3.4%` | `[0.0, 5.0, 8.3]` | `11.1%` | `2.6` | `+0.0758` | `0.0%` |
| `Abl4_ShapedCriticLeak` | `4.4% ± 6.3%` | `[0.0, 0.0, 13.3]` | `25.0%` | `2.6` | `+0.0371` | `0.0%` |
| `Abl3_UnmatchedAvoid` | `3.3% ± 2.4%` | `[5.0, 0.0, 5.0]` | `43.3%` | `1.2` | `-0.0075` | `0.0%` |
| `Abl2_FixedOmegaZero` | `0.0% ± 0.0%` | `[0.0, 0.0, 0.0]` | `0.0%` | `0.0` | `+0.0648` | `0.0%` |

- **Paired Per-Seed Deltas (`Ours_VCL_LTL - Baseline`)**:
  - vs Strongest Stage-0a (`Veto0d_AutomatonVI_Plato`): `[+6.7, +10.0, -28.3]` pp (mean **`-3.9 pp`**)
  - vs `Veto0c_AdditiveCritic`: `[+8.3, +35.0, -40.0]` pp (mean `+1.1 pp`, but lower AUC `9.3` vs `11.9` and worse dead-end `42.2%` vs `24.4%`)
  - vs `Baseline_PlatoLTL`: `[+3.3, +35.0, -15.0]` pp (mean `+7.8 pp`)
  - vs Exact Single-Variable Control `Veto0i_FairStageOffset`: `[-3.3, +40.0, 0.0]` pp (mean `+12.2 pp`)

---

## 4. Mechanism Diagnosis: Why `VCL-LTL` Works in Part 0 Yet Triggers Hard-Stop on Native Manipulation

Our combined analytical, diagnostic, and 16-arm empirical evidence pinpoints two structural limitations of multiplicative suffix-gated PBRS (`Phi_VCL`) on realistic multi-stage robotic manipulation:

1. **Pre-Trigger Collapse on Discrete-Precondition Locks**:
   - In Part 0 (6D Continuous Kinematic MDP), $V^*(s, \beta_{1:})$ varies smoothly across physical states *before* Stage-1 completion (`B_ok` vs `B_dead`), so multiplying $\tilde{\rho}_{\beta_0^+}(s)$ by $V_{\text{gate}}(s, \beta_{1:})$ steers the robot away from `B_dead` during Stage 0 (`100.0% -> 32.7%` dead-end).
   - In realistic manipulation with discrete preconditions (`OGBench scene-play-v0`: button unlock $\to$ open drawer/window, or key $\to$ door, latch $\to$ cabinet), **before the button is pressed, $V^*(s, \beta_{1:}) \equiv 0$ identically everywhere during Stage 0 regardless of whether the end-effector moves toward the right button (`btn0`) or wrong button (`btn1`)**. Consequently, $V_{\text{gate}}(s, \beta_{1:}) = \omega_0 = 0.25$ equally dampens both approaches by $4\times$ and, combined with $1/N$, shrinks Stage-0 dense shaping to $\frac{1}{N} \cdot 0.4 \cdot 0.25 = 0.033\text{–}0.05$ ($8\times\text{–}12\times$ weaker than `PlatoLTL` / `Veto0d`). This produces severe exploration variance (`15.0%, 41.7%, 0.0%`, std `17.2%`) and fails to prevent wrong-button entry (`42.2%` dead-end).
2. **The $1/N$ Gradient-Dilution vs Terminal-Drop Conservation Law**:
   - To respect Ng-1999 $\Phi(s_T)=0$ without wiping out the $+1.0$ terminal reward, any monotonic stage-offset potential must compress $N$ stages into $[0, r_{\text{rch}}]$ (diluting per-stage gradient by $1/N$ — which depressed `Veto0a=8.9%`, `Veto0i=6.7%`, and `Veto0b=9.4%` below `Veto0d=22.8%`).
   - Conversely, our diagnostic check shifting $\Phi$ down by $-r_{\text{rch}}$ to align $\Phi(s_{T-1}\to\text{goal})=0=\Phi(s_T)$ introduced a $+(1-\gamma)r_{\text{rch}} \approx +0.004/\text{step}$ standing-still discount reward that overwhelmed the $1/(N\omega_0)$-diluted Stage-0 gradient and froze `Ours_VCL_LTL` at `0.0% SR` (`100.0%` timeout).
   - By contrast, **`Veto0d_AutomatonVI_Plato`** ($\Phi = r_{\text{rch}} V(q) + r_{\text{rch}}\rho_{\beta_0^+} - r_{\text{avd}}\rho_{\beta_0^-}$) retains **un-diluted `1.0x` per-stage geometric guidance** while partially mitigating the crossing cliff (`-0.1341 -> -0.0609`), achieving the highest zero-shot SR (`22.8% ± 10.3%`) and highest AUC (`14.8`) across all 16 arms.

---

## 5. Cold-Water Four Questions (Q1–Q4)

- **Q1 (Does the failure mode actually exist on a real manipulation benchmark?)**: **Yes.** On unmodified `OGBench scene-play-v0`, verbatim `Baseline_PlatoLTL` exhibits a consistent `-0.1341` (`-0.335·r_rch`) negative stage-crossing shock across all 3 seeds, and state-blind stage offsets (`Veto0a/0b/0d`) enter native button-lock dead-ends `25.6%–43.9%` of the time.
- **Q2 (Does `Ours_VCL_LTL` beat the simplest Veto-0 baselines cleanly on paired seeds?)**: **No.** Although `Ours_VCL_LTL` (`18.9%`) beats `Baseline_PlatoLTL` (`11.1%`) and its exact single-variable control `Veto0i_FairStageOffset` (`6.7%`) and validates every internal ablation (`Abl2=0.0%`, `Abl3=3.3%`, `Abl4=4.4%`, `EntryFrozen=4.4%`), it **loses to 1-line `Veto0d_AutomatonVI_Plato` (`22.8%`, `AUC=14.8`) by `-3.9 pp` SR and `-5.5` AUC**, and **fails to reduce dead-end entry (`42.2%` vs `Veto0a 25.6%` and `Veto0c 24.4%`)**.
- **Q3 (Could the failure be fixed by minor hyperparameter tuning without changing the core method?)**: **Unlikely.** We already diagnosed and fixed sequence-GRU padding, Markovian suffix invariance, closed-`t=0` state alignment, `omega_0` annealing schedules (`15%` vs `35%`), training horizon (`800k` vs `1.2M`, where `Ours_VCL_LTL` trailed `Baseline_PlatoLTL` `26.7%` vs `38.3%`), and terminal-zero alignment (`-r_rch`, which triggered standing-still collapse). The bottleneck is structural: multiplicative gating by $V_{\text{gate}}(s, \beta_{1:})$ collapses whenever suffix feasibility is flat (`0`) prior to a discrete precondition trigger.
- **Q4 (Recommendation & New Lead)**: **Recommend `STOP` on `AR106-03` (`VCL-LTL`) at Gate 1** to avoid wasting Tier-2 compute (`20+ GPUh`). As a concrete empirical lead for future ideation (not pursued inside `AR106-03` scope), the two strongest Stage-0a mechanisms — **un-diluted per-stage geometric guidance (`Veto0d_AutomatonVI_Plato`, `22.8%`, `AUC=14.8`)** and **additive unshaped value shaping (`Veto0c_AdditiveCritic`, `Dead=24.4%`, `AUC=11.9`)** — both avoid multiplicative pre-trigger gradient dilution; decoupling discrete-precondition credit assignment from multiplicative progress gating warrants a distinct future proposal.

---

## 6. Reproducible Artifact Inventory

- `run_stage0a_part0_diag_mdp.py` $\to$ `results/stage0a_part0_diag_mdp_v3.json`
- `run_depth1_ppo_vs_sac_check.py` $\to$ `results/stage0a_part1_ppo32_triage.json`
- `run_stage0_ogbench_scene_ltl.py` $\to$ `results/shards/shard{1,2,3,4}_stage0_ogbench_scene.json`
- `merge_and_build_manifest.py` $\to$ `results/stage0_ogbench_scene_merged.json` & `audit_manifest.json`
- `stage0_report.md` (this report)
