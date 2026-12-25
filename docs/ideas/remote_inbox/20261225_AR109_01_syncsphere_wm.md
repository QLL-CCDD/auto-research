# AR109-01 Strategy Blueprint: `SyncSphere-WM`

**Title:** `SyncSphere-WM: Scaling Replay Ratios in Latent World Models for Model-Based Reinforcement Learning via Co-Tracked JEPA Target Encoders and Hyperspherical Dynamics`
**Lane / Track:** `AR109` (`jepa_wm_transfer` — JEPA & World Model Practical Problem Solving & Cross-Domain Mechanism Transfer)
**Target Venue:** `ICML 2027 Main Track` (`claim_type: method_innovation`)
**Date:** `2026-12-25`
**Status:** `SCOPING` (Draft PR for blank external scoping audit; zero GPU burned)
**Hard Boundary Compliance:** Zero maps/navigation/SLAM/MAPF (zero `antmaze`/`pointmaze`/`TwoRoom`/`ZoneEnv`/`Craftax`), zero dexterous hands/tactile/teleop, zero VLA/BC/SFT/action-chunk/flow-diffusion action heads, zero 3B+ training, zero `RoboDojo`/toy-XML, zero `arXiv:2612.*` references, 100% orthogonal to active WM siblings (`AR104-09 SensePlan-WM`, `AR104-10`, `AR108-06 AutoDelta-WM`, `AR108-07 CocycleFlow-WM`) and all 12 falsified WM/JEPA anti-theorems.

---

## 1. Practical Problem & Verbatim Upstream Evidence

Scaling the **update-to-data (UTD / replay ratio)** from `1 -> 4 -> 8` unlocked major sample-efficiency gains in model-free deep RL via plasticity-preserving architectures and resets (`SimBa`, ICLR 2025, `arXiv:2410.09754`; `SimBaV2`, ICML 2025, `arXiv:2502.15280`; `Dissecting Deep RL with High Update Ratios`, `arXiv:2403.05996`; `DrM`, `arXiv:2310.19668`; `Revisiting Plasticity`, ICLR 2024, `arXiv:2310.07418`). In `SimBaV2` (`2502.15280v2`, Fig. 1), high-UTD hyperspherical model-free SAC (`0.848` normalized return) surpassed **`TD-MPC2`** (`0.749` at `UTD = 1`, `arXiv:2310.16828`), because decoder-free latent world models remain confined to **`UTD = 1`**.

Primary-source audits of the upstream lineage expose why scaling world-model + encoder UTD (`1 -> 4 -> 8`) and continual non-stationary plasticity remain unsolved in decoder-free latent world models:
1. **`MAD-TD` (`arXiv:2410.08896v2`, Sec. 4.1)** explicitly reported that scaling world-model/encoder updates above `UTD = 1` destabilizes training (*"varying the number of update steps only for the critic and actor while keeping the update ratio for the model and encoder updates at 1 leads to significantly more stable learning"*), forcing it to freeze world-model & encoder UTD at `1` and turn off MPC planning.
2. **`SimBa` (`2410.09754v2`, Table 9)** tested `TD-MPC2 + SimBa` *only* at `UTD = 1` (scaling replay ratios `{2,4,8,16}` strictly on model-free SAC); **`SimBaV2` (`2502.15280v2`)** never integrated hyperspherical normalization into `TD-MPC2` or any latent world model.
3. **`EfficientTDMPC` (`arXiv:2605.16692`)** improves `TD-MPC` sample efficiency via multi-horizon planning objectives, value-equivalent dynamics ensembles, and pessimistic reanalyze, adding dynamics-ensemble compute overhead without diagnosing `SimNorm` corner saturation, latent-target coordinate drift, or continual plasticity loss.
4. **`Mind the Model, Not the Agent` (`2310.15017v3`)** and **`DUTD` (`2303.10144v1`, ICLR 2023)** studied pixel-reconstruction MBPO/DreamerV2 (`UTD <= 2` and `<= 1`), explicitly noting that hard resets break recurrent latent dynamics and pixel-reconstruction validation does not apply to decoder-free latent world models (`TD-MPC2`, `R2-Dreamer` `arXiv:2603.18202`).
5. **`Continual RL by Planning with Online World Models` (ICML 2025)** showed deep neural world models suffer severe continual plasticity loss/forgetting, falling back to shallow FTL models; **`The Surprising Difficulty of Search in MBRL` (ICML 2026, `arXiv:2601.21306`)** proved lookahead search amplifies OOD Q-value overestimation (`MRS.Q`), compounding latent drift at high UTD.

### Verbatim Code Audit of `nicklashansen/tdmpc2` (Two Coupled Latent-WM Pathologies)
Direct inspection of official `tdmpc2/tdmpc2.py` (L254–308) and `tdmpc2/common/layers.py` (L75–130) isolates two coupled world-model pathologies absent in model-free RL:
1. **Latent-Target Coordinate Phase Lag (`tdmpc2.py:L256-258`)**: `_update` computes `next_z = self.model.encode(obs[1:], task)` via the **online** encoder $h_\theta$ (zero EMA encoder—unlike `TD-MPC v1` `2203.04955`, which kept an EMA encoder for dynamics consistency only and never inside $\bar{Q}$), then feeds that fast-drifting online $z'_\theta$ into **stale EMA target critics** $Q_{\bar\theta}(z'_\theta, \pi_\theta(z'_\theta))$ ($\tau = 0.01$, half-life $\approx 70$ steps) while regressing multi-step dynamics $d_\theta(z_t, a_t)$ toward fast-moving $\mathrm{sg}(h_\theta(s_{t+1}))$. At `UTD = 4–8`, $h_\theta$ takes $4\text{--}8\times$ more updates per environment interaction on early narrow replay buffers, rotating the latent coordinate frame faster than $Q_{\bar\theta}$ tracks it. This creates a directly measurable **coordinate-mismatch target bias** $\Delta_{\text{sync}} = \|Q_{\bar\theta}(h_\theta(s'), a') - Q_{\bar\theta}(h_{\bar\theta}(s'), a')\|$ that backpropagates into $h_\theta$ and feeds MPPI value overestimation.
2. **`SimNorm` Simplex Vertex Saturation & Weight-Norm Plasticity Collapse (`layers.py:L75-115`)**: `TD-MPC2` trains with pure `Adam` (zero weight decay) and learnable-affine `LayerNorm` before temperature-1 `SimNorm` ($p_g = \mathrm{softmax}(u_g) \in \Delta^{V-1}$, $V=8$; and *no* norm before `SimNorm` in RGB `conv`). At `UTD = 4–8`, pre-softmax logit norms grow, collapsing simplex blocks into near-one-hot vertices ($H(p_g) \to 0$). Since $\frac{\partial \mathrm{softmax}(u_g)}{\partial u_g} = \mathrm{diag}(p_g) - p_g p_g^\top \to \mathbf{0}$ at corners, encoder-dynamics gradients vanish, effective feature rank (`eRank`) collapses, and dormant units surge. Meanwhile, naive model-free resets (`BRO`) wipe learned dynamics $d_\theta$ and reward $R_\theta$ (corrupting MPPI rollouts), and critic-only resets leave the saturated encoder/dynamics frozen.

---

## 2. Core Cross-Domain Transfer Mechanism (`SyncSphere-WM`)

`SyncSphere-WM` transfers two clean, low-overhead mechanisms (`<= 1.10x` vanilla `TD-MPC2` wall-clock, zero dynamics-ensemble overhead, zero destructive resets) targeting Pathologies 1 and 2:

### Component 1 — Co-Tracked JEPA Target-Frame Bootstrapping (`CoSync-EMA`, from `I-JEPA`/`V-JEPA` `2301.08243`/`2506.09985`)
Maintain an EMA target encoder $h_{\bar\theta}$ updated at the **exact same Polyak rate $\tau$** as $Q_{\bar\theta}$:
$$\bar\theta_{\text{enc}} \leftarrow (1-\tau)\bar\theta_{\text{enc}} + \tau\theta_{\text{enc}}, \qquad \bar\theta_Q \leftarrow (1-\tau)\bar\theta_Q + \tau\theta_Q.$$
- **Synchronized TD Target Frame**: Compute $z'_{\bar\theta} = h_{\bar\theta}(s_{t+1})$ and evaluate $y_t = r_t + \gamma(1-d_t)\,Q_{\bar\theta}(z'_{\bar\theta}, \pi_\theta(z'_{\bar\theta}))$, eliminating coordinate-frame phase lag between encoder and target critic ($\Delta_{\text{sync}} \equiv 0$).
- **JEPA Slow-Target Latent Consistency**: Regress multi-step rollouts $z_{t+k} = d_\theta(z_{t+k-1}, a_{t+k-1})$ toward slow JEPA targets $\mathrm{sg}(h_{\bar\theta}(s_{t+k}))$ (unlike `TD-MPC v1` `2203.04955`, both target critics and dynamics targets share one strictly co-tracked frame; note `R2-Dreamer` `2603.18202` already uses an EMA encoder for its Barlow-Twins redundancy objective, so on our second backbone `R2-Dreamer`, the novel transfer specifically tests **Component 2 + high-`train_ratio` target synchronization**).

### Component 2 — Non-Saturating Group-Hypersphere Dynamics & Unit-Norm Weight Projection (`SphereDyn`, from `nGPT` `2410.01131` & `SimBaV2` `2502.15280`)
1. **Group-Hypersphere Latent Geometry (`GroupL2Norm`)**: Replace saturating `SimNorm` ($G$ blocks of $V=8$ softmax simplices) with $G$ blocks of unit $L_2$-normalized spheres:
   $$z_g = \frac{u_g}{\|u_g\|_2 + \varepsilon} \in S^{V-1} \quad (g = 1,\dots,G,\; V=8,\; \|z\|_2 = \sqrt{G}).$$
   **Exact Non-Saturation Property (Proposition 1)**: Unlike `SimNorm`'s Jacobian $\mathrm{diag}(p_g)-p_g p_g^\top$ whose spectral norm vanishes at every simplex vertex, `GroupL2Norm`'s Jacobian $J_g(u_g) = \frac{1}{\|u_g\|_2}(I_V - z_g z_g^\top)$ has **exactly $V-1$ identical eigenvalues equal to $1/\|u_g\|_2$ everywhere on $S^{V-1}$**, making directional vertex saturation mathematically impossible.
2. **Hyperspherical Weight & Residual Dynamics Stabilization**: Apply `SimBaV2`-style running observation normalization (`RSNorm`), hyperspherical residual blocks (`LERP` on unit sphere), and post-step row-wise unit-norm weight projection ($W \leftarrow W / \|W\|_2$) across encoder, latent dynamics $d_\theta$, reward $R_\theta$, and critics $Q_\theta$. This pins pre-norm magnitude $\|u_g\|_2 = \Theta(1)$ and preserves Effective Learning Rate (ELR), Jacobian singular values, and effective rank (`eRank`) across `UTD in {1, 4, 8, 16}` and non-stationary continual task shifts without resets.
3. **Controlled Search-Pessimism Axis**: Because `MRS.Q` (`2601.21306`, ICML 2026) improves MPPI search under value overestimation, we evaluate **both** standard `TD-MPC2` MPPI (`avg` of 2 Qs) and `MRS.Q`-equipped MPPI (`min` of Qs) identically across all competing arms, never attributing `MRS.Q`'s gain to `SyncSphere-WM`.

---

## 3. Benchmarks, Lethal `Veto-1` Steelmen & Phased Compute Plan

### 3.1 Strictly Compliant Public Benchmarks (2 Primary Suites, Discriminative 25–75% Zone)
1. **Suite 1 — High-UTD Sample Efficiency (`DMControl-Hard` & `MetaWorld-v3`)**:
   - **`DMControl-Hard`** (`dog-run`, `humanoid-run`, `hopper-hop`, `acrobot-swingup`, `quadruped-run` at `100k–250k` env steps, `UTD in {1, 4, 8}`).
   - **`MetaWorld-v3`** (`metaworld 3.1.2`: `peg-insert-side-v3`, `assembly-v3`, `pick-place-v3`, `hammer-v3`, `push-v3`, `door-open-v3` at `50k–150k` env steps, `UTD in {1, 4, 8}`).
2. **Suite 2 — Non-Stationary Continual Plasticity & Cross-Backbone Generality (`Continual MetaWorld-v3` + Visual `R2-Dreamer`)**:
   - **Sequential Non-Stationary Task-Shift Chain** (4-task continual chain in `MetaWorld-v3` and dynamics-perturbation shift in `DMControl`, directly testing deep-WM plasticity without abandoning deep latent WMs as in ICML 2025 `ContinualBench`).
   - **Second WM Family (`R2-Dreamer`, ICLR 2026, `2603.18202`)** on Visual `DMC` (`hopper-hop`, `cheetah-run`, `reacher-hard`, `ball_in_cup-catch`) scaling `train_ratio` (`1x -> 4x -> 8x`), verifying `SphereDyn` transfers cleanly across two distinct decoder-free WM paradigms.

### 3.2 Complete Lethal `Veto-1` Steelman & Ablation Matrix (Strict FP32, Same Physical GPU, Matched Env Steps)
| Arm | Mechanism | What Passing It Proves |
|---|---|---|
| `B0_TDMPC2_UTD1` / `B1_TDMPC2_UTD4_8` | Official `TD-MPC2` (`2310.16828`) at `UTD = 1, 4, 8` | Quantifies raw high-UTD collapse & headroom |
| `Veto1a_AdamW_WD_TauSweep` | 1-line `AdamW` weight decay (`1e-4, 1e-3, 1e-2`) + swept `tau` & `lr` on `TD-MPC2` @ `UTD=4,8` | Proves naive optimizer/WD/tau tuning cannot fix coupled collapse |
| `Veto1b_MADTD_AsymUTD` | Exact `MAD-TD` (`2410.08896` Sec. 4.1) trick: `WM/Enc UTD=1, Critic/Actor UTD=4,8` on full `TD-MPC2` | Proves genuinely scaling **world-model + encoder UTD > 1** beats freezing WM at `UTD=1` |
| `Veto1c_TDMPCv1_ConsOnlyEMA` | `TD-MPC v1` (`2203.04955`) EMA encoder for consistency ONLY (online $h_\theta$ still in $Q_{\bar\theta}$) | Proves full `CoSync-EMA` into $Q_{\bar\theta}$ is essential |
| `Veto1d_CoSyncEMA_Only` | 1-line `CoSync-EMA` (both dynamics + $Q_{\bar\theta}$) keeping `SimNorm` + standard MLP | Isolates marginal contribution of `SphereDyn` (`GroupL2Norm` + hyperspherical weights) |
| `Veto1e_DropIn_SimBaV2_Only` | Drop-in `SimBaV2` (`2502.15280`) hyperspherical blocks in `TD-MPC2` keeping `SimNorm` & NO `CoSync-EMA` | Refutes "SimBaV2 + TD-MPC2 mashup" critique; isolates `CoSync-EMA` + `GroupL2Norm` |
| `Veto1f_BRO_Resets` | Periodic full reset & critic-only reset (every 25k steps, `BRO` / `2310.15017` soft dynamics reset) | Proves reset-free `SyncSphere-WM` beats destructive resets in coupled WMs |
| `Veto1g_Muon_TDMPC2` | `Muon` orthogonalized momentum on `TD-MPC2` hidden matrices @ `UTD=4,8` | Tests cross-domain optimizer baseline vs hyperspherical weight projection |
| `Veto1h_ModelFree_SimBaV2` | Official model-free `SimBaV2` SAC (`2502.15280`) at matched `UTD=4,8` & env steps | Proves high-UTD Latent WM beats SOTA high-UTD **model-free RL** |
| `Veto1i_PlanningFree_H0` | `SyncSphere-WM` trained @ `UTD=4,8` evaluated with `mpc=False` ($H=0$) vs `mpc=True` ($H=3$) | Anti-Theorem #35 guard: proves world-model planning adds net gain |
| `Veto1j_EfficientTDMPC_Ref` | `EfficientTDMPC`-style (`2605.16692`) multi-horizon / pessimistic baseline + `MRS.Q` (`2601.21306`) factorial | Separates single-model geometric stability (`<=1.10x` wall-clock) from ensemble/search pessimism |

### 3.3 Phased Compute Budget & Hard Kill Gates (Total Cap `<= 22.0 GPUh`, Single RTX 4090/5090/A100)
- **Stage-0a Diagnostic Microscope (`<= 3.0 GPUh`, `probe_seeds=[101, 102]`)**:
  1. Exact Proposition 1 unit test (Jacobian singular value floor of `GroupL2Norm` vs `SimNorm` under logit scaling `1x..100x`; zero `CoSync-EMA` coordinate mismatch $\Delta_{\text{sync}} < 10^{-6}$).
  2. High-UTD headroom & pathology microscope on **2 discriminative tasks** (`DMControl hopper-hop` @ 100k steps & `MetaWorld-v3 peg-insert-side-v3` @ 75k steps, `UTD in {1, 4, 8}`): log return/SR, $\Delta_{\text{sync}}$, `SimNorm` entropy & Jacobian rank, `eRank`, dormant-unit %, Q-overestimation error, and wall-clock across `B0/B1`, `Veto1a` (`AdamW+WD`), `Veto1b` (`MAD-TD AsymUTD`), `Veto1d` (`CoSync-EMA only`), `Veto1e` (`Drop-in SimBaV2 only`), `Veto1f` (`BRO Reset`), `Veto1h` (`Model-Free SimBaV2`), and `SyncSphere-WM`.
  - **Hard KILL Gates (Stage-0a)**: STOP immediately if:
    (a) Vanilla `TD-MPC2` already scales cleanly from `UTD=1 -> 4 -> 8` without collapse or plasticity loss (no real headroom: `SyncSphere-WM` gain over `B1` `< +10%` DMC return AND `< +8 pp` MW SR); OR
    (b) `Veto1a` (`1-Line AdamW/WD/tau`), `Veto1b` (`MAD-TD WM_UTD=1`), `Veto1d` (`CoSync-EMA only`), or `Veto1e` (`Drop-in SimBaV2 only`) matches or beats `SyncSphere-WM` within `5%` relative return / `5 pp` SR across both tasks; OR
    (c) `SyncSphere-WM` fails to beat `Veto1h` (Model-Free `SimBaV2` @ matched UTD) on at least one of the two tasks and on overall mean; OR
    (d) End-to-end wall-clock exceeds `1.20x` vanilla `TD-MPC2` at matched UTD.
- **Stage-0b Core Validation (`<= 5.0 GPUh`, `probe_seeds=[101, 102, 103]`)**: Expand to 4 harder tasks (`dog-run`, `acrobot-swingup`, `assembly-v3`, `pick-place-v3`), run `H=0` vs `H=3` & `MRS.Q` factorial + `Muon` (`Veto1g`) + 4-task continual `MetaWorld-v3` plasticity chain. Hard PASS: `>= +12%` DMC return AND `>= +10 pp` MW SR over EVERY single-component ablation and `MAD-TD AsymUTD`, plus positive planning lift (`H=3 > H=0`) and `>= +15 pp` final-task continual plasticity over vanilla `TD-MPC2`.
- **Tier-1 / Tier-2 Confirm (`<= 14.0 GPUh`, locked `holdout_seeds=[201, 202, 203, 204, 205]`)**: Full 5-seed confirmation across 5 `DMControl-Hard` tasks, 6 `MetaWorld-v3` tasks, continual shift suite, and cross-backbone Visual `R2-Dreamer` (`train_ratio 1x -> 4x -> 8x`).

---

## 4. Dual-Path Novelty Audit & ICML Main-Track Peer Anchor Summary
- **Dual-Path Novelty Verdict**: `YELLOW` (`0 RED`; Retriever A: `YELLOW`, Retriever B: `YELLOW`; 38 independent queries across Q1–Q5; 24/24 arXiv IDs G36-verified verbatim; 66,663-paper `P-Accept-4.2` corpus incl. 10,876 ICLR 2027 papers scanned with 0 direct collisions; `openreview_attribution_clean=true`; strictly zero `arXiv:2612.*`).
- **ICML Peer Similarity (`G42`)**: Validated via `run_p_accept_gate.py search-peers --venue ICML --top 10 --track main` (**ICML 2026 accepted peers: `top-10 mean_sim=0.217` >= `0.20`, `position_anchors=0/10`**; top peers include `DDP-WM` 0.288, `Policy-Driven World Model Adaptation` 0.252, `The Surprising Difficulty of Search in MBRL` 0.226, `Prioritized Model Experience Replay` 0.196).
- **Engineering Assertions**: `torch.float32` (`allow_tf32=False`), `assert_zero_t0_leakage(atol=1e-6)`, `assert_arm_parity` (5 keys), disjoint `probe_seeds=[101,102,103]` vs `holdout_seeds=[201..205]`, all arms on identical physical GPU (`G12`), `metaworld 3.1.2` `-v3` only.
