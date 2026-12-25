# AR104-04 (`Coherent-MBRL`): Breaking Rectangularity Collapse in Deep Model-Based RL via World-Coupled Critics and World-Simplex Mirror Descent

- **Date**: `2026-12-25` | **Lane**: `AR104` (`wm_rl_planning`) | **Target Venue**: `ICML 2027 Main Track`
- **Novelty Audit Verdict**: `YELLOW` (Dual-path zero-shared-context S1/S2 red-team audit, 20 queries Q1–Q5, **0 RED collisions**, `ICML 2026 top-10 peer_mean_sim = 0.228`, `0/10` position anchors, **0 G40 low-similarity warning**).
- **Strict Scope & Dedup Clearance**: 100% orthogonal to all local active lines (`NV501-11`, `NV502-07`, `NV504-09/10`, `NV505-06/08`), PR #69 (`ValAlign-Dreamer`, `PhysCompile-JWM`, `SplitGrad-BMPC`, `CS-FAS`), PR #68, and all 8 remote lanes (`AR101`–`AR108`, including `AR104-01 KernelOp-WM`, `AR104-02 CertVeto-RL`, tombstoned `AR104-03 PolarCF-WM`, and 0-GPU dropped `OccProj-FB`). Zero maps/navigation/mazes, zero dexterous hands/tactile, zero VLA/BC/SFT/action-chunk/flow·diffusion action heads, zero 3B+ models, zero `arXiv:2612.*` citations, strictly $\le 2$ public benchmarks.

---

## 1. Core Scientific Problem & Analytical Theorems

### 1.1 Implicit $(s,a)$-Rectangularity Collapse in Deep Pessimistic & Robust MBRL
In deep offline and robust model-based RL, epistemic uncertainty over the **single, fixed true environment dynamics** $P^\star$ is represented by a learned $M$-member probabilistic world-model ensemble $\mathcal{M} = \{(\hat{P}_1, \hat{r}_1), \dots, (\hat{P}_M, \hat{r}_M)\}$. Yet almost every modern pessimistic or robust deep MBRL method—`MOPO` (`arXiv:2005.13239`), `MOReL` (`arXiv:2005.05951`), `RAMBO` (`arXiv:2204.12581`), `PMDB` (`arXiv:2210.06692`, per-step Boltzmann dynamics-belief sampling), `CBOP` (`arXiv:2210.03802`), `MOBILE` (ICML 2023), and `ROMI` (`OpenReview:yxx6XiXwx2`, ICLR 2026)—collapses the ensemble into a **single shared critic** $Q_{\text{rect}}(s,a)$ backed up by an **$(s,a)$-rectangular operator**:
$$(\mathcal{T}_{\text{rect}}^\pi Q)(s,a) = \hat{r}(s,a) + \gamma \min_{m \in [M]} \mathbb{E}_{s' \sim \hat{P}_m(\cdot|s,a)}\big[Q(s', \pi(s'))\big] \quad \Big(\text{or } \mathbb{E}_m[\hat{\mathcal{T}}_m Q] - \beta\,\mathrm{Std}_m(\hat{\mathcal{T}}_m Q)\Big).$$

This creates **three coupled pathologies**:
1. **Temporal Rectangularity ("Twin-Physics Adversary")**: Applying $\min_m$ (or per-step $-\beta\sigma$ / per-step Boltzmann sampling in `PMDB`) independently at every $(s_t, a_t)$ inside the Bellman backup grants an unphysical adversary the power to **switch physical worlds mid-trajectory** (e.g., heavy mass while lifting, light mass while braking, reversed friction upon landing). Epistemic uncertainty $\Delta$ that cancels or stays bounded in every fixed physical world compounds into an $\Omega(\frac{\Delta}{1-\gamma})$ phantom penalty, forcing brittle per-task tuning of $\beta$.
2. **Spatial Rectangularity (Residual Collapse of Pointwise-Min Critics)**: Even if we train $M$ separate world-coupled critics $Q_1^\pi, \dots, Q_M^\pi$ ($Q_m^\pi = \mathcal{T}_{\hat{P}_m}^\pi Q_m^\pi$) and update the actor via 2-line pointwise minimization $\max_\pi \mathbb{E}_s[\min_m Q_m^\pi(s, \pi(s))]$, the adversary can still switch worlds across different states $s_A \neq s_B$ along the visitation distribution.
3. **Non-Smooth Ridge Chattering vs. Risk-Neutral Exposure**: Optimizing exact closed-form hard worst-case / hard-CVaR $\min_{\lambda \in \Delta_\alpha^{M-1}} \sum_m \lambda_m J_m(\pi)$ at every actor step switches discontinuously between worlds at any tradeoff ridge $J_{m_1}(\pi) = J_{m_2}(\pi)$, causing off-policy actor oscillation; conversely, risk-neutral Bayesian averaging (`NEUBAY`, ICML 2026 `NHu6haXTM9`, or uniform $\lambda_m \equiv 1/M$) lets a single optimistically hallucinating OOD world drag up the average and fails on tail-physics shifts.

### 1.2 Exact Hierarchy Theorem & Rectangularity Collapse Gap
For any policy $\pi$ and fixed world ensemble $\mathcal{M} = \{(\hat{P}_m, \hat{r}_m)\}_{m=1}^M$, define the **world-coherent** value $J_m(\pi) = \mathbb{E}_{s_0\sim\rho_0}[V_m^\pi(s_0)]$ where $V_m^\pi$ is the exact fixed point inside world $m$, and define the **World-Coherent CVaR Objective** at risk level $\alpha \in [1/M, 1]$:
$$J_{\text{coh},\alpha}(\pi) \triangleq \min_{\lambda \in \Delta_\alpha^{M-1}} \sum_{m=1}^M \lambda_m \, J_m(\pi), \qquad \Delta_\alpha^{M-1} = \Big\{\lambda \in \mathbb{R}_+^M : \sum_{m=1}^M \lambda_m = 1,\; \lambda_m \le \frac{1}{\alpha M}\Big\}.$$
- **Theorem 1 (Strict Rectangularity Ordering & $\Omega(\Delta/(1-\gamma))$ Collapse Gap)**: For every policy $\pi$ (at worst-case $\alpha = 1/M$):
  $$J_{\text{rect}}(\pi) \;\le\; J_{\text{pointwise}}(\pi) \;\le\; J_{\text{coh}}(\pi), \qquad \Delta_{\text{rect}}(\pi) \triangleq J_{\text{coh}}(\pi) - J_{\text{rect}}(\pi) \ge 0.$$
  On an explicit 2-world coupled-transition MDP (and continuous coupled-parameter LQR/pendulum), a universally dominant policy $\pi_{\text{dyn}}$ achieves $J_1(\pi_{\text{dyn}}) = J_2(\pi_{\text{dyn}}) = R_{\text{high}}$, yet $J_{\text{rect}}(\pi_{\text{dyn}}) = 0$ (gap growing as $\Omega(\Delta/(1-\gamma))$), causing $(s,a)$-rectangular backups to reject $\pi_{\text{dyn}}$ in favor of a timid fallback $\pi_{\text{timid}}$.
- **Theorem 2 (Preserved Non-Rectangular OOD Protection)**: If a policy $\pi$ exploits an OOD hallucination that succeeds in optimistic worlds but crashes in any $\alpha$-fraction of consistent posterior worlds (diverse via bootstrap + randomized priors), then $J_m(\pi)$ collapses across the entire trajectory of those worlds, and $\min_{\lambda \in \Delta_\alpha^{M-1}} \sum_m \lambda_m J_m(\pi)$ blocks OOD exploitation **without** subtracting phantom per-step penalties along in-distribution or coherent-uncertainty trajectories.
- **Theorem 3 (Exact Non-Rectangular Policy Gradient & Anti-Chattering Mirror Descent)**: For fixed $\lambda \in \Delta_\alpha^{M-1}$, the exact policy gradient of $\sum_m \lambda_m J_m(\pi_\phi)$ weights each world-coupled critic $Q_m^{\pi_\phi}$ by **both** $\lambda_m$ and world $m$'s own discounted occupancy $d_{\hat{P}_m}^{\pi_\phi}$:
  $$\nabla_\phi \Big(\sum_{m=1}^M \lambda_m J_m(\pi_\phi)\Big) = \sum_{m=1}^M \lambda_m \, \mathbb{E}_{s \sim d_{\hat{P}_m}^{\pi_\phi}}\Big[\nabla_\phi Q_m^{\pi_\phi}(s, \pi_\phi(s))\Big].$$
  Updating $\lambda$ via stateful entropic mirror descent (CVaR-capped Hedge) achieves $O(1/\sqrt{T})$ no-regret dual tracking and eliminates discontinuous ridge chattering when two physical worlds tie.

---

## 2. Algorithm: `Coherent-MBRL`

1. **Diverse World-Model Ensemble (Frozen & Shared Across Policy-Optimization Arms)**:
   Train $M=7$ probabilistic Gaussian dynamics-reward models $\{(\hat{P}_m, \hat{r}_m)\}_{m=1}^M$ on the static offline dataset $\mathcal{D}$ using bootstrap resampling + lightweight Osband randomized prior functions (guaranteeing genuine epistemic diversity outside $\mathcal{D}$ without any hand-tuned reward penalty).
2. **Strictly Segregated Rollout Buffers & World-Coupled Critics (Eliminating Temporal Rectangularity)**:
   - Roll out policy $\pi_\phi$ for horizon $H=5$ inside **each** world $\hat{P}_m$ separately, writing into $M$ strictly segregated model buffers $\mathcal{B}_1, \dots, \mathcal{B}_M$.
   - Maintain $M$ vectorized world-coupled Twin-Q critics $\{(Q_{m,1}, Q_{m,2})\}_{m=1}^M$ (`EnsembleLinear`, <1.25× wall-clock of standard 2-Q SAC).
   - Update critic $m$ strictly on real data $\mathcal{D}$ plus **its own** coherent world rollouts $\mathcal{B}_m$ (ratio $\rho_{\text{real}} = 0.5$):
     $$\mathcal{L}(Q_m) = \mathbb{E}_{(s,a,r,s') \sim \rho_{\text{real}}\mathcal{D} + (1-\rho_{\text{real}})\mathcal{B}_m}\Big[\big(Q_{m,j}(s,a) - (r + \gamma \min_{l \in \{1,2\}} \bar{Q}_{m,l}(s', a'))\big)^2\Big].$$
     **Zero cross-world $\min_{m'}$ inside Bellman backups; zero per-step $-\beta\sigma$ penalty.** (Within-world Twin-Q controls standard function-approximation overestimation identically across ALL arms.)
   - *Pre-registered Stage-0a/0b OOD Guardrail Diagnosis*: On narrow-support offline datasets (e.g., `D4RL hopper-medium`, `walker2d-medium`), we directly audit whether pure bootstrap + randomized priors prevent shared-bias OOD blowup; we also pre-register a clean **Trajectory-Level Support-Truncated** variant (`Coherent-MBRL-Trunc`, terminating rollouts only upon extreme trajectory-level OOD divergence without subtracting per-step reward penalties) as a transparent diagnostic arm rather than blindly assuming zero-penalty never blows up.
3. **Global World-Simplex CVaR-Capped Hedge Actor (Eliminating Spatial Rectangularity & Chattering)**:
   - Estimate each world's episode-coherent value on initial states $s_0 \sim \mathcal{D}_0$: $\hat{J}_m(\pi_\phi) = \mathbb{E}_{s_0 \sim \mathcal{D}_0}[\min_l Q_{m,l}(s_0, \pi_\phi(s_0))]$.
   - Compute scale-invariant z-normalized scores $\tilde{J}_m = (\hat{J}_m - \bar{J})/(\sigma_J + \epsilon)$ and update $\lambda \in \Delta_\alpha^{M-1}$ via exact $O(M \log M)$ KL-projection (Bregman projection onto capped simplex, single global risk level $\alpha = 0.25$ across all tasks, zero per-task $\beta$ retuning):
     $$\lambda^{(k+1)} = \Pi_{\Delta_\alpha^{M-1}}^{\mathrm{KL}}\!\Big(\lambda^{(k)} \odot \exp(-\eta_\lambda \tilde{J}^{(k)})\Big).$$
   - Update Markovian stochastic SAC actor $\pi_\phi$ along the world-occupancy-weighted saddle-point gradient:
     $$\mathcal{L}(\pi_\phi) = -\sum_{m=1}^M \lambda_m^{(k)} \, \mathbb{E}_{s \sim \rho_{\text{real}}\mathcal{D} + (1-\rho_{\text{real}})\mathcal{B}_m}\Big[\min_{l\in\{1,2\}} Q_{m,l}(s, \pi_\phi(s)) - \tau \log \pi_\phi(a|s)\Big].$$

---

## 3. Killer Veto-1 Baselines & Surgical Disentanglement Matrix

Every ensemble-critic arm shares the **exact same frozen $M=7$ world-model ensemble**, identical within-world Twin-Q, identical replay budgets, and identical GPU hardware:
1. **`(s,a)`-Rectangular Shared-Critic Baselines (Testing Temporal Rectangularity)**:
   - **`MOBILE`** (Sun et al., ICML 2023) — per-step Model-Bellman Inconsistency penalty $-\beta \mathrm{Std}_m(\hat{\mathcal{T}}_m Q)$ (tested at BOTH single global $\beta$ AND oracle per-task tuned $\beta$);
   - **`MOPO`** (`arXiv:2005.13239`, NeurIPS 2020) — per-step state-std reward penalty;
   - **`PMDB`** (`arXiv:2210.06692`, NeurIPS 2022) — per-step Boltzmann dynamics-belief sampling into shared critic;
   - **`Pure Min-Next Bellman`** — $r + \gamma \min_m Q(\hat{s}'_m, a')$ (direct worst-case $(s,a)$-rectangular backup).
2. **Three 2-to-3 Line World-Coupled Veto-1 Ablations (Preventing Any Redundancy Claim)**:
   - **`Pointwise-Min WC`** ($\max_\pi \mathbb{E}_s[\min_m Q_m(s, \pi(s))]$) — isolates **spatial non-rectangularity** (world-simplex $\lambda$ vs state-wise $\min_m$);
   - **`Uniform-WC`** ($\lambda_m \equiv 1/M$, Markovian `NEUBAY`-style risk-neutral averaging) — isolates **CVaR-simplex protection** against tail-physics failures and optimistic OOD worlds;
   - **`Hard-CVaR WC`** (exact closed-form sorting of $\hat{J}_1,\dots,\hat{J}_M$ per step, no Hedge state) — isolates **stateful Hedge anti-chattering stabilization**.
3. **Adversarial / Trajectory-Level Robust SOTA (ICML 2026 + Classical)**:
   - **`RAMBO`** (`arXiv:2204.12581`, NeurIPS 2022) & **`ROMBRL`-style Stackelberg adversarial world-model adaptation** (`OpenReview:eB5i7caric`, ICML 2026);
   - **`EPOpt`** (`arXiv:1610.01283`, ICLR 2017) on coupled-dynamics robust control (measuring sample efficiency of off-policy world-coupled critics vs on-policy MC CVaR).

---

## 4. Experimental Contract (Stage-0a Microscope → Stage-0b Duel → Tier-1/2 Confirmation)

### 4.1 Strictly $\le 2$ Public Benchmarks (Zero Maps/Mazes, Zero 0%-Floor Deadzones)
1. **Benchmark 1 — `MuJoCo / D4RL Continuous Control` (`HalfCheetah`, `Hopper`, `Walker2d`, `Ant`)**:
   - *Track 1 (Standard Offline MBRL)*: `medium`, `medium-replay`, `random` datasets — evaluating mean normalized score **with zero per-task $\beta$ retuning** (plus direct comparison to per-task oracle-tuned `MOBILE`/`PMDB`) and measuring OOD value-explosion rate.
   - *Track 2 (Coupled-Parameter Robust MBRL)*: Training offline datasets generated under heterogeneous/partial dynamics coverage, evaluated on a held-out grid of episode-fixed physical parameter perturbations ($\pm 40\%$–$\pm 60\%$ torso mass, friction, joint damping, actuator gain), reporting **Worst-20% CVaR Return**, **Worst-World Return**, and **Nominal Mean Return**.
2. **Benchmark 2 — `MetaWorld 3D Contact Manipulation` (`push-v2`, `drawer-open-v2`, `door-open-v2`, `pick-place-v2`)**:
   - Limited-coverage offline datasets + held-out episode-fixed object mass / surface friction / contact-stiffness perturbations, reporting **Worst-20% CVaR Success Rate** and **Nominal Success Rate**.

### 4.2 Stage-0a Microscope Probe (`<= 1.0 GPUh`, `probe_seeds=[101, 102, 103]`)
1. **Analytical Proof Verification (2-World Coupled MDP + Continuous Coupled-Parameter LQR/Pendulum)**:
   - Quantify exact $\Delta_{\text{rect}}(\pi) = J_{\text{coh}}(\pi) - J_{\text{rect}}(\pi)$ vs $\gamma \in \{0.9, 0.95, 0.99\}$;
   - Verify spatial rectangularity gap (`Global Simplex` vs `Pointwise-Min WC`);
   - Verify ridge-oscillation chattering (`Stateful Hedge` vs `Hard-CVaR WC` actor gradient variance & worst-world convergence).
2. **MuJoCo Deep Microscope (`Hopper-medium`, `Walker2d-medium` Offline + `HalfCheetah/Hopper` Coupled-Physics Shift)**:
   - Measure live $\Delta_{\text{rect}}(\pi)$ on the frozen $M=7$ neural world-model ensemble;
   - Stress-test S1's OOD shared-bias failure mode on narrow `hopper-medium` (measuring predicted $Q_m$ vs true Monte-Carlo return for `Coherent-MBRL`, `Coherent-MBRL-Trunc`, `Uniform-WC`, `MOBILE`, `PMDB`);
   - **Hard Stage-0a STOP**: Stop immediately if $\Delta_{\text{rect}}$ is $<5\%$, OR if `Coherent-MBRL` suffers unrecoverable shared-bias OOD explosion ($>25\%$ below `MOBILE`), OR if `Uniform-WC` ($\lambda=1/M$) matches `Coherent-MBRL` within $3\%$ on worst-world CVaR-20% AND OOD stress.

### 4.3 Stage-0b Prototype Duel (`<= 2.5 GPUh`, `probe_seeds=[101, 102, 103]`)
- Full head-to-head across all 4 model families (7 arms) on 2 MuJoCo tasks (Offline + Coupled-Dynamics) + 2 MetaWorld tasks (`push-v2`, `drawer-open-v2`), with single global $\alpha=0.25$ and frozen ensemble parity.
- **Hard Stage-0b PASS**: Beat ALL of (`MOBILE` global-$\beta$, `PMDB`, `Pointwise-Min WC`, `Uniform-WC`, `Hard-CVaR WC`, `RAMBO/ROMBRL`) by $\ge +10\%$ on coupled-dynamics Worst-20% CVaR return AND match/beat best tuned baseline on nominal offline mean return (within $2\%$ of oracle-$\beta$ `MOBILE`, $\ge +5\%$ over global-$\beta$ `MOBILE`) with zero shared-bias critic blowup.

### 4.4 Planned Main-Paper Figure & Table Slots (5 Slots)
- **Fig. 1 (Mechanism & Analytical Microscope)**: Left: Temporal vs. Spatial Rectangularity Collapse geometry ("Twin-Physics Adversary" vs. World-Coupled Simplex); Right: Exact $\Delta_{\text{rect}}(\pi)$ scaling with $\gamma$ and `Stateful Hedge` vs. `Hard-CVaR` ridge-convergence traces.
- **Table 1 (Main Benchmark Comparison)**: `MuJoCo/D4RL` (Offline Track 1 + Coupled-Dynamics Track 2) & `MetaWorld` (4 contact manipulation tasks), `holdout_seeds=[201..205]`, mean $\pm$ 95% bootstrap CI across all 8 baselines (including ICML 2026 `ROMBRL` & `NEUBAY`-style baselines).
- **Fig. 2 (Direct Mechanism Probe)**: Measured $\Delta_{\text{rect}}(\pi)$ across training, true-MC vs. predicted $Q_m$ calibration (proving zero OOD blowup), and per-world Hedge simplex trajectory $\lambda^{(k)}$ tracking true failure-prone physical worlds.
- **Fig. 3 (Orthogonal Scaling & Sensitivity Axes)**: (a) Coupling/perturbation severity ladder ($\pm 0\% \to \pm 60\%$ physical shift) showing widening scissor-gap over `MOBILE`/`PMDB`/`Uniform-WC`; (b) Hyperparameter robustness curve (`Coherent-MBRL` single $\alpha=0.25$ vs. `MOBILE`/`MOPO` brittle $\beta \in [0.1, 5.0]$ sweep).
- **Table 2 (Surgical Factorial Ablation)**: Clean 4-row knife-edge ablation (`Shared-Q Rectangular` → `+World-Coupled Q_m (Pointwise-Min)` → `+Global Simplex (Hard-CVaR)` → `+Stateful Hedge + World-Occupancy PG`, plus $M \in \{3, 5, 7, 10\}$ and $\alpha \in \{1/M, 0.25, 0.5, 1.0\}$).

### 4.5 Mandatory Engineering & Audit Assertions
- `torch.float32`, `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`.
- `assert_zero_t0_leakage(atol=1e-6)`: strict separation of offline training transitions from test dynamics realizations; SHA-256 initial-state & test-parameter fingerprinting across all arms.
- `assert_arm_parity` across all 5 keys (`ensemble_ckpt_sha`, `rollout_budget`, `gradient_steps`, `twin_q_arch`, `eval_seeds_sha`), all arms on identical physical GPU model.
- OpenReview attribution strictly verified (`YAXalaMD3x` marked `Under Review — NOT accepted`; zero `arXiv:2612.*` references).
