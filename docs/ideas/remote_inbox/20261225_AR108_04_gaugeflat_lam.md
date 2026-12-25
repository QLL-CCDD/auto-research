# AR108-04 Research Blueprint: GaugeFlat-LAM — Parallel-Transport Identifiability for Action-Free Continuous Latent Action World Models

- **Idea ID**: `AR108-04`
- **Lane / Track**: `AR108` (`pure_world_model`) — **ICML 2027 Main Track** (`peer_mean_sim = 0.378`, `position_anchors = 0/10`, highest ICML 2026 peer alignment across `AR108`)
- **Date**: `2026-12-25`
- **Novelty Audit Verdict**: **`YELLOW` (0 `RED` collisions across 26 queries: 18 independent zero-shared-context web queries across Q1–Q5 + 8 `g2` prefetch/P-Accept queries + firsthand `.tex` verification of 11 core papers)**
- **Strict Orthogonality Verification**:
  - Local `master_idea_ledger.json` & all active remote lanes (`AR101–AR108`) have **`0` Latent Action World Model (LAM)** ideas (`TOTAL_LOCAL_LAM_HITS = 0`).
  - 100% orthogonal to `AR108-01` (`AC-SWM`, action-supervised distractor CMI), `AR108-02` (`MarkovFlow-WM`, honestly stopped normalizing flow WM), `AR108-03` (`KrylovBWM`, action-supervised underactuated bilinear Krylov inversion), `AR104` (`CertVeto-RL`, `Coherent-MBRL`, stopped `KernelOp-WM`/`PolarCF-WM`), and `AR103` (`FME-NO`, `PhysNG`).
  - **Hard Red-Line Compliance**: Strictly **ZERO** navigation/maze tasks (no `TwoRoom`, no `pointmaze`, no `antmaze`), **ZERO** RL/VLA/BC/SFT/diffusion-flow action heads, **ZERO** dexterous hand/tactile/wearable tasks, **ZERO** `3B+` models, and **ZERO** Dec 2026 concurrent preprints (`arXiv:2612.*`).

---

## 0. Transparent Log of 0-GPU Rejected Wave 4 Candidates (Zero Wasted Compute)

Before locking `AR108-04`, we audited and stopped **3 alternative directions at 0.00 GPUh**:
1. **Occluded Permutation / Object-Permanence Memory WM (`Video Shell Game`, ICLR 2027 `10hgMQcDFl`)**: Rejected — overlaps local tombstone `NV503-02` (`Slot-Keyed Memory`) and already solved by `KLA` (`2602.10743`) & `ELMUR` (`2510.07151`).
2. **Surprise-Gated / Uncertainty-Gated Recurrent World Model (`2611.34830`)**: Rejected — high Q1 collision risk against `RKN`/`KalmanNet`/`Titans` and vulnerable to `Veto-1` posterior readout / `R2-Dreamer`.
3. **In-Context / Test-Time Dynamics Adaptation WM (`LeMémoire 2611.38780`)**: Rejected — crowded Meta-RL / `CaDM` / `PEARL` prior art + local tombstone `NV501-13`.

We also checked every top LAM neighbor via **firsthand `.tex` forensics** to guarantee zero silent collisions:
- `GDLAM` (`arXiv:2609.26118`): "Group" refers to splitting the latent code into $N$ spatially-gated vector slots, **not** mathematical Lie groups or parallel transport (`0` hits of Lie/gauge/Jacobian/parallel transport in `.tex`).
- `CLAW` (`arXiv:2606.04130`): Uses a Gradient Reversal Layer (GRL) to prevent predicting $o_{t+1}$ from $u_t$ alone (marginal independence $I(U_t; Z_t) \to 0$). Our **Theorem 1** proves this has an exact blind spot under state-dependent orthogonal gauge twisting $u_t = R(z_t) a_t$ (`B3_CLAW_GRL_LAM` mandatory baseline).
- `TERRA` (`arXiv:2610.09509`): Anchors decoded frozen-DINOv2 **ambient feature increments** $\Delta F(F_{j,0}, u_i)$ across random recipient states (`EAT`). Our **Proposition 2** proves ambient-effect constancy fails whenever true control subspaces curve across the workspace or switch at contact (`B4_TERRA_EAT_LAM` mandatory baseline).
- `DeCurvEd` (`arXiv:2211.14573`, CVPR 2023): Pulls back Cartesian axes through a normalizing flow $f^{-1}\circ\psi_k^t\circ f$ for GAN image editing; does **not** optimize a Lie-bracket penalty on forward-dynamics action Jacobians (`0` world models / LAMs).
- `Gauge-Invariant Representation Holonomy` (`arXiv:2601.21653`): Post-hoc loop Procrustes diagnostic on static feature layers; **not** a training-time action-Jacobian parallel-transport regularizer.
- `LatentGauge` (ICLR 2027 submission, OpenReview `TkNfY4Odwy`): Inference-time planning-geometry adversarial attack on fixed action-supervised world models via measure-preserving radial maps; orthogonal to action-free LAM training-time identifiability.

---

## 1. Problem Formulation & First-Principles Motivation

Action-free **Latent Action World Models (LAMs)** learn an inverse dynamics model (IDM) $u_t = I_\psi(z_t, z_{t+1}) \in \mathbb{R}^m$ and forward dynamics model (FDM) $\hat{z}_{t+1} = F_\phi(z_t, u_t) \in \mathbb{R}^d$ purely from unlabeled observation sequences $\{o_1, \dots, o_T\}$, with **zero ground-truth action labels** during pretraining. While continuous latent actions $u_t \in \mathbb{R}^m$ substantially outperform discrete vector quantization (VQ) on continuous control (`Garrido, LeCun et al., arXiv:2601.05230`, ICML 2026; `CLAM, arXiv:2505.04999`), they suffer a foundational geometric breakdown explicitly noted as an open problem in `arXiv:2601.05230` (§6 & App. B):
> *"In practice, we find that the controller converges to a latent action that leads to no movement when not using past representations... Performing planning directly in latent action space is, to the best of our knowledge, an open problem that can be made worse depending on the geometry of the latent action space."*

We show that this breakdown is governed by a precise differential-geometric obstruction: **Continuous Action-Gauge Entanglement**.

### Theorem 1 (Continuous Action-Gauge Unidentifiability & Marginal-Independence Blind Spot)
Let $\mathcal{Z} \subset \mathbb{R}^d$ be a connected smooth state manifold, $a_t \in \mathbb{R}^m$ ($m \ge 2$) continuous actions with isotropic conditional law $p(a_t \mid z_t) = \mathcal{N}(0, \sigma^2 I_m)$ (or uniform on $S^{m-1}$, as in `CLAW 2606.04130`), and $z_{t+1} = F^*(z_t, a_t)$ smooth dynamics with full-rank action Jacobian $J_a^*(z) = \partial F^*(z, 0)/\partial a \in \mathbb{R}^{d \times m}$.
1. **Path-Connected Gauge Equivalence**: Unlike discrete LAPO (`Lachapelle, arXiv:2510.01337`), where topological connectedness forbids smooth state-dependent switching within the discrete permutation group $S_k$, the continuous orthogonal group $SO(m)$ is path-connected. Hence, for **any** smooth state-dependent rotation field $R: \mathcal{Z} \to O(m)$, the twisted LAM $\tilde{I}(z_t, z_{t+1}) = R(z_t) a_t$ and $\tilde{F}(z_t, u) = F^*(z_t, R(z_t)^\top u)$ achieves:
   - Exact **zero** 1-step and multi-step prediction error;
   - Exact **zero** mutual information $I(\tilde{U}_t; Z_t) \equiv 0$ (passing both `SIGReg(u_t)` / Gaussian KL and `CLAW`'s adversarial GRL objective with zero penalty!);
   - Globally smooth IDM and FDM maps.
2. **Probing & State-Free Calibration Collapse**: Whenever $\mathbb{E}_{z \sim \rho}[R(z)] = \mathbf{0}$ (e.g., a single full $SO(2)$ rotation over an angular coordinate), $\mathbb{E}[a_t \tilde{u}_t^\top] = \sigma^2 \mathbb{E}_z[R(z)^\top] = \mathbf{0}$, so the optimal global linear probe satisfies:
   $$R^2_{\mathrm{lin}}(\tilde{u}_t \to a_t) = 0, \qquad R^2_{\mathrm{cond}}([z_t, \tilde{u}_t] \to a_t) = 1 \implies \Delta R^2_{\mathrm{gauge}} := R^2_{\mathrm{cond}} - R^2_{\mathrm{lin}} = 1.0,$$
   and any state-free linear calibration $u = W a + b$ incurs first-order rollout error $\ge \mathbb{E}[\|J_a^*(z) a\|^2]$ (no better than zero-action drift).

### Proposition 2 (Ambient-Effect Constancy Obstruction of Additive & Effect-Anchored LAMs)
Restricting the forward transition to a state-independent additive frame $F(z, u) = f_0(z) + B u$ (`Veto-1a`) or enforcing zero-loss ambient feature-increment alignment across random recipient states (`TERRA-EAT`, `arXiv:2610.09509`: $\Delta F(z', u) \parallel \Delta F(z, u)$) forces $\operatorname{col}(J_u(z)) \equiv \operatorname{col}(B)$ globally (zero Grassmannian bending). By the Eckart-Young-Mirsky theorem applied to $\Sigma_J := \mathbb{E}_z[J_a^*(z) J_a^*(z)^\top]$, whenever the true control tangent subspace bends across states (inevitable in frozen VFM representations like `DINOv2` or during free-space $\leftrightarrow$ contact switching in manipulation), every globally constant-subspace LAM suffers the irreducible prediction error lower bound:
$$\inf_{B \in \mathbb{R}^{d \times m}} \mathbb{E}_{z, a}\!\left[\|J_a^*(z) a - B u(z, a)\|_2^2\right] \;\ge\; \sigma^2 \sum_{k=m+1}^{d} \lambda_k(\Sigma_J) \;>\; 0.$$
*(Note: While an unconstrained from-scratch encoder on a free-space Lagrangian system can theoretically flatten $J_a(z) \equiv B$ via canonical momentum coordinates $\phi(q, v) = \psi(q) + \frac{1}{\Delta t} B M(q) v$, this flattening is strictly impossible in both **(Regime A)** frozen VFM representations and **(Regime B)** contact-rich manipulation where free-space vs. object-pushing switches $\operatorname{col}(J_a^*(z))$ across state subspaces.)*

---

## 2. Method: `GaugeFlat-LAM`

We parameterize a control-affine continuous forward world model (matching continuous-time Euler-Lagrange & kinematic manipulator structure):
$$\hat{z}_{t+1} = F_\phi(z_t, u_t) = f_0(z_t) + J_\phi(z_t)\, u_t, \qquad u_t = I_\psi(z_t, z_{t+1}) \in \mathbb{R}^m,$$
where $f_0: \mathbb{R}^d \to \mathbb{R}^d$ is a nonlinear drift MLP and $J_\phi: \mathbb{R}^d \to \mathbb{R}^{d \times m}$ outputs the $m$ control vector fields $J_\phi(z) = [V_1(z), \dots, V_m(z)]$ in **one single forward pass** (with an optional zero-linear-term nonlinear residual $r_\phi(z, u)$ tested in ablations).

We regularize the emergent action-frame bundle $J_\phi(z)$ using **two mathematically complementary, scale-invariant, strictly label-free geometric operators** evaluated on **detached states** $\bar{z}_t = \operatorname{sg}[z_t], \bar{z}_{t+1} = \operatorname{sg}[z_{t+1}]$ (preventing encoder step-shrinkage shortcuts and ensuring identical behavior across frozen VFM and from-scratch pixel encoders):

### Operator 1: Scale-Invariant Symmetric Parallel-Transport Connection Flatness ($\mathcal{L}_{\mathrm{PT}}$)
Along each observed transition $(\bar{z}_t, \bar{z}_{t+1})$, define the Tikhonov-damped affine parallel-transport connection matrix mapping the control frame at $\bar{z}_{t+1}$ into the tangent basis at $\bar{z}_t$:
$$G_t := J_\phi(\bar{z}_t)^\top J_\phi(\bar{z}_t), \qquad \gamma_t := \varepsilon_J \frac{\operatorname{tr}(G_t)}{m} + 10^{-6}, \qquad C_{t \to t+1} := \big(G_t + \gamma_t I_m\big)^{-1} J_\phi(\bar{z}_t)^\top J_\phi(\bar{z}_{t+1}) \in \mathbb{R}^{m \times m}.$$
With $\bar{c}(C) := \frac{1}{m}\operatorname{tr}(C)$, we minimize the **symmetric, 0-homogeneous, contact-robust Huber-Charbonnier connection flatness loss**:
$$\mathcal{L}_{\mathrm{conn}}(C) := \rho_\delta\!\left(\frac{\|C - \bar{c}(C)\, I_m\|_F^2}{\bar{c}(C)^2 + \varepsilon_c}\right) + \max\!\big(0,\; \tau - \bar{c}(C)\big)^2, \qquad \mathcal{L}_{\mathrm{PT}}(\bar{z}_t, \bar{z}_{t+1}) := \frac{1}{2}\Big(\mathcal{L}_{\mathrm{conn}}(C_{t \to t+1}) + \mathcal{L}_{\mathrm{conn}}(C_{t+1 \to t})\Big),$$
where $\rho_\delta(s) = \sqrt{s + \delta^2} - \delta$ ($\delta = 0.05$, $\varepsilon_J = 0.05$, $\varepsilon_c = 10^{-2}$, $\tau = 0.5$).

**Exact Geometric Properties**:
- **Permits Curved Grassmannian Bending**: If $\operatorname{col}(J_\phi(z))$ bends orthogonally by angle $\theta$ along a curved visual manifold ($J_{t+1} = U_t \cos\theta + V_t \sin\theta$, $U_t^\top V_t = 0$), then $C_{t \to t+1} = C_{t+1 \to t} = (\cos\theta) I_m$, giving **identically zero** off-trace penalty $\|C - \bar{c}I_m\|_F = 0$! On anisotropic bending ($\theta_1 \neq \theta_2$), $|\cos\theta_1 - \cos\theta_2|^2 = O(\Delta t^4)$ whereas in-frame gauge rotation $R_t R_{t+1}^\top = I_m + \Delta t\,\Omega$ is $O(\Delta t^2)$ ($\sim 10^4\times$ larger!).
- **Kills $SO(m)$ Rotations, $SL(m)$ Shears, and Sign Flips ($m=1$ included!)**: Under $u_t = T(z_t) a_t$, $C_{t \to t+1} \approx T(z_t) T(z_{t+1})^{-1}$. Symmetrization prevents asymmetric norm-inflation cheats (inflating $\bar{c}_{t \to t+1}$ forces $\bar{c}_{t+1 \to t} < \tau$), and $\max(0, \tau - \bar{c})^2$ eliminates discrete $O(m) \setminus SO(m)$ sign flips even for $m=1$.
- **Contact Robustness**: Huber-Charbonnier $\rho_\delta$ keeps rare ($<5\%$) rank-1 contact-normal impulses linear instead of quadratic outliers (we also ablate skew-symmetric/polar-only `L_PT_rot`).
- **Exact Scale Invariance**: Rescaling $J_\phi \mapsto \alpha J_\phi$ cancels identically in both $C_{t\to t+1}$ and $\mathcal{L}_{\mathrm{conn}}$.

### Operator 2: Coordinate-Free Control-Field Lie-Bracket Involution ($\mathcal{L}_{\mathrm{Lie}}$)
For $m \ge 2$, compute the Lie brackets $[V_i, V_j](\bar{z}_t) = (D_z V_j(\bar{z}_t)) V_i(\bar{z}_t) - (D_z V_i(\bar{z}_t)) V_j(\bar{z}_t)$ across all $m$ control fields using **only $m$ forward-mode `torch.func.jvp` passes** through the lightweight MLP $J_\phi$ (2nd-order autograd total, $<0.5$ ms/batch on RTX PRO 6000):
$$\mathcal{L}_{\mathrm{Lie}}(\bar{z}_t) := \frac{1}{\binom{m}{2}} \sum_{1 \le i < j \le m} \frac{\big\|(D_z V_j) V_i - (D_z V_i) V_j\big\|_2^2}{\|V_i\|_2^2 \|V_j\|_2^2 + \varepsilon_0}, \qquad \varepsilon_0 = 10^{-4}\operatorname{sg}\!\big(\operatorname{mean}_k \|V_k\|_2^2\big)^2.$$

**Exact Geometric Properties & Complementarity with $\mathcal{L}_{\mathrm{PT}}$**:
- **True Physical Conservation**: For every continuous-time Lagrangian system ($\dot{q}=v, \dot{v}=M(q)^{-1}(-C(q,v)v - g(q) + B(q)a)$), $V_i(q, v) = (0, \Delta t M(q)^{-1} b_i(q))$ satisfies $[V_i, V_j] \equiv 0$ identically ($O(\Delta t^2)$ at finite $\Delta t$), and kinematic manipulators satisfy $[V_i, V_j] \equiv 0$ identically even at finite $\Delta t$. By pushforward naturality on embedded submanifolds, $[\phi_* V_i, \phi_* V_j] = \phi_* [V_i, V_j] \equiv 0$ under **any** smooth nonlinear visual encoder $\phi$!
- **Per-Column 0-Homogeneity**: Rescaling any single column $V_i \mapsto c_i V_i$ multiplies numerator and denominator by $c_i^2$ — **zero** radial gradient incentive to collapse or explode any action channel.
- **Strict Mathematical Complementarity**: In 2nd-order mechanical systems, position-only twists $R(q)$ survive $\mathcal{L}_{\mathrm{Lie}}$ (since $V_i$ has zero $q$-component) and are killed by $\mathcal{L}_{\mathrm{PT}}$ along drift $\dot{q}=v$; conversely, scalar conformal warps $T(z) = \alpha(z) W$ survive $\mathcal{L}_{\mathrm{PT}}$'s off-trace term and are killed by $\mathcal{L}_{\mathrm{Lie}}$ ($[\alpha^{-1} V_i^*, \alpha^{-1} V_j^*] = 0 \iff V_i^*(\ln\alpha) = 0\;\forall i$), AND $\mathcal{L}_{\mathrm{Lie}}$ operates pointwise at $\bar{z}_t$ with **zero temporal action-smoothness assumption**!

### Theorem 3 (Global Linear Action Identifiability)
Under full-rank control-affine dynamics $z_{t+1} = f_0(z_t) + J_a^*(z_t) a_t$ on connected $\mathcal{Z}$ with commuting control fields $[V_i^*, V_j^*]=0$, marginal anchor $\operatorname{Cov}(u_t) = I_m$ (`SIGReg(u_t)`), and zero 1-step prediction error ($J_\phi(z) T(z) = J_a^*(z)$):
1. First-order connection flatness $\mathcal{L}_{\mathrm{PT}} = O(\Delta t^4)$ along trajectory flows forces $\dot{T} T^{-1} = \gamma(z) I_m$, reducing $T(z)$ from $GL(m)$ to a scalar conformal field $T(z) = \alpha(z) W$ ($W \in GL(m)$ constant, $\alpha(z) > 0$).
2. For $m \ge 2$, $\mathcal{L}_{\mathrm{Lie}} = 0$ forces $V_i^*(\ln \alpha) \equiv 0\;\forall i$; under drift + control accessibility of $\mathcal{Z}$, $\alpha(z) \equiv \alpha_0$ is globally constant, yielding **$u_t = W a_t$ globally** ($R^2_{\mathrm{lin}}(u_t \to a_t) = 1.0$, $\Delta R^2_{\mathrm{gauge}} = 0$). *(Boundary note: at finite $\Delta t$ with anisotropic normal bending or variable inertia $M(q)^{-1}$, $\mathcal{L}_{\mathrm{PT}}$ recovers $T(z)$ up to bounded $O(\Delta t)$ curvature residual, explicitly measured in our experiments.)*

### Full Training Objective (Zero Action Labels!)
$$\mathcal{L}_{\mathrm{GaugeFlat}} = \underbrace{\|F_\phi(z_t, u_t) - \operatorname{sg}[z_{t+1}]\|_2^2}_{\text{1-step prediction}} + \lambda_{\mathrm{z}}\,\mathrm{SIGReg}(z_t)\,\mathbb{I}_{\text{Regime B}} + \lambda_u\,\mathrm{SIGReg}(u_t) + \lambda_{\mathrm{PT}}\,\mathcal{L}_{\mathrm{PT}}(\bar{z}_t, \bar{z}_{t+1}) + \lambda_{\mathrm{Lie}}\,\mathcal{L}_{\mathrm{Lie}}(\bar{z}_t).$$
*(Over-specified $m_{\text{latent}} = 2 m_{\text{true}}$ ablation applies soft column-energy weighting $w_k = \|V_k\|^2 / (\|V_k\|^2 + \delta_w)$ inside $\mathcal{L}_{\mathrm{PT}}$ so unused channels remain silent without inflating $(G_t + \gamma_t I)^{-1}$.)*

---

## 3. Experimental Protocol, Baselines & Steelman `Veto-1` Matrix

All experiments run on the identical physical GPU (**RTX PRO 6000 Blackwell 96 GiB**, `autodl-pro6000-1`, currently 100% idle) in **strict `torch.float32` (`allow_tf32=False`)**, with `assert_zero_action_label_leakage`, `assert_zero_t0_leakage(atol=1e-6)`, and `assert_arm_parity(5 keys)`.

### Two Strictly Non-Navigation Benchmark Suites (Pure WM Evaluation — ZERO BC/VLA/RL!)
1. **Suite 1 — Curved Continuous Physics (`DMControl` Pixels; Smooth Play vs. i.i.d. Random Actions $\rho=0$)**:
   - `Reacher-Hard` ($m=2$, high-curvature 2-link manifold), `CartPole-Swingup` ($m=1$, tests sign-flip elimination where $\mathcal{L}_{\mathrm{Lie}}$ is vacuous!), `Walker-Walk` ($m=6$, ground contact + high-DoF), `Cheetah-Run` ($m=6$).
   - Tested in **Regime A (Frozen `DINOv2-S/14`, $d=384$ — matching `FAIR 2601.05230` & `TERRA 2610.09509`)** and **Regime B (From-Scratch Pixel ViT-Tiny/Conv + `SIGReg(z)`, $d=192$ — matching `LeWM 2603.19312`)**.
2. **Suite 2 — Contact-Rich Visual Manipulation (`Push-T` $m=2$; `OGBench` Visual Manipulation `cube-single-play-v0`, `cube-double-play-v0`, `scene-play-v0` $m=5$)**:
   - **Strictly ZERO navigation/maze tasks** (`pointmaze`, `antmaze`, `TwoRoom` are permanently excluded!).
   - Evaluated **strictly as pure world models** (no BC/VLA/RL training):
     1. **Action-Gauge Identifiability**: Held-out $R^2_{\mathrm{lin}}(u_t \to a_t)$, nonlinear $R^2_{\mathrm{cond}}([z_t, u_t] \to a_t)$, and **Gauge Entanglement Gap** $\Delta R^2_{\mathrm{gauge}} = R^2_{\mathrm{cond}} - R^2_{\mathrm{lin}}$.
     2. **100-Shot State-Free Linear Calibration ($u = W a + b$ on FROZEN LAM FDM!)**: Fit ONLY a single global affine map $W \in \mathbb{R}^{m \times m}, b \in \mathbb{R}^m$ on 100 held-out transitions (freezing $E_\theta, I_\psi, F_\phi$), then measure:
        - Open-loop multi-step rollout faithfulness (`LRC_10`, `LRC_30` cosine/MSE against ground-truth future latents),
        - **Closed-loop visual CEM planning Success Rate / Normalized Return** in the calibrated frozen WM, contrasted against Oracle State-Conditioned MLP Calibration $(z, a) \mapsto u$ and 100% Action-Supervised Oracles!

### Complete 10-Arm Baseline & `Veto-1` Comparison Matrix (Matched Backbone & Compute Budget)
| Arm | Mechanism | Specific Hypothesis Tested |
|---|---|---|
| **`GaugeFlat-LAM` (Ours)** | Control-affine FDM + $\mathcal{L}_{\mathrm{PT}}$ + $\mathcal{L}_{\mathrm{Lie}}$ + `SIGReg(u)` | Breaks $GL(m)$ gauge while permitting Grassmannian bending & contact switching |
| `B1_Vanilla_ContLAM` | Continuous IDM + nonlinear FDM + `SIGReg(u)` (`FAIR 2601.05230` / `LAOM-Cont`) | Main continuous LAM baseline |
| `B2_VQ_LAM` | Discrete VQ codebook ($K=64/256$, `LAPO`/`Lachapelle 2510.01337`) | Quantization bottleneck vs continuous precision |
| `B3_CLAW_GRL_LAM` | Continuous LAM + GRL adversarial $z_{t+1}$ unpredictability (`CLAW 2606.04130`) | Directly tests **Theorem 1** ($I(U;Z)=0$ fails under $R(z_t)$!) |
| `B4_TERRA_EAT_LAM` | Continuous LAM + ambient cosine effect-anchored transport (`TERRA 2610.09509`) | Directly tests **Proposition 2** (ambient-effect constancy fails on curved/localized visual dynamics!) |
| `Veto1a_Additive_LAM` | State-independent additive FDM $f_0(z_t) + B u_t$ | Directly tests **Proposition 2** on frozen DINOv2 & from-scratch contact switching |
| `Veto1b_DeltaIDM_LAM` | State-free difference IDM $u_t = I_\psi(z_{t+1} - z_t)$ | Tests if blinding IDM to $z_t$ suffices on curved manifolds |
| `Veto1c_TempSmooth_LAM` | Continuous LAM + $\lambda \|u_{t+1} - u_t\|_2^2$ | Tested on smooth play AND **i.i.d. random transitions ($\rho=0$)** |
| `Veto1d_MultiStep_LAM` | Continuous LAM + $K$-step open-loop rollout MSE (no gauge loss) | Tests if multi-step rollout alone flattens $R(z_t)$ |
| `Oracle_ActionSup_AffineWM` / `_LeWM` | 100% ground-truth action-supervised Affine vs Nonlinear `LeWM` | Expressivity parity check ($\le 3$ pp) + upper-bound ceiling |

**Mandatory Ablations**: `Abl_NoLie` ($\mathcal{L}_{\mathrm{PT}}$ only), `Abl_NoPT` ($\mathcal{L}_{\mathrm{Lie}}$ only), `Abl_PT_RotOnly` (skew/polar rotation flatness vs full Huber-Charbonnier $\mathcal{L}_{\mathrm{PT}}$), `Abl_OverSpec_2m` ($m_{\text{latent}} = 2 m_{\text{true}}$), `Abl_NonlinearResidual`, `Abl_DetachZ_vs_NoDetach`, and calibration sample sweep $N_{\text{cal}} \in \{25, 50, 100, 500\}$.

---

## 4. Two-Stage Execution Contract & Hard Kill Gates (`autodl-pro6000-1` 96 GiB)

1. **Stage-0a Microscope (~0.35 GPUh, probe seeds `[101, 202]`)**:
   - Tasks: Regime A (Frozen DINOv2-S/14) on `DMControl Reacher-Hard` (smooth + i.i.d. random $\rho=0$) and `OGBench visual-cube-single-play-v0`, plus Regime B (From-Scratch pixels) on `Push-T`.
   - **Must verify ALL 3 preconditions before entering Stage-0b**:
     1. `Oracle_ActionSup_AffineWM` matches `Oracle_ActionSup_LeWM` within $\le 3$ pp in CEM planning & `LRC_30`.
     2. `B1_Vanilla_ContLAM` & `B3_CLAW_GRL_LAM` exhibit real gauge entanglement: $\Delta R^2_{\mathrm{gauge}} \ge 0.25$ AND $\ge 20$ pp drop in 100-shot state-free calibrated CEM planning / `LRC_30` vs Oracle.
     3. `Veto1a_Additive_LAM` & `B4_TERRA_EAT_LAM` trail Oracle by $\ge 15$ pp on curved frozen-DINOv2 (`Reacher-Hard`) and contact-rich manipulation (`cube-single` / `Push-T`).
   - **Hard STOP if any precondition fails!**
2. **Stage-0b Full-Arm Verification (~1.8 GPUh, probe seeds `[101, 202]`)**:
   - Run full 10-arm matrix + core ablations across Regime A (`Reacher-Hard` smooth/i.i.d., `Walker-Walk`, `cube-single-play-v0`) and Regime B (`Push-T`, `cube-single-play-v0`).
   - **Hard PASS Criteria** (ALL required to enter Tier-1 holdout seeds `[303, 404, 505, 606, 707]`):
     - Reduce $\Delta R^2_{\mathrm{gauge}}$ by $\ge 50\%$ and lift $R^2_{\mathrm{lin}}(u \to a)$ by $\ge +0.20$ over `B1_Vanilla_ContLAM` and `B3_CLAW_GRL_LAM` (and over `Veto1c_TempSmooth_LAM` on i.i.d. transitions).
     - Beat **every** action-free baseline (`B1–B4`, `Veto1a–1d`) by $\ge +10$ pp ($\ge +15$ pp over `B1`) in **100-shot state-free linear-calibrated frozen-WM closed-loop CEM planning SR / normalized return** AND improve `LRC_30` cosine by $\ge +0.10$ (or cut rollout MSE by $\ge 25\%$).
     - Training wall-clock latency $\le 1.35\times$ of `B1_Vanilla_ContLAM` (and exact $1.00\times$ inference/planning latency).
   - **Hard STOP at Stage-0b if any criterion fails** (honest scientific falsification & immediate GPU release).

---

## 5. Planned 5 Main-Paper Figures (ICML 2027 8-Page Main Body)

1. **Fig. 1 (Hero Mechanism & Gauge-Twist Anatomy)**: Side-by-side 2D control-frame vector field $J_\phi(z)$ across the `Reacher-Hard` $(\theta_1, \theta_2)$ torus & `Push-T` workspace: `B1/B3_CLAW` (smoothly twisting $R(z)$, $I(U;Z)=0$, $R^2_{\mathrm{lin}} \approx 0.1$) vs `B4_TERRA / Veto1a` (frozen ambient arrows fighting curved kinematics) vs `GaugeFlat-LAM` (parallel-transported tangent bundle bending cleanly along the manifold with zero in-frame holonomy!).
2. **Fig. 2 (Main Quantitative Bar/Scatter — Regime A Frozen VFM & Regime B From-Scratch)**: 100-shot state-free calibrated CEM Planning SR & `LRC_30` vs $\Delta R^2_{\mathrm{gauge}}$ across all 10 arms on `DMControl`, `Push-T`, and `OGBench` visual manipulation (5 holdout seeds, 95% bootstrap CIs).
3. **Fig. 3 (Smooth vs. i.i.d. Random Transitions & Complementarity Matrix)**: 2×2 diagnostic proving `Veto1c_TempSmooth` collapses at $\rho = 0$, `Abl_NoLie` leaves conformal warps, `Abl_NoPT` leaves drift-carried $R(q)$ twists & $m=1$ `CartPole` sign flips, while `GaugeFlat-LAM` holds across all regimes.
4. **Fig. 4 (Calibration Efficiency & Rollout Horizon Scaling)**: Planning SR vs labeled calibration shots $N_{\text{cal}} \in \{25, 50, 100, 250, 500\}$ (state-free linear $W a + b$ vs state-conditioned MLP oracle) + open-loop `LRC_H` ($H = 1\dots 30$) + Over-specified $m_{\text{latent}} = 2 m_{\text{true}}$ robustness.
5. **Fig. 5 (Closed-Loop Rollout & Contact-Switching Diagnostic)**: Free-space vs. contact Grassmannian principal-angle spectrum $\theta_1, \dots, \theta_m$ and singular-value evolution of $C_{t\to t+1}$ on `OGBench cube-single/double` & `Push-T`, verifying `GaugeFlat-LAM` adapts cleanly at contact while `Veto1a`/`TERRA-EAT` suffer projection failure.
