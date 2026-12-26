# Prefetched Novelty Candidates Digest (`AR108-13`: `SecantJVP-WM`, 100% Lossless Coverage)

- **Generated**: `2026-12-26 07:34:53 UTC` via `batch_novelty_fetch.py` (`P-Accept-4.2` exact **`66,663`-paper** corpus, including `10,876 ICLR 2027` and `6,341 ICML 2026` papers) + `24` zero-overlap dual independent pre-2612 arXiv queries (`Searcher A`: 12 Q1/Q2/Q5 queries; `Searcher B`: 12 Q3/Q4 queries)
- **Collision Verdict**: **`0 RED`** (`YELLOW` — all closest neighbors forensically inspected via full abstracts/TeX, structurally differentiated, and steelmanned directly via `Veto1a..Veto1i`)
- **Strict Hygiene**: Strictly zero `2026-12` preprints; strictly zero banned task/domain strings; `100%` of cited arXiv IDs live G36 verified via `batch_novelty_fetch.py --verify-ids`.

---

## Part 1: `batch_novelty_fetch.py` Top-15 `P-Accept-4.2` Accepted Conference Peers (`ICML 2026`)

1. **P-Accept:ICML2026:ddpwmdisentangleddynamicspredict** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.353`) — **DDP-WM: Disentangled Dynamics Prediction for Efficient World Models** (`arXiv:2602.01780`)
   - *Delta*: Splits visual ViT dynamics into active primary and background streams for compute efficiency; orthogonal to first-order Sobolev Jacobian supervision.
2. **P-Accept:ICML2026:temporalstraighteningforlatentpl** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.270`) — **Temporal Straightening for Latent Planning** (`arXiv:2603.12231`)
   - *Delta*: Regularizes encoder+predictor curvature in JEPA world models to straighten latent trajectories for goal-reaching Hessian conditioning; reshapes encoder geometry rather than matching true curved $(A_k, B_k)$ dynamics on detached targets.
3. **P-Accept:ICML2026:parallelstochasticgradientbasedp** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.245`) — **Parallel Stochastic Gradient-Based Planning for World Models (`GRASP`)** (`arXiv:2602.00475`)
   - *Delta*: Test-time parallel planner that lifts virtual states and stops gradients through $D_z f_\theta$ to avoid brittle learned state Jacobians rather than supervising true multi-step dynamics Jacobians during training. Directly steelmanned via `Veto1i_GRASP_StopGradState`.
4. **P-Accept:ICML2026:dreammpcgradientbasedmodelpredic** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.237`) — **Dream-MPC: Gradient-Based Model Predictive Control with Latent Imagination** (`arXiv:2605.04568`)
   - *Delta*: Test-time gradient-based MPC over learned `TD-MPC2` world models; documents multi-step gradient variance blow-up and weak-prior `Dog-run` failure without modifying world-model dynamics training. Serves directly as our primary test-time planning substrate.
5. **P-Accept:ICML2026:factoredlatentactionworldmodels** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.221`) — **Factored Latent Action World Models**
   - *Delta*: Unsupervised latent action discovery from unlabeled videos; orthogonal to simulator-free Sobolev Jacobian supervision.
6. **P-Accept:ICML2026:learninglatentactionworldmodelsi** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.219`) — **Learning Latent Action World Models in the Wild**
   - *Delta*: Latent action pretraining from in-the-wild videos; orthogonal mechanism.
7. **P-Accept:ICML2026:coevolvinglatentactionworldmodel** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.213`) — **Co-Evolving Latent Action World Models**
   - *Delta*: Co-evolution of latent action tokens and world models; orthogonal.
8. **P-Accept:ICML2026:diladisentangledlatentactionworl** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.212`) — **DiLA: Disentangled Latent Action World Models**
   - *Delta*: Disentangled latent action discovery; orthogonal.
9. **P-Accept:ICML2026:compositionalplanningwithjumpywo** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.184`) — **Compositional Planning with Jumpy World Models**
   - *Delta*: Multi-timescale jumpy world-model planning; orthogonal to chained midpoint-secant Sobolev Jacobian training.
10. **P-Accept:ICML2026:worldcacheacceleratingworldmodel** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.183`) — **WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching**
    - *Delta*: Inference-time token caching for diffusion/video world models; orthogonal.
11. **P-Accept:ICML2026:taskloomweavingknowledgeacrossta** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.165`) — **TaskLoom: Weaving Knowledge Across Tasks in World Models**
    - *Delta*: Multi-task knowledge transfer across world models; orthogonal.
12. **P-Accept:ICML2026:identifiabletokencorrespondencef** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.162`) — **Identifiable Token Correspondence for World Models**
    - *Delta*: Discrete VQ-VAE token copy/generate decoding; orthogonal.
13. **P-Accept:ICML2026:hdflowhierarchicaldiffusionflowp** `[accepted_conference]` (2026 · ICML 2026 spotlight · `sim=0.152`) — **HDFlow: Hierarchical Diffusion-Flow Planning for Long-horizon Tasks**
    - *Delta*: Hierarchical diffusion-flow planner; orthogonal.
14. **P-Accept:ICML2026:secondordersmoothplanningwithopt** `[accepted_conference]` (2026 · ICML 2026 spotlight · `sim=0.143`) — **Second-Order Smooth Planning with Optimal-Transport Bellman Smoothing**
    - *Delta*: Optimal-transport Bellman smoothing for planning; orthogonal to dynamics-model midpoint-secant JVP training.
15. **P-Accept:ICML2026:anyordergptasmaskeddiffusionmode** `[accepted_conference]` (2026 · ICML 2026 spotlight · `sim=0.112`) — **Any-Order GPT as Masked Diffusion Model: Decoupling Formulation and Architecture**
    - *Delta*: Discrete masked-diffusion language modeling; orthogonal.

---

## Part 2: Key Pre-2612 arXiv Neighbors Forensically Cleared From 24-Query Dual Independent Search (`0 RED`)

- **`arXiv:2611.24873`** (*TangentPDE: Learning Local Operator Responses with Sparse Finite-Difference Supervision*): Uncontrolled PDEs; requires **paired branching queries from a reference PDE solver** at perturbed inputs $z^+$; strictly 1-step without midpoint chaining.
- **`arXiv:2610.21370`** (*Same Target, Different Origins: Aligning Latent Rollout for Consistent PDE Emulation*, `ALR`, ICLR 2027): Uncontrolled PDEs; model-vs.-model self-JVP along random noise without realized physical displacement supervision. Steelmanned via `Veto1c_ALR_SelfJVP`.
- **`arXiv:2602.04608`** (*Jacobian Regularization Stabilizes Long-Term Integration of Neural Differential Equations*, `NDE-FD`, TeX-verified): Uncontrolled autonomous Neural ODEs; known-dynamics mode requires exact oracle $J_F$, while unknown-dynamics mode $\mathcal{L}_{\text{FD}}$ uses pure $C^0$ endpoint differences $\|(F_\theta-F)(x_{t+1}) - (F_\theta-F)(x_t)\|^2/\|\Delta x\|^2$ (reducible to $C^0$ endpoint error, blind to odd-order Jacobian oscillations, 1-step, action-free). Steelmanned via `Veto1h_NDE_FD`.
- **`arXiv:2605.23089`** (*Dreaming Smoothly and Sample Efficiently with Gradient Penalized Latent Dynamics*, `GPLD`): Penalizes row-wise Jacobian Frobenius norm $\|Df_\theta\|_F^2 \to 0$, suppressing true action sensitivity $B_\theta$. Steelmanned via `Veto1a_GPLD`.
- **`arXiv:2512.09929`** (*Closing the Train-Test Gap in World Models for Gradient-Based Planning*, `AWM`): Adversarial PGD $C^0$ perturbation smoothing around trajectories without chained tangent supervision. Steelmanned via `Veto1b_AWM`.
- **`arXiv:2503.01178`** (`MB-MIX`) & **`arXiv:2611.21465`** (`TDec-Init`) & **`arXiv:1706.04859`** (*Sobolev Training for Neural Networks*): Require exact analytical/oracle simulator Jacobians or known supervised derivatives; `SecantJVP-WM` is 100% simulator-free.
- **`arXiv:2601.20071`** (*Distributional value gradients for stochastic environments*): Applies Sobolev gradient matching to the *value critic* assuming a $C^0$ world model's Jacobians are faithful—directly motivating `SecantJVP-WM`'s dynamics-side Sobolev operator.
- **`arXiv:2605.08454`** (*Recovering Physical Dynamics from Discrete Observations via Intrinsic Differential Consistency*, TeX-verified): Uncontrolled PDE semigroup time-translation consistency ("Symmetry Rupture") for adaptive ODE step sizes; zero midpoint JVP, zero actions, zero world model.
- **`arXiv:2609.21787`** (*Compact but Moving*), **`arXiv:2609.33940`** (*Jacobian Centroids*), **`arXiv:2611.00951`** (*Why Koopman Structure Does Not Help Differentiable World Models for Humanoid Whole-Body Tracking*), **`arXiv:2611.27124`** (*A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models*), **`arXiv:2605.14937`** (*Slot-MPC*), **`arXiv:2611.24778`** (*Counterfactual World Models*), **`arXiv:2609.19647`** (*Tangent Dissipation*): Diagnostic, architectural, and adjacent control/PDE anchors substantiating `SecantJVP-WM`'s design and problem framing.
