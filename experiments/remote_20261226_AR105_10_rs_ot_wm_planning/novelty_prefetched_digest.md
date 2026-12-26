# Prefetched Novelty Candidates Digest (100% Lossless Coverage, Strictly <= 2026-11 Cutoff)
- **Generated**: `2026-12-26 01:43:15` | **Path-1 Queries**: `19` (arXiv + OpenAlex + 57k P-Accept ICML/ICLR + Q5 triplets) | **Cutoff Filter**: Strictly `<= 2026-11` (post-cutoff `2026-12` entries excluded per temporal cutoff rule) | **Retained Unique**: `24`
- **P-Accept Venues Scanned**: `ICML, ICLR`
- **Combined Dual-Path Coverage**: Path-1 (19 queries) + Independent Blind Auditor A (44 queries, Primary WM/JEPA Planning Lineage) + Independent Blind Auditor B (49 queries, Cross-Field Patch-OT / Visual Servoing / Negative Sobolev Lineage) = **112 total queries**, **0 RED collisions**, **33/33 cited arXiv IDs verified via official arXiv API (G36)**.

---
1. **arXiv:2611.25347** `[cs.CV]` (2026-11-19 · arXiv (cs.CV) · `q_hits=2`) — **Search or Scoring? Diagnosing Why Visual World-Model Planners Fail**
   - Visual world models such as DINO-WM and JEPA-WM plan with an optimizer that searches for actions whose predicted outcome has the lowest cost, its distance to a goal image. Diagnoses search vs. scoring failures and proposes demonstration retrieval (DemoProp) rather than repairing the frozen latent cost metric.
2. **P-Accept:ICLR2026:sparseimaginationforefficientvis** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.287` · `q_hits=1`) — **Sparse Imagination for Efficient Visual World Model Planning**
   - Accelerates imagination rollouts in visual world models; orthogonal to fixing patch-grid goal cost geometry.
3. **P-Accept:ICML2026:variationalentropicoptimaltransp** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.218` · `q_hits=1`) — **Variational Entropic Optimal Transport**
   - Variational solver for general entropic optimal transport; orthogonal solver advance.
4. **P-Accept:ICML2026:ddpwmdisentangleddynamicspredict** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.212` · `q_hits=1`) — **DDP-WM: Disentangled Dynamics Prediction for Efficient World Models**
   - Disentangled world-model dynamics predictor (`arXiv:2602.01780`); orthogonal dynamics architecture.
5. **P-Accept:ICML2026:secondordersmoothplanningwithopt** `[accepted_conference]` (2026 · ICML 2026 (spotlight) · `sim=0.193` · `q_hits=1`) — **Second-Order Smooth Planning with Optimal-Transport Bellman Smoothing**
   - Optimal-transport smoothing of Bellman operators for second-order planning; distinct from visual ViT patch-grid goal costs.
6. **P-Accept:ICML2026:dotmoedifferentiableoptimaltrans** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.173` · `q_hits=1`) — **DOT-MoE: Differentiable Optimal Transport for MoEfication**
   - Mixture-of-Experts routing via differentiable OT; unrelated domain.
7. **P-Accept:ICLR2026:ascalableconstantfactorapproxima** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.171` · `q_hits=1`) — **A Scalable Constant-Factor Approximation Algorithm for $W_p$ Optimal Transport**
   - General approximation algorithm for $W_p$ OT; orthogonal theoretical solver.
8. **P-Accept:ICLR2026:neuralhamiltonjacobicharacterist** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.169` · `q_hits=1`) — **Neural Hamilton--Jacobi Characteristic Flows for Optimal Transport**
   - Continuous neural OT flow solver; unrelated domain.
9. **P-Accept:ICML2026:causaljepalearningworldmodelsthr** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.167` · `q_hits=1`) — **Causal-JEPA: Learning World Models through Object-Level Latent Masking**
   - Object-level latent masking during JEPA world-model training (`arXiv:2602.11389`); orthogonal training paradigm.
10. **P-Accept:ICML2026:parallelstochasticgradientbasedp** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.164` · `q_hits=1`) — **Parallel Stochastic Gradient-Based Planning for World Models**
    - Parallel gradient-based planner GRASP (`arXiv:2602.00475`); optimizes search algorithm while keeping standard L2 cost, directly complementary to RS-OT.
11. **P-Accept:ICML2026:riemannianneuraloptimaltransport** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.161` · `q_hits=1`) — **Riemannian Neural Optimal Transport**
    - Neural OT on Riemannian manifolds; unrelated domain.
12. **P-Accept:ICLR2026:sobolevgradientascentforoptimalt** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.159` · `q_hits=1`) — **Sobolev Gradient Ascent for Optimal Transport: Barycenter Optimization and Convergence Analysis**
    - Sobolev gradient ascent for Wasserstein barycenters; orthogonal optimization theory.
13. **P-Accept:ICML2026:erasedbutnotforgottenhowbackdoor** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.154` · `q_hits=1`) — **Erased but Not Forgotten: How Backdoors Compromise Concept Erasure**
    - Keyword false positive on "erasure"; concept erasure security domain.
14. **P-Accept:ICML2026:uotipunbalancedoptimaltransportm** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.154` · `q_hits=1`) — **UOTIP: Unbalanced Optimal Transport Map for Unpaired Inverse Problems**
    - Unbalanced OT for inverse imaging problems; unrelated domain.
15. **P-Accept:ICML2026:flashsinkhornioawareentropicopti** `[accepted_conference]` (2026 · ICML 2026 (spotlight) · `sim=0.153` · `q_hits=1`) — **FlashSinkhorn: IO-Aware Entropic Optimal Transport on GPU**
    - GPU kernel acceleration for Sinkhorn (`arXiv:2602.03067`); systems-level acceleration orthogonal to RS-OT's residual-support filtering against background dilution.
16. **P-Accept:ICLR2026:astatisticallearningperspectiveo** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.152` · `q_hits=1`) — **A Statistical Learning Perspective on Semi-dual Adversarial Neural Optimal Transport Solvers**
    - Statistical learning theory for adversarial neural OT; unrelated domain.
17. **P-Accept:ICLR2026:amemoryefficienthierarchicalalgo** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.151` · `q_hits=1`) — **A Memory-Efficient Hierarchical Algorithm for Large-scale Optimal Transport Problems**
    - Hierarchical large-scale OT solver; orthogonal algorithmic infrastructure.
18. **P-Accept:ICLR2026:hotahamiltonianframeworkforoptim** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.150` · `q_hits=1`) — **HOTA: Hamiltonian framework for Optimal Transport Advection**
    - Hamiltonian OT advection; unrelated physics/generative domain.
19. **P-Accept:ICLR2026:optimaltransportinducedsamplesag** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.150` · `q_hits=1`) — **Optimal Transport-Induced Samples against Out-of-Distribution Overconfidence**
    - OOD calibration via OT; unrelated domain.
20. **P-Accept:ICLR2026:hyperparametertrajectoryinferenc** `[accepted_conference]` (2026 · ICLR 2026 (oral) · `sim=0.138` · `q_hits=1`) — **Hyperparameter Trajectory Inference with Conditional Lagrangian Optimal Transport**
    - Hyperparameter trajectory inference via OT; unrelated domain.
21. **P-Accept:ICLR2026:crossdomainlossycompressionviara** `[accepted_conference]` (2026 · ICLR 2026 (oral) · `sim=0.107` · `q_hits=1`) — **Cross-Domain Lossy Compression via Rate- and Classification-Constrained Optimal Transport**
    - Lossy compression via OT; unrelated domain.
22. **arXiv:2512.24497** `[cs.AI]` (2025-12-30 · arXiv (cs.AI) · `q_hits=1`) — **What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?**
    - Systematic empirical study of JEPA-WM planning (L1, L2, cosine) across PushT, MetaWorld, RoboCasa, and DROID (`jepa-wms`).
23. **arXiv:2611.41017** `[cs.CV]` (2026-11-30 · arXiv (cs.CV) · `q_hits=1`) — **Four Logged Interactions for Control of New Shapes: A Frozen Vision-Language Model Meets Latent World Models**
    - Frozen VLM forecasting from four logged interactions; orthogonal to patch-grid OT planning metrics.
24. **arXiv:2611.39709** `[cs.LG]` (2026-11-29 · arXiv (cs.LG) · `q_hits=1`) — **Persistence Floors: What Copying the Last Frame Already Scores in World-Model Evaluation**
    - Audits open-loop prediction metrics against a copy-last-frame floor across DINO-WM, JEPA-WM, and LeWM; orthogonal to closed-loop goal-cost geometry.
