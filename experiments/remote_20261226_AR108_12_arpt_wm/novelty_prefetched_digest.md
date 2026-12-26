# Prefetched Novelty Candidates Digest (`AR108-12`: `ARPT-WM`, 100% Lossless Coverage)

- **Generated**: `2026-12-26 06:29:20 UTC` via `batch_novelty_fetch.py` (`P-Accept-4.2` 71,674-paper corpus) + 24 zero-overlap dual independent pre-2612 arXiv queries (`Searcher A`: 12 Q1/Q2/Q5 queries; `Searcher B`: 12 Q3/Q4 queries)
- **Collision Verdict**: **`0 RED`** (`YELLOW` — closest neighbors cleanly differentiated and steelmanned in `Veto1a..Veto1f`)
- **Strict Hygiene**: Strictly zero `2026-12` preprints; strictly zero banned task/domain strings; 33/33 cited arXiv IDs live G36 verified.

---

## Part 1: `batch_novelty_fetch.py` Top-10 `P-Accept-4.2` Accepted Conference Peers (`ICML 2026`)

1. **P-Accept:ICML2026:ddpwmdisentangleddynamicspredict** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.348`) — **DDP-WM: Disentangled Dynamics Prediction for Efficient World Models** (`arXiv:2602.01780`)
   - *Delta*: Accelerates dense ViT prediction via active primary dynamics + background cross-attention, but still predicts moving-object patch features through dense appearance-dependent weights (violates `Sim(D) x R^D` equivariance). Steelmanned via `Veto1e_CopyGate_DINOWM`.
2. **P-Accept:ICML2026:worldcompassreinforcementlearnin** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.221`) — **WorldCompass: Reinforcement Learning for Long-Horizon World Models**
   - *Delta*: RL post-training for long-horizon interactive video world models; orthogonal to appearance-equivariant patch-transport dynamics.
3. **P-Accept:ICML2026:generativevisualcodemobileworldm** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.212`) — **Generative Visual Code Mobile World Models**
   - *Delta*: Visual code-generation world models for mobile UIs; orthogonal domain and mechanism.
4. **P-Accept:ICML2026:identifiabletokencorrespondencef** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.211`) — **Identifiable Token Correspondence for World Models (`ITC`)** (`arXiv:2605.16457`)
   - *Delta*: Post-hoc discrete token-ID copy/generate decoding step for discrete VQ-VAE world models; leaves continuous frozen-ViT dynamics untouched without median-RBF routing or PE re-anchoring.
5. **P-Accept:ICML2026:factoredlatentactionworldmodels** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.194`) — **Factored Latent Action World Models**
   - *Delta*: Unsupervised latent action discovery from unlabeled videos; orthogonal to action-conditioned appearance-equivariant patch transport.
6. **P-Accept:ICML2026:learninglatentactionworldmodelsi** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.191`) — **Learning Latent Action World Models in the Wild**
   - *Delta*: Latent action pretraining from in-the-wild videos; orthogonal mechanism.
7. **P-Accept:ICML2026:parallelstochasticgradientbasedp** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.188`) — **Parallel Stochastic Gradient-Based Planning for World Models**
   - *Delta*: Planning optimizer for existing world models; orthogonal to `ARPT-WM`'s latent transition operator.
8. **P-Accept:ICML2026:infiniteworldscalinginteractivew** `[accepted_conference]` (2026 · ICML 2026 poster · `sim=0.187`) — **Infinite-World: Scaling Interactive World Models to 1000-Frame Horizons via Pose-Free Hierarchical Memory**
   - *Delta*: Hierarchical video memory for long interactive video generation; orthogonal to frozen-ViT appearance-equivariant patch transport.
9. **P-Accept:ICML2026:hdflowhierarchicaldiffusionflowp** `[accepted_conference]` (2026 · ICML 2026 spotlight · `sim=0.165`) — **HDFlow: Hierarchical Diffusion-Flow Planning for Long-horizon Tasks**
   - *Delta*: Hierarchical diffusion-flow planner; orthogonal to deterministic single-pass convex patch transport on frozen features.
10. **P-Accept:ICML2026:learningtotheorizetheworldfromob** `[accepted_conference]` (2026 · ICML 2026 spotlight · `sim=0.101`) — **Learning to Theorize the World from Observation**
    - *Delta*: Symbolic theory induction; orthogonal.

---

## Part 2: Key Pre-2612 arXiv & Conference Neighbors From 24-Query Dual Independent Search (`0 RED`)

- **`arXiv:2411.04983`** — *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning* (substrate & `B0_DINOWM_ViT` baseline).
- **`arXiv:2512.24497`** — *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* (empirical `JEPA-WM` study; dense additive ViT).
- **`arXiv:2506.09985`** — *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* (Stage 1 cross-backbone frozen encoder).
- **`arXiv:2606.26410`** — *Neural Voxel Dynamics: Learning Volumetric Feature Advection for 3D Physics in V-JEPA Latent Space* (requires external monocular depth estimator + 3D voxel lifting; not 2D affinity-routed appearance-equivariant patch transport).
- **`arXiv:2610.28074`** — *Slot-JEPA: Object-Structured Prediction Interfaces for Latent World Models* (pretrained slot decomposition + Transition Memory Predictor + UOT masks; `ARPT-WM` is slot-free).
- **`arXiv:2601.01075`** — *Flow Equivariant World Models* (ICML 2026; spatial self-motion memory equivariance, orthogonal to feature-space appearance-gauge equivariance).
- **`arXiv:2603.04553`** — *Latent Particle World Models (`LPWM`)* (ICLR 2026 Oral) & **`arXiv:2611.41536`** (*`GOLeWM`*) & **`arXiv:2511.06136`** (*When Object-Centric World Models Meet Policy Learning*): object-centric slot/particle WMs vs. slot-free frozen patch transport.
- **`arXiv:2609.34375`** (*`LRC-JEPA`*), **`arXiv:2611.06901`** (*Motion-guided Contrastive Reg*), **`arXiv:2610.03587`** (*`AVL-JEPA`*), **`arXiv:2610.00727`** (*`CF-JEPA`*), **`arXiv:2609.23881`** (*`MotionJEPA`*): from-scratch JEPA encoder regularizers vs. frozen-encoder transport operator.
- **`arXiv:2309.16588`** (*Vision Transformers Need Registers*), **`arXiv:2611.38798`** (*Object Context Leaves a Halo*), **`arXiv:2611.38748`** (*Nothing to Disagree About*), **`arXiv:2611.39709`** (*Persistence Floors*), **`arXiv:2611.27124`** (*A Plan or an Adversarial Example?*), **`arXiv:2611.38023`** (*Order Effects in Frozen WMs*), **`arXiv:2609.08250`** (*`CALIPER`*): diagnostic & interpretability anchors directly shaping `ARPT-WM`'s register default, offline PE re-anchoring, local RBF affinities, and `Persistence Lift` evaluation.
