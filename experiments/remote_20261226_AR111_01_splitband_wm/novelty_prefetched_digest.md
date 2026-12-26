# Prefetched Novelty Candidates Digest (100% Lossless Coverage, Pre-December-2026 Filtered)
- **Generated**: `2026-12-26 11:10:57` | **Batch Prefetch Queries**: `10` (plus `24` independent dual-searcher queries in `novelty_audit_log.json`) | **Raw Hits**: `84` -> **Filtered Pre-Dec-2026 Unique**: `80` (4 concurrent Dec-2026 preprints excluded per cutoff policy)
- **P-Accept-4.2 Venues Scanned**: `ICML, ICLR, NeurIPS` (`66,663` conference corpus including `10,876` ICLR 2027 and `6,341` ICML 2026 papers)
- **Verdict**: `YELLOW / 0 RED` — Zero prior work removes raw pixel history $X_t$ below a calibrated noise cutoff $\sigma_{\text{cut}} \in [0.14, 0.24]$ inside a single shared `1.00x`-NFE autoregressive pixel diffusion world model while conditioning the fine band solely on drift-invariant soft-thresholded multi-lag temporal differences $\phi_{\text{dyn}}(X_t) = \mathrm{softshrink}(x_{t-\ell}-x_{t-\ell-1}, \tau)$ and actions $a_t$.

---
## Part I: P-Accept-4.2 Accepted Conference Corpus Hits (ICML / ICLR / NeurIPS, Top 45 + Direct ICLR 2027 Audit)

1. **P-Accept:ICLR2026:horizonimaginationefficientonpol** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.303` · `q_hits=1`) — **Horizon Imagination: Efficient On-Policy Rollout in Diffusion World Models**
   - Verified `arXiv:2602.08032`: parallel multi-step future denoising & sub-frame budgeting for diffusion RL rollouts; retains raw history at all $\sigma$; 0 RED.
2. **P-Accept:ICLR2026:compositionofmemoryexpertsfordif** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.283` · `q_hits=1`) — **Composition of Memory Experts for Diffusion World Models**
   - Verified `arXiv:2605.18813` (CoME): combines multiple diffusion score experts for long-term memory (>1x NFE); no noise-band raw-history removal or $\phi_{\text{dyn}}$; 0 RED.
3. **P-Accept:ICLR2026:antitheticnoiseindiffusionmodels** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.269` · `q_hits=1`) — **Antithetic Noise in Diffusion Models**
   - Variance reduction via antithetic Gaussian noise pairing in diffusion training; orthogonal to autoregressive copy-shortcut decoupling; 0 RED.
4. **P-Accept:NEURIPS2025:statespacediffuserbringinglongco** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.249` · `q_hits=1`) — **StateSpaceDiffuser: Bringing Long Context to Diffusion World Models**
   - Combines SSM long-context backbone with diffusion world model; conditions on full visual context across all $\sigma$; 0 RED.
5. **P-Accept:ICML2026:ddpwmdisentangleddynamicspredict** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.248` · `q_hits=1`) — **DDP-WM: Disentangled Dynamics Prediction for Efficient World Models**
   - Disentangled visual dynamics prediction in dense transformers; no noise-axis conditioning partition; 0 RED.
6. **P-Accept:ICML2026:fastarfastautoregressivevideodif** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.231` · `q_hits=1`) — **FAST-AR: Fast Autoregressive Video Diffusion and World Models with Temporal Cache Compression and Sparse Attention**
   - KV cache compression and sparse attention acceleration for AR video DiTs; does not address low-$\sigma$ copy-shortcut drift contraction; 0 RED.
7. **P-Accept:ICLR2026:worldinworldworldmodelsinaclosed** `[accepted_conference]` (2026 · ICLR 2026 (oral) · `sim=0.210` · `q_hits=1`) — **World-In-World: World Models in a Closed-Loop World**
   - Closed-loop interactive world model evaluation suite; 0 RED.
8. **P-Accept:ICLR2026:pixnerdpixelneuralfielddiffusion** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.203` · `q_hits=1`) — **PixNerd: Pixel Neural Field Diffusion**
   - Pixel-space neural field diffusion architecture for static images; orthogonal to AR world-model rollout drift; 0 RED.
9. **P-Accept:ICML2026:beyondpixelhistoriesworldmodelsw** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.198` · `q_hits=1`) — **Beyond Pixel Histories: World Models with Persistent 3D State**
   - Maintains explicit 3D scene representation for multi-view spatial memory; orthogonal to 2D pixel copy-shortcut contraction; 0 RED.
10. **P-Accept:ICML2026:scalingrealworldrobotpolicyevalu** `[accepted_conference]` (2026 · ICML 2026 (spotlight) · `sim=0.188` · `q_hits=1`) — **Scaling Real-World Robot Policy Evaluation via Discrete Diffusion World Model**
    - Discrete-token diffusion world model for real-robot policy evaluation; orthogonal to continuous pixel EDM/Flow noise-band decoupling; 0 RED.
11. **P-Accept:NEURIPS2025:edelineenhancingmemoryindiffusio** `[accepted_conference]` (2025 · NEURIPS 2025 (spotlight) · `sim=0.187` · `q_hits=1`) — **EDELINE: Enhancing Memory in Diffusion-based World Models via Linear-Time Sequence Modeling**
    - Verified `arXiv:2502.00466`: primary secondary backbone (Mamba SSM + pixel EDM U-Net on Atari-100k); conditions on raw visual history across all $\sigma$; SplitBand-WM directly upgrades it; 0 RED.
12. **P-Accept:ICML2026:dualstreamdiffusionforworldmodel** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.178` · `q_hits=1`) — **Dual-Stream Diffusion for World-Model Augmented Vision-Language-Action Model**
    - Dual-stream VLA action-video model; unrelated to single-network low-$\sigma$ pixel history decoupling; 0 RED.
13. **P-Accept:NEURIPS2025:seqjepaautoregressivepredictivel** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.176` · `q_hits=1`) — **seq-JEPA: Autoregressive Predictive Learning of Invariant-Equivariant World Models**
    - Non-generative latent JEPA world model; orthogonal to pixel diffusion; 0 RED.
14. **P-Accept:ICLR2026:vid2worldcraftingvideodiffusionm** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.170` · `q_hits=1`) — **Vid2World: Crafting Video Diffusion Models to Interactive World Models**
    - Verified `arXiv:2505.14357`: causalizes pretrained video diffusion models with per-frame noise-level conditioning; keeps full raw frame history at all $\sigma$; 0 RED.
15. **P-Accept:ICLR2026:modelalreadyknowsthebestnoisebay** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.170` · `q_hits=1`) — **Model Already Knows the Best Noise: Bayesian Active Noise Selection via Attention in Video Diffusion Model**
    - Test-time initial noise seed selection via attention; orthogonal to conditioning band split; 0 RED.
16. **P-Accept:NEURIPS2025:noisemattersoptimizingmatchingno** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.168` · `q_hits=1`) — **Noise Matters: Optimizing Matching Noise for Diffusion Classifiers**
    - Classification-time noise weighting for diffusion classifiers; 0 RED.
17. **P-Accept:ICLR2026:redditrehashingnoisefordiscretev** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.167` · `q_hits=1`) — **ReDDiT: Rehashing Noise for Discrete Visual Generation**
    - Discrete token diffusion noise re-hashing; 0 RED.
18. **P-Accept:ICLR2026:contextanddiversitymattertheemer** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.163` · `q_hits=1`) — **Context and Diversity Matter: The Emergence of In-Context Learning in World Models**
    - Scaling study of in-context learning in world models; 0 RED.
19. **P-Accept:NEURIPS2025:rlvrworldtrainingworldmodelswith** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.160` · `q_hits=1`) — **RLVR-World: Training World Models with Reinforcement Learning**
    - RL post-training of world models with verifiable rewards; orthogonal to supervised 1.00x-NFE noise-band decoupling; 0 RED.
20. **P-Accept:ICML2026:worldcacheacceleratingworldmodel** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.156` · `q_hits=1`) — **WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching**
    - Inference feature caching for DiT acceleration; orthogonal to drift contraction; 0 RED.
21. **P-Accept:ICML2026:spectrallyguideddiffusionnoisesc** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.155` · `q_hits=1`) — **Spectrally-Guided Diffusion Noise Schedules**
    - Verified `arXiv:2603.19222`: per-image noise schedule derived from spectral power spectrum; does not decouple conditioning across $\sigma$; 0 RED.
22. **P-Accept:ICLR2026:thereandbackagainontherelationbe** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.155` · `q_hits=1`) — **There and Back Again: On the relation between Noise and Image Inversions in Diffusion Models**
    - Static image DDIM inversion theory; 0 RED.
23. **P-Accept:ICLR2026:mitigatingnoiseshiftindenoisingg** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.153` · `q_hits=1`) — **Mitigating Noise Shift in Denoising Generative Models with Noise Awareness Guidance**
    - Verified `arXiv:2510.12497`: mitigates discretization noise-level shift in reverse ODE/SDE via inference-time guidance; does not remove raw pixel history below $\sigma_{\text{cut}}$; 0 RED.
24. **P-Accept:NEURIPS2025:zeroshotworldmodelsviasearchinme** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.150` · `q_hits=1`) — **Zero-shot World Models via Search in Memory**
    - Retrieval-based non-parametric world model; 0 RED.
25. **P-Accept:ICLR2026:noiseawaregeneralizationrobustne** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.147` · `q_hits=1`) — **Noise-Aware Generalization: Robustness to In-Domain Noise and Out-of-Domain Generalization**
    - General supervised robustness theory; 0 RED.
26. **P-Accept:ICML2026:flexforcingtowardsaunifiedautore** `[accepted_conference]` (2026 · ICML 2026 (spotlight) · `sim=0.144` · `q_hits=1`) — **Flex-Forcing: Towards a Unified Autoregressive and Bidirectional Video Diffusion Model**
    - Unifies AR and bidirectional attention masks in video DiT; does not remove raw pixel history below $\sigma_{\text{cut}}$; 0 RED.
27. **P-Accept:ICML2026:factoredlatentactionworldmodels** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.144` · `q_hits=1`) — **Factored Latent Action World Models**
    - Unsupervised latent action discovery; 0 RED.
28. **P-Accept:ICLR2026:r2dreamerredundancyreducedworldm** `[accepted_conference]` (2026 · ICLR 2026 (poster) · `sim=0.142` · `q_hits=1`) — **R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation**
    - Latent RSSM with Barlow Twins loss; orthogonal to pixel diffusion world models; 0 RED.
29. **P-Accept:NEURIPS2025:selfforcingbridgingthetraintestg** `[accepted_conference]` (2025 · NEURIPS 2025 (spotlight) · `sim=0.141` · `q_hits=1`) — **Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion**
    - Verified `arXiv:2506.08009`: KV-cached on-policy rollout distillation with holistic DMD score critic (requires teacher/critic + multi-step rollout BPTT); 0 RED.
30. **P-Accept:NEURIPS2025:learningworldmodelsforinteractiv** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.139` · `q_hits=1`) — **Learning World Models for Interactive Video Generation**
    - Interactive video world model training; 0 RED.
31. **P-Accept:ICML2026:webworldalargescaleworldmodelfor** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.139` · `q_hits=1`) — **WebWorld: A Large-Scale World Model for Web Agent Training**
    - DOM/text web agent world model; 0 RED.
32. **P-Accept:ICML2026:coevolvinglatentactionworldmodel** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.139` · `q_hits=1`) — **Co-Evolving Latent Action World Models**
    - Unsupervised latent actions; 0 RED.
33. **P-Accept:NEURIPS2025:framecontextpackinganddriftpreve** `[accepted_conference]` (2025 · NEURIPS 2025 (spotlight) · `sim=0.139` · `q_hits=1`) — **Frame Context Packing and Drift Prevention in Next-Frame-Prediction Video Diffusion Models**
    - FramePack: compresses history tokens hierarchically and uses inverted anti-drifting sampling order requiring future/endpoint anchors; not applicable to causal interactive RL rollouts; 0 RED.
34. **P-Accept:ICML2026:learninglatentactionworldmodelsi** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.138` · `q_hits=1`) — **Learning Latent Action World Models in the Wild**
    - Unsupervised latent actions; 0 RED.
35. **P-Accept:ICML2026:thedatamanifoldunderthemicroscop** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.136` · `q_hits=1`) — **The Data Manifold under the Microscope**
    - Empirical intrinsic dimension study of static image manifolds; 0 RED.
36. **P-Accept:ICML2026:interpretingphysicsinvideoworldm** `[accepted_conference]` (2026 · ICML 2026 (poster) · `sim=0.133` · `q_hits=1`) — **Interpreting Physics in Video World Models**
    - Mechanistic interpretability of pretrained video WMs; 0 RED.
37. **P-Accept:NEURIPS2025:learning3dpersistentembodiedworl** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.130` · `q_hits=1`) — **Learning 3D Persistent Embodied World Models**
    - 3D geometric memory; 0 RED.
38. **P-Accept:NEURIPS2025:videoworldmodelswithlongtermspat** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.129` · `q_hits=1`) — **Video World Models with Long-term Spatial Memory**
    - Camera-pose indexed spatial memory; 0 RED.
39. **P-Accept:ICML2026:vectorworldefficientstreamingwor** `[accepted_conference]` (2026 · ICML 2026 (spotlight) · `sim=0.127` · `q_hits=1`) — **VectorWorld: Efficient Streaming World Model via Diffusion Flow on Vector Graphs**
    - Vector-graph driving traffic simulator; 0 RED.
40. **P-Accept:NEURIPS2025:samposcalewiseautoregressionwith** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.127` · `q_hits=1`) — **SAMPO: Scale-wise Autoregression with Motion Prompt for Generative World Models**
    - Multi-scale discrete VAR tokenization with motion prompt; orthogonal to continuous pixel diffusion noise-band decoupling; 0 RED.
41. **P-Accept:NEURIPS2025:pixelreasonerincentivizingpixels** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.125` · `q_hits=1`) — **Pixel Reasoner: Incentivizing Pixel Space Reasoning via Curiosity-Driven Reinforcement Learning**
    - Visual reasoning VLM with zoom/crop tools; 0 RED.
42. **P-Accept:NEURIPS2025:thematrixinfinitehorizonworldgen** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.124` · `q_hits=1`) — **The Matrix: Infinite-Horizon World Generation with Real-Time Moving Control**
    - Large video DiT with shift-window denoising and consistency distillation; 0 RED.
43. **P-Accept:NEURIPS2025:overcomingchallengesoflonghorizo** `[accepted_conference]` (2025 · NEURIPS 2025 (poster) · `sim=0.121` · `q_hits=1`) — **Overcoming Challenges of Long-Horizon Prediction in Driving World Models**
    - Autonomous driving trajectory/BEV prediction; 0 RED.
44. **P-Accept:ICLR2026:latentparticleworldmodelsselfsup** `[accepted_conference]` (2026 · ICLR 2026 (oral) · `sim=0.100` · `q_hits=1`) — **Latent Particle World Models: Self-supervised Object-centric Stochastic Dynamics Modeling**
    - Object-centric latent particle dynamics; 0 RED.
45. **P-Accept:ICLR2026:nextstep1towardautoregressiveima** `[accepted_conference]` (2026 · ICLR 2026 (oral) · `sim=0.089` · `q_hits=1`) — **NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale**
    - Autoregressive continuous-token image generation with flow matching head; 0 RED.

### Direct ICLR 2027 & OpenReview High-Scrutiny Corpus Additions (Audited via P-Accept-4.2 `iclr_2027.json.gz` + Dual Searchers)
- **ICLR 2027 (`F4NnjP1eOQ`, `arXiv:2610.11479`) — Conditional Residual Prediction: Improving Autoregressive Video Diffusion without a Bidirectional Teacher**: Forces base prediction without history and adds history residual uniformly across *all* noise levels; no $\sigma_{\text{cut}}$ partition, no low-$\sigma$ raw-history removal, no $\phi_{\text{dyn}}$ temporal-difference cue; **0 RED** (steelmanned as `Veto1f_CRP_ResidualSplit`).
- **ICLR 2027 (`BBn3Q6dIzT`) — History Dropout for Long-Horizon Autoregressive Video Generation (HiDrop)**: Randomly masks historical *values* in DiT attention while retaining all *keys* for softmax normalization with inverse-retention scaling, and samples KV tokens per head at inference; does not partition $\sigma$ or replace raw pixel frames with $\phi_{\text{dyn}}$; **0 RED** (steelmanned via `Veto1g_StochasticHistoryDrop`).
- **NeurIPS 2026 RoboPAD Workshop (OpenReview) — VIDGENSTEIN: Turning Video Foundation Models into Action-Conditioned World Models by Steering Denoising**: Uses a noise band ($\sigma \ge 0.70$) and noise gate $g(\sigma)$ on a frozen video foundation model to gate *off* an auxiliary action-conditioning adapter at low noise while keeping the visual history/base model active across all $\sigma$. Exact opposite split to SplitBand-WM (which keeps actions $a_t$ in both bands, removes raw pixel history $X_t$ below $\sigma_{\text{cut}} \in [0.14, 0.24]$ in a single shared `1.00x`-NFE network, and substitutes $\phi_{\text{dyn}}(X_t)$); **0 RED**.
- **ICML RLxF Workshop (OpenReview) — NoiseGate: Learning Per-Latent Timestep Schedules as Information Gating in World Action Models**: Learns per-latent frame timestep policy via task rewards inside a Mixture-of-Transformers WAM to gate video-to-action attention; **0 RED**.
- **ICLR 2027 (`AlPtNEYCnw`) — On-Policy Forcing: Autoregressive Video Generation without Bidirectional Distillation**: On-policy AR student distillation using AR real/fake score critics (not critic-free, not noise-band decoupled); **0 RED**.
- **ICLR 2027 (`DTXigl9Qsf`) — Retaining History Is Not Maintaining State: StateCommit for Persistent World Models**: Discrete persistent state tracking under partial observability; **0 RED**.

---
## Part II: arXiv Prefetch Hits (Strictly Pre-December-2026, `<= arXiv:2611.*`)

46. **arXiv:2512.12080** `[cs.CV]` (2025-12-12) — **BAgger: Backwards Aggregation for Mitigating Drift in Autoregressive Video Diffusion Models**: Self-supervised backwards trajectories from drifted rollouts; orthogonal to $\sigma_{\text{cut}}$ decoupling; 0 RED.
47. **arXiv:2610.25634** `[cs.CV]` (2026-10-19) — **Clean Forcing: Drift-Resistant Autoregressive Video Diffusion with a Frozen Base**: Post-hoc LoRA drift corrector on frozen base; 0 RED.
48. **arXiv:2609.38114** `[cs.CV]` (2026-09-29) — **Self-Aligned Forcing: Streaming Video Diffusion with Differentiable Noisy History**: Optimizes differentiable KV history noise level; 0 RED.
49. **arXiv:2512.13019** `[cs.CV]` (2025-12-15) — **SneakPeek: Future-Guided Instructional Streaming Video Generation**: Text-instruction future-frame conditioning; 0 RED.
50. **arXiv:2605.20910** `[cs.CV]` (2026-05-20) — **FlowLong: Inference-time Long Video Generation via Manifold-constrained Tweedie Matching**: Training-free sliding-window inference Tweedie matching; orthogonal to training-time $\sigma_{\text{cut}}$ conditioning partition; 0 RED.
51. **arXiv:2606.11751** `[cs.CV]` (2026-06-10) — **AnchorEdit: Maintaining Temporal Consistency in Multi-turn Image Editing via Causal Memory**: Multi-turn image editing KV memory; 0 RED.
52. **arXiv:2603.14331** `[cs.CV]` (2026-03-15) — **AvatarForcing: One-Step Streaming Talking Avatars via Local-Future Sliding-Window Denoising**: Talking-head audio-video distillation; 0 RED.
53. **arXiv:2608.05663** `[cs.CV]` (2026-08-06) — **Vorch-Streamer: Extending Human Audio-Visual Generation to Real-Time Long-Form Streaming**: Audio-visual streaming avatar; 0 RED.
54. **arXiv:2609.16032** `[eess.IV]` (2026-09-11) — **Conditioning noise is a free regularizer for LoRA fine-tuning**: Histopathology artifact detection; 0 RED.
55. **arXiv:2510.12497** `[cs.LG]` (2025-10-14) — **Mitigating the Noise Shift for Denoising Generative Models via Noise Awareness Guidance**: Inference-time guidance for reverse ODE/SDE noise-level shift; 0 RED.
56. **arXiv:2408.14801** `[q-bio.GN]` (2024-08-27) — **A versatile informative diffusion model for single-cell ATAC-seq**: Bioinformatics; 0 RED.
57. **arXiv:2507.00719** `[physics.flu-dyn]` (2025-07-01) — **Guided Unconditional and Conditional Generative Models for Super-Resolution and Inference of Quasi-Geostrophic Turbulence**: Fluid super-resolution; 0 RED.
58. **arXiv:2610.08626** `[stat.ML]` (2026-10-06) — **Feature Information Dynamics in Diffusion**: I-MMSE information-theoretic analysis of coarse-to-fine feature emergence in static diffusion; supports theoretical motivation, zero world-model/rollout algorithm; 0 RED.
59. **arXiv:2605.26032** `[cs.CV]` (2026-05-25) — **Everything at Every Scale: Scale-Invariant Diffusion with Continuous Super-Resolution**: Multi-resolution image super-resolution; 0 RED.
60. **arXiv:2610.34170** `[eess.IV]` (2026-10-25) — **Cascaded Posterior Sampling With Diffusion Priors for highly Accelerated MRI**: Medical inverse problem; 0 RED.
61. **arXiv:2412.17957** `[cs.CV]` (2024-12-23) — **ArchComplete: Autoregressive 3D Architectural Design Generation**: 3D architecture upsampling; 0 RED.
62. **arXiv:2607.20545** `[cs.AI]` (2026-07-13) — **StrideDiffusion: Accelerating Diffusion Models for Time-series Generation**: Time-series sampler acceleration; 0 RED.
63. **arXiv:2605.19729** `[cs.CV]` (2026-05-19) — **LIFT and PLACE: A Simple, Stable, and Effective Knowledge Distillation Framework for Lightweight Diffusion Models**: Static image KD; 0 RED.
64. **arXiv:2208.13753** `[cs.CV]` (2022-08-29) — **Frido: Feature Pyramid Diffusion for Complex Scene Image Synthesis**: Multi-scale image synthesis; 0 RED.
65. **arXiv:2402.11274** `[eess.IV]` (2024-02-17) — **TC-DiffRecon: Texture coordination MRI reconstruction**: Medical MRI; 0 RED.
66. **arXiv:2604.03353** `[eess.IV]` (2026-04-03) — **NeuralLVC: Neural Lossless Video Compression via Masked Diffusion with Temporal Conditioning**: Video compression; 0 RED.
67. **arXiv:2501.13528** `[cs.CV]` (2025-01-23) — **Diffusion-based Perceptual Neural Video Compression with Temporal Diffusion Information Reuse**: Video compression; 0 RED.
68. **arXiv:2311.15445** `[cs.CV]` (2023-11-26) — **FLAIR: A Conditional Diffusion Framework with Applications to Face Video Restoration**: Face restoration; 0 RED.
69. **arXiv:2608.06231** `[cs.CV]` (2026-08-06) — **EmoWorld: A Decoupled Affective Field for Controllable Emotional Scene Video Generation**: Affective video control; 0 RED.
70. **arXiv:2405.20222** `[cs.CV]` (2024-05-30) — **MOFA-Video: Controllable Image Animation via Generative Motion Field Adaptions**: Frozen I2V optical-flow adapter; 0 RED.
71. **arXiv:2305.18264** `[cs.CV]` (2023-05-29) — **Gen-L-Video: Multi-Text to Long Video Generation via Temporal Co-Denoising**: Multi-window offline co-denoising; 0 RED.
72. **arXiv:2412.09828** `[cs.CV]` (2024-12-13) — **MSC: Multi-Scale Spatio-Temporal Causal Attention for Autoregressive Video Diffusion**: Multi-scale attention efficiency; 0 RED.
73. **arXiv:2311.13073** `[cs.CV]` (2023-11-22) — **FusionFrames: Efficient Architectural Aspects for Text-to-Video Generation Pipeline**: Text-to-video architecture; 0 RED.
74. **arXiv:2310.05922** `[cs.CV]` (2023-10-09) — **FLATTEN: optical FLow-guided ATTENtion for consistent text-to-video editing**: Offline video editing; 0 RED.
75. **arXiv:2608.14790** `[cs.CV]` (2026-08-14) — **Instruction-Based Video Editing by Repurposing an Image Editing Model**: Video editing; 0 RED.
76. **arXiv:2610.18289** `[cs.CV]` (2026-10-13) — **LongForcing: Scaling Temporal Manifold Matching for Long-Horizon World Rollout**: Rollout temporal manifold matching distillation (requires teacher/multi-step rollout training); orthogonal to single-step 1.00x-NFE noise-band decoupling; 0 RED.
77. **arXiv:2512.15702** `[cs.CV]` (2025-12-17) — **End-to-End Training for Autoregressive Video Diffusion via Self-Resampling**: Teacher-free training from scratch via history self-resampling; orthogonal to $\sigma_{\text{cut}}$ raw-history removal + $\phi_{\text{dyn}}$; 0 RED.
78. **arXiv:2611.09795** `[cs.CV]` (2026-11-06) — **AR-Edit: Training-Free Autoregressive Video Editing without Inversion**: Video editing; 0 RED.
79. **arXiv:2609.28923** `[cs.CV]` (2026-09-24) — **ViRDM: Taming Representation Distribution Matching for Few-Step Causal Video Generation**: Representation distribution matching distillation; 0 RED.
80. **arXiv:2608.00079** `[cs.CV]` (2026-07-29) — **LeapTalk: Breaking the Latency-Quality Trade-off in Talking Head Generation**: Talking-head audio avatar; 0 RED.
