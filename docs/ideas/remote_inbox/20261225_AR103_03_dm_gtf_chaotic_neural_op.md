# [Remote Idea Proposal] AR103-03 · DM-GTF: Determining-Mode Spectral Teacher Forcing for Long-Horizon Chaotic Neural Operators

- **ID**: `AR103-03` (`lane: AR103`, `track: solver_wm_neural_op`)
- **Date**: `2026-12-25`
- **Target Venue**: `ICML 2027 Main Track` (8-page main body; strictly Main Track, `position_anchors=0/10`)
- **Branch**: `remote-exp/AR103-03`
- **Experiment Dir**: `experiments/remote_20261225_AR103_03_dm_gtf_chaotic_neural_op`
- **Novelty Audit Verdict**: `YELLOW` (Dual independent zero-shared-context audit: 79 web queries + 12-query `g2` P-Accept 5.7w scan, **0 `RED`**, Auditor A = `GREEN`, Auditor B = `GREEN`; conservative `YELLOW` for foundational predecessor `GTF` `arXiv:2306.04406` and inference-time KKL observer neighbor `Oh et al. 2508.05778`; concurrent 2026-12 `arXiv:2612.*` strictly excluded; 18 arXiv IDs G36 API-verified, `preflight_errors=0`)
- **Compute & Latency Guarantee**: Single RTX 4090 D (24 GB) or A100-80GB, strict FP32 (`allow_tf32=False`), **strictly `1.00x` inference latency, `0` extra parameters** (pure training-time spectral operator disabled at inference; `< 3%` training step overhead).

---

## 1. Core Research Question & Structural Pathology

Autoregressive neural PDE operators (`FNO-2D`, `Modern U-Net`, `SGNO`) remain **severely unsaturated** on long-horizon chaotic 2D turbulence (`2D Kolmogorov Flow Re=1000`, `2D Two-Layer Quasi-Geostrophic Turbulence`), where fine-scale aliasing and spectral pile-up trigger rollout decorrelation and catastrophic blow-up long before ergodic horizons ($T = 200\text{--}4000$ steps; verified across `PDE-Refiner`, `DySLIM`, `Thermalizer`, `Gauillard et al.`). Existing inference-time stabilizers (`PDE-Refiner`, `Thermalizer`, `PhysicsCorrect`) require $3\times\text{--}10\times$ multi-step denoising/projection overhead, while training-time methods hit a three-way mathematical impasse:

1. **Short BPTT ($K \le 5$) & Pushforward (`arXiv:2202.03376`)**: Miss slow compounding high-wavenumber aliasing and nonlinear enstrophy pile-up. A mild spurious high-$k$ growth factor $g_{\text{high}} = 1.06$ per step grows only $1.34\times$ over $K=5$ steps (buried below single-step approximation error) yet explodes by $1.06^{200} = 1.15 \times 10^5$ at free-running inference. Pushforward further detaches prior-step gradients, discarding multi-step credit assignment.
2. **Long Unrolled BPTT ($K = 20\text{--}32 \gg \tau_\lambda$)**: Explodes exponentially along the small low-wavenumber positive-Lyapunov subspace ($\|J_K\| \sim e^{\lambda_1 K \Delta t}$). Gradient clipping rescales the entire parameter gradient by $e^{-\lambda_1 K \Delta t}$, starving high-$k$ dissipative closure modes by $10^{-3}\text{--}10^{-5}\times$, while forward chaotic divergence induces double-penalty blurring of fine-scale filaments.
3. **Isotropic Generalized Teacher Forcing (`GTF`, Hess et al., ICML 2023 Oral, `arXiv:2306.04406`)**: Mixes $\tilde{u}_t = (1-\alpha)\hat{u}_t + \alpha u_t^{\text{GT}}$ uniformly across **all** spatial coordinates/wavenumbers. We identify and prove a previously unrecognized structural pathology on multi-scale PDEs:
   - **The High-Wavenumber Stability Blind Spot (Theorem 1)**: Stabilizing chaotic low-$k$ BPTT requires $\alpha > \alpha_{\min} = 1 - e^{-\lambda_1 \Delta t}$. Because isotropic GTF multiplies the **entire** Jacobian by $(1-\alpha)$, every spurious high-$k$ model instability in the **Hidden Instability Window** $1 < \rho(J_{HH}) < (1-\alpha)^{-1} = e^{+\lambda_1 \Delta t}$ is artificially contracted below unity during training ($(1-\alpha)\rho(J_{HH}) < 1$), receiving exponentially decaying gradients over horizon $K$ and remaining hidden until free-running inference ($\alpha=0$) blows up! Simultaneously, isotropic GTF attenuates high-$k$ backward credit assignment across $s$ steps by $(1-\alpha)^s$, collapsing effective high-$k$ exposure horizon to $O(1/\alpha)$ regardless of $K$.
   - **The Adaptive-to-Model Paradox (Proposition 2)**: Model-adaptive GTF (`aGTF`, Hess et al. 2023 — whether scalar or per-shell!) adapts $\alpha_t$ to the *model's own* Jacobian norm. Whenever the learned operator develops a spurious high-$k$ instability $\rho(J_{HH}) > 1$, `aGTF` responds by *increasing* $\alpha$ on high-$k$ modes, actively shielding the model's numerical instability from BPTT!

---

## 2. Method: Determining-Mode Spectral Teacher Forcing (`DM-GTF`)

Grounded in the **Foias–Prodi (1967)** and **Azouani–Olson–Titi (2014, AOT)** Determining-Mode Synchronization Theorem for dissipative chaotic PDEs—where nudging a finite band of low-wavenumber energy-containing modes $|\mathbf{k}| \le k_d$ exponentially synchronizes the entire infinite-dimensional state, including all slaved high-wavenumber dissipative scales—we introduce **`DM-GTF`**:

### 2.1 Algorithm (4 Lines of PyTorch `rfft2`, Strictly `1.00x` Inference Latency)
1. **Data-Driven Determining Band Identification (1-Time Pre-Compute, Zero Manual $k_d$ Tuning)**:
   From the training trajectories alone (no PDE source code required), compute the time-averaged isotropic Fourier energy spectrum $\bar{E}(k)$ and define the determining cutoff $k_d(\eta)$ as the smallest wavenumber shell capturing cumulative energy fraction $\eta = 0.95$ (typically $|\mathbf{k}| \le k_d$ covers only **~3–6% of total Fourier modes** on $64^2$–$128^2$ grids!). Construct a strictly real, radially even **raised-cosine spectral mask** $M_{\text{det}}(|\mathbf{k}|) \in [0, 1]$ (equals $1$ on $|\mathbf{k}| \le k_d - \delta_k$, smoothly tapers over $[k_d - \delta_k, k_d + \delta_k]$ to prevent real-space Gibbs ringing, and equals **$0$ identically** on all high-wavenumber cascade/dissipative shells $|\mathbf{k}| > k_d + \delta_k$).
2. **Spectral-Split Long-Horizon Unrolled BPTT ($K = 20\text{--}32 \gg \tau_\lambda$)**:
   Between rollout steps $t = 1, \dots, K-1$, apply low-$k$ determining-mode spectral nudging:
   $$\tilde{u}_t = \hat{u}_t + \alpha \, \mathcal{F}^{-1}\!\Big(M_{\text{det}}(|\mathbf{k}|)\,\big(\widehat{u_t^{\text{GT}}}(\mathbf{k}) - \widehat{\hat{u}_t}(\mathbf{k})\big)\Big), \qquad \hat{u}_{t+1} = F_\theta(\tilde{u}_t),$$
   and optimize the **exact same standard multi-step MSE loss** $\mathcal{L} = \frac{1}{K}\sum_{t=1}^K \|\hat{u}_t - u_t^{\text{GT}}\|_2^2$ (evaluated on *pre-nudged* predictions $\hat{u}_t$ across ALL wavenumbers!).
3. **Exact `rfft2` Hermitian Symmetry & Zero Inference Cost**:
   Because $M_{\text{det}}(|\mathbf{k}|) \in [0, 1]$ is strictly real and radially symmetric, `torch.fft.irfft2(M_det * torch.fft.rfft2(diff))` preserves exact conjugate symmetry on $k_y \in \{0, N_y/2\}$ to FP32 machine precision (`< 1e-6`). At inference time, nudging is completely removed ($\alpha \equiv 0$) $\implies$ **strictly `1.00x` inference latency, `0` extra parameters**, applicable verbatim to `FNO-2D`, `Modern U-Net`, and `SGNO`.

### 2.2 Coupled-Jacobian Theory (Addressing Triadic Backscatter $J_{LH}, J_{HL} \neq 0$)
Decompose the one-step Jacobian in Fourier coordinates into determining ($L$: $|\mathbf{k}| \le k_d$) and slaved high-$k$ ($H$: $|\mathbf{k}| > k_d$) blocks, including forward cascade $J_{HL}$ and nonlinear triadic backscatter $J_{LH}$:
$$J_t = \begin{pmatrix} J_{LL} & J_{LH} \\ J_{HL} & J_{HH} \end{pmatrix} \implies M_{\text{DM}} = (I - \mathcal{P}_\alpha) J_t = \begin{pmatrix} (1-\alpha) J_{LL} & (1-\alpha) J_{LH} \\ J_{HL} & J_{HH} \end{pmatrix}.$$

- **Theorem 2 (Coupled Schur-Complement Stabilization & Zero High-$k$ Blind Spot)**:
  1. *Bounded BPTT & AOT Synchronization Under Triadic Coupling*: Whenever the high-$k$ dissipative tail satisfies $\|J_{HH}\|_2 \le \rho_H < 1$ and cross-scale triadic coupling satisfies $\|J_{LH}\|_2 \|J_{HL}\|_2 \le \beta$, the spectral radius of the coupled transition operator $M_{\text{DM}}$ satisfies $\rho(M_{\text{DM}}) < 1$ whenever:
     $$\alpha > 1 - \frac{1}{\|J_{LL}\|_2 + \beta / (1 - \rho_H)}.$$
     Differentiating through $(I - \mathcal{P}_\alpha)$ automatically enforces the **exact same block contraction in reverse-mode BPTT**, bounding adjoints to $O(1)$ for arbitrary $K$ while keeping forward large eddies phase-locked to $u_t^{\text{GT}}$ (eliminating double-penalty blurring of filaments).
  2. *Unattenuated High-$k$ Instability Exposure*: Because both $J_{HH}$ (high-$k$ self-evolution) and $J_{HL}$ (low$\to$high forward enstrophy cascade) carry factor **$1.0$**, any spurious high-$k$ instability $\rho(J_{HH}) > 1$ compounds unattenuated over all $K$ steps and yields unclipped, $O(1)$-SNR BPTT gradients.
  3. *What We Are and Are Not Claiming (Scope Guard)*: Because $J_{LH}$ (high$\to$low backscatter) carries factor $(1-\alpha) \approx 0.75\text{--}0.85$ (still active over effective window $1/\alpha \approx 4\text{--}7$ steps, unlike Pushforward's $0$), `DM-GTF` does not claim zero contraction on strongly coupled purely low-$k$ instabilities; we explicitly map the triadic backscatter regime $\beta \in \{0.1, 0.5, 1.0\}$ in Stage-0a. On non-periodic rectangular domains, `rfft2` generalizes via DCT/DST; unstructured meshes via FEM Laplacian eigenmodes are left for future work.

---

## 3. Benchmarks & Baselines ($\le 2$ Mature Public Benchmarks, Strictly Unsaturated)

### 3.1 Two Complementary Chaotic 2D Turbulence Benchmarks (Pure PyTorch GPU, Zero Giant Tarballs)
1. **Benchmark 1 (Primary): 2D Kolmogorov Flow ($Re=1000$, $k_f=4$, $0.1\mathbf{u}$ linear drag)**
   - *Protocol*: $256^2 \to 64^2$ pseudo-spectral FP64 DNS with $2/3$ Orszag dealiasing ($\Omega=[0, 2\pi]^2$, $\nu=10^{-3}$, $\delta t_{\text{sim}}=0.001$, macro-step $\Delta t = 0.1$, matching `DySLIM` ICML 2024 `2402.04467` & `PDE-Refiner` NeurIPS 2023 `2308.05732`; explicitly avoiding `APEBench`'s laminar default $Re=100$ and `Li et al.`'s short $T=20$ NS!).
   - *Splits & Anti-Leakage*: 128 train / 16 val / 32 test trajectories with disjoint seeds, $20\text{s}$ attractor spin-up, verified zero IC overlap via $t>0$ multi-step trajectory fingerprints, verified $\lambda_1 \approx 0.3\text{--}0.5\text{ s}^{-1}$ and $k^{-3}$ enstrophy spectrum. Eval rollout horizon: **$T = 200$ and $T = 1000$ steps** ($\gg 3\tau_\lambda$).
2. **Benchmark 2 (Multi-Field Baroclinic Turbulence): 2D Two-Layer Quasi-Geostrophic (QG) Turbulence (`torch_qg`, `Thermalizer` ICML 2025 `2503.18731`)**
   - *Protocol*: Pure PyTorch $\ge 2.0$ GPU solver (`Chris-Pedersen/torch_qg`), $256^2 \to 64^2$ ($4\times$ downsampled), 2 coupled potential vorticity fields $q \in \mathbb{R}^{2\times 64\times 64}$, standard eddy-resolving parameters ($L=10^6\text{m}, U_1=0.025, U_2=0, r_{ek}=5.787\times 10^{-7}, \beta=1.5\times 10^{-11}, r_d=15\text{km}, \delta=0.25$), $\delta t=3600\text{s}$, macro-step $\Delta t = 5\delta t$, evaluated over **$T = 500$ and $T = 4000$ steps** (where `Thermalizer` verified baseline `U-Net`/`DRN` diverge completely!).

### 3.2 Three Orthogonal Backbones (Proving Architecture-Agnostic `1.00x` Gain)
- **`FNO-2D`** (4-layer spectral operator, `modes=16`, `width=48/64`)
- **`Modern U-Net` (`ConvNeXt-UNet` / `PDEArena U-Net`)** (spatial multi-scale conv operator, acute high-$k$ aliasing)
- **`SGNO`** (`arXiv:2602.18801`, spectral-generator operator — proving `DM-GTF` stacks orthogonally atop SOTA stable architectures!)

### 3.3 Steelmen, 5 Lethal `Veto-1` Trivial Baselines & $2\times 2$ Factorial Ablations
All training-only arms share **identical network weights, identical `1.00x` inference code, strict FP32 (`allow_tf32=False`), and matched optimizer/step budget**:
- **Core Baselines**: `1-step MSE`, `Pushforward (K=4, K=16)` (`2202.03376`), `BPTT-5` (strong short-unroll steelman), `BPTT-24 (tuned grad-clip)`.
- **`Veto-1A` (`Isotropic GTF`, Hess et al. ICML'23 `2306.04406`)**: $K=24$, swept $\alpha \in \{0.05, 0.15, 0.25, 0.35\}$ (report its BEST!).
- **`Veto-1B` (`BPTT-5 + Sobolev H1 / Log-Spectrum Loss`)**: 3-line high-$k$ spectral weighting on strong short BPTT.
- **`Veto-1C` (`Isotropic GTF + Sobolev H1 Loss`)**: Deadliest combined trivial baseline (tests whether upweighting high-$k$ loss inside isotropic GTF eliminates the contraction blind spot).
- **`Veto-1D` (`STF` `2110.07238` + `Model-Adaptive aGTF` `2306.04406`)**: Temporal periodic forcing (every $\tau$ steps) + both scalar and per-shell model-adaptive `aGTF` (directly verifying Proposition 2's shielding paradox!).
- **`Veto-1E` (`StableBPTT` ICLR'24 Oral `2405.02041` + `DySLIM` ICML'24 `2402.04467` + `MNO` `2106.06898`)**: Strongest published training-time chaotic PDE baselines.
- **Inference-Overhead Reference Ceiling (Clearly Tagged `>1.00x` Latency)**: `PDE-Refiner` (`3x` latency) / `Thermalizer` (`>5x` latency) on 2D Kolmogorov / QG for wall-clock Pareto framing.
- **$2\times 2$ Mechanism Factorial & Sign-Flip Ablations**:
  - `(0,0)` `BPTT-24` | `(1,0)` `Forward-Only DM-GTF` (detached nudge: tests backward explosion!) | `(0,1)` `Backward-Only DM-Adjoint` (backward spectral hook on free rollout: tests forward double-penalty!) | `(1,1)` **`Full DM-GTF`**.
  - **Sign-Flip Falsifier**: `High-Pass GTF` (nudge ONLY $|\mathbf{k}| > k_d$, leave $|\mathbf{k}| \le k_d$ free — MUST fail catastrophically!).
  - **Continuous $\eta$ Sweet-Spot Curve**: Sweep $\eta \in \{0.00, 0.80, 0.90, 0.95, 0.98, 1.00\}$ continuously interpolating `BPTT-24` ($\eta=0$) $\to$ `DM-GTF` ($\eta=0.95$) $\to$ `Isotropic GTF` ($\eta=1.00$).

---

## 4. Two-Stage Execution Contract & Hard Pass/Stop Gates

### Stage-0a: 5-Min Coupled Microscope + 1-Seed 2D Kolmogorov `Veto-1` Gauntlet (~0.4–0.6 GPUh)
1. **Part 0a-1 (Synthetic Coupled Two-Band Chaotic Microscope, ~5 min)**:
   - Known-$\lambda(k)$ two-band chaotic system ($L$: chaotic Lorenz-96 / low-$k$ modes with $\lambda_1\Delta t = 0.30$; $H$: dissipative high-$k$ modes coupled via quadratic advection/backscatter $\beta \in \{0.1, 0.5, 1.0\}$).
   - Directly measure learned $\rho(J_{HH})$ via exact autograd, $K=24$ gradient norm & per-band SNR, $2\times 2$ factorial, `aGTF`, `High-Pass GTF`, and sharp vs raised-cosine taper.
   - *Pass Check*: `Isotropic GTF` & `aGTF` drift into $\rho(J_{HH}) \in (1, (1-\alpha)^{-1})$ and diverge at $T=200$, `BPTT-24` gradient explodes $>10^2\times$, `High-Pass GTF` collapses, while `Full DM-GTF` keeps gradients $O(1)$, pins $\rho(J_{HH}) < 1$, and beats both `Forward-Only` and `Backward-Only`.
2. **Part 0a-2 (Real 2D Kolmogorov $Re=1000$, `FNO-2D`, 1 seed, all 12 arms including `Veto-1A..E`)**:
   - *Headroom Check*: Confirm `BPTT-5` and `Isotropic GTF` are genuinely unsaturated (e.g., `Corr>0.8` VPT $< 60\%$ of $T=200$ OR $T=500$ high-$k$ log-spectrum MSE $> 0.15$ / rollout divergence).
   - *Hard Promotion Gate*: `DM-GTF` MUST beat the **best of ALL Veto-1 baselines (`Veto-1A/B/C/D/E`, `BPTT-5`, `Pushforward`)** by **`>= +15%` Decorrelation Time (`VPT` at `Corr>0.8`)** OR **`>= 25%` reduction in long-horizon ($T=200\text{--}500$) High-$k$ Log-Spectrum Error & Vorticity-PDF Wasserstein-1**, with higher/equal $T=500$ survival rate and **`<= 1.02x` (exact `1.00x`) inference latency**.
   - *Hard STOP Rule*: If **ANY** of `Veto-1A (Isotropic GTF)`, `Veto-1B (BPTT-5 + H1)`, `Veto-1C (Isotropic GTF + H1)`, or `Veto-1D (STF)` matches or beats `DM-GTF` (within `< 10%` VPT AND `< 15%` high-$k$ Spec-MSE / W1), **IMMEDIATELY `HARD STOP` at Stage-0a**.

### Stage-0b: Frozen-Hyperparam Cross-Backbone & Cross-PDE Validation (~1.8–2.5 GPUh, 3 Seeds)
- **Strict Hyperparameter Lock**: Freeze $(\alpha, \eta=0.95)$ calibrated ONLY on 2D Kolmogorov `FNO-2D`, and transfer verbatim with **zero re-tuning** to **`Modern U-Net`**, **`SGNO`**, and **2D Two-Layer QG Turbulence (`torch_qg`)** across 3 disjoint seeds.
- **Promote to Tier-1 / Full Paper** if `DM-GTF` wins across $\ge 2/3$ backbones on BOTH `2D Kolmogorov ($T=1000$)` and `2D Two-Layer QG ($T=4000$)` with `>= +15%` VPT or `>= 25%` high-$k$ Spec-MSE / W1 reduction at strictly `1.00x` inference latency.

---

## 5. Planned ICML 2027 Main Paper Figure & Table Blueprint (4 Figs + 2 Tables)

1. **Fig. 1 (Hero Mechanism & Blind-Spot Proof)**: Left — Spectral determining-mode split ($|\mathbf{k}|\le k_d$ ~5% AOT-nudged vs $|\mathbf{k}|>k_d$ ~95% free cascade); Right — Microscope verification of the $(1, (1-\alpha)^{-1})$ Stability Blind Spot (`Isotropic GTF` & `aGTF` vs `DM-GTF`) and gradient norm across $K = 4 \to 48$.
2. **Fig. 2 (Forensic Turbulence Probes on 2D Kolmogorov $Re=1000$)**: (a) Per-shell BPTT gradient SNR ($k=1\dots 32$); (b) $T=500$ radially-averaged energy/enstrophy spectrum $E(k)$ vs DNS $k^{-3}$ slope; (c) $T=1000$ decorrelation & survival curves.
3. **Table 1 (Main Multi-Backbone × Multi-PDE Results, 3 seeds)**: `2D Kolmogorov` & `2D Two-Layer QG` × `{FNO-2D, Modern U-Net, SGNO}` vs all baselines (`1-step`, `Pushforward`, `BPTT-5`, `BPTT-24`, `Veto-1A..E`, `DySLIM`, `MNO`, plus `PDE-Refiner`/`Thermalizer` latency reference) reporting VPT (`Corr>0.8`), High-$k$ Log-Spec MSE, Vorticity/PV W1, Long-Rollout Survival %, and Inference Latency (ms).
4. **Table 2 ($2\times 2$ Factorial & Sign-Flip Ablation)**: `BPTT-24` vs `Forward-Only DM-GTF` vs `Backward-Only DM-Adjoint` vs `High-Pass GTF` vs `Sharp vs Raised-Cosine` vs `Full DM-GTF`.
5. **Fig. 3 (Continuous $\eta$ Sweet-Spot & Horizon $K$ Scaling)**: Sweeping $\eta \in [0, 1]$ continuously from `BPTT-K` ($\eta=0$) through `DM-GTF` ($\eta=0.95$) to `Isotropic GTF` ($\eta=1.0$), plus unroll horizon $K \in \{4, 8, 16, 24, 32, 48\}$.
6. **Fig. 4 (Long-Horizon Vorticity & PV Field Visualizations)**: Qualitative snapshots at $t = 1\tau_\lambda, 5\tau_\lambda, 20\tau_\lambda$ contrasting crisp filaments (`DM-GTF`) against double-penalty blur (`BPTT-24`) and high-$k$ spectral blowup (`BPTT-5`, `Isotropic GTF`).
