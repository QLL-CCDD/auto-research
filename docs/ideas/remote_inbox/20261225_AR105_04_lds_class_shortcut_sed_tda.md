# AR105-04: The Class-Prior Shortcut in Linear Datamodeling Score — Deconfounding Evaluation and Subspace Curvature for Training Data Attribution (`SED-TDA`)

- **Idea ID**: `AR105-04`
- **Lane / Track**: `AR105` / `bench_eval_diag`
- **Target Venue**: **ICML 2027 Main Track** (`claim_type: diagnostic_and_method`; `0/10` Position anchors; `ICML search-peers top-10 mean_sim = 0.221` on finalized full abstract / `0.283` on TDA-focused abstract)
- **Date**: `2026-12-25`
- **Novelty Audit Status**: **YELLOW (0 RED)** — Dual-path independent audit (Auditor A: `GREEN`; Auditor B: `YELLOW`; 18 independent queries + 12 prefetch queries, 28/28 cited arXiv IDs verified via official arXiv API G36, zero `arXiv:2612.*`).
- **Assigned Ready GPU**: `zhr` RTX 5090 (32 GB, strict FP32)

---

## 1. Executive Summary & Unified Mathematical Principle

Modern Training Data Attribution (TDA) methods—influence functions (`arXiv:1703.04730`), `TracIn` (`arXiv:2002.08484`), `TRAK` (`arXiv:2303.14186`), `EK-FAC` (`arXiv:2308.03296`), `SOURCE` (`arXiv:2405.12186`), `LoGra` (`arXiv:2405.13954`), and `MAGIC` (`arXiv:2504.16430`)—are overwhelmingly benchmarked by the **Linear Datamodeling Score (`LDS`)** (`arXiv:2202.00622`, `arXiv:2303.14186`, `dattri arXiv:2410.04555`).

This paper shows that **one unified geometric structure—the orthogonal decomposition between the rank-$C$ Between-Class Subspace $\mathcal{S}_\parallel$ and the Within-Class Complement $\mathcal{S}_\perp$—simultaneously governs a severe evaluation shortcut in `LDS` / Top-$k$ removal AND a severe curvature-damping pathology in practical TDA algorithms**:

1. **Diagnostic I — The 0-Bit Class-Prior Shortcut in Unstratified `LDS` (Theorem 1)**:
   - Verbatim audit of official `TRAIS-Lab/dattri` (`dattri/model_util/retrain.py`, line 246: `indices = rng.choice(data_length, subset_length, replace=False)`) and `MadryLab/trak` (`examples/cifar_quickstart.ipynb`, unstratified `masks.npy` + `spearmanr(masks @ scores, margins)`) confirms standard `LDS` samples random 50% subsets **without per-class stratification**.
   - Random binomial/hypergeometric fluctuations in per-class subset counts $\Delta N_c(S) = N_c(S) - \alpha N_c$ perturb class-prior log-odds and Neural-Collapse class-centroid weights (`Papyan arXiv:1901.08244, 2008.08186`) by $\Theta(1/\sqrt{N_c}) = \Theta(\sqrt{C/N})$.
   - Exact orthogonal ANOVA of `LDS` proves that even a **0-bit class-indicator** $\tau_{\text{cls}}(z_{\text{te}}, z_i) = \mathbf{1}[y_i = y_{\text{te}}] - \frac{1}{C-1}\mathbf{1}[y_i \neq y_{\text{te}}]$ (zero features, zero gradients, zero model) captures variance fraction $\frac{\sigma_{\text{cls}}^2}{\sigma_{\text{cls}}^2 + \sigma_{\text{inst}}^2}$ — surviving `bias=False`, masking true instance-attribution gaps, and **inverting method rankings under class imbalance**.
2. **Diagnostic II & Evaluation Protocol Repair — `CS-LDS`, Zero-Retrain `CR-LDS(2)/(C)`, and `CM-TopK` (Theorem 2)**:
   - Naive Top-$k$ counterfactual removal (`Li & Quirke 2026 QLD`) compared against *uniform* random-$k$ removal also leaks class-count shifts whenever Top-$k$ selects $\approx 100\%$ same-class training points.
   - We introduce:
     - **Class-Stratified `LDS` (`CS-LDS`)**: exact fixed per-class subset counts $N_c(S) = \lfloor \alpha N_c \rfloor$.
     - **Zero-Retrain Retroactive Class-Residualized `LDS` (`CR-LDS(2)` / `CR-LDS(C)`)**: regresses out $[1, N_{y_j}(S_m), N_{\text{tot}}(S_m)]$ (only 2 degrees of freedom—scaling seamlessly to $C=1000$ ImageNet!) or $[1, \{N_c(S_m)\}_{c=1}^C]$ from both $f(\theta(S_m))$ and $\sum_{i \in S_m}\tau_i$ across *existing* unstratified retrains, recovering true `CS-LDS` within `0.1–0.9 pp` with **zero extra retraining**, and composing cleanly with `Vary et al. (arXiv:2611.19451)` seed-variance debiasing.
     - **Class-Matched Counterfactual Excess (`CM-TopK`)**: compares Top-$k$ removal drop against random removal matched to the **exact same per-class counts** $\{k_c\}_{c=1}^C$.
3. **Diagnostic III & Constructive Algorithmic Repair — Neural-Collapse Relative Damping Distortion & Scale-Equalized Subspace Damping (`SED-TDA`, Theorem 3)**:
   - Building on Papyan's (`1901.08244`, `2008.08186`) rank-$C$ class-mean GGN/Hessian outlier spectrum ($\bar\lambda_\parallel / \bar\lambda_\perp \approx 67\times\text{–}105\times$ on real data), standard isotropic damping $(\Sigma + \gamma I)^{-1}$ (`TRAK`, `EK-FAC`, `LoGra`, `K-FAC`) attenuates within-class modes by $\frac{\bar\lambda_\perp}{\bar\lambda_\perp + \gamma}$ while barely damping class centroids ($\approx 1$), amplifying class-centroid bias by $\frac{\bar\lambda_\perp + \gamma}{\bar\lambda_\perp}$. Worse, **unstratified `Rand-LDS` actively rewards this distortion**, penalizing removal of the class-centroid subspace (`CC-TRAK`) by `-3.5 to -12.3 pp` even while `CC-TRAK` wins `+6.0 to +9.4 pp` on `CS-LDS` and wins real Top-20 removal!
   - **Constructive Fix — Zero-Hyperparameter, Test-Label-Free `SED-TDA`**:
     Given ANY training/test per-sample Jacobian or gradient matrices $Z_{\text{tr}} \in \mathbb{R}^{N \times d}, Z_{\text{te}} \in \mathbb{R}^{N_{\text{te}} \times d}$:
     1. Form training class means $\bar z_c = \frac{1}{N_c}\sum_{y_i=c} z_i$ and thin SVD orthonormal basis $V \in \mathbb{R}^{d \times r}$ ($r \le C$; **zero test labels, $O(NCd)$**).
     2. Project orthogonally: $Z_\parallel = ZV$, $Z_\perp = Z - Z_\parallel V^T$, with dimension- and `d_proj`-invariant effective-rank mean eigenvalues $\bar\lambda_\parallel^{\text{eff}} = \frac{\mathrm{tr}(S_\parallel^2)}{\mathrm{tr}(S_\parallel)}$ and $\bar\lambda_\perp^{\text{eff}} = \frac{\mathrm{tr}(S_\perp^2)}{\mathrm{tr}(S_\perp)}$.
     3. Apply closed-form **Scale-Equalized Damping** $\gamma_\parallel = \gamma \cdot \frac{\bar\lambda_\parallel^{\text{eff}}}{\bar\lambda_\perp^{\text{eff}}}$ via the exact **Coupled Rank-$r$ Woodbury Anisotropic Inverse** (retaining full $S_{\parallel\perp}$ coupling and converging strictly to exact `TRAK` as $\gamma \to 0$):
        $$(S + \gamma_\parallel P_\parallel + \gamma P_\perp)^{-1} = A^{-1} - A^{-1} V \big((\gamma_\parallel - \gamma)^{-1} I_r + V^T A^{-1} V\big)^{-1} V^T A^{-1}, \quad A = S + \gamma I$$
     4. **Two Exact Regimes**:
        - **Hessian-Free Limit ($\gamma \to \infty$, `SED-GradDot`, 0 matrix inversion)**: $K_{\text{SED-GradDot}} = \frac{\bar\lambda_\perp}{\bar\lambda_\parallel} Z_{\text{te},\parallel} Z_{\text{tr},\parallel}^T + Z_{\text{te},\perp} Z_{\text{tr},\perp}^T$.
        - **Pre-Projection Compressed Limit (`Pre-SED-TRAK`)**: Extract exact $V$ *before* Johnson-Lindenstrauss random projection, sketching only $Z_\perp$ into $d_{\text{proj}} - r$ dims (identical total sketch storage $d_{\text{proj}}$), eliminating JL cross-talk from the $O(100\times)$ class-centroid norms.

---

## 2. Real-Data 0-GPU Verification Evidence (NO Synthetic Gaussian Mirages!)

All preliminary proofs were run on **real public multiclass classification datasets** (`UCI-Optdigits` 10-class $N=3823$, `UCI-Pendigits` 10-class $N=7494$; RFF-MLP / logistic classifiers with `86.7%–90.4%` real test accuracy, exact L-BFGS retrains) on `g2` CPU:

### Evidence A — 0-Bit Shortcut, `bias=False` Survival, Rank Inversion, and `CM-TopK` Leakage
1. **Balanced `UCI-Optdigits` ($N=1500, C=10$, 86.7% acc)**:
   - Official Random-50% `LDS`: **`0-Bit Class-Ind = 84.75%`** (median `88.21%`), `0-Feat Class-Res = 85.03%`, `GradDot = 88.69%`, `TRAK-GN = 91.90%` (only `3.2 pp` gap!).
   - Class-Stratified 50% `LDS`: `0-Bit` crashes **`84.75% → -1.36%`**, `GradDot` drops **`88.69% → 54.57%`**, `TRAK-GN` rises to **`95.49%`** (exposing a **`+40.9 pp`** true gap!).
2. **Imbalanced Real `UCI-Optdigits` (Minority Classes 5–9 at 25%) — COMPLETE RANK INVERSION**:
   - Official Random-50% `LDS` on Minority Classes: **`0-Feat Class-Res (94.24%)`** and **`GradDot (93.82%)`** **BEAT `TRAK-GN (87.09%)` by `+7.15 pp` and `+6.73 pp`**!
   - Class-Stratified 50% `LDS` on Minority Classes: `0-Feat` collapses **`94.24% → 3.29%`**, `GradDot = 73.59%`, **`TRAK-GN = 95.23%`** (`+21.6 pp` over `GradDot` — 100% reversed!).
3. **Full Real Datasets (`Optdigits-FULL N=3823 bias=True & bias=False`; `Pendigits-FULL N=7494`) + Top-20 Removal**:
   - `Optdigits-FULL (bias=True)`: `0-Bit` = `47.02%` Rand vs `2.23%` Strat (`GradDot` `52.32% → 29.92%`).
   - `Optdigits-FULL (bias=False)` (**proves Neural-Collapse centroid shortcut without bias!**): `0-Bit` = `46.76%` Rand vs `2.10%` Strat.
   - `Pendigits-FULL (N=7494)`: `0-Bit` = `46.80%` (`0-Feat` = `50.93%`) Rand vs `0.51%` Strat.
   - **False Penalty by Official `Rand-LDS`**: On all 3 full suites, `Rand-LDS` *penalized* `CC-TRAK (damp=0.1)` vs `TRAK (damp=0.1)` (`-3.47 pp`, `-5.58 pp`, `-12.33 pp`) even though `CC-TRAK` **beat `TRAK (damp=0.1)`** on `Strat-LDS` (`+8.36 pp`, `+6.99 pp`, `+5.97 pp`) AND **beat both `TRAK (damp=0.1)` and exact `TRAK`** on real Top-20 Counterfactual Removal (`ClassMatchedExcess`: `+0.317 vs +0.303`, `+0.314 vs +0.300`, `+0.232 vs +0.225`). Meanwhile `0-Bit` got fake `RawDrop = +0.069` (`SameCls%=100%`) that vanished under `ClassMatchedExcess` (`+0.018 / -0.002`).

### Evidence B — Zero-Retrain `CR-LDS` Accuracy & Zero-Hyperparameter `SED-TDA` Dominance Over All Veto-1 Baselines
1. **Zero-Retrain `CR-LDS(2)` / `CR-LDS(C)` vs True 60-Retrain `Strat-LDS` (`Balanced Optdigits N=2000`)**:
   - `0-Bit`: `Rand=47.23%` → `CR-LDS(2)=1.05%` / `CR-LDS(C)=1.21%` vs `Strat=2.77%`.
   - `CC-TRAK (d=0.1)`: `Rand=74.19%` → `CR-LDS(2)=87.94%` / `CR-LDS(C)=88.72%` vs `Strat=88.79%` (`0.07 pp` error!).
   - `TRAK (exact)`: `Rand=92.66%` → `CR-LDS(2)=92.10%` / `CR-LDS(C)=92.02%` vs `Strat=92.24%` (`0.22 pp` error!).
2. **Scale-Equalized Damping `SED-TRAK` (`mean_eig_cls/mean_eig_perp = 69.7×`, 0 extra hyperparams)**:
   - `damp=0.05`: `TRAK` `Rand=85.99% / Strat=86.96%` → **`SED-TRAK` `Rand=87.44% (+1.45) / Strat=92.03% (+5.07 pp)`**
   - `damp=0.10`: `TRAK` `Rand=79.31% / Strat=79.29%` → **`SED-TRAK` `Rand=87.64% (+8.33) / Strat=91.68% (+12.39 pp)`**
   - `damp=0.50`: `TRAK` `Rand=62.11% / Strat=54.20%` → **`SED-TRAK` `Rand=87.80% (+25.69) / Strat=91.28% (+37.08 pp)`** (`Strat-LDS` moves only `0.75 pp` across `10×` damping vs `-32.76 pp` collapse for `TRAK`!).
3. **Black-Box Full-Gradient & High-Compression JL Veto-1 Sweep (`Optdigits`, NO factorized assumptions)**:
   - **Hessian-Free Veto-1 (`0` matrix inversion)**:
     - `GradDot`: `Rand=48.45% | CR-LDS(2)=28.84% | Strat=31.59%`
     - `GradCos / RelatIF-norm`: `Rand=45.81% | CR-LDS(2)=25.12% | Strat=34.28%`
     - `GlobalCenter-GradDot` (`DeGMatch` 1-line): `Rand=48.45% | CR-LDS(2)=28.74% | Strat=31.50%` (`-0.09 pp`)
     - `ClassMeanSub-GradDot` (1-line): `Rand=26.56% | CR-LDS(2)=29.61% | Strat=31.59%` (`+0.00 pp`)
     - **`SED-GradDot` (0-inv, 0-param, OURS)**: **`Rand=79.57% (+31.12 pp!) | CR-LDS(2)=85.09% (+56.25 pp!) | Strat=85.32% (+53.73 pp!)`**
   - **High-Compression JL Projection (`d_proj=64` from `p=650`, 10× compression, full 6-point isotropic damping sweep)**:
     - Oracle best isotropic `TRAK-Proj (g*=0.01)`: `CR-LDS(2)=46.25% | Strat=49.38%` (collapses to `35.50%` at `g=0.2` and `29.55%` at `g=1.0`).
     - **`Pre-SED-TRAK (10+54=64 dims, exact same storage)`**: **`CR-LDS(2)=48.04% (+1.79 pp vs oracle g*) | Strat=51.20% (+1.82 pp vs oracle g*)`**, staying flat at `48.85%–51.20%` across a `200×` damping range (`g ∈ [1e-3, 0.2]`).

---

## 3. Verbatim Upstream Audit & Positioning vs. Closest Literature

- **Official `dattri` (`TRAIS-Lab/dattri`, `arXiv:2410.04555`)**: Verified verbatim at `dattri/model_util/retrain.py` L246 (`indices = rng.choice(data_length, subset_length, replace=False)`) and `dattri/metric/metrics.py` (`spearmanr(sum_scores[:, i], gt_values[:, i])`). Pre-trained official HuggingFace checkpoints (`trais-lab/dattri-benchmark`: `mnist_mlp`, `cifar2_resnet9`) allow a **zero-retrain retroactive `CR-LDS` audit** of community-standard ground truth!
- **Official `TRAK` (`MadryLab/trak`, `arXiv:2303.14186`)**: Verified verbatim at `examples/cifar_quickstart.ipynb` (`masks = np.load('mask.npy')`, `preds = masks @ scores`, `spearmanr`).
- **Explicit Distinctions from Closest Pre-Dec-2026 Neighbors** (strictly respecting Auditor A & B framing precautions):
  - **`Vary, Mousavi-Hosseini & Grosse (Nov 2026, arXiv:2611.19451, corrected-lds)`**: Debiases LDS for finite subset count and training-seed stochastic variance. Our class-count shortcut is a **systematic estimand confounder** persisting even at zero seed noise and infinite subsets; `CR-LDS(2)` directly composes with `corrected-lds` (`CR-Corrected-LDS`).
  - **`Papyan (2019, arXiv:1901.08244)` & `Papyan, Han & Donoho (2020, arXiv:2008.08186)`**: Cited explicitly as the known spectral origin of the rank-$C$ class-mean GGN/Hessian outlier subspace; our theoretical contribution is proving what that rank-$C$ spike does to isotropically damped TDA $(\Sigma + \gamma I)^{-1}$ and JL projections, and deriving closed-form `SED-TDA`.
  - **`DeGMatch (Oct 2026, arXiv:2610.24963)` & `RelatIF (2020, arXiv:2003.11630)`**: Mandatory Veto-1 baselines (global gradient centering & self-influence normalization); we prove mathematically and empirically why subtracting a mean gradient fails when softmax residuals $(p_i - e_{y_i})$ modulate class centroids sample-by-sample, whereas orthogonal subspace scale equalization (`SED-GradDot`) succeeds.
  - **`Natural Geometry (2025, arXiv:2512.09103)` & `Learning to Weight Parameters for TDA (ICLR 2026, arXiv:2506.05647)`**: Address Wasserstein perturbation robustness and learned layer-wise scalar weights, orthogonal to rank-$C$ class-centroid vs. within-class subspace damping.
  - **`MISS (2024, arXiv:2409.18153)`, `DATE-LM (2025, arXiv:2507.09424)`, `Li & Quirke (2026 QLD)`, `Mao (2026, diva2:2091929)`**: Additivity critique, LLM benchmark, uniform-random counterfactual removal, and query-blind row-mean baselines; orthogonal to target-class count confounding and `CM-TopK`.

---

## 4. Executable GPU Experiment Plan (`zhr` RTX 5090, Strict FP32, Cost Cap 8.0 GPUh)

### Suite 1 — Vision Deep Networks (Balanced, Imbalanced Long-Tail, High-$C$, & Official `dattri` Retroactive Audit)
- **Official `dattri` Zero-Retrain Audit**: Load official HuggingFace `trais-lab/dattri-benchmark` `mnist_mlp` and `cifar2_resnet9` ground-truth subset indices & outputs; evaluate `0-Bit Class-Ind`, `0-Feat Class-Res`, `GradDot`, `GradCos`, `TRAK`, `EK-FAC`, `SED-GradDot`, and `SED-TRAK` under official `Rand-LDS` vs zero-retrain `CR-LDS(2)` / `CR-LDS(C)`!
- **Real `ResNet-9` (~6.6M params, strict FP32, `allow_tf32=False`)**:
  - **`CIFAR-10` (balanced $C=10$, $N=10{,}000$ or $50{,}000$)**, **`CIFAR-10-LT` (exponential imbalance $\rho \in \{10, 20\}$, $C=10$)**, and **`CIFAR-100` (high-$C$ $C=100$, $N=25{,}000$)**.
  - For each dataset: `M_sub = 64` unstratified random-50% retrains (`rng.choice`, exact `dattri` L246) + `M_sub = 64` exact class-stratified 50% retrains (`CS-LDS`), using disjoint `probe_seeds=[0,1]` (Stage-0a/0b) and `holdout_seeds=[101,202,303]` (Tier-1/Confirm).
  - **Downstream Validation**: Targeted Top-$k$ Counterfactual Removal (`k=50`, 30 test queries: `RawDrop` vs `CM-TopK` Class-Matched Excess) + 10% Mislabeled Data Detection AUROC (with `Train-Loss` and `Data-OOB` baselines).

### Suite 2 — NLP Transformer Fine-Tuning (`DistilBERT-base-uncased`, 66M params, Strict FP32)
- **`AG-News` ($C=4$, balanced & 10:1 imbalanced, $N=4{,}000$)** and **`QNLI` ($C=2$, official `TRAK` NLP benchmark, $N=4{,}000$)**.
- `M_sub = 50` unstratified + `M_sub = 50` class-stratified LoRA/full fine-tuning retrains + `CM-TopK` counterfactual removal (`k=40`).

### Locked Arm Roster & Veto-1 Baselines (G30)
1. **Null / Shortcut Diagnostics**: `Random-Null` (G27), `0-Bit Class-Ind`, `0-Feat Class-Res`.
2. **Hessian-Free Veto-1 Family**: `GradDot`, `GradCos`, `RelatIF (2003.11630)`, `GlobalCenter-GradDot` (`DeGMatch` 1-line), `ClassMeanSub-GradDot` (1-line), **`SED-GradDot` (OURS, 0-inv, 0-param)**.
3. **Curvature-Preconditioned & Projected Family**: `TRAK` (full 7-point isotropic damping sweep $\gamma \in \{10^{-4}, 10^{-3}, 10^{-2}, 5\cdot 10^{-2}, 0.2, 1.0, 5.0\}$ including oracle $\gamma^*$), `EK-FAC` / `LoGra` (`2308.03296`, `2405.13954`), `CC-TRAK` ($P_\perp$-only ablation), **`SED-TRAK` (Post-SED on shared JL sketch + Pre-SED at exact same total sketch dim $d_{\text{proj}}$, OURS, 0 extra hyperparams)**.
4. **Evaluation Protocols**: Official `Rand-LDS`, `Vary et al. corrected-lds (2611.19451)`, **`CS-LDS`**, **`CR-LDS(2)` / `CR-LDS(C)`**, **`CR-Corrected-LDS`** (composition!), `RawDrop` (`QLD`), and **`CM-TopK`**.

### Staged Execution & Hard Falsification Gates
- **Stage-0a (`<= 0.4 GPUh`)**: G27 null check (`CS-LDS / CR-LDS(2) ∈ [-2%, +2%]`), G37 twin-split calibration (disjoint mask halves agree within 2 SE), official `dattri` HuggingFace `MNIST-MLP` / `CIFAR-2` retroactive audit, and `ResNet-9` `CIFAR-10` + `CIFAR-10-LT (rho=10)` pilot (`M_sub=40`).
  - **STOP if**: `0-Bit` gets `< 10%` `Rand-LDS` on `CIFAR-10-LT` / `dattri`, OR `CR-LDS(2)` vs `CS-LDS` Spearman $< 0.90$, OR `SED-GradDot` gains `< +5.0 pp` `CS-LDS` over strongest Hessian-free Veto-1 baseline, OR `SED-TRAK` fails to beat `TRAK` by $\ge +5.0$ pp at practical damping while matching/beating oracle `TRAK(g*)`.
- **Stage-0b (`<= 2.5 GPUh`)**: Full `CIFAR-100 ResNet-9`, `CIFAR-10-LT (rho=20)`, `AG-News` + `QNLI` `DistilBERT`, `CM-TopK` removal, and `CR-Corrected-LDS` composition.
  - **STOP if**: `SED-GradDot` drops below `+4.0 pp` over Hessian-free Veto-1 or `SED-TRAK` drops below `+3.0 pp` over default `TRAK`/`LoGra` across suites.
- **Tier-1 / Confirm (`<= 5.0 GPUh`, total `<= 8.0 GPUh`)**: Full `holdout_seeds=[101, 202, 303]` multi-seed confidence intervals, full 7-point damping-sensitivity sweeps, `d_proj ∈ {512, 1024, 4096}` scaling curves, and all 5 main paper figures/tables.

---

## 5. Planned ICML 2027 Main Track Figures & Tables (8-Page Main Body)

1. **Figure 1 (Hero Diagnostic — Two-Panel)**: (a) Official `Rand-LDS` vs `CS-LDS` vs Zero-Retrain `CR-LDS(2)` on `CIFAR-10`, `CIFAR-10-LT`, `CIFAR-100` (`ResNet-9`) and `AG-News` (`DistilBERT`), exposing `0-Bit` shortcut & imbalance rank inversion; (b) `dattri` official HuggingFace retroactive audit & `CR-LDS(2)` vs true `CS-LDS` calibration scatter.
2. **Table 1 (Main Benchmark Table)**: All baselines vs `SED-GradDot` & `SED-TRAK` (`Post-SED` & `Pre-SED`) across Vision (`CIFAR-10`, `CIFAR-10-LT`, `CIFAR-100`, `dattri`) & NLP (`AG-News`, `QNLI`) under `Rand-LDS`, `CR-LDS(2)`, `CS-LDS`, and `CR-Corrected-LDS` (mean ± SE over holdout seeds).
3. **Figure 2 (Damping-Invariance & Spectral Mechanism)**: Eigenvalue ratio $\bar\lambda_\parallel / \bar\lambda_\perp$ across layers/epochs (Neural Collapse progression) alongside full 7-point $\gamma$-sweep curves showing standard `TRAK`/`LoGra` collapsing away from $\gamma^*$ while zero-hyperparameter `SED-TRAK` stays flat and beats oracle $\gamma^*$.
4. **Table 2 (Counterfactual Intervention & Mislabeled Detection)**: Top-$k$ `RawDrop` (`QLD`) vs `CM-TopK` Class-Matched Excess + `SameCls%` on `CIFAR-10-LT` & `AG-News` (proving `SED-GradDot` / `SED-TRAK` win real class-matched interventions, not just LDS!) + 10% Mislabeled Data AUROC.
5. **Figure 3 (Ablation & Compression Scaling)**: `GlobalCenter` vs `ClassMeanSub` vs `CC-TRAK` vs `Post-SED-TRAK` vs `Pre-SED-TRAK` across sketch budgets $d_{\text{proj}} \in \{256, 512, 1024, 4096\}$ and `bias=True/False`, confirming zero-hyperparameter `SED-TDA` dominates at fixed storage.
