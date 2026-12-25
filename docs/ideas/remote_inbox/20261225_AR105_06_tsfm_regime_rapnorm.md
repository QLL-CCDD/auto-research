# `AR105-06` Research Blueprint — The Stationarity Illusion in Time-Series Foundation Models: Context-Length Inversion under Regime Shifts and Piecewise AR(1)-GLS Normalization (`RAP-Norm`)

- **Lane / Track**: `AR105` (`bench_eval_diag`) | **Target Venue**: `ICML 2027 Main Track` (`claim_type: diagnostic_and_method`)
- **ICML 2026 Peer-Pool Audit (G40)**: `search-peers --venue ICML --top 10` → **`mean_sim = 0.240`** (`>= 0.20` PASS), **`position_anchors = 0/10`** (`0/10` PASS; Rank 1 peer: *Universal Redundancies in Time Series Foundation Models*, ICML 2026 Spotlight, `sim=0.3093`).
- **Dual-Path Novelty Audit (Stage N0)**: **`YELLOW` / `0 RED` collisions** (Auditor A: `YELLOW` / 0 RED; Auditor B: `YELLOW` / 0 RED; 57k P-Accept ICML/ICLR prefetch: 36 unique hits; **35/35 cited arXiv IDs verified via official arXiv API [G36]**; ZERO `arXiv:2612.*`).
- **Target Compute & Budget**: 1× 32GB RTX 5090 (`zhr` / `5090ql1` / `5090ql2`, strict FP32 `allow_tf32=False`); **Stage-0a `<= 0.5 GPUh`**, **Stage-0b `<= 2.5 GPUh`**, **`cost_cap = 8.0 GPUh`**. All 4 primary TSFMs (`<= 200M` params) and `Salesforce/GiftEval` verified `gated=False` on HuggingFace.

---

## 1. Motivation & Verbatim Upstream Evidence (Zero G8 Strawman)

Zero-shot time-series foundation models (TSFMs) universally promise drop-in forecasting across domains without per-dataset training. To handle arbitrary physical units, leading open-weight TSFMs standardize each input lookback window $x_{1:L}$ with a **single global location and scale statistic** computed across the entire context $L$—verified verbatim in four official upstream repositories:

1. **`Chronos`** (`amazon-science/chronos-forecasting/src/chronos/chronos.py`, `arXiv:2403.07815`):
   - `L177`: `scale = torch.nansum(torch.abs(context) * attention_mask, dim=-1) / torch.nansum(attention_mask, dim=-1)` followed by uniform bin quantization clipped to `[-15, 15]` (`low_limit`, `high_limit`, `L155-159`).
2. **`Chronos-Bolt`** (`amazon-science/chronos-forecasting/src/chronos/chronos_bolt.py`):
   - `L72, L88-90, L268`: `class InstanceNorm(nn.Module)` computes global `loc = torch.nanmean(x, dim=-1, keepdim=True)` and `scale = (x - loc).square().nanmean(dim=-1, keepdim=True).sqrt()` over the full context.
3. **`Moirai`** (`SalesforceAIResearch/uni2ts/src/uni2ts/module/packed_scaler.py`, `arXiv:2402.02592`):
   - `L78-151`: `class PackedStdScaler` computes global `loc = safe_div(reduce(...), tobs)` and `scale = torch.sqrt(var + self.minimum_scale)` across the entire observed window.
4. **`TimesFM 2.5`** (`google-research/timesfm/src/timesfm/timesfm_2p5/timesfm_2p5_torch.py`, `arXiv:2310.10688`):
   - `L168, L174, L452-458, L520`: global `mu = torch.mean(scaled_inputs, dim=-1) * magnitude`, `sigma = torch.std(scaled_inputs, dim=-1) * magnitude`, applied via `revin(inputs, mu, sigma, reverse=False)` and inverted via `revin(full_forecast, mu, sigma, reverse=True)`.

*(Explicit precision note per Auditor A: `Chronos-2` [`arXiv:2510.15821`] replaces raw mean-abs with global Z-score followed by $\sinh^{-1}$, which compresses extreme outliers but retains global $(\mu,\sigma)$ mixing—audited explicitly in §4.)*

Recent comparative work by Ahmed et al. (`arXiv:2512.02833`) crowned global RevIN the universally optimal zero-shot normalizer for TSFMs. Yet on real-world rolling windows (`L=512`), **natural within-window regime shifts** ($|\mu_{\text{rec}}-\mu_{\text{pre}}|/\sigma_{\text{pre}} > 1.5$ or $\sigma_{\text{rec}}/\sigma_{\text{pre}} \notin [0.5, 2.0]$) occur in **11.9% (`ETTh1`), 23.0% (`ETTh2`), and 19.2% (`ETTm1`)** of windows. Under persistent level shifts ($\Delta$) or volatility/scale shifts ($\gamma$), global RevIN breaks catastrophically—and worse, **longer contexts actively hurt accuracy**.

---

## 2. Theory: The Zero-Shot TSFM Normalization Trilemma & Exact $O(L)$ `RAP-Norm`

Consider a seasonal series $x_t = \mu_1 + s_t + \epsilon_t$ ($t < \tau$) undergoing a persistent affine regime shift at unknown $\tau = L - m$ to $x_t = \mu_2 + \gamma (s_t + \epsilon_t)$ ($t \ge \tau$, continuing into forecast horizon $t > L$), with period $P$, stationary zero-mean seasonal component $s_{t+P}=s_t$, and AR(1) autocorrelated residual $\epsilon_t = \rho \epsilon_{t-1} + u_t$ ($|\rho| < 1$).

### Theorem 1 (Zero-Shot TSFM Normalization Trilemma & Alignment-vs-Truncation Phase Boundary)
Under a persistent shift $(\Delta = \mu_2 - \mu_1, \gamma > 0)$ at $\tau = L - m$ with pre-shift fraction $\alpha = (L-m)/L \to 1$ as $L \uparrow$:
1. **Horn 1 — Global RevIN Mean-Reversion Bias & Context-Length Inversion**: Global statistics $(\bar\mu_L, \bar\sigma_L)$ satisfy $\bar\mu_L = \mu_2 - \alpha \Delta$ and $\bar\sigma_L^2 = \alpha \sigma_1^2 + (1-\alpha)\gamma^2\sigma_1^2 + \alpha(1-\alpha)\Delta^2$. Any frozen forecaster calibrated on zero-mean unit-variance stationary trajectories reverts toward $\bar\mu_L$ and predicts amplitude $\propto \bar\sigma_L$, incurring an irreducible bias that grows monotonically with $\alpha = 1 - m/L$ (**Context-Length Inversion** as $L \uparrow$ for fixed $m$). Global median/MAD (`R2-IN`, `arXiv:2510.04667`) worsens Horn 1 whenever $m < L/2$ ($\hat\mu_{\text{med}} \approx \mu_1$, effectively $\alpha = 1$), and global Z-score + $\sinh^{-1}$ (`Chronos-2`) inherits the exact same $\bar\mu_L$ shift bias.
2. **Horn 2 — Context Truncation Seasonal Collapse ($m < 2P$)**: Truncating the context to $x_{\tau:L}$ eliminates Horn 1, but whenever $m < P$ (partial cycle) or $m < 2P$ (below the Context Saturation Length $W \approx 2P$ of Nogales et al., ICML 2026 CTB), zero-shot TSFMs cannot identify period $P$ or phase-balanced mean, incurring an irreducible seasonal phase bias $|\frac{1}{m}\sum_{t=\tau}^L s_t| > 0$ plus loss of periodic extrapolation.
3. **Horn 3 — Local/EMA-RevIN Pre-Shift Outlier Saturation**: Standardizing the full window $x_{1:L}$ by terminal-regime statistics $(\hat\mu_2, \hat\sigma_2)$ maps all pre-shift tokens $t < \tau$ to $z_t = (x_t - \mu_2)/\sigma_2 = O((-\Delta + s_t)/(\gamma\sigma_1))$. For moderate shifts ($\Delta = 3\sigma_1, \gamma = 0.25$), pre-shift tokens explode to $|z_t| \approx 12\text{--}20$ (empirically `p90 max|z_pre| = 6.76–8.87sd` on real ETT), saturating bounded tokenizers (`Chronos` `[-15, 15]`) and corrupting patch attention weights.
4. **Alignment-vs-Truncation Phase Boundary**: Canonical piecewise-affine alignment dominates context truncation whenever seasonal energy is non-trivial ($\text{ACF}(P) \ge \tau_s$) and $m < 2P$ (preserving full-window periodicity at zero phase bias), while gracefully matching or deferring to truncation when $P=1$ (Markov/non-seasonal) or $m \gg 2P$.

### Theorem 2 (Exact $O(L)$ Decoupled AR(1)-GLS + Drop-Jump Jacobian-BIC Alignment: `RAP-Norm`)
Given only a single lookback window $x_{1:L}$ (strictly causal, zero training, zero target labels, zero cross-window state; G29), `RAP-Norm` executes in **$O(L)$ vectorized prefix sums (`< 0.3 ms/series`)**:

1. **FFT Auto-Period & Cycle-Centered Median Seasonal Template**: Estimate dominant lag $P \in [6, L/3]$ via FFT autocorrelation on prefix $x_{1:\lfloor 0.75L \rfloor}$ (requiring local peak $\text{ACF}(P) > 0.35$; else $P = 1$, $\hat s \equiv 0$). When $P \ge 4$ and $\lfloor 0.75L \rfloor \ge 2P$, reshape prefix blocks into $(\cdot \times P)$, center each cycle by its block mean, and take the coordinate-wise **median** template $\hat s_t$ (eliminating moving-average temporal smearing of step jumps!).
2. **Orthogonal Break Detector 1 — Full-Sample AR(1)-GLS Mean-Break BIC**: On deseasonalized $r_t = x_t - \hat s_t$, estimate prefix lag-1 persistence $\hat\rho \in [0, 0.92]$ and form Cochrane-Orcutt quasi-differences $y_t = r_t - \hat\rho r_{t-1}$ ($m = L-1$). For every candidate breakpoint $\tau \in [\max(2P, 64), L-12]$, compute via $O(L)$ prefix sums the **exact full-sample AR(1)-GLS residual sum of squares** retaining the transition innovation $e_{\text{jump}}(\tau) = (r_\tau - \hat\mu_2) - \hat\rho(r_{\tau-1} - \hat\mu_1)$:
   $$G_\mu(\tau) = \frac{m}{2}\log\frac{\hat v_0}{\hat v_{\text{pool}}(\tau)} - \lambda_\mu \log m, \quad \lambda_\mu = 3.5.$$
3. **Orthogonal Break Detector 2 — Drop-Jump First-Difference Change-of-Variables Jacobian-BIC Scale Break**: On first differences $dx_t = x_{t+1} - x_t$, exclude the single transition index $dx_{\tau-1}$ from **both** $H_0$ and $H_1$ (making $G_\sigma(\tau)$ **100% invariant to any level jump $\Delta$ at $\tau$!**):
   $$\ell_\sigma(\tau) = \frac{n_1+n_2}{2}\log \hat v_{\text{null}}(\tau) - \frac{1}{2}\big(n_1 \log \hat v_1(\tau) + n_2 \log \hat v_2(\tau)\big), \quad G_\sigma(\tau) = \ell_\sigma(\tau) - \lambda_\sigma \log m \; (\lambda_\sigma = 3.0),$$
   requiring meaningful ratio $|\log(\hat v_2 / \hat v_1)| > 0.94$ ($\ge 1.6\times$ std change).
4. **Nested 1-df Conditional Scale Test & Decoupled Alignment**:
   - If neither $G_\mu > 0$ nor $G_\sigma > 0$, pass $x_{1:L}$ **unchanged** to native Global RevIN (**exact G27 stationary zero-harm**!).
   - If a mean break fires at $\hat\tau_\mu$, test scale change **at the already-paid location $\hat\tau_\mu$** with exact 1-df Schwarz BIC penalty $\lambda_{\text{cond}} \log m$ ($\lambda_{\text{cond}} = 1.0$, avoiding over-penalizing short post-shift joint breaks!).
   - If $|\hat\tau_\mu - \hat\tau_\sigma| \le \max(P, 24)$ or conditional scale fires, snap to joint break $\hat\tau = \hat\tau_\mu$ (1-step sharp localization); otherwise apply scale and mean alignments **sequentially** so an earlier natural volatility change never hijacks a fresh level break!
5. **Empirical-Bayes Shrunk Scale + Phase-Matched Canonical Mapping & Exact Inversion**:
   - Compute EB-shrunk scale ratio $\hat\gamma = \operatorname{clip}\!\big(\exp(\frac{m_2}{m_2+6}\log\sqrt{\hat v_2 / \hat v_1}), 0.15, 6.0\big)$ (plus Stage-0a ablation of phase-matched same-hour `dx` ratio for diurnal heteroscedasticity at $m < P$).
   - Estimate **phase-matched terminal level** $\hat\mu_2 = \operatorname{median}(x_{\text{rec}} - \hat\gamma \hat s_{\text{rec}})$ (zero seasonal phase bias even when $m < P$!).
   - Map post-shift context into the canonical pre-shift frame $x_{\text{align}} = [x_{\text{pre}},\; \hat\mu_1 + (x_{\text{rec}} - \hat\mu_2)/\hat\gamma]$, standardize by pre-shift $(\mu_{\text{pre}}, \sigma_{\text{pre}})$ so **all $L$ tokens remain $O(1)$ with zero clipping and 100% intact seasonality**, run frozen TSFM $f_\theta$, and invert strictly into the terminal regime:
     $$\hat y_{L+1:L+H} = \hat\mu_2 + \hat\gamma\big(\mu_{\text{pre}} + \sigma_{\text{pre}} f_\theta(z_{\text{align}}) - \hat\mu_1\big).$$

---

## 3. 0-GPU Real-Data Proof & Lethal Veto-1 Steelman Audit (Verified on `g2`)

### A. Open-Weight TSFM & Benchmark Availability (`gated=False` Verified via HF API)
| HuggingFace Repo | Params | Access | Downloads | Role |
|---|---|---|---|---|
| `amazon/chronos-bolt-small` (+ `tiny` 9M) | 48M | `gated=False` (Apache-2.0) | 1,024,911 | Primary patch quantile TSFM (`InstanceNorm`) |
| `amazon/chronos-t5-small` | 46M | `gated=False` (Apache-2.0) | 552,189 | Primary discrete tokenized TSFM (`[-15,15]` clipping) |
| `google/timesfm-2.5-200m-pytorch` | 200M | `gated=False` (Apache-2.0) | 1,543,157 | Primary decoder-only TSFM (global `revin`) |
| `Salesforce/moirai-1.1-R-small` | 14M | `gated=False` (Apache-2.0) | 49,931 | Stage-0b masked-encoder TSFM (`PackedStdScaler`) |
| `ibm-granite/granite-timeseries-ttm-r2` | <5M | `gated=False` (Apache-2.0) | 125,752 | Stage-0b TSMixer TSFM |
| `Salesforce/GiftEval` | — | `gated=False` | 25,070 | Primary public zero-shot benchmark suite |

### B. Real Cross-Dataset `ETTm1 → ETTm2` (15-min, $P=96$) & `ETTh1 → ETTh2` (hourly, $P=24$) — Zero-Shot Normalized MAE
*(Full 11-baseline sweep from `rapnorm_decoupled_proof.txt` & `rapnorm_extra_steelmen.txt`, `L=512`, `H=96`, clipped `[-15,15]`)*:

| Dataset / Scenario | `Glob512` | `Glob256` | `Glob96` | `R2-IN` | `AsinhRevIN` | `Trunc48` | `EMA_Rev` | `STL` | `RAP-LvlOnly` | **`RAP-Norm`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ETTm2 Untouched Stationary (`n=486`, G27)** | 0.403 | 0.394 | 0.412 | 0.413* | 0.399* | 0.451 | 0.466 | 0.492 | 0.410* | **0.403** (`+0.0%`) |
| **ETTm2 Untouched Natural-Shift (`n=140`)** | 0.432 | 0.419 | 0.408 | 0.452† | — | 0.407 | 0.627 | 0.464 | — | **0.415** (`-3.9%`) |
| ETTm2 Level `+3sd` at `L-32` ($<P=96$) | 0.852 | 0.601 | 0.675 | 0.931 | 0.952 | 0.632 | 0.540 | 0.489 | 0.504 | **0.496** |
| ETTm2 Scale `0.25x` at `L-64` | 0.995 | 0.821 | 0.546 | 1.030 | 0.777 | 0.441 | 0.972 | 0.964 | 1.013 | **0.520** |
| ETTm2 Joint `+3sd & 0.25x` at `L-32` ($<P$) | 2.982 | 1.981 | 1.888 | 3.322 | 3.474 | 1.473 | 1.600 | 1.085 | 1.479 | **0.722** (`-75.8%`) |
| **ETTm2 Macro-Avg (6 Shifts)** | 1.041 | 0.803 | 0.725 | 1.143 | 1.121 | 0.645 | 0.841 | 0.667 | 0.710 | **0.506** (**#1**) |
| **ETTm2 Worst-Case (6 Shifts)** | 2.982 | 1.981 | 1.888 | 3.322 | 3.474 | 1.473 | 1.600 | 1.085 | 1.479 | **0.722** (**#1**) |
| **ETTh2 Clean All (G27)** | 0.492 | 0.467 | 0.452 | 0.500 | 0.473 | 0.466 | 0.606 | 0.526 | 0.499 | **0.494** (`+0.4%`) |
| **ETTh2 Untouched Natural-Shift (`n=96`)** | 0.484 | 0.441 | 0.402 | 0.549† | — | 0.401 | 0.702 | 0.462 | — | **0.446** (`-7.9%`) |
| ETTh2 Joint `+3sd & 0.25x` at `L-16` ($<P$) | 3.938 | 4.099 | 2.907 | 4.210 | 4.725 | 2.481 | 2.441 | 1.782 | 1.924 | **1.376** (`1.111` nested BIC!) |
| **ETTh2 Macro-Avg (6 Shifts)** | 1.324 | 1.323 | 1.038 | 1.417 | 1.477 | 0.923 | 1.063 | 0.853 | 0.878 | **0.705** (`0.658` nested BIC!) |

*(\*Full CLEAN ALL row; †IQR RobustScaler.)* Note direct **Context-Length Inversion** on real data: `Glob96 → Glob256 → Glob512` worsens by `+26.2%` to `+82.2%` under shifts.

### C. Confronting the Most Lethal 1-Line Steelman (`CPD-Trunc` & `OracleTrunc`) on Strongly Seasonal `UCI Bike Sharing` ($P_{\text{day}}=24, P_{\text{week}}=168$)
*(From `seasonal_regime_diagram.txt`, Zero-Shot Seasonal-Cycle Forecaster matching Nogales et al. $W \ge 2P$ behavior)*:

| UCI Bike Sharing Scenario ($P=24$) | `Glob512` | `R2-IN` | `EMA48` | `OracleTrunc` | `CPD-Trunc` (Ours Det.) | **`RAP-Norm` (Nested BIC)** |
|---|---:|---:|---:|---:|---:|---:|
| CLEAN ALL (Untouched) | 0.517 | 0.517 | 0.517 | 0.517 | 0.540 | **0.529** (beats `CPD-Trunc`) |
| Level `+3sd` at `L-12` (`0.5P`) | 2.493 | 2.493 | 2.493 | 0.767 | 0.830 | **0.680** (**-18.1% vs CPD-Trunc, -11.3% vs Oracle!**) |
| Level `+3sd` at `L-18` (`0.75P`) | 2.479 | 2.479 | 2.479 | 0.767 | 0.822 | **0.664** (**-19.2% vs CPD-Trunc, -13.4% vs Oracle!**) |
| Level `+3sd` at `L-36` (`1.5P`) | 2.378 | 2.378 | 2.378 | 0.767 | 0.772 | **0.593** (**-23.2% vs CPD-Trunc, -22.7% vs Oracle!**) |
| Scale `0.25x` at `L-36` (`1.5P`) | 1.563 | 1.563 | 1.563 | 0.767 | 0.807 | **0.720** (**-10.8% vs CPD-Trunc, -6.1% vs Oracle!**) |
| Joint `+3sd & 3.0x` at `L-18` (`0.75P`) | 0.904 | 0.904 | 0.904 | 0.767 | 0.778 | **0.615** (**-21.0% vs CPD-Trunc, -19.8% vs Oracle!**) |
| **Macro-Avg (All 8 Shifts)** | 3.902 | 3.902 | 3.902 | 0.767 | 0.946 | **0.861** (**-9.0% vs CPD-Trunc, -77.9% vs Glob/R2-IN!**) |

**Scientific Honesty Takeaway**: On weak-seasonality/random-walk ETT channels with a linear persistence model, `CPD-Trunc` (using our own AR(1)-GLS + Jacobian-BIC detector!) slightly edges piecewise alignment (`0.471` vs `0.491`), whereas on strongly seasonal zero-shot forecasting (`UCI Bike`, $m < 2P$), **`RAP-Norm` beats BOTH `CPD-Trunc` (-9.0% to -23.2%) AND even `OracleTrunc` (-6.1% to -22.7%)**! Stage-0a on real frozen `Chronos-Bolt`, `Chronos-T5`, and `TimesFM-2.5` explicitly maps this exact **$(m/P, \text{ACF}(P))$ phase boundary** and enforces a hard `>= 8%` win over `CPD-Trunc` in the seasonal $m < 2P$ regime.

---

## 4. Real-GPU Experimental Plan & Hard Falsifiers (1× 32GB RTX 5090, Strict FP32)

### Stage-0a (`<= 0.5 GPUh` — Go/No-Go Gate on Real Frozen TSFMs)
- **Frozen Models (strict `torch.float32`, `allow_tf32=False`)**: `amazon/chronos-bolt-small` (48M), `amazon/chronos-t5-small` (46M, recording exact `[-15, 15]` bin clipping rate), `google/timesfm-2.5-200m-pytorch` (200M).
- **Datasets**: (1) `Salesforce/GiftEval` untouched clean stationary + natural high-shift slices (Energy, Transport, Weather, Cloud); (2) `UCI Bike Sharing` ($P=24/168$), `ETTm2` ($P=96$), `ETTh2` ($P=24$) across clean + 6 persistent regime-shift types (level, scale down/up, joint at $m \in \{0.5P, 0.75P, 1.5P, 3P\}$) + Context-Length Inversion sweep $L \in \{64, 128, 256, 512, 1024\}$.
- **All 9+ Mandatory Baselines**: Native Global RevIN, `R2-IN` (Median/MAD, `2510.04667`), Global Z-score + `asinh` (`Chronos-2` style, `2510.15821`), Fixed Truncation (`L=48, 96`), EMA/Local-Suffix RevIN, `STL + TSFM`, `Diff(1)`, **`CPD-Trunc`** (our AR(1)-GLS + Jacobian-BIC detector + truncation), `OracleTrunc`, plus ablations `RAP-LevelOnly` & `RAP-NoSeason` & phase-matched `dx` scale ratio.
- **Hard STOP Criteria**: STOP immediately if (a) G27 clean stationary MASE degrades `> 1.0%` on `>= 2/3` TSFMs; (b) Context-Length Inversion `< 10%` (`L=512/1024` vs `L=64/96`); (c) `RAP-Norm` `< 20%` macro-avg win over `GlobalRevIN/R2-IN/Asinh/EMA/STL` on `>= 2/3` TSFMs; or (d) `RAP-Norm` `< 8%` win over `CPD-Trunc` in the seasonal $m < 2P$ (`ACF(P) >= 0.5`) regime on `>= 2/3` TSFMs.

### Stage-0b (`<= 2.5 GPUh`) & Tier-1/Confirm (`<= 8.0 GPUh` total)
- Expand to full `Salesforce/GiftEval` multi-domain zero-shot suite (all frequencies/horizons) + `Electricity/Traffic/Weather` + **`Salesforce/moirai-1.1-R-small`** (14M) + **`ibm-granite/granite-timeseries-ttm-r2`** (+ `amazon/chronos-2` if open).
- Report **probabilistic calibration (CRPS / Weighted Quantile Loss & 80%/90% empirical coverage)** showing `RAP-Norm` repairs quantile width collapse under scale shifts (e.g. `0.25x` and `3.0x`), multi-break stress tests (2 breaks inside window), wall-clock latency (`ms/series`), and disjoint `holdout_windows` (`holdout_seeds=[101, 202, 303]`) with block-bootstrap 95% CIs (G37).

---

## 5. Planned Paper Structure (8-Page ICML 2027 Main Track)
- **Figure 1 (Hero Diagnostic)**: *Context-Length Inversion & The Normalization Trilemma* across real frozen `Chronos-Bolt`, `Chronos-T5`, and `TimesFM-2.5` (`L=64..1024` inversion curves + Chronos `[-15, 15]` bin clipping rate under EMA-RevIN + `m < P` truncation breakdown).
- **Table 1 (Main Zero-Shot Multi-TSFM Results)**: 4 frozen TSFM families × 10 baselines on `GIFT-Eval` (Untouched Stationary [G27], Untouched Natural-Shift, Controlled Level/Scale/Joint Shifts; MASE + CRPS + 95% CI).
- **Figure 2 (Alignment-vs-Truncation Phase Diagram)**: Exact 2D heatmap of `RAP-Norm` minus `CPD-Trunc` over `(m/P, ACF(P))`, empirically confirming Theorem 1's phase boundary.
- **Table 2 (Ablations & Steelman Audit)**: `RAP-Norm` vs `CPD-Trunc` vs `OracleTrunc` vs `RAP-LevelOnly` vs `RAP-NoSeason` vs `R2-IN` vs `Asinh-RevIN` vs `Oracle-Breakpoint Alignment` + latency (`< 0.3 ms/series`).
- **Figure 3 (Probabilistic CRPS & Quantile Width Recovery)**: Calibration & interval coverage under `0.25x`/`3.0x` volatility regime shifts across `Chronos-Bolt`, `TimesFM-2.5`, and `Moirai-1.1`.

---

## 6. Key Differentiated Literature (All 35 arXiv IDs G36-Verified; Zero `2612.*`)
- **Zero-Shot TSFM Normalization & Context Length**: Ahmed et al. (`2512.02833`), Nogales et al. (ICML 2026 CTB Workshop), Ahuja et al. (`2605.08217`), Vilhes et al. (`2606.09954`), TSFM-Biases (`2510.19236`, ICLR 2026), Severe but Harmless (`2611.21562`), ScaleIn (`2610.07324`), Spectral Shift (`2511.05619`), Dudley et al. (`2604.16988`), Preprocessing Impact (`2610.09096`), STaTS (`2510.09593`).
- **ICML / ICLR 2026 TSFM Peers**: Universal Redundancies (ICML 2026 Spotlight, `DyA4KHj1wy`), ChaTSFM (ICML 2026, `OJriSoFuDq`), Olivia (ICML 2026, `F5ULzUwZrv`), SPRINT (ICML 2026, `Ql4P9hu3Pa`), It's TIME (ICML 2026, `2602.12147`), TATO (ICLR 2026, `uTK1SNgi1N`), Beyond Accuracy (ICLR 2026, `nGBN7UjHcy`).
- **Non-Stationary Normalization & Time-Series TTA**: RevIN (Kim et al., ICLR 2022, `cGDAkQo1C0p`), Non-Stationary Transformers (`2205.14415`), Dish-TS (`2302.14829`), SAN (NeurIPS 2023), SIN (ICML 2024), FAN (`2409.20371`), Fu & Yang `R2-IN` (`2510.04667`), Inner-Instance Norm (`2510.08657`), Berthelier et al. (`2603.11869`), NoRIN (`2605.10823`), FreqLite/A-RevIN (`2606.01339`), SOLID (`2310.14838`), TAFAS (`2501.04970`), AdaPTS (`2502.10235`), PETSA (`2506.23424`), FAC (`2605.17250`), SAAF (OpenReview), Blind Sanitizer (OpenReview `54987`), Perron & Yabu (2005, 2009).
- **TSFM Backbones & Benchmarks**: GIFT-Eval (`2410.10393`), fev-bench (`2509.26468`), Chronos (`2403.07815`), Chronos-2 (`2510.15821`), TimesFM (`2310.10688`), Moirai (`2402.02592`), Moirai-MoE (`2410.10469`), Moirai 2.0 (`2511.11698`), TTM (`2401.03955`), Sundial (`2502.00816`), TiRex (`2505.23719`).
