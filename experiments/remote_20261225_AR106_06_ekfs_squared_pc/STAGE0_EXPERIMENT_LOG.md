# AR106-06 (`Exact-KFS-Cholesky / Exact-EKFS`) Stage-0a & Stage-0b Experiment Log

- **Branch / PR**: `remote-exp/AR106-06` (Draft PR #120)
- **Hardware & Precision**:
  - Stage-0a & Step 1B: `a100-4cards` (`NVIDIA A100-SXM4-80GB`, `torch 2.8.0+cu128`, `pyjuice 2.7.1`, `libcirkit 0.3.1`).
  - Stage-0b Step 1A & Step 2: `beijin-4090D-8-node-01` (`NVIDIA GeForce RTX 4090 D`, `torch 2.7.0+cu126`, `pyjuice 2.7.1`, `scikit-learn 1.9.1`).
  - **Strict G12 Guardrail**: `allow_tf32=False`, `cudnn.allow_tf32=False`, strict FP32 for all training/timing runs; **all arms for a given dataset run on the exact same physical GPU**; FP64 used solely for exactness verification checks.
- **Review #51 P0/P1 Patches & Stage-0b Numerical Breakthroughs**:
  - **P0-1**: Theorem 1 adjoint factor locked to `1.0` ($\mathbf{A}_\ell = \partial Z / \partial \mathbf{G}_\ell$; factor `2` only in $\nabla_{W_\ell} Z = 2\mathbf{A}_\ell W_\ell \mathbf{B}_\ell$).
  - **P0-2 / P0-3**: Non-truncated real datasets, strong `Veto-1` baselines (10% Warmup+Cosine + GradClip `1.0` + identical Frobenius sphere retraction), 1-pass exact linearized Gram JVP full-matrix KL trust region (`rel_err = 2.31e-16`), and Dual-Timing Fair `PyJuice` (`pure_train_wall_s` vs `incl_JIT`).
  - **First-Principles IEEE-754 FP32 Kronecker Condition-Number Floor** (Stage-0b Discovery): Naive Martens-Grosse damping $\lambda_{A/B} = \sqrt{\delta}\operatorname{Tr}/K$ yields joint Kronecker condition number $\kappa_{\text{eff}} = O(K^2/\delta)$, which crosses the FP32 precision barrier $1/\varepsilon_{\text{fp32}} \approx 8.4\times 10^6$ right at $K=256$ ($\delta=10^{-2}$). Enforcing $\lambda_{A/B} = \max(\sqrt{\delta}\operatorname{Tr}/K, \gamma_{\text{fp32}}\operatorname{Tr})$ with $\gamma_{\text{fp32}}(K) = 3.5\sqrt{K\varepsilon_{\text{fp32}}}$ (`0` in FP64) paired with Division-Free Trace-1 NG and quadratic cosine KL trust-region scaling (`kl_clip * lr_mult^2`) completely eliminates deep FP32 `K=256` cancellation.

---

## 1. Phase 0 Exact Microscope & Stage-0a P0-2 Gate (Locked at SHA `212be0a`)
- `results/phase0_exact_microscope.json`: 7/7 FP64 identities (`2.3e-16 .. 1.4e-13`); `3x4` Ising+Parity KL `BlockDiag-EKFS (+JVP TR) = 0.1176 (1.54s)` & `Cholesky-KFS = 0.1293 (1.91s)` vs `Full-Matrix CG-NGD = 0.2529 (16.41s)` vs `Sphere-AdamW = 1.0151`; `2,690x–8,495x` batched Cholesky vs `eigh` speedup (`1.38x–1.96x` full-step overhead at `K=128, T=5`).
- `results/stage0a_p02_v2_{nltcs,plants,dna}.json`: Padded binary-tree proof showing depth-compounding curvature gains (`Plants -1.58 nats @RefWall`, `DNA -1.18 nats @RefWall`) and exposing the Stage-0a binary-tree padding topology gap on `DNA` (`88.43` vs `PyJuice` true HCLT `80.08`).

---

## 2. Stage-0b Step 1: Hard Prerequisite Gate (`D=784` Binarized MNIST)
- **Step 1A (`results/step1a_k256_10k.json`, `step1_mnist_gate.py`, `D=784, K=256`, `67,379,456` params, RTX 4090 D strict FP32)**:
  - **`10,000 / 10,000` steps completed, `0 NaN`, `0 skip`**, `30` LM micro-rejects (`0.30%`), `1,070.9s` (`107.1 ms/step`, `0.30 GPUh`).
  - Final full 10k evaluation: **`full_valid_nll = 109.2086`**, **`full_test_nll = 108.2487` (`0.1992 bpd`)** (best valid checkpoint step 4,000: `val2k = 107.041, test2k = 90.554 / 0.1666 bpd`).
  - Independent FP64 cross-check on the final 67.4M-parameter checkpoint: **`fp32_vs_fp64_logZ_err = +0.0007 nats`** (`1.2e-7` relative error).
- **Step 1B (`results/step1b_k64_adamw_sweep.json`, `step1_mnist_gate.py`, `D=784, K=64`, 6 ep, full 5-LR `Sphere-AdamW` sweep `{5e-4, 1e-3, 2e-3, 5e-3, 1e-2}`)**:
  - Best `Uniform_Sphere_AdamW (lr=5e-4)`: **`151.012`** (`0.2779 bpd`, `47.6s`, `0 NaN`); `Ortho_Sphere_AdamW (lr=5e-4)`: **`151.437`** (`0.2787 bpd`, `48.5s`); `lr=1e-2` diverges (`NaN`) for both.
  - **`Uniform_Exact_KFS_Cholesky_LM`**: **`108.170`** (`0.1991 bpd`, `84.6s`, `0 NaN`) — beats best `Sphere-AdamW` by **`-42.84 nats`** (ep6) and **`-34.44 nats`** at matched wall-clock (`@47.6s`).

---

## 3. Stage-0b Step 2A: True Zero-Padding Chow-Liu HCLT (7 Diverse UCI Datasets, `K=32, M=1, 35 ep`, 3 Seeds `[101,102,103]`)
Evidence JSONs: `results/stage0b_hclt_{core2_nltcs_plants,ext3_baudio_jester_bnetflix,accidents,dna}.json`, aggregated in `results/stage0b_summary.json` (`hclt_squared_pc.py` FP64 self-test verified `4.4e-16 .. 1.6e-15`). Zero `NaN` and `0` LM rejects across all 7 datasets.

| Dataset (`D`, Tree Height `H`) | `Ortho_Sphere_AdamW` (ep / `@RefW`) | `Uniform_Sphere_AdamW` (ep / `@RefW`) | `EmpSOAP` (`Veto-1c`) | `Diag-AGF` (`Veto-1b`) | **`Uniform_Exact_KFS_Cholesky`** (ep / `@RefW`) | `PyJuice_Monotone_EM` (`NLL`, `pure_s` / `jit_s`) | `Exact-KFS` vs Best AdamW (`@RefW`) | `Exact-KFS` vs `PyJuice` (Final) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`plants`** (`D=69, H=15`) | `14.2970` / `14.2937` | `14.1953` / `14.2060` | `15.3320` | `15.0010` | **`13.1129 ± 0.2762`** / **`13.3925`** | `13.9178 ± 0.0065` (`6.73s` / `0.40s`) | **`-0.8135`** (`-1.08` ep) | **`-0.8049`** |
| **`baudio`** (`D=100, H=22`) | `43.7393` / `43.9480` | `43.9589` / `43.9589` | `45.5802` | `47.0693` | **`39.9027 ± 0.0337`** / **`39.9027`** | `40.7936 ± 0.0147` (`7.11s` / `2.61s`) | **`-4.0453`** (`-3.84` ep) | **`-0.8909`** |
| **`jester`** (`D=100, H=16`) | `55.0408` / `55.0571` | `53.1204` / `53.1204` | `56.0988` | `54.2298` | **`52.5526 ± 0.0098`** / **`52.5526`** | `52.8185 ± 0.0039` (`4.40s` / `1.32s`) | **`-0.5678`** (`-0.57` ep) | **`-0.2659`** |
| **`bnetflix`** (`D=100, H=13`) | `57.2668` / `57.2728` | `56.6406` / `56.6407` | `57.9172` | `57.6587` | **`56.3978 ± 0.0428`** / **`56.4913`** | `57.6026 ± 0.0060` (`4.76s` / `0.40s`) | **`-0.1494`** (`-0.24` ep) | **`-1.2048`** |
| **`dna`** (`D=180, H=54`) | `79.9016` / `79.9016` | `79.8122` / `79.8122` | `80.3500` | `80.1517` | **`79.7345 ± 0.0441`** / **`79.7345`** | `80.0829 ± 0.0236` (`7.85s` / `6.17s`) | **`-0.0777`** (`-0.08` ep) | **`-0.3484`** |
| **`accidents`** (`D=111, H=16`) | `27.3165` / `27.3165` | **`27.0805`** / **`27.0904`** | `28.7535` | `28.4191` | `27.4283 ± 0.3090` / `27.6641` | `27.2928 ± 0.1021` (`5.01s` / `1.62s`) | `+0.5737` (`+0.35` ep) | `+0.1355` |
| **`nltcs`** (`D=16, H=5`, shallow) | `6.0512` / `6.0502` | **`6.0170`** / **`6.0174`** | `6.2527` | `6.1112` | `6.0501 ± 0.0061` / `6.0594` | `6.0425 ± 0.0044` (`4.52s` / `11.84s`) | `+0.0420` (`Transp-AGF=6.0296`) | `+0.0076` |

- **Win Rate on Deep High-D True HCLT (`D >= 69`)**: **`Uniform_Exact_KFS_Cholesky` finishes #1 OVERALL on 5/6 deep datasets (`plants, baudio, jester, bnetflix, dna`)**, beating BOTH best `Sphere-AdamW` at matched wall-clock (`-0.08` to `-4.05 nats`) AND `PyJuice_Monotone_EM` on the exact same true HCLT topology (`-0.27` to `-1.20 nats`), and beating `Diag-AGF` on **7/7** datasets (`-0.06` to `-7.17 nats`, proving off-diagonal Kronecker coupling is strictly essential).
- **Honest Caveat**: `PyJuice_Monotone_EM` remains `7×–15×` faster in pure post-JIT Triton wall-clock (`4.4–7.9s` vs `24–97s` in eager PyTorch), while `Exact-KFS-Cholesky` breaks monotone EM's expressivity ceiling on 5/6 deep benchmarks via signed subtractive weights. On `accidents (D=111)` (`+0.35 nats`) and shallow `nltcs (D=16, H=5)` (`+0.03 nats`), `Uniform_Sphere_AdamW` edges out `Exact-KFS-Cholesky`.
- **`Uniform` vs `OrthoInit` Synergy Mechanism (Default Locked to `Uniform(0,1)`)**:
  - Measured directly across depth: `Ortho_Exact_KFS_Cholesky` trails `Uniform_Exact_KFS_Cholesky` by `+0.11 nats` (`nltcs H=5`) $\to$ `+1.04 nats` (`plants H=15`, `14.1537` vs `13.1129`) $\to$ **`+5.68 nats` (`dna H=54`, `85.4165` vs `79.7345`)**.
  - Direct Gram condition-number logs reveal the mechanism: on `dna (H=54)`, `OrthoInit` starts isotropic (`median_kappa_A = 1.2e3, kappa_B = 1.2e4`) with severe zero-mean destructive sign cancellation across 54 Hadamard layers and stays trapped (`kappa_A_end = 1.1e3, kappa_B_end = 1.1e4`); `Uniform(0,1)` starts cleanly inside the positive Perron-Frobenius cone (`kappa_A0 = kappa_B0 = 9.1e29`), where Exact-KFS resolves the dominant rank-1 mode and smoothly opens a full signed spectrum (`kappa_A_end = 2.7e6`, dropping 23 orders of magnitude!).

---

## 4. Stage-0b Step 2B: Non-Monotone `SoS-HCLT (M=4, 16)` (Monotone EM Cannot Run)
Evidence JSONs: `results/stage0b_sos_m4.json`, `results/stage0b_sos_m16.json` (`K=32, 35 ep`, 3 seeds, `0 NaN`, `0 lm_rej`).

| Setting | `Ortho_Sphere_AdamW` | `Uniform_Sphere_AdamW` | `Uniform_Diag_AGF_Adam` | **`Uniform_Exact_KFS_Cholesky`** (ep / `@RefW`) | Gain vs Best AdamW | Gain vs `PyJuice (M=1)` |
|---|---:|---:|---:|---:|---:|---:|
| **`plants` (`M=4`)** | `13.1296 ± 0.0712` | `13.0849 ± 0.0011` | `13.9067 ± 0.0329` | **`12.7745 ± 0.0606`** / **`12.9004`** | **`-0.3104`** (`-0.1845` `@RefW`) | **`-1.1433 nats`** |
| **`plants` (`M=16`)** | `13.1237 ± 0.0187` | `13.0252 ± 0.0212` | `13.9691 ± 0.0533` | **`12.7853 ± 0.0138`** / **`12.8914`** | **`-0.2399`** (`-0.1396` `@RefW`) | **`-1.1325 nats`** |
| **`dna` (`M=4`)** | `80.1675 ± 0.0767` | `79.8065 ± 0.0386` | `79.9644 ± 0.0148` | **`79.7520 ± 0.0671`** / **`79.7520`** | **`-0.0545`** (`-0.0545` `@RefW`) | **`-0.3309 nats`** |

*(Note: `SoS M=16 dna` reached 3/4 arms before the 3600s slot timeout: `Ortho_AdamW=80.1573`, `Uniform_AdamW=79.8082`, `Diag_AGF=79.9599`; omitted from `stage0b_sos_m16.json` rather than saving partial arms.)*

---

## 5. Stage-0b Step 2C: Capped `Tucker (K=16)` vs 1-Site Canonical DMRG & 3 Public Continuous $L^2(\mathbb{R})$ Gaussian-RBF HCLT Benchmarks
Evidence JSON: `results/stage0b_tucker_and_continuous.json` (`stage0b_tucker_and_continuous.py`, `2,442s`, 3 seeds `[101,102,103]`, `0 NaN`).

### 5a. Capped `Tucker (K=16)` (`O(K^4)` Factored Cholesky KFS vs 1-Site Canonical DMRG)
- **`nltcs (D=16)`**: `Ortho_Sphere_AdamW = 6.0773 (5.19s)`, `Uniform_Exact_KFS_Tucker = 6.1121 (6.50s)`, `DMRG_1Site_Canonical_Sweep = 6.1567 (5.14s)`, `Uniform_Sphere_AdamW = 6.1597 (5.09s)`.
- **`plants (D=69)`**: **`DMRG_1Site_Canonical_Sweep = 13.4556 ± 0.0177 (8.69s)`**, **`Uniform_Exact_KFS_Tucker = 13.6721 ± 0.0247 (11.45s)`** — BOTH crush `Ortho_Sphere_AdamW (17.0458)` & `Uniform_Sphere_AdamW (25.0943)` by **`-3.4` to `-11.6 nats`**. Honestly confirms Review #51's ecological niche: on Tucker/TTN architectures, 1-site QR canonicalization is feasible without rank growth and slightly outperforms simultaneous block-KFS (`-0.22 nats`), whereas **CP/Hadamard HCLT and SoS-PC cannot be 1-site canonicalized without $K \to K^2$ rank explosion** — making them the true irreplaceable moat for `Exact-KFS-Cholesky`.

### 5b. Continuous Density Estimation with Exact Analytic $L^2(\mathbb{R})$ Gaussian-RBF HCLT Leaves (Monotone EM Cannot Run)
| Continuous Benchmark (`D, H, N_tr`) | `Ortho_Sphere_AdamW` (ep / `@RefW`) | `Uniform_Sphere_AdamW` (ep / `@RefW`) | `Uniform_Diag_AGF_Adam` | **`Uniform_Exact_KFS_Cholesky`** (ep / `@RefW`) | Gain vs Best AdamW (`@RefW`) |
|---|---:|---:|---:|---:|---:|
| **`breast_cancer_d30`** (`D=30, H=10, 398`) | **`35.1273 ± 0.6237`** / `35.1901` | `35.6176 ± 0.6820` / `35.6176` | `39.5922 ± 0.9311` | `35.2204 ± 0.1827` / `35.3371` (`3.4×` lower std) | `+0.1470` (`-0.40` vs Uniform) |
| **`digits_dequant_d64`** (`D=64, H=26, 1257`) | `62.3574 ± 0.5158` / `62.3574` | `55.0296 ± 0.7944` / `55.0313` | `62.3265 ± 1.7527` | **`48.8947 ± 0.0651`** / **`49.5022`** | **`-5.5291`** (**`-6.13` ep**) |
| **`mnist14_cont_d196`** (`D=196, H=24, 50k`) | `234.8850 ± 0.3209` / `235.2242` | `230.7733 ± 0.1706` / `231.8432` | `246.3397 ± 1.7924` | **`198.5084 ± 0.2182`** / **`199.1528`** | **`-32.6904`** (**`-32.26` ep**) |

---

## 6. Stage-0b Compute Accounting (Transparent GPU-Hour Ledger)
- Step 1A (`D=784, K=256`, 10k final on RTX 4090 D): `0.30 GPUh` (`1,071s`) *(+ iterative FP32 stability diagnostics ~`0.45 GPUh`)*
- Step 1B (`D=784, K=64`, 5-LR sweep on A100): `0.15 GPUh`
- Step 2C (`Tucker K=16` + 3 Continuous $L^2$-RBF on RTX 4090 D): `0.68 GPUh` (`2,444s`)
- Step 2A (`nltcs, plants` on RTX 4090 D): `1.30 GPUh`
- Step 2B (`baudio, jester, bnetflix` on RTX 4090 D): `1.50 GPUh` (`5,400s`)
- Step 2D (`accidents` on RTX 4090 D): `0.55 GPUh`
- Step 2E (`dna` on RTX 4090 D): `0.39 GPUh` (`1,415s`)
- Step 2F (`SoS M=4 & M=16` on RTX 4090 D): `1.00 GPUh` (`3,600s`)
- **Total Formal Stage-0b Runs**: `5.87 GPUh` (incl. `1.0h` `SoS` + `0.39h` `dna` re-run after timeout split; all on idle/shareable RTX 4090 D MPS slots + 1 brief A100 run).
