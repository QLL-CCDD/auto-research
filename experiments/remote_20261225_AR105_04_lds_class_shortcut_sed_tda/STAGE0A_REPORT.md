# AR105-04 (`SED-TDA`) Stage-0a Empirical Report & Honest STOP Proposal

- **Idea ID**: `AR105-04` (`remote-exp/AR105-04`, PR #101)
- **Hardware / Precision**: `zhr` NVIDIA GeForce RTX 5090 (32 GiB), strict `torch.float32` (`allow_tf32=False`, `cudnn.allow_tf32=False`), same-GPU all-arm parity, launched via `a2r` per-card queue (`5090hr1-gpu0`), GPU processes & lock cleanly released post-run.
- **Total Stage-0a Compute**: `~1.12 GPUh` (`stage0a_dattri_audit.py`: `~4.5 min`; `stage0a_cifar_resnet9.py`: `64.40 min`).
- **External Review P0/P1 Patches Incorporated Pre-Run**:
  1. Dimension- and `d_proj`-invariant effective-rank eigenvalue $\bar\lambda^{\text{eff}}(S) = \mathrm{tr}(S^2)/\mathrm{tr}(S)$ (eliminated $d \gg N$ explosion; empirical `eig_ratio_eff` = `12.6×` MNIST-MLP, `124×` CIFAR-2, `35–54×` CIFAR-10/LT ResNet-9).
  2. Exact coupled rank-$r$ Woodbury anisotropic inverse $(S + \gamma_\parallel P_\parallel + \gamma P_\perp)^{-1}$ for `Post-SED-TRAK`, `Unsup-SED-TRAK`, and `Pre-SED-TRAK`.
  3. Full Veto-1 steelmen added: `DeGMatch-Full` (`(I - U_C U_C^T)(g - \mu)`), unsupervised rank-$C$ `LoRIF-Woodbury` (both zero-hyperparam $\gamma=\bar\lambda_\perp^{\text{eff}}$ and 7-pt sweep), `Unsup-SED-TRAK` / `UnsupSVD-GradDot`, 1-line `P_perp-GradDot`, and 1-line `ScoreClassDemean`.
  4. Collinearity-free `CR-LDS(2)` (dropping collinear $N_{\text{tot}}$ under fixed subset size) + zero-variance guard (`std < 1e-10 -> 0.0`) + `CR-LDS(1+2)` + dual `-CE`/`Logit-Margin` targets on `dattri`.
  5. `cifar2_resnet9` ($C=2$, rank $r=1$) tagged as `scope_boundary: low_rank_binary_r1_stress_test`.

---

## 1. Stage-0a Hard Gate Verdict: **FAIL -> Propose `STOP` (Do Not Launch Stage-0b)**

| Hard Gate (from `scope.json`) | Threshold | Real Deep-Network Result (5 Suites) | Status |
|---|---|---|---|
| `G27` Null Calibration (`Rand` / `CR2` / `CS`) | `[-2.0, +2.0] pp` | `mnist_mlp` `-0.10/-0.02`; `cifar2` `+0.24/+0.04`; `bal` `+0.57/+0.70/-0.56`; `rho10` `-0.32/-0.24/+0.09`; `rho20` `+0.02/+0.05/+0.04` | **PASS (5/5)** |
| `G37` Twin-Split Calibration (disjoint halves) | Within `2 SE` | `mnist_mlp` PASS (`max_z=1.66`); `rho10` PASS (`max_z=1.19/1.88`); `rho20` CS PASS (`max_z=1.94`); `cifar2`/`bal` 7/8 arms PASS (only raw `GradDot` fails due to rank-spike lockstep variance) | **PASS (non-GradDot)** |
| `0-Bit Class-Ind` Shortcut (`Rand-LDS`) | `>= 10%` on LT / `dattri` | `cifar10_lt_rho20`: **`12.53%` overall / `24.56%` Minority** (beats oracle `TRAK 20.69%` & `EK-FAC 22.35%`); `rho10` Vary-Corrected `12.34%`. Below 10% on balanced (`mnist_mlp 7.81%`, `cifar2 0.73%`, `bal 4.35%`, `rho10 6.57%`) | **PASS on LT $\rho=20$** (weak on balanced) |
| `CR-LDS(2)` Fidelity vs True `CS-LDS` | `r >= 0.90`, `MAE < 1.5 pp` | `bal`: **`r=0.9689, MAE=0.95pp`**; `rho10`: **`r=0.9295, MAE=1.20pp`**; `rho20`: **`r=0.9738, MAE=0.65pp`** (`CR(1+2)` `r=0.941–0.968`) | **STRONG PASS (3/3)** |
| **`SED-GradDot` vs Strongest Hessian-Free `Veto-1`** | **`>= +5.0 pp` CS-LDS** | `mnist_mlp`: **`-0.21 pp`** vs `LoRIF-HF(eff)`; `bal`: **`-0.85 pp`** vs `LoRIF-HF(eff)` (`-0.04 pp` vs `DeGMatch-Full`); `rho10`: **`-0.10 pp`** (`+0.05 pp` vs `P_perp`, `+0.47 pp` vs `DeGMatch-Full`); `rho20`: **`-0.25 pp`** vs `P_perp` (`-0.05 pp` vs `LoRIF-HF(eff)`) | **HARD FAIL (0/5)** |
| **`Coupled SED-TRAK` vs `TRAK` (practical $\gamma$) & Spread Cut** | **`>= +5.0 pp` & `>= 3×` spread cut** | At `g=0.2` (oracle `g*`): `mnist_mlp` `-0.06 pp`, `bal` `+0.01 pp`, `rho10` `+0.36 pp`, `rho20` `+0.42 pp` (`Pre-SED` `+0.12..+1.04 pp`; **1-line `CC-TRAK` beats `Post-SED-TRAK` on both LT suites!**). At `g=1.0`: `+0.51..+2.11 pp`. Spread cut: **`1.16×–1.44×`** (far below `3×`). | **HARD FAIL (0/5)** |

---

## 2. Cold-Water Four Questions (Q1–Q4)

- **Q1 ($\Delta_{\text{net}}$ vs strongest `Veto-1`)**:
  - **Hessian-free (`SED-GradDot`)**: **`-0.85 pp` to `-0.05 pp`** vs strongest `Veto-1` (`LoRIF-Woodbury-HF(eff)` / `P_perp-GradDot` / `DeGMatch-Full`). Un-strawmanning `DeGMatch-Full` and adding 1-line `P_perp-GradDot` / `LoRIF-Woodbury(eff)` completely eliminates `SED-GradDot`'s claimed `+53.7 pp` linear-pilot advantage.
  - **Curvature-preconditioned (`Post-SED-TRAK` / `Pre-SED-TRAK` / `Unsup-SED-TRAK`)**: **`+0.01 to +0.42 pp`** (`Post-SED`) and **`+0.15 to +1.04 pp`** (`Pre-SED`) at practical/oracle damping `g = 0.2 * lam_perp_eff`, and **`+0.51 to +2.11 pp`** at `g = 1.0`. Worse, 1-line `CC-TRAK` (`P_perp`-only) outperforms `Post-SED-TRAK` on both imbalanced CIFAR-10-LT suites (`14.36% vs 14.28%` on `rho=10`; `16.21% vs 15.80%` on `rho=20`), and unsupervised `Unsup-SED-TRAK` matches or beats supervised `Post-SED-TRAK` on balanced `CIFAR-10` and `cifar2`.
  - **Downstream `CM-TopK` (`cifar10_lt_rho10`, $k=50$, 12 queries)**: `Post-SED-TRAK` `+2.41±0.58` vs `TRAK` `+2.08±0.63` vs `Pre-SED-TRAK` `+1.94±0.70` (within 0.6 SE); `SED-GradDot` `+1.42±0.50` vs `DeGMatch-Full` `+0.94±0.70` (within 0.6 SE).
  - **10% Mislabeled AUROC (`CIFAR-10`)**: Non-degradation guardrail holds (`Post-SED/Pre-SED` `94.94%` vs `TRAK` `94.95%`), while `Train-Loss` (`96.77%`) and `DeGMatch-Full` (`96.00%`) beat `SED-GradDot` (`95.88%`).
- **Q2 (Primary Claim Zone vs Guardrail / Boundary Zone)**:
  - **Primary Multiclass Zone** (`mnist_mlp`, `cifar10_balanced`, `cifar10_lt_rho10`, `cifar10_lt_rho20`): Evaluation/diagnostic claims (class-count shortcut under imbalance, `Vary et al.` amplification of `0-Bit`, `CR-LDS(2)` fidelity `r=0.93–0.97`, `Rand-LDS` false penalty on `CC-TRAK`) **HOLD**, whereas the constructive method `SED-TDA` **FAILS** against strong Veto-1 baselines.
  - **Boundary Stress Zone** (`cifar2_resnet9`, $C=2$, $r=1$): `0-Bit` is negligible (`0.73%`), `DeGMatch-Full`/`P_perp`/`LoRIF-HF(eff)` tie or beat `SED-GradDot`, and `TRAK` vs `SED-TRAK` only separates at extreme over-damping `g=5` (`+1.41 pp`).
- **Q3 (Where It Fails & Root Cause)**:
  1. **Why linear-pilot `+53.7 pp` vanished on real `ResNet-9`**: In the 0-GPU linear pilot, `DeGMatch` was only tested as global mean subtraction (missing top-$C$ PC removal), and `P_perp-GradDot` / `LoRIF-Woodbury` were absent. On real 6.57M-param `ResNet-9`, ANY rank-$C$ spike suppression (`DeGMatch-Full`, `P_perp-GradDot`, `LoRIF-Woodbury(eff)`) captures the entire `+6 to +10 pp` lift over raw `GradDot`.
  2. **Why `SED-TRAK` failed to beat `TRAK` by `>= +5 pp` or cut spread `>= 3×`**: Once `TRAK` uses the dimension-invariant damping scale $\gamma = \gamma_{\text{rel}} \cdot \bar\lambda_\perp^{\text{eff}}$, `g=0.2` sits right at oracle $\gamma^*$ on every suite (`14.46%`, `13.92%`, `15.38%`), where standard `TRAK` already inverts the `35–54×` class-centroid spike accurately. Meanwhile, the low-$\gamma$ floor (`g=1e-4`: `9.29–10.71%`) is governed by within-class noise (unchanged by `SED`), capping total 7-point spread reduction at `1.16×–1.44×`.
- **Q4 (Measured Independent Sample Sizes)**:
  - `dattri` official `mnist_mlp` & `cifar2_resnet9`: $N_{\text{tr}}=5{,}000$, $N_{\text{te}}=500$, $K=50$ official subsets, $5$ official checkpoints averaged.
  - `ResNet-9` `cifar10_balanced` ($N_{\text{tr}}=10{,}000$), `cifar10_lt_rho10` ($N_{\text{tr}}=8{,}175$), `cifar10_lt_rho20` ($N_{\text{tr}}=6{,}811$): $N_{\text{te}}=500$ (50/class), $K=64$ unstratified + $K=64$ class-stratified retrains (+ $32$ seed-2 unstratified replicates for `Vary et al.` on balanced & `rho=10`), $3$ full-model ensemble checkpoints (`probe_seed=0`).

---

## 3. Raw Evidence Artifacts & Reproducible Scripts (`G35`)

- Core module: `experiments/remote_20261225_AR105_04_lds_class_shortcut_sed_tda/sed_tda_core.py`
- Official `dattri` audit runner: `experiments/remote_20261225_AR105_04_lds_class_shortcut_sed_tda/run_stage0a_dattri_audit.py`
- `CIFAR-10 / LT ResNet-9` runner: `experiments/remote_20261225_AR105_04_lds_class_shortcut_sed_tda/run_stage0a_cifar_resnet9.py`
- Raw JSON #1: `experiments/remote_20261225_AR105_04_lds_class_shortcut_sed_tda/results/stage0a_dattri_audit.json`
- Raw JSON #2: `experiments/remote_20261225_AR105_04_lds_class_shortcut_sed_tda/results/stage0a_cifar_resnet9.json`

## 4. Proposals for Leader (`idea-manager`) Decision

1. **Primary Proposal — `STOP` `AR105-04` (`SED-TDA`)**: Close `AR105-04` cleanly at Stage-0a without spending Stage-0b (`2.5–5.5 GPUh`) because both constructive method gates (`SED-GradDot` vs Hessian-free `Veto-1` and `SED-TRAK` vs `TRAK` / `CC-TRAK` / spread reduction) failed decisively across 5/5 real deep-network benchmarks.
2. **Optional Lead for Backlog (Requires Separate Scoping Decision)**: The pure evaluation/diagnostic finding (**unstratified `Rand-LDS` + `Vary Corrected-LDS` class-count shortcut under long-tail imbalance, causing `0-Bit 24.56% > TRAK 20.69%` minority rank inversion and `-7.02 pp` false penalty on `CC-TRAK`, repaired with zero retraining by `CR-LDS(2)` at `r=0.93–0.97, MAE=0.65–1.20 pp`**) is empirically solid on 6.57M-param `ResNet-9`, but would only be viable as a standalone evaluation/audit paper (not bundled with `SED-TDA`) if the leader wants to pursue a pure diagnostic benchmark track.
