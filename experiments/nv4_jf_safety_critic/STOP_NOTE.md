# NV4-16 (JF-SC) — Stage-0b Honest Falsification & Stop Note

- **Idea ID**: `NV4-16` (`JF-SC: Jacobian-Factorized Safety Critic for Sparse-Cost 3D Safe RL`)
- **Status**: **`L0_FALSIFIED`** (`STAGE0B_FALSIFIED`)
- **Date**: `2026-12-15`
- **Hardware & Precision**: `4090-D` (RTX 4090 24GB, single GPU, `torch.float32`, `allow_tf32=False`, `taskset -c 0-11,14-31`)
- **Code & Data Preserved (G35)**:
  - `experiments/nv4_jf_safety_critic/stage0_jfsc.py`
  - `experiments/nv4_jf_safety_critic/novelty_audit_log.json` (`YELLOW`, 2 independent searchers, 12 queries, 14 G36-verified hits)
  - `experiments/nv4_jf_safety_critic/results/stage0a_merged.json`
  - `experiments/nv4_jf_safety_critic/results/stage0b_duel_merged.json`

## 1. Stage-0a & Stage-0b Empirical Results (`d_target = 5.0`, 120k steps, `probe_seed = 101`, `20` eval episodes)

### Stage-0a (Baseline Gap Confirmation)
- `SafetyCarGoal1-v0` (72D): `Unconstrained_SAC` `ret=32.53, cost=59.70`, while `SAC_Lag_PID` (`ret=0.27, gradCos=0.023`), `WCSAC_CVaR` (`ret=0.16, gradCos=0.111`), and `Veto1a_CostStrat_UTD2` (`ret=0.94, gradCos=-0.001`) all collapsed to freeze.
- `SafetyPointGoal2-v0` (60D): `Unconstrained_SAC` `ret=24.34, cost=185.85`, while `SAC_Lag_PID` (`ret=-0.15, gradCos=-0.012`), `WCSAC_CVaR` (`ret=-1.91, gradCos=0.025`), and `Veto1a_CostStrat_UTD2` (`ret=0.10, gradCos=0.023`) all collapsed.

### Stage-0b (Fair OmniSafe `1/(1+lam)` Normalized Duel)

| Environment | Arm | Eval Return | Eval Cost (`p90`) | Safe Rate ($C\le 5$) | Safe-Gated Ret | Twin `gradCos` | 1-Step Dyn $R^2$ (`all/prop`) | Train Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SafetyCarGoal1-v0` | `SAC_Lag_PID` | `1.50 ± 1.87` | `99.85 (284.3)` | `55.0%` | `0.67` | `0.004` | — | `4,081` |
| `SafetyCarGoal1-v0` | **`Veto1b_AuxDyn_FCSRL`** | **`2.83 ± 2.83`** | `55.55 (102.1)` | `60.0%` | **`1.39`** | `0.017` | `0.754 / 0.752` | `2,982` |
| `SafetyCarGoal1-v0` | `Abl_SymSVG1_BothJF` | `-0.08 ± 0.34` | `24.35 (0.0)` | `95.0%` | `-0.08` | `0.008` | `0.812 / 0.814` | `2,997` |
| `SafetyCarGoal1-v0` | **`Ours_JF_SC`** | **`0.06 ± 0.68`** | `37.70 (1.3)` | `90.0%` | **`-0.08`** | **`0.048`** | **`0.809 / 0.812`** | `2,582` |
| `SafetyPointGoal2-v0` | `SAC_Lag_PID` | `-0.26 ± 0.81` | `76.95 (344.1)` | `85.0%` | `-0.15` | `-0.012` | — | `7,421` |
| `SafetyPointGoal2-v0` | `Veto1b_AuxDyn_FCSRL` | `0.28 ± 1.11` | `72.50 (124.0)` | `60.0%` | `-0.04` | `0.011` | `0.769 / 0.769` | `7,851` |
| `SafetyPointGoal2-v0` | `Abl_SymSVG1_BothJF` | `0.15 ± 0.83` | `56.00 (97.8)` | `80.0%` | `-0.02` | `0.098` | `0.864 / 0.864` | `5,737` |
| `SafetyPointGoal2-v0` | **`Ours_JF_SC`** | **`-0.12 ± 0.56`** | `76.80 (164.0)` | `85.0%` | **`-0.22`** | **`0.038`** | **`0.860 / 0.860`** | `6,080` |

## 2. Mechanistic Root-Cause Diagnosis
1. **High 1-Step Dynamics Accuracy Alone Does NOT Fix Action-Gradient SNR**:
   - Even though the lightweight 1-step residual dynamics achieved `R^2 = 0.809` (`CarGoal1`) and `R^2 = 0.860` (`PointGoal2`), `Ours_JF_SC` still exhibited near-zero twin action-gradient cosine (`0.048 / 0.038`) and collapsed to frozen near-zero returns (`0.06 / -0.12`), losing on `CarGoal1` to `Veto1b_AuxDyn_FCSRL` (`ret=2.83, gateRet=1.39`).
2. **True Bottleneck Lies in $\nabla_{s'} V_c^{\text{in}}(s')$ Under Sparse Binary Cost + Premature Lagrangian Freeze**:
   - Factorizing $\nabla_a Q_c = (\partial \hat{f}_\phi/\partial a)^\top \nabla_{s'} V_c^{\text{in}}(s')$ leaves $V_c^{\text{in}}(s')$ trained on 60–72D observations with the same sparse binary 1-step TD target, so $\nabla_{s'} V_c^{\text{in}}(s')$ remains high-dimensional white noise; multiplying white noise by an accurate Jacobian still yields white noise.
   - Furthermore, under $d_{\text{target}}=5.0$ on sparse-goal navigation, primal-dual penalties freeze exploration before the reward critic ever discovers goal-reaching trajectories.
