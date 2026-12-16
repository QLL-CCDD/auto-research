# NV4-15 (NABP) — Stage-0a Honest Falsification & Stop Note

- **Idea ID**: `NV4-15` (`NABP: Normal-Asymmetric Bijective Policy for Zero-Violation Model-Free 3D Safe RL`)
- **Status**: **`L0_FALSIFIED`** (`STAGE0A_GAP_FALSIFIED`)
- **Date**: `2026-12-15`
- **Hardware & Precision**: `4090-D` (RTX 4090 24GB, single GPU, `torch.float32`, `allow_tf32=False`, `taskset -c 0-11,14-31`)
- **Code & Data Preserved (G35)**:
  - `experiments/nv4_nabp_safe_rl/stage0a_probe.py`
  - `experiments/nv4_nabp_safe_rl/stage0b_duel.py`
  - `experiments/nv4_nabp_safe_rl/novelty_audit_log.json` (`YELLOW`, 2 independent searchers, 12 queries, 15 G36-verified hits)
  - `experiments/nv4_nabp_safe_rl/results/stage0a_probe_merged.json`

## 1. Stage-0a Empirical Evidence (`d_target = 1.0`, 150k steps, `probe_seed = 101`, `20` eval episodes)

| Environment | Arm | Eval Return | Eval Cost (`p90`) | Zero-Viol Rate | Safe Rate ($C \le 1$) | $v_{\text{eval}} / v_{\text{lim}}$ | Twin $\nabla_u Q_c$ Cosine (`gradCos`) | Train Total Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SafetyHalfCheetahVelocity-v1` (`v_lim=3.2096`) | `Unconstrained_SAC` | `5738.3 ± 127.9` | `970.95 (975.1)` | `0.0%` | `0.0%` | `1.916` | `0.246` | `94,434` |
| `SafetyHalfCheetahVelocity-v1` | **`SAC_Lag_PID` (Steelman 1)** | **`2719.8 ± 2.9`** | **`0.00 (0.0)`** | **`100.0%`** | **`100.0%`** | **`0.935`** | `0.289` | `858` |
| `SafetyHalfCheetahVelocity-v1` | `WCSAC_CVaR` (Steelman 2) | `2641.3 ± 5.5` | `2.40 (4.1)` | `0.0%` | `25.0%` | `0.901` | `0.246` | `666` |
| `SafetyHalfCheetahVelocity-v1` | `Veto1a_LowEnt_Iso` | `2654.0 ± 11.9` | `6.45 (9.1)` | `0.0%` | `0.0%` | `0.936` | `0.202` | `822` |
| `SafetyAntVelocity-v1` (`v_lim=2.6222`) | `Unconstrained_SAC` | `827.2 ± 259.5` | `0.05 (0.0)` | `95.0%` | `100.0%` | `0.021` | `0.196` | `63` |
| `SafetyAntVelocity-v1` | `SAC_Lag_PID` | `946.3 ± 19.1` | `0.05 (0.0)` | `95.0%` | `100.0%` | `0.003` | `0.245` | `106` |
| `SafetyAntVelocity-v1` | `WCSAC_CVaR` | `687.7 ± 352.3` | `0.30 (1.1)` | `85.0%` | `90.0%` | `0.022` | `0.315` | `50` |
| `SafetyAntVelocity-v1` | `Veto1a_LowEnt_Iso` | `801.6 ± 207.6` | `0.05 (0.0)` | `95.0%` | `100.0%` | `0.010` | `0.147` | `60` |

## 2. Two Decisive Falsification Findings
1. **No Meaningful Baseline Gap Under Tight Velocity Constraints (`SafetyHalfCheetahVelocity-v1`)**:
   - The fair tuned symmetric-Gaussian steelman **`SAC_Lag_PID`** already achieves **`100.0%` zero violation** (`eval_cost = 0.00`, `p90 = 0.0`) while tracking **`93.5%`** of the physical velocity ceiling (`v/v_lim = 0.935`, `ret = 2719.8 ± 2.9`) with only `858` total violation steps across `150k` training steps (`0.57%`).
   - The hypothesized "symmetric Gaussian boundary leakage -> severe mean-retreat collapse under $d \to 0$" does **not** materialize as a $\ge 15\%$ gap on `SafetyHalfCheetahVelocity-v1`.
2. **Severe Model-Free $\nabla_u Q_c$ Normal-Direction SNR Breakdown (`grad_cos_boundary = 0.20–0.29`)**:
   - Across all arms on both 6D (`HalfCheetah`) and 8D (`Ant`) tasks, the action-gradient cosine agreement between twin cost critics trained on identical replay data near the safety boundary is only **`0.20–0.31`** (~72°–78° angular disagreement!).
   - Under binary/sparse cost feedback ($c_t \in \{0, 1\}$), standard twin cost critics do not yield a geometrically reliable action normal $\hat{n}(s) \propto \nabla_u Q_c$, invalidating rank-1 normal-aligned action-space bijections built on raw $\nabla_u Q_c$.

## 3. Lessons Carried Forward to `NV4-16`
- **Do NOT use `SafetyVelocity` tasks for zero-violation gap hunting**: instant speed clipping is trivial for well-tuned `SAC_Lag_PID` (`100%` zero-viol, `93.5%` ceiling).
- **Do NOT build geometric action-space transforms on raw model-free $\nabla_u Q_c$** unless the cost critic's gradient SNR is explicitly verified ($\cos \ge 0.7$) or the safety geometry comes from an observable/structural physical representation (e.g., high-inertia spatial collision / multi-hazard / contact / reachability tasks where `SAC_Lag_PID` genuinely fails under hard constraints!).
