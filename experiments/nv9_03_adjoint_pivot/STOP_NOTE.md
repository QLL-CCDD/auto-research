# NV9-03 Stop Note (`L0_FALSIFIED` — `NO_HEADROOM_STRONG_BASELINE`)

## 1. Idea Summary
- **ID**: `NV9-03` (`Adjoint-Pivot`: Differentiable SE(3) Adjoint Virtual-Pivot Action Factorization)
- **Public 3D Benchmarks**: `RoboMimic NutAssemblySquare-MH` (`300` multi-human demos, `n=30` paired CRN nominal + `n=30` in-hand slip OOD) & `RoboMimic ToolHang-PH` (`200` demos, `n=25` Stage-0a + `n=30` Stage-0b paired CRN), single physical GPU (`Colab Tesla T4`, strict `torch.float32`, `allow_tf32=False`).

## 2. Empirical Results & Forensic Autopsy

### A. `NutAssemblySquare-MH` (`n=30` paired CRN)
| Regime | `wrist_tcp_fm` | `veto1_wrist_hermite` | `veto1_fixed_mean_pivot` | `oracle_adjoint_pivot` | Gate-0 |
|---|---:|---:|---:|---:|---|
| Nominal | `40.0%` | `40.0%` | `46.7%` | `50.0%` (`+3.3 pp` vs best) | `FAIL` |
| In-Hand Slip OOD ($\pm 2.2\text{ cm}$) | `16.7%` | `20.0%` | `6.7%` | `23.3%` (`+3.3 pp` vs best) | `FAIL` |

### B. `ToolHang-PH` Stage-0a (`n=25`) vs Stage-0b (`n=30`) Forensic Reconciliation
- **Stage-0a (`n=25`, seed offset 10000)**: `wrist_tcp_fm = 40.0%` (`10/25`), `veto1_wrist_hermite = 44.0%`, `veto1_fixed_mean_pivot = 48.0%`, `oracle_adjoint_pivot = 68.0%` (`17/25`).
- **Stage-0b (`n=30`, seed offset 20000, identical `wrist_tcp_fm` checkpoint loss `0.3013`)**:
  - `wrist_tcp_fm`: **`63.3%` (`19/30`, Stage-1 `93.3%`)**
  - `veto1_fixed_mean_pivot`: `46.7%` (`14/30`)
  - `ablation_aux_pg_concat`: `56.7%` (`17/30`)
  - `ours_no_twist_preserve`: `56.7%` (`17/30`)
  - `ours_self_adjoint_pivot`: `70.0%` (`21/30`, Stage-1 `96.7%`)
- **Exact Paired McNemar Tests (`n=30`)**:
  - `ours_self_adjoint_pivot` vs `wrist_tcp_fm`: **`a_wins=6, b_wins=4, exact_mcnemar_p = 0.7539`** (pure sampling noise).
  - `ours_self_adjoint_pivot` vs `ablation_aux_pg_concat`: **`a_wins=10, b_wins=6, exact_mcnemar_p = 0.4545`** (non-significant).
- **Self-Discovery Collapse**: Under joint training regularization (`0.80 * ||p_body||^2`), learned `PivotFieldNet` collapsed to `0.14 cm` (Stage-2 tool) and `0.31 cm` (Stage-1 frame) instead of discovering the `9.35–15.5 cm` functional lever arms; unregularized kinematic LSQ on free-space transport arcs locks onto large-arc ICRs (`22–26 cm`) rather than contact tips.

## 3. Structural Lesson (Permanent Tombstone)
1. **Small-sample variance trap on Flow Matching rollouts (`n=25`)**: Changing only the ODE sampling noise seed shifted `wrist_tcp_fm` from `40.0%` (`10/25`) to `63.3%` (`19/30`). Always verify `exact_mcnemar_p` and strong baseline stability before advancing.
2. **Action-only vs Full-frame Squeeze**:
   - On fixed-CAD nominal benchmarks (`ToolHang-PH`, `Square-MH`), a plain `1.2M` wrist-TCP Flow Matching policy already memorizes the single-tool lever arm (`63.3%` on `ToolHang-PH`), leaving `< +7 pp` non-significant headroom.
   - Under OOD in-hand slip (`Square-MH slip_ood`), action-only adjoint reparameterization fails (`23.3%` vs `20.0%` Hermite) because the observation side (`eef_pos`) remains OOD; canonicalizing *both* observation and action into object-tip frames collapses directly into crowded object-centric policies (`SPOT 2411.00965`, `Tool-as-Interface 2504.04612`, `FOCI Policy 2609.08743`).

## 4. Artifacts Preserved
- `experiments/nv9_03_adjoint_pivot/results/stage0a_results.json`
- `experiments/nv9_03_adjoint_pivot/results/stage0b_results.json`
- `experiments/nv9_03_adjoint_pivot/stage0a_adjoint_pivot_probe.py`
- `experiments/nv9_03_adjoint_pivot/stage0b_self_adjoint_duel.py`
