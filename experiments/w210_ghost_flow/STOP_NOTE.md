> ⛔ **[SAC 审计状态声明 (L0 / FALS-29)]** 本目录对应课题 `W2-10 (GHOST-FLOW)` 已于 `P101` 27 分钟 Gate A 诚实熔断止损归档（`FALS-29`），严禁重启或继续扩表耗卡。

# W2-10 (GHOST-FLOW) — Stop Note (`L0_STOPPED / FALSIFIED_INFERENCE_ANTI2`)

- **Verdict**: `L0_STOPPED` (`EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED` / `FALSIFIED_INFERENCE_ANTI2`)
- **Date**: `2026-12-13` (CST)
- **SAC Blind-Audit Approval**: `97fcb750-705f-4d74-b723-2451f36a5157`
- **Total GPU Time Spent**: `~27 min` on `l40s-1` (RTX L40S 48GB, strict `torch.float32`; hard Gate-A fuse prevented `~5 h` of wasted full-scale compute)
- **Zero-Touch Sealed Vault**: No sealed `L5` manuscript or directory (including `W2-07`) was touched.

## 1. Preserved Immutable Evidence Artifacts
All original scripts and raw BOM-free LF UTF-8 JSON outputs are preserved unmodified:
- Closed-loop Pilot script: `run_p101_w210_ghost_flow_pilot.py` (`60,553 B`, SHA-256 `ced8e686b64506d0ea67dd73d9469b28ab10f2e32e4bd9175ba0a5f956ff0206`)
- Closed-loop Gate-A raw JSON: `results/p101_w210_ghost_flow_pilot.json` (`217,632 B`, SHA-256 `bcfbd8161bad16269b4408c7e9cc6002d6d153bb6f897635508720776c5952a4`)
- 0-GPU 5-benchmark 16/16 official weight scaling JSON: `results/w210_0gpu_5bench_16pairs_scaling.json` (`SHA-256: f22582cb58778bf30a96c845accd7e4cc910db1e22bcc7b01afcd7e1796a0d7d`)
- 0-GPU MetaWorld 6-model ANOVA & `Veto1-E/F` JSON: `results/w210_0gpu_mw_6model_anova_and_veto1_ef.json` (`SHA-256: e3df78a7e6386f8d9a1832d722d0218b57dc8ae229fd637734bd870be6093859`)
- 0-GPU 7D cross-benchmark (`CALVIN` + `ManiSkill` + `LIBERO` negative control) JSON: `results/w210_0gpu_7d_calvin_maniskill_anova.json` (`SHA-256: 78efaa9e8161a4e2b4f717cf1804a5cbb1621ecf1706d9f6923a4c2db7850938`)

## 2. Why the Inference-Time Antithetic Averaging Hypothesis Was Falsified (Veto 5)
On fixed 4x4 stratified MetaWorld-MT50 (`16 tasks x 2 trials = n=32` bit-exact paired CRN, `Pi0.5-MW-FlowNoise`, strict FP32, `BATCH=2 KV-SHARED EQUIV max_abs_diff = 1.34e-06`):
- `default_single_k5`: **`62.50%` (`20/32`)**, `222.5 ms/chunk`
- `veto1_indep2_k5` (batch=2 KV-shared): **`65.62%` (`21/32`)**, `227.0 ms/chunk` (`+2.0%`)
- `veto1_full_anti2_k5` (batch=2 KV-shared): **`65.62%` (`21/32`)**, `225.1 ms/chunk` (`+1.2%`)
- `ours_equi_anti2_k5` (batch=2 KV-shared): **`65.62%` (`21/32`, `+3.12 pp` vs default, `+0.00 pp` tied with Veto-1)**, `227.1 ms/chunk`
- `ours_ghost_anti2_k5` (batch=2 KV-shared): **`56.25%` (`18/32`, `-6.25 pp` vs default)**, `226.1 ms/chunk`

**Physical Root Cause of Falsification**: Although `GhostAnti2 / EquiAnti2` reduces open-loop L2 deviation from the ghost-marginalized mean by `2.2x–8.6x`, linear output-space averaging over distinct ghost-induced branches under multimodal flow action distributions causes **Mode Averaging** (especially on medium-difficulty manipulation tasks, where `M` dropped from `50.0%` to `37.5%`), canceling variance-reduction benefits in closed-loop 5-step replanning. Per `PLAYBOOK §11 Veto 5` and SAC `[P0-1]`, inference-time particle/antithetic averaging is honestly terminated with zero post-hoc patching.

## 3. Preserved Closed-Loop & 0-GPU Diagnostic Legacy
Despite falsification of inference-time averaging, `W2-10` leaves two rigorously verified diagnostic findings:
1. **Closed-Loop Ghost Flip Rate (`43.75%`, `14/32`) & Universal 16/16 Input-Gradient Hijacking**:
   - Across 15/15 strictly frozen-VLM official RLinf checkpoints spanning 5 benchmarks (`MetaWorld 4D`, `LIBERO/ManiSkill/CALVIN 7D`, `RoboTwin 14D`), `action_out_proj` ghost updates remain `0.00%–0.89%` while `action_in_proj` ghost columns absorb **`72.5%–97.0%`** of RL update energy (`1.1x–4.7x` per dim).
   - In 3D closed-loop MetaWorld (`n=32`), holding the environment CRN and all 4 physical noise dimensions `z_act` bit-identical while resampling only the 28 discarded ghost dimensions (`4` slots) flipped real episode success/failure on **`14/32` (`43.75%`)** episodes.
2. **Closed-Loop Gaussian-Annulus Collapse (`-34.38 pp`) & Pure Shell-Radius Rescue (`+31.25 pp`)**:
   - Zeroing only the 28 unused padded dimensions (`veto1_zeropad_k5`) collapsed closed-loop SR from `62.50%` to **`28.12%` (`-34.38 pp`)** (matching `veto1_zeroall_k5 = 28.12%`; `veto1_zeroall_k2 = 18.75%`).
   - Restoring only the exact shell radius `sqrt(28)` with a zero-cost `1.00x` deterministic constant tensor (`veto1_equi_single_k5` in `{-1,+1}^(H x 28)`) immediately recovered **`+31.25 pp`** to **`59.38%` (`19/32`)**.
   - Additionally, doubling Euler steps (`veto1_default_k10`, `269.4 ms/chunk`) dropped SR by **`-31.25 pp`** to **`31.25%` (`10/32`)**, independently confirming `Pi0.5`'s discrete 5-step `adaRMS` schedule lock in closed loop.
