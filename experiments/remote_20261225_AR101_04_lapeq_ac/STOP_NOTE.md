# STOP_NOTE: AR101-04 (`LapEq-AC`) — Honest Stage-0a + Natural `MT10-v3` Pre-Check Falsification

- **Date**: `2026-12-25`
- **Branch**: `remote-exp/AR101-04` (PR `#95`)
- **Hardware**: NVIDIA GeForce RTX 4090 D (`beijin-4090D-8-node-01`, strict `torch.float32`, `allow_tf32=False`)
- **Proposal to Coordinator**: **STOP `AR101-04` (`LapEq-AC`) at Stage-0a / Pre-Check** — do **not** proceed to Stage-0b (2M-step `MT10-v3` + `DMControl Hard`). All 5 external-review P0/P1 surgical patches were faithfully implemented and tested before falsification.

---

## Cold-Water Four Questions (Q1–Q4)

- **Q1 ($\Delta_{\text{net}}$ vs Strongest Non-Oracle Steelman)**:
  - **Stage-0a Dense 6-Task $10^5\times$ LQR (SAC, seeds `[101, 202]`)**: `LapEq-AC` (default $\lambda_{\text{tr}}=4.0$, post-review exogenous MC + same-episode random pairs) = **`-17.7665`** vs `Veto1j (5-line State-Alpha + symlog(Q))` = **`+0.8526`**, `Veto1i (3-line EpTrajNorm)` = **`+0.8446`**, `Veto1h (1-line symlog(Q))` = **`+0.8414`**, `Oracle Task-ID MT-PopArt` = **`+0.9406`**. Even after a postmortem causal sweep raising $\lambda_{\text{tr}}=100.0$ to restore strict contraction (`edge_gamma_ratio_max = 0.9579 < 1.0`), `LapEq-AC` only reached **`+0.6938`** (`-0.1588` below `Veto1j`, `-0.1508` below `Veto1i`, `-0.1476` below `Veto1h`; 73.8% of Oracle, failing the $\ge 90\%$ Oracle recovery and $\ge 2\times$ lead falsifiers).
  - **Stage-0a Dense 6-Task $10^5\times$ LQR (TD3, seeds `[101, 202]`)**: `LapEq-AC` = **`-41.2920`** vs `Veto1f-Smooth` = **`-3.2313`**, `Veto1h` = **`-3.3475`**, `Vanilla` = **`-3.6165`**, `Oracle` = **`+0.0905`**.
  - **Stage-0a Sparse/High-Var Cross-Episode 6-Task $10^5\times$ LQR (SAC & TD3, seeds `[101, 202]`)**: On SAC, `LapEq-AC` = **`-1.5085`** vs `Veto1i` = **`+0.9524`** (96.8% of `Oracle +0.9842`) and `Veto1h` = **`+0.6969`**. On TD3, `LapEq-AC` = **`-1.7816`** vs `Veto1i` = **`-1.2517`** and `Oracle` = **`+0.2303`**.
  - **Natural Unmodified `MetaWorld MT10-v3` Pre-Check (pure 39-dim obs, SAC 200k, seed `101`)**: `LapEq-AC (lam=1.0)` = **`SR 0.110` (`Ret 440.7`)**, `LapEq-AC (lam=100.0)` = **`SR 0.020` (`Ret 237.6`)** vs `Veto1b (SimbaV2 Global)` = **`SR 0.190` (`Ret 1306.9`)**, `Veto1j` = **`SR 0.180` (`Ret 1245.0`)**, `Vanilla` = **`SR 0.160` (`Ret 1322.9`)**, `Veto1h` = **`SR 0.140` (`Ret 1114.2`)**, and `Oracle Task-ID MT-PopArt` = **`SR 0.230` (`Ret 1144.8`)** (Oracle headroom over `SimbaV2 Global` is only `+4.0 pp` SR, negative on mean return).
- **Q2 (Primary Proof Zone vs Guardrail Zone)**: Falsified directly inside the **primary proof zone** (6-task $10^5\times$ heterogeneous-scale LQR microscope with zero state aliasing AND natural `MT10-v3`). Did not advance to `DMControl Hard` guardrail after failing primary proof zone.
- **Q3 (`Where It Fails` — 4 Independently Verified Failure Modes)**:
  1. **Bounded JS vs Unbounded CE Contraction Gap (Theorem 1 Turns Against `LapEq-AC` Itself)**: Even after applying external review P0 #1 (exogenous pure-reward MC returns $G_t$) and P0 #2 (same-episode random state pairs $(s_t, s_{t'})$ with $O(1)$ graph diameter), because $\operatorname{JS}(p\|q) \le \log 2 \approx 0.693$ while $\operatorname{CE} \sim 3\text{–}4$ nats, $\lambda_{\text{tr}} \in \{0.2, 1.0, 4.0, 20.0\}$ still leaves `edge_gamma_ratio_max = 1.14..2.07 > 1.0` and non-zero $(\bar\mu(s') - \bar\mu(s))/\bar S(s)$, destabilizing the normalized Bellman backup (`opt = -17.77` SAC, `-41.29` TD3). Postmortem isolation (`results/stage0a_postmortem_diag.json`) confirms the exact Theorem 1 phase transition: `lam=4 -> -17.65` (`edge_max=2.07`), `lam=20 -> -0.67` (`edge_max=1.14`), `lam=100 -> +0.6938` (`edge_max=0.9579 < 1.0`), `const_edge_lam20 -> +0.7820` (`edge_max=0.9616`).
  2. **1–5 Line Zero-`task_id` Steelmen Beat Even Contraction-Restored `LapEq-AC`**: Even at $\lambda_{\text{tr}}=100$ (`+0.6938`) or artificially forcing constant transition edges (`+0.7820`), `LapEq-AC` is systematically beaten on Dense LQR SAC by 1-line `Veto1h symlog(Q)` (`+0.8414`), 3-line `Veto1i EpTrajNorm` (`+0.8446`, zero NN), and 5-line `Veto1j State-Alpha` (`+0.8526`), due to (a) `TwoHot-symlog` (`B_s=129, dz=0.25`) quantization floor near zero (`402.7%` relative error on `c_0=0.01`, `est_S=0.431` vs `true_S=0.086` in Assertion A4) and (b) online EMA sensor lag during policy improvement.
  3. **Natural `MT10-v3` Collapse of Both State-Local (`LapEq-AC`) and Per-Episode (`Veto1i`) Normalizers**: On unmodified `MT10-v3` (pure 39-dim obs, linear/MLP256 task decodability `89.6%` with aliasing concentrated in `reach-v3` `33%` and `pick-place-v3` `63.5%`), early failed episodes with tiny return spreads drive local $S$ to near-zero while successful tasks have large returns, causing `LapEq-AC (lam=1)` (`SR 0.110, Q_ratio 3047x`), `LapEq-AC (lam=100)` (`SR 0.020, Q_ratio 26303x`), and `Veto1i` (`SR 0.030, Q_ratio 2756x`) to all collapse far below `SimbaV2 Global` (`SR 0.190`) and `Veto1j` (`SR 0.180`).
  4. **TD3 Real RTX 4090 D Wall-Clock Gate Failure (`A2`)**: Even after fusing `(s, s')` forward passes, single-pass vectorized quantile inversion, and 1-in-4 amortized sensor updates, `LapEq-AC` incurs **`1.3069x`** wall-clock on TD3 (`1.349x` in full training), exceeding the `<= 1.12x` gate (SAC `1.0915x`), whereas `Veto1i` is `0.9267x` (SAC) / `1.0058x` (TD3).
- **Q4 (Measured Independent Sample Sizes)**:
  - Pre-GPU Assertions `A1–A5`: 5 assertions on RTX 4090 D (`250` timed updates/arm after `50` warmup across 16 SAC + 14 TD3 arms; 6 tasks × 40 episodes in `A4`; 400 steps at $d_a=38$ in `A5`).
  - Stage-0a Dense LQR: 16 SAC arms + 14 TD3 arms × 2 `probe_seeds` (`[101, 202]`, `holdout_seeds=[1001..1005]` untouched) × 30 deterministic eval episodes/task (`60` total runs).
  - Stage-0a Sparse/High-Var LQR: 9 SAC arms + 8 TD3 arms × 2 `probe_seeds` (`34` total runs).
  - Stage-0a Causal Postmortem Diagnostic: 5 variants (`lam=20/100`, `zero_mu`, `const_edge_lam4/20`) on SAC seed `101`.
  - Natural `MT10-v3` Pre-Check: 200 episodes aliasing probe (160 train / 40 disjoint test episodes) + 8 SAC 200k-step pilots (`vanilla`, `veto1b_simbav2_global`, `veto1h_symlog_q`, `veto1i_ep_traj_norm`, `veto1j_state_alpha`, `lapeq_ac lam=1.0`, `lapeq_ac lam=100.0`, `oracle_mt_popart`) evaluated on 10 tasks × 10 episodes/task.

---

## Raw Evidence Index (All Scripts & JSONs Committed on `remote-exp/AR101-04`)

- `lapeq_core.py`: Core `LapEqSensor` (exogenous MC + same-episode JS pairs + fused decode), `StateAlphaNet`, `TwoHotSymlogCriticHead`, `HLGaussCriticHead`, `EpisodicReplayBuffer`, `UnifiedActorCritic` (16 arms).
- `lqr_bank.py`: 6-Task $10^5\times$ heterogeneous LQR bank (Dense + Sparse/High-Var slices, exact DARE solutions).
- `run_stage0a_lqr.py` -> `results/stage0a_lqr_v2_results.json`: Complete `A1–A5` assertions, $\lambda_{\text{tr}}$ sweep, Dense 16-arm & Sparse/High-Var 9-arm SAC+TD3 results.
- `run_stage0a_postmortem_diag.py` -> `results/stage0a_postmortem_diag.json`: 5-variant Theorem 1 causal isolation diagnostic.
- `run_mt10_precheck.py` -> `results/mt10_v3_natural_precheck_v2.json`: `MT10-v3` pure 39-dim aliasing probe + 7 SAC 200k pilots (`vanilla`, `simbav2`, `veto1h`, `veto1i`, `veto1j`, `lapeq_ac lam=1`, `oracle`).
- `run_mt10_lapeq100_check.py` -> `results/mt10_v3_lapeq100_check.json`: Focused `MT10-v3` SAC 200k pilot for `LapEq-AC (lambda_tr=100.0)`.
- `novelty_audit_log.json`: Updated with 6 G36-verified external-review entries (`2411.11188`, `2509.23948`, `2310.16828`, `2605.11473`, `2303.04356`, `2310.17805`) and corrected `BRC (2505.23150)` mechanism description.

## Reusable Scientific Leads for Future Research (`leads`)
1. **Verified Theorem 1 Phase Transition**: State-dependent normalization in off-policy Bellman backups exhibits a sharp stability phase transition right at $\max \gamma \bar S(s')/\bar S(s) = 1$ (`edge_max=1.14 -> -0.67`, `edge_max=0.958 -> +0.694`). Any future task-ID-free local normalizer must either enforce exact edge constancy ($S(s')/S(s)\equiv 1, \mu(s')-\mu(s)\equiv 0$) or avoid dividing inside the bootstrapped TD target altogether (as in `symlog(Q)`).
2. **Confirmed P0 #1 High-DoF Entropy-Feedback Instability (`A5`)**: Training a return-scale sensor on entropy-coupled bootstrapped targets diverges exponentially (`S: 1.78 -> 323.7` in 400 steps on $d_a=38, r\equiv 0$), whereas exogenous MC targets stay strictly bounded (`0.211`).
3. **Complementary Failure of `Veto1i` vs `Veto1j/SimbaV2`**: Per-episode trajectory norm (`Veto1i`) excels on dense/moderate-spread LQR (`+0.845 / +0.952`), but collapses completely (`SR 0.030`) on realistic multi-task manipulation (`MT10-v3`) where failed episodes have near-zero reward spread — whereas simple `SimbaV2 Global` (`SR 0.190`) and `Veto1j State-Alpha + symlog(Q)` (`SR 0.180`) stay stable and close to `Oracle MT-PopArt` (`SR 0.230`).
