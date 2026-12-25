# AR106-02 (`SC-QRM`) Stage-0 Probe & Duel Report — **HARD-STOP (`FALSIFIED`)**

- **Date**: 2026-12-25
- **Hardware & Precision**: `beijin-4090D-8-node-01` (`NVIDIA GeForce RTX 4090 D`, strict `torch.float32`, `allow_tf32=False`, launched via `a2r.pipelines.task_factory launch` per-GPU queue; every task ran all arms on the exact same physical GPU: `door-open` on `beijin8n1-gpu3`, `drawer-open` on `beijin8n1-gpu6`).
- **Verdict**: **`STOP` (Honest Stage-0 Falsification)** — Do **NOT** spend Stage-0b ablation or Tier-1 GPU hours.

---

## Cold-Water Four Questions

1. **Q1 ($\Delta_{\text{net}}$ vs strongest baseline)**:
   - `door-open` (`K=10`, `qrm_direct` zero sparse bonus, 3 paired probe seeds `[101,102,103]`): `Ours_SC_QRM` **`66.67% SR` (`28.00% AUC`)** vs `Vanilla_QRM_All` **`73.33% SR` (`46.67% AUC`)** $\implies$ **`-6.66 pp SR` / `-18.67 pp AUC`**.
   - `drawer-open` (`K=10`, `sparse_plus_pbrs`, 3 paired probe seeds `[101,102,103]`): `Ours_SC_QRM` **`60.00% SR` (`17.33% AUC`)** vs `Veto1a_Stratified_TermBCE` **`66.67% SR`** and 2-line `Veto0b_Stratified5050_QRM` **`60.00% SR` (`28.00% AUC`)** $\implies$ **`-6.67 pp SR` vs `Veto1a`**, tied SR / **`-10.67 pp AUC`** vs `Veto0b`.
   - `K=25` scaling: `door-open` `Ours_SC_QRM 66.67%` vs `Vanilla 6.67%` / `Veto0b 0.00%` (`+60.0 pp`), **but completely reversed on `drawer-open`**: `Vanilla_QRM_All 86.67%` (`30.67% AUC`) > `Veto0b 66.67%` (`26.67% AUC`) > `Ours_SC_QRM 33.33%` (`10.67% AUC`, **`-53.34 pp`** vs `Vanilla`).
2. **Q2 (Main Evidence vs Diagnostic Guardrail)**:
   - Diagnostic Part 0 (6D exact-GT MDP) reproduced the theoretical mechanisms in isolation (`stalled_fp: 1.00 -> 0.00`, `viol_s: 1.419 -> 0.047`, `prefix_rho = +1.00`), but real 3D MetaWorld (main evidence) falsified both the failure-trap prevalence premise and the downstream RL advantage.
3. **Q3 (Where It Fails)**:
   - On real MetaWorld (`door-open`, `drawer-open`, `peg-insert-side` with `N_succ=10, V=5`), `Vanilla_QRM_All` already achieves `AUROC = 1.000` and terminal false-peak rate `2.5%–7.5%` (far below the `15%` Stage-0a gate).
   - On `drawer-open`, `Ours_SC_QRM` (bounded terminal push + 50/50 + forward absorption risk) **increased** terminal false-peak rate from `3.3%` (`Vanilla`) to `41.7%` and degraded `K=25` SR from `86.7%` to `33.3%`.
   - On Part 0 irreversible one-way slips, reverse triangle inequality $d(s_t,g^+) \ge d(s_T,g^+) - d(s_T,s_t)$ degenerates as expected (`d_back = 46.57` vs `d_fwd = 10.98`), leaving `41.7%` early pre-slip false peaks even in the toy MDP.
4. **Q4 (Independent Sample Size)**:
   - `3` disjoint probe seeds `[101, 102, 103]` $\times$ `20` eval episodes/seed = `60` paired eval episodes per arm per `(task, K)`. Reserved holdout seeds `[201..205]` untouched and SHA-256 verified disjoint.

---

## 1. Blind-Review (`strategy HOLD`) P0 Fixes Implemented

1. **P0-1**: Implemented faithful `Veto0e_HiRE_Faithful` (`arXiv:2609.27068v1` §4.2: $\mathcal{B}^+=\mathcal{G}^+$, $\mathcal{B}^-=\mathcal{G}^-_{\text{term}}$ only), added `Veto1a_Stratified_TermBCE` (2-line 50/50 + 10-line terminal BCE), and applied uniform $\hat{\sigma}_d$ ScaleNorm on $\mathcal{D}_{\text{succ}}$ across all quasimetric arms.
2. **P0-2**: Dropped falsified `Soft-min` (confirmed flat/no benefit in Part 0 `M=1..100` sweep), replaced with multimodal pessimistic UCB $\bar d_{\text{pess}}=\mu_d+\beta_{\text{unc}}|d_1-d_2|$ + hard $\min_g$, bounded low-margin terminal push + forward failure-absorption risk $\bar d(s,\mathcal{G}^-_{\text{term}})$, and explicitly dissected stalled traps vs irreversible one-way slips vs rim-repulsion moat in Part 0.
3. **P0-3**: Ran 5-minute anti-0%-floor health checks (`v1` & `v2`), eliminated early-termination entropy penalty on standard MetaWorld episodes, added RLPD `LayerNorm TwinQCritic` + `init_alpha=0.05` uniformly across all arms, and verified the `PBRS-only` absorbing-terminal assertion (`assert_pbrs_absorbing_terminal`).
4. **P0-4**: Avoided OGBench `*-play` mechanical-truncation failure-label trap; halted cleanly at Stage-0.

---

## 2. Part 0: Exact-GT 6D Diagnostic MDP Microscope (`K=50`, 3 seeds)

File: `results/part0_exact_6d_mdp.json` (`1047.5s`, RTX 4090 D FP32)

| Arm (all quasimetrics share Twin-IQE `num_critics=2`) | Stalled Trap FP↓ | One-Way Slip Early FP↓ | One-Way Slip Mid FP↓ | Rim Margin (`late-mid`)↑ | Prefix $\rho$↑ | $\mathcal{D}_{\text{succ}}$ Viol↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Vanilla_QRM_All` | 1.00 | 0.00 | 0.00 | +0.41 | +1.00 | 1.4188 |
| `Veto0a_SuccessOnly_QRM` | 1.00 | 0.50 | 0.00 | +0.48 | +1.00 | 0.0949 |
| `Veto0f_SuccessOnly_PessUCB` | 1.00 | 0.33 | 0.00 | +0.45 | +1.00 | 0.0949 |
| `Veto0b_Stratified5050_QRM` | 1.00 | 0.08 | 0.00 | +0.48 | +1.00 | 0.0757 |
| `Veto1a_Stratified_TermBCE` | 0.33 | 0.75 | 0.00 | +1.90 | -0.43 | — |
| `Veto0c_QRM_PessUCBOnly` | 1.00 | 0.00 | 0.00 | +0.43 | +1.00 | 1.4188 |
| `Veto0d_UniformFailPush` | 0.33 | 0.00 | 0.00 | +0.56 | +1.00 | 0.0642 |
| `Veto0e_HiRE_Faithful` (§4.2) | 1.00 | 1.00 | 0.89 | +2.36 | -1.00 | — |
| `Legacy_SC_BlindCoff_SoftMin` | 0.00 | 0.42 | 0.00 | +0.46 | +1.00 | 0.0347 |
| `Ours_SC_QRM` (P0-revised) | **0.00** | 0.42 | **0.00** | **+0.49** | **+1.00** | **0.0469** |

**Reverse-Triangle Propagation Boundary (`Ours_SC_QRM`, `K=50`)**:
- Stalled trap basin: $d(s_T, g^+)=11.48$, backward $d(s_T, s_t)=0.30$ $\implies$ lower bound $+11.18$ (`100%` positive, `st_fp=0.00`).
- Irreversible one-way slip early pre-slip: $d(s_T, g^+)=51.56$, backward $d(s_T, s_t)=46.57$ (large!) vs forward $d(s_t, s_T)=10.98$ (small!) $\implies$ lower bound shrinks to $+4.99$ (`slE=0.42`, honest propagation boundary).
- Shared productive prefix: backward $d(s_T, s_{\text{pre}})=78.61$ $\implies$ lower bound $-67.14$ (`0%` positive, vacuous, `pre=+1.00`).

---

## 3. MetaWorld Real-Policy Stage-0 Duel (`N_succ=10, V=5`, 100k SAC, RLPD 50% demo, 3 probe seeds `[101,102,103]`)

Files: `results/stage0_duel_door_open.json` (`beijin8n1-gpu3`, `4772s`), `results/stage0_duel_drawer_open.json` (`beijin8n1-gpu6`, `4543s`), `results/stage0_health_check_v2.json` (`2589s`).

### 3A. Full 10-Arm Duel at `K=10` (3-seed mean ± std)

| Arm | `door-open` (`qrm_direct`) SR% | `door-open` AUC% | `door-open` Term FP | `drawer-open` (`sparse+PBRS`) SR% | `drawer-open` AUC% | `drawer-open` Term FP |
|---|---:|---:|---:|---:|---:|---:|
| **`Vanilla_QRM_All`** | **73.33 ± 24.94** | **46.67** | **0.033** | 13.33 ± 18.86 | 6.67 | 0.033 |
| `Veto0a_SuccessOnly_QRM` | 0.00 ± 0.00 | 0.00 | 0.050 | 13.33 ± 18.86 | 2.67 | 0.383 |
| `Veto0f_SuccessOnly_PessUCB` | 0.00 ± 0.00 | 0.00 | 0.033 | 20.00 ± 16.33 | 4.00 | 0.383 |
| `Veto0b_Stratified5050_QRM` | 33.33 ± 47.14 | 16.00 | 0.050 | 60.00 ± 43.20 | **28.00** | 0.408 |
| **`Veto1a_Stratified_TermBCE`** | 0.00 ± 0.00 | 0.00 | 0.050 | **66.67 ± 47.14** | 13.33 | 0.375 |
| `Veto0c_QRM_PessUCBOnly` | 20.00 ± 16.33 | 33.33 | 0.033 | 53.33 ± 41.10 | 10.67 | 0.042 |
| `Veto0d_UniformFailPush` | 13.33 ± 18.86 | 22.67 | 0.042 | 53.33 ± 41.10 | 21.33 | **0.025** |
| `Veto0e_HiRE_Faithful` (§4.2) | 0.00 ± 0.00 | 0.00 | 0.050 | 33.33 ± 47.14 | 9.33 | 0.075 |
| `Sparse_SAC` | 0.00 ± 0.00 | 1.33 | — | 0.00 ± 0.00 | 13.33 | — |
| `Ours_SC_QRM` (P0-revised) | 66.67 ± 47.14 | 28.00 | 0.050 | 60.00 ± 32.66 | 17.33 | 0.417 |

### 3B. $K$-Scaling Ladder (`K = 0 -> 1 -> 10 -> 25`, 3-seed SR% / AUC%)

| Task | Arm | `K=0` | `K=1` | `K=10` | `K=25` |
|---|---|---:|---:|---:|---:|
| `door-open` (`qrm_direct`) | `Vanilla_QRM_All` | 0.0 / 0.0 (`Veto0a`) | **33.3 / 13.3** | **73.3 / 46.7** | 6.7 / 20.0 |
| `door-open` (`qrm_direct`) | `Veto0b_Stratified5050` | — | 13.3 / 8.0 | 33.3 / 16.0 | 0.0 / 2.7 |
| `door-open` (`qrm_direct`) | `Ours_SC_QRM` | — | 13.3 / 6.7 | 66.7 / 28.0 | **66.7 / 20.0** |
| `drawer-open` (`sparse+PBRS`) | `Vanilla_QRM_All` | 13.3 / 2.7 (`Veto0a`) | 20.0 / 6.7 | 13.3 / 6.7 | **86.7 / 30.7** |
| `drawer-open` (`sparse+PBRS`) | `Veto0b_Stratified5050` | — | **26.7 / 12.0** | 60.0 / **28.0** | 66.7 / 26.7 |
| `drawer-open` (`sparse+PBRS`) | `Ours_SC_QRM` | — | 13.3 / 9.3 | 60.0 / 17.3 | 33.3 / 10.7 |

### 3C. Gate Verdict
- **Stage-0a Gate**: **FAILED** (`Vanilla_QRM_All` near-miss terminal false-peak rate is `2.5%–7.5% < 15%`, `AUROC=1.000`, and `Vanilla_QRM_All` improves strongly with failed data on both tasks).
- **Stage-0b Gate**: **FAILED** (`Ours_SC_QRM` loses to `Vanilla_QRM_All` by `-6.66 pp` SR / `-18.67 pp` AUC on `door-open K=10`, loses to `Veto1a_Stratified_TermBCE` by `-6.67 pp` SR and to 2-line `Veto0b` by `-10.67 pp` AUC on `drawer-open K=10`, and loses by `-53.34 pp` to `Vanilla_QRM_All` on `drawer-open K=25`).
- **Recommendation to Leader**: Mark `AR106-02` (`SC-QRM`) **`STOP / FALSIFIED`** at Stage-0 and recycle GPU budget to the next frontier idea.
