# AR110-01 — BarrierGuard-RL: Mitigating Contact-Tunneling Policy Exploitation in Parallel Cloth RL via Pre-Contact Penetration-Free IPC Verification

- **Topic ID**: `AR110-01` (Lane `AR110`, Branch `remote-exp/AR110-01`, Target: **ICML 2027 Main Track**)
- **Date**: `2026-12-26`
- **Novelty Verdict**: `YELLOW` (0 `RED`; dual-path independent audit, 2 searchers, 18 queries, 16/16 live G36 arXiv API verifications, zero `arXiv:2612.*` citations)
- **Peer Alignment (`--strict-track --track main`)**: ICML 2026 `mean_sim = 0.152` (`0/10 position`), ICLR 2026 `mean_sim = 0.166` (`0/10 position`), ICLR 2027 (10,876 papers) `mean_sim = 0.232` (`0/10 position`)
- **Strict Isolation**: Zero modifications to `Shiki42/a2r`, `main`, `MASTER_IDEA_LEDGER.md`, or any `a2r` remote directory. Parallel-jaw two-finger grippers ONLY (zero dexterous hands / tactile / teleop / VLA / BC / SFT / action-chunk / flow-diffusion / 3B+).

---

## 1. Origin & Pivot Lineage
Phase-1 dual-path novelty audit of the initial concept ("GPU-batched penetration-free IPC cloth solver + parallel RL / straggler decoupling") uncovered a direct `RED` collision with **`B-IPC` (`arXiv:2611.39802`, published 2026-11-29, Luo et al. / Minchen Li, CMU & Genesis AI)**, which already solves per-environment decoupled batched IPC rollouts (`Share Structure, Not Decisions`) and benchmarks directly against tiled/multi-process `libuipc`, `Taccel` (`arXiv:2504.12908`), and NVIDIA Newton VBD. We executed an immediate 0-GPU stop and pivoted to an untouched ML+RL scientific gap revealed by `B-IPC`'s own evaluation and limitations:
1. Even with `B-IPC`, batching gains vanish on realistic high-DOF garments (`0.95x` on LeHome 43,632-DoF garments) and PPO had to relax strict convergence to a 6-iteration Newton cap.
2. `B-IPC` only compared Newton VBD vs. IPC on **scripted open-loop trajectories**—never testing how **online RL** actively exploits contact approximations (tunneling, pinch-compliance hooking, self-intersection shortcuts) in fast penetrable GPU cloth solvers (`XPBD`, `VBD`, `PhysX 5`) and collapses under exact zero-penetration IPC evaluation.
3. Conversely, existing multi-fidelity RL methods (`MFPG-PPO` `arXiv:2610.02505`, `MF-HRL-IGM` `arXiv:2509.14848`) suffer **Budget Dilution** (wasting ~85% of expensive oracle calls on free-space non-contact steps) and hit the **Topological Initialization Barrier** (exact IPC rejects already-penetrated meshes).

## 2. Core Method: BarrierGuard-RL
1. **Intersection-Free Pre-Contact Ring Buffer**: Each fast-sim environment maintains a short rolling buffer of states verified crossing-free (`mesh_crossings == 0`) prior to contact, guaranteeing that short $K$-step ($K \in \{8, 12\}$) batched `libuipc` counterfactual verification forks under exact action replay $a_{t-K:t}$ ALWAYS satisfy IPC's intersection-free initialization contract.
2. **Learned Pre-Contact Penetration-Risk Critic ($p_\psi(s_t, a_t)$)**: Lightweight strict-FP32 ensemble critic trained online from sparse IPC counterfactual outcomes $y_t = \mathbb{I}[\text{cross}_{\text{fast}} > 0 \lor \|\Delta x_{\text{IPC-Fast}}\|_\infty > \tau_x \lor (r_{\text{Fast}} - r_{\text{IPC}}) > \tau_r]$, allocating a strict per-update IPC budget $\rho_{\text{IPC}} \in [0.05, 0.15]$ specifically to pre-contact high-risk windows.
3. **Counterfactual IPC-Grounded Advantage & Primal-Dual Lagrangian Constraint**: Substitutes exact IPC rewards on verified windows and enforces $\mathbb{E}_\pi[p_\psi(s, a)] \le \delta$ via a primal-dual Lagrangian penalty + advantage validity weighting across unqueried fast-sim transitions, steering PPO strictly into the IPC-valid zero-penetration manifold.

## 3. Sharp Differentiation vs. Nearest Pre-Dec-2026 Neighbors
- **`MFPG-PPO` (`arXiv:2610.02505`, 2026-10) & `MF-HRL-IGM` (`arXiv:2509.14848`, 2025-09)**: Full-trajectory control variates / episode-level information-gain switching without pre-contact crossing-free micro-forking or topological validity constraints. Included as headline budget-matched `Veto-1d` baseline.
- **`SimuGuard` (`arXiv:2610.41857`, ICLR 2027)**: Evaluation-time rigid-body false-negative auditing (explosive PhysX ejection of frozen VLAs) via solver-tolerance replay. Orthogonal to online training-time false-positive deformable RL tunneling mitigation.
- **`B-IPC` (`arXiv:2611.39802`, 2026-11)**: Pure C++/CUDA solver batching (0 ML); `BarrierGuard-RL` is orthogonal and composes directly with `B-IPC` or `libuipc` by cutting the required fraction of IPC steps by 5-15x.
- **In-Sim Penetration Penalties (`DexGarmentLab`/`EPIC`)**: Computed inside penetrable solvers, missing sub-step tunneling and friction-pinch compliance leakage; tested head-to-head as `Veto-1b`.

## 4. Pre-Pended Phase-0.0 Binary Microscope & Hard Kill Gates (`<= 0.30 GPUh`)
- **Phase-0.0a (`<= 0.12 GPUh`, `probe_seeds=[101, 102]`)**: Verify scripted-motion XPBD↔IPC physics parity, `assert_zero_t0_leakage(atol=1e-6)`, `assert_arm_parity`, and measure zero-shot sim-to-IPC collapse gap of fair GPU XPBD PPO (8 & 16 substeps) on `PinchLift-Cloth` and `ClothFold-Corner`. **Hard Stop** if collapse gap `< 15 pp` on both tasks.
- **Phase-0.0b (`<= 0.18 GPUh`, same physical RTX 4090 D, strict FP32)**: Head-to-head equal-wall-clock duel of `BarrierGuard-RL` (10% IPC budget) vs. `Veto-1a` (refined 16/24-substep XPBD), `Veto-1b` (in-sim DCD/force/velocity penalty), `Veto-1c` (10% uniform-random IPC), `Veto-1d` (budget-matched `MFPG-PPO`), `Veto-1f` (1-line contact-distance trigger), and `Veto-1e` (equal-wall-clock Pure-IPC PPO). **Hard Stop** if net IPC-SR gain `< +8 pp` over all steelmen or speedup `< 2.0x` vs. Pure-IPC.
