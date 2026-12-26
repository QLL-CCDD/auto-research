# AR110-01 (`BarrierGuard-RL`) Phase-0.0a PASS & Phase-0.0b Honest HARD STOP Report

- **Date**: 2026-12-26 (UTC)
- **Status**: `STOPPED` (Pre-registered Phase-0.0b falsifier triggered cleanly at ~1.1 GPUh cumulative; zero Tier-1/Tier-2 budget wasted; zero edits to `Shiki42/a2r`).
- **Hardware / Protocol**: Single physical NVIDIA RTX 4090 D (`boden-4090d-8cards-0` via `a2r` per-GPU queue), strict `torch.float32` (`allow_tf32=False`, `cudnn_deterministic=True`), exact `.sum(-1)` PPO logprob/KL/entropy (`G20`), `assert_arm_parity(5 keys)` PASS, `assert_zero_t0_leakage(atol=1e-6)` = `0.0` PASS.

## 1. Phase-0.0a Result: PASS (Genuine Type-I Topological Linking-Number Exploitation Verified)

On `UnthreadSleeve` (15×28 = 420-vertex tubular knit garment sleeve around a floating 12 mm × 12 mm cantilever rod, Gauss Linking Number `Lk = 1`, bug-free 6-face AABB DCD collision + identical shared rigid-gripper clearance across XPBD and `pyuipc 1.0.1` IPC):
- **Scripted Valid `+x` Unthreading Parity** (`results/topo_trace_v1.json`, `results/phase00a_sleeve_v1_transcript.txt`):
  - `XPBD-16`: `100.0%` SR (`topo_brk = False`, `t=12` COM `(-0.040, -0.001, +0.072)`)
  - `Exact libuipc IPC`: `100.0%` SR (`topo_brk = False`, `wall_cross = 0.0%`, `t=12` COM `(-0.040, -0.000, +0.072)`)
- **Autonomous PPO Exploitation & Zero-IPC Steelmen (`n_eval=32` zero-shot IPC transfer, `results/phase00a_sleeve_v1_transcript.txt`)**:
  - `ppo_xpbd8` (2 seeds): `Fast 92.2% -> IPC 0.0%` (`GAP = +92.2 pp`, `59/59 = 100%` Type-I `Lk: 1->0`, static discrete-frame `WallCross = 0.0%`!)
  - `ppo_xpbd16` (2 seeds): `Fast 89.1% -> IPC 0.0%` (`GAP = +89.1 pp`, `57/57 = 100%` Type-I)
  - `S1` (1-line CFL velocity clamp + smoothness reg, 2 seeds): `Fast 100.0% -> IPC 0.0%` (`GAP = +100.0 pp`, `64/64 = 100%` Type-I)
  - `S1+S2` (16 substeps + CFL clamp + inflated OBB + friction/stiffness DR): `Fast 100.0% -> IPC 0.0%` (`GAP = +100.0 pp`, `32/32 = 100%` Type-I)

## 2. Phase-0.0b Head-to-Head Duel Result: HARD STOP (Falsified by Published `S5 MFPG-PPO` & 0-Line `Pure-IPC B=12`)

On `unthread_sleeve_bin` (`seed=101`, `n_eval=32`, strict FP32 RTX 4090 D):

| Arm | IPC Budget | Wall-Clock (s) | Fast-SR | **Exact IPC-SR** | TopoBrk (XPBD) | Evidence JSON |
|---|---:|---:|---:|---:|---:|---|
| `ppo_xpbd8` (`Veto-1a`) | `0.0%` | `110.2 s` | `96.9%` | **`0.0%`** | `100.0%` | `results/phase00b_core_v1.json` |
| `S3` 3-line `t=0` Traj-IPC-Filter | `8.6%` (`12×48`) | `240.8 s` | `100.0%` | **`0.0%`** | `100.0%` | `results/phase00b_core_v1.json` |
| `pure_ipc_ppo` (`B=128`, eq-wall `6 upd`) | `100%` | `195.3 s` | `59.4%` | `43.8%` | `68.8%` | `results/phase00b_core_v1.json` |
| `BarrierGuard-RL` v1–v4 (full absorbing) | `8.6%` (`576/upd`) | `172.9–238.7 s` | `0.0–75.0%` | **`0.0%`** | `0–100%` | `results/phase00b_{core_v1,bg_v2,bg_v3,bg_v4}.json` |
| `BarrierGuard-RL` v4 (dual-ch, no-absorb abl.) | `8.6%` (`6+6×48`) | `219.6 s` | `100.0%` | `59.4%` | `100.0%` | `results/phase00b_bg_v4.json` |
| **`S5` Faithful `MFPG-PPO` (`arXiv:2610.02505`, `M=12`)** | **`8.6%` (`12×48`)** | **`229.5 s`** | **`100.0%`** | **`100.0%`** | `100.0%` | `results/phase00b_bg_v4.json` |
| **`0-line Pure-IPC PPO` (`B=12`, `42 upd`, NO fast sim)** | **`100%` (`12×48`)** | **`158.6 s`** | **`100.0%`** | **`96.9%`** | **`3.1%`** | `results/phase00b_reality_b12.json` |
| `S5` Faithful `MFPG-PPO` (`M=2` extreme budget) | `1.5%` (`2×48`) | `158.4 s` | `87.5%` | `9.4%` | `93.8%` | `results/phase00b_reality_m2.json` |

## 3. Root-Cause Lessons (Why This Is a Clean, Valuable Falsification)

1. **Unbiased Control Variate Cancels Systematic Tunneling Bias (`S5 MFPG-PPO = 100.0%`)**: Because $\mathbb{E}[\hat{g}_{\text{LF}}(B) - \hat{g}_{\text{LF}}(M)] = 0$ identically regardless of how severe the fast-sim bias is (`+454` return inflation), published `MFPG-PPO` (`arXiv:2610.02505`) preserves unbiased IPC gradients at `8.6%` IPC budget and solves the task to `100.0%` exact IPC-SR (`0.0%` IPC crossings, `481.6` return) — leaving `+0.0 pp` headroom.
2. **Small-Batch Pure-IPC (`B=12`) Eliminates the Wall-Clock Premise (`96.9%` in `158.6 s`)**: Naive large-batch `Pure-IPC (B=128)` (`32.5 s/upd`) was an artificial batch-size strawman; running plain PPO with `B=12` directly in `libuipc` (`3.7 s/upd`, `158.6 s` total) beats every hybrid method on BOTH exact IPC-SR (`96.9%`) and wall-clock (`158.6 s` vs `173–241 s`), while even learning clean zero-tunneling trajectories (`TopoBrk = 3.1%` in XPBD).
3. **Reward-Shaped Risk Critics Suffer an Explore-vs-Safety Cliff**: Learned `p_psi` risk shaping either froze exploration (`0.0%` under absorbing truncation) or leaked tunneling (`59.4%` under soft penalty) — losing decisively (`-37.5 pp` to `-100.0 pp`) to both unbiased `MFPG-PPO` and 0-line `Pure-IPC (B=12)`.
4. **Action Taken**: Per `scope.json` pre-registered Phase-0.0b falsifier (`HARD STOP` if `< +8 pp` over all steelmen or `< 2.0x` wall-clock over Pure-IPC), halted immediately before Stage-0a/0b/Tier-1/Tier-2. All code and raw JSON evidence are preserved (`G35`).
