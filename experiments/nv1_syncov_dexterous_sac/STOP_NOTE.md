# STOP_NOTE — NV1-33 (`SynCov-SAC`)

> **[SAC 审计状态声明]** 本止损结论基于 `4090-D`（NVIDIA GeForce RTX 4090 24GB，严格 `torch.float32` + `allow_tf32=False`）真实 3D 24-DoF 灵巧手接触基准 `AdroitHandPen-v1` 完整 9 臂 Seed 0（160k 步/臂，5 检查点 × 50 唯一初态配对 CRN，全臂 `unique_init_states=50/50`, `determinism_verified=True`，总耗时 `4,904.5s` ~81.7 min，触发 `Fuse-1` 提前终止 Seed 1；详见 [`nv1_syncov_tier1_results.json`](results/nv1_syncov_tier1_results.json)）。因 `Ours` 在 Final SR 与 AUC SR 上均显著落后最强满配基线与 `Veto-1` 消融，按 Phase 4 客观分流规则**免审直砍止损**。

## 1. 《冷水四问》实测披露表

| 维度 | 实测结论 |
|---|---|
| **Q1. 净增益 $\Delta_{\text{net}}$** | `A8_ours_syncov_sac`：`FinalSR = 8.0%`, `AUC_SR = 14.40%`, `FinalRet = -329.8`（120k 曾达 `24.0%`，160k 跌回 `8.0%`）。显著落后于 3-LR 裸对角 SAC 最强 `B2_diag_sac_lr1e3`（`FinalSR = 38.0%`, `AUC = 23.20%`, 净差 **`-30.0 pp / -8.80 pp`**）、`B1_diag_sac_lr3e4`（`22.0% / 24.00%`）、`B6_veto1_learnable_lr`（`28.0% / 20.40%`）及 `B5_oac_grad_shift`（`24.0% / +495.7`）。 |
| **Q2. 分辨区与统计量** | `AdroitHandPen-v1` 160k 步处于清晰有效分辨区（强基线覆盖 `16%–38%`），每检查点 50 唯一初态配对盲测（全 9 臂共 2,250 评测局）。 |
| **Q3. 失效边界与核心实证证伪** | 在线子空间谱诊断直接证伪核心前提：真实 24-DoF 灵巧手 `AdroitHandPen-v1` 中，跨状态平均的确定性 Critic 动作梯度外积矩阵几乎满秩各向同性（`eff_rank = 21.87 ~ 22.99 / 24`，`spec_ratio = 0.354 ~ 0.409` vs 随机 `0.250`），全局低秩基 $U_t$ 无法刻画高度依赖瞬时手-笔姿态的局部接触协同；反观逐状态端到端输出的 `B6_veto1_learnable_lr`（`28.0% / 20.40%`）显著优于全局静态/流式共享基 `A8 (8.0%)` 与 `B7 (22.0%)`。 |
| **Q4. 完整性与熔断省卡** | Seed 0 全 9 臂完整落盘，`Fuse-1` 自动熔断省下 Seed 1 ~82 分钟算力；`4090-D` GPU 登记已结清。 |

## 2. 完整 9 臂实测结果（`AdroitHandPen-v1`, Seed 0, 160k 步）

| Arm | Params | Final SR% | AUC SR% | Final Ret | AUC Ret |
|---|---:|---:|---:|---:|---:|
| `B0_diag_sac_lr1e4` | 260,914 | 16.0 | 13.20 | -399.3 | -502.0 |
| `B1_diag_sac_lr3e4` | 260,914 | 22.0 | **24.00** | -496.5 | -516.1 |
| **`B2_diag_sac_lr1e3`** | 260,914 | **38.0** | 23.20 | -173.9 | -534.8 |
| `B3_pink_noise_sac` (ICLR'23) | 260,914 | 20.0 | 14.80 | -637.9 | -521.8 |
| `B4_lattice_sac` (NeurIPS'23) | 326,706 | 16.0 | 19.20 | -123.6 | -398.4 |
| `B5_oac_grad_shift` (NeurIPS'19) | 260,914 | 24.0 | 18.00 | **+495.7** | **-212.2** |
| `B6_veto1_learnable_lr` | 297,922 | 28.0 | 20.40 | -238.5 | -214.4 |
| `B7_veto1_random_subspace` | 262,456 | 22.0 | 13.20 | -495.5 | -335.3 |
| `A8_ours_syncov_sac` | 262,456 | 8.0 | 14.40 | -329.8 | -448.5 |
