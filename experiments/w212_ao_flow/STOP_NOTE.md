> ⛔ **[SAC 审计状态声明 (L0 / FALS-31)]** 本目录对应课题 `W2-12 (AO-Flow)` 已于 `P105` 76.3 分钟 Fuse-1 诚实熔断止损归档（`FALS-31`），严禁重启或继续耗卡。

# W2-12 (`AO-Flow / GSA-Flow`) — P105 Fuse-1 诚实止损档案

- **状态**：`L0_STOPPED` (`EARLY_STOP_FUSE1_SHELL_WEAK_OR_NO_GAIN`)
- **日期**：`2026-12-13`
- **硬件与开销**：`l40s-1`（NVIDIA L40S 48GB，严格 `torch.float32`，零 RoboDojo，零特权），实耗 **`4,578.3 s`（76.3 分钟）**，于 `15:31:09 CST` 自动触发 `Fuse 1` 正常退出（`rc=0`）并零空转交棒 `P106 (CA-01 LIBERO-10 --resume)`，省下后续 3 道任务约 ~3.5 小时算力。

## 1. 保留的原封证据校验
- 审核通过源码（SAC `0-Defect PASS`）：`experiments/w212_ao_flow/run_p105_w212_ao_flow_pilot.py`（`74,413 B`，`SHA-256: 2fecd4eaa0a2e10286eb021b4444166f58b323b3ebe20e73cef7630257dc4d32`）
- 真实 3D 闭环结果 JSON：`experiments/w212_ao_flow/results/p105_w212_ao_flow_pilot.json`（`80,472 B`，纯 LF 无 BOM，`SHA-256: b84e3626df48e71c36088bbfc3da8372a7601cf2a3f1e9638b7b21a588b4dc00`）

## 2. `P105` 实测结果摘要（Task 1: `basketball-v3`, `mod 50` 严格互斥留出盲测 `n=16`）
- 运行期自检全部通过：`ALGEBRAIC EQUIV CHECK PASS (max_abs_diff = 9.54e-7)`；Zero-Selection 自动筛选 4 题为 `['basketball-v3', 'box-close-v3', 'coffee-push-v3', 'peg-insert-side-v3']`。
- Task 1 (`basketball-v3`) 留出盲测（`eval_ids = 8..23`, `n=16`）：
  - `veto1_0_sft_init (lr=0)`：`0.0% (0/16)`
  - `diag_step0_zeropad`：`6.2% (1/16)`｜`diag_step0_clamped_t_cg`：`0.0% (0/16)`｜`diag_step0_t1_only_cg`：`12.5% (2/16)`
  - `arm0_vanilla_official`：`0.0% (0/16)`（训练 10 轮最高 `2/12`，第 4 轮起断流 `0/12`）
  - `arm1_veto1_naive_zeropad`：`0.0% (0/16)`
  - `arm2_veto1_frozen_win`：`0.0% (0/16)`（训练 1–2 轮 `1/12`，第 3 轮起断流 `0/12`）
  - `arm3_veto1_fixed_plus_cg`：`0.0% (0/16)`（训练 1/3 轮 `1/12`、`2/12`，第 4 轮起断流 `0/12`）
  - `arm4_ours_ao_alt_1x`：`0.0% (0/16)`（训练第 1 轮 `1/12`，第 2 轮起断流 `0/12`）
- **Fuse 1 硬熔断裁决**：`best_shell_sr (0.0%) - sft_init (0.0%) = 0.0 pp < +6.25 pp` → 立即触发 `EARLY_STOP_FUSE1_SHELL_WEAK_OR_NO_GAIN`。

## 3. 诚实归因与止损决策
1. **单卡全 300M Action Expert 小批在线 GRPO 失稳**：在单张 L40S 小批（`12` 条 rollout，仅 `1–2` 条正回报、其余全负优势）且无强 KL 锚定约束下，单轮多步更新直接将全 300M Action Expert 推离预训练动作流形，5 臂无一例外迅速归零（再次印证 `W2-07` 中单卡小批更新过多参数必崩的物理边界）；
2. **科学边界与止损理由**：
   - 0-GPU 阶段发现的 **Asymmetric Padding Leakage**（`5/5` 官方代码库、`9/9` 官方权重 `action_in_proj` 幽灵列 `83.5%–99.6%`、`Pi0.5` `37.9%–48.4%` 梯度噪声方差及 `±C_g` 奇对称消噪余弦 `0.90–0.99`）均为真实、可复现的机理现象；
   - 但在单卡 L40S 预算下无法在全 300M Expert 上稳定闭环证出 `>= +7 pp` 净增益，而切回低参量 `T-Table` 又会与已封版 `W2-07` 产生同轨撞车（Veto 8）。按“不硬堆步数、不盲目续训、不拆篇”原则，正式归档止损。
