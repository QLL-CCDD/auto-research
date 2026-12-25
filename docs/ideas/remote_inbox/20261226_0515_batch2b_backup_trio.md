# Batch-2b 候补 3 强批处理 0-GPU 预检裁决：`20261226_0515_batch2b_backup_trio`

- **提交时间**：`2026-12-26 05:15`
- **目标会议**：`ICML 2027`（常规实证主会轨）
- **严守边界**：已避开全仓全部现役活题（含 `NV501-14`、`NV502-08` 及刚投递的 `PG-InfoCatWM`）、全部历史墓碑及 `arXiv:2612.*` 同期工作。

---

## 一、Batch-2b 3 进 1 0-GPU 源码核查与 6 维数学红队裁决总表

| 批次序号 | 候选简称（修订定名） | 查重评级 & `peer_mean_sim` | 最终裁决 | 0-GPU 源码与数学红队核心实证发现 | 处置动作 |
|---|---|---|---|---|---|
| **#1（有条件过关）** | **`FoldGraft-WM`**<br>（原 `NullGraft-WM` · Pre-LN2 双生抵消 $U_\perp$ SVD 窄分支 + 周期折叠回吸） | `YELLOW-HIGH`<br>Top-10 `0.2033` / ICML `0.1815`（须正面区分 `Plasticity Injection` / `GradMax` / `FIRE`） | **`REVISE → 有条件储备投递`** | 源码核实 `TD-MPC2 (LN+Mish+SimNorm)` 与 `R2-Dreamer (RMSNorm+SiLU)` 均无 ReLU，`ReDo` 休眠占比为 **`0.000`**（真病理是有效秩塌缩与共线），且原位改写经 `LN_1` 泄漏冲击、`Halpern` 锚定在非平稳迁移下恶化 **`3.1×`**。但 0-GPU Exp 5 验证了真火种：重构为 **Pre-LN2 双生抵消 $U_\perp$ SVD 窄分支（严格 `0.00e+00` 零冲击）+ 周期蒸馏折叠回吸**，在 100× 旧主子空间锁死下以 1/4 宽度碾压 `CBP/FIRE/同宽随机` 并保持 `1×` 固定参数对抗 `Plasticity Injection` 的 $M\times$ 爆炸。 | **已投递 `im-jepawm` 作高 UTD 储备**，硬前置 `~2.0–2.4 GPUh` 零方法病理门禁（确认高 UTD 塌缩且 `Agent-Only Reset` 解不了才启方法） |
| **#2** | `Stein-JVP DMO` | `YELLOW-HIGH`（ICML Top-10 `0.1491 < 0.15`；撞 `Bundled Contact Gradients [2609.30951]` + `Guided ES`） | **`STOP`（0-GPU 止损）** | 核实 `DMO_code` 原生已是异方差高斯 NLL + 25 步 GRU；0-GPU 实测 **`66.9%–67.7%`** `set_state` 高斯微扰将支撑足插进地面引发 **`22×–111×`** 罚力爆飞；$\delta_{\text{nl}}$ 自适应带宽在光滑区极性反转锁死 $\sigma_{\max}$ 误差放大 **`1600×`**，在库仑黏滑奇函数间断点 $\delta_{\text{nl}}\equiv 0$ 恶化尖峰 **`40×`**；等总仿真步数闭环测试中主方案推进暴跌 **`3.6×`**，惨败 0 查询 `DMO + NoiseAug`。 | 淘汰归档，防后续重踩 |
| **#3** | `QCV-MPPI` | `YELLOW-HIGH`（ICML 9/10 为 LLM LoRA 伪匹配；正撞 `VR-MPPI` Sec. III-C/IV-D） | **`STOP`（0-GPU 止损）** | 一手核实 `VR-MPPI (2602.03639v1)` 已实现零梯度随机平滑二次代理并在 MuJoCo 硬接触推球击败 MPPI/CMA-ES；`dial-mpc` 实为 `Hnode=4..6` 样条（`D=48..60`，非 200–500）且内置 Z-score 与固定 $\lambda$ 冲突；0-GPU 60D 闭环测试中 `QCV` 门控 **`88.5%–100%`** 归零、关门控 ESS 暴跌 **`5.5×–13×`**，全面惨败 5 行 **`Mean-Only Warm-Start`**。 | 淘汰归档，防后续重踩 |

---

## 二、`FoldGraft-WM` 落地硬约束与零方法门禁

1. **彻底删去原案 3 处错误设计**：删除 `ReDo` 休眠阈值、删除原位 `LN` 前改写、彻底删除 `Halpern O(1/k)` 锚定；
2. **核心重构机制**：采用 **Pre-LN2 双生抵消 $U_\perp$ SVD 窄分支**（严格 `0.00e+00` 零坐标系冲击 + 消灭出权置零 Step-1 死锁）+ **周期蒸馏折叠回吸（Fixed-Capacity Fold-In）**，独门壁垒精准锁定在“多轮高 UTD 重置下保持严格 `1×` 固定参数与 0 MPPI 规划延迟，对抗 `Plasticity Injection` 的 $M\times$ 爆炸与 `FIRE/S&P` 的坐标系震荡”；
3. **Stage-0a 零新算法病理门禁（`~2.0–2.4 GPUh`）**：先在 `TD-MPC2 (5M)` 状态版 `Dog-Trot`（100k 步）仅跑 3 臂（`UTD=1`、`UTD=4 Vanilla`、`UTD=4 + Agent-Only Reset`），验证高 UTD 确有世界模型有效秩塌缩/回报停滞且 `Agent-Only Reset` 无法解决后再启方法对比，否则 0 方法开发成本直接止损。
