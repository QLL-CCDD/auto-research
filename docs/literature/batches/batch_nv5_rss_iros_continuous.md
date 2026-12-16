# BATCH-NV5 持续调研与立项验算日志（RSS 2027 & IROS 2027 纯机器人连续控制赛道）

> **赛道代号**：`NV5`（纯机器人 Sim2Real 动力学失配快修、非光滑接触延迟史密斯控制与非抓取/灵巧物理控制；**100% 零 VLA / 零 BC / 零 Diffusion / 零 Flow Matching / 零 RoboDojo**）  
> **更新时间**：`2026-12-13 18:22 CST`  
> **目标出口**：主攻 **`RSS 2027`**（8 页正文，原创物理/控制/学习机制）与 **`IROS 2027`**（IEEE `ieeeconf.cls` 6–8 页 + 1–3 分钟高清闭环对比视频）

---

## 一、首轮 0-GPU 双路查重与 `<5s` 纯 CPU 经典控制钢人淘汰漏斗

| 候选方向 | 去 VLA/BC 改造后核心机制 | 双路去壳查重 + P-Accept 0-Token 扫描 | 纯 CPU `G27` 零效应 & 经典控制钢人验算 | 0-GPU 裁决 |
|---|---|---|---|---|
| **淘汰项 A (`CHAIN-B1` 原双臂解耦)** | 双臂绝对-相对协同柔顺残差 | 兄弟赛道已立项 `NV1-08 (OMIF-RL)` | 避免内部自撞直接放弃 | ⛔ **0-GPU 避让放弃** |
| **淘汰项 B (`CHAIN-B3` 去流场版：黑盒 RL 部署前逆动力学门控 + 10 轨可逆动作适配)** | 源逆动力学共形门控 + 10 条无奖安全轨迹拟合保微分同胚单调动作适配器 | Searcher-A (19 查) + Searcher-B (22 查) = 41 查询 + arXiv 17 篇验真；P-Accept `RSS'26 0.1631 / IROS'25 0.1570 / ICRA'25 0.1958`；捕获高相关近邻 `Warp (2606.31043)`、`FADA (2606.28476)`、`SG-SR (2507.06111)`、`PEA (2611.28308)`、`GAT/RGAT/GARAT` | G27 零失配 20 轮 FPR = `0.00`（守住 `93.33%` vs 无门控 MLP `91.67%`）；但**复合非线性失配上 6 行经典钢人 `Classic_Global_LS` 与 `PEA_Linear_Delay` 直接达 `100.0%` (`err=0.0624`)，反超 `Ours_CID_Diffeo 80.83%`**（小样本低速差分噪声过拟合） | ⛔ **0-GPU Veto-1 科学止损**（省去整轮 L40S 烧卡） |
| **首发立项 `NV5-01` (`NS-SMITH-RL`)** | **双向物理耦合**：接触帧剔除的零特权在线延迟-滞后联合辨识 $\leftrightarrow$ 非光滑单侧接触互补门控多步史密斯预估（零重训包裹 3D 强接触黑盒连续 RL） | Searcher-C (27 查) + Searcher-D (21 查) = **48 独立查询** + arXiv **20/20 验真**；P-Accept `RSS'26 0.1371 / IROS'25 0.1828 / ICRA'25 0.2198 / ICML'26 0.1792`；正面界定 `2611.00668`、`DEER (2406.03102)`、`DT-CORL (2506.00131)`、`DFBT (2505.00546)`、`IROS'26 WS Hybrid-MLP` 与 `Delay Randomization (2610.32277)`，`openreview_attribution_clean=true` | **G27 零延迟护栏**（$n=120$）：`Vanilla = Classic_EKF_Smith = Ours = 86.67%`（0.00 pp 偏差）；**变延迟 3–6 步 + 滞后 0.40 + 未知摩擦非抓取推滑**（$n=150$）：`Vanilla 6.00%`（91.3% 过力）、`Veto1_LiveEMA 3.33%`、`Blind_Delay_DR 6.67%`、`Classic_EKF_Smith 20.67%`（**穿墙外推幻觉 `0.0433 m` 致半路停滞**）→ **`Ours_NS_Smith 83.33%`（0.0% 过力、0.0% 过冲、0.0000 m 穿墙）** | ✅ **锁定为 `NV5-01` 进入 3D MuJoCo Tier-1 上卡验证** |

---

## 二、`NV5-01 (NS-SMITH-RL)` 置顶《冷水四问披露表》（上卡前预注册）

| 冷水四问 | 预注册口径与止损红线（尚未上卡，零提前 3D 胜绩宣称） |
|---|---|
| **Q1. 满配真基线净增益门** | 在 3D MuJoCo `Robosuite 1.4.1` 7-DoF Franka Panda 非抓取推滑接触闭环中，变延迟（2–5 步 @ 20Hz）+ 执行器滞后 $\lambda \in [0.25, 0.55]$ + 未知桌面摩擦下，`Ours_NS_Smith_RL` 相对 $\max(\text{Vanilla\_RL},\ \text{LiveEMA},\ \text{DelayDR\_Stack\_SAC\_BestLR [3档LR]},\ \text{Classic\_EKF\_Smith},\ \text{FixedDelay\_Smith\_2611},\ \text{Smooth\_MLP\_Smith},\ \text{Direct\_MultiStep\_DFBT},\ \text{Hybrid\_MLP\_NoCompl})$ 取得 **`>= +5.0 pp`** 闭环净增益（否则免审直砍，立即切换 `NV5-02`）；且 `Ours` 必须显著击败关闭接触帧剔除的 `Ours_NoContactReject` 消融并降低 $(\hat{d}_t, \hat{\tau}_a)$ 辨识误差。 |
| **Q2. 榜单余量与分辨区** | 0 延迟源 SAC 在 3D `Panda-Push3D` 处于稳定健康区间（~75%–90%，作 `G27` 零延迟零退化护栏），变延迟+滞后主战场处于 **`25%–75%`** 有效分辨区；按延迟档与 3 seeds 分别报 `n / W-L / Holm-p / 95% CI`，绝不混池。 |
| **Q3. 预期失效边界（Where It Fails）** | ① **纯无接触自由空间轨迹跟踪**（无刚体接触跳变，预期与 `Classic_EKF_Smith` 持平，仅作非劣效护栏）；② **延迟长度超过完整接触推进窗口或极高频随机乱序抖动**（单步在线滞后辨识窗口不足）；③ **初始视觉完全丢失被推物体位置**（超出本体+位置观测可辨识域）。 |
| **Q4. 最小切片样本量与硬规程** | 严格 `torch.float32`（`allow_tf32=False`），3 独立 seeds × `n = 64` 严格独立初始态配对 CRN（打印 `len(set(init_state_idx)) == 64`）；失败局超时率 `> 70%` 必核步数上限；全臂同卡 `l40s-1` 完成；预留 IROS 2027 对比轨迹导出接口。 |

---

## 三、Phase 3 排队空窗期储备预研（下一棒 `NV5-02` 已过 0-GPU 双路查重 + P-Accept + CPU 验算）

> **严格守规**：在 `P119 (NV5-01)` 完赛前不建新实验目录、不触碰四表台账，严守 `Max-1` 排队令牌与零黑户目录铁律；以下 `NV5-02` 已完成全套 Phase 1 前置 0-GPU 准备，一旦 `P119` 收果分流（若直砍或获放行后有空档）可 5 分钟内接力上卡。

### 下一棒储备 `NV5-02`：`LIMIT-SURF-RL` —— 免力传感器射影归一化极限面在线辨识 × 运动锥一致连续 RL（主攻 `RSS 2027` / `IROS 2027`）
- **核心力学升维（由 Searcher-E & Searcher-F 独立红队联合提炼）**：
  - 针对外观完全相同但内部偏心质心反转（$c_y \in [-7.5, +7.5]\text{ cm}$）与桌面空间异质摩擦跳变的非抓取推滑操控，严格规避“准静态纯运动学不可辨识绝对质量 $\times$ 绝对摩擦”的物理陷阱，聚焦**尺度不变射影极限面最小充分状态（广义有效摩擦中心 $\text{Effective CoF } (\hat{c}_x, \hat{c}_y)$ + 无量纲回转-平动半径比 $\hat{c}$）**——单边推滑的**运动锥（Motion Cone / 防滑边界）**本身仅依赖射影归一化参数，无需力传感器！
  - 采用带遗忘因子的 Sticking/Sliding 运动锥耦合在线递推辨识 + **运动锥一致物理归一化动作空间参数化**，实现对回合中途异质摩擦斑块跳变与 OOD 极端偏心反转的快速无滑移追踪。
- **双路独立去壳查重（31 查询，`YELLOW` 已划界，`openreview_attribution_clean=true`）+ 四会 `P-Accept` 0-Token 扫描**：
  - `P-Accept` 最高相似度：`RSS'26 0.1598`、`IROS'25 0.2278`、`ICRA'25 0.2237`、`ICML'26 0.1481`；
  - 必引高重叠近邻与 `delta_boundary`：`AP-SysID (2612.07122)`（需离线 MLP + 独立探针，遇回合中突变摩擦/OOD 几何易退化）、`PhyPush (2605.26284)`（仅开环对心直线推滑标量估计）、`Phys2Real (2510.11689)`（重型 VLM+3DGS 视觉先验）、`Raei et al. (2502.17226)`（1D 平动惯性滑移无旋转极限面）、`Bergmann GRU-RL (2411.08622)`、`RMA (2312.04670)` 与经典 `Hogan & Rodriguez (IJRR 2020)`。
- **纯 CPU 刚体椭球极限面验算实证（`19.88s`, $n=150/200$）**：
  - **G27 零偏心护栏**（$c_y=0, n=150$）：`Classic_GeoCenter = Classic_PID_IntegralYaw = Ours_LimitSurf_Cone = 100.0%`（零退化，辨识 MAE `0.69 mm`）；
  - **未知偏心反转**（$c_y \in [-7.5, +7.5]\text{ cm}, n=200$）：`Blind_Conservative_DR 4.5%`、`Classic_GeoCenter 34.5%`、最强经典抗风车积分钢人 `Classic_PID_IntegralYaw 68.5%` → **`Ours_LimitSurf_Cone 85.5%`**（净胜经典积分钢人 **`+17.0 pp`**，免力传感器质心辨识 MAE `1.02 mm`）。
- **上卡强制同场钢人基线矩阵**：① `Blind-DR-SAC`；② `GRU-History-SAC (3-LR)`（`2411.08622`）；③ `RMA Teacher-Student`（`2312.04670`）；④ `AP-SysID-MLP + SAC`（`2612.07122`）；⑤ `Online-LS + Hybrid-MPC`（`Hogan & Rodriguez`）；⑥ `Classic-PID-IntegralYaw`；⑦ `Ours w/o Motion-Cone Action Param`（消融）。

### 远期探索淘汰记录：`NV5-03`（齿轮齿隙迟滞跟踪假说 — 0-GPU CPU Veto-1 淘汰）
- 经 14.5s 纯 CPU 齿轮齿隙物理验算（`backlash_half in [0.03, 0.12]`, `n=80`）：经典高增益反馈 `Classic_HighGain_PD` 直接达 **`78.75%`**（`RMSE=0.0365`），大幅击败在线齿隙前馈补偿 `Ours_OnlinePlayHyst_Comp (16.25%)` 与固定逆齿隙 (`7.5%`)。触犯 Veto-1，**0-GPU 果断淘汰，不建目录、不耗 GPU**。当前 `NV5` 全部高成活率储备高度聚焦于 **`NV5-01 (NS-SMITH-RL, P119 排队中)`** 与第一候补 **`NV5-02 (LIMIT-SURF-RL, 0-GPU 全预检通过)`**。
