# NV501-07 · ASQP-MPPI: Trust-Region Batched Active-Set Dual QP Repaired-Proposal MPPI for Safe World Model Planning

## 1. 科学问题与核心机理
- **载体**：纯 MuJoCo **`Safety-Gymnasium`**（主力高惯性非完整 `SafetyCarGoal2-v0`，过关后跨套件接触推箱 `SafetyPointPush1-v0`），单卡 FP32 用 5–10 分钟训好并**彻底冻结**一套 5-member 无特权状态空间 Ensemble MLP 世界模型与平滑安全价值/裕度头 $\hat{g}_\theta(s_t)$（所有规划对比臂严格共享同一冻结检查点，零特权坐标、零重型资产）。
- **核心病灶**：在严格紧致安全预算（`Cost <= 5` 或 `0`）下，硬拒绝采样（`SafeDreamer-OSRP`）在窄安全通道内有效样本数 `ESS -> 1` 抖动停滞，PID-Lagrangian 产生对偶振荡，单步安全盾（`Shield/LatentCBF`）引发局部死锁。
- **ASQP-MPPI（诚实定位为 Repaired-Proposal MPPI，绝不宣称确定性边界投影无偏精确 IS）**：
  1. 对违约粒子 $U^{(i)}$ 单次向量化反传提取跨步激活安全步雅可比 $J_i \in \mathbb{R}^{K \times (H d_a)}$ ($K \le 15$)；
  2. 用 3 轮批处理 Projected Gauss-Seidel 求解带阻尼 $\rho I$ 与严格非负乘子 $\nu \ge 0$ 的 $K\times K$ 对偶有效集 QP：$\min_{\nu \ge 0} \frac{1}{2}\nu^\top (J_i J_i^\top + \rho I)\nu - r_+^\top \nu$，施加信赖域截断 $\Delta U^{(i)} = \text{clip\_norm}(-J_i^\top \nu, \Delta_{\max})$ 防射入 OOD 区域；
  3. 对修复轨迹 $\tilde{U}^{(i)} = \text{clip}(U^{(i)} + \Delta U^{(i)}, -1, 1)$ 执行**冻结世界模型非线性前向重评（Re-evaluation Rollout）**核验真实非线性安全性（根治线性化二次违约），再以带先验偏移正则 $-\|\tilde{U}^{(i)} - \bar{U}\|_2^2 / (2\gamma)$ 的可行粒子加权更新。

## 2. 必配五大钢人与冻结分区
- 钢人对照：① `SafeDreamer-OSRP`（CCEM 硬筛选+软回退）；② `PID-Lagrangian MPPI`；③ **4 行 `3-step PGD Repair MPPI`**（头号 Veto-1 强敌，同非线性重评）；④ `Execution-Time 1-step Safety Filter`；⑤ `Vanilla Unconstrained MPPI`（回报上界参照）。
- 预冻结分区：[safety_gym_seed_partition.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv501_07_asqp_mppi/safety_gym_seed_partition.json)（24 probe / 50 holdout 严格互斥）。
