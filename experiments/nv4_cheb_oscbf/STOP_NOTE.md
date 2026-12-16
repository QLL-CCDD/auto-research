# STOP_NOTE — NV4-14 (`CHEB-OSCBF`) Stage-0b 诚实证伪与止损记录

- **日期**：2026-12-15
- **终局状态**：`L0_FALSIFIED`（`FALSIFIED_STOPPED`，Stage-0b 单 seed 双轮实测亲手证伪，未扩 Tier-1、未打扰独立冷水初审官）
- **公开 3D 基准与实测合规**：官方 `robosuite` 7-DoF Franka Panda 刚体动力学 + 真实 MuJoCo 实体碰撞体（`mj_contact` 真值判障）+ 官方额定力矩上限（`[80×5, 12×2] Nm`）与额定 `2.4–3.0 kg` 负载；严格 FP32 (`allow_tf32=False`)，`t=0` 零泄漏，`assert_arm_parity = True`，全量源码与 JSON 完整留档（遵守 `G35`）。

---

## 一、核心证伪铁证（v1 + v2 双轮全 8 臂 CRN 实测，`N=48` each）

1. **v1 中速版（`v_max=0.55 m/s`, [stage0b_panda_duel.json](results/stage0b_panda_duel.json)）核心动力学消融零净胜**：
   - `arm8_ours_cheb_oscbf (41.67%)` 虽在 `S2` 提升中位力矩半径 `min_r`（`+0.602` vs `+0.399`）并领先静态姿态 `OSCBF (20.83%, +20.8pp)` 与 `Veto-1b (33.33%, +8.3pp, 4W/0L)`，但与**去掉全部 $M(q)^{-1}/G(q)/\tau_{\max}$ 动力学的纯运动学消融 `arm5_ablation_kinematic_cheb (41.67%)` 完全打平（`+0.00 pp, 0W/0L, p=1.0`）**。
2. **v2 工业高速重载+动态横扫障碍版（`v_max=0.90 m/s`, [stage0b_panda_duel_v2.json](results/stage0b_panda_duel_v2.json)）被纯运动学消融与 5 行 `Veto-1b` 双双反杀**：
   - `arm5_ablation_kinematic_cheb`（纯运动学距离零空间）：**`50.0% SafeSR` (`Coll=22.9%`, `InfEp=43.8%`, `6.66 ms`) — 全场第 1！**
   - `arm2_veto1_geom_grav_null`（路径 A/B 指定 5 行几何斥力+关节居中+重力余量零空间）：**`47.9% SafeSR` (`Coll=22.9%`, `InfEp=43.8%`, `3.53 ms`) — 速度 2.2× 更快且反杀 `Ours`！**
   - `arm6_ablation_min_single` (`47.9%`) 与 `arm7_ablation_nonsmooth_cheb` (`47.9%`) 均反超 `Ours`；
   - **`arm8_ours_cheb_oscbf`**：仅 **`45.8% SafeSR` (`Coll=35.4%`, `InfEp=45.8%`, `7.88 ms`)**，相对 `Veto-1b` **`-2.08 pp (1W/2L, p=1.0)`**，相对 `Kinematic-Cheb` **`-4.17 pp (0W/2L, p=0.50)`**；在远伸展重载门洞 `S1` 上碰撞率反从 `6%` 飙升至 **`50%`**（`SafeSR 6.2%` vs `Veto-1b 18.8%`）。

---

## 二、物理根因与战略教训（写入 `NV4` 墓碑库）
1. **归一化切比雪夫半径梯度存在“奇异分母作弊”物理缺陷**：归一化半空间裕度 $s_i = (b_i - A_i\tau^*)/\|A_i D_\tau\|_2$ 的分母是动力学力矩杠杆范数 $\|n_i^\top J_k M^{-1} D_\tau\|_2$；对其关于构型 $q$ 做梯度上升时，优化器会通过**降低连杆可控杠杆（逼近构型奇异/弱控制方向）来拉大比值**，在高速重载场景下反而把机械臂推向难以刹停的弱力臂碰撞姿态（`S1 Coll 6% → 50%`）。
2. **局部解析零空间 CBF 梯度已被 5 行几何+重力组合零空间和纯运动学软最小距离封顶**：耗资 2.2× 算力解 LP + 动力学包络梯度，仍输给 3.5ms 的 5 行 `Veto-1b`（`47.9%`）和纯运动学 `Kinematic-Cheb`（`50.0%`）。
3. **战线彻底转向信号**：初代 + 二代连续在“局部手工解析 CBF 补丁”（`NV4-02/08/11/12/13/14`）上被 `Veto-1` 平凡基线或消融击穿，后续 **`NV4-15+` 严禁再立任何局部规则/解析 CBF-QP 小改课题**，必须转向**基于真实 GPU 计算的端到端高维学习型安全策略/可达性值函数/安全世界模型认证核心机理问题**！
