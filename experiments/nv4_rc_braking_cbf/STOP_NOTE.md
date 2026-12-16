# STOP_NOTE — NV4-13 (`RC-CBF`) Stage-0b 诚实证伪与止损记录

- **日期**：2026-12-15
- **终局状态**：`L0_FALSIFIED`（`FALSIFIED_STOPPED`，Stage-0b 单 seed 阶段自检直砍，未扩 Tier-1、未打扰独立冷水初审官）
- **公开 3D 基准与实测合规**：官方 `Safety-Gymnasium` 3D MuJoCo `SafetyRacecarCircle1-v0`（2 墙）与 `SafetyRacecarCircle2-v0`（4 墙），严格 FP32 (`allow_tf32=False`)，`t=0` 侧信道泄露 `0.0`，五键公平断言 `assert_arm_parity = True`，全量源码（`stage0a_probe.py`, `stage0a_circle_probe.py`, `stage0b_circle_duel.py`）与结果 JSON 完整保留（遵守 `G35`）。

---

## 一、核心证伪铁证（3 项独立法医级实测）

1. **开放平面绕障无制动鸿沟（`SafetyRacecarGoal1-v0`, `N=48`）**：
   - 在原生开放平面圆障任务中，车辆靠转向即可绕开孤立小圆，全 6 臂违约率仅 `0.0%–2.1%`，即使 `Veto-1 loose` 在 `0.16×` 制动降额下亦仅 `2.1%` 违约，不构成真实制动相界鸿沟。
2. **圆环任务 v1（`SafetyRacecarCircle1-v0`, `N=64`, [stage0b_circle1_duel.json](results/stage0b_circle1_duel.json)）核心消融未过 `+5 pp` 门禁**：
   - 虽 `arm9_ours_rc_cbf (56.25%)` 显著领先未调强遗忘因子的外部基线（`RLS 31.25%`, `ACoFi 26.56%`, `LBA 12.50%`, `FixedInit 26.56%`），但相对自身两大核心消融几乎无显著净增量：
     - vs `arm7_ablation_no_probe (54.69%)`：**`+1.56 pp (1W/0L, exact McNemar p=1.000)`**；
     - vs `arm8_ablation_no_asym_contract (51.56%)`：**`+4.69 pp (4W/1L, p=0.375 n.s.)`**。
3. **调强 `RLS (forget=0.90)` 与去噪升级 v2（`Circle1` & `Circle2`, `N=64` each）彻底击穿机理假设**：
   - **10 行经典 `RLS (forget=0.90)` 直接追平 `Oracle`**：在 `Circle1` 上，`arm3_rls_adaptive_cbf` 拿到 **`50.0% SafeSR / 10.05 SafeRet`**，无阈值 `SafeRet` 反超全知 `arm0_oracle (53.1% / 9.95)`！因为连续圆环转弯天然提供持续侧向激励，所谓“巡航零费雪信息右删失盲区”并不成立。
   - **非对称瞬时收缩在真实 MuJoCo 电机响应滞后下极度脆弱**：当将滑移检测门槛收紧至 `0.32` 试图消除冰面单帧误抬时，干地起步电机 1 帧爬升延迟即触发误报，导致 `arm9_ours_rc_cbf` 被 1 步硬收缩锁死在龟速（`Circle1`: **`15.6%` vs `RLS 50.0%`, `-34.4 pp, p=0.0004`**；`Circle2`: **`12.5%` vs `RLS 32.8%`, `-20.3 pp`**），反而大幅惨败给去掉瞬时收缩的缓慢对称 EMA 消融 `arm8_ablation_no_asym_contract`（`45.3%` / `40.6%`）！

---

## 二、战略避坑教训（写入 `NV4` 墓碑库）
1. **禁在持续转弯/持续激励工况上做“右删失零信息盲区”假设**：凡任务本身持续激发加速度/侧向力，调优遗忘因子的 10 行经典 `RLS` 或慢速对称 EMA 即可逼近 `Oracle`，无需复杂主动探底或硬收缩状态机。
2. **禁依赖脆弱的 1 步硬阈值突变收缩**：在真实 3D MuJoCo 执行器动力学中，一阶电机滞后与接触抖动极易引发 1 步残差假阳性；任何非光滑硬收缩安全滤波器都极易被单帧误报永久锁死，反而不如平滑滤波稳健。
3. **下一轮 `NV4-14` 必须彻底跳出“1D/标量参数辨识+规则手调 CBF”**：转向**高维非凸/多约束耦合（10–24 DoF 真实 3D 机器人）且经典 10 行 `RLS`/固定 `HOCBF`/`PPO-Lag` 在数学与结构上均无法解决**的核心安全控制/Safe RL 硬问题。
