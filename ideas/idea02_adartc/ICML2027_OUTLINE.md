> 📌 **[SAC 权威版本指引]** 本文为早期大纲过程稿（所含 `v2.2 Static-d / n=280` 旧口径已废止），唯一有效 ICML 2027 封版终稿为只读保护区 `ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`（`commit 77d7f31`，公平 `Online-d PI-RTC starv=0` 等权 `n=240`）；实时权威台账见 [`docs/ideas/master_idea_ledger.json`](../../docs/ideas/master_idea_ledger.json)。

> 📌 **[SAC 权威版本指引 (2026-12-12)]**：本文件记录的早期 `n=280 / Static-d` 旧口径已废弃；唯一通过 SAC 终审绿灯封版的官方权威终稿位于 **`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`** (`commit 77d7f31`，L40S FP32 公平 `Online-d PI-RTC` `starv=0` 全 4/4 套件等权 `n=240`：`20Hz 72.1%` vs `30.8% / 62.1%`，`10Hz 79.2%` vs `60.4% / 72.1%`)。

# ICML 2027 投稿蓝图：Ada-RTC / Flow-Stitch（Idea ②）

> **目标会议**：**ICML 2027**（摘要 `2027-01-14` / 全文 `2027-01-22`，OpenReview 拒稿不公开）  
> **数据就绪度**：**95%（双基座 × 4/4 官方 LIBERO 套件多套件汇总 `1,856 eps / 58 JSON` 全部实测落盘）**  
> **数值口径**：严格 FP32、OpenPI / LeRobot 0.6.1 逐位对齐（`max_diff = 0.000000`）、精确因果异步时间线、配对 CRN 显著性检验。

---

## 一、拟定标题与核心贡献定位

- **候选标题**：
  - *When One Backprop Beats Ten: Wall-Clock-Aware Sparse Guidance and Regime Selection for Asynchronous Flow-Matching VLAs*
  - 或 *Breaking the Wall-Clock Cliff: Unified Regime Design for Asynchronous Flow-Matching Vision-Language-Action Control*
- **一句话核心论点（Elevator Pitch）**：
  > 现有异步流匹配控制（NeurIPS'25 `PI-RTC`）在每步 ODE 积分中全量反传 VJP，导致推理壁钟翻倍至 `690–1,010 ms`，在 10 Hz 真实物理周期下触发 **壁钟量化悬崖** 并在双基座 8/8 LIBERO 套件上全线跌破朴素异步硬切（`-25.71 pp, p=1.87×10⁻¹²`）；而经典动作后处理混合（`Temporal Ensemble`）在强多模态 3.3B `π0.5` 上触发 **离流形凸平均坍缩**（暴跌 `-59.17 pp, p=1.51×10⁻¹⁹`）。基于 **渐近雅可比消失定理** 与 **安全重规划余量相变律 ($H-d \ge 4$)**，我们提出仅需首步高噪反传（`+38 ms / +8 MB`）的 **`Sparse-VJP-1`** 与 0-反传 **`Ada-Flow-Blend`** 构成的二维统一部署法则，在 280 组跨基座配对闭环中全面高于 `PI-RTC` 与 `TE` 并将跨块边界抖动削减 **`63.3%–81.4%`**。

---

## 二、论文 8 页正文结构与实证资产映射

| 章节 | 篇幅 | 核心内容 | 对应实测数据 / 资产 |
|---|---:|---|---|
| **§1 Introduction** | 1.2 页 | ① 提出「异步 VLA 的真实物理壁钟陷阱」（固定步延迟评测掩盖算力反噬）；② 揭露高于现象：10-VJP 在壁钟下 8/8 全败 + TE 在多模态 3.3B 上 4/4 雪崩；③ Fig. 1：双基座 2D 统一部署相图（推理开销 vs 模态复杂度）。 | `results/grand_slam_stats.json` |
| **§2 Preliminaries & Exact Causal Wall-Clock Formulation** | 1.0 页 | ① 流匹配动作分块与因果异步时间线精确定义：$d_k = \max(1, \lceil t_{\text{infer}} / \Delta t_{\text{ctrl}} \rceil)$；② 开源审计贡献：披露官方 `LeRobot 0.6.1 modeling_rtc.py:233–234` VJP 计算图断连 Bug，本文全部基线采用修复并冻结参数的真正论文版 **Exact PI-RTC**。 | `probe_smolvla_rtc.py`、`eval_async_rtc*.py` |
| **§3 Theoretical Analysis: Three Failure Regimes & Design Principles** | 1.8 页 | **Proposition 1（渐近雅可比消失）**：$\partial \hat{x}_0 / \partial x_t = I - t J_v(x_t, t) \to I$，末段低噪步 VJP 贡献近零却占 88% 反向图开销；<br>**Proposition 2（壁钟量化悬崖）**：离散步长下 $d_k$ 阶跃放大跟踪滞后，当 $d_k \ge H$ 时产生控制饥饿与边界剧震；<br>**Proposition 3（多模态流形凸平均坍缩）**：当策略分布为多峰混合 $p(a|o)=\sum_m w_m \delta_{a^{(m)}}$ 且模式分离 $\Delta_m$ 大时，动作空间加权均值落入低密度不可行空腔，而首步潜空间高噪 VJP 保持采样位于流形内；<br>**Proposition 4（安全重规划余量相变律）**：分歧门控动态缩窗 `Adaptive-H` 仅在 $H_{\min} - d \ge 4$ 时增益显著，否则因过密重规划拖累 SR。 | Wave 1–5 梯度/耗时分解 + Wave 9 & `π0.5` Wave 5 跨基座对称消融 |
| **§4 Method: Unified Regime Deployment (`Sparse-VJP-1` & `Ada-Flow-Blend`)** | 1.2 页 | 给出完整伪代码（Algorithm 1）：<br>• **Mode B (`Sparse-VJP-1`)**：仅 $t=1.0$ 步开 1 次 VJP + 9 步无梯度积分 + 分歧门控 `Adaptive-H`（余量判据 $H-d \ge 4$）；<br>• **Mode A (`Ada-Flow-Blend`)**：0-VJP 极速路径 + 分歧加权 Cosine Ramp 短窗混合；<br>• 自动化选型规则：标定 1 次单步 VJP 增量 $\Delta t_{\text{vjp}}$ 与模态多峰度 $\mathcal{M}$，零调参自动路由 Mode A / Mode B。 | `eval_async_rtc.py`、`eval_async_rtc_pi05.py` |
| **§5 Main Experiments: Dual-Backbone × 4/4 LIBERO Grand Slam** | 1.8 页 | **Table 1（统一多套件汇总主表 `n=280 paired CRN`）**：Ours `76.43%` vs Vanilla `73.21%` vs TE `51.79% (p=8.22×10⁻¹³)` vs Exact PI-RTC `50.71% (p=1.87×10⁻¹²)`；<br>**Table 2（`π0.5 3.3B` 4/4 全表 `n=120`）**：`Sparse-VJP-1` `85.83%`（`Spatial 93.3% / Long 83.3%` 双超 Vanilla `+10 pp`）、`BndJerk 0.067 (-81.4%)`、仅 `+38 ms / +8.1 MB`；<br>**Table 3（`SmolVLA 0.45B` 4/4 全表 `n=160`）**：`Ada-Flow-Blend` `69.38%` 4/4 全胜 PI-RTC (`+10.0 pp, p=0.0293*, 2.70× 快, BndJerk -63.3%`)；<br>**Table 4（重尾突发 Burst & 极端延迟体制）**：`Sparse-VJP-1` `66.67%` 胜 PI-RTC `63.33%` 且快 `2.38×`。 | 58 份 JSON 全量归档 + `grand_slam_stats.json` |
| **§6 Deep Ablations & Diagnostics** | 0.8 页 | ① **跨基座双向对称消融（Table 5）**：`π0.5` 关 `Adaptive-H` 暴跌 `-10.0 pp`（`Goal -16.67 pp, 0/5`）且 BndJerk `+25%`，`SmolVLA` 反向 `+13.33 pp`；<br>② **1/2/10-VJP 梯度步数消融**：1 步达峰、2 步冗余掉点、10 步撞悬崖；<br>③ **双阻尼过约束与 RoPE 非等变消融**：`Sparse-VJP + Ada-Blend` 双重阻尼掉点、`rho: 0.55→0.0` 回血 `+13.3 pp`。 | `pi05_*fixh*`、`w9_*`、`w2/w4/w5_*` |
| **§7 Related Work & Conclusion** | 0.2 页 | 与 ACT TE、BID、PI-RTC、Real-Time Chunking 等精确划界；诚实披露单机壁钟/双基座边界与未来硬件实机部署展望。 | — |

---

## 三、审稿人潜在质疑与预先防线（Rebuttal-Proof Checklist）

1. **Q1：为什么只在 10 Hz (`ctrl_dt = 100 ms`) 测真实壁钟？更高频控制（20 Hz / 50 ms）会怎样？**
   - **增补计划（~1.5 卡时）**：在 `π0.5` 与 `SmolVLA` 上补 1 组 `20 Hz (ctrl_dt = 50 ms)` 真实壁钟消融（预计 `PI-RTC` 彻底归零、`Vanilla` 大幅掉点，进一步放大 `Sparse-VJP-1` / `Ada-Flow-Blend` 优势）。
2. **Q2：单个 `seed=7` 是否存在随机种子偶然性？**
   - **增补计划（~2.0 卡时）**：在 `π0.5 LIBERO-Spatial` 与 `SmolVLA LIBERO-Spatial` 补跑 `seed=42, 123`，报告 3-seed `mean ± std`。
3. **Q3：为什么不把 `PI-RTC` 改成 BF16 或 TensorRT 加速来避免壁钟崩塌？**
   - **硬核回应**：所有方法在完全相同的 FP32 计算栈与同一 GPU 硬件上公平对比（遵循数值一致性）；且即使等比例加速 2×，`Exact PI-RTC` 与 `Sparse-VJP-1` 之间固有的 **`2.3×–2.7×` 计算复杂度倍率**在任何控制频率下均不变，在更高速控制（20–30 Hz）或边缘端（Jetson Orin）依然首先击穿 `Exact PI-RTC`。
4. **Q4：为何 `Sparse-VJP-1` 在 `π0.5 Object (83.3%)` 略低于 `Vanilla (96.7%)`，整体合并才持平 `85.83%`？**
   - **硬核回应**：① 跨块平滑控制本质是「跟踪连续性 vs 纯零滞后响应」的帕累托权衡；`Vanilla Async` 虽无 `+38 ms` 额外延迟，但其跨块边界抖动高达 **`0.298`（4.45× 于 Ours）**、且在最难长程 `LIBERO-10` 与空间敏感 `Spatial` 上显著落后 Ours **`-10.0 pp`**；② `Sparse-VJP-1` 是唯一在保持 **`85.83%`** 顶峰成功率的同时将机械臂边界冲击削减 **`-77.5%`**、夹爪抖动减少的流形内异步方案（而同类平滑方案 `TE` 跌至 `26.7%`、`PI-RTC` 跌至 `39.2%`）。
5. **Q5：你们在 `π0.5` 上 `Fixed-H=10` 耗时 `315 ms` 比 `Adaptive-H` `296 ms` 多 `19 ms`，是不是仅因为延迟差导致 `Goal` 暴跌 `-16.67 pp`？**
   - **铁证回应**：`π0.5 Spatial` 的 `Sparse-VJP-1 (Adaptive-H)` 实测推理时间恰为 **`312.2 ms (d_real = 3.98)`**（与 `Fixed-H=10` 的 `314–316 ms, d_real = 3.92–3.98` 完全同档），却斩获全场最高 **`93.33% (28/30)`**，直接排除了 `d=3.98` 单因素假说。

---

## 四、剩余算力需求（正式投稿 100% 封箱）

| 增补项 | 规模 | 预计耗时 (5090) | 4090 折算 | 优先级 |
|---|---|---:|---:|---|
| `π0.5` + `SmolVLA` **20 Hz 高频壁钟对照**（Spatial 4 路 × 30 eps × 2 基座） | 240 eps | ~1.2 h | ~¥1.7 | ⭐⭐⭐ 高（堵死频率质疑） |
| **Multi-Seed 稳定性**（`seed=42, 123` × Spatial 3 路 × 2 基座） | 360 eps | ~1.8 h | ~¥2.5 | ⭐⭐⭐ 高（堵死单种子质疑） |
| 高清轨迹动力学曲线图（边界跳变时序图 + 2D 部署相图） | 纯 CPU | 0.1 h | ¥0 | ⭐⭐⭐ 高（正文 Fig.1–4） |
| **合计增补** | **600 eps** | **~3.0 h** | **~¥4.2** | **总实耗仍仅 ~10 卡时 / ~¥14（仅为原预算 ¥65–130 的 1/6！）** |
