# 2026 具身前沿反直觉三线研究总纲（`CEI-RUA` / `KMS-GL` / `CI-KL`）

> ## ⛔ 全线实测证伪结题总览（2026-12-12 SAC 盲核归档）
> 以下正文为 `2026-12-10` 历史立项预测与预注册方案存档；**全部三条探索链已在 `l40s-1` 完成严格 FP32、配对 CRN、零特权闭环实测排雷并全部诚实证伪止损**，请勿按旧立项预期引用或续投算力：
> - **`FRONTIER-01`（`RUA-04 / CEI-RUA`, `P74`）→ ⛔ 止损（`FALS-15`，触犯 `VETO1_TRIVIAL_BEATEN` & `VETO4`）**：`Qwen3-4B` FP32 × 真实 3D MuJoCo 滑移 216 局 CRN 实测 `cei_ours 22.22%` vs `full_history 19.44%`（`+2.78 pp < +12 pp`），且显著劣于无历史平凡基线 `stateless 36.11%`。终局见 `experiments/rua04_cei_dangling/results/summary_falsified.md`。
> - **`FRONTIER-02`（`GEO-01 / KMS-GL`, `P80`）→ ⛔ 止损（`FALS-18`，触犯 `VETO1_TRIVIAL_BEATEN` & `VETO5_PROXY_DECOUPLED`）**：公开 7-DoF LIBERO 4 套件 × 6 跨架构深度模型实测静态绝对误差 `289.26–504.75 mm` 远压倒时间漂移，室内阴影开关反事实差 `< 0.02–0.03 mm` 直接证伪阴影假说，回填 $I_0$ 退化为 $f(I_0)$ 败给 0 ms 缓存 $z(0)$ 平凡基线，零特权 7-DoF 闭环抓取 `5.56% vs 16.67% (p=0.50)` / `0.0% vs 0.0% (p=1.00)` 无显著增益。终局见 `experiments/geo01_kms_gl/results/summary_stage3_falsified.md`。
> - **`FRONTIER-03`（`VLARL-01 / CI-KL`, `P81`）→ ⛔ 止损（`FALS-19`，触犯 `VETO2_STRONG_BACKBONE_IMMUNE`）**：全量 130 任务官方配对权重 `RLinf-Pi05-LIBERO-130-fullshot-SFT` vs `RLinf-Pi05-PPO-LIBERO-130` 严格 FP32 配对 CRN 实测，标准 LIBERO 锚定 `90.0% → 95.0% (+5.0 pp)`，官方全 35 题 `LIBERO-CF (n=60)` 反事实遵循率反而上升 `F.Succ 43.33% → 50.00% (+6.67 pp, exact McNemar p=0.289)`、`B.Succ 30.00% → 31.67% (+1.67 pp, p=1.000)`、语言灵敏度 `+16.96%`，未出现奖励诱导语义剥离。终局见 `experiments/vlarl01_cikl_semantic/results/summary_p81_falsified.md`。

---

> **历史立项日期**：2026-12-10（归档保留，仅作对照）  
> **执行对话**：`ce9e3987-1684-45fd-aa01-a1ac31b8697b`（协同总控：`55bbb9d7-f12d-4458-a209-58e7e912deb6`）  
> **硬件与数值铁律**：严格 **FP32**、配对 CRN、零特权观测；**绝不触碰 4090/5090**，全部 GPU 实验严格通过 `l40s-1:/workspace/auto_queue` 串行队列执行。

---

## 一、三线全景与算力排班表

| 队列位 | 实验编号 | 课题名称 | 核心反直觉命题 | 本地落盘路径 | 远端路径 (`l40s-1`) | 显存估计 / Colab L4 适配 |
|---|---|---|---|---|---|---|
| **P59** | **`VLARL-01`** *(链条三)* | **CI-KL**：VLA 在线 RL 后训练的奖励诱导语义剥离与跨指令互信息锚定 | 稀疏奖励在线 RL + 传统对角 KL 在低 $H(L\mid O)$ 环境中存在零代价语言剥离盲区，标称成功率上升但反事实语言遵循率反跌 ≥15–20% | `experiments/vlarl01_cikl_semantic/` | `/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic` | ~16–28 GB（7B OpenVLA-OFT FP32 走 L40S；轻量对照可上 L4） |
| **P60** | **`GEO-01`** *(链条二)* | **KMS-GL**：前馈 3D 基础模型的自诱导目标漂移 $J_{\text{self}}$ 与闭环增益逆转 | 机械臂进入近景触发前馈 3D/深度模型的全局仿射耦合雅可比 $J_{\text{self}}=\partial\hat{p}_{\text{obj}}/\partial x_{\text{ee}}$，在 $\lambda_{\max}\ge 1$ 时翻转闭环稳定性；8 行 FK 掩码静景回填 + 2 参数仿射锁清零漂移 | `experiments/geo01_kms_gl/` | `/root/gpufree-data/contrarian_2026/geo01_kms_gl` | **≤4 GB（纯单文件自包含，100% 适配 Colab L4 双卡并行！）** |
| **P61** | **`RUA-04`** *(链条一)* | **CEI-RUA**：Robot-Use Agents 的物理悬垂指针与接触纪元失效锁 | 物理接触隐式改写物体位姿后，完整历史中的旧坐标成为“物理悬垂指针（Use-After-Free）”，通过自回归复制头系统性拉低重试恢复率；仅吊销过期坐标而保留因果文本可双杀 Full-History 与 Stateless | `experiments/rua04_cei_dangling/` | `/root/gpufree-data/contrarian_2026/rua04_cei_dangling` | **~17 GB（`Qwen3-4B` FP32，纯单文件自包含，L40S / Colab L4 均适配）** |

---

## 二、各线 1 小时最小可证伪 Pilot 假说与硬止损线

### 1. `VLARL-01`（`P59` · 链条三）
- **锚定文献**：`SimpleVLA-RL (arXiv:2509.09674)`、`RL4VLA (arXiv:2505.19789)`、`RIPT-VLA (arXiv:2505.17016)`、`LIBERO-PRO (arXiv:2510.03827)`、`LIBERO-CF (arXiv:2602.17659)`、`Stable Language Guidance (arXiv:2601.04052)`。
- **Pilot 设计**：复用 `l40s-1` 已有 `LIBERO` / `VLA-CF` 环境与 `SimpleVLA-RL` 开源 SFT vs RL 权重（严格 FP32），同步评测标准 LIBERO 成功率、反事实换目标指令遵循率与同一观测帧换指令的动作散度 $\hat{I}(A;L\mid O)$。
- **Go / No-Go 止损线**：
  - **H1**：公开 RL 权重标准成功率高于 SFT，但反事实指令遵循率低于 SFT **≥10–15 pp** 或跨指令动作散度缩水 **≥35%**；
  - **硬止损**：若标准 RL 在反事实换目标指令上全面显著优于 SFT 且跨指令散度未缩水，立即止损。

### 2. `GEO-01`（`P60` · 链条二）
- **锚定文献**：`VGGT (arXiv:2503.11651)`、`Depth Anything 3 (arXiv:2511.10647)`、`VGGT-DP (arXiv:2509.18778)`、`VGM-VS (arXiv:2609.28312)`、`Homeward (arXiv:2611.24455)`。
- **Pilot 设计**：真实 3D MuJoCo（`MUJOCO_GL=egl`）桌面纹理场景 + 机械臂逼近静止目标物，加载官方开源 `Depth-Anything-V2-Small/Base`（及可选 `Depth-Anything-3` / `VGGT`）严格 FP32：
  - Part 1（开环漂移审计）：量测静止物体预测深度/坐标随机械臂逼近的漂移量与 $J_{\text{self}}$；
  - Part 2（闭环 PBVS 精密抓取）：3 档容差（`24 / 14 / 8 mm`）× 3 Seeds × CRN，对比 `raw_depth` / `output_bg_align` / `input_inpaint_only` / `kms_gl_ours` / `kms_gl_noisy_mask`。
- **Go / No-Go 止损线**：
  - **H1**：静止物体接触前自诱导深度/3D 漂移 **≥12 mm** 或等效 $|J_{\text{self}}| \ge 0.25$，且 `kms_gl_ours` 降漂 **≥65%**；
  - **H2**：3 档闭环抓取中精密档（`8–14 mm`）`kms_gl_ours` 胜 `raw_depth` **≥+15 pp**；
  - **硬止损**：若真实 3D 渲染序列上静止物体漂移 < 4 mm，立即止损。

### 3. `RUA-04`（`P61` · 链条一）
- **锚定文献**：`OpenRUA (arXiv:2610.02459)`、`uni-robot-agent (arXiv:2611.01560)`、`JustRUA (arXiv:2611.16009)`、`Fast-RUA (arXiv:2612.06021)`、`FlashRUA (arXiv:2612.13580)`、`RoboDojo (arXiv:2607.04434)`。
- **Pilot 设计**：真实 3D MuJoCo 刚体可滑动抓取环境（3 档滑动摩擦 $\mu \in \{0.18, 0.30, 0.45\}$ × 3 Seeds × 配对 CRN）+ 真预训练 `Qwen3-4B`（严格 FP32 多轮对话历史），存在跨纪元不变的视觉系统偏置（需因果记忆）+ 首次接触侧碰导致的物体真实刚体滑移（使旧坐标失效）。对比 6 组方法：`full_history`、`stateless`、`sliding_w2`、`cei_ours`、`cei_no_causal`、`oracle_epoch`。
- **Go / No-Go 止损线**：
  - **H1**：`cei_ours` 接触滑移后重试成功率（PCRR）及总 SR 同时胜过 `full_history` 与 `stateless` **≥+15 pp**，且 `full_history` 呈现明显幽灵坐标重访现象；
  - **H2**：`cei_ours` 显著胜过 `cei_no_causal`（证明因果语义记忆不可缺、非单纯删历史伪影）；
  - **硬止损**：若 `full_history` 与 `cei_ours` 差距 < 8 pp，立即止损。

---

## 三、前沿反直觉调研 v2.0 立项前置六道过滤铁律（Veto 1–6）

基于 Wave 1 三线（`FALS-15 / 18 / 19`）与全仓 35 题排雷经验，所有 Wave 2+ 新候选上卡前必须逐条通过以下六道一票否决铁律：

1. **Veto 1（反平凡基线碾压）**：严禁 ≤10 行解析几何、0 ms 缓存初始帧 $z(0)$、固定视角、无历史 `stateless` 或标准 EKF 即可轻松打平或反杀的方法。
2. **Veto 2（强基座免疫排查）**：首轮排雷必含 3.3B $\pi_{0.5}$ 等当前强 VLA/VLM 基座；若强基座原生已 >90% 免疫或方向相反，立即止损不兜售弱基座假象。
3. **Veto 3（零特权公开真 3D 基准）**：100% 零特权直挂公开 3D 基准（LIBERO / LIBERO-CF / RoboMimic / ManiSkill3 / RoboDojo），严禁自建白板玩具或使用特权分割/真值位姿。
4. **Veto 4（硬统计功效与净增益门禁）**：相对不折腾的公平 `Vanilla` 基线，闭环净增益必须 ≥+7 pp（exact McNemar `p < 0.05`）或 ≥1.5× 无损加速；先跑 ≤60 分钟现象排雷，不成立立刻换题。
5. **Veto 5（严禁开环代理替代闭环）**：任何开环几何误差、特征漂移、动作散度或注意力熵代理指标均**严禁**作为 GO 判据；唯一裁决指标必须是真实物理闭环任务成功率与实测墙钟延迟/吞吐。
6. **Veto 6（严禁跨学科黑话强搬硬套）**：借用控制论、信息论或系统视角必须落回可证伪的物理动力学或推理计算瓶颈；缺乏真实机制耦合的纯术语包装一票否决。
7. **Veto 7（v3.0 算力归一化帕累托否决 & 封禁 `P4` 启发式推理期补丁）**：
   - 彻底封禁无精确代数不变量的 `P4` 启发式推理期补丁（全仓实测 `0/11 = 0%`），后续仅聚焦 **`P1`（精确代数分解 / 极小子空间同构）** 或 **`P3`（0-GPU 官方权重/源码法医发现）**；
   - 凡需 $k\times$（如 $2\times$）推理开销的方案，Gate A 必须同时击败 $\le 1\times$ 钢人基线与 $0.5\times$ 极简子集变体（如首尾 2 帧 `EndpointOdd`），强制 `Step-0 30s Preflight`，严禁将代数恒等式包装为实证胜利。
   - **基准红线（2026-12-13 用户硬指令）**：全面禁止后续所有新任务再使用 `RoboDojo`（已验证历史结果保留不动），一律改用其他公认强基准（`MetaWorld` / `ManiSkill3` / `CALVIN` / `RoboTwin` / `SimplerEnv` / `LIBERO` / `ManiRewardBench` 等）。
