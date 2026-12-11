# 2026 具身前沿反直觉三线研究总纲（`CEI-RUA` / `KMS-GL` / `CI-KL`）

> **立项日期**：2026-12-10  
> **执行对话**：`ce9e3987-1684-45fd-aa01-a1ac31b8697b`（协同总控：`55bbb9d7-f12d-4458-a209-58e7e912deb6`）  
> **统一冲刺目标**：ICML 2027（及 CVPR/NeurIPS/CoRL 备选）  
> **硬件与数值铁律**：严格 **FP32**、配对 CRN、零特权观测、3 档连续难度防单点悬崖审计；**绝不触碰 4090/5090**，全部 GPU 实验严格通过 `l40s-1:/workspace/auto_queue` 串行队列（Priority `P59–P61`）或由总控分流至 Colab Pro+ L4。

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
