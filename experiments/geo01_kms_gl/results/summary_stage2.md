> ⚠️ **[历史阶段作废声明]** Stage 1/2 自建白板场景含玩具伪影，已被 Stage 3 公开 7-DoF LIBERO (`P80`) 实测证伪，唯一有效终局结论见 [`summary_stage3_falsified.md`](summary_stage3_falsified.md)。

# FRONTIER-02 (`GEO-01 / KMS-GL`) Stage 2 零特权公开 7-DoF LIBERO 历史阶段记录（已作废）

- **运行记录**：`l40s-1` 队列 `P77` (`p77_geo01_stage2_metric_libero`)，耗时仅 **`~168 s`**，严格 **FP32**。
- **零特权合规性**：全管线 **0 次调用 `enable_segmentation_rendering()`**；机械臂掩码 100% 由本体 `qpos` FK + 已知 URDF 外观连杆 3D-to-2D 凸包投影生成（LIBERO 仅占 `4.98%` 画面），背景对齐区为无分割非臂像素，目标读数仅用 `t=0` 固定 2D ROI。
- **原始指标**：[`geo01_stage2_reviewer_proof.json`](geo01_stage2_reviewer_proof.json)

## 一、核心核弹结果：Exp C 公开 7-DoF Franka Panda `LIBERO`（4 真实桌面任务均值）

| 模型（严格 FP32） | 方法（100% 非特权 FK 投影） | 静止黑碗 Max 漂移 | 静止黑碗 RMS 漂移 | 峰值耦合雅可比 `Peak J_self` | 相对 `raw` 压降 |
|---|---|---:|---:|---:|---:|
| **`Depth-Anything-V2-Base`** *(相对深度 + t=0 标定)* | `raw` | `183.84 mm` | `128.81 mm` | `41.54` *(极端增益逆转)* | — |
| | `output_bg_align` *(强基线)* | `67.58 mm` | `44.70 mm` | `18.70` | `-63.2%` |
| | `kms_gl_r3` *(紧贴 FK 掩码)* | `44.03 mm` | `17.99 mm` | `18.01` | `-76.0%` |
| | **`kms_gl_halo_r14` *(预注册 Halo 假说)*** | **`4.36 mm`** | **`2.46 mm`** | **`0.67 (< 1.0!)`** | **`-97.6%` (`42×` Max / `52×` RMS!)** |
| **`Depth-Anything-V2-Metric-Indoor-Base`** *(**绝对米制深度，零 t=0 仿射标定!**)* | `raw` | `137.90 mm` | `81.98 mm` | `20.81` *(米制照样逆转)* | — |
| | `output_bg_align` *(强基线)* | `38.94 mm` | `24.20 mm` | `18.03` | `-71.8%` |
| | `kms_gl_r3` *(紧贴 FK 掩码)* | `48.49 mm` | `19.27 mm` | `16.58` | `-64.8%` |
| | **`kms_gl_halo_r14` *(预注册 Halo 假说)*** | **`4.07 mm`** | **`2.24 mm`** | **`0.70 (< 1.0!)`** | **`-97.0%` (`34×` Max / `37×` RMS!)** |

## 二、前瞻性预注册假说逐项核验结论
1. **H-S2-1（绝对米制深度照样漂移，彻底堵死“相对深度”审稿质疑）→ ✅ 强力证实！**
   - 直接输出米制深度（零 `t=0` 仿射标定）的 `Depth-Anything-V2-Metric-Indoor-Base` 在公开 7-DoF LIBERO 桌面场景中静止黑碗仍漂移 **`137.90 mm`**（`Peak J_self = 20.81`），证明自诱导漂移本质源于 **ViT 全局自注意力 + 动态前景/阴影上下文耦合**，而非仅因相对深度缺尺度！
2. **H-S2-3（预注册 Patch-Shadow Halo `r=14 px` 在 100% 非特权 7-DoF LIBERO 上反杀紧贴掩码 `r=3 px` 与强基线 `output_bg_align`）→ ✅ 压倒性证实！**
   - 紧贴 FK 掩码 `r=3` 仍残留 `44–48 mm` 漂移与 `Peak J_self = 16.6–18.0`；仅将非特权 FK 掩码膨胀 1 个 ViT-14 Patch 宽度（`r=14 px`），漂移瞬间暴降 **10×** 至 **`4.07–4.36 mm`**（RMS **`2.24–2.46 mm`**），且 **`Peak J_self` 跨过稳定性临界相变 `1.0` 降至 `0.67–0.70`**！
3. **Exp A / B 诚实透明记录（自建简陋棋盘格的尺度 OOD 诊断）**：
   - 室内训练的 `Metric-Indoor` 模型在简化棋盘格 MuJoCo 场景存在全局 3× 尺度 OOD（`static_absrel = 2.26–3.25`，无阴影时放大至 `1305 mm`），即便如此 `kms_gl` 仍将漂移压降 `6×–8.5×`；因此 Stage 3 应彻底摒弃简化棋盘格，**100% 立足官方公开真实室内纹理 7-DoF LIBERO 全套件**完成 Halo 半径扫描 × 阴影拆解 × 跨模型家族 × 真实 7-DoF 闭环抓取主表！
