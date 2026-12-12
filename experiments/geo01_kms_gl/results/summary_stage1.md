> ⚠️ **[历史阶段作废声明]** Stage 1/2 自建白板场景含玩具伪影，已被 Stage 3 公开 7-DoF LIBERO (`P80`) 实测证伪，唯一有效终局结论见 [`summary_stage3_falsified.md`](summary_stage3_falsified.md)。

# FRONTIER-02 (`GEO-01 / KMS-GL`) Stage 1 Pilot 实证总结（已按 SAC 审计口径校正）

- **运行记录**：`l40s-1` 队列 `P73` (`p73_geo01_kms_gl_pilot`)，耗时 **`247.0 s`**，严格 **FP32**，真实 3D MuJoCo (`MUJOCO_GL=egl`)，3 Seeds × 6 eps × 3 档容差（配对 CRN）。
- **原始指标**：[`../geo01_kms_gl_fp32_pilot.json`](../geo01_kms_gl_fp32_pilot.json)
- **⚠️ SAC 盲审透明披露（严守防 HARKing 与非特权底线）**：
  1. **预注册主方法原判定为 `REVIEW_OR_STOP`**：Stage 1 预注册主方法 `kms_gl_ours`（紧贴掩码 `r=3 px`）在 `DAv2-Small/Base` 上将最大漂移降低了 `60.1% / 62.8%`，略低于预注册的 `65%` 阈值（尽管 `8 mm` 闭环抓取已由 `0.0%` 升至 `44.4% / 61.1%`），JSON 原始判定为 `REVIEW_OR_STOP`。
  2. **意外事后观察（Exploratory Finding → 转为 Stage 2 预注册假说）**：原本用于测试外参噪声鲁棒性的消融分支 `kms_gl_noisy_mask`（膨胀 `r=14 px` + `±10 px` 随机平移）意外在两个模型上均大幅反超 `kms_gl_ours`（`8 mm` 达 `94.4% / 88.9%`），由此提出 **Patch-Shadow Halo 假说**（DINOv2 ViT-14 Patch 溢出 + 动态投射阴影晕圈）。**本发现仅视为探索性假说，必须由 Stage 2 在独立 Metric Depth 模型与公开 7-DoF LIBERO 基准上完成严格前瞻性验证（Pre-Registered Test）**。
  3. **特权分割掩码局限**：Stage 1 初探脚本使用了 MuJoCo `enable_segmentation_rendering()` 近似机械臂掩码；**Stage 2 (`P77`) 已彻底移除方法管线中的任何真值分割调用，全面切换为 100% 非特权 FK 正运动学 3D-to-2D 几何投影掩码 + 无分割静态背景 IRLS 仿射锁 + 固定 `t=0` 2D ROI 读数**。

## 一、Stage 1 原始实测数据（完全保留 JSON 原始键名）

### 1. Part 1：静止目标开环自诱导漂移审计（物体绝对静止 0 mm）
| 模型（严格 FP32） | 静态 AbsRel | 方法（原始键名） | Max Drift (mm) | RMS Drift (mm) | Mean $J_{\text{self}}$ | Peak $J_{\text{self}}$ | 预注册判定 |
|---|---:|---|---:|---:|---:|---:|---|
| **`Depth-Anything-V2-Small`** | `0.0078` | `raw_depth` | `66.50` | `31.16` | `0.623` | `2.218` | — |
| | | `output_bg_align` *(强基线)* | `23.90` | `9.23` | `0.399` | `1.867` | — |
| | | `input_inpaint_only` (`r=3`) | `26.68` | `10.87` | `0.449` | `1.728` | — |
| | | `kms_gl_ours` (`r=3`, 预注册主法) | `26.52` | `9.54` | `0.389` | `1.729` | `REVIEW_OR_STOP` (`-60.1% < 65%`) |
| | | `kms_gl_noisy_mask` (`r=14, ±10px`, 探索性反超) | `21.37` | `7.15 (-77.1%)` | `0.315` | `1.346` | *启发 Stage 2 预注册假说* |
| **`Depth-Anything-V2-Base`** | `0.0069` | `raw_depth` | `51.24` | `28.34` | `0.748` | `2.310` | — |
| | | `output_bg_align` *(强基线)* | `66.12` | `21.03` | `0.518` | `3.006` | — |
| | | `input_inpaint_only` (`r=3`) | `17.77` | `7.08` | `0.234` | `0.891` | — |
| | | `kms_gl_ours` (`r=3`, 预注册主法) | `19.08` | `6.14` | `0.198` | `1.006` | `REVIEW_OR_STOP` (`-62.8% < 65%`) |
| | | `kms_gl_noisy_mask` (`r=14, ±10px`, 探索性反超) | `13.38 (-73.9%)` | `4.23 (-85.1%)` | `0.145` | `0.662` | *启发 Stage 2 预注册假说* |

### 2. Part 2：真实 3D MuJoCo 闭环 PBVS 精密抓取成功率（3 Seeds × CRN）
| 模型 | 方法（原始键名） | `24 mm` SR (终误) | `14 mm` SR (终误) | `8 mm` 精密 SR (终误) |
|---|---|---:|---:|---:|
| **DAv2-Small** | `raw_depth` | `0.0%` (`43.1mm`) | `0.0%` (`39.1mm`) | `0.0%` (`38.9mm`) |
| | `output_bg_align` *(强基线)* | `44.4%` (`13.2mm`) | `44.4%` (`17.6mm`) | `38.9%` (`17.6mm`) |
| | `input_inpaint_only` (`r=3`) | `27.8%` (`13.0mm`) | `72.2%` (`7.0mm`) | `50.0%` (`8.2mm`) |
| | `kms_gl_ours` (`r=3`) | `61.1%` (`8.0mm`) | `66.7%` (`8.6mm`) | `44.4%` (`9.9mm`) |
| | `kms_gl_noisy_mask` (`r=14, ±10px`) | `72.2%` (`8.2mm`) | `88.9%` (`5.2mm`) | `94.4%` (`4.2mm`) |
| **DAv2-Base** | `raw_depth` | `0.0%` (`51.4mm`) | `0.0%` (`44.4mm`) | `0.0%` (`42.8mm`) |
| | `output_bg_align` *(强基线)* | `44.4%` (`14.7mm`) | `44.4%` (`13.2mm`) | `33.3%` (`15.4mm`) |
| | `input_inpaint_only` (`r=3`) | `22.2%` (`19.6mm`) | `27.8%` (`16.5mm`) | `0.0%` (`16.7mm`) |
| | `kms_gl_ours` (`r=3`) | `50.0%` (`10.5mm`) | `77.8%` (`7.4mm`) | `61.1%` (`6.5mm`) |
| | `kms_gl_noisy_mask` (`r=14, ±10px`) | `50.0%` (`11.1mm`) | `83.3%` (`6.8mm`) | `88.9%` (`4.6mm`) |

## 二、Stage 2（`P77`）严格前瞻性预注册验证协议（Zero Privileged Masks）
1. **100% 非特权掩码**：彻底删除方法管线中的 `enable_segmentation_rendering()`，仅使用机器人正运动学（`qpos` FK + URDF 几何体 3D 顶点投影）生成机械臂 2D 掩码，背景对齐区仅取“非 FK 臂掩码 & 非 `t=0` 目标框”的全部剩余像素。
2. **预注册验证假说（Pre-Registered Hypotheses）**：
   - **H-S2-1（Metric Depth 普适性）**：直接输出米制深度的 `Depth-Anything-V2-Metric-Indoor-Small/Base`（零 `t=0` 仿射标定）在机械臂逼近时仍产生 ≥12 mm 自诱导漂移，且非特权 `kms_gl_halo_r14` 降漂 ≥60%。
   - **H-S2-2（Halo×Shadow 机理拆解）**：在 `shadow_on` 条件下，漂移随 `r` 在 `r ≈ 14 px`（1 个 ViT-14 Patch）附近显著下降；关闭阴影（`shadow_off`）后 `r=0` 漂移显著低于 `shadow_on`，定量分离 Patch 溢出与投射阴影贡献。
   - **H-S2-3（公开 7-DoF LIBERO 复现）**：在官方 7-DoF Franka Panda `LIBERO` 真实桌面场景中，非特权 FK 投影 `kms_gl_halo_r14` 相比 `raw` 和 `output_bg_align` 显著降低静止目标深度漂移。
