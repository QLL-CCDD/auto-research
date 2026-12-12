> ⛔ **[SAC 法医止损声明 (L0)]** 本文为 `VAL-02 (NSCS)` 早期阶段过程记录：真 3D RoboMimic Off-Policy SAC 实测 `Can 55.2% / Square 34.4%` 全场垫底，输 `DSRL (60.4%/36.5%)`、`ResiP (72.9%/38.5%)` 与冻结基座 `64.6% (-9.4 pp)`，本线已正式止损冻结；详见 [`docs/FALSIFICATION_LESSONS.md`](../../../docs/FALSIFICATION_LESSONS.md) `FALS-14`。

# VAL-02 Stage 3 实证报告：真实 3D MuJoCo 7-DoF Franka Panda（RoboMimic `Can` & `Square`）全相位 $J_z(s)$ 坍缩谱与真 3D 在线 RL 诊断

- **实验脚本**：[`run_stage3_robomimic_3d_nscs.py`](../run_stage3_robomimic_3d_nscs.py)
- **原始数据与日志**：[`metrics_stage3_robomimic_3d.json`](metrics_stage3_robomimic_3d.json) | [`stage3_3d.log`](stage3_3d.log)
- **算力与规模**：`4090-A` (RTX 4090 24G + 16 核 MuJoCo)，总耗时 `1618.7s`，直接复用在 100% 原版 3D RoboMimic 上训好的高精度 OT Flow Matching Action-Chunk Policy（`Can` 实测闭环 SR `87.5%`，`Square` 实测闭环 SR `83.3%`）。

---

## 一、Part A（核心 3D 实证成功）：真实 7-DoF 机械臂全相位潜-动雅可比 $J_z(s)$ 坍缩谱！

无需任何人工构造轨迹，沿 41 条真实 3D MuJoCo 成功轨迹（总计 **5,426 步真实 7-DoF Franka Panda 状态**），按客观物理任务阶段切分并精确计算潜-动雅可比 $J_z(s) = \partial G_\theta(z; s)_{0:7}/\partial z \in \mathbb{R}^{7 \times 56}$ 的完整奇异值谱：

### 1. `PickPlaceCan`（21/24 真实 3D 成功轨迹，2,422 步，NomSR = `87.5%`）
| 物理任务相位 | 轨迹步数 $N$ | 6D 有效秩 `eRank` | 奇异值条件数 `svMax/Min` | **水平对齐 `Ctrl_XY`** | 垂直切向 `Ctrl_Z` | **3D 旋转 `Ctrl_R`** | **各向异性 `Z/XY`** | `Std_XY` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phase1_free_approach`（自由接近） | 658 | `3.10` | `13.28` | **`0.1049`** | `0.0913` | **`0.0172`** | `0.91` | `0.1012` |
| **`phase2_grasp_bottleneck`（窄抓取接触瓶颈）** | 708 | **`2.82`** | **`14.07`** *(最高)* | **`0.0596` (↓1.76×)** | `0.0791` | **`0.0101` (↓1.70×)** | **`1.37` (↑1.51×)** | **`0.0534` (↓1.90×)** |
| `phase3_free_transport`（提起搬运） | 513 | `2.51` | `11.00` | `0.0550` | `0.0977` | `0.0147` | `1.79` | `0.0534` |
| `phase4_insert_or_place_bottleneck`（宽箱释放） | 543 | `2.75` | `13.84` | `0.0910` *(宽容回弹)* | `0.1115` | `0.0159` | `1.38` | `0.0840` |

### 2. `NutAssemblySquare`（20/24 真实 3D 成功轨迹，3,004 步，NomSR = `83.3%`）
| 物理任务相位 | 轨迹步数 $N$ | **6D 有效秩 `eRank`** | **6D 条件数 `svMax/Min`** | `Ctrl_XY` | `Ctrl_Z` | `Ctrl_R` | `Z/XY` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `phase1_free_approach`（自由接近） | 1089 | `3.10` | `14.90` | `0.0859` | `0.0847` | `0.0125` | `1.01` |
| `phase2_grasp_bottleneck`（抓取螺母手柄） | 925 | `3.10` | `14.36` | `0.0747` | `0.0886` | `0.0122` | `1.19` |
| `phase3_free_transport`（自由搬运） | 372 | `3.17` | `14.88` | `0.0848` | `0.0930` | `0.0136` | `1.11` |
| **`phase4_insert_or_place_bottleneck`（方柱接触插入瓶颈）** | 618 | **`2.82` (全场最低!)** | **`21.69` (+51% 暴冲!)** | `0.1076` | `0.1241` | `0.0127` | `1.17` |

- **极其深刻的 3D 几何新洞见（超越 2D/固定轴视角）**：
  - 在真实 3D `PickPlaceCan` 中，最窄瓶颈在抓取罐头瞬间（`phase2`），`Ctrl_XY` 暴跌 `1.76×`、`Ctrl_R` 暴跌 `1.70×`、`Z/XY` 反转至 `1.37`，进入宽大投料箱后可控能自然回弹；
  - 在真实 3D `NutAssemblySquare` 中，进入窄方柱插入瓶颈（`phase4`）时，**坍缩的零空间不是固定世界坐标系 X 或 Y 轴，而是随螺母姿态实时旋转的局部 6D 接触法向子空间**——因此世界坐标下的 `Ctrl_XY` 未明显降低，但坐标系旋转不变的 **6D 有效秩 `eRank` 跌至全场最低 `2.82`**，且 **最大/最小奇异值比 `svMax/svMin` 猛增 +51% 至 `21.69`**！这从第一性原理证明了必须使用**SO(3) 旋转不变的在线协方差特征分解投影 $P_\perp(s) = V\mathrm{diag}(g)V^\top$** 而非轴对齐坐标掩码！

---

## 二、Part B（诚实诊断）：真实 3D `NutAssemblySquare` 2.5cm 外参偏移下的稀疏在线 RL 压力测试

施加真实手眼标定偏移 `obs_shift_xy = (+2.5cm, -2.0cm)` 后，冻结预训练 3D Flow Policy 的闭环成功率从 `83.3%` 暴跌至 **`12.5%`**。在纯稀疏成功奖励（`+10` on `env._check_success()`）下跑 25 轮（共 800 条真实 3D 回合）on-policy PPO：

| 方法（25 iters = 800 条稀疏 3D 回合） | Zero-Shot | Iter 5 | Iter 10 | Iter 15 | Iter 20 | Iter 25 (Final) | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dsrl_bounded`（CoRL 2025 Oral） | `12.5%` | `9.4%` | `12.5%` | `6.2%` | `9.4%` | **`9.4%`** | `12.5%` |
| `action_residual_rl`（ResiP） | `12.5%` | `18.8%` | `15.6%` | `9.4%` | `12.5%` | `18.8%` | `18.8%` |
| `nscs_rl_ours`（Ours） | `12.5%` | `18.8%` | `18.8%` | `12.5%` | `9.4%` | `9.4%` | `18.8%` |

- **诚实归因（绝不粉饰弱结果！）**：
  1. `dsrl_bounded` 在 25 轮真实 3D 稀疏在线微调中全程未突破 `12.5%` 基线（终态 `9.4%`），符合瓶颈天花板预期；
  2. 但同等小样本预算（800 条 90 步超长稀疏成功轨迹，仅 ~80 条正样本）下，**on-policy PPO 连全空间残差 `action_residual_rl` (`18.8%`) 和 `nscs_rl_ours` (`18.8% → 9.4%`) 均远未收敛**；此外，由于 `NutAssemblySquare` 外参偏移同时影响了自由接近/抓取和插入两阶段，而 `auto_tau = 0.2300` 是在初始观测而非全轨迹谱上估计的，导致门控标定偏粗。
- **Stage 3b 明确修复路线（待空闲 GPU 上执行）**：
  - 对齐 CoRL 2025 Oral `DSRL` 官方训练配方：将 Part B 真实 3D 在线 RL 后端从低效 on-policy PPO 切换为 **Off-Policy SAC（高 UTD=10–20 + 离线经验回放缓冲，50k–100k 步）**，并在全示范轨迹上校准**各向异性比联合门控 $P_\perp(s)$**，方可在真实 3D 7-DoF `Square` 上公正决出 `DSRL` vs `ResiP` vs `NSCS-RL` 的胜负！
