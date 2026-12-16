# STOP_NOTE — `NV3-03 (V-DECOUPLED-DRO)` 诚实证伪止损

- **Idea ID**: `NV3-03` (`experiments/nv3_v_decoupled_dro`)
- **止损日期**: `2026-12-13`
- **最终状态**: `L0_FALSIFIED` / `FALSIFIED_STOPPED`（免审直砍：3 独立 Seeds 全败，净增益为负 `-31.7%` vs `Asym_TrajKL_DRO`、`-15.1%` vs `Asym_DR_PPO`）
- **实测环境与硬件**: `4090-C`（RTX 4090 24GB，严格 FP32 `allow_tf32=False`），`Hopper-v5` 4D 真实 MuJoCo 接触物理随机化（`body_mass / geom_friction / dof_damping / actuator_gear`），独立 3-LR 扫优锁定 `lr = 3e-4`（`Asym_DR_PPO`: `1e-4: 388.8` / `3e-4: 569.0` / `6e-4: 520.7`），6 臂严格同网络（SimBa-LN-WD + 独立 Actor/Critic AdamW 与独立 `clip_grad_norm_(0.5)`）× 491,520 env steps/run × 80 唯一配对物理评估配置。

## 一、《冷水四问》实测披露表（3 完整独立 Seeds: `101, 202, 303`）

| 算法臂 | Seed 101 (`Hard20 / Mean`) | Seed 202 (`Hard20 / Mean`) | Seed 303 (`Hard20 / Mean`) | **3-Seed 均值 (`Hard20 / Mean`)** | 有效 KL / ESS / 实测 `Leak` |
|---|---:|---:|---:|---:|---:|
| `Blind_DR_PPO` | `553.0 / 671.4` | `546.6 / 706.2` | `578.1 / 623.4` | `559.2 / 667.0` | `0.000 / 1.000 / 0.000` |
| `Asym_DR_PPO` | `547.9 / 595.9` | `635.5 / 657.9` | `613.3 / 710.8` | `598.9 / 654.9` | `0.000 / 1.000 / 0.000` |
| `Blind_EPOpt_PPO` | `559.4 / 719.8` | `463.0 / 598.3` | `356.2 / 435.2` | `459.5 / 584.4` | `1.190 / 0.304 / 0.145` |
| `Asym_TrajKL_DRO` *(Veto-1)* | `550.5 / 591.9` | `1015.0 / 1428.5` | `667.9 / 840.3` | **`744.5 / 953.6`** | `0.348 / 0.434 / 0.112` |
| `RSDR_Sampler_PPO` | `492.9 / 541.6` | `467.2 / 532.5` | `470.1 / 533.3` | `476.7 / 535.8` | `0.000 / 1.000 / 0.000` |
| **`Ours_V_Decoupled_DRO`** | `461.6 / 553.6` | `482.5 / 565.6` | `580.9 / 607.8` | **`508.3 / 575.7`** | **`0.043 / 0.917 / 0.114`** |

- **Q1（净增益 $\Delta_{\text{net}}$）**：相对最强满配基线 `Asym_TrajKL_DRO`（`Hard20 = 744.5`）净变化 **`-236.2` 分（`-31.7%`）**；相对均匀 `Asym_DR_PPO`（`598.9`）净变化 **`-90.6` 分（`-15.1%`）**；0/3 Seeds 胜出。
- **Q2（显著性与置信区间）**：3/3 独立 Seeds 一致落后于 `Asym_DR_PPO`、`Blind_DR_PPO` 与 `Asym_TrajKL_DRO`，触发提前诚实止损以节省后 40 分钟 GPU 算力。
- **Q3（失效根因 / Where It Fails）**：
  1. **实测 `weight_adv_leakage` 证伪核心机理**：即便严格使用更新前冻结的 $V_{\phi_{\text{old}}}(o_0, \xi)$ 计算权重，实测 `|Corr(w_step, adv)| = 0.114` 与 `Asym_TrajKL_DRO`（`0.112`）完全相当——因为在真实深层非线性 PPO 中，GAE 优势 $\hat{A}_t$ 本身因 Critic 在困难物理域系统性高估而与物理难度 $\xi$ 相关，消去动作直接相关性并未消除权重-优势耦合；
  2. **早期非对称 Critic 对初态-物理区分度不足**：在欠收敛期 $V_{\phi_{\text{old}}}(o_0, \xi)$ 对不同 $\xi$ 预测过于平滑（`KL_eff = 0.043` 过弱且含系统估计误差），既无法有效聚焦困难物理域，又给早期策略梯度引入了噪声权重；反之 `Asym_TrajKL_DRO` 结合非对称 Critic 优势去噪 + 真实低回报轨迹加权（`KL_eff = 0.348`）实测显著更强。
- **Q4（样本量与波动）**：3 完整独立 Seeds × 80 唯一配对物理配置（原始日志见 `results/nv3_03_hopper_3seed_log.txt`）。

## 二、后续赛道战略转向
连续 3 轮（`NV3-01 / NV3-02 / NV3-03`）均在 On-Policy PPO 上做样本/权重重加权遭遇 PPO 本身低采样效率、大跨 seed 波动与信赖域脆弱性瓶颈。Round 4 起全面切换至 **高吞吐 Off-Policy 现代连续控制底座（`SimBa-LN-WD SAC / TD3 / CrossQ` 高 UTD / 非平稳接触动力学训练坍缩与塑性保持）**，直攻 `ICML 2027 Main / RSS 2027` 最硬核的在线 RL 训练动力学核心短板。
