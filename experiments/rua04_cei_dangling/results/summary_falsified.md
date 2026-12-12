# FRONTIER-01 (`RUA-04 / CEI-RUA`) Stage 1 Pilot 科学止损总结（`⛔ FALSIFIED / STOPPED`）

- **运行记录**：`l40s-1` 队列 `P74` (`p74_rua04_cei_pilot`)，真 3D MuJoCo 刚体可滑动抓取（3 档摩擦 `0.16 / 0.28 / 0.45` × 3 Seeds × 4 Eps × 6 方法 = 216 局配对 CRN）+ `Qwen3-4B` 严格 FP32。
- **原始指标**：[`rua04_cei_qwen3_4b_fp32_pilot.json`](rua04_cei_qwen3_4b_fp32_pilot.json)

## 一、全量实测汇总（36 CRN 实例）
| 方法 | 总体 SR | 滑移后恢复率 PCRR | 幽灵坐标重访率 | 平均 Prompt Token |
|---|---:|---:|---:|---:|
| `full_history` (`JustRUA`) | `19.44%` | `12.50%` | `0.84%` | `3,322.8` |
| `sliding_w2` | `19.44%` | `12.50%` | `3.36%` | `2,578.9` |
| `cei_ours` *(接触纪元失效锁)* | `22.22%` (`+2.78 pp`) | `15.62%` | `0.00%` | `3,066.8` |
| `cei_no_causal` *(2×2 消融)* | `22.22%` | `15.62%` | `0.83%` | `3,021.9` |
| `oracle_epoch` | `22.22%` | `15.15%` | `0.85%` | `3,049.5` |
| **`stateless`** *(仅保留当前单轮反馈)* | **`36.11%`** | **`30.30%`** | `4.50%` | **`1,007.5`** |

## 二、硬止损判定与误判核心复盘（遵循 `PLAYBOOK §3.6 & §7`）
- **判定**：**`STOPPED / FALSIFIED`**（`cei_ours` 仅胜 `full_history +2.78 pp`，远低于预注册 `+12 pp` 门槛，且被 `stateless` 反超 `-13.89 pp`）。
- **误判核心**：
  1. **幽灵坐标复制锚定在 `Qwen3-4B` 上效应极弱**（`full_history` 幽灵重访率仅 `0.84%`），现代指令微调模型已能区分 `[Turn t]` 标签中的最新坐标；
  2. **真正主因是小模型多轮长上下文注意力稀释（Context Distraction）**：`full_history` 与 `cei_ours` 均承载 `3,067–3,323 tokens` 多轮冗长历史导致指令执行退化，而 `stateless`（仅 `1,007 tokens` + 上轮单句反馈）大幅胜出；
  3. **经验沉淀**：后续 RUA 记忆类课题必须先测单轮压缩反馈基线（1-step summary stateless），避免把“缩短上下文”误判为“坐标失效机理”。不再继续投入算力。
