# Wave 2 / W2-01 (`ASYM-CAM-KV`) — `P86` 提前熔断实证证伪结题报告

- **任务 ID**：`p83_w201_asym_cam_kv`（队列位 `P86`，实跑 `1676.0 s` 后主动提前熔断止损，省下 >30 分钟无效卡时并零空转交棒总控 `P87`）
- **模型与口径**：`RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT`（3.3B，严格 FP32，`openpi` 官方 `C1` 配方，Bit-Exact 配对 CRN）
- **原始无 BOM UTF-8 数据**：[`p83_w201_asym_cam_kv.json`](p83_w201_asym_cam_kv.json)（`33,545 B`, `HAS_BOM=False`）

---

## 1. 法医级数值校验与 Part 1 Amdahl 双工况算力实测（`L40S 48GB`, FP32）

- **`Vanilla-Full (968 tok)` vs `Vanilla-DenseTrim (~532 tok)` 数值等价性**：`max_abs_diff = 2.38e-7`、`mean_abs_diff = 7.49e-8`（FP32 机器精度级严格等价）。
- **端到端 CUDA Event 真实墙钟加速（`K=8` 均摊）**：
  - `NFE = 10`（Prefill 占 `50.8%`）：`1.306×` vs `DenseTrim`
  - `NFE = 3`（Prefill 占 `77.2%`）：**`1.549×`** vs `DenseTrim` / **`2.173×`** vs `Full`
  - `NFE = 2`（Prefill 占 `83.7%`）：**`1.656×`** vs `DenseTrim`（`137.4 → 83.7 ms`）/ **`2.403×`** vs `Full`（`201.1 ms`）

---

## 2. Part 2 公开 3D `LIBERO` 全 4 套件闭环配对 CRN 实测（`n = 24` 对）

| 方法 | `spatial (6)` | `object (6)` | `goal (6)` | `libero_10 (6)` | **4 套件合计 (`n=24`)** | 相对 `Vanilla` | `n10 / n01` | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_dense_trim_rep5`（公平强基线） | 83.3% (5/6) | 83.3% (5/6) | 100.0% (6/6) | 100.0% (6/6) | **91.7% (22/24)** | — | — | — |
| `ablation_blockcausal_K1`（零陈旧度半因果） | 100.0% (6/6) | 83.3% (5/6) | 66.7% (4/6) | 83.3% (5/6) | **83.3% (20/24)** | **−8.3 pp** | 3 / 1 | 0.625 |
| `ours_slowbase_fastwrist_K8`（`Slow-Base K=8`） | 16.7% (1/6) | 0.0% (0/6) | 16.7% (1/6) | 16.7% (1/6) | **12.5% (3/24)** | **−79.2 pp** | **19 / 0** | **`4.0e-6`** |

---

## 3. 终局裁决与物理机理归因

- **裁决**：**`STOP_FALSIFIED_EARLY`**（严格触犯 Veto 4 闭环成功率红线，已于第 3 组落盘后主动熔断终止剩余 7 组并释卡交棒 `P87`）。
- **物理与架构双根因**：
  1. **无本体状态 VLA 对第三视角的强实时闭环依赖**：`RLinf-Pi05-LIBERO-130-SFT` 采用 `discrete_state_input=False`（不输入机械臂关节角/位姿 `state`），第三视角 `agentview` 并非“慢变全局背景锚点”，而是策略感知当前末端 3D 位置与机械臂构型的唯一全局视觉本体反馈通道。冻结 `agentview` 达 `K=8` 次 replan（40 物理步）会导致闭环视觉本体延迟死循环，全 4 套件成功率由 `91.7%` 断崖崩塌至 `12.5%`（`−79.2 pp, n10=19, n01=0, p=4e-6`）。
  2. **双向 Prefix 注意力破缺代价**：即便 `K=1` 零陈旧度，仅将 PaliGemma 全双向前缀改为半因果 `[Base+Lang]->[Wrist]`，就已带来 `−8.3 pp` 退化（`91.7% → 83.3%`）。
