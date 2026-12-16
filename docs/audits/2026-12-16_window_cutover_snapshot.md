# 五窗口新提示词切换前本机状态交接快照（2026-12-16 13:40 CST）

> 本快照用于供远端机器拉取 `origin/main` 后核验本机活跃战线、待审队列、在跑 GPU 作业与五窗口新提示词（编排窗 / 初审 / 总控 / 仓库管理 / 管线升级）切换前提。

## 1. 仓库基线与台账对齐
- **合入基线**：PR #9 (`c96ab62`) + PR #10 (`b93fd40`) + 七表同步 (`0d73a62`) 已合入 `main` 并对齐 `origin/main`；本机仓外 `C:\Users\33539\Desktop\auto\AGENTS.md` 与 `C:\Users\33539\Desktop\auto\offline-queue\*.py` 已完成部署且校验一致。
- **本次归档内容**：
  - `NV7-03` (`SRP-FQE`) 已通过 `ledger_cli.py stop` 正式由 `L1_STAGED` 归档为 `L0_FALSIFIED`（`GATE0_G27_FAILED`，2D `Hopper-v5` 误标 3D 且 G27 零偏移对照崩塌）。
  - 全部活跃课题与历史 `L0_FALSIFIED` 止损墓碑的 `STOP_NOTE.md`、`audit_manifest.json`、`novelty_audit_log.json`、探针/实验源码 `.py` 及已完赛 `results/*.json` 均已补齐入库，彻底消除远端克隆 `[G35] ghost dir` 并确保新管线 `research_consumer.py` 可完整读取历史近邻墓碑死因。
  - `NV8-05` 按总控 2.0 核对清单仅入库正式 Tier-2 证据脚本与 3 留出种子全量结果（`run_tier2_rgb_clean_suite.py`、`run_tier2_metaworld_cross_suite.py`、`results/tier2_state_unet_9arm_results.json`、`results/tier2_rgb_clean_7arm_results.json`），不混入早期草稿。
  - 所有 `.pending` 锁文件、`novelty_prefetched_*`、`.log`、`scratch/` 及 `p_accept` 图片缓存均已严格排除。

## 2. 存量活跃课题态势（截至 13:40 CST）
| 课题 ID | 等级 | 当前实证进展与处置建议 |
| :--- | :--- | :--- |
| **`NV8-05` (`SA-DSAL`)** | `L2_TIER2` | **双主表大捷**：Public 3D RoboMimic State 9 臂 + 相界扫描（`tier2_state_unet_9arm_results.json`）及纯净独立双视角真 RGB 7 臂 × 3 留出种子（`tier2_rgb_clean_7arm_results.json`，`R1_xfrc_d2` 1-step 1.05ms 反超 16-NFE UNet 69.0% vs 68.7%）均已完赛并通知总控 2.0；当前正在 `qianlei-2`（5090）加跑第 2 公开 3D 跨套件基准（MetaWorld v3 4 接触任务 × 7 臂 × 3 种子）。 |
| **`NV8-06` (`PI-DSAL`)** | `L1_STAGED` | **State Tier-1 已送初审**：3 留出种子 × 10 臂 × 5 工况（`tier1_pi_dsal_3seed_10arm_results.json`, `sha256=d9315a33b72f...`）Pooled Shift `52.6% ± 3.2%` 3/3 全胜（vs `tear_clip_fwd_hist` 37.6% `+15.00pp`, `p=0.022`）；真双视角 RGB 5 臂 × 3 种子正在 `l40s-1` `P192` 跑最后 `seed=3`（`seed=1/2` 呈现分化，待收齐 3 种子诚实复盘）。 |
| **`BENCH-04`** | `L3_REWORK` | 0-GPU 评测元审计（ICML 2027 Position 配额 0/1 已释放后的备选返工线）。 |
| **`W2-07`** | `L3_SALVAGE` | `RL-ANATOMY / T-Table Flow-RL`，转机器人向补强。 |
| **`NV3-07` (`SYM-IDM-BANK`)** | `L1_STAGED` | 正在 Colab T4 跑 Stage-0 双任务（`HalfCheetah-v5` 4 臂已完赛：`Ours=1971.3` vs `SW=2472.8` / `Fwd=3021.0`, `Oracle=826.9`；现正跑 105D `Ant-v5`），待完赛后按实证定去留。 |
| **`NV9-07`** | `L1_STAGED` | `cube-single-play` 3 留出种子均值 `NoReachWeight=31.1%` vs `Ours=28.9%`；跨任务 `scene-play-task1` 4 臂全 `0.00%`，已暂停追投，待审定止损。 |
| **`NV2-07`** | `L1_STAGED` | `l40s-1` `P187` 实测 `gru_ppo_bptt_lr3e4=95.3%` 反超 `oracle_ppo=90.6%`（Gate-0 无缺口），已停追投，待审定止损。 |
| **`NV1-61`** | `L1_STAGED` | Stage-0a `Blind DR (66%)` 反超 `Oracle (60%)`（无缺口），已停追投，待审定止损。 |
| **`REF-07`** | `L1_RESERVE` | 储备课题（双臂非对称相位漂移）。 |

## 3. 生产队列与跨窗握手现状
- **待审队列**（`C:\Users\33539\Desktop\auto\offline-queue\review_queue.json`）：当前唯一 `PENDING` 工单为 `auditor:NV8-06@d9315a33b72f`。
- **握手 ID 文件现状**（`C:\Users\33539\Desktop\auto\offline-queue\*_id.txt`）：
  - `repo_manager_id.txt`：`1397a2a7-97b5-4a42-b444-da8cacac8a39`（仓库管理 3.0，唯一 30 分钟守护巡检在跑，体积已超 600 KB，待切新薄窗）
  - `lead_controller_id.txt`：`7d32f4f4-2eb3-45c9-bbad-207d030da53d`（总控 2.0，当前活跃生成导师汇报，体积 759 KB，切窗前先消化 `NV8-05` 双主表）
  - `cold_water_auditor_id.txt`：`00773743-61af-49e6-9369-02d3f1c9f587`（冷水初审官，未加载掉线，积压 `NV8-06` 1 单，体积 1375 KB，建议直接换新薄窗接棒处理）
  - 活跃战线 `NV8-2.0`：`7b90b9ba-8e9a-43c3-9861-8e6b95e714ce`（未加载掉线，切入 `research_consumer.py` 新编排窗后自然退役）。

## 4. 在跑远端 GPU 实验（自然收尾后再切换五窗口提示词）
1. **`l40s-1`（NVIDIA L40S 48G）`P192`**：`NV8-06` 真双视角 RGB 5 臂 × 3 留出种子（已完成 `seed=1, 2`，正跑最后 `seed=3`，预计 **14:08 CST** 完赛自动拉回 `experiments/nv8_06_plant_invariant_dsal/results/tier1_pi_dsal_rgb_3seed_5arm_results.json`）。
2. **`Colab`（Tesla T4 16G）**：`NV3-07` Stage-0 双任务探针（`HalfCheetah-v5` 已完赛，正跑 `Ant-v5`，预计 **14:25 CST** 完赛自动拉回 `experiments/nv3_sym_idm_bank/results/nv3_07_stage0_dual.json`）。
3. **`qianlei-2`（NVIDIA RTX 5090 32G）**：`NV8-05` 跨套件 MetaWorld v3（4 接触任务 × 7 臂 × 3 留出种子 × 4 工况），刚点火，预计 **14:30–14:50 CST** 完赛后拉回 `experiments/nv8_05_state_action_contractive_dsal/results/tier2_metaworld_v3_7arm_3seed_results.json`。
