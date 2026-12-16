# 2026-12-16 初审与总控 4.5 小时零审单及算力池单点拥塞复盘报告（RCA & 优化闭环）

- **时间窗口**：`2026-12-16 15:44 – 21:45 CST`
- **涉及中枢**：编排窗 `d56549bf`、初审 `ec665b73`、总控 `81f81fe5`、仓库总管 `44069940`
- **涉及批次**：`_scratch/batch_20261216`（10 道候选课题，18 个版本实例）
- **基线版本**：主工作树启动时位于 `55125d8`，当日 `origin/main` 已推进至 `8c0df89`（PR #13–#18）

---

## 1. 现象与现场取证

用户反馈“初审和总控几个小时不动”。经法医级现场核查（审稿队列、五窗口 `transcript.jsonl`、`_scratch/batch_20261216` 账本及全池 GPU 状态），确认：

1. **审稿队列零积压（`PENDING = 0`）**：
   - `C:\Users\33539\Desktop\auto\offline-queue\review_queue.json` 共 9 条历史记录全部为 `RESOLVED`（`auditor:RESOLVED = 6`、`controller:RESOLVED = 3`），最后一张结单记录为 `15:44 CST` 的 `NV8-06`（`auditor -> STOP`）。
   - 初审窗（`16:46:56` 最后响应）与总控窗（`17:07:09` 收尾完存量 `NV8-05` `P193` 后待命）均在线且无未送达信箱消息（`UNDELIVERED_ALERT_REQUIRED = 0`）。**两中枢并非死锁或失联，而是上游长达 4.5 小时未产出任何一张进入初审的 `evidence.json` 票据**。
2. **上游批次 `_scratch/batch_20261216` 漏斗实况（`16:49 – 21:35 CST`）**：
   - 交卡 11 张：`WRITE_CANDIDATE = 0`、`ONE_TEST = 0`、**`HOLD = 9`**、**`STOP = 2`**；等待中 7 项。
   - **第一波折损（9 张 `@v1` 全部立项 `HOLD`）**：`AR27-01~06@v1`、`NV4-18@v1`、`NV5-13@v1`、`NV6-02@v1` 在 `16:49–17:19` 完成 `scope` 时因回执漏写完整 `plan` 被直接判 `HOLD`，被迫升为 `@v2` 重开。
   - **第二波科学止损（2 张 `@v2` 在 Stage-0 `STOP`）**：`NV5-13@v2`（`19:38`）与 `AR27-03@v2`（`21:19`）在 Stage-0 探针未过强基线缺口/双净胜，按规直接 `STOP`（未进 Tier-1，不触发初审）。
   - **第三波槽位锁死（4 个 `--max-active 4` 槽位被长耗时 `probe` 占满 2–4.3 小时）**：
     - `AR27-04@v2`（`17:10` 领单，占槽 4.3h）：首轮 `P212` 在 `l40s-1` 跑 49m 未过，`21:14` 又投 2.5M 步 `P216` 在 `l40s-1` `[pending]` 排队；
     - `NV4-18@v2`（`17:10` 领单，占槽 4.3h）：在 `l40s-1` 反复调试重投至第 6 版 `nv4_18_probe_v2f`（`P215` 运行中）；
     - `NV6-03@v1`（`19:38` 领单，占槽 1.9h）：在 `4090-C` / `4090-D` 连续跑多轮诊断扫任务；
     - `NV6-02@v2`（`21:19` 刚替补进场）：执行查重升级复核。
     - 后排 `AR27-02@v2`、`AR27-05@v2`、`AR27-06@v2` 被 `--max-active 4` 挡在 `probe` 门外无法启动。

---

## 2. 五层深层根因剖析

### 根因 A（最致命）：`run_remote_experiment.py` 的节点 Python 与 `PYTHONPATH` 配置断层，废掉多卡算力池
并发 SSH 实测 5 台在线直连 GPU 节点发现，旧 `NODE_PYTHON` 与真实 3D 基准环境严重失配：
- **`4090-A` / `4090-C` / `4090-D`** 被硬编码为系统裸 `"python3"`（`/usr/bin/python3` 3.10.12，**`torch=False, gymnasium=False`**），且未挂载各机已有的 `pydeps` 目录。未手写 `os.execv` 自举黑科技的子代理一旦派往实验室 4090 立即报 `ModuleNotFoundError: No module named 'torch'`，被迫全部退回单卡 `l40s-1` 串行排队。
- **`4090_first_use`（RTX 5090 32GB，全天利用率 `0%` 空置！）** 被指向 Isaac Sim 专用的 `sim311`（Python 3.11，`mujoco=False, robosuite=False, metaworld=False`），而该机实际为 Python 3.12（`/root/miniconda3/bin/python`）预置了 `/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps`（`cpython-312` 二进制扩展）。
- **`qianlei-2`（RTX 5090 32GB）** 仅写了 `/root/miniconda3/bin/python`，未挂 `/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps:/root/autodl-tmp/nv9_pydeps:/root/nv4_pydeps_sg`。
- **`l40s-1`（L40S 48GB）** 仅挂了 `/root/gpufree-data/pydeps`，漏挂 MetaWorld 依赖目录 `/root/gpufree-data/pydeps_mw`。

### 根因 B：`--node auto` 缺少算力梯队排序与 `l40s-1` 空闲/拥塞感知
- `_select_auto_node()` 按 `:8765` 返回顺序遍历，未优先挑选算力最强的双 RTX 5090（`4090_first_use`、`qianlei-2`）；
- 未将零排队的 `l40s-1` 纳入自动候选，同时在子代理习惯性硬编码 `--node l40s-1` 时缺少拥塞告警与分流指引。

### 根因 C：生产主工作树滞后于 `origin/main`
- 主工作树停留在 `55125d8`（落后 `8c0df89` 13 个文件，且与本地 6 个脏台账文件 0 重叠），导致下午 9 道 `@v1` 未享受 PR #14 的回执结构护栏而集体缺 `plan` 变 `HOLD`，也无法直接使用 PR #15/#16 新增的本机 `colab`、`boden-4090d`、`colab-g1` 统一分流。

### 根因 D：`--max-active 4` 并发槽位与全池 10+ 卡容量不匹配，且单题反复刷 Stage-0 占槽超 4h
- 全池实际可用并发达 10+ 卡（双 5090 + `4090-A/C/D` + `l40s-1` + 本机 `colab` + 3 卡 `boden-4090d` + 2 卡 `colab-g1`），`max_active=4` 过窄；一旦 2–3 道题在 Stage-0 连续改版（如 `v2a..v2f`）并排在 `l40s-1` 队列中，整条流水线即陷入饥饿，初审与总控零单可审。

### 根因 E：总控窗口上下文达到 `659 KB >= 600 KB` 轮换阈值
- 巡检已提示 `HUB_ROTATION_RECOMMENDED: lead_controller(81f81fe5:659KB>=600KB)`，宜趁当前 `0` 待审空窗轮换新薄窗。

---

## 3. 全池节点实测校准矩阵与代码优化闭环

### 3.1 节点 3D 基准环境校准结果（`2026-12-16 21:45 CST` 逐机 `import` 实测通过，零修改原有核心计算库）

| 节点 | 卡型 | 校准后 `NODE_PYTHON` | 校准后 `NODE_PYTHONPATH` | 实测 `import` 通过包 |
|---|---|---|---|---|
| `4090_first_use` | RTX 5090 32G | `/root/miniconda3/bin/python` | `/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps:/root/autodl-tmp/ar_mw_pydeps` | `torch, numpy, scipy, mujoco, gymnasium, robosuite, metaworld` (7/7) |
| `qianlei-2` | RTX 5090 32G | `/root/miniconda3/bin/python` | `/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps:/root/autodl-tmp/nv9_pydeps:/root/nv4_pydeps_sg:/root/autodl-tmp/ar_mw_pydeps` | `torch, numpy, scipy, mujoco, gymnasium, robosuite, metaworld` (7/7) |
| `l40s-1` | L40S 48G | `/opt/conda/bin/python` | `/root/gpufree-data/pydeps:/root/gpufree-data/pydeps_mw` | 全套 3D 基准 |
| `4090-C` | RTX 4090 24G | `/home/zhaobo/a2r-environments/envs/train-3de9461f2664/bin/python` | `/home/zhaobo/nv3_work/pydeps:/home/zhaobo/flipcup-progress-20261105/pydeps` | `torch, numpy, scipy, mujoco, gymnasium, metaworld` |
| `4090-D` | RTX 4090 24G | `/home/zhaobo/a2r-e10/py311/bin/python` | `/home/zhaobo/wave_mt50_sota/pydeps:/home/zhaobo/nv4_pydeps_sg`（`taskset -c 0-11,14-31`） | `torch, numpy, scipy, mujoco, gymnasium, metaworld` |
| `4090-A` / `4090-B` | RTX 4090 24G | `/home/zhaobo/a2r-e10/py311/bin/python` | `/home/zhaobo/wave_mt50_sota/pydeps`（`4090-B` 清空失效代理环境变量） | `torch, numpy, scipy, mujoco, gymnasium, metaworld` |
| `4090-E` / `5090-A` | 4090D / 5090D | 对应 `a2r-e10/py311/bin/python` | 按需挂载（`5090-A` 绑 `VK_ICD_FILENAMES`） | PyTorch / Gymnasium |
| `boden-4090d` | 8×4090D (限 3 卡) | 远端共享 venv `"env": "sim311"` | 远端 Runner 自动维护 | 走 Git 分支异步派单 |

### 3.2 代码与调度层四项改进
1. **`scripts/offline_queue/run_remote_experiment.py`**：补齐全部节点的真实 `NODE_PYTHON`、`NODE_PYTHONPATH` 与 `NODE_EXTRA_ENV`；升级 `_select_auto_node()` 按“**双 5090 空卡 → 实验室 4090 空卡 → 零排队 `l40s-1` → 本机空闲 CDP `colab` → 远端 `boden-4090d (<3)` → `colab-g1 (<2)` → 低水位 `l40s-1 (pending<2)`**”智能分流；当显式指定 `--node l40s-1` 而队列已排队时输出 `L40S_CONGESTION_NOTICE` 告警。
2. **`scripts/offline_queue/find_idle_gpu.py`**：对齐同一套 3D 基准 Python 与 `PYTHONPATH` 候选表。
3. **`scripts/research_consumer.py`**：默认 `max_active` 从 `4` 提升至 `6`；在 `STAGE_BRIEF["probe"]` 强化默认 `--node auto`（禁在 `l40s-1` 排队时死磕 `l40s-1`）及 Stage-0 `≤0.75 GPUh` 单轮出果即交 `probe.json` 止损腾槽纪律。
4. **生产现场即时疏通**：主工作树无损 `--ff-only` 快进对齐 `main`，通知在线编排窗提升并发槽位至 `6` 并将新上卡任务直接分流至空闲 `4090_first_use`（RTX 5090）、本机 `colab` 与 `boden-4090d`。

### 3.3 合入时的调整（PR #20 经 `ql-review/compute-pool` 整合）
- 钱磊 2026-12-16 定的 auto 选卡顺序：`l40s-1`（队列没有 pending 时，保证它不断供，最多一张单在那里排队）→ 本机空闲 CDP Colab → `boden-4090d`（所有窗口合计 < 3 张）→ 平台 Colab（不设张数上限，只在有派单时开机）。双 5090 与实验室 4090 不进 auto，只在显式 `--node` 时使用，工作区规则是项目 AutoDL 卡不再新增任务。上面第 1 条和第 4 条里“新任务分流到空闲 `4090_first_use`”不再执行。
- `_probe_l40s_counts` 改为每次选路实时读一次完整的 `gpu_queue_runner.py status`，按 `[state]` 计 running/pending。原版调用的函数不存在，l40s 两档从未生效；只改函数名的话，又会因为读 `status` 字段而永远数成 0。即便改用巡检的 `get_l40s_status`，它是 75 秒缓存的 `status | tail -n 25`：连续派单会都读到同一份“无排队”的旧快照，排在 25 条已完成单之前的活跃单也会被截掉（副手用真实队列 CLI 回放复现）。同一次只读远端命令里还会检查记录的 daemon PID 是否仍是在跑的 `gpu_queue_runner ... daemon`（`queue_state.json` 在 daemon 退出后仍保留旧 PID）。不是的话就不选 l40s，并打印 `L40S_DAEMON_DOWN`，免得单挂在没人服务的队列里。
