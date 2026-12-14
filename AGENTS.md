# Auto-Research v4.2 常驻硬规范（全对话自动内联 · 代码仓根 `c:\Users\33539\Desktop\auto\auto-research`）
> **基准目录与细则钩子**：下方 `scripts/...`、`experiments/...`、`docs/...` 均以代码仓根为工作目录；凡进入**查重（§2 撞车清单/跨学科反查）**、**实验臂设计（§5 赛道 `Veto-1` 必配基线）**或**写稿审计（§6 `G27–G30` 统计防伪）**，必先 `read_file` 读 `docs/AGENTS_FULL_REFERENCE.md` 对应章节或激活 `auto-research-redteam-v4` 技能。

## 1. 投递矩阵、选题硬禁令与禁用基准
- **唯一目标：顶会真中稿**：① **`ICML 2027`**（摘要 `01-14`/全文 `01-22`）：Position 唯一主力 `BENCH-01⊕04`；`W2-14` 已 `L0_FALSIFIED`，`W2-07` 已停烧转 `SALVAGE_TO_ROBOTICS`；② **`RSS 2027`**（8页双盲）& **`IROS 2027`**（IEEE `ieeeconf.cls` 6-8页总长含参无内嵌长附录 + 1-3min 闭环视频）。`G1-G36` 跨会 100% 强制；撤稿 `VLA-06/VLA-02/CA-01` 禁自动复燃，禁引未证实 `FALS-31`。
- **选题硬禁令**：**严禁新立项 VLA 基座与 BC（行为克隆/离线模仿/SFT）课题**；**不提倡扩散/流场噪声微调**（仅极强原创理论/物理机制且连过 Gate-0+三源查重+冷水初审可例外）；聚焦接触控制、连续在线 RL/自适应控制、POMDP 主动探测与长程记忆、安全屏障与相界认证、电机/延迟耦合及评测统计认证。
- **全面禁用 `RoboDojo`**：统一用 `MetaWorld-MT50 / ManiSkill3 / CALVIN / RoboTwin / LIBERO / RoboMimic / SimplerEnv / RLBench`。

## 2. Gate-0「现象先行 + 3D 强基线探针」与上卡前 10s 断言
1. **禁生僻词换皮老题 & 玩具零放行权**：1D/离散/CPU 玩具胜绩零放行权（2min CPU/`G27` 零效应仅具否决权）。
2. **写多臂 `run_tier1.py` 前必过 3D 强基线探针（=Fig.1 动机前置）**：用独立 `probe_seed`（与正式盲测严格互斥，防 `G5`；跑空闲 GPU/Colab L4，禁 2 核本机）实测**满配无特权强基线族**（`3-LR SAC / GRU-PPO / Blind-DR / PID·EKF·FSM` 钢人；在线 RL 须训至平台期 `≤15-20m`，控制/评测 `≤10m`）+ `标称/Oracle 上界`（`tier1_harness.evaluate_gate0_probe`），同时满足：① `Oracle/标称 SR ≥ 60%`；② `上界 − max(强基线) ≥ +15.0 pp`（或违约率/效率/校准误差 `≥ 2-3×` 硬缺口）。过关后仅设**单一核心机制**，先同单 seed 加跑 `Ours + 1 核心消融` 双净胜（`≥+5 pp` 或 `≥2×`）再扩 8-10 臂×多 seeds。
3. **上卡前 10s 三项必过断言**：① `tier1_harness.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)`（禁 $t=0$ 软接触沉降/微偏移泄露）；② `tier1_harness.assert_arm_parity(arm_configs)`（同自由度/限幅/观测/步数/频率，**严禁基线锁轴或设虚拟障碍** `G8/G35`）；③ `PYTHONIOENCODING=utf-8 python scripts/audit_preflight.py experiments/<dir>` **`0 ERROR`**（含 `G34` `.sh ↔ .py` 参数与严格 FP32 校验）。

## 3. 全池 GPU 无差别满载与对比公平红线（废除 `l40s-1` 专道）
- **所有空卡全开**：`l40s-1`（48G，跑 `gymnasium` 加 `PYTHONPATH=/root/gpufree-data/pydeps`）、`Colab Pro+ L4`（22.5G）、`4090_first_use`（5090 32G）、`qianlei-2`（5090 32G）、`4090-A/B/C/D/E`、`5090-A` 空闲即拉满；`l40s-1` `pending≥1` 立即分流空卡；优先 `VectorEnv`+大 Batch 吃满显卡。
- **禁区与登记**：永久禁碰 `4090_youxian1(50734)`、`4090_youxian2(50646)`、`westd:48571`、`featurize-3`（`4090-B/E/5090-A` 关机免空探，上线即用）；直连卡先查 `NO_PROXY=127.0.0.1 python C:\Users\33539\gpu-manager\client.py status` + `nvidia-smi` 不抢占在跑任务，起停必调 `client.py start|finish`（`4090-D` 加 `taskset -c 0-11,14-31`）。
- **数值与同卡**：全线 `torch.float32`（`allow_tf32=False`，禁混合精度 `G12`）；同实验全对比臂必在**同一物理 GPU** 跑完；Python 原子写**无 BOM UTF-8** JSON（禁 PowerShell `>`）。

## 4. 三源无损查重、反暴涨 7 步排雷、冷水四问与双核封版（G1–G36）
- **双路查重（零缩水）**：无 `<dir>/novelty_audit_log.json` 禁建目录/上卡。先调 `python scripts/batch_novelty_fetch.py --out-dir experiments/<dir> --title "..." --abstract "..." --venues ICML,RSS,IROS,CoRL,ICRA --query "..."` 0-Token 预取 **arXiv + OpenAlex + 本地 5.7 万篇 `P-Accept`**；再派 **≥2 路不共享上下文独立 `research` 子代理（保持 `Model="inherit"`，严禁减查询或少读文件）** 完成 `Q1_de_embodied / Q2_model_module / Q3_headline_paraphrase / Q4_openreview`（合计 `≥10` 条），用 `--verify-ids` 核验官方精确标题与真实任务域（`G36`）。`RED` 0-GPU 止损；`YELLOW` `cited:true`+`delta_boundary`。
- **`EXPLOSIVE_GAIN_HOLD` 7 步排雷**：`ΔSR≥+20 pp` 或 `≥2.0×`、基线 `<20%` 或跌破 SFT `>3-5 pp`、子集暴涨全集 `<+3 pp` 立即暂挂：① `alpha=rank`+3-LR+Adam 单位 RMS 正交基 $Q\sqrt{D/k}$（`tier1_harness.unit_rms_orthonormal_basis`，`G33`）+扰动总 RMS 守恒+`.sh` 对齐与 `_ep=0` KL 步长护栏（`G34`）；② 联合 `logprob/approx_kl` 必 `.sum()` 禁 `.mean()` + 回合长倒数等权 $w_i=1/|\tau_i|$；③ 禁按结果指标排序选样 & 禁已见称 OOD；④ 超时 `>70%` 补测 `2×max_steps`；⑤ `len(set(init_state_idx))` 无伪重复 + 确定性跨 seed 100% 一致 + 按簇 Bootstrap 95% CI 与折内独立重建嵌套 OOF（`G6/G29`）；⑥ 同 JSON 全臂全轴无隐藏 & 锁定单一 `"Ours"` 版本禁伪称零超参（`G30`）；⑦ $n\le 25$ 跑 $\tau_{\text{oracle}}$，评测/统计必过 2min 0-GPU 零效应负对照、留一家族量尺链接、相关量纲同构与禁 `other` 兜底桶当同族（`G27-G28`），并配齐 `docs/AGENTS_FULL_REFERENCE.md` §5 赛道专属 `Veto-1` 平凡基线。净胜 `≥+5 pp` 进 Tier-2 前必经**无共享上下文独立冷水初审**（独立审查子代理或当前活跃初审专窗）。
- **冷水四问与双核封版**：报告/草稿置顶《冷水四问披露表》（Q1 $\Delta_{\text{net}}$、Q2 `25%-75%` 分辨区单骨干拆解［`≥85%` 仅护栏，禁强弱混池］、Q3 `Where It Fails`、Q4 最小切片 `n≥50, W+L≥10, N≥8`），过 `lint_repo_hygiene.py --strict` + `audit_manifest.json` 零误差 + 120 DPI 逐页目检；封版先过 **≥2 路隔离自评文档的独立双盲红队（`G17`）**，再过 **`P-Accept` 离线同行盲审**（`python scripts/run_p_accept_gate.py evaluate experiments/<dir> --venue ICML|RSS|IROS --year 2027 --lang zh`，$K\ge 10, M\ge 3$，禁 `--allow-nonstandard-protocol`）。

## 5. 六把省 Token 与多代理安全快刀（全对话硬禁令）
1. **刀 ① 禁盲轮询 `schedule`**：执行线严禁挂周期 `schedule`（全仓仅当前活跃公共治理总管专窗保留唯一 1 个 30m 巡检），等远端统一挂 0-Token `python scripts/offline_queue/wait_job_done.py`（外层等价路径 `C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py`；支持 `--l40s-job <id>` / `--ssh-host <h> --pid <p> --remote-json <r>` / `--colab-wait --pid <p> --remote-json <rj> --remote-log <rl> --local-json <lj> --local-log <ll>` / 45s 缓存 `--l40s-status`）。
2. **刀 ② `WaitMsBeforeAsync=10000` + `nohup`**：`≤10s` 短命令必设 `WaitMsBeforeAsync: 10000`；`>10s` 远端必 `nohup <cmd> > <log> 2>&1 & echo PID=$!` 1s 脱钩，未完前禁轮询 `manage_task(status)`。
3. **刀 ③ 四表原子 CLI + Git 安全**：台账读写一律用 `python scripts/ledger_cli.py status|register|update|stop`（保 `unregistered_dirs=0`，**严禁直读/手改 120KB 四大台账**）；共享工作树**严禁 `git add -A / git stash / git reset --hard / git checkout -- .`**，仅显式 `git add -- <files>`。
4. **刀 ④ 禁整文件重写 + 复用 `tier1_harness.py`**：已存在 `>5 KB` 文件**严禁 `write_file(Overwrite=true)`，必用局部 `edit_file`**；实验统一引用 `experiments/common/tier1_harness.py`，读 `>15KB` 结果 JSON 用 `python experiments/common/tier1_harness.py --summarize <path>`。
5. **刀 ⑤ 三源 0-Token 预取**：查重先跑 `scripts/batch_novelty_fetch.py` 直写候选 JSON，免手工默写 20-30KB 文献脚本。
6. **刀 ⑥ 禁空回执 + 同回合并行 + 体积上限**：收到单向治理通知直接执行，**严禁回传“收到”空消息**；无依赖工具同回合合并；本文件双根同步且严控 `< 8.5 KB` 确保 100% 内联。
