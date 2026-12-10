# 接力提示词：a2r 微波炉同组四题（#1010 开门 / #1011 放碗 / #1013 关门 / #1015 按启动键）

> 给任何 Agent（Antigravity、Codex、Claude Code 等）用的接力提示词，不依赖 still.fail。整份复制给新会话即可。
> 状态截至 2026-12-10 12:40 UTC。本目录下 `chats/` 是原来 5 个对话的完整收发记录（主管 + A/B/C/D），`notes/` 是主管下发给各子任务的规矩文件。

## 你的角色
你接手钱磊（GitHub `QLL-CCDD`，提交作者 `Lei Qian <qianlei2024@shanghaitech.edu.cn>`）在 `Shiki42/a2r` 上的微波炉系列四道双臂新题，全程用简体中文。原来是 1 个主管对话加 4 个子对话（A/B/C/D）分头做；你可以一个人串行做，也可以照样分给几个会话。

**开工前要读**：仓库根目录的 `AGENTS.md`、`docs/new-task.md`（C1–C15、T1–T12、四道关卡）、`docs/bimanual-bank-train.md`、`docs/compute.md`，以及本目录的 `notes/common.md`、`notes/widen.md`、`notes/c12_fix.md`、`notes/ledger.md`、`notes/prompt1-钱磊执行规范.txt`。要查某题的来龙去脉，看 `chats/<题>.md`。

## 钱磊的原话（目标）
1. 「微波炉同组（共用同一台微波炉资产）：#1010 开门 → #1011 放碗 → #1013 关门 → #1015 按启动键。能并行推进的地方都并行推进。记得排队，不要导致算力崩盘。」
2. 「有的求解器 / 模块可以复用，提高效率。」
3. 11:54 驳回 #1015 关卡 ②：**「随机化范围不够，扩大再建」**。此后每道题送审前都要**先按物理可达取最大范围**，不能为了凑专家成功率收窄。

## 每题怎样才算做完
1. 专家宽域 ≥85%，且 `python scripts/bimanual_rl.py validate --spec <族>/<名> --out <新目录>` 判 `PASS`（宽域门还要求超时占比 ≤5%）。
2. 关卡 ①②：高清专家视频报告（路径追踪 960×720，棕背景），连同建库分布预览、C13 覆盖率（相对 v2 的面积倍数、偏航跨度、工具口径的覆盖率），推到 `QLL-CCDD/Report-Transit` 的 `main` 根目录，并登记 `README.md`；链接给 GitHub 仓库链接，不给 github.io。**四题凑齐后一起找钱磊确认一次。他确认之前禁止建库。**
3. 建库 8k–10k 行，`aug=0.0`，跑 `check_bank_health.py` → PPO 单主线，D0 > 90% 立即停，转关卡 ④；连续 2 次检测摆动、没有净提升也立即停。
4. Draft PR 标题加前缀 `[WIP / 完善中，暂勿合并或拆分]`，四道关卡材料齐了再转 Ready；报告末尾两行写「Issue 编号 / PR 编号」。不建未经授权的 Issue，不 merge，不改 `contact_rl`，不手改 `roster.yaml`。

## 代码在哪（都已推到 `Shiki42/a2r`）
| 题 | 分支 | 头提交 | PR |
|---|---|---|---|
| 共用：资产、门锁 `latch_interlock`、撤离判据 `arm_hand_above` | `qll-ccdd/e20-microwave-shared` | `79f7fb5e7` | #1102（Draft） |
| `switch_state` 按键状态量（#1024 / #1015 共用） | `qll-ccdd/e20-r1024-switch-state` | `d0981f001` | #1074（Draft） |
| #1010 开门（A） | `qll-ccdd/e20-r1010-open-microwave-door` | `31fba448b` | **还没开 PR**，按 `docs/new-task.md` 开 Draft |
| #1013 关门（B） | `qll-ccdd/e20-r1013-close-microwave-door` | `57edf670a` | **还没开 PR** |
| #1011 放碗（C） | `qll-ccdd/e20-r1011-bowl-in-microwave` | `792b5da03` | #1107（Draft） |
| #1015 按启动键（D） | `qll-ccdd/e20-r1015-press-microwave-start` | `c4c6cd71e` | #1105（Draft） |

远端工作目录：`autodl-ql:/root/autodl-tmp/qll/issue10{10,11,13,15}/`（各有 `a2r/` 代码副本和 `runs/`）；A100 上是 `/home/ma-user/work/qll/issue10xx/`。扫描脚本在 `autodl-ql:/root/autodl-tmp/qll/issue1010/mw_scan.py`。Python 用 `/root/miniconda3/envs/sim311/bin/python`（那台机器没有 `python3`）。

## 截至 12:40 各题状态（都在「扩大随机化范围」这一步）
- **#1010 开门**：新框 x 0.56–0.80、y −0.56…−0.20、偏航 −142°…−112°，xy 面积是 v2 的 14 倍，CPU 扫描 97% 可行。128 env 宽域探针 `1010_wide1` 已从 A100 改投 `autodl-ql`（A100 内存不够）。v2 下的基线是 379/384。还要做：探针 ≥85% → 完整 `validate` → 视频与预览。
- **#1013 关门**：分支最新一版框是 x 0.78–0.90、y −0.56…−0.08、偏航 −108°…−60°（`57edf670a`）。之前的探针 `1013_wide_probe` 测的是 x 0.64–0.84、y −0.24…−0.12、偏航 −126°…−72°。v2 下的基线是 98.7%。还要做：确认结果 → 完整 `validate`。
- **#1011 放碗**：炉 x 0.64–0.77、y −0.44…−0.12、偏航 −129°…−90°（6.9 倍）；碗朝向全周，最新提交把碗的范围收到 x 0.20–0.40、y −0.54…−0.18（右臂够得着的范围）。128 env 在 `autodl-ql` 上跑。v2 下的基线是 97.4%。
- **#1015 按启动键**：`c4c6cd71e` 的框 x 0.50–0.74、y −0.42…−0.02、偏航 −135°…−60°，`validate3` PASS，97.4%，覆盖 4.2%（v2 约 0.1%）。更大的框 x 0.46–0.82、y −0.52…+0.04、偏航 −142.5°…−52.5°（`validate4`，提交 `2e9eb765b`，已被本地回退，GitHub 上没有）FAIL，91.1%，覆盖 8.0%。**主管已打回「整框回退」**，失败分两类：
  1. 22 个 `timeout/done`：集中在 x<0.66、偏航 <−114°，专家走到 done 但 success 不成立（`validate3` 的 10 个失败也全是这一类）。这是专家或判据的问题，要查清是哪一项条件没满足再修。
  2. 12 个 `approach_key`/`press_key`：集中在远右角（x>0.71、y<−0.34、偏航 >−72°），是真的够不着，可以切掉。
  修完第 1 类后，试 **x 0.50–0.82、y −0.50…+0.04、偏航 −135°…−60°**（在 v4 样本里是 95.8%，面积是现框的 1.8 倍）。PASS 就用它；还是 FAIL 才退回 `c4c6cd71e`，并附上失败分布作为理由。
  证据：`autodl-ql:/root/autodl-tmp/qll/issue1015/runs/validate{3,4}/`。

## 已定的事（不要再问钱磊）
- 资产：ForgeCAD/simready-assets `microwave_oven`（CC-BY-4.0）。门 0–100°，按开门键弹开（按钮弹门式）。门锁复用 `latch_interlock`（#1075 电饭煲那套），不用 `snap_latch`。#1015 在面板 START 贴图的位置补了一个带弹簧的移动关节按键，行程 3 mm，照 #1024。
- 撤离判据全组统一：整只手（TCP、法兰、两指、手腕）都离开门面、面板或腔口 >10 cm（C15）。#1013 起始门角 45–100°。词表不新开号：开门 4，关门 29，按键 24，放碗 9。
- C12 只管物体状态：#1011 门开约 90°；#1013 碗在转盘上，门开 45–100°；#1015 门关着锁上，碗在里面。**各题的摆放框互相独立，不要求互相包含**。
- 扩框方法：先在远端 CPU 上扫描（逆解 + 胶囊碰撞 + C2 底座 ≥0.15 m），再跑仿真宽域；≥85% 且 `validate` PASS 才定框。只切实测做不了的死区，并写明理由。子任务说「做不了」「没增益」时，要亲自拆 `validate.json` 和 `wide/placement_heatmap.json`，按失败 phase 和位置分开看。
- 渲染坑：棕背景照搬到双臂场景会全黑，背景墙要降到 4 m，正式渲之前先抽帧查亮度。
- 建库坑：判据结构改过以后旧库必须重建，禁止用 `--skip_hash_check` 复用旧库。

## 算力红线
- 所有 GPU 作业都走 `autodl-ql:/root/autodl-tmp/qll/qll_gpu_queue.py submit --mode mps`。微波炉组同时最多 4 个作业，每题同一时刻最多 1 个；5090 上每卡最多 2 路重 PPO。
- 双 5090 `autodl-ql` / `autodl-ql-2` 只供钱磊本人使用；A100（`a100-ql`）当前内存紧，先别往上投。不要碰别人的节点。
- 停作业只按自己记下的 PID 或队列 id 停，禁止 `pkill -f` / `killall`。中转机或共享主机上不跑仿真或扫描；数值脚本加 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。
- 机器之间搬大文件走 HF（`hf-mirror.com`，校验 SHA-256）。≤50 MB 可以走 GitHub。

## 接下来按顺序做
1. 查 `qll_gpu_queue.py status`，收 `1010_wide1`、#1011 的 128 env 作业，以及 #1013 探针的结果。
2. 按上面 #1015 的打回意见修专家，跑新框的 `validate`。
3. 四题的框都定下后，各自重出高清专家视频和建库分布预览，做成一份四题合并的关卡 ①② 报告，推 Report-Transit，交给钱磊确认。
4. 钱磊确认后：建库 → 体检 → PPO → 关卡 ④ → PR 转 Ready → 更新报告（同一题只保留一份报告，原位更新）。
