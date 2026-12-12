# 接力提示词：a2r 微波炉同组四题（#1010 开门 / #1011 放碗 / #1013 关门 / #1015 按启动键）

> 给任何 Agent（Antigravity、Codex、Claude Code 等）用的接力提示词，不依赖 still.fail。整份复制给新会话即可。
> **最终状态截至 2026-12-11 17:30 UTC**（原 still.fail station 关闭前）。本目录下 `chats/` 是 6 个对话（主管 + A/B/C/D + C2）全程的消息导出，`chats/early-with-letters/` 是 12-10 12:40 前带主管与子对话往来信件的版本；`notes/` 是主管下发的规矩文件和决策账本 `ledger.md`；`tools/` 是各子对话写的扫描、探针、渲染、建库预览脚本（原在 station 本地，没入 a2r 仓库）。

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

## 代码与 PR（都已推到 `Shiki42/a2r`，2026-12-11 核对过本地无未推提交）
| 题 | 分支 | 头提交 | PR |
|---|---|---|---|
| 共用：资产、门锁 `latch_interlock`、撤离判据 `arm_hand_above` | `qll-ccdd/e20-microwave-shared` | `79f7fb5e7` | #1102（Draft） |
| `switch_state` 按键状态量（#1024 / #1015 共用） | `qll-ccdd/e20-r1024-switch-state` | `d0981f001` | #1074（**已合入**） |
| #1010 开门（A） | `qll-ccdd/e20-r1010-open-microwave-door` | `846dcd387` | #1126（Draft） |
| #1013 关门（B） | `qll-ccdd/e20-r1013-close-microwave-door` | `076aa238c` | #1124（Draft） |
| #1011 放碗（C） | `qll-ccdd/e20-r1011-bowl-in-microwave` | `3faa3f5fd` | #1107（Draft） |
| #1015 按启动键（D） | `qll-ccdd/e20-r1015-press-microwave-start` | `a3af9c9a1` | #1105（Draft） |

各 PR 正文已在 2026-12-11 更新到最终状态：验收数据、报告链接、「豁免与偏离」、证据路径、下一步。

## 最终状态：四题都停在关卡 ①②，等钱磊确认（确认前不建库）
| 题 | 摆放框（已按「扩大再建」扩过） | 专家验收 | 关卡 ② 材料 |
|---|---|---|---|
| #1010 开门 | x 0.56–0.80、y −0.56…−0.20、偏航 −142°…−112°；面积约 v2 的 14 倍 | `validate_wide3` **PASS**：宽域 367/384 = 95.6%，未完成 4.43%（线 5%，只剩 2 个余量），p95 27.0 s | 报告 [微波炉开门-1010.html](https://github.com/QLL-CCDD/Report-Transit/blob/main/微波炉开门-1010.html)：2 段高清视频、热力图、建库预览 |
| #1013 关门 | x 0.78–0.90、y −0.56…−0.08、偏航 −108°…−72°，门起始 45–100°；面积 9.6 倍 | `val6` **PASS**：宽域 377/384 = 98.2%，p95 24.4 s | 报告 [微波炉关门-1013-2026-12-10.html](https://github.com/QLL-CCDD/Report-Transit/blob/main/微波炉关门-1013-2026-12-10.html)：3 段视频、三联图、摆放图。工具口径 C13 覆盖 0%（框在参考区外，往近处拉过两次都不行，原因写在 PR） |
| #1015 按启动键 | x 0.50–0.82、y −0.50…+0.04、偏航 −135°…−60°；面积约 13 倍，偏航跨度 19°→75° | `validate5b` **PASS**：宽域 380/384 = 99.0%，p95 14.4 s；C13 覆盖 0.1%→5.2% | 报告 [按微波炉启动键-建库前确认-2026-12-10.html](https://github.com/QLL-CCDD/Report-Transit/blob/main/按微波炉启动键-建库前确认-2026-12-10.html)：3 段视频、建库预览 |
| #1011 放碗 | 炉偏航 −120°…−90°；碗框远端收到 y −0.64，碗心离炉前沿约 2 cm | `validate_v11` 判 FAIL：宽域成功/可行 90.3%（232/257），只有「未完成 ≤ 5%」没过（实际 9.7%）。主管已按「宽域 ≥ 85% 收口、两次摆动即停」收口，FAIL 和三处收窄的数据写在 PR #1107「豁免与偏离」 | **还没做**：高清视频、建库预览、C13 覆盖、单题报告（做法见 PR #1107「未解决项」） |

证据位置：
- #1010：`autodl-ql-2:/root/autodl-tmp/qll/issue1010/runs/validate_wide3/`、`hd3/`
- #1013：`autodl-ql:/root/autodl-tmp/qll/issue1013/runs/val6/`、`val7/`；渲染在 `autodl-ql-2:/root/autodl-tmp/qll/issue1013/runs/render2/`
- #1015：`autodl-ql:/root/autodl-tmp/qll/issue1015/runs/validate5b/`；渲染在 `autodl-ql-2:/root/autodl-tmp/qll/issue1015/runs/render_v5/`
- #1011：`a100-ql:/home/ma-user/work/qll/issue1011/runs/validate_v11/`（含 `gate2_traces.pt`）。`autodl-ql` / `autodl-ql-2` 上的 `issue1011/a2r` 只是空壳，要先放上 `3faa3f5fd` 的代码。A100 的 GPU2 报过 CUDA bad state，别往上投。
- 2026-12-11 17:30 核对：`autodl-ql` 队列里没有微波炉组的作业在跑。

要钱磊定的事（一次问完）：
1. 四题关卡 ①②：资产（#1102 共用资产，#1015 补的 START 按键）、专家视频、建库分布（8000 行，`aug=0.0`）。
2. C13 覆盖偏窄的决定号：门要扫得开，机身原点就得离底座约 0.6 m，四题都受影响，#1013 为 0%。
3. #1011 带 FAIL 收口，以及 `validate.py` 的 incomplete 判据（等价于成功/可行 ≥ 95%）与 `docs/new-task.md` T12（≥ 90%）口径不一致。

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
1. 补完 #1011 的关卡 ② 材料（见 PR #1107「未解决项」），推 Report-Transit 的 `微波炉放碗-1011.html`，登记 README。
2. 把四份报告一起交给钱磊，过关卡 ①②（含 C13 决定号）。**他确认之前禁止建库。**
3. 确认后，每题各自：建库 8000 行（`aug=0.0`）→ `check_bank_health.py` 体检 → PPO 单主线（双臂冷启必显式加 `--fail_penalty 0.0 --train_no_fail_types reach`），D0 > 90% 立即停；连续 2 次检测摆动、没有净提升也立即停 → 关卡 ④ → PR 转 Ready → 原位更新同一份报告。
4. 共用 PR #1102 与各题 PR 的合入顺序由维护者定；不 merge，不建未经授权的 Issue。
