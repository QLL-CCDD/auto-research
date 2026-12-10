## 共同背景（四个子对话都一样）

我是微波炉系列的领导对话，替钱磊（`qlei34151@gmail.com`，GitHub `QLL-CCDD`）领导这一组：#1010 开门 → #1011 放碗 → #1013 关门 → #1015 按启动键，四题共用同一台微波炉资产，后一题起点摆成前一题完成后的状态（C12）。钱磊原话：「做这一组任务，能并行推进的地方都并行推进」「记得排队，不要导致算力崩盘」「记得有的求解器/模块可以复用，提高效率」。

附件 `prompt1-钱磊执行规范.txt` 是他的标准执行规范（Prompt 1：经验分支 `origin/ql-2arm-experience` 四层必读、算力选机、建库/RL/汇报红线），照它执行。先读仓库 `AGENTS.md` 和 `docs/new-task.md`。

**资产（我已选定）**：ForgeCAD SimReady `microwave_oven`，HF dataset `ForgeCAD/simready-assets@b94ea770666b6c0f82e09a78e9fcb375b223e3b1`，目录 `microwave_oven/simready_usd/`（CC-BY-4.0，与电饭煲同源）。自带：门 `door` 转动关节 0–100°（门 1.5 kg）、面板右下开门键 `release` 移动关节 0–5 mm（弹簧 1600 N/m）、转盘 `turntable`（玻璃盘 0.82 kg，有 mimic 的 roller_ring）、机身 10.6 kg。启动键等按键只是面板贴图，没有关节。资产按钮弹门式（没有外凸拉手）。

**必须复用的现成模块（不要重造）**：
- 资产烘焙与登记：照电饭煲 Draft PR #1075（分支 `qll-ccdd/e20-rice-cooker-shared`）的做法——`configs/assets/bimanual-rice-cooker-r1.yaml` 的写法、一次性 pxr 烘焙脚本 `build_rice_cooker_assets.py`（在 `autodl-ql:/root/autodl-tmp/qll/issue1022/` 一带）、`data/registry/asset-sources.yaml`、`THIRD_PARTY.md`。
- 门锁：电饭煲开盖/盖盖用的 `latch_interlock_bimanual` 扩展（#1075，按键解锁、扣合、锁止都已验证，修过「重置时读数略超上限被误判解锁」的 0.5° 容差 bug，提交 `abf02ab3`）。微波炉「按开门键→门弹开一点→拉开 / 推门扣合」机构与电饭煲「按开盖键→盖弹起 / 压盖扣上」同构，**首选它**。issue 定案里写的 `snap_latch`（#848）是拉手式门钩，按钮弹门式资产下作为备选；若你认定 latch_interlock 不适配，把理由报给我决定。
- 点云修复 #1098（`qll-ccdd/e20-r1024-nested-link-points`）：嵌套且带重置变换栈的子刚体点云混入世界坐标——微波炉门/转盘/按键同样是嵌套子刚体，**开发时必须叠上**，并自查最远点云点 < 1 m。
- 按键开关状态 `switch_state`（#1074）和 #1024 的面板指示灯观测（`qll-ccdd/e20-r1024-press-cook-key`，#1079）。
- 电饭煲系列踩过的坑（直接避开）：C15 撤离判据只看 TCP 会被「张爪横贴」钻空子——撤离要看两指指尖/无接触；`parts` 坐标按连杆自身坐标系解释；锅+内胆每环境 ~800 接触点，1024 env 撑爆接触缓冲；建库必须 `--augment_held_frac 0.0`；训练内评测与独立评测要对得上（同 env 数、同补丁）。
- 词表编号（vocab）由我统一分配，开 PR 前问我，别自己占号撞车。

**算力纪律（硬）**：四台机器（`autodl-ql`、`autodl-ql-2`、`l40s-ql`、`a100-ql`）现在都满载、排着队。所有 GPU 作业（validate 除 `--static_only` 外、建库、PPO、评测、渲染）**一律走 `qll_gpu_queue.py submit --mode mps`**，禁止 nohup 裸起、禁止在 `usc-jhy` 上跑任何仿真。微波炉组四题合计同时最多 4 个 GPU 作业：每题同一时刻最多 1 个在跑；PPO 只开 1 条主线，对照线先问我。渲染只投 `autodl-ql-2`（`autodl-ql` 驱动 595 跑 PathTracing 必崩）。停作业只按自己的 PID / 队列 job id，禁 pkill/killall。排班总控对话「过夜GPU排班接力执行」负责四台队列，不要动别人的作业。

**人工关卡**：钱磊这次没有豁免两道建库前关卡。专家过 85% 后，出高清专家视频（按规范 960×720、PathTracing、crf 16–18）推 `QLL-CCDD/Report-Transit` 报告 + 秒级建库分布预览图，报给我；**我拿去给钱磊确认之前不要开建库**。等确认期间可以做不占 GPU 的事（PR 正文、报告框架、Run 登记）。

**PR**：每题一个 Draft PR，标题前缀 `[WIP / 完善中，暂勿合并或拆分]`，基于最新 `origin/main`；共用资产和门锁扩展只放资产对话的共用 PR，其他题写「依赖 #<共用PR>」。作者 `Lei Qian <qianlei2024@shanghaitech.edu.cn>`，gh 用隔离 token：`GH_CONFIG_DIR=/home/Jiahuiyu/.config/gh gh auth token --user QLL-CCDD` 取出后只放进 `GH_TOKEN` 子 shell，禁 `gh auth switch`。未授权不建 Issue。

**完成标准**：专家宽域成功率 ≥85%（`result.json` 的 `accepted=true`，多种子，并给随机动作 0% 的禁行项对照）→ 关卡确认 → 8k–10k 干净库 + `check_bank_health.py` → PPO 到 D0（完整起点）> 90% 即停 → Gate ④ → Draft PR + 报告。连续 2 次巡检无净提升就停续训并诊断。

**向我汇报**：每个里程碑报一次，结论和证据分开写（`result.json` 路径、机器上的 run 目录、提交号）。要放弃某部分、改判据/摆放范围、改资产、或需要人决定的，写成提案给我定，不要自己收窄，也不要直接问人。不要等我回复时空转，能并行的事先做。
