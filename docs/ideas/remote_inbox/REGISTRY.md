# Remote Idea 登记总表（Registry）

> 远程 Agent 每次提交新批次至 `docs/ideas/remote_inbox/YYYYMMDD_HHMM_<slug>.md` 时，在下方表格末尾追加一行，状态统一填 `NEW`。本地审阅后更新为 `REVIEWED` / `ADOPTED` / `DROPPED`。

| 提交日期 | 批次文件 | 覆盖方向 | 候选数 | 头号推荐 Idea（1 句摘要） | 提交来源 / 分支 | 状态 |
|---|---|---|---|---|---|---|
| 2026-12-25 | [20261225_1445_local_wm_rl_top4.md](./20261225_1445_local_wm_rl_top4.md) | `WM × RL × Solver × Bench` | 4 | 0-GPU 预检完成：优先 `#2 PhysCompile-JWM`（已派 `NV501-14`）、次选 `#3 SplitGrad-BMPC`（已派 `NV502-08`）、`#1` 挂撞车生死门、`#4` `STOP` | local-survey | ADOPTED_2_OF_4 |
| 2026-12-26 | [20261226_0450_batch2_wm_solver_rl.md](./20261226_0450_batch2_wm_solver_rl.md) | `Non-JEPA WM × Solver × RL` | 5 | 0-GPU 预检 5 进 1 严选：`PG-InfoCatWM`（原 `Synoptic-CatWM`）过关修订并直投 `im-jepawm`；其余 4 题（`LevArea-SSM`/`ReSweep-DiffMPC`/`AdvDebias-MPPI`/`ProgStrat-SAC`）0-GPU 止损 `STOP` | local-survey | PRECHECK_DONE |
| 2026-12-26 | [20261226_0515_batch2b_backup_trio.md](./20261226_0515_batch2b_backup_trio.md) | `WM Plasticity × DiffPhys × MPPI` | 3 | 0-GPU 预检 3 进 1：`FoldGraft-WM`（原 `NullGraft-WM` 重构）作高 UTD 有条件储备投递 `im-jepawm`（前置零方法病理门禁）；`Stein-JVP DMO` / `QCV-MPPI` 0-GPU 止损 `STOP` | local-survey | PRECHECK_DONE |
