> ⛔ **[SAC 审计状态声明 (L0 / 2026-12-13 0-GPU 法医预审清退)]** 本目录对应课题 `RUA-03 (ContractRUA)` 经源码法医核查与三路去壳防撞车判定 **`RED` + 致命 `Veto-1`**，正式转入 `L0_STOPPED` 冻结结案，严禁重启或投入 GPU 算力。

# RUA-03 (`ContractRUA`) 0-GPU 法医预审清退记录

- **唯一事实源状态**：`L0_STOPPED` / `FALSIFIED_STOPPED`
- **核心止损铁证**（详见 [`docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md`](../../docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md) 与 [`docs/audits/2026-12-13_icml2027_raw_A/A_l1pool.md`](../../docs/audits/2026-12-13_icml2027_raw_A/A_l1pool.md)）：
  1. **正面撞车（`RED`）**：ICLR 2027 OpenReview **`CAPSULE: Runtime Control and Hot Patching for Code-as-Policy Robotic Agents`** 已正面占领“物理效应前零动作拦截 + 源码局部热修补”生态位，叠加 `OpenRUA` (`arXiv:2610.02459`, CaP-Bench 99% 饱和) 与软件工程成熟 AST 切片流水线（`SLICEMATE`, `arXiv:2507.18957`）；
  2. **源码实查三大硬伤**：`run_pilot.py` 存在 `obj_x` vs `x` 键名 Bug 导致基线假归零；`evaluate_contract_guard` 直接用 Python 算出精确 `safe_value` 塞 Prompt 让 LLM 抄写（5 行正则 0-LLM `DryRunPatchAgent` 完全等价，触犯 `Veto-1`）；即使喂答案，自建玩具 `shift_clearance` 仍仅 `4.17%`（`66.7%` 碰撞）。
