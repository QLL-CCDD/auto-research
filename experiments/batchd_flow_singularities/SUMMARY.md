> ⛔ [SAC 法医止损声明] 本目录对应 `BD-01`（`CHAIN-D1/D2: Dissipative-Flow-QP & Bifurcation-Hysteresis`），已于 0-GPU 逐行源码审计阶段被 SAC 拦截清退并归档入 `docs/FALSIFICATION_LESSONS.md`（`FALS-27`），L40S GPU 消耗 `0.0s`（`¥0`），严禁重启或重新入队上卡。

# BD-01 (`CHAIN-D1 / CHAIN-D2`) 0-GPU 代码审计止损归档摘要（`FALS-27`）

- **最终定级**：`⛔ L0_FALSIFIED`（`STOP_CODE_AUDIT_FALS27`，0 秒 GPU 消耗）
- **SAC 法医拦截根因**：
  1. **触犯启发式推理期补丁禁区（`P4`）**：`SingularityFlowController` 堆叠多达 8–9 个手工经验阈值与状态机开关（滑窗步数、位移阈值、夹爪阈值、受阻传递比阈值、承诺周期数、迟滞权重、耗散上限与流增益），违背 `T1_THEORY_ZERO_TRAIN` 零魔术超参准则；
  2. **Gate A2 门槛放水与强基线缺失**：源码在 `Gate A2` 仅要求对同频 `Veto-1` 对照 `> 0.0 pp`（未满足 `>= +7.0 pp` 统计显著硬门槛），且未将 `veto1_highfreq_h1` 纳入 `Gate A2` 与全量 `MT50` 必过硬门槛。
- **保留的合规 0-GPU 诊断记录**：`results/gate_a0_0gpu_phenomenon_audit.json` 与 `results/summary_gate_a0_0gpu.md` 仅作为历史 `P90/P91/Idea06` JSON 的只读描述性统计留存，不作任何方法胜绩宣称。
