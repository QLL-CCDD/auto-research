> 📌 **[SAC 审计状态声明]** 本目录对应课题 `RUA-02`（PhyType-RUA (物理精度类型系统 UncertainArray)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — RUA-02 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `STOPPED_CLEANLY`
- **终审裁决**：⛔ L0 诚实证伪止损（P78/P79 4B 40.7% / 8B 63.9% << 0-LLM 89.8%）
- **核心实测/证伪证据**：108 组零特权真 RGB-D 双基座终检: Qwen3-4B 40.7% / Qwen3-8B 63.9% 均显著落后于 0-LLM analytic_orth_oracle 89.8% (-25.9 pp, p=1e-6) 与 fixed_orth_2_view 83.3%
- **红线/复盘摘要**：剥除 Prompt 闭式公式喂饭与特权后，开源 LLM 口算连续 3D 正交浮点坐标显著逊于 0-LLM 解析几何与固定正交双视角
- **处置说明**：已诚实止损结题并入 FALSIFICATION_LESSONS.md，严禁重启耗卡
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
