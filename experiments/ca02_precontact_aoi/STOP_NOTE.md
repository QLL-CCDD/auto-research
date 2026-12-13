> ⛔ **[SAC 审计状态声明 (L0 / 2026-12-13 0-GPU 法医预审清退)]** 本目录对应课题 `CA-02 (Pre-Contact Idle AoI Scheduling)` 经三路去壳防撞车与五问生死筛判定 **`RED`（0-GPU 止损）**，正式转入 `L0_STOPPED` 冻结结案，严禁重启或投入 GPU 算力。

# CA-02 (`Pre-Contact Idle AoI Scheduling`) 0-GPU 防撞车与法医清退记录

- **唯一事实源状态**：`L0_STOPPED` / `FALSIFIED_STOPPED`
- **GPU 消耗**：`0.0 s`（`¥0`，0-GPU 清退）
- **核心止损铁证**（详见 [`docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md`](../../docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md)）：
  1. **三面合围致命撞车（`RED`）**：① `arXiv:2609.22587`（*React When You Need To: Event-Triggered Asynchronous Inference for VLA Policies*, 2026-09）；② OpenReview ICLR 2027 Sub `#26172`（*When to Launch Inference for Action Chunking under Latency?*）；③ `arXiv:2612.16123`（*How Far Next: Interaction-Guided Adaptive Action Chunking*, 2026-12-10）；叠加 `AAC` (`arXiv:2604.04161`) 与 `RSS 2026` *Learning Native Continuation for Action Chunking Flow Policies*；
  2. **Veto-1 与人造延迟悬崖风险**：原 Gate A 漏检 `gripper_only` 平凡对照，且依赖人造重尾延迟悬崖（高危踩 `FALS-33` 雷区）。
