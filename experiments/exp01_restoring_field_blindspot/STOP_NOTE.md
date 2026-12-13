> ⛔ **[SAC 审计状态声明 (L0 / FALS-15 + 2026-12-13 0-GPU 查重双柱齐撞)]** 本目录对应课题 `VAL-01 (v-CTRC + TRS，含源头 REF-01)` 已在三路查重中确认**双核心支柱均正面撞车 2026 真文献（`RED`）**且前期 34h L40S 实测触顶（`FALS-15`），正式由 `L2` 暂停降级为 `L0_STOPPED` 冻结结案，严禁再投入 GPU 算力。

# VAL-01 (`v-CTRC + TRS`) 0-GPU 防撞车与实证触顶结案记录

- **唯一事实源状态**：`L0_STOPPED` / `FALSIFIED_STOPPED`
- **核心止损铁证**（详见 [`docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md`](../../docs/audits/2026-12-13_0gpu_inventory_and_precheck_audit.md) 与 [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md) `FALS-15`）：
  1. **双柱齐撞 2026 真文献（`RED`）**：训练端法向收缩流匹配正面撞车 **`MSFM` (`arXiv:2609.35454`, 2026-09, 已在 Push-T 与 RoboMimic Square 验证)** + **`CDPs` (`arXiv:2601.01003`, ICLR 2026)**；离线无仿真选模正面撞车 **`RACE` (`arXiv:2611.05838`, 2026-11)**；
  2. **实证触顶与理论倒挂**：3D 5-seed 主表 `flow_vctrc_sep` 仅 `+2.5 pp (t=0.916 n.s.)` 且输给理论证伪项 `mid_bad`；`P72` 真 RGB 外力仅 `+0.84 pp (EEF40N -10 pp)`；`DRG` 离线选模剔除崩溃稻草人 `mlp_iso_jac` 后在 `Can` 上跌至 `-0.64`。
