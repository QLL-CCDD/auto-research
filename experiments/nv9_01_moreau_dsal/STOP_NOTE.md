# NV9-01 (Moreau-DSAL) Stage-0a 诚实证伪与科学止损记录

- **日期**：2026-12-15
- **最终状态**：⛔ `L0_STOPPED`（`PHYSICS_FALSIFIED_PRE_GPU` / `FAIL_NO_HEADROOM_OVER_VETO1`）
- **实证依据（Colab T4 严格 FP32，`RoboMimic NutAssemblySquare` MuJoCo 3.3.2）**：
  1. **接触力峰值证伪（双向复现 `NV6-01` 墓碑结论）**：对官方 25 条 `NutAssemblySquare` 真实示教重放并抽取 MuJoCo 全非桌面刚体接触力 `F_all95`：`expert_raw = 71.8 N`、`DSAL k=6 = 71.0 N`、`DSAL k=3 = 69.2 N`，差异不足 `4%`（`1.01×`，远低于 `2.5×` 门禁）；刚性接触冲击力峰值由撞前自由空间动量主导，恒定标量 `DSAL` 并未在 20Hz `OSC_POSE` 中诱发 `2–5×` 冲击力爆炸。
  2. **闭环 Veto-1 强对照击穿**：在 `n=50` 配对 CRN `NutAssemblySquare (delay=0)` 闭环探针中，`veto1_hermite_1step`（`SR=30.0%`, `tau99=971.0`, `FS_j95=10984.9`, `LDLJ=-18.73`）在闭环成功率、力矩率、自由空间 Jerk 与无量纲平滑度 LDLJ 四轴均已打平或反超 `oracle_flow16`（`SR=28.0%`, `tau99=1118.5`, `FS_j95=22665.6`, `LDLJ=-19.27`）；叠加 `NV4-12`（1 行速度上限即可达 `85.4% SafeSR`），说明“仅靠接触瞬间秩-1 阻尼切换修补 DSAL”无真实不可平替结构性鸿沟。
- **零浪费处置**：立即在 Stage-0a 诚实止损，省去全套 Tier-1/Main `24–32 GPUh` 算力浪费，0 停顿自动切换至备胎 **`NV9-02 (Fiber-DSAL)`**（并强制内置 `NV1-54` 3 行 `Cross-Coupled Sync PD` Veto-1 验尸护栏）。
