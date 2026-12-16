# NV1-60 止损结案说明（STOP_NOTE）

- **课题编号**：`NV1-60`（`experiments/nv1_aniso_contact_push_rl`）
- **结案状态**：`L0_FALSIFIED`（`GATE0_FLOOR_DEADZONE` + `VETO1_TRIVIAL_BEATEN`）
- **结案时间**：2026-12-15

## 两阶段实测证据

### 1. 载体一：`Gymnasium MuJoCo Pusher-v5`（3D 7-DoF 关节力矩臂，Colab Tesla T4，strict FP32，`80k` 步 × `n = 60`）
前 3 臂实测结果（30 分钟巡检及时止损，避免浪费最后一臂算力）：
- `O0_nominal_iso_sac`（标称原版 `Pusher-v5`）：**`SR = 8.3%`**（`dist = 0.234 m`, `ret = -34.4`, `wall = 592.5 s`）
- `O1_oracle_aniso_sac`（特权 3D + 各向异性 Seam）：**`SR = 3.3%`**（`drop = 25.0%`, `seam = 20.0%`, `dist = 0.252 m`, `ret = -41.3`, `wall = 602.5 s`）
- `B1_blind_dr_sac`（无记忆 23D）：**`SR = 1.7%`**（`drop = 30.0%`, `seam = 25.0%`, `dist = 0.257 m`, `ret = -40.8`, `wall = 586.5 s`）

**诊断**：7-DoF 关节力矩 `Pusher-v5` 在 `80k` 步下连标称 `O0` 仅达 `8.3% SR`，远低于 `oracle_sr >= 0.60` 门槛，落入 `GATE0_FLOOR_DEADZONE`。

### 2. 载体二（0-GPU Veto-1 验尸）：`MetaWorld` 3D 7-DoF Sawyer（`plate-slide-v3` / `push-v3`）
- `plate-slide-v3`：圆盘位于实体木槽 `puck_channel` 内，官方 `SawyerPlateSlideV3Policy` 在全档位下均达 `100.0% SR`；
- `push-v3`（6-DoF 自由物体 `objjoint`, `m = 0.75 kg`, 锁爪禁止抓举）：仅 15 行无记忆末端闭环直线推滑 PD（`BLIND_STRAIGHT_PD`, Veto-1）在标称与全档位各向异性 Seam（`gt = 0.35 / 0.80 / 1.50`）下均直接打出 **`87.5%–95.8% SR`**（`mean_max_lat <= 0.0205 m`）。

**根因结论**：在末端位置伺服刚性机械臂（Mocap/OSC）直接推滑接触中，高刚度闭环位置反馈会通过结构反力强行压制桌面各向异性侧滑偏转，导致 15 行无记忆直推 PD 即可打穿 `~90%+`，触发 `VETO1_TRIVIAL_BEATEN`。按 Gate-0 铁律零恋战诚实止损。
