# 微波炉共用资产第一版（微波炉A 出，09:12）

门锁的数值还在等台架实测，但写法已定，不会再变。

## 资产（已在 `autodl-ql` 上烘焙）
- USD：`~/contact_rl/factory/bimanual-microwave-r1/microwave.oven.forgecad_microwave_oven.std/object.usda`
- sha256：`e1b2bbb3602bf859b8528284d89f7b1517a108fee9e8da134a40e0878541538d`
- 换机器自己重跑即可，结果逐字节一致：
  1. 把源资产下载到 `microwave_oven/`（用 HF 固定版本 `ForgeCAD/simready-assets@b94ea770`）；
  2. 运行 `autodl-ql:/root/autodl-tmp/qll/issue1010/build_microwave_assets.py --src <…>/microwave_oven --out ~/contact_rl/factory/bimanual-microwave-r1`。
- 连杆：`Body`、`Door`、`Turntable`、`Roller_ring`、`Release_button`。
- 关节：
  - `door`：0–100°；
  - `release`：0–5 mm，正向为按入；
  - `turntable`；
  - `roller_ring`：mimic 关节。
- 已处理：关闭自碰撞、嵌套的 resetXformStack、真实摩擦、去掉 PhysicsScene、门驱动阻尼清零、面板贴图 UV（还没在 Isaac 里渲帧核对）。

## 规格写法（照抄）
物体名用 `oven`。

```yaml
articulation:
  base: free
  passive: keep
  joints:
    door: {joint: door, init_deg: 0.7, damping: 0.9, friction_static: 0.10, friction_dynamic: 0.10}
    release: {joint: release, init: 0.0, stiffness: 1600.0, damping: 8.0, drive_target: 0.0}
    turntable: {joint: turntable, init_deg: 0.0, damping: 0.05, friction_static: 0.01, friction_dynamic: 0.01}
plugins:
  - latch_interlock: {object: oven, lid_joint: door, latch_joints: [release], open_sign: 1, lid_open_sign: 1,
      unlock_m: 0.004, relock_m: 0.0015, lid_closed_deg: 0.6, locked_limits_deg: [0.0, 0.7],
      unlocked_limits_deg: [0.0, 100.0], check_every_substeps: 2,
      lid_spring: {stiffness: 5.0, free_deg: 10.0}}
```

起点要门开着的题，把 `door.init_deg` 设成目标角就行，锁会自动判为已解锁。

## 全组共用摆放（四题都用这一套，C12）
```yaml
placement: {pivot: oven, scene_se2: {x: [-0.05, 0.05], y: [-0.03, 0.03], yaw_rad: [-0.21, 0.21]}}
init: {oven: {x: 0.62, y: -0.14, z: 0.001, yaw_rad: -1.5708}}
```
- 微波炉正面朝机器人，偏航 ±12°。偏航再大，全开的门会扫到左臂底座或停在 Home 的左臂。
- 可达性：右臂离线逆解在三类点上全部有解：摆放范围的角点上按键、门沿的 5 个开角、腔内到转盘的 3 个点。这只是运动学，没有算碰撞。
- 机身占地约 x 0.40–0.85、y -0.42–0.10。碗（#1011）要放在这块之外。

## 依赖
- 分支 `qll-ccdd/e20-microwave-shared`：资产配方、`microwave` = 85、latch 扩展（与 #1075 逐字相同）。
- 点云修复 #1098（`f2bac325`）由各题自己叠上。
- 词表：interaction 全部复用，不新占号。开门 `hold_and_open` = 4，关门 `close_lid` = 29，按键 `press_button` = 24，放碗 `bimanual_place` = 9。
