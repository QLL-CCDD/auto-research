# 补充：电饭煲系列主管转来的 ForgeCAD 资产踩坑清单 + 词表编号分配

电饭煲用的是同一来源（ForgeCAD SimReady）、同一种结构的资产，下面这些坑大概率我们也会碰上。

1. **嵌套刚体加 `!resetXformStack!` 会让点云飞点**。电饭煲 5 道题全中，RL 结果全部作废重训。
   - 原因：子连杆嵌在根连杆下面，而且带 `resetXformStack`，采点云时这些子网格不随 env 平移，点会落到几米到几十米外。
   - 修法：cherry-pick #1098（`qll-ccdd/e20-r1024-nested-link-points` @ `f2bac325`）。
   - 自查：看第 0 帧 `obs["points"]`，不能有绝对值超过几米的点。
   - 如果把某个部件拍平成静态刚体用，#1098 管不到，要在烘焙时去掉子件的 `resetXformStack`，不然碰撞体在非原点的 env 里也不跟着平移。
2. **铰接体自碰撞**：USD 里没写 `physxArticulation:enabledSelfCollisions`，PhysX 默认开着，按键会被重叠的碰撞体卡住。在根连杆加 `PhysxArticulationAPI`，设成 false。
3. **嵌套刚体缺 `resetXformStack` 时，Isaac 读不出关节**。修法见 #1075 的资产配方。
4. **`articulation.parts.*.pos` 按连杆自身坐标系解释**，不是物体根坐标。
5. **C15 撤离阈值**：用指尖高度或手指无接触来判；或者把阈值设成大于「最大开口一半 + 10 cm」，电饭煲用的是 13.5–15.5 cm。
6. **`latch_interlock` 的扩展**（#1075）：
   - 已经有米制阈值、单向扭簧、全开卡持；
   - `reset()` 判断「门本来就开着」时要留 0.5° 容差，否则零动作下锁会自己弹开。
7. **瞬时按键题要加指示灯**：用 `switch_state` 的 `indicator`，在面板显示屏的真实位置放点组。不加的话，无记忆策略分不清自己按过没有。
8. **接触缓冲**：接触点多的话，1024 env 会撑爆接触缓冲，要先估一下每个 env 的接触点数。

**词表编号**，由我统一分配，只用下面这些，不要另占：
- objects：`microwave` = 85，`bowl` = 86（碗），87 预留给 #1015 的启动键部件（需要的话再用）。82–84 已被电饭煲占用。
- interactions：`press_button` = 24（main 已有，#1015 直接复用），`open_door` = 30（#1010），`close_door` = 32（#1013），#1011 放碗先看 main 上的 `bimanual_place` = 9 能不能用，不能用就报给我。

这些编号我只查过远端各分支的 vocab，没有确认全仓库都不冲突。开 PR 前再对一下最新的 `origin/main`，有冲突就报给我。
