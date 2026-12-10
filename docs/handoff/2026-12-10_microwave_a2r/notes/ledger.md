# 微波炉系列 ledger（领导：本对话）

## 目标与度量
钱磊 2026-12-10：微波炉同组 #1010 开门 → #1011 放碗 → #1013 关门 → #1015 按启动键，能并行就并行；记得排队别让算力崩盘；可复用的求解器/模块要复用。
度量：每题 专家宽域 ≥85%（result.json accepted）→ 建库 → PPO D0/Fixed-200 >90% → Gate④ → Draft PR + Report-Transit 报告。

## 规则（原话/记忆）
- 记得排队，不要导致算力崩盘 → 全部走 qll_gpu_queue；组内同时 ≤4 GPU 作业，PPO 每题 1 条，空槽才加对照
- 专家宽域 ≥85% 即收口，不钻牛角尖
- 建库前双人工关卡（资产报告+分布预览）—— 本次用户未豁免，需用户确认
- D0>90% 停训转验收；连续 2 次无净提升停续
- 新 PR Draft + [WIP / 完善中，暂勿合并或拆分]；插件各自一个 PR
- 未授权禁建 Issue

## 方向
- A 资产入库 + 门锁(latch_interlock) + #1010 开门：进行中 chat:c-43c35e50bc (CHAT/1796893157.051000)
- B #1013 关门：进行中 chat:c-f914177b10 (CHAT/1796893165.098000)，等 A 资产
- C #1011 放碗：进行中 chat:c-ed1f7a51b8 (CHAT/1796893172.902000)，等 A 资产
- D #1015 启动键：进行中 chat:c-3d1528c511 (CHAT/1796893181.687000)，等 A 资产
- 每题 done = 专家≥85% accepted + 用户过关卡 + 库 + PPO D0>90% + Gate④ + Draft PR + 报告

## 决策
- 资产：ForgeCAD/simready-assets@b94ea770 microwave_oven（CC-BY-4.0），门 0–100°/1.5kg，开门键 prismatic 5mm，转盘；启动键仅贴图
- 门型：资产是按钮弹门式 → #1010 用 按开门键→门弹开→拉开；门锁复用 latch_interlock_bimanual（#1075 电饭煲已验证的「按键解锁」），不是 issue 定案写的 snap_latch（那是拉手式）。用户可改
- #1015 在面板启动键贴图位置补移动关节按键（同 #1024 先例）
- 子对话模型 claude-sonnet-5-5（同电饭煲先例）

- vocab（09:13 修正，B 指出 interactions capacity=32、32 非法）：interactions 不新占号，全部复用 —— 开门 hold_and_open=4(main，#1018 同)，关门 close_lid=29(#1076 定义为 push sprung hinged lid shut until latch catches)，按键 press_button=24(#1079)，放碗 bimanual_place=9(main)；objects microwave 85 / bowl 86 / 87 预留
- 关卡①②用户未豁免：子对话出报告+预览后由我汇总给用户确认
- 已通知排班总控 CHAT/1796860242.188000

- 09:06 D 发现贴图 UV 坏（离线还原，未渲染核实）→ 转 A 修并渲帧核对；D 做增量批次 bimanual-microwave-start-r1；摆放分布全组由 A 定（D 的 ±45° 偏航未采纳）

- 09:26 门锁签名 A 实测通过（我核 bench1.json 一致）；共用 PR #1102（头 cd9e1bfd0，含 arm_hand_above）；C15 全组 arm_hand_above + 朝外法向 frame；#1010 frame 用门内面、去张爪项（同意）；B 提案2/3 同意

- 建库阶段坑：判据节点结构改动后旧库必须重建，禁 --skip_hash_check 复用（#1019 静默训坏）

- 11:07 共用摆放定方案 a（C2 0.159/0.175）；C 碗范围放宽采纳；C13 覆盖确认 = 关卡②用户确认时一并记 D-<n>（new-task.md §248）
- 驳回：C「C2 只在 PR 写明」；D「门关节锁死」

- 11:54 用户驳回 #1015 关卡②：「随机化范围不够，扩大再建」→ 四题按各自门状态取最大范围（widen.md），v2 不再是上限

- 12:09 撤回我自己加的「后题框包含前题框」（C12 原文只要求物体状态，new-task.md:89）；各题框独立。#1010 大框 x .56–.80 y −.56…−.20 偏航 −142…−112（v2 的 14×）

- 12:30 D 想退回 c4c6cd71e（v4 大框 91.1% FAIL）：我拆了失败点：22 个 timeout/done 在近侧、偏航 <−114°，是专家或判据问题；12 个 approach/press 在远右角、偏航 >−72°，是真的够不着。让 D 修第 1 类，再试 x .50–.82 y −.50…+.04 偏航 −135…−60（v4 子样本 95.8%，面积 1.8×）

## 驳回记录
