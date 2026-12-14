# 合并 Position 稿（`BENCH-01 ⊕ BENCH-04`）独立双盲红队审计签字记录（G17）

- **审计日期**：`2026-12-14`
- **稿件标题**：*Position: Proxy Policy Evaluators Require Two-Sided, De-Attenuated Statistical Certification — From Simulators to Embodied World Models*
- **目标会议**：ICML 2027 Position Paper Track
- **真值指纹**：
  - `results/position_gateP1_unified_audit.json` SHA-256: `775cbd9b3ed0e65c63b2f9ec2ce04914fc5104c211bcec32240ede0d4fd3e6ce`
  - `results/position_gateP2_confounder_free_ppi.json` SHA-256: `fbdddcc8130b7a7529c04d6f83fc59820e8485493b0ceb7acbb78b3e86847678`（`l40s-1` P133 v2 环境加盐独立 RNG + 匹配-$n$ 子抽样，`7320.9s` 全量重跑）
  - `verify_manuscript_numbers.py`：`21/21 PASS`
  - `scripts/audit_preflight.py`：`0 ERROR`（正文 `7.85 <= 8.00` 页，`Impact Statement` 始于 p8，`References` 始于 p9）

## 首轮双盲红队（NO_GO）及闭环修复摘要

| 编号 | 级别 | 首轮检出硬伤 | 实质性修复与验证 |
|---|---|---|---|
| P0-1 | P0 | `q025`（双侧 95% CI 下界 / 单侧 $\alpha{=}0.025$）在文中混写为单侧 $p<0.05$，致 Table 4 #2/#4/#16/#27 自相矛盾；WorldGym 17-task 仅报 Plug-in | 重跑 Gate P1 统一口径为双侧 95% CI 下界（`verdicts_two_sided_ci95_lower_alpha025` + `holm_fwer_025_genuine_failures`），并行披露单侧 $\alpha{=}0.05$ 与 19 非嵌套全量面板（11/19 FAIL），补算 WorldGym 17-task `Bin(10)`（$p{=}0.041$ 边界）与 `Bin(20)`（$p{=}0.002$ FAIL）双网格 Louis-EB |
| P0-2 | P0 | Gate P2 用 `tau@128` 对比 `null@10`，产生 Square 3 个代理 `ABOVE_ORACLE_CI95` 伪影并高估掩盖率 | 改用 128-trial 真实矩阵 200 次无放回匹配-$n$（$n\in\{10,20,40\}$）`Louis-EB` 子抽样，实测 $n{=}10$ 平均检出功效 `24.1%`（平均 `75.9%` 掩盖），全预算上尾率 `<= 4.5%` |
| P0-3 | P0 | Gate P2 v1 `ep_rngs` 未加环境盐值，致 `Obs+Act` 与 `real_target_gt` 共享外生噪声流，反常抬高 $\rho_{\mathrm{trial}}$ 与 PPI++ | 新增 SHA-256 环境加盐 `make_env_episode_rng`（U6 `|r|=0.0101`）并在 `l40s-1` 全量重跑 P133 v2；全 15 格 Oracle $\rho_{\mathrm{trial}}\in[0.009, 0.175]$，135/135 固定 PPI $<1.00\times$，自适应 PPI++ 全面停滞于 `0.92x-1.01x` |
| P1-1..5 | P1 | Scope 归属划界、SureSim 去稻草人化与对称覆盖率、Prop. 1/2 数学假设与符号冲突（$R_k$ / $\kappa_J$）、eRank/代码枚举/僵尸 bib 清理 | 全部修复并通过二次双路核验（74/74 bib 1:1 匹配，`novelty_audit_log.json` 0 残留，Table 6 对称披露 Classical Real-Only 与 PPI++ 95% Wald 覆盖率） |

## 二次独立红队复审签字结论

| 独立红队子代理 | 对话 ID | 审计维度 | 剩余问题 | 最终裁决 |
|---|---|---|---|---|
| 独立红队审计官 A | `401ab957-2fbf-406e-aff3-249f86227e49` | 数学推导、代码与原始 JSON 真值（37 面板 + 15 单元格 + 18 组覆盖率逐格复算 0 误差） | `P0=0, P1=0, P2=2`（2 项 P2 已全部吸纳修毕） | **`GO`** |
| 独立红队审计官 B | `29ac3265-55fb-4668-8e3f-032370fe0963` | 立场新颖度、文献公允性、反方攻防与 ICML 规范（74/74 引用核验） | `P0=0, P1=0, P2=4`（P2-1/2/3 已吸纳修毕，P2-4 为终稿前常规 bib 润色） | **`GO`** |

**双核串联状态**：真值红队门禁（`G1–G30` + `audit_preflight.py 0 ERROR` + 双路 `GO`）已全部闭环通过，准予立即进入 `P-Accept v3.0` 标准协议离线同行锚定盲审（`G31–G32`）。
