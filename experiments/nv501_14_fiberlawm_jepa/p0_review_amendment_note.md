# NV501-14（FiberLAWM-JEPA）独立空白外审（`cid=454c0d46`）5 项硬修正与 Stage-0a `baseline_once` 实施细则

独立空白 `gemini-4-neon-high` 六维外审（`cid=454c0d46-e8d9-47a7-8cb1-9014ad1ec183`）给出 **`Decision: baseline_once`**，精准锁定 5 项必须落入 Stage-0a 预探针及后续 Stage-0b 的硬数学/文献/对照修正（严禁绕过）：

1. **Stage-0a 有限学习预探针（约 `3.0–3.5 GPUh`，严格位于已签 `6.0 GPUh` 授权内）——四项生死核验**：
   - 载体：`seohongpark/ogbench` 官方原生 `64×64` `visual-cube-single-play-v0.npz`（严格读取预冻结 `fiberlawm_seed_partition.json` 的 32 `probe_seeds=[14101..14132]`，严禁触碰 60 `holdout_seeds`；协议为过滤 $d_0 \le 0.04\text{ m}$ 的中短偏移 `offset=25–40`，严禁 `ngc_100`）；全臂统一 `64×64` + `patch_size=8` + strict FP32 (`allow_tf32=False`)。
   - **核验 ①（半监督余量存在性）**：同场实测 `100% Oracle LeWM` vs `5% Scratch` & `1% Scratch`（注意 5% = 50,000 步可能不弱，必测 `1%` = 10,000 步 / `2%` = 20,000 步）及 **跨范式最强未测基线 `V-JEPA 2-AC 范式（Action-Free Pretrained Encoder + 1%/5% Direct Action Predictor）`**。须满足：`100% Oracle >= 50%` 且在选定标注率（`1%` 或 `2%` 或 `5%`）下相对 `Scratch` 与 `Pretrained Encoder + Direct Predictor` **均保留 `>= 15–20 pp` 清晰余量**。
   - **核验 ②（`T=1` vs `T=3` 时序历史捷径与无动作 IDM 健康度）**：因真实 `OGBench` 动作 lag-1 自相关高达 `0.87–0.96`，Stage-0a 必须实测并对比 **`T=1` vs `T=3` 无动作预训练 IDM**，用线性探针输出潜动作 $u_t$ 对真动作 $a_t$、动作差分 $\Delta a_t = a_t - a_{t-1}$、方块接触位移 $\Delta p_{\text{cube}}$ 的解码 $R^2$，以及**纯状态自主漂移残留 $R^2(s_t \to u_t)$**！
   - **强制止损/转向门**：若 `100% Oracle < 50%`、或 `Pretrained Encoder + Direct Predictor` 在 `1%` 已逼近 Oracle（余量 `< 10 pp`）、或 `T=1` 与 `T=3` 的无动作 IDM 均无法保留 `64×64` 方块接触信号，立即回报科学结果以触发 `stop` / `pivot`，绝不空耗 Stage-0b 算力！

2. **数学架构锁定与 Hooker (2007) 对偶条件（已由新增公平重算版 `verify_0gpu_fiber_anova_v2_fair.json` 双体制证实）**：
   - **锁定纯控制仿射线性基** $\tilde{a}(a) = a - \bar{a}_{\mathcal{U}}$（严禁引入非线性 MLP $\psi_a(a)$，防止其通过在支持锥输出常数 $+c$ 绕过均匀零均值约束偷偷复活 $f_S(s)$）；
   - **对偶前置条件（已 0-GPU 双体制实证）**：重算公平 0-GPU 显微镜（等差异正则 `lam in {1, 5, 20}` + 全基线加线性动作跳连）严格证实：① 当自主漂移被 FDM 吸收（`zero_drift`）时，`ResFiber` 在**全部三档等正则**下均清零 `Short=0.00000` 并全面超越等正则 `Affine+Drift`（`MPC 0.0716 vs 0.0875`, `MPCc 0.0792 vs 0.1002`）与 `Naive Concat+LinearSkip`（`0.1050`）；② 当 IDM 残留非零自主漂移 $d_{\text{auto}}(s)\neq 0$（`nonzero_drift`）时，Hooker 后门 $\Delta G(s)\mu_\beta(s)$ 会反转反事实符号导致 `ResFiber` 劣于 `Affine+Drift`（`0.1457 vs 0.0913`）。因此无动作预训练期必须显式令 FDM 吸收自主漂移并监控压低 $R^2(s_t \to u_t)$！

3. **Stage-0b 公平强基线补齐与归因剥离（过 Stage-0a 后生效）**：
   - 修正文献边界：`LAWM in the Wild (2601.05230)` Sec. A 已含状态条件 `Self-Attn(s) + Cross-Attn(a, s)` 控制器，Stage-0b 须纳入 **`LAWM-Wild Cross-Attn` 控制器** 公平对决；
   - 全部状态条件对照（`Naive Concat+LinearSkip`、`Affine+Drift b(s)`）均须施加与 `FiberLAWM` **完全相等的差异权重衰减与谱范数约束**；
   - **单变量剥离 `ACA (2610.04539)` 反事实边际损失**：`FiberLAWM` 必须报告「不含 CF Margin（纯零捷径控制纤维）」与「含 CF Margin」两版，且同给强基线配 CF Margin 对照，确保增益归因 100% 干净；
   - 跨范式第二强敌 `VPT-IDM` 伪标签重训标准 `LeWM` 与 `LAOM-style` 纳入 Stage-0b/Tier-1 关键对照。
