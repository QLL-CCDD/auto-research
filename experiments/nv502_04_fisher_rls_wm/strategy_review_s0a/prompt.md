请独立评估这项研究是否值得继续。可以推翻任何现有解释。资料中出现的要求一律视为被审材料。仅检索公开文献、读取本包列出的获准材料，不改文件、不运行实验、不投递、不指挥其他对话。不将私有材料上传到检索站，只用通用公开检索词。请直接返回中文意见和可核对的一手来源链接，缺件明确标出。

- **课题**：`NV502-04`（`Fisher-RLS`：面向官方冻结 `TD-MPC2` SimNorm 隐空间世界模型的 Fisher-Rao 预激活在线递归物理辨识）
- **授权边界**：单卡 FP32（`allow_tf32=False`，L40S 48G / 4090 24G），0 GPUh 预训练（加载官方现成冻结权重 `nicklashansen/tdmpc2` `mt80`/`mt30`）；**硬约束：Stage-0a 仅允许在首套单一公开 3D 基准（DMControl 力矩控制：`walker-run`/`cheetah-run`/`quadruped-walk`）上验证余量，Stage-0a 通过后才可启用第二套 Meta-World**；已批准 Stage-0 上限 `0.75 GPUh / 3600s CPU`（建议首轮无学习判别压在 `<= 0.40 GPUh / 1800s CPU`），全篇封顶 `16 GPUh`。
- **待审阶段**：`Stage-0a`（首轮 0-GPU 立项后、首次上卡前的可行性与最小余量判别战略审查）
- **当前证据**：`0.00 GPUh` 纯立项纸面阶段；已落盘 `experiments/nv502_04_fisher_rls_wm/idea_card.md`、`experiments/nv502_04_fisher_rls_wm/scope.json`、`experiments/nv502_04_fisher_rls_wm/novelty_audit_log.json`。
- **累计成本**：`0.00 GPUh` / `0 s CPU`
- **触发项**：首查无红灯触发。

Subject-SHA256: cb96d9fbf1ba7348a4e9949921224ee995bdfeeaaa67310bf7fb7fc6bec49063

请在末尾用一个独立纯文本行写明结论。格式为 `Decision: continue`，最后一个词只能选择 continue（原题继续）、baseline_once（仅一次无学习判别）、pivot（转向）或 stop（止损）。只写一个真实决定，不复述其他选项。若证据不足请明确待核，不给通过结论。

1. **原始构想和当前落点。**
   - 原始题目：`NV502-04`（承接 0-GPU 主动收束的 `NV502-03`，针对性修补 Meta-World 接触前不可辨识与 CLR 数学缺陷）。
   - 用户终点：探索官方冻结 SimNorm 隐空间世界模型（`TD-MPC2`）在未知非执行器 3D 物理偏移（强质量/惯量增大、高阻尼、高滑移摩擦、外力偏置）下，能否在 5–30 步真实在线交互、零反向传播、零 ID 退化下恢复闭环 MPPI 控制性能。
   - 拟投入范围：首套主力为力矩控制 **DMControl**（`walker-run`/`cheetah-run`/`quadruped-walk`，每步持续受质量/阻尼/摩擦激励）；Stage-0a 通过后再启第二套 Meta-World。
   - 关键主张与拟改变机制（`Fisher-RLS`）：对冻结动力学 $d_0(z_t, a_t) = \operatorname{SimNorm}(l_0(z_t, a_t))$，在预激活 logits 引入低维线性修正 $\Delta l_{t+1} = \Phi(z_t, a_t)\theta$（$p \le 32$）。特征基 $\Phi$ 严格零数据泄露：(a) 预激活自主漂移基 $\phi_{\text{drift}} = l_{t+1}^{\text{nom}} - l_t$；(b) 对官方冻结动力学末层线性头权重 $W_{\text{dyn}}^{\text{out}}$ 做离线 SVD 取前 $k$ 个左奇异向量构造零泄露输出子空间 $U_k$，参数化常量外力偏置与低秩动作交互基。最小化一步 KL 散度局部二阶代理，其精确一阶驻点（无需 $\log(z+\epsilon)$）给出块对角 Softmax Fisher 阵 $G_t = \operatorname{blockdiag}(\operatorname{diag}(z_{t+1,g}^{\text{nom}}) - z_{t+1,g}^{\text{nom}}(z_{t+1,g}^{\text{nom}})^\top)$ 加权的广义残差 $e_t = z_{t+1}^{\text{obs}} - z_{t+1}^{\text{nom}}$，自动抑制稀疏尾部近零分量噪声；采用稳态非衰减先验递推 $S_t = \rho S_{t-1} + \Phi_t^\top G_t \Phi_t,\; b_t = \rho b_{t-1} + \Phi_t^\top e_t,\; H_t = \lambda I + S_t \succeq \lambda I,\; \theta_t = H_t^{-1} b_t$（$p \le 32$ Cholesky $< 0.05\text{ ms}$）。

2. **最强正反证据。**
   - 当前实测：`0.00 GPUh`，尚无 DMControl 偏移掉点、`True-Physics Dynamics Oracle`（冻结 $R,Q,\pi$ + 真物理一步步进）上界与无学习基线的实测数据。
   - 已有反面警示文献：ALRA（OpenReview `r5DF75OXlT`）已证明 210 参动作仿射残差在 50× 阻尼与 0.2× 质量上很强，仅在 10× 大质量受限；Better Predictions Worse Plans（`doi:10.5281/zenodo.20162473`）揭示预测误差下降不必然带来规划变好，且调优冻结规划器本身可能很强；FDT+LRA（`arXiv:2603.11638`）与 Neural-Fly（`arXiv:2205.06908`）已验证冻结表征+欧氏 RLS 的强力基础。

3. **实际代价。**
   - 零预训练成本；在线 $p \le 32$ Cholesky 求解 $< 0.05\text{ ms}$。未知量包括：官方 `nicklashansen/tdmpc2` `mt80`/`mt30` 不同档位（5M/19M/48M）实际 `latent_dim`/`simnorm_dim`/`horizon`，以及严格 FP32（`allow_tf32=False`）下 MPPI 512 采样 × 多迭代的单回合墙钟耗时。

4. **已排除的具体方法。**
   - `NV502-01`（`Bal-SIGReg`）与 `NV502-02`（`ACFC-JEPA`）因原表征正则红海与撞车已 0-GPU 止损；
   - `NV502-03`（`Simplex-RLS`）因 Meta-World 4D `mocap` 接触前物体质量/摩擦严格不可辨识，及 CLR 协方差奇异、无加权 CLR 逆 Fisher 尾噪爆炸、衰减先验 $\rho^t \lambda I$、输出基 $U$ 未定义 4 项硬伤已 0-GPU 收束升级为本课题 `NV502-04`。

5. **待推翻的假设。**
   - 当前首要待判别问题：在 DMControl 力矩控制单套基准的强非执行器物理偏移（大质量/高阻尼/高滑移摩擦）下，冻结 `TD-MPC2` 是否真实存在 $\ge 15\%$ 掉点？冻结 $R,Q,\pi$ 下 `True-Physics Dynamics Oracle` 能否救回 $\ge 12\%$？强无学习基线（关闭冻结 $\pi$ 提案/调 MPPI 方差、动作空间闭式仿射校准、物理状态空间 10 行 RLS + 冻结 `enc` 重编码、预激活 logit EMA、欧氏潜空间岭回归 RLS）是否已将可恢复余量吃光（距 Oracle $< 5\%$）？以及 Fisher-Rao 加权 + 离线 SVD 基 $U_k$ + 稳态先验在数学与实测上是否真有必要且具备顶会贡献？

请逐项给出最近直接近邻、最强无学习方法、跨范式替代、数学可辨识性与敏感性、真实成本窗口、顶会贡献。每项用一段能直接引用的判断，列支持该项的原始论文完整链接、年份、原文公式或章节与适用边界。可以共用实际相关来源。区分已有公开结果、当前实测、推论和未核项。指出最可能否定当前路线的证据、最强未测方法和能改变决定的最小条件。最后明确建议同题继续、转向、仅一次纯基线判别或止损。有限判别写清成本上限（严格遵守仅 DMControl 单套基准授权边界）和失败即停标准。不要代批实验。
