> 📌 **[SAC 审计状态声明]** 本目录对应课题 `W2-09`（HOMO-RMS (单噪声图去均值中心化 + Hadamard 激活量化，0-GPU Veto-1 前置排雷标杆)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — W2-09 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `STOP_PRE_GPU_VETO1`
- **终审裁决**：⛔ L0 0-GPU 前置排雷标杆（0 秒 GPU 消耗，Veto1-B1 8.83% 击败 Ours 9.96% 且机理与 arXiv:2402.17762 重叠）
- **核心实测/证伪证据**：0-GPU 纯 CPU Pi0.5-MW-SFT W32A4 验尸 (123.9s, 0 秒 L40S GPU, FALS_W209_0GPU_POSTMORTEM.json): 零校准在线基线 Veto1-B1 (Online-ChunkTokenMean dim=1 + Hadamard Sym) rel_L2=8.83% (max_abs=0.09899) 当场击败需 1 张噪声图校准的 Ours (1-Noise Center + Hadamard Sym) rel_L2=9.96% (max_abs=0.12519)，且机理与 Sun et al. (arXiv:2402.17762, Massive Activations in LLMs) 重叠
- **红线/复盘摘要**：零校准在线按 token 维去均值本身即可更低误差吸收激活偏置，触犯 Veto 1 且与 arXiv:2402.17762 机理重叠，已诚实 0-GPU 止损入 FALS-26
- **处置说明**：已归档 FALS-26，零 GPU 消耗释放 69d30667 转投新题
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
