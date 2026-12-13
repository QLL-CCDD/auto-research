> 📌 **[SAC 审计状态声明]** 本目录对应课题 `W2-04`（Action-Doppler v2 (相邻动作块差分动态目标速度补偿)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — W2-04 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO5`
- **终审裁决**：⛔ L0 P88 4m 熔断（动作块有限差分速度估计 cos=0.1022 / err=0.0613 m/s 噪声淹没）
- **核心实测/证伪证据**：P88 (p88_gateA_doppler_fuse.json, 3.3B pi05_libero_base FP32, SAC 逐局盲核): target_moving (v=0.045 m/s) 下 Vanilla SR=15.00% (3/20)，但动作块差分速度估计 mean_approach_cos=0.1022 (<0.50)、mean_approach_v_err_mps=0.0613 m/s (>0.045 m/s)，249.1 s 触发 Gate A 熔断
- **红线/复盘摘要**：流匹配重规划动作块的采样曲率方差与抖动远大于慢速目标位移，禁止未验 SNR 对原始动作块做数值微分 (VETO5_PROXY_DECOUPLED)
- **处置说明**：已归档 FALS-24，释放 L40S 算力
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
