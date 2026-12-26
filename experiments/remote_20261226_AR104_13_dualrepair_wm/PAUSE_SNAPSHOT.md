# AR104-13 (`DualRepair-WM`) Pause Snapshot (2026-12-26 07:40 UTC)

- **Branch / Draft PR**: `remote-exp/AR104-13` / Draft PR `#154` (`[WIP / 完善中，暂勿合并或拆分]`)
- **Pause Trigger**: 钱磊 2026-12-26 07:37 UTC 暂停全部 Auto-Research 管线并归档指令
- **GPU Cleanup**: `autodl-ql` (`5090ql1-gpu0`) 与 `autodl-pro6000-1` (`pro6000-gpu0`) 均已确认 **0 残留进程**，GPU 槽位已完整释放（`62 MiB / 0%`）。

---

## 1. 已完成里程碑与不可变一手证据

### Part 0A（100% 完成，已过总管独立复核与 `g2` 预检 `0 ERROR / 0 WARN`）
- **历史不可变 JSON（0 字节改动）**：
  - `results/part0a_oracle_inversion.json`（提交 `7cca794a2e545e2eebd95b32c1482c807c96f9c9`）
  - `results/train_cheetah_oracle.json`
- **关键实测结论（同卡 `RTX 5090`，严格 `torch.float32`，`allow_tf32=False`，`t0_diff = 0.0`，`replay_diff = 0.0`，官方 HF 单任务 `TD-MPC2` 权重，`N=64, I=3`，`probe_seeds=[101,102,103]`）**：
  - **冻结编码器 $h_\theta$ 无混叠（4/4 全过）**：`state_R2 = 0.8142–0.9986`，`rew_R2 = 0.9796–0.9982`，源奖励头 `R_src` 仍保持 `0.89–0.94` $R^2$。
  - **复合执行器+质量偏移剧烈因果 Horizon-Value Inversion**：
    - `walker_rknee_0.0x_mass2.0x`：`Oracle+Frozen Q_src (H=3)` **`283.3 ± 19.0` (`29.4%`, fall `58.5%`)**，`Drop-Q H=12` **`195.5 ± 62.8` (`20.3%`)**；同 Oracle 动力学仅换 $Q_{\text{tgt}}^*$ 即达 **`965.0 ± 9.2` (`0.0%` fall, `+681.7 / 3.41×`)**。
    - `cheetah_bthigh_0.15x_mass2.5x`：`Oracle+Frozen Q_src (H=3)` **`100.5 ± 2.4` (`40.9%`)**，`Drop-Q H=12` **`127.4 ± 5.5` (`51.8%`)**；同 Oracle 动力学仅换 $Q_{\text{tgt}}^*$ 即达 **`246.0 ± 3.6` (`+145.5 / 2.45×`)**。
  - **温和单关节 `1.0x`-mass 边界（诚实保留作 `scope_boundary`）**：`walker_rknee_0.0x` (`895.1 / 91.0%`) 与 `quadruped_frleg_0.0x` (`843.8 / 94.0%`) 仅靠精确动力学即恢复 `91–94%`。

### P1-1 文献查重补录（100% 完成）
- 已将外审 `#81` P1-1 要求的 6 篇 ICLR 2026/2027 文献（`DomainADEPT OpenReview:vs7XUUjf4i` 含 Table 3 崩塌分析、`DVD zG4PjX4uw0`、`OpTTA hUehdaNbr4`、`Fast Residual Memory TTT JvQYIoQxQ0`、`Newt MPabX9LEds`、`DAWN tSMZHXtJwZ`）补录至 `novelty_audit_log.json`（零 `arXiv:2612.*`）。

### Stage-0a1（代码与 P0-1..P0-5 全部就绪，按暂停令于跑全前安全停机）
- **已入库可执行脚本**：
  - `stage0a1_methods.py`：完整实现 P0-4 Pre-SimNorm 分组 KL/CE 残差动力学集成（$M=5$，验证 `pre_simnorm_diff = 0.00e+00`）、P0-1 归一化 $\tilde{\sigma}$ 硬信任门控保守 Dyna + `Clipped-Double-Q` + `LayerNorm` + `EMA` + `symlog-Huber` + `L2-SP`、以及全部 8 臂（`B0`, `Veto-1a`, `DomainADEPT Table 3`, `Veto-1c H=12`, `Veto-1d ReDRAW+MinQ`, `Veto-1h 0-Dyna High-UTD`, `Veto-1i RLPD 50/50`, `DualRepair-WM`）。
  - `run_stage0a1_compound_duel.py`：8 臂 × 2 复合偏移公平对决主脚本（含 G27 零偏移校验、零 `t=0` 泄漏、5 键臂对齐、墙钟与显存记录）。
- **暂停前先导日志观察（来自 `stage0a1_duel.log`，`walker_rknee_0.0x_mass2.0x`，`N=512, I=6`，非完整 JSON）**：
  - G27 零偏移校验通过：`B0 = 994.9` vs `DualRepair(0) = 995.0 (+0.014%)`（v2 `N=256, I=6`：`994.8` vs `994.4 (-0.043%)`）。
  - `B0_frozen_source`: `92.7 ± 29.2`（fall `84.5%`）。
  - `Veto1a_DomainADEPT_SimDist`: `1k = 57.2`, `3k = 107.5`, `5k = 77.6`（fall `91.4%`，`kl = 0.0048`，动力学收敛但陈旧 $Q_{\text{src}}$ 锁死）。
  - `DomainADEPT_Table3_MarginalVal`: `1k = 86.6 (q_max=265.1)` → `3k = 53.2 (q_max=1811.2, fall=93.2%)`，实机复现 `DomainADEPT` Table 3 值爆炸塌缩。
  - 优化版 v2（MBPO 分块想象缓冲池、`utd_q=8`、`N=256, I=6` 全 8 臂对齐，预计总耗 `~0.60 GPUh`）在启动后约 1.5 分钟收到暂停令并已安全停机，尚未产出 `results/stage0a1_compound_duel.json`。

---

## 2. 远端训练权重盘点清单（待统一上传 Hugging Face）

### A. 自训收敛的偏移 Oracle 目标 $Q_{\text{tgt}}^*$ 权重（主机 `autodl-ql`，目录 `/root/autodl-tmp/ar-exp/AR104-13/ckpts/`）
| 文件名 | 大小 | 收敛评测回报 | SHA-256 |
|---|---:|---:|---|
| `walker_rknee_0.0x_oracle_tgt.pt` | 31 MiB | `977.8 ± 9.1` (10k steps) | `61b1654109342b1085bc34fd302a06dab59ddba2382fcbaf510921006e384d82` |
| `walker_rknee_0.0x_mass2.0x_oracle_tgt.pt` | 31 MiB | `941.3 ± 11.1` (25k steps) | `bebd2ea350e91cad462fd3b7b94bc0bb752b37d316f359c3d4ffc203d4c7c350` |
| `quadruped_frleg_0.0x_oracle_tgt.pt` | 31 MiB | `668.2 ± 312.3` (25k steps) | `1a28b63a26da8f858afcbdc13aaaaba99a724f768da2f258038e3d70772661a7` |
| `cheetah_bthigh_0.15x_mass2.5x_oracle_tgt.pt` | 31 MiB | `238.0 ± 5.9` (12k steps) | `c7ff7e777e2a3c550a2fddbb3397e46319cdc2c21aa0225aaf278000bc963387` |

### B. 复用的官方 HF 单任务源权重（来自 `nicklashansen/tdmpc2`，本地镜像缓存，可随时从 HF 重下）
- `autodl-ql:/root/autodl-tmp/ar-exp/AR104-13/ckpts/`（总目录 `455 MiB`）与 `autodl-pro6000-1:/root/qll/ar-exp/AR104-13/ckpts/`（总目录 `148 MiB`）：
  - `walker-walk-1.pt` (31 MiB, `6b22a70c...`), `quadruped-walk-1.pt` (31 MiB, `7034ad98...`), `cheetah-run-1.pt` (31 MiB, `906924fe...`)
- 已清理无效缓存：已删除 `autodl-ql` 上按 P0-3 中止的 `push_v3_src.pt`（0% SR）及 `autodl-pro6000-1` 上不兼容的 v2 `mw-push-1.pt`。

---

## 3. 恢复执行入口（一键续跑 Stage-0a1）
待 Auto-Research 恢复后，直接在 `autodl-ql` 经 `a2r` 每卡队列启动（约 `35–40 min / ~0.60 GPUh`）：
```bash
cd /root/autodl-tmp/ar-exp/AR104-13/a2r_overlay && \
/root/miniconda3/bin/python -m a2r.pipelines.task_factory launch \
  --machine configs/machine-5090ql1-gpu0.yaml \
  --owner qll-AR104-13 --job_class train --vram_mib 4096 --rss_gib 12 \
  --log /root/autodl-tmp/ar-exp/AR104-13/logs/stage0a1_duel_resume.log \
  -- /root/autodl-tmp/ar-exp/AR104-13/src/run_stage0a1_5090.sh
```
