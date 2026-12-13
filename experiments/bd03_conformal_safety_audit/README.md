# BD-03: Position — Conformal Prediction Does Not Certify Closed-Loop Robot Safety Without Episode-Level and Post-Selection Validity

> 📌 **[SAC 审计状态声明]** 本目录为 `BATCH-D`（ICML'26 / L4DC'26 / WAFR'26 学习控制与安全验证批次）下的 **0-GPU 独立落盘候选研究项目（`BD-03`）**，尚未经 SAC 终审纳管，严禁标为 `L5` 或写入主台账封版区。

0-GPU forensic meta-audit of **18 conformal safe control, world-model shielding, and embodied VLA runtime monitoring frameworks (2025.03–2026.12)**, three closed-form statistical-control propositions, the zero-hyperparameter five-gate **`CP-CertCard`** open-source certification toolkit, empirical validation across **4 public real-robot / 3D manipulation trajectory datasets** (`ALOHA` 14-DoF real hardware with motor effort, `xArm` 3D Lift 800-episode replay, `LIBERO-10` variable-horizon 7-DoF Franka Panda, and `ALOHA` 14-DoF human insertion), and a controlled 5-seed causal stress test on an official **7-DoF Franka Emika Panda** manipulator in **MuJoCo 3.5.0** rigid-body 3D contact physics.

- **100% orthogonal to `BENCH-01` and `BENCH-04`**: `BENCH-01` audited 8 traditional manipulation simulator leaderboards; `BENCH-04` audited 16 generative video/world-model policy evaluators; `BD-03` audits the **statistical-to-physical validity of conformal safety & runtime certificates** across CBFs, world-model/diffusion MPC shields, and VLA failure monitors.
- **Zero use of `RoboDojo`**, **0.0s GPU compute**, **zero heuristic thresholds**, **100% programmatic regex verification against official arXiv `.tex` sources**.

## One-Command Full Reproduction (0-GPU CPU)

```powershell
cd c:\Users\33539\Desktop\auto\auto-research\experiments\bd03_conformal_safety_audit

# 0. Verify / re-fetch official 18 arXiv .tex archives & 4 HuggingFace 3D robot parquet datasets
E:\miniconda3\python.exe download_sources.py

# 1. Run 18-paper official arXiv .tex forensic audit & CP-CertCard 5-gate CLI (< 2s CPU)
E:\miniconda3\python.exe run_18paper_tex_audit.py
E:\miniconda3\python.exe -m cp_certcard results/cp_certcard_manifest_18papers.json

# 2. Verify Propositions 1--3 closed-form laws against Monte Carlo ground truth (~65s CPU)
E:\miniconda3\python.exe run_theory_bounds_verification.py

# 3. Run 200-split empirical audit across 4 public 3D / real-hardware manipulation datasets (~50s CPU)
E:\miniconda3\python.exe run_real_robot_parquet_audit.py

# 4. Run 5-seed 7-DoF Franka Emika Panda 3D MuJoCo 3.5.0 closed-loop shielding stress test
E:\miniconda3\envs\cs2810\python.exe run_panda_3d_mujoco_shield_test.py

# 5. Build all 4 vector PDF/PNG figures, run U1--U8 unit tests, and red-team audit manuscript numbers
E:\miniconda3\python.exe build_figures.py
E:\miniconda3\python.exe -m unittest test_cp_certcard.py -v
E:\miniconda3\python.exe verify_manuscript_numbers.py
```

## Directory Layout
- `cp_certcard/`: Zero-dependency Python package & CLI implementing the 5-Gate `CP-CertCard` auditor (`G1`–`G5`), closed-form theoretical bounds, Veto-1 trivial baselines, and minimal valid rollout/post-selection calibrators.
- `data/arxiv_tex/` & `data/arxiv_api_verified_18papers.xml`: Official arXiv LaTeX text sources and API metadata for all 18 audited 2025.03–2026.12 papers.
- `data/real_robot_parquet/`: Official HuggingFace `lerobot` 3D trajectory parquet files (`aloha_static_coffee`, `xarm_lift_medium_replay`, `libero_10`, `aloha_sim_insertion_human`).
- `data/franka_emika_panda/`: Official Google DeepMind `mujoco_menagerie/franka_emika_panda` 7-DoF MJCF + 67 3D collision/visual mesh assets and `panda_3d_shield_scene.xml`.
- `results/`: BOM-free UTF-8 deterministic JSON outputs (`forensic_18paper_tex_audit.json`, `cp_certcard_manifest_18papers.json`, `theory_propositions_verified.json`, `real_robot_4dataset_audit.json`, `panda_7dof_3d_mujoco_5seed.json`).
- `figures/`: Vector PDF + PNG figures rendered deterministically from `results/*.json`.
- `manuscript_icml2027_position/`: 8-page ICML 2027 Position Paper LaTeX source (`main.tex`, `references.bib`, `main.pdf`) verified by `verify_manuscript_numbers.py`.
