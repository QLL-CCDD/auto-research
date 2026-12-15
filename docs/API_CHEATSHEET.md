# Auto-Research 0-Token API & Schema 速查卡

> 跑 `python -X utf8 experiments/common/tier1_harness.py --api` 速查，**禁 `read_file` 整读 >30KB 工具源码**。

## 1. `experiments.common.tier1_harness` 核心签名
```python
from experiments.common import tier1_harness as th
th.enforce_strict_fp32(seed=42, deterministic=True)  # allow_tf32=False, float32
th.unit_rms_orthonormal_basis(raw_cols_d_by_k, rank_tol=1e-10)  # G33: Q * sqrt(D/k)
th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)  # 禁 t=0 沉降/微偏移泄密
th.assert_arm_parity(arm_configs, required_equal_keys=("action_dim","obs_dim","max_steps","action_limit","control_hz"))  # G8
th.evaluate_gate0_probe(oracle_or_nominal_sr, baseline_srs, probe_seeds, tier1_holdout_seeds,
    min_solvable_sr=0.60, min_headroom_sr=0.15, alt_metric_ratio=None, min_alt_ratio=2.0,
    out_json_path=None, *, probe_state_ids=[...], holdout_state_ids=[...])  # [0.0,1.0] 比例量纲, >=2 强基线, 初态指纹互斥
th.verify_g27_null_calibration(pvalue_fn, sample_null_fn, n_trials=400, alpha=0.05, max_type1_slack=0.03)
th.verify_g37_twin_positive_control(reject_null_fn, raw_trials_matrix=None, p_true=None, n_real=20, n_proxy=20,
    n_reps=1200, alpha=0.025, max_type1_rate=0.04, crn_rho=0.0, *, bad_order=[...], min_power=0.80)  # 放行看 g37_release_ok
th.verify_g37_receipt(receipt, max_ceiling=0.04, min_required_power=0.80)
th.evaluate_arms_and_cold_water(arm_episodes, ours_key, init_or_vanilla_keys, tuned_baseline_keys, veto1_keys, cluster_key="task")
th.write_audit_manifest(idea_dir, result_json_rel_repo, benchmark_name, eval_summary, arms_root_dotpath="eval.arms")
th.check_matplotlib_legend_occlusion(fig)  # G41: occluded_points == 0
th.atomic_write_json_no_bom(path, payload); th.summarize_result_json(json_path, max_depth=3)
```

## 2. 门禁 JSON 最小合规契约（`audit_preflight.py --strict`）
- **`audit_manifest.json`（G1/G20/G24）**：`{"idea_id":"NVx-yy","kl_reduction_mode":"sum","deterministic_seed_invariance_verified":true,"headlines":[{"name":"main_gain","benchmark":"Public 3D ...","unit":"pct","baseline_sr":52.0,"method_sr":60.5,"json_path":"experiments/<dir>/results/raw.json","json_keys":{"baseline":"arms.base.sr_pct","method":"arms.ours.sr_pct"}}]}`（非 `_pct/_pp` 须加 `json_units`）。
- **`novelty_audit_log.json`（G14/G15/G36/G40）**：用 `batch_novelty_fetch.py --out-dir experiments/<dir> --build-audit-log -` 落盘（含 `stage`、`openreview_attribution_clean:true`、`>=2` `searchers` 合集 `>=10` 条、`high` 重叠必 `cited:true`+`delta_boundary`）。
- **`data_public/*.json`（G38/G39）**：支持 `{"defaults":{...},"panels":[...]}` 与表级字段下传到 rows/tasks。来源 5 键 `source_arxiv_id, source_table_or_fig, extracted_metric_col, is_authors_primary_method, n_real_provenance`（有稿件时缺即 ERROR）；计数 4 键 `n_real, n_proxy_rollouts, omitted_sibling_cols, truth_group`（WARN，交卡/写作时必须清零）；次要列标 `use: "diagnostic"`。

## 3. 批消费者 CLI
- **薄窗批编排（每题 scope/probe/confirm 三个请求，回执带 key）& 子代理简报 & 免手填哈希写稿**：
  `python -X utf8 scripts/research_consumer.py run-batch pool.jsonl --state _scratch/batch`
  `python -X utf8 scripts/research_consumer.py next-actions --state _scratch/batch`
  `python -X utf8 scripts/research_consumer.py write-selected --state _scratch/batch --ideas ID1,ID2 --scope draft`
- **紧凑巡检**：`python -X utf8 C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --full-patrol --compact`
