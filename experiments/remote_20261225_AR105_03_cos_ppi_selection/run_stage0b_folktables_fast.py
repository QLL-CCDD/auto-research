"""Fast Complete Stage-0b Suite 2 Runner (Folktables ACSIncome & ACSPublicCoverage, CA -> TX).

Covers both Folktables tasks (ACSIncome and strong-shift ACSPublicCoverage CA 36.9% -> TX 18.2%)
across all 3 organic proxies (single_family_gbdt, autoeval_self_conf, pool_ensemble_consensus)
and both losses (zero_one, brier), merging stage0b_imagenetv2.json + stage0b_folktables.json
into stage0b_results.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

import run_stage0b as s0b


def run_folktables_both_tasks(data_root: Path) -> dict[str, Any]:
    t0 = time.time()
    npz_path = data_root / "folktables_ca_tx_ny.npz"
    prepacked = np.load(npz_path)
    family_names = ["XGBoost", "LightGBM", "MLP_ResNet", "RF_Logistic"]
    all_task_out: dict[str, Any] = {}

    for task_name in ("ACSIncome", "ACSPublicCoverage"):
        tt = time.time()
        print(f"\n  >>> Folktables Task: {task_name} (Source=CA_train/CA_val -> Target=TX) <<<", flush=True)
        X_ca_sub = prepacked[f"{task_name}_CA_X"].astype(np.float32)
        y_ca_sub = prepacked[f"{task_name}_CA_y"].astype(np.int32)
        X_tx_raw = prepacked[f"{task_name}_TX_X"].astype(np.float32)
        y_tx = prepacked[f"{task_name}_TX_y"].astype(np.int32)

        X_tr_raw, y_tr = X_ca_sub[:35000], y_ca_sub[:35000]
        X_val_raw, y_val = X_ca_sub[35000:], y_ca_sub[35000:]

        scaler = StandardScaler().fit(X_tr_raw)
        X_tr_s = scaler.transform(X_tr_raw).astype(np.float32)
        X_val_s = scaler.transform(X_val_raw).astype(np.float32)
        X_tx_s = scaler.transform(X_tx_raw).astype(np.float32)
        targets_raw = {"CA_val": (X_val_raw, y_val), "TX": (X_tx_raw, y_tx)}
        targets_s = {"CA_val": X_val_s, "TX": X_tx_s}

        proxy_gbdt = xgb.XGBClassifier(
            max_depth=3, n_estimators=40, learning_rate=0.1, subsample=0.8,
            random_state=s0b.PROBE_SEEDS[0] + 777, n_jobs=4, eval_metric="logloss",
        )
        proxy_gbdt.fit(X_tr_raw, y_tr)
        q_gbdt_tx = proxy_gbdt.predict_proba(X_tx_raw)[:, 1].astype(np.float64)

        cand_records: list[dict[str, Any]] = []
        xgb_cfgs = [
            ("xgb_d3_n100", dict(max_depth=3, n_estimators=100, learning_rate=0.08, reg_lambda=1.0)),
            ("xgb_d4_n150", dict(max_depth=4, n_estimators=150, learning_rate=0.06, reg_lambda=1.0)),
            ("xgb_d5_n200", dict(max_depth=5, n_estimators=200, learning_rate=0.05, reg_lambda=2.0)),
            ("xgb_d6_n250", dict(max_depth=6, n_estimators=250, learning_rate=0.04, reg_lambda=2.0)),
            ("xgb_d7_n200", dict(max_depth=7, n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)),
            ("xgb_d8_n150", dict(max_depth=8, n_estimators=150, learning_rate=0.06, reg_lambda=5.0)),
            ("xgb_d4_n300", dict(max_depth=4, n_estimators=300, learning_rate=0.03, subsample=0.7)),
            ("xgb_d6_n120", dict(max_depth=6, n_estimators=120, learning_rate=0.10, colsample_bytree=0.7)),
            ("xgb_d5_n300", dict(max_depth=5, n_estimators=300, learning_rate=0.03, reg_lambda=3.0)),
            ("xgb_d7_n150", dict(max_depth=7, n_estimators=150, learning_rate=0.07, reg_alpha=1.0)),
        ]
        for idx, (m_name, kw) in enumerate(xgb_cfgs):
            clf = xgb.XGBClassifier(**kw, random_state=s0b.PROBE_SEEDS[0] + idx, n_jobs=4, eval_metric="logloss")
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            cand_records.append({"name": m_name, "fid": 0, "val_brier": float(np.mean((p_map["CA_val"] - y_val) ** 2)), "probs": p_map})

        lgb_cfgs = [
            ("lgb_l15_n100", dict(num_leaves=15, n_estimators=100, learning_rate=0.08)),
            ("lgb_l31_n150", dict(num_leaves=31, n_estimators=150, learning_rate=0.06)),
            ("lgb_l63_n200", dict(num_leaves=63, n_estimators=200, learning_rate=0.04)),
            ("lgb_l127_n150", dict(num_leaves=127, n_estimators=150, learning_rate=0.05, min_child_samples=40)),
            ("lgb_l31_n300", dict(num_leaves=31, n_estimators=300, learning_rate=0.03, subsample=0.8, subsample_freq=1)),
            ("lgb_l45_n200", dict(num_leaves=45, n_estimators=200, learning_rate=0.05, colsample_bytree=0.75)),
            ("lgb_l20_n250", dict(num_leaves=20, n_estimators=250, learning_rate=0.04, reg_lambda=3.0)),
            ("lgb_l95_n120", dict(num_leaves=95, n_estimators=120, learning_rate=0.08, reg_alpha=1.0)),
            ("lgb_l50_n250", dict(num_leaves=50, n_estimators=250, learning_rate=0.035, reg_lambda=2.0)),
            ("lgb_l80_n180", dict(num_leaves=80, n_estimators=180, learning_rate=0.05, min_child_samples=30)),
        ]
        for idx, (m_name, kw) in enumerate(lgb_cfgs):
            clf = lgb.LGBMClassifier(**kw, random_state=s0b.PROBE_SEEDS[0] + 100 + idx, n_jobs=4, verbose=-1)
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            cand_records.append({"name": m_name, "fid": 1, "val_brier": float(np.mean((p_map["CA_val"] - y_val) ** 2)), "probs": p_map})

        mlp_cfgs = [
            ("mlp_w64_d2", dict(width=64, depth=2, dropout=0.0, residual=False, wd=1e-4)),
            ("mlp_w128_d3", dict(width=128, depth=3, dropout=0.1, residual=False, wd=1e-3)),
            ("mlp_w256_d2", dict(width=256, depth=2, dropout=0.15, residual=False, wd=1e-3)),
            ("mlp_w256_d4", dict(width=256, depth=4, dropout=0.2, residual=False, wd=5e-3)),
            ("tabres_w64_d3", dict(width=64, depth=3, dropout=0.05, residual=True, wd=1e-4)),
            ("tabres_w128_d3", dict(width=128, depth=3, dropout=0.1, residual=True, wd=1e-3)),
            ("tabres_w256_d3", dict(width=256, depth=3, dropout=0.15, residual=True, wd=1e-3)),
            ("tabres_w192_d4", dict(width=192, depth=4, dropout=0.1, residual=True, wd=5e-4)),
            ("tabres_w320_d3", dict(width=320, depth=3, dropout=0.2, residual=True, wd=2e-3)),
            ("mlp_w192_d3", dict(width=192, depth=3, dropout=0.05, residual=False, wd=5e-4)),
        ]
        for idx, (m_name, kw) in enumerate(mlp_cfgs):
            p_map = s0b._train_tabular_mlp_fp32(X_tr_s, y_tr, targets_s, **kw, seed=s0b.PROBE_SEEDS[0] + 200 + idx)
            cand_records.append({"name": m_name, "fid": 2, "val_brier": float(np.mean((p_map["CA_val"] - y_val) ** 2)), "probs": p_map})

        sk_cfgs = [
            ("rf_d8", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=s0b.PROBE_SEEDS[0] + 301, n_jobs=4)),
            ("rf_d12", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=s0b.PROBE_SEEDS[0] + 302, n_jobs=4)),
            ("rf_d16", RandomForestClassifier(n_estimators=100, max_depth=16, random_state=s0b.PROBE_SEEDS[0] + 303, n_jobs=4)),
            ("rf_d20", RandomForestClassifier(n_estimators=120, max_depth=20, random_state=s0b.PROBE_SEEDS[0] + 305, n_jobs=4)),
            ("et_d14", ExtraTreesClassifier(n_estimators=120, max_depth=14, random_state=s0b.PROBE_SEEDS[0] + 304, n_jobs=4)),
            ("et_d20", ExtraTreesClassifier(n_estimators=120, max_depth=20, random_state=s0b.PROBE_SEEDS[0] + 306, n_jobs=4)),
            ("logreg_c01", make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))),
            ("logreg_c1", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))),
            ("spline_lr_c01", make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2), LogisticRegression(C=0.1, max_iter=300))),
            ("spline_lr_c1", make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), LogisticRegression(C=1.0, max_iter=300))),
        ]
        for m_name, clf in sk_cfgs:
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            cand_records.append({"name": m_name, "fid": 3, "val_brier": float(np.mean((p_map["CA_val"] - y_val) ** 2)), "probs": p_map})

        selected_recs: list[dict[str, Any]] = []
        for fid in range(4):
            fam_recs = sorted([r for r in cand_records if r["fid"] == fid], key=lambda r: r["val_brier"])
            selected_recs.extend(fam_recs[:8])
        assert len(selected_recs) == 32

        model_names = [r["name"] for r in selected_recs]
        family_ids = np.array([r["fid"] for r in selected_recs], dtype=np.int64)
        y_f = y_tx.astype(np.float64)
        P_mat = np.column_stack([r["probs"]["TX"] for r in selected_recs])
        Yhat = (P_mat >= 0.5).astype(np.float64)

        L_01 = (Yhat != y_f[:, None]).astype(np.float64)
        L_brier = (P_mat - y_f[:, None]) ** 2

        q = q_gbdt_tx[:, None]
        F_gbdt_01 = Yhat * (1.0 - q) + (1.0 - Yhat) * q
        F_gbdt_brier = q * ((P_mat - 1.0) ** 2) + (1.0 - q) * (P_mat**2)

        F_self_01 = np.minimum(P_mat, 1.0 - P_mat)
        F_self_brier = P_mat * (1.0 - P_mat)

        q_ens = P_mat.mean(axis=1, keepdims=True)
        F_ens_01 = Yhat * (1.0 - q_ens) + (1.0 - Yhat) * q_ens
        F_ens_brier = q_ens * ((P_mat - 1.0) ** 2) + (1.0 - q_ens) * (P_mat**2)

        tx_res = {
            "gbdt_proxy__zero_one": s0b.evaluate_real_benchmark(
                L_01, F_gbdt_01, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="single_family_gbdt(depth3)",
                loss_name="zero_one", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
            "gbdt_proxy__brier": s0b.evaluate_real_benchmark(
                L_brier, F_gbdt_brier, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="single_family_gbdt(depth3)",
                loss_name="brier", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
            "autoeval_self_conf__zero_one": s0b.evaluate_real_benchmark(
                L_01, F_self_01, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="autoeval_self_conf",
                loss_name="zero_one", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
            "autoeval_self_conf__brier": s0b.evaluate_real_benchmark(
                L_brier, F_self_brier, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="autoeval_self_conf",
                loss_name="brier", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
            "pool_ensemble_veto1c__zero_one": s0b.evaluate_real_benchmark(
                L_01, F_ens_01, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="pool_ensemble_consensus(Veto-1C)",
                loss_name="zero_one", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
            "pool_ensemble_veto1c__brier": s0b.evaluate_real_benchmark(
                L_brier, F_ens_brier, family_ids, model_names, family_names,
                dataset_name=f"{task_name}(CA->TX)", proxy_name="pool_ensemble_consensus(Veto-1C)",
                loss_name="brier", N_unlab=10000, n_mc_per_seed=50, n_boot=300,
            ),
        }

        all_task_out[task_name] = {
            "elapsed_sec": round(time.time() - tt, 2),
            "source_state": "CA",
            "n_train": int(len(y_tr)),
            "n_val_screening": int(len(y_val)),
            "models": [
                {"name": r["name"], "family": family_names[r["fid"]], "ca_val_brier": round(r["val_brier"], 5)}
                for r in selected_recs
            ],
            "states": {"TX": tx_res},
        }

    return {
        "suite": "Folktables_Geographic_Shift",
        "elapsed_sec": round(time.time() - t0, 2),
        "tasks": all_task_out,
    }


def main() -> None:
    t0 = time.time()
    base_dir = Path(__file__).resolve().parent
    data_root = Path("/root/qll/ar-exp/AR105-03/data")
    folk_res = run_folktables_both_tasks(data_root)
    s0b.atomic_write_json(base_dir / "stage0b_folktables.json", folk_res)

    inv2_path = base_dir / "stage0b_imagenetv2.json"
    inv2_res = json.loads(inv2_path.read_text(encoding="utf-8")) if inv2_path.exists() else {}

    payload = {
        "experiment_id": "AR105-03",
        "stage": "Stage-0b",
        "cifar100_status": "deferred_to_tier1_per_external_review_A4",
        "probe_seeds": s0b.PROBE_SEEDS,
        "holdout_seeds_untouched": [101, 202, 303],
        "hardware": {
            "gpu_name": s0b.GPU_NAME,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "allow_tf32": False,
            "dtype": "torch.float32",
        },
        "suite1_vision": {
            "ImageNet-V2": inv2_res,
        },
        "suite2_tabular": folk_res,
        "total_elapsed_sec": round(
            float(inv2_res.get("elapsed_sec", 0.0)) + float(folk_res.get("elapsed_sec", 0.0)), 2
        ),
    }
    s0b.atomic_write_json(base_dir / "stage0b_results.json", payload)
    print(f"\n=== STAGE-0b FOLKTABLES (BOTH TASKS) + MERGE COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
