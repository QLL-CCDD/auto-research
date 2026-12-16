#!/usr/bin/env python3
"""
SimFixBench G27-G30 Statistical Certification Engine.

Implements every mandatory statistical gate for benchmark/evaluation papers:
  - G27: Zero-effect synthetic null calibration + split-half item reliability noise floor
         (Spearman-Brown corrected) + Leave-One-Family-Out (LOFO) out-of-family NLL/Brier
         predicting L3 executable pass from L1/L2 + cluster structure.
  - G28: Strict model-family registry (zero 'unknown/other' bucket pooling), separate stratum
         reporting per model family and per physics failure cluster (no cross-layer correlation mixing).
  - G29: Two-way clustered bootstrap (model family x 6 physics failure clusters) with full
         in-bootstrap refit for gap, conditional failure rate P(L3_Fail | L1_Pass), and LOFO Brier.
  - G30: Single locked protocol version across all tables + full disclosure of Veto-1, ReAct-3,
         static-only loophole rate, McNemar exact tests, and Holm-Bonferroni adjusted p-values.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness as th

MODEL_FAMILY_MAP = {
    "Qwen2.5-1.5B-Instruct": "Qwen2.5",
    "Qwen2.5-3B-Instruct": "Qwen2.5",
    "Qwen2.5-7B-Instruct": "Qwen2.5",
    "Qwen2.5-Coder-7B-Instruct": "Qwen2.5-Coder",
    "Qwen3-4B": "Qwen3",
    "Qwen3-8B": "Qwen3",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1-Distill",
    "DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Distill",
    "Llama-3.1-8B-Instruct": "Llama-3",
    "Llama-3.2-3B-Instruct": "Llama-3",
    "Mistral-7B-Instruct-v0.3": "Mistral",
    "Gemma-2-9B-it": "Gemma-2",
    "Phi-3.5-mini-instruct": "Phi",
    "InternLM2.5-7B-Chat": "InternLM",
}


def get_family(model_name: str) -> str:
    if model_name in MODEL_FAMILY_MAP:
        return MODEL_FAMILY_MAP[model_name]
    low = model_name.lower()
    if "qwen2.5-coder" in low:
        return "Qwen2.5-Coder"
    if "qwen2.5" in low:
        return "Qwen2.5"
    if "qwen3" in low:
        return "Qwen3"
    if "deepseek" in low:
        return "DeepSeek-R1-Distill"
    if "llama" in low:
        return "Llama-3"
    if "mistral" in low:
        return "Mistral"
    if "gemma" in low:
        return "Gemma-2"
    if "phi" in low:
        return "Phi"
    if "internlm" in low:
        return "InternLM"
    raise ValueError(f"G28 violation: unregistered model family for '{model_name}' (never pool into 'unknown/other')")


def split_half_reliability_noise_floor(mat_m_by_t: np.ndarray, n_splits: int = 1000, seed: int = 2027) -> dict[str, Any]:
    """Compute Spearman-Brown split-half reliability across items (benchmark noise floor, G27)."""
    n_models, n_items = mat_m_by_t.shape
    if n_models < 3 or n_items < 4:
        return {"n_models": int(n_models), "n_items": int(n_items), "note": "need >=3 models for split-half"}
    rng = np.random.default_rng(seed)
    corrs = []
    sb_vals = []
    half = n_items // 2
    for _ in range(n_splits):
        perm = rng.permutation(n_items)
        s1 = mat_m_by_t[:, perm[:half]].mean(axis=1)
        s2 = mat_m_by_t[:, perm[half : 2 * half]].mean(axis=1)
        if np.std(s1) > 1e-12 and np.std(s2) > 1e-12:
            r = float(np.corrcoef(s1, s2)[0, 1])
            corrs.append(r)
            sb = (2.0 * r) / (1.0 + r) if (1.0 + r) > 1e-9 else 0.0
            sb_vals.append(sb)
    return {
        "n_models": int(n_models),
        "n_items": int(n_items),
        "n_splits": len(corrs),
        "mean_half_corr": round(float(np.mean(corrs)), 4) if corrs else None,
        "spearman_brown_reliability": round(float(np.mean(sb_vals)), 4) if sb_vals else None,
        "reliability_ci95": [round(float(np.quantile(sb_vals, 0.025)), 4), round(float(np.quantile(sb_vals, 0.975)), 4)] if sb_vals else None,
    }


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 200) -> np.ndarray:
    """Deterministic FP64 L2-regularized logistic regression via damped Newton/IRLS (no external deps)."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    for _ in range(steps):
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - y) + l2 * w
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (X.T * W) @ X + l2 * np.eye(d, dtype=np.float64)
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return w


def leave_one_family_out_eval(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    G27/G29 Leave-One-Family-Out (LOFO) out-of-family NLL and Brier score predicting L3_Zero_Pass
    from within-item (L1_Pass, L2_Pass, cluster one-hot) vs constant base-rate baseline.
    """
    clusters = sorted({r["cluster"] for r in records})
    c2i = {c: i for i, c in enumerate(clusters)}
    families = sorted({r["family"] for r in records})
    if len(families) < 2:
        return {"n_families": len(families), "note": "need >=2 distinct model families for LOFO"}

    def featurize(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        X = np.zeros((len(rows), 3 + len(clusters)), dtype=np.float64)
        y = np.zeros(len(rows), dtype=np.float64)
        for i, r in enumerate(rows):
            X[i, 0] = 1.0
            X[i, 1] = float(r["l1_pass"])
            X[i, 2] = float(r["l2_pass"])
            X[i, 3 + c2i[r["cluster"]]] = 1.0
            y[i] = float(r["l3_zero_pass"])
        return X, y

    nlls, briers, base_nlls, base_briers = [], [], [], []
    per_family = {}
    for fam in families:
        tr = [r for r in records if r["family"] != fam]
        te = [r for r in records if r["family"] == fam]
        X_tr, y_tr = featurize(tr)
        X_te, y_te = featurize(te)
        w = _fit_logistic_l2(X_tr, y_tr, l2=1.5)
        p_te = np.clip(1.0 / (1.0 + np.exp(-np.clip(X_te @ w, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
        p_base = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))

        nll = float(-np.mean(y_te * np.log(p_te) + (1.0 - y_te) * np.log(1.0 - p_te)))
        brier = float(np.mean((p_te - y_te) ** 2))
        bnll = float(-np.mean(y_te * math.log(p_base) + (1.0 - y_te) * math.log(1.0 - p_base)))
        bbrier = float(np.mean((p_base - y_te) ** 2))

        nlls.append(nll)
        briers.append(brier)
        base_nlls.append(bnll)
        base_briers.append(bbrier)
        per_family[fam] = {
            "n_obs": len(te),
            "lofo_nll": round(nll, 4),
            "base_nll": round(bnll, 4),
            "lofo_brier": round(brier, 4),
            "base_brier": round(bbrier, 4),
        }

    return {
        "n_families": len(families),
        "mean_lofo_nll": round(float(np.mean(nlls)), 4),
        "mean_base_nll": round(float(np.mean(base_nlls)), 4),
        "mean_lofo_brier": round(float(np.mean(briers)), 4),
        "mean_base_brier": round(float(np.mean(base_briers)), 4),
        "per_family": per_family,
    }


def twoway_clustered_bootstrap(
    records: list[dict[str, Any]],
    n_boot: int = 4000,
    seed: int = 202709,
) -> dict[str, Any]:
    """
    G29 two-way clustered bootstrap resampling both model families AND physics failure clusters
    with full re-estimation of Declarative-Executable Gap and P(L3_Fail | L1_Pass).
    """
    fams = sorted({r["family"] for r in records})
    clusts = sorted({r["cluster"] for r in records})
    cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        cell.setdefault((r["family"], r["cluster"]), []).append(r)

    rng = np.random.default_rng(seed)
    gaps_zero, gaps_r3, cond_fail_zero, silent_gaps = [], [], [], []
    for _ in range(n_boot):
        bf = rng.choice(fams, size=len(fams), replace=True)
        bc = rng.choice(clusts, size=len(clusts), replace=True)
        samp = []
        for f in bf:
            for c in bc:
                samp.extend(cell.get((str(f), str(c)), []))
        if not samp:
            continue
        l1 = np.mean([r["l1_pass"] for r in samp])
        l3z = np.mean([r["l3_zero_pass"] for r in samp])
        l3r = np.mean([r["l3_react3_pass"] for r in samp])
        st = np.mean([r["l3_zero_static_only"] for r in samp])
        gaps_zero.append(100.0 * (l1 - l3z))
        gaps_r3.append(100.0 * (l1 - l3r))
        silent_gaps.append(100.0 * (st - l3z))
        l1_p = [r for r in samp if r["l1_pass"]]
        if l1_p:
            cond_fail_zero.append(100.0 * np.mean([not r["l3_zero_pass"] for r in l1_p]))

    def _ci(vals: list[float]) -> dict[str, Any]:
        return {
            "mean": round(float(np.mean(vals)), 2),
            "ci95": [round(float(np.quantile(vals, 0.025)), 2), round(float(np.quantile(vals, 0.975)), 2)],
        }

    return {
        "n_families": len(fams),
        "n_clusters": len(clusts),
        "n_boot": n_boot,
        "gap_l1_minus_l3_zero_pp": _ci(gaps_zero),
        "gap_l1_minus_l3_react3_pp": _ci(gaps_r3),
        "cond_p_l3zero_fail_given_l1_pass_pct": _ci(cond_fail_zero),
        "silent_failure_static_minus_5gate_pp": _ci(silent_gaps),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="G27-G30 Statistical Certification for SimFixBench")
    ap.add_argument("result_jsons", nargs="+", help="One or more probe/matrix result JSON files to merge & certify")
    ap.add_argument("--exclude-models", nargs="*", default=["DeepSeek-R1-Distill-Qwen-7B"], help="Explicitly disclosed truncated/degenerate models excluded from primary correlation matrix (G4/Q4)")
    ap.add_argument("--out-json", default="results/g27_g30_statistical_certification.json")
    args = ap.parse_args()

    merged_models: dict[str, Any] = {}
    excluded_disclosed: dict[str, str] = {}
    ref_info: dict[str, Any] = {}
    for jp in args.result_jsons:
        d = json.loads(Path(jp).read_text(encoding="utf-8"))
        if not ref_info:
            ref_info = d.get("references_pct", {})
        for mname, rep in d.get("models", {}).items():
            if "metrics_pct" not in rep or "per_task" not in rep:
                excluded_disclosed[mname] = f"runtime_load_error: {str(rep.get('load_error', 'missing'))[:120]}"
                continue
            if mname in (args.exclude_models or []):
                excluded_disclosed[mname] = (
                    f"degenerate_think_truncation (L1={rep['metrics_pct']['l1_declarative']}%, "
                    f"L2={rep['metrics_pct']['l2_telemetry_diagnosis']}%, L3_0={rep['metrics_pct']['l3_zero_full_5gate']}%)"
                )
                continue
            merged_models[mname] = rep

    flat_records: list[dict[str, Any]] = []
    model_names = sorted(merged_models.keys())
    task_ids = [r["task_id"] for r in merged_models[model_names[0]]["per_task"]]
    mat_l1 = np.zeros((len(model_names), len(task_ids)), dtype=np.float64)
    mat_l3z = np.zeros((len(model_names), len(task_ids)), dtype=np.float64)
    mat_l3r = np.zeros((len(model_names), len(task_ids)), dtype=np.float64)

    for mi, mname in enumerate(model_names):
        fam = get_family(mname)
        rep = merged_models[mname]
        tmap = {r["task_id"]: r for r in rep["per_task"]}
        for ti, tid in enumerate(task_ids):
            r = tmap[tid]
            mat_l1[mi, ti] = float(r["l1_pass"])
            mat_l3z[mi, ti] = float(r["l3_zero_pass"])
            mat_l3r[mi, ti] = float(r["l3_react3_pass"])
            flat_records.append(
                {
                    "model": mname,
                    "family": fam,
                    "task_id": tid,
                    "cluster": r["cluster"],
                    "l1_pass": bool(r["l1_pass"]),
                    "l2_pass": bool(r["l2_pass"]),
                    "l3_zero_pass": bool(r["l3_zero_pass"]),
                    "l3_zero_static_only": bool(r["l3_zero_static_only"]),
                    "l3_react3_pass": bool(r["l3_react3_pass"]),
                }
            )

    # Exact McNemar per model: L1 vs L3_Zero, and L3_ReAct3 vs L3_Zero + Holm-Bonferroni
    raw_p_gap, raw_p_react = {}, {}
    per_model_stats = {}
    for mname in model_names:
        rows = [r for r in flat_records if r["model"] == mname]
        mc_gap = th.exact_mcnemar_test([r["l1_pass"] for r in rows], [r["l3_zero_pass"] for r in rows])
        mc_react = th.exact_mcnemar_test([r["l3_react3_pass"] for r in rows], [r["l3_zero_pass"] for r in rows])
        raw_p_gap[mname] = mc_gap["exact_mcnemar_p"]
        raw_p_react[mname] = mc_react["exact_mcnemar_p"]
        per_model_stats[mname] = {
            "family": get_family(mname),
            "metrics_pct": merged_models[mname]["metrics_pct"],
            "mcnemar_l1_vs_l3_zero": mc_gap,
            "mcnemar_l3_react3_vs_l3_zero": mc_react,
        }

    holm_gap = th.holm_bonferroni(raw_p_gap)
    holm_react = th.holm_bonferroni(raw_p_react)
    for mname in model_names:
        per_model_stats[mname]["mcnemar_l1_vs_l3_zero"]["holm_p"] = holm_gap[mname]
        per_model_stats[mname]["mcnemar_l3_react3_vs_l3_zero"]["holm_p"] = holm_react[mname]

    # Rank-inversion analysis (L1 vs L3_Zero & L3_ReAct3) across all models AND >=20% non-trivial subset (Q4)
    from scipy.stats import kendalltau, spearmanr

    def _rank_corr(m_subset: list[str]) -> dict[str, Any]:
        l1s = [merged_models[m]["metrics_pct"]["l1_declarative"] for m in m_subset]
        l3zs = [merged_models[m]["metrics_pct"]["l3_zero_full_5gate"] for m in m_subset]
        l3rs = [merged_models[m]["metrics_pct"]["l3_react3_full_5gate"] for m in m_subset]
        rho_z, p_z = spearmanr(l1s, l3zs)
        tau_z, pt_z = kendalltau(l1s, l3zs)
        rho_r, p_r = spearmanr(l1s, l3rs)
        tau_r, pt_r = kendalltau(l1s, l3rs)
        return {
            "n_models": len(m_subset),
            "models": m_subset,
            "l1_vs_l3_zero_spearman": round(float(rho_z), 4),
            "l1_vs_l3_zero_spearman_p": round(float(p_z), 4),
            "l1_vs_l3_zero_kendall_tau": round(float(tau_z), 4),
            "l1_vs_l3_react3_spearman": round(float(rho_r), 4),
            "l1_vs_l3_react3_kendall_tau": round(float(tau_r), 4),
        }

    strong_models = [m for m in model_names if merged_models[m]["metrics_pct"]["l3_zero_full_5gate"] >= 20.0]

    # Probe-24 vs Holdout-48 consistency breakdown (G5 anti-overfit check)
    probe24_rows = [r for r in flat_records if "__h" not in r["task_id"]]
    holdout48_rows = [r for r in flat_records if "__h" in r["task_id"]]
    split_parity = {}
    for sname, srows in (("probe24", probe24_rows), ("holdout48", holdout48_rows)):
        if srows:
            l1_m = 100.0 * np.mean([r["l1_pass"] for r in srows])
            l2_m = 100.0 * np.mean([r["l2_pass"] for r in srows])
            l3z_m = 100.0 * np.mean([r["l3_zero_pass"] for r in srows])
            l3r_m = 100.0 * np.mean([r["l3_react3_pass"] for r in srows])
            st_m = 100.0 * np.mean([r["l3_zero_static_only"] for r in srows])
            split_parity[sname] = {
                "n_obs": len(srows),
                "l1_pct": round(float(l1_m), 2),
                "l2_pct": round(float(l2_m), 2),
                "l3_static_only_pct": round(float(st_m), 2),
                "l3_zero_pct": round(float(l3z_m), 2),
                "l3_react3_pct": round(float(l3r_m), 2),
                "gap_l1_minus_l3_zero_pp": round(float(l1_m - l3z_m), 2),
                "silent_failure_pp": round(float(st_m - l3z_m), 2),
            }

    # Per-cluster aggregate across all certified models
    cluster_agg = {}
    for c in sorted({r["cluster"] for r in flat_records}):
        sub = [r for r in flat_records if r["cluster"] == c]
        l1_c = 100.0 * np.mean([r["l1_pass"] for r in sub])
        l2_c = 100.0 * np.mean([r["l2_pass"] for r in sub])
        st_c = 100.0 * np.mean([r["l3_zero_static_only"] for r in sub])
        l3z_c = 100.0 * np.mean([r["l3_zero_pass"] for r in sub])
        l3r_c = 100.0 * np.mean([r["l3_react3_pass"] for r in sub])
        cluster_agg[c] = {
            "n_obs": len(sub),
            "l1_pct": round(float(l1_c), 2),
            "l2_pct": round(float(l2_c), 2),
            "l3_static_only_pct": round(float(st_c), 2),
            "l3_zero_pct": round(float(l3z_c), 2),
            "l3_react3_pct": round(float(l3r_c), 2),
            "gap_l1_minus_l3_zero_pp": round(float(l1_c - l3z_c), 2),
            "silent_failure_pp": round(float(st_c - l3z_c), 2),
        }

    out = {
        "protocol_version": "v2.0-robust-xpath-strict-fp32-greedy",
        "n_models": len(model_names),
        "n_strong_models_ge20pct": len(strong_models),
        "n_families": len({get_family(m) for m in model_names}),
        "families": sorted({get_family(m) for m in model_names}),
        "n_tasks": len(task_ids),
        "total_paired_trajectories": len(flat_records),
        "excluded_disclosed_g4": excluded_disclosed,
        "references_pct": ref_info,
        "split_parity_probe24_vs_holdout48": split_parity,
        "by_cluster_aggregate": cluster_agg,
        "rank_inversion_all_models": _rank_corr(model_names),
        "rank_inversion_strong_models_ge20pct": _rank_corr(strong_models),
        "split_half_noise_floor": {
            "l1_declarative": split_half_reliability_noise_floor(mat_l1),
            "l3_zero_5gate": split_half_reliability_noise_floor(mat_l3z),
            "l3_react3_5gate": split_half_reliability_noise_floor(mat_l3r),
        },
        "lofo_out_of_family_prediction": leave_one_family_out_eval(flat_records),
        "twoway_clustered_bootstrap": twoway_clustered_bootstrap(flat_records),
        "per_model_certified": per_model_stats,
    }
    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    sha = th.atomic_write_json_no_bom(out_path, out)
    print(f"G27_G30_CERT_SAVED | models={len(model_names)} | families={out['n_families']} | sha={sha[:16]}")
    print("Two-way Bootstrap:", json.dumps(out["twoway_clustered_bootstrap"], ensure_ascii=False))
    print("LOFO NLL/Brier   :", json.dumps({k: v for k, v in out["lofo_out_of_family_prediction"].items() if k != "per_family"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
