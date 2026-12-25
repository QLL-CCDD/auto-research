#!/usr/bin/env python3
"""Phase 0 Exact Theory, MSHI Diagnostic, and Ablation Microscope for AR105-08 (DeBias-IMSC)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score

# Ensure local and repo imports work both on remote GPU node and in workspace
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for cand in (HERE.parent / "common", HERE.parent.parent / "experiments" / "common"):
    if cand.exists():
        sys.path.insert(0, str(cand))

from tier1_harness import enforce_strict_fp32
from datasets import load_complete_dataset, load_real_incomplete_dataset
from debias_imsc_core import (
    _build_all_view_parts,
    audit_theorem1_decomposition,
    cluster_from_embedding,
    compute_fused_operators,
    eigh_top_k,
    get_device,
    run_pic_exact,
)
from protocols import generate_protocol


COMPLETE_DATASETS = [
    "Handwritten-6V",
    "Optdigits-4V",
    "ImageSeg-3V",
    "Caltech101-7",
    "OutdoorScene-4V",
    "BBCSport-2V",
]

REAL_INCOMPLETE_DATASETS = [
    "3Sources-Natural",
    "BBC-Natural",
    "BBCSport-Natural",
    "UCI-Heart-4Hospital",
]

REGIMES = [
    "Complete_G27",
    "imvc_P1_r50",
    "imvc_P2_r50",
    "imvc_P3_r50",
    "imvc_P4_r50",
    "MCAR_70",
    "Unbalanced_Views",
    "Cohort_Block",
    "Cohort_Block_Heavy",
    "Hetero_Cohort",
    "Class_Corr_MNAR",
    "Class_Corr_MNAR_PureNoise",
]

CORE_METHODS = [
    "NormZero",
    "AvailAvg",
    "PIC_Exact",
    "NormAvail",
    "CenteredZero",
    "CentAvail",
    "DeBias_FrobNorm",
    "DeBias_Kminus1",
    "DeBias_IMSC_NoGuard",
    "DeBias_IMSC",
]


def _compute_embeddings_on_mask(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    K: int,
    is_text: bool,
    device: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.perf_counter()
    parts = _build_all_view_parts(views, M, view_modes, is_text=is_text, k_nn=15, device=device)
    ops = compute_fused_operators(parts, M, K, T_hole=6, damping=0.5, device=device)
    pic_res = run_pic_exact(parts, M, K, seed=0, beta=0.1, device=device)

    embs: dict[str, np.ndarray] = {}
    op_map = {
        "NormZero": (ops["NormZero"], K),
        "AvailAvg": (ops["AvailAvg"], K),
        "NormAvail": (ops["NormAvail"], K),
        "CenteredZero": (ops["CenteredZero"], K),
        "CentAvail": (ops["CentAvail"], K),
        "DeBias_FrobNorm": (ops["DeBias_FrobNorm"], K),
        "DeBias_Kminus1": (ops["DeBias_IMSC_NoGuard"], max(1, K - 1)),
        "DeBias_IMSC_NoGuard": (ops["DeBias_IMSC_NoGuard"], K),
        "DeBias_IMSC": (ops["DeBias_IMSC"], K),
    }
    for mname, (Op, n_eigs) in op_map.items():
        _, U = eigh_top_k(Op, k=n_eigs, device=device)
        embs[mname] = U
    embs["PIC_Exact"] = pic_res["U"]

    meta = {
        "missing_rate": ops["meta"]["missing_rate"],
        "complete_sample_frac": ops["meta"]["complete_sample_frac"],
        "hole_frac": ops["meta"]["hole_frac"],
        "max_perron_residual": ops["meta"]["max_perron_residual"],
        "pic_weights": pic_res["weights"],
        "elapsed_s": time.perf_counter() - t0,
    }
    return embs, {"ops": ops, "meta": meta}


def _cluster_embeddings(
    embs: dict[str, np.ndarray],
    M: np.ndarray,
    y: np.ndarray,
    K: int,
    seed: int,
    extra_group_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for mname, U in embs.items():
        res = cluster_from_embedding(U, K, y, M, seed=seed)
        res.pop("U_norm", None)
        yp = res.pop("y_pred")
        if extra_group_labels is not None:
            res["nmi_with_cohort"] = float(normalized_mutual_info_score(extra_group_labels, yp))
        metrics[mname] = res
    return metrics


def _aggregate_seed_dicts(seed_list: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname in CORE_METHODS:
        out[mname] = {}
        for k in ("acc", "nmi", "ari", "mshi", "mshi_excess", "mshi_max_cos2"):
            vals = [float(s[mname][k]) for s in seed_list]
            out[mname][k + "_mean"] = float(np.mean(vals))
            out[mname][k + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[mname][k + "_per_seed"] = vals
        if "nmi_with_cohort" in seed_list[0][mname]:
            vals = [float(s[mname]["nmi_with_cohort"]) for s in seed_list]
            out[mname]["nmi_with_cohort_mean"] = float(np.mean(vals))
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-08")
    ap.add_argument("--out", type=str, default="/root/qll/ar-exp/AR105-08/results/phase0_microscope.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    t_start = time.perf_counter()
    hw = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = get_device(prefer_cuda=True)
    data_root = Path(args.data_root)
    print(f"[Phase0] Device={device} HW={hw} Seeds={args.seeds}", flush=True)

    controlled: dict[str, Any] = {}
    theorem1_audit: dict[str, Any] = {}
    mshi_records: list[dict[str, Any]] = []
    g27_checks: dict[str, Any] = {}

    for dname in COMPLETE_DATASETS:
        ds = load_complete_dataset(dname, root=data_root)
        views, y, K, is_text = ds["views"], ds["y"], ds["K"], ds["is_text"]
        n, V = len(y), len(views)
        print(f"\n=== Dataset: {dname} (n={n}, V={V}, K={K}, is_text={is_text}) ===", flush=True)
        controlled[dname] = {"n": n, "V": V, "K": K, "regimes": {}}
        theorem1_audit[dname] = {}

        # Oracle complete affinities (both knn and hetero-rbf for exact Theorem 1 reference)
        M_full = np.ones((n, V), dtype=bool)
        oracle_knn = _build_all_view_parts(views, M_full, ["knn"] * V, is_text=is_text, k_nn=15, device=device)
        v_mid = max(1, V // 2)
        hetero_modes = ["rbf" if v < v_mid else "knn" for v in range(V)]
        oracle_hetero = _build_all_view_parts(views, M_full, hetero_modes, is_text=is_text, k_nn=15, device=device)

        # Complete_G27 baseline ACC for drop computation
        complete_base_acc = None

        for reg in REGIMES:
            seed_metrics = []
            hole_fracs = []
            miss_rates = []
            comp_fracs = []
            cached_complete = None
            for s in args.seeds:
                M, vmodes = generate_protocol(reg, n, V, y, seed=s)
                if reg == "Class_Corr_MNAR_PureNoise":
                    rng_noise = np.random.default_rng(10000 + s)
                    views_use = [rng_noise.standard_normal(v.shape).astype(np.float32) for v in views]
                    is_text_use = False
                else:
                    views_use = views
                    is_text_use = is_text

                if reg == "Complete_G27":
                    if cached_complete is None:
                        cached_complete = _compute_embeddings_on_mask(
                            views_use, M, vmodes, K, is_text_use, device=device
                        )
                    embs, bundle = cached_complete
                else:
                    embs, bundle = _compute_embeddings_on_mask(
                        views_use, M, vmodes, K, is_text_use, device=device
                    )
                res_s = _cluster_embeddings(embs, M, y, K, seed=s)
                seed_metrics.append(res_s)
                hole_fracs.append(bundle["meta"]["hole_frac"])
                miss_rates.append(bundle["meta"]["missing_rate"])
                comp_fracs.append(bundle["meta"]["complete_sample_frac"])

                # Exact Theorem 1 decomposition audit on first seed for key regimes
                if s == args.seeds[0] and reg in (
                    "MCAR_70", "Unbalanced_Views", "Cohort_Block", "Cohort_Block_Heavy", "Hetero_Cohort"
                ):
                    ref_oracle = oracle_hetero if reg == "Hetero_Cohort" else oracle_knn
                    theorem1_audit[dname][reg] = audit_theorem1_decomposition(
                        ref_oracle, bundle["ops"], M, K, device=device
                    )

            agg = _aggregate_seed_dicts(seed_metrics)
            controlled[dname]["regimes"][reg] = {
                "missing_rate_mean": float(np.mean(miss_rates)),
                "complete_sample_frac_mean": float(np.mean(comp_fracs)),
                "hole_frac_mean": float(np.mean(hole_fracs)),
                "methods": agg,
            }

            if reg == "Complete_G27":
                complete_base_acc = agg["NormZero"]["acc_mean"]
                g27_checks[dname] = {
                    "NormZero_acc": agg["NormZero"]["acc_mean"],
                    "DeBias_IMSC_acc": agg["DeBias_IMSC"]["acc_mean"],
                    "DeBias_IMSC_delta_pp": 100.0 * (agg["DeBias_IMSC"]["acc_mean"] - agg["NormZero"]["acc_mean"]),
                    "DeBias_IMSC_NoGuard_acc": agg["DeBias_IMSC_NoGuard"]["acc_mean"],
                    "DeBias_IMSC_NoGuard_delta_pp": 100.0 * (agg["DeBias_IMSC_NoGuard"]["acc_mean"] - agg["NormZero"]["acc_mean"]),
                    "NormZero_nmi": agg["NormZero"]["nmi_mean"],
                    "DeBias_IMSC_nmi": agg["DeBias_IMSC"]["nmi_mean"],
                    "DeBias_IMSC_nmi_delta_pp": 100.0 * (agg["DeBias_IMSC"]["nmi_mean"] - agg["NormZero"]["nmi_mean"]),
                    "mshi_complete": agg["DeBias_IMSC"]["mshi_mean"],
                }
            elif reg not in ("Class_Corr_MNAR", "Class_Corr_MNAR_PureNoise"):
                # Collect orthogonal-missingness records for label-free MSHI correlation / AUROC
                for mname in ("NormZero", "AvailAvg", "PIC_Exact", "NormAvail", "CenteredZero", "CentAvail", "DeBias_IMSC"):
                    mshi_records.append({
                        "dataset": dname,
                        "regime": reg,
                        "method": mname,
                        "is_cohort": reg in ("Cohort_Block", "Cohort_Block_Heavy", "Hetero_Cohort"),
                        "mshi": agg[mname]["mshi_mean"],
                        "mshi_excess": agg[mname]["mshi_excess_mean"],
                        "mshi_max_cos2": agg[mname]["mshi_max_cos2_mean"],
                        "acc": agg[mname]["acc_mean"],
                        "acc_drop": float(complete_base_acc - agg[mname]["acc_mean"]),
                    })

            print(
                f"  [{reg:24s}] hole={np.mean(hole_fracs):.3f} | "
                f"NZ={agg['NormZero']['acc_mean']:.3f}({agg['NormZero']['mshi_mean']:.3f}) "
                f"PIC={agg['PIC_Exact']['acc_mean']:.3f}({agg['PIC_Exact']['mshi_mean']:.3f}) "
                f"NA={agg['NormAvail']['acc_mean']:.3f}({agg['NormAvail']['mshi_mean']:.3f}) "
                f"CA={agg['CentAvail']['acc_mean']:.3f}({agg['CentAvail']['mshi_mean']:.3f}) "
                f"DB={agg['DeBias_IMSC']['acc_mean']:.3f}({agg['DeBias_IMSC']['mshi_mean']:.3f})",
                flush=True,
            )

    # Part 4: Real-World Naturally Incomplete Multi-View Suite (ZERO synthetic mask!)
    real_incomplete: dict[str, Any] = {}
    for dname in REAL_INCOMPLETE_DATASETS:
        ds = load_real_incomplete_dataset(dname, root=data_root)
        views, M, y, K, is_text = ds["views"], ds["M"], ds["y"], ds["K"], ds["is_text"]
        n, V = len(y), len(views)
        hosp = None
        if "hospitals" in ds:
            u_h = sorted(set(ds["hospitals"]))
            hosp = np.array([u_h.index(h) for h in ds["hospitals"]], dtype=np.int64)
        print(f"\n=== Real Natural-Missing Dataset: {dname} (n={n}, V={V}, K={K}, miss={1-M.mean():.3f}) ===", flush=True)
        embs_real, bundle_real = _compute_embeddings_on_mask(
            views, M, ["knn"] * V, K, is_text, device=device
        )
        hole_frac = bundle_real["meta"]["hole_frac"]
        seed_metrics = [
            _cluster_embeddings(embs_real, M, y, K, seed=s, extra_group_labels=hosp)
            for s in args.seeds
        ]
        agg = _aggregate_seed_dicts(seed_metrics)
        real_incomplete[dname] = {
            "n": n,
            "V": V,
            "K": K,
            "missing_rate": float(1.0 - M.mean()),
            "complete_sample_frac": float(M.all(axis=1).mean()),
            "hole_frac": float(hole_frac),
            "view_obs_rates": M.mean(axis=0).tolist(),
            "methods": agg,
        }
        print(
            f"  [Natural] hole={hole_frac:.3f} | "
            f"NZ={agg['NormZero']['acc_mean']:.3f}({agg['NormZero']['mshi_mean']:.3f}) "
            f"PIC={agg['PIC_Exact']['acc_mean']:.3f}({agg['PIC_Exact']['mshi_mean']:.3f}) "
            f"NA={agg['NormAvail']['acc_mean']:.3f}({agg['NormAvail']['mshi_mean']:.3f}) "
            f"CA={agg['CentAvail']['acc_mean']:.3f}({agg['CentAvail']['mshi_mean']:.3f}) "
            f"DB={agg['DeBias_IMSC']['acc_mean']:.3f}({agg['DeBias_IMSC']['mshi_mean']:.3f})",
            flush=True,
        )

    # Aggregate MSHI diagnostics & regime-group summaries (strictly separating primary vs guard regimes per G7)
    def _mshi_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        m_vals = np.array([r["mshi"] for r in recs], dtype=np.float64)
        e_vals = np.array([r["mshi_excess"] for r in recs], dtype=np.float64)
        drops = np.array([r["acc_drop"] for r in recs], dtype=np.float64)
        rho_m, p_m = spearmanr(m_vals, drops)
        rho_e, p_e = spearmanr(e_vals, drops)
        aurocs = {}
        for thr in (0.05, 0.10, 0.15, 0.20):
            labels = (drops >= thr).astype(int)
            if 0 < labels.sum() < len(labels):
                aurocs[f"drop_ge_{int(thr*100)}pp"] = {
                    "auroc_mshi": float(roc_auc_score(labels, m_vals)),
                    "auroc_excess": float(roc_auc_score(labels, e_vals)),
                    "n_pos": int(labels.sum()),
                    "n_neg": int((1 - labels).sum()),
                }
        return {
            "n_cells": len(recs),
            "spearman_rho_mshi_vs_accdrop": float(rho_m),
            "spearman_p_mshi": float(p_m),
            "spearman_rho_excess_vs_accdrop": float(rho_e),
            "spearman_p_excess": float(p_e),
            "hijack_detection_auroc": aurocs,
        }

    cohort_recs = [r for r in mshi_records if r["is_cohort"]]
    mshi_summary = {
        "all_orthogonal_regimes": _mshi_stats(mshi_records),
        "cohort_regimes_only": _mshi_stats(cohort_recs),
    }

    # Regime-group aggregate summaries (G7: separate standard MCAR/imvc-audit vs structured non-uniform vs MNAR)
    regime_groups = {
        "standard_imvc_audit_P1_P4": ["imvc_P1_r50", "imvc_P2_r50", "imvc_P3_r50", "imvc_P4_r50"],
        "random_MCAR_70": ["MCAR_70"],
        "primary_structured_nonuniform": ["Unbalanced_Views", "Cohort_Block", "Cohort_Block_Heavy", "Hetero_Cohort"],
        "primary_cohort_only": ["Cohort_Block", "Cohort_Block_Heavy", "Hetero_Cohort"],
        "hetero_cohort_only": ["Hetero_Cohort"],
        "cohort_block_heavy_only": ["Cohort_Block_Heavy"],
        "mnar_real_features": ["Class_Corr_MNAR"],
        "mnar_pure_noise_control": ["Class_Corr_MNAR_PureNoise"],
    }
    group_summary: dict[str, Any] = {}
    for gname, rlist in regime_groups.items():
        group_summary[gname] = {}
        for mname in CORE_METHODS:
            accs = [controlled[d]["regimes"][r]["methods"][mname]["acc_mean"] for d in COMPLETE_DATASETS for r in rlist]
            nmis = [controlled[d]["regimes"][r]["methods"][mname]["nmi_mean"] for d in COMPLETE_DATASETS for r in rlist]
            mshis = [controlled[d]["regimes"][r]["methods"][mname]["mshi_mean"] for d in COMPLETE_DATASETS for r in rlist]
            group_summary[gname][mname] = {
                "acc_mean": float(np.mean(accs)),
                "nmi_mean": float(np.mean(nmis)),
                "mshi_mean": float(np.mean(mshis)),
            }
        # Paired Wilcoxon DeBias_IMSC vs CentAvail and vs NormAvail on this group
        db_accs = [controlled[d]["regimes"][r]["methods"]["DeBias_IMSC"]["acc_mean"] for d in COMPLETE_DATASETS for r in rlist]
        for cmp_name in ("NormZero", "AvailAvg", "PIC_Exact", "NormAvail", "CentAvail"):
            cmp_accs = [controlled[d]["regimes"][r]["methods"][cmp_name]["acc_mean"] for d in COMPLETE_DATASETS for r in rlist]
            diffs = np.array(db_accs) - np.array(cmp_accs)
            pval = None
            if np.any(np.abs(diffs) > 1e-12):
                try:
                    pval = float(wilcoxon(diffs).pvalue)
                except Exception:
                    pval = None
            group_summary[gname][f"delta_DeBias_vs_{cmp_name}_acc_pp"] = float(100.0 * np.mean(diffs))
            group_summary[gname][f"wilcoxon_p_vs_{cmp_name}"] = pval

    payload = {
        "meta": {
            "experiment": "AR105-08_Phase0_Microscope",
            "hardware": hw,
            "tensor_ops_dtype": "float32",
            "allow_tf32": False,
            "spectral_eig_dtype": "float64",
            "seeds": args.seeds,
            "total_elapsed_s": time.perf_counter() - t_start,
        },
        "g27_complete_guard": g27_checks,
        "mshi_summary": mshi_summary,
        "group_summary": group_summary,
        "theorem1_audit": theorem1_audit,
        "controlled_results": controlled,
        "real_incomplete_results": real_incomplete,
    }
    _atomic_write_json(Path(args.out), payload)
    print(f"\n[Phase0] DONE in {time.perf_counter() - t_start:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
