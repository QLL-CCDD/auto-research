"""Stage-0b Real Public Vision & Tabular Multi-Architecture Model Selection Suite for AR105-03 (COS-PPI).

Incorporates External Review Fixes A1–A4:
  - Stage-0b focuses strictly on zero-training ImageNet-V2 + Folktables (CIFAR-100 deferred to Tier-1).
  - Leak-free ImageNet-V2 pool: 32 cross-family <90M timm models pre-screened strictly by published
    ImageNet-1k val top-1 band 78%-83% (224px) — ZERO peeking at ImageNet-V2!
    Plus Wide-Span Stress Sub-Pool (including resnet18/vit_tiny/densenet121/efficientnet_b0).
  - Pre-flight label sanity check: resnet50.tv_in1k on 500 ImageNet-V2 images verifying ~63.2% top-1.
  - Every model strictly calls timm.data.resolve_model_data_config(model) to prevent ViT norm mismatch.
  - Single cached 32x10,000 FP32 softmax pass -> ZERO extra GPU cost to evaluate ALL 3 organic proxies:
      (a) single_family_cnn (frozen independent resnet34d soft-label expected loss)
      (b) autoeval_self_conf (AutoEval ICML 2024 original model self-confidence proxy)
      (c) pool_ensemble_consensus (Veto-1C 32-model equal-weight ensemble consensus proxy)
  - Both 0-1 error AND Brier loss reported side-by-side.
  - All 15 arms evaluated including Veto-1A (cos_ppi_r0), Veto-1B (uncentered_svd_reppi rank r+1),
    COS-PPI (Shared-Z Only, X_i = Z_i), and COS-PPI ([Z_i, F_m]).
  - Co-primary metrics: Pairwise MSE Ratio, Top-1 Acc, Top-1 Regret, and 95% Winner-Set Size (M-1) & Cov,
    plus real empirical lambda_m* spread, oracle R^2, and standardized vs unstandardized singular spectra.
  - Folktables (ACSIncome & ACSPublicCoverage): CA_train (35k) + CA_val (10k) competitive band screening
    (zero peeking at TX/NY), tested on state-disjoint TX & NY (N=10,000), with all 3 organic proxies.

Strictly uses probe_seeds=[0, 1] (never touches holdout_seeds=[101, 202, 303]).
Strictly enforces torch.float32 + allow_tf32=False on a single physical GPU (G12).
"""

from __future__ import annotations

import json
import os
import platform
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import cos_ppi_core as core

# G12: Strict FP32, no TF32
torch.set_default_dtype(torch.float32)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    DEVICE = torch.device("cuda:0")
    GPU_NAME = torch.cuda.get_device_name(0)
else:
    DEVICE = torch.device("cpu")
    GPU_NAME = "CPU"

PROBE_SEEDS = [0, 1]
MAX_PARAMS = 90_000_000
EVAL_METHODS = [
    "labeled_only",
    "diag_ppi",
    "shared_ppi",
    "pair_ppi",
    "hodge_pair_ppi",
    "full_reppi",
    "gcv_ridge_reppi",
    "centered_gcv_ridge_reppi",
    "unlab_cov_reppi",
    "collabeval_svd",
    "pas",
    "uncentered_svd_reppi",
    "cos_ppi_r0",
    "cos_ppi_shared_z",
    "cos_ppi",
]
INFER_METHODS = {
    "labeled_only",
    "diag_ppi",
    "shared_ppi",
    "hodge_pair_ppi",
    "gcv_ridge_reppi",
    "uncentered_svd_reppi",
    "cos_ppi_r0",
    "cos_ppi_shared_z",
    "cos_ppi",
}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Generic Evaluation Engine on Real (L_full, F_full) Matrices
# ---------------------------------------------------------------------------
def diagnose_real_matrix(
    L_full: np.ndarray,
    F_full: np.ndarray,
    family_ids: np.ndarray,
    model_names: list[str],
    family_names: list[str],
) -> dict[str, Any]:
    """Compute real cross-family correlations, oracle R^2, lambda_m* spread, and standardized vs raw SVD spectra."""
    N_tot, M = L_full.shape
    mu_true = L_full.mean(axis=0)
    corrs = np.zeros(M, dtype=np.float64)
    r2s = np.zeros(M, dtype=np.float64)
    lams_oracle = np.zeros(M, dtype=np.float64)
    for m in range(M):
        std_l = float(np.std(L_full[:, m]))
        std_f = float(np.std(F_full[:, m]))
        if std_l > 1e-12 and std_f > 1e-12:
            c = float(np.cov(L_full[:, m], F_full[:, m], ddof=1)[0, 1])
            corrs[m] = c / (std_l * std_f)
            r2s[m] = corrs[m] ** 2
            lams_oracle[m] = c / (std_f * std_f)

    fam_summary = {}
    for fid, fname in enumerate(family_names):
        idx = np.where(family_ids == fid)[0]
        if len(idx) == 0:
            continue
        fam_summary[fname] = {
            "count": int(len(idx)),
            "mean_loss": round(float(np.mean(mu_true[idx])), 5),
            "min_loss": round(float(np.min(mu_true[idx])), 5),
            "mean_corr_lf": round(float(np.mean(corrs[idx])), 4),
            "mean_oracle_r2": round(float(np.mean(r2s[idx])), 4),
            "mean_oracle_lambda": round(float(np.mean(lams_oracle[idx])), 4),
            "std_oracle_lambda": round(float(np.std(lams_oracle[idx])), 4),
        }

    # External Review A1: Compare standardized vs unstandardized singular spectra of P F_full
    Lp = L_full - L_full.mean(axis=1, keepdims=True)
    Fp = F_full - F_full.mean(axis=1, keepdims=True)
    Fp_c = Fp - Fp.mean(axis=0, keepdims=True)
    f_std = np.sqrt(np.mean(Fp_c * Fp_c, axis=0))
    Fp_s = np.divide(Fp_c, np.maximum(f_std[None, :], 1e-10))
    _, _, _, svd_std_rect = core.select_gd_rank(Fp_s, effective_cols=M - 1, n_lab=100, use_square_2858=False)
    _, _, _, svd_std_2858 = core.select_gd_rank(Fp_s, effective_cols=M - 1, n_lab=100, use_square_2858=True)
    _, _, _, svd_raw_rect = core.select_gd_rank(Fp_c, effective_cols=M - 1, n_lab=100, use_square_2858=False)

    n_fam = len(family_names)
    fam_L = np.column_stack([Lp[:, family_ids == f].mean(axis=1) for f in range(n_fam)])
    fam_F = np.column_stack([Fp[:, family_ids == f].mean(axis=1) for f in range(n_fam)])
    corr_fam_L = np.corrcoef(fam_L, rowvar=False).tolist()
    corr_fam_F = np.corrcoef(fam_F, rowvar=False).tolist()

    order = np.argsort(mu_true)
    top5 = [
        {
            "rank": r + 1,
            "model": model_names[int(order[r])],
            "family": family_names[int(family_ids[order[r]])],
            "true_loss": round(float(mu_true[order[r]]), 5),
            "corr_lf": round(float(corrs[order[r]]), 4),
            "oracle_r2": round(float(r2s[order[r]]), 4),
            "oracle_lambda": round(float(lams_oracle[order[r]]), 4),
        }
        for r in range(min(5, M))
    ]
    return {
        "N_total": int(N_tot),
        "M": int(M),
        "top1_vs_top2_gap": round(float(mu_true[order[1]] - mu_true[order[0]]), 5),
        "top5_models": top5,
        "family_summary": fam_summary,
        "lambda_range": [round(float(np.min(lams_oracle)), 4), round(float(np.max(lams_oracle)), 4)],
        "lambda_std": round(float(np.std(lams_oracle)), 4),
        "oracle_r2_mean": round(float(np.mean(r2s)), 4),
        "oracle_r2_range": [round(float(np.min(r2s)), 4), round(float(np.max(r2s)), 4)],
        "svd_unlabeled_contrast_spectrum": {
            "standardized_rect_omega": svd_std_rect,
            "standardized_square_2858": svd_std_2858,
            "unstandardized_rect_omega": svd_raw_rect,
        },
        "family_contrast_corr_L": [[round(float(v), 4) for v in row] for row in corr_fam_L],
        "family_contrast_corr_F": [[round(float(v), 4) for v in row] for row in corr_fam_F],
    }


def evaluate_real_benchmark(
    L_full: np.ndarray,
    F_full: np.ndarray,
    family_ids: np.ndarray,
    model_names: list[str],
    family_names: list[str],
    *,
    dataset_name: str,
    proxy_name: str,
    loss_name: str,
    n_list: tuple[int, ...] = (50, 100, 200),
    N_unlab: int = 5000,
    n_mc_per_seed: int = 100,  # 2 probe seeds x 100 = 200 MC draws total
    n_boot: int = 500,
) -> dict[str, Any]:
    """Run 200 without-replacement MC draws across probe_seeds=[0, 1] for all 15 arms."""
    t0 = time.time()
    N_tot, M = L_full.shape
    N_un = min(int(N_unlab), N_tot - max(n_list))
    mu_true = L_full.mean(axis=0)
    true_best = int(np.argmin(mu_true))
    is_binary = loss_name == "zero_one"

    diag = diagnose_real_matrix(L_full, F_full, family_ids, model_names, family_names)
    gd_r = diag["svd_unlabeled_contrast_spectrum"]["standardized_rect_omega"]["r_selected"]
    print(
        f"\n  [{dataset_name} | {proxy_name} | {loss_name}] N_tot={N_tot}, M={M}, "
        f"Top1={diag['top5_models'][0]['model']} ({diag['top5_models'][0]['family']}, "
        f"loss={diag['top5_models'][0]['true_loss']:.4f}), gap12={diag['top1_vs_top2_gap']:.4f}, "
        f"lam_range={diag['lambda_range']} (std={diag['lambda_std']:.3f}), R2={diag['oracle_r2_mean']:.3f}, GD_r={gd_r}",
        flush=True,
    )

    by_n: dict[str, Any] = {}
    for n in n_list:
        acc: dict[str, dict[str, list[float]]] = {
            m: {"mse": [], "cross_mse": [], "top1": [], "regret": [], "ws_cov": [], "ws_size": [], "r_sel": []}
            for m in EVAL_METHODS
        }
        per_seed_top1: dict[str, dict[int, list[float]]] = {
            m: {s: [] for s in PROBE_SEEDS} for m in EVAL_METHODS
        }

        for p_seed in PROBE_SEEDS:
            rng = np.random.default_rng(
                p_seed * 100000 + abs(hash((dataset_name, proxy_name, loss_name, n))) % 50000
            )
            for _ in range(n_mc_per_seed):
                idx = rng.choice(N_tot, size=n + N_un, replace=False)
                lab_idx = idx[:n]
                un_idx = idx[n:]
                L_lab = L_full[lab_idx]
                F_lab = F_full[lab_idx]
                F_un = F_full[un_idx]

                res_all = core.run_all_methods(
                    L_lab, F_lab, F_un,
                    methods=EVAL_METHODS,
                    infer_methods=INFER_METHODS,
                    n_boot=n_boot,
                    seed=int(rng.integers(0, 2**31 - 1)),
                    is_binary=is_binary,
                    use_official_ppi_py=False,
                )
                for m_name, res in res_all.items():
                    acc[m_name]["mse"].append(core.pairwise_mse_from_est(res, mu_true))
                    acc[m_name]["cross_mse"].append(core.cross_family_pairwise_mse(res, mu_true, family_ids))
                    top1 = int(res["top1"])
                    hit = 1.0 if top1 == true_best else 0.0
                    acc[m_name]["top1"].append(hit)
                    per_seed_top1[m_name][p_seed].append(hit)
                    acc[m_name]["regret"].append(float(mu_true[top1] - mu_true[true_best]))
                    if "winner_set" in res:
                        acc[m_name]["ws_cov"].append(1.0 if true_best in res["winner_set"] else 0.0)
                        acc[m_name]["ws_size"].append(float(res["winner_set_size"]))
                    if "svd_meta" in res and "r_selected" in res["svd_meta"]:
                        acc[m_name]["r_sel"].append(float(res["svd_meta"]["r_selected"]))

        lab_mse = float(np.mean(acc["labeled_only"]["mse"]))
        lab_cross = float(np.mean(acc["labeled_only"]["cross_mse"]))
        methods_out: dict[str, Any] = {}
        print(f"    --- n={n}, N_un={N_un} (200 MC across probe_seeds=[0,1]) ---", flush=True)
        for m_name in EVAL_METHODS:
            mse_m = float(np.mean(acc[m_name]["mse"]))
            cross_m = float(np.mean(acc[m_name]["cross_mse"]))
            top1_pct = 100.0 * float(np.mean(acc[m_name]["top1"]))
            regret_m = float(np.mean(acc[m_name]["regret"]))
            entry: dict[str, Any] = {
                "mse": round(mse_m, 7),
                "mse_ratio_vs_lab": round(mse_m / max(1e-12, lab_mse), 4),
                "cross_mse_ratio_vs_lab": round(cross_m / max(1e-12, lab_cross), 4),
                "top1_acc_pct": round(top1_pct, 2),
                "top1_acc_by_seed_pct": {
                    str(s): round(100.0 * float(np.mean(per_seed_top1[m_name][s])), 2) for s in PROBE_SEEDS
                },
                "regret": round(regret_m, 6),
            }
            if acc[m_name]["ws_cov"]:
                entry["ws95_cov_pct"] = round(100.0 * float(np.mean(acc[m_name]["ws_cov"])), 2)
                entry["ws95_size"] = round(float(np.mean(acc[m_name]["ws_size"])), 2)
            if acc[m_name]["r_sel"]:
                entry["mean_r_selected"] = round(float(np.mean(acc[m_name]["r_sel"])), 2)
            methods_out[m_name] = entry
            if m_name in (
                "labeled_only", "diag_ppi", "shared_ppi", "hodge_pair_ppi",
                "gcv_ridge_reppi", "centered_gcv_ridge_reppi", "unlab_cov_reppi",
                "pas", "uncentered_svd_reppi", "cos_ppi_r0", "cos_ppi_shared_z", "cos_ppi",
            ):
                ws_s = f" | WS95 cov={entry['ws95_cov_pct']:5.1f}% sz={entry['ws95_size']:4.1f}" if "ws95_cov_pct" in entry else ""
                print(
                    f"      {m_name:24s}: MSE={entry['mse_ratio_vs_lab']:6.3f}x (xFam={entry['cross_mse_ratio_vs_lab']:6.3f}x) "
                    f"| Top1={entry['top1_acc_pct']:5.1f}% | Reg={entry['regret']:.5f}{ws_s}",
                    flush=True,
                )

        comp_baselines = (
            "labeled_only", "diag_ppi", "shared_ppi", "hodge_pair_ppi",
            "gcv_ridge_reppi", "centered_gcv_ridge_reppi", "unlab_cov_reppi", "pas",
            "uncentered_svd_reppi", "cos_ppi_r0",
        )
        best_base_top1_name = max(comp_baselines, key=lambda b: methods_out[b]["top1_acc_pct"])
        best_base_mse_name = min(comp_baselines, key=lambda b: methods_out[b]["mse"])
        # Also compare specifically against the 5 main contract baselines
        contract_bases = ("labeled_only", "diag_ppi", "hodge_pair_ppi", "gcv_ridge_reppi", "pas")
        best_contract_top1 = max(contract_bases, key=lambda b: methods_out[b]["top1_acc_pct"])
        best_contract_mse = min(contract_bases, key=lambda b: methods_out[b]["mse"])

        by_n[str(n)] = {
            "n": n,
            "N_un": N_un,
            "n_mc_total": n_mc_per_seed * len(PROBE_SEEDS),
            "lab_mse_raw": round(lab_mse, 7),
            "methods": methods_out,
            "comparison_vs_strongest_baseline": {
                "best_all_baseline_top1_name": best_base_top1_name,
                "best_all_baseline_top1_pct": methods_out[best_base_top1_name]["top1_acc_pct"],
                "cos_delta_top1_vs_all_pp": round(
                    methods_out["cos_ppi"]["top1_acc_pct"] - methods_out[best_base_top1_name]["top1_acc_pct"], 2
                ),
                "cos_shared_z_delta_top1_vs_all_pp": round(
                    methods_out["cos_ppi_shared_z"]["top1_acc_pct"] - methods_out[best_base_top1_name]["top1_acc_pct"], 2
                ),
                "best_all_baseline_mse_name": best_base_mse_name,
                "best_all_baseline_mse_ratio_vs_lab": methods_out[best_base_mse_name]["mse_ratio_vs_lab"],
                "cos_mse_reduction_x_vs_all_base": round(
                    methods_out[best_base_mse_name]["mse"] / max(1e-12, methods_out["cos_ppi"]["mse"]), 3
                ),
                "cos_shared_z_mse_reduction_x_vs_all_base": round(
                    methods_out[best_base_mse_name]["mse"] / max(1e-12, methods_out["cos_ppi_shared_z"]["mse"]), 3
                ),
                "best_contract_base_top1_name": best_contract_top1,
                "cos_delta_top1_vs_contract_pp": round(
                    methods_out["cos_ppi"]["top1_acc_pct"] - methods_out[best_contract_top1]["top1_acc_pct"], 2
                ),
                "best_contract_base_mse_name": best_contract_mse,
                "cos_mse_reduction_x_vs_contract_base": round(
                    methods_out[best_contract_mse]["mse"] / max(1e-12, methods_out["cos_ppi"]["mse"]), 3
                ),
                "cos_shared_z_mse_reduction_x_vs_contract_base": round(
                    methods_out[best_contract_mse]["mse"] / max(1e-12, methods_out["cos_ppi_shared_z"]["mse"]), 3
                ),
                "cos_mse_reduction_x_vs_labeled_only": round(
                    lab_mse / max(1e-12, methods_out["cos_ppi"]["mse"]), 3
                ),
                "cos_shared_z_mse_reduction_x_vs_labeled_only": round(
                    lab_mse / max(1e-12, methods_out["cos_ppi_shared_z"]["mse"]), 3
                ),
                "cos_ws95_size_reduction_pct_vs_contract_base": round(
                    100.0
                    * (
                        1.0
                        - methods_out["cos_ppi"]["ws95_size"]
                        / max(
                            1e-9,
                            methods_out[best_contract_mse].get(
                                "ws95_size", methods_out["labeled_only"]["ws95_size"]
                            ),
                        )
                    ),
                    2,
                ),
            },
        }

    return {
        "dataset": dataset_name,
        "proxy": proxy_name,
        "loss": loss_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "diagnostics": diag,
        "results_by_n": by_n,
    }


# ---------------------------------------------------------------------------
# Suite 1: Leak-Free ImageNet-V2 (32 Real <90M Vision Models in IN1k 78-83% Band)
# ---------------------------------------------------------------------------
# External Review A4: Pre-screened strictly by published ImageNet-1k val top-1 (78%-83%, 224px).
VISION_BAND_SPECS: list[tuple[str, list[str]]] = [
    (
        "ResNet_ResNeXt",
        [
            "resnet50.a1_in1k",          # IN1k 79.9%
            "resnet50.a2_in1k",          # IN1k 79.8%
            "resnet50d",                 # IN1k 80.5%
            "resnet101.a1h_in1k",        # IN1k 81.5%
            "resnet101d",                # IN1k 82.3%
            "resnext50_32x4d.a1h_in1k",  # IN1k 81.1%
            "seresnet50",                # IN1k 80.3%
            "wide_resnet50_2.racm_in1k", # IN1k 81.5%
            "resnet101.a1_in1k",
            "resnext50_32x4d",
        ],
    ),
    (
        "ConvNeXt",
        [
            "convnext_atto_ols.a2_in1k",     # IN1k 78.0%
            "convnext_femto_ols.d1_in1k",    # IN1k 78.5%
            "convnext_pico.d1_in1k",         # IN1k 79.5%
            "convnext_nano.d1h_in1k",        # IN1k 80.8%
            "convnext_nano.in12k_ft_in1k",   # IN1k 81.7%
            "convnext_tiny.fb_in1k",         # IN1k 82.1%
            "convnext_tiny.in12k_ft_in1k",   # IN1k 82.9%
            "convnext_small.fb_in1k",        # IN1k 83.1%
            "convnext_tiny",
            "convnext_small",
        ],
    ),
    (
        "ViT_DeiT",
        [
            "deit_small_patch16_224",                    # IN1k 79.9%
            "deit_base_patch16_224",                     # IN1k 81.8%
            "deit3_small_patch16_224.fb_in1k",           # IN1k 81.4%
            "deit3_medium_patch16_224.fb_in1k",          # IN1k 83.0%
            "vit_small_patch16_224.augreg_in1k",         # IN1k 78.8%
            "vit_small_patch16_224.augreg_in21k_ft_in1k",# IN1k 81.4%
            "vit_base_patch16_224.augreg_in1k",          # IN1k 79.2%
            "vit_base_patch16_224.augreg2_in21k_ft_in1k",# IN1k 81.8%
            "vit_small_patch16_224",
            "vit_base_patch16_224",
        ],
    ),
    (
        "Swin_Eff_RegNet",
        [
            "swin_tiny_patch4_window7_224",   # IN1k 81.2%
            "swin_small_patch4_window7_224",  # IN1k 83.0%
            "efficientnet_b1",                # IN1k 79.1%
            "efficientnet_b2",                # IN1k 80.6%
            "efficientnet_b3",                # IN1k 82.0%
            "tf_efficientnetv2_s.in1k",       # IN1k 82.6%
            "regnety_032.ra_in1k",            # IN1k 82.0%
            "densenet161",                    # IN1k 78.7%
            "densenet201",
            "efficientnet_b4",
        ],
    ),
]

# Wide-Span Stress Sub-Pool extra models (to test Vulnerability D: weak outliers like ResNet-18 mixed in)
WIDE_SPAN_EXTRA_MODELS = [
    ("resnet18", 0),
    ("vit_tiny_patch16_224", 2),
    ("densenet121", 3),
    ("efficientnet_b0", 3),
]
VISION_PROXY_NAME = "resnet34d"
SANITY_CHECK_MODEL = "resnet50.tv_in1k"


def resolve_vision_pool() -> tuple[list[tuple[str, int, int]], list[str]]:
    import timm

    selected: list[tuple[str, int, int]] = []
    family_names = [f[0] for f in VISION_BAND_SPECS]
    for fid, (fname, candidates) in enumerate(VISION_BAND_SPECS):
        count = 0
        for m_name in candidates:
            if count >= 8:
                break
            try:
                m = timm.create_model(m_name, pretrained=False)
                n_params = sum(p.numel() for p in m.parameters())
                del m
                if n_params >= MAX_PARAMS:
                    continue
                selected.append((m_name, fid, int(n_params)))
                count += 1
            except Exception:
                continue
        assert count == 8, f"Could not find 8 <90M models for family {fname}, got {count}"
    return selected, family_names


def download_imagenet_v2(data_root: Path) -> Path:
    """Download official ImageNet-V2 matched-frequency (10,000 real images)."""
    for cand in (
        data_root / "imagenetv2-matched-frequency-format-val",
        data_root / "imagenetv2-matched-frequency",
    ):
        if cand.exists() and (cand / "0").exists() and len(list(cand.glob("*/*.jpeg"))) >= 9900:
            return cand
    data_root.mkdir(parents=True, exist_ok=True)
    tar_path = data_root / "imagenetv2-matched-frequency.tar.gz"
    hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    urls = [
        f"{hf_base}/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
        "https://hf-mirror.com/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
        "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
        "https://s3-us-west-2.amazonaws.com/imagenetv2public/imagenetv2-matched-frequency-format-val.tar.gz",
    ]
    if not tar_path.exists() or tar_path.stat().st_size < 100_000_000:
        last_err = None
        for url in urls:
            try:
                print(f"Downloading ImageNet-V2 from {url} ...", flush=True)
                urllib.request.urlretrieve(url, tar_path)
                if tar_path.stat().st_size >= 100_000_000:
                    break
            except Exception as exc:
                last_err = exc
                print(f"  Mirror failed ({exc}), trying next...", flush=True)
        else:
            raise RuntimeError(f"All ImageNet-V2 mirrors failed: {last_err}")

    print("Extracting ImageNet-V2 archive ...", flush=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(data_root)
    for cand in (
        data_root / "imagenetv2-matched-frequency-format-val",
        data_root / "imagenetv2-matched-frequency",
    ):
        if cand.exists() and (cand / "0").exists():
            return cand
    for p in data_root.iterdir():
        if p.is_dir() and (p / "0").exists():
            return p
    raise RuntimeError(f"Could not locate extracted ImageNet-V2 class dirs in {data_root}")


class ImageNetV2Dataset(Dataset):
    def __init__(self, root: Path, transform: Any, limit: int | None = None):
        self.samples: list[tuple[Path, int]] = []
        for cls_idx in range(1000):
            cls_dir = root / str(cls_idx)
            if not cls_dir.exists():
                continue
            for img_p in sorted(cls_dir.iterdir()):
                if img_p.suffix.lower() in (".jpeg", ".jpg", ".png"):
                    self.samples.append((img_p, cls_idx))
        if limit is not None:
            # Strided deterministic subset across all classes for sanity check
            step = max(1, len(self.samples) // limit)
            self.samples = self.samples[::step][:limit]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        from PIL import Image

        p, y = self.samples[idx]
        with Image.open(p) as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, y


@torch.no_grad()
def forward_timm_probs(
    inv2_dir: Path, m_name: str, batch_size: int = 128, limit: int | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    import timm

    model = timm.create_model(m_name, pretrained=True).to(DEVICE).float().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < MAX_PARAMS, f"Model {m_name} exceeds 90M params: {n_params}"
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    ds = ImageNetV2Dataset(inv2_dir, tf, limit=limit)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    probs_list = []
    labels_list = []
    for xb, yb in dl:
        xb = xb.to(DEVICE, dtype=torch.float32, non_blocking=True)
        logits = model(xb)
        probs = torch.softmax(logits.float(), dim=-1)
        probs_list.append(probs.cpu().numpy().astype(np.float32))
        labels_list.append(yb.numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0), int(n_params)


def run_imagenet_v2_suite(data_root: Path) -> dict[str, Any]:
    print("\n================ SUITE 1: ImageNet-V2 (32 Real <90M IN1k 78-83% Band Models, FP32) ================", flush=True)
    t0 = time.time()
    inv2_dir = download_imagenet_v2(data_root)

    # External Review A4: Label alignment sanity check with resnet50.tv_in1k on 500 images (~63.2% expected)
    print(f"  [Sanity Check] Running {SANITY_CHECK_MODEL} on 500 ImageNet-V2 images ...", flush=True)
    p_chk, y_chk500, _ = forward_timm_probs(inv2_dir, SANITY_CHECK_MODEL, batch_size=128, limit=500)
    sanity_acc = 100.0 * float(np.mean(p_chk.argmax(1) == y_chk500))
    print(f"  [Sanity Check] {SANITY_CHECK_MODEL} 500-image top-1 acc = {sanity_acc:.2f}% (expected ~63.2%)", flush=True)
    assert 55.0 <= sanity_acc <= 72.0, f"ImageNet-V2 label alignment check FAILED: {sanity_acc:.2f}%"

    pool_spec, family_names = resolve_vision_pool()
    M_main = len(pool_spec)
    all_specs = list(pool_spec) + [(m, fid, 0) for m, fid in WIDE_SPAN_EXTRA_MODELS]
    M_all = len(all_specs)

    # Run frozen independent CNN proxy (resnet34d)
    print(f"  Running frozen CNN proxy: {VISION_PROXY_NAME} ...", flush=True)
    q_cnn, y_true, proxy_params = forward_timm_probs(inv2_dir, VISION_PROXY_NAME)
    N_tot = len(y_true)
    proxy_acc = 100.0 * float(np.mean(q_cnn.argmax(1) == y_true))
    print(f"  ImageNet-V2: {N_tot} images | Proxy {VISION_PROXY_NAME} ({proxy_params/1e6:.2f}M) acc={proxy_acc:.2f}%", flush=True)

    # Cache single FP32 forward pass for all 36 models (32 main band + 4 wide-span extras)
    cache_dir = data_root / "inv2_probs_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_ar = np.arange(N_tot)

    L_01_all = np.zeros((N_tot, M_all), dtype=np.float64)
    L_brier_all = np.zeros((N_tot, M_all), dtype=np.float64)
    F_cnn_01_all = np.zeros((N_tot, M_all), dtype=np.float64)
    F_cnn_brier_all = np.zeros((N_tot, M_all), dtype=np.float64)
    F_self_01_all = np.zeros((N_tot, M_all), dtype=np.float64)
    F_self_brier_all = np.zeros((N_tot, M_all), dtype=np.float64)

    pred_cls_all = np.zeros((N_tot, M_all), dtype=np.int32)
    p_norm2_all = np.zeros((N_tot, M_all), dtype=np.float64)
    q_ens_main = np.zeros((N_tot, 1000), dtype=np.float64)
    model_records = []

    for m_idx, (m_name, fid, _) in enumerate(all_specs):
        tm = time.time()
        probs, y_chk, n_params = forward_timm_probs(inv2_dir, m_name)
        assert np.array_equal(y_chk, y_true)
        probs64 = probs.astype(np.float64)
        pred_cls = np.argmax(probs64, axis=1)
        max_conf = np.max(probs64, axis=1)
        p_norm2 = np.sum(probs64 * probs64, axis=1)
        p_true = probs64[idx_ar, y_true]

        L_01_all[:, m_idx] = (pred_cls != y_true).astype(np.float64)
        L_brier_all[:, m_idx] = p_norm2 - 2.0 * p_true + 1.0

        # Proxy (a): Frozen single-family CNN expected loss
        F_cnn_01_all[:, m_idx] = 1.0 - q_cnn[idx_ar, pred_cls].astype(np.float64)
        F_cnn_brier_all[:, m_idx] = p_norm2 - 2.0 * np.sum(probs64 * q_cnn.astype(np.float64), axis=1) + 1.0

        # Proxy (b): AutoEval original self-confidence proxy (Boyeau et al., ICML 2024)
        F_self_01_all[:, m_idx] = 1.0 - max_conf
        F_self_brier_all[:, m_idx] = 1.0 - p_norm2

        pred_cls_all[:, m_idx] = pred_cls
        p_norm2_all[:, m_idx] = p_norm2
        if m_idx < M_main:
            q_ens_main += probs64 / float(M_main)
        np.save(cache_dir / f"p_{m_idx}.npy", probs)

        acc_pct = 100.0 * (1.0 - float(L_01_all[:, m_idx].mean()))
        model_records.append({
            "idx": m_idx,
            "pool": "main_78_83" if m_idx < M_main else "wide_span_extra",
            "name": m_name,
            "family": family_names[fid],
            "params": n_params,
            "imagenet_v2_acc_pct": round(acc_pct, 2),
            "brier": round(float(L_brier_all[:, m_idx].mean()), 5),
        })
        print(
            f"  [{m_idx+1:2d}/{M_all}] {m_name:44s} ({family_names[fid]:15s}, {n_params/1e6:5.1f}M) "
            f"acc={acc_pct:5.2f}% brier={L_brier_all[:, m_idx].mean():.4f} ({time.time()-tm:.1f}s)",
            flush=True,
        )

    # Proxy (c): Veto-1C 32-Model Pool-Ensemble Consensus Proxy (zero extra GPU cost!)
    F_ens_01_main = np.zeros((N_tot, M_main), dtype=np.float64)
    F_ens_brier_main = np.zeros((N_tot, M_main), dtype=np.float64)
    for m_idx in range(M_main):
        probs = np.load(cache_dir / f"p_{m_idx}.npy").astype(np.float64)
        F_ens_01_main[:, m_idx] = 1.0 - q_ens_main[idx_ar, pred_cls_all[:, m_idx]]
        F_ens_brier_main[:, m_idx] = p_norm2_all[:, m_idx] - 2.0 * np.sum(probs * q_ens_main, axis=1) + 1.0
        (cache_dir / f"p_{m_idx}.npy").unlink(missing_ok=True)
    for m_idx in range(M_main, M_all):
        (cache_dir / f"p_{m_idx}.npy").unlink(missing_ok=True)

    main_names = [x[0] for x in pool_spec]
    main_fids = np.array([x[1] for x in pool_spec], dtype=np.int64)

    # Evaluate Primary Leak-Free Band Pool (M=32) across ALL 3 proxies x 2 losses = 6 settings!
    evals = {
        "cnn_proxy__zero_one": evaluate_real_benchmark(
            L_01_all[:, :M_main], F_cnn_01_all[:, :M_main], main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name=f"single_family_cnn({VISION_PROXY_NAME})",
            loss_name="zero_one", N_unlab=5000,
        ),
        "cnn_proxy__brier": evaluate_real_benchmark(
            L_brier_all[:, :M_main], F_cnn_brier_all[:, :M_main], main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name=f"single_family_cnn({VISION_PROXY_NAME})",
            loss_name="brier", N_unlab=5000,
        ),
        "autoeval_self_conf__zero_one": evaluate_real_benchmark(
            L_01_all[:, :M_main], F_self_01_all[:, :M_main], main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name="autoeval_self_conf",
            loss_name="zero_one", N_unlab=5000,
        ),
        "autoeval_self_conf__brier": evaluate_real_benchmark(
            L_brier_all[:, :M_main], F_self_brier_all[:, :M_main], main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name="autoeval_self_conf",
            loss_name="brier", N_unlab=5000,
        ),
        "pool_ensemble_veto1c__zero_one": evaluate_real_benchmark(
            L_01_all[:, :M_main], F_ens_01_main, main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name="pool_ensemble_consensus(Veto-1C)",
            loss_name="zero_one", N_unlab=5000,
        ),
        "pool_ensemble_veto1c__brier": evaluate_real_benchmark(
            L_brier_all[:, :M_main], F_ens_brier_main, main_fids, main_names, family_names,
            dataset_name="ImageNet-V2(Band78-83)", proxy_name="pool_ensemble_consensus(Veto-1C)",
            loss_name="brier", N_unlab=5000,
        ),
    }

    # Vulnerability-D Wide-Span Stress Sub-Pool (replace 4 models with weak resnet18/vit_tiny/densenet121/eff_b0)
    wide_idx = list(range(0, 7)) + [32] + list(range(8, 16)) + list(range(16, 23)) + [33] + list(range(24, 30)) + [34, 35]
    wide_names = [all_specs[i][0] for i in wide_idx]
    wide_fids = np.array([all_specs[i][1] for i in wide_idx], dtype=np.int64)
    evals["wide_span_stress__cnn_proxy__brier"] = evaluate_real_benchmark(
        L_brier_all[:, wide_idx], F_cnn_brier_all[:, wide_idx], wide_fids, wide_names, family_names,
        dataset_name="ImageNet-V2(WideSpanStress)", proxy_name=f"single_family_cnn({VISION_PROXY_NAME})",
        loss_name="brier", N_unlab=5000,
    )

    res = {
        "dataset": "ImageNet-V2",
        "elapsed_sec": round(time.time() - t0, 2),
        "label_sanity_check": {"model": SANITY_CHECK_MODEL, "n_images": 500, "top1_acc_pct": round(sanity_acc, 2)},
        "proxy_cnn_model": VISION_PROXY_NAME,
        "proxy_cnn_acc_pct": round(proxy_acc, 2),
        "pool_ensemble_acc_pct": round(100.0 * float(np.mean(q_ens_main.argmax(1) == y_true)), 2),
        "models": model_records,
        "evaluations": evals,
    }
    atomic_write_json(Path(__file__).resolve().parent / "stage0b_imagenetv2.json", res)
    return res


# ---------------------------------------------------------------------------
# Suite 2: Tabular Geographic Shift (Folktables ACSIncome & ACSPublicCoverage)
# ---------------------------------------------------------------------------
class TabularNet(nn.Module):
    def __init__(self, in_dim: int, width: int, depth: int, dropout: float, residual: bool):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.residual = residual
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(width, width),
                )
            )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = h + blk(h) if self.residual else blk(h)
        return self.head(h).squeeze(-1)


def _train_tabular_mlp_fp32(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_evals: dict[str, np.ndarray],
    *,
    width: int,
    depth: int,
    dropout: float,
    residual: bool,
    wd: float,
    epochs: int = 18,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    Xtr = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    model = TabularNet(X_tr.shape[1], width, depth, dropout, residual).to(DEVICE).float()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    bs = 512
    n_tr = Xtr.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    preds = {}
    with torch.no_grad():
        for k, Xev in X_evals.items():
            x_t = torch.tensor(Xev, dtype=torch.float32, device=DEVICE)
            preds[k] = torch.sigmoid(model(x_t).float()).cpu().numpy().astype(np.float64)
    del Xtr, ytr, model
    torch.cuda.empty_cache()
    return preds


def run_folktables_suite(data_root: Path) -> dict[str, Any]:
    from folktables import ACSDataSource, ACSIncome, ACSPublicCoverage
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    print("\n================ SUITE 2: Folktables Geographic Shift (CA -> TX/NY, 32 Real Models) ================", flush=True)
    t0 = time.time()
    npz_path = data_root / "folktables_ca_tx_ny.npz"
    prepacked = np.load(npz_path) if npz_path.exists() else None
    if prepacked is None:
        ft_dir = data_root / "folktables"
        ft_dir.mkdir(parents=True, exist_ok=True)
        data_source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir=str(ft_dir))
        print("  Downloading Folktables ACS 2018 1-Year person data for CA, TX, NY ...", flush=True)
        ca_raw = data_source.get_data(states=["CA"], download=True)
        tx_raw = data_source.get_data(states=["TX"], download=True)
        ny_raw = data_source.get_data(states=["NY"], download=True)
    else:
        print(f"  Loaded official prepacked Folktables ACS 2018 1-Year arrays from {npz_path}", flush=True)
        ca_raw = tx_raw = ny_raw = None

    tasks = [
        ("ACSIncome", ACSIncome),
        ("ACSPublicCoverage", ACSPublicCoverage),
    ]
    family_names = ["XGBoost", "LightGBM", "MLP_ResNet", "RF_Logistic"]
    all_task_out: dict[str, Any] = {}

    for task_name, task_cls in tasks:
        tt = time.time()
        print(f"\n  >>> Folktables Task: {task_name} (Source=CA_train/CA_val -> Targets=TX, NY) <<<", flush=True)
        rng_split = np.random.default_rng(PROBE_SEEDS[0] + abs(hash(task_name)) % 10000)

        if prepacked is not None:
            X_ca_sub = prepacked[f"{task_name}_CA_X"].astype(np.float32)
            y_ca_sub = prepacked[f"{task_name}_CA_y"].astype(np.int32)
            X_tx_raw = prepacked[f"{task_name}_TX_X"].astype(np.float32)
            y_tx = prepacked[f"{task_name}_TX_y"].astype(np.int32)
            X_ny_raw = prepacked[f"{task_name}_NY_X"].astype(np.float32)
            y_ny = prepacked[f"{task_name}_NY_y"].astype(np.int32)
        else:
            X_ca, y_ca, _ = task_cls.df_to_numpy(ca_raw)
            X_tx, y_tx, _ = task_cls.df_to_numpy(tx_raw)
            X_ny, y_ny, _ = task_cls.df_to_numpy(ny_raw)

            def clean_sub(X: np.ndarray, y: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
                X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                y = y.astype(np.int32)
                if len(y) > cap:
                    idx = rng_split.choice(len(y), size=cap, replace=False)
                    X, y = X[idx], y[idx]
                return X, y

            X_ca_sub, y_ca_sub = clean_sub(X_ca, y_ca, 45000)
            X_tx_raw, y_tx = clean_sub(X_tx, y_tx, 15000)
            X_ny_raw, y_ny = clean_sub(X_ny, y_ny, 15000)

        # Source CA split strictly into CA_train (35k) + CA_val (10k) for leak-free competitive screening
        X_tr_raw, y_tr = X_ca_sub[:35000], y_ca_sub[:35000]
        X_val_raw, y_val = X_ca_sub[35000:], y_ca_sub[35000:]

        scaler = StandardScaler().fit(X_tr_raw)
        X_tr_s = scaler.transform(X_tr_raw).astype(np.float32)
        X_val_s = scaler.transform(X_val_raw).astype(np.float32)
        X_tx_s = scaler.transform(X_tx_raw).astype(np.float32)
        X_ny_s = scaler.transform(X_ny_raw).astype(np.float32)
        targets_raw = {"CA_val": (X_val_raw, y_val), "TX": (X_tx_raw, y_tx), "NY": (X_ny_raw, y_ny)}
        targets_s = {"CA_val": X_val_s, "TX": X_tx_s, "NY": X_ny_s}

        # Source-trained lightweight GBDT proxy (shallow XGBoost depth=3, 40 trees)
        proxy_gbdt = xgb.XGBClassifier(
            max_depth=3, n_estimators=40, learning_rate=0.1, subsample=0.8,
            random_state=PROBE_SEEDS[0] + 777, n_jobs=4, eval_metric="logloss",
        )
        proxy_gbdt.fit(X_tr_raw, y_tr)
        q_gbdt = {st: proxy_gbdt.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}

        # Train 10 candidates per family on CA_train, select top 8 per family strictly by CA_val Brier (no TX/NY peeking!)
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
            clf = xgb.XGBClassifier(**kw, random_state=PROBE_SEEDS[0] + idx, n_jobs=4, eval_metric="logloss")
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            val_brier = float(np.mean((p_map["CA_val"] - y_val) ** 2))
            cand_records.append({"name": m_name, "fid": 0, "val_brier": val_brier, "probs": p_map})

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
            clf = lgb.LGBMClassifier(**kw, random_state=PROBE_SEEDS[0] + 100 + idx, n_jobs=4, verbose=-1)
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            val_brier = float(np.mean((p_map["CA_val"] - y_val) ** 2))
            cand_records.append({"name": m_name, "fid": 1, "val_brier": val_brier, "probs": p_map})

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
            p_map = _train_tabular_mlp_fp32(X_tr_s, y_tr, targets_s, **kw, seed=PROBE_SEEDS[0] + 200 + idx)
            val_brier = float(np.mean((p_map["CA_val"] - y_val) ** 2))
            cand_records.append({"name": m_name, "fid": 2, "val_brier": val_brier, "probs": p_map})

        sk_cfgs = [
            ("rf_d8", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=PROBE_SEEDS[0] + 301, n_jobs=4)),
            ("rf_d12", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=PROBE_SEEDS[0] + 302, n_jobs=4)),
            ("rf_d16", RandomForestClassifier(n_estimators=100, max_depth=16, random_state=PROBE_SEEDS[0] + 303, n_jobs=4)),
            ("rf_d20", RandomForestClassifier(n_estimators=120, max_depth=20, random_state=PROBE_SEEDS[0] + 305, n_jobs=4)),
            ("et_d14", ExtraTreesClassifier(n_estimators=120, max_depth=14, random_state=PROBE_SEEDS[0] + 304, n_jobs=4)),
            ("et_d20", ExtraTreesClassifier(n_estimators=120, max_depth=20, random_state=PROBE_SEEDS[0] + 306, n_jobs=4)),
            ("logreg_c01", make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))),
            ("logreg_c1", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))),
            ("spline_lr_c01", make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2), LogisticRegression(C=0.1, max_iter=300))),
            ("spline_lr_c1", make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3), LogisticRegression(C=1.0, max_iter=300))),
        ]
        for m_name, clf in sk_cfgs:
            clf.fit(X_tr_raw, y_tr)
            p_map = {st: clf.predict_proba(X_raw)[:, 1].astype(np.float64) for st, (X_raw, _) in targets_raw.items()}
            val_brier = float(np.mean((p_map["CA_val"] - y_val) ** 2))
            cand_records.append({"name": m_name, "fid": 3, "val_brier": val_brier, "probs": p_map})

        # Select top 8 models per family strictly by CA_val Brier (leak-free competitive band!)
        selected_recs: list[dict[str, Any]] = []
        for fid in range(4):
            fam_recs = sorted([r for r in cand_records if r["fid"] == fid], key=lambda r: r["val_brier"])
            selected_recs.extend(fam_recs[:8])
        assert len(selected_recs) == 32

        model_names = [r["name"] for r in selected_recs]
        family_ids = np.array([r["fid"] for r in selected_recs], dtype=np.int64)

        state_results: dict[str, Any] = {}
        for st in ("TX", "NY"):
            _, y_ev = targets_raw[st]
            y_f = y_ev.astype(np.float64)
            P_mat = np.column_stack([r["probs"][st] for r in selected_recs])  # (N_ev, 32)
            Yhat = (P_mat >= 0.5).astype(np.float64)

            L_01 = (Yhat != y_f[:, None]).astype(np.float64)
            L_brier = (P_mat - y_f[:, None]) ** 2

            # Proxy (a): Shallow source-trained GBDT
            q = q_gbdt[st][:, None]
            F_gbdt_01 = Yhat * (1.0 - q) + (1.0 - Yhat) * q
            F_gbdt_brier = q * ((P_mat - 1.0) ** 2) + (1.0 - q) * (P_mat**2)

            # Proxy (b): AutoEval self-confidence proxy
            F_self_01 = np.minimum(P_mat, 1.0 - P_mat)
            F_self_brier = P_mat * (1.0 - P_mat)

            # Proxy (c): Veto-1C 32-Model Pool-Ensemble Consensus
            q_ens = P_mat.mean(axis=1, keepdims=True)
            F_ens_01 = Yhat * (1.0 - q_ens) + (1.0 - Yhat) * q_ens
            F_ens_brier = q_ens * ((P_mat - 1.0) ** 2) + (1.0 - q_ens) * (P_mat**2)

            state_results[st] = {
                "gbdt_proxy__zero_one": evaluate_real_benchmark(
                    L_01, F_gbdt_01, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="single_family_gbdt(depth3)",
                    loss_name="zero_one", N_unlab=10000,
                ),
                "gbdt_proxy__brier": evaluate_real_benchmark(
                    L_brier, F_gbdt_brier, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="single_family_gbdt(depth3)",
                    loss_name="brier", N_unlab=10000,
                ),
                "autoeval_self_conf__zero_one": evaluate_real_benchmark(
                    L_01, F_self_01, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="autoeval_self_conf",
                    loss_name="zero_one", N_unlab=10000,
                ),
                "autoeval_self_conf__brier": evaluate_real_benchmark(
                    L_brier, F_self_brier, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="autoeval_self_conf",
                    loss_name="brier", N_unlab=10000,
                ),
                "pool_ensemble_veto1c__zero_one": evaluate_real_benchmark(
                    L_01, F_ens_01, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="pool_ensemble_consensus(Veto-1C)",
                    loss_name="zero_one", N_unlab=10000,
                ),
                "pool_ensemble_veto1c__brier": evaluate_real_benchmark(
                    L_brier, F_ens_brier, family_ids, model_names, family_names,
                    dataset_name=f"{task_name}(CA->{st})", proxy_name="pool_ensemble_consensus(Veto-1C)",
                    loss_name="brier", N_unlab=10000,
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
            "states": state_results,
        }

    res = {
        "suite": "Folktables_Geographic_Shift",
        "elapsed_sec": round(time.time() - t0, 2),
        "tasks": all_task_out,
    }
    atomic_write_json(Path(__file__).resolve().parent / "stage0b_folktables.json", res)
    return res


def main() -> None:
    t_start = time.time()
    print(f"AR105-03 Stage-0b starting | GPU={GPU_NAME} | torch={torch.__version__} | allow_tf32=False", flush=True)
    data_root = Path("/root/qll/ar-exp/AR105-03/data")
    data_root.mkdir(parents=True, exist_ok=True)

    inv2_res = run_imagenet_v2_suite(data_root)
    folk_res = run_folktables_suite(data_root)

    payload = {
        "experiment_id": "AR105-03",
        "stage": "Stage-0b",
        "cifar100_status": "deferred_to_tier1_per_external_review_A4",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds_untouched": [101, 202, 303],
        "hardware": {
            "gpu_name": GPU_NAME,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "allow_tf32": False,
            "dtype": "torch.float32",
        },
        "suite1_vision": {
            "ImageNet-V2": inv2_res,
        },
        "suite2_tabular": folk_res,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    atomic_write_json(Path(__file__).resolve().parent / "stage0b_results.json", payload)
    print(f"\n=== STAGE-0b COMPLETE in {payload['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
