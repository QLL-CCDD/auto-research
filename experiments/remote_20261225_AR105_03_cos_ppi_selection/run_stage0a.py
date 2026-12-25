"""Stage-0a Verification Suite for AR105-03 (COS-PPI) — Incorporating External Review Fixes A1–A3.

Executes:
  - Official ppi_py verbatim parity check:
      lam_optim_mode="element" (Diagonal PPI++) & lam_optim_mode="overall" (Shared-Scalar PPI++)
  - A1: G27 Null Calibration & Simultaneous Winner-Set FWER (500 MC) across:
        M in {10, 30, 50} x n in {50, 60, 100, 200} x {gaussian, binary_01, binary_01_sparse_3to5pct}
        Distinguishes all-pairs strong FWER (M*(M-1)/2) vs Top-1 winner-set coverage (M-1 opponents),
        tests BOTH COS-PPI ([Z, F_m]) and COS-PPI (Shared-Z Only, X_i = Z_i),
        plus M=12 Winner's Curse diagnostic (1000 MC).
  - A2: Asymptotic Collapse & High-M Small-n Phase Transition vs all 15 baselines/ablations:
        S1 Single-Difficulty Asymmetric, S2 Two-Family M=40 n=50,
        S3 Noisy-15 M=50 n=60, S4 Homogeneous High-Quality Guardrail.
        Includes Veto-1A (cos_ppi_r0), Veto-1B (uncentered_svd_reppi rank r+1),
        COS-PPI (Shared-Z Only), COS-PPI ([Z, F_m]), and square-2.858 GD ablation.
  - A3: G37 Finite-Sample Twin Positive Control via tier1_harness + verify_g37_receipt.

Strictly uses probe_seeds=[0, 1] (never touches holdout_seeds=[101, 202, 303]).
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm

import cos_ppi_core as core
import tier1_harness as th

try:
    import torch

    torch.set_default_dtype(torch.float32)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        GPU_NAME = torch.cuda.get_device_name(0)
    else:
        GPU_NAME = "CPU"
    TORCH_VER = torch.__version__
except Exception:
    GPU_NAME = "NO_TORCH"
    TORCH_VER = "N/A"

PROBE_SEEDS = [0, 1]
OUT_PATH = Path(__file__).resolve().parent / "stage0a_results.json"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def verify_official_ppi_py_parity() -> dict[str, Any]:
    """Verify vectorized diag_ppi (element) & shared_ppi (overall) match official ppi_py verbatim."""
    rng = np.random.default_rng(PROBE_SEEDS[0] + 100)
    n, N, M = 100, 1000, 8
    Z = rng.normal(0, 2.0, size=(n + N, 1))
    L = Z + rng.normal(0, 0.5, size=(n + N, M))
    F = L + rng.normal(0, 0.8, size=(n + N, M))
    L_lab, F_lab, F_un = L[:n], F[:n], F[n:]

    d_vec = core.est_diag_ppi(L_lab, F_lab, F_un, use_official_ppi_py=False)["mu"]
    s_vec = core.est_shared_ppi(L_lab, F_lab, F_un, use_official_ppi_py=False)["mu"]

    ppi_ver = "missing"
    if core.HAS_PPI_PY:
        import ppi_py

        ppi_ver = getattr(ppi_py, "__version__", "installed")
        d_off = core.est_diag_ppi(L_lab, F_lab, F_un, use_official_ppi_py=True)["mu"]
        s_off = core.est_shared_ppi(L_lab, F_lab, F_un, use_official_ppi_py=True)["mu"]
        max_err_diag = float(np.max(np.abs(d_vec - d_off)))
        max_err_shared = float(np.max(np.abs(s_vec - s_off)))
        ok = max_err_diag < 1e-8 and max_err_shared < 1e-8
    else:
        max_err_diag = None
        max_err_shared = None
        ok = False

    return {
        "has_official_ppi_py": bool(core.HAS_PPI_PY),
        "ppi_py_version": ppi_ver,
        "element_mode_label": "lam_optim_mode='element' (Diagonal PPI++)",
        "overall_mode_label": "lam_optim_mode='overall' (Shared-Scalar PPI++)",
        "max_abs_diff_element": max_err_diag,
        "max_abs_diff_overall": max_err_shared,
        "parity_ok": ok,
    }


# ---------------------------------------------------------------------------
# A1: G27 Null Calibration + Simultaneous Winner-Set FWER + Winner's Curse
# ---------------------------------------------------------------------------
def sample_null_batch(
    rng: np.random.Generator, M: int, n: int, N: int, loss_type: str, single_weak: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate shared-item all-equal null data (mu_1 = ... = mu_M) with asymmetric proxies."""
    tot = n + N
    n_weak = 1 if single_weak else max(1, M // 5)
    n_strong = M - n_weak

    if loss_type == "gaussian":
        Z = rng.normal(0.0, 2.0, size=(tot, 1))
        eps = rng.normal(0.0, 0.5, size=(tot, M))
        L = Z + eps  # Exact E[L_m] = 0 for all m
        F = np.empty_like(L)
        F[:, :n_strong] = L[:, :n_strong] + rng.normal(0.0, 0.25, size=(tot, n_strong))
        F[:, n_strong:] = 0.2 * L[:, n_strong:] + rng.normal(0.0, 4.0, size=(tot, n_weak))
    elif loss_type == "binary_01":
        Z = rng.normal(0.0, 1.5, size=(tot, 1))
        eps = rng.normal(0.0, 0.5, size=(tot, M))
        latent = Z + eps
        L = (latent > 0.0).astype(np.float64)  # Exact E[L_m] = 0.5 for all m (~20% pairwise disagreement)
        F = np.empty_like(L)
        F[:, :n_strong] = norm.cdf((latent[:, :n_strong] + rng.normal(0.0, 0.25, size=(tot, n_strong))) / 0.6)
        F[:, n_strong:] = norm.cdf((0.25 * latent[:, n_strong:] + rng.normal(0.0, 2.0, size=(tot, n_weak))) / 1.5)
    elif loss_type == "binary_01_sparse_3to5pct":
        # External Review A3: Sparse 3%-5% pairwise disagreement Bernoulli null (extreme n=50 guard!)
        # With sigma_Z = 2.0, sigma_eps = 0.14 -> pairwise disagreement prob ~ 4.4% (~2.2 items out of n=50!)
        Z = rng.normal(0.0, 2.0, size=(tot, 1))
        eps = rng.normal(0.0, 0.14, size=(tot, M))
        latent = Z + eps
        L = (latent > 0.0).astype(np.float64)  # Exact E[L_m] = 0.5 for all m!
        F = np.empty_like(L)
        F[:, :n_strong] = norm.cdf((latent[:, :n_strong] + rng.normal(0.0, 0.20, size=(tot, n_strong))) / 0.5)
        F[:, n_strong:] = norm.cdf((0.20 * latent[:, n_strong:] + rng.normal(0.0, 2.0, size=(tot, n_weak))) / 1.5)
    else:
        raise ValueError(loss_type)

    return L[:n], F[:n], F[n:]


def run_a1_null_calibration() -> dict[str, Any]:
    print("\n=== Running A1: G27 Null Calibration & Simultaneous Winner-Set FWER (500 MC) ===", flush=True)
    t0 = time.time()
    n_mc = 500
    N = 2000
    n_boot = 1000
    cells = []

    grid = (
        [(M, n, "gaussian") for M in (10, 30, 50) for n in (60, 100, 200)]
        + [(M, n, "binary_01") for M in (10, 30, 50) for n in (50, 60, 100, 200)]
        + [(M, n, "binary_01_sparse_3to5pct") for M in (10, 30, 50) for n in (50, 60, 100)]
    )

    for idx, (M, n, loss_type) in enumerate(grid):
        seed_cell = PROBE_SEEDS[idx % 2] * 10000 + M * 100 + n + (abs(hash(loss_type)) % 5000)
        rng = np.random.default_rng(seed_cell)
        is_bin = loss_type.startswith("binary_01")
        mu_true = np.full(M, 0.5 if is_bin else 0.0, dtype=np.float64)
        iu, ju = np.triu_indices(M, k=1)

        cos_pair_cov_all, cos_pair_cov_asym = [], []
        cosz_pair_cov_all, cosz_pair_cov_asym = [], []
        cos_fwer_allpairs = 0
        cos_top1_ws_miss = 0
        cosz_fwer_allpairs = 0
        cosz_top1_ws_miss = 0
        cos_mse_list, cosz_mse_list, lab_mse_list, diag_mse_list, shared_mse_list = [], [], [], [], []
        diag_top1_counts = np.zeros(M, dtype=np.int64)
        cos_top1_counts = np.zeros(M, dtype=np.int64)
        cosz_top1_counts = np.zeros(M, dtype=np.int64)
        diag_fwer_hits = 0
        disagree_rates = []
        nan_count = 0

        for mc in range(n_mc):
            L_lab, F_lab, F_un = sample_null_batch(rng, M, n, N, loss_type)
            if is_bin and mc < 20:
                disagree_rates.append(float(np.mean(L_lab[:, 0] != L_lab[:, 1])))
            res_lab = core.est_labeled_only(L_lab, F_lab, F_un, do_infer=False)
            res_diag = core.est_diag_ppi(
                L_lab, F_lab, F_un, use_official_ppi_py=False,
                do_infer=(mc < 200), n_boot=n_boot, rng=rng, is_binary=is_bin,
            )
            res_shared = core.est_shared_ppi(L_lab, F_lab, F_un, use_official_ppi_py=False, do_infer=False)
            res_cos = core.est_cos_ppi(
                L_lab, F_lab, F_un, include_own_f=True,
                do_infer=True, n_boot=n_boot, rng=rng, is_binary=is_bin,
            )
            res_cosz = core.est_cos_ppi(
                L_lab, F_lab, F_un, include_own_f=False,
                do_infer=True, n_boot=n_boot, rng=rng, is_binary=is_bin,
            )

            if (
                not np.all(np.isfinite(res_cos["mu"]))
                or not np.all(np.isfinite(res_cos["se_pair"]))
                or not np.all(np.isfinite(res_cosz["mu"]))
                or not np.all(np.isfinite(res_cosz["se_pair"]))
            ):
                nan_count += 1
                continue

            lab_mse_list.append(core.pairwise_mse_from_est(res_lab, mu_true))
            diag_mse_list.append(core.pairwise_mse_from_est(res_diag, mu_true))
            shared_mse_list.append(core.pairwise_mse_from_est(res_shared, mu_true))
            cos_mse_list.append(core.pairwise_mse_from_est(res_cos, mu_true))
            cosz_mse_list.append(core.pairwise_mse_from_est(res_cosz, mu_true))

            diag_top1_counts[res_diag["top1"]] += 1
            cos_top1_counts[res_cos["top1"]] += 1
            cosz_top1_counts[res_cosz["top1"]] += 1

            # Pairwise 95% CI coverage
            diff_c = np.abs(res_cos["mu"][:, None] - res_cos["mu"][None, :])
            cos_pair_cov_all.append(float(np.mean(diff_c[iu, ju] <= res_cos["ci_half_pair"][iu, ju] + 1e-12)))
            cos_pair_cov_asym.append(float(diff_c[0, M - 1] <= res_cos["ci_half_pair"][0, M - 1] + 1e-12))

            diff_z = np.abs(res_cosz["mu"][:, None] - res_cosz["mu"][None, :])
            cosz_pair_cov_all.append(float(np.mean(diff_z[iu, ju] <= res_cosz["ci_half_pair"][iu, ju] + 1e-12)))
            cosz_pair_cov_asym.append(float(diff_z[0, M - 1] <= res_cosz["ci_half_pair"][0, M - 1] + 1e-12))

            # Strong All-Pairs FWER (M*(M-1)/2 pairs under all-equal null)
            if res_cos["winner_set_allpairs_size"] < M:
                cos_fwer_allpairs += 1
            if res_cosz["winner_set_allpairs_size"] < M:
                cosz_fwer_allpairs += 1
            # Top-1 winner-set marginal miss rate for designated true winner m*=0 (M-1 opponents)
            if 0 not in res_cos["winner_set"]:
                cos_top1_ws_miss += 1
            if 0 not in res_cosz["winner_set"]:
                cosz_top1_ws_miss += 1
            if mc < 200 and res_diag["winner_set_allpairs_size"] < M:
                diag_fwer_hits += 1

        fwer_rate = cos_fwer_allpairs / float(n_mc)
        fwer_ci = binomtest(cos_fwer_allpairs, n_mc).proportion_ci(method="exact")
        fwer_z_rate = cosz_fwer_allpairs / float(n_mc)
        fwer_z_ci = binomtest(cosz_fwer_allpairs, n_mc).proportion_ci(method="exact")
        top1_miss_rate = cos_top1_ws_miss / float(n_mc)
        top1_miss_z_rate = cosz_top1_ws_miss / float(n_mc)

        lab_mse = float(np.mean(lab_mse_list))
        diag_mse_ratio = float(np.mean(diag_mse_list)) / max(1e-12, lab_mse)
        shared_mse_ratio = float(np.mean(shared_mse_list)) / max(1e-12, lab_mse)
        cos_mse_ratio = float(np.mean(cos_mse_list)) / max(1e-12, lab_mse)
        cosz_mse_ratio = float(np.mean(cosz_mse_list)) / max(1e-12, lab_mse)

        fair_share = 1.0 / float(M)
        diag_wc_mult = float(np.max(diag_top1_counts) / float(n_mc)) / fair_share
        cos_wc_mult = float(np.max(cos_top1_counts) / float(n_mc)) / fair_share
        cosz_wc_mult = float(np.max(cosz_top1_counts) / float(n_mc)) / fair_share

        cell = {
            "loss_type": loss_type,
            "M": M,
            "n": n,
            "N": N,
            "n_mc": n_mc,
            "nan_count": nan_count,
            "mean_pair_disagree_rate": round(float(np.mean(disagree_rates)), 4) if disagree_rates else None,
            "cos_pair_ci95_cov_mean": round(float(np.mean(cos_pair_cov_all)), 4),
            "cos_pair_ci95_cov_asym0M": round(float(np.mean(cos_pair_cov_asym)), 4),
            "cos_sim_fwer_allpairs": round(fwer_rate, 4),
            "cos_sim_fwer_allpairs_ci95_ub": round(float(fwer_ci.high), 4),
            "cos_top1_ws_miss_rate": round(top1_miss_rate, 4),
            "cos_shared_z_pair_ci95_cov_mean": round(float(np.mean(cosz_pair_cov_all)), 4),
            "cos_shared_z_sim_fwer_allpairs": round(fwer_z_rate, 4),
            "cos_shared_z_sim_fwer_allpairs_ci95_ub": round(float(fwer_z_ci.high), 4),
            "cos_shared_z_top1_ws_miss_rate": round(top1_miss_z_rate, 4),
            "cos_mse_ratio_vs_lab": round(cos_mse_ratio, 4),
            "cos_shared_z_mse_ratio_vs_lab": round(cosz_mse_ratio, 4),
            "diag_mse_ratio_vs_lab": round(diag_mse_ratio, 4),
            "shared_mse_ratio_vs_lab": round(shared_mse_ratio, 4),
            "diag_winners_curse_mult": round(diag_wc_mult, 3),
            "cos_winners_curse_mult": round(cos_wc_mult, 3),
            "cos_shared_z_winners_curse_mult": round(cosz_wc_mult, 3),
            "diag_sim_fwer_200mc": round(diag_fwer_hits / 200.0, 4),
        }
        cells.append(cell)
        d_str = f" dis={cell['mean_pair_disagree_rate']:.3f}" if disagree_rates else ""
        print(
            f"  [{loss_type:24s} M={M:2d} n={n:3d}{d_str}] "
            f"COS cov={cell['cos_pair_ci95_cov_mean']:.3f} FWER={cell['cos_sim_fwer_allpairs']:.3f}(UB={cell['cos_sim_fwer_allpairs_ci95_ub']:.3f}) "
            f"Top1Miss={top1_miss_rate:.3f} | "
            f"SharedZ cov={cell['cos_shared_z_pair_ci95_cov_mean']:.3f} FWER={fwer_z_rate:.3f}(UB={cell['cos_shared_z_sim_fwer_allpairs_ci95_ub']:.3f}) | "
            f"MSE: COS={cos_mse_ratio:.2f}x SZ={cosz_mse_ratio:.2f}x Diag={diag_mse_ratio:.2f}x",
            flush=True,
        )

    # Exact M=12, n=100 Winner's Curse Benchmark (11 strong + 1 weak proxy, 1000 MC)
    rng_wc = np.random.default_rng(PROBE_SEEDS[1] + 12100)
    M_wc, n_wc, n_mc_wc = 12, 100, 1000
    diag_wc_sel = np.zeros(M_wc, dtype=np.int64)
    cos_wc_sel = np.zeros(M_wc, dtype=np.int64)
    cosz_wc_sel = np.zeros(M_wc, dtype=np.int64)
    lab_wc_sel = np.zeros(M_wc, dtype=np.int64)
    diag_wc_mses, cos_wc_mses, cosz_wc_mses, lab_wc_mses = [], [], [], []
    mu0_wc = np.zeros(M_wc)
    for _ in range(n_mc_wc):
        L_lab, F_lab, F_un = sample_null_batch(rng_wc, M_wc, n_wc, N, "gaussian", single_weak=True)
        rl = core.est_labeled_only(L_lab, F_lab, F_un)
        rd = core.est_diag_ppi(L_lab, F_lab, F_un, use_official_ppi_py=False)
        rc = core.est_cos_ppi(L_lab, F_lab, F_un, include_own_f=True)
        rz = core.est_cos_ppi(L_lab, F_lab, F_un, include_own_f=False)
        lab_wc_sel[rl["top1"]] += 1
        diag_wc_sel[rd["top1"]] += 1
        cos_wc_sel[rc["top1"]] += 1
        cosz_wc_sel[rz["top1"]] += 1
        lab_wc_mses.append(core.pairwise_mse_from_est(rl, mu0_wc))
        diag_wc_mses.append(core.pairwise_mse_from_est(rd, mu0_wc))
        cos_wc_mses.append(core.pairwise_mse_from_est(rc, mu0_wc))
        cosz_wc_mses.append(core.pairwise_mse_from_est(rz, mu0_wc))

    weak_idx = M_wc - 1
    fair_wc = 1.0 / M_wc
    wc_demo = {
        "M": M_wc,
        "n": n_wc,
        "N": N,
        "n_mc": n_mc_wc,
        "fair_share_pct": round(100.0 * fair_wc, 2),
        "diag_weak_model_top1_pct": round(100.0 * diag_wc_sel[weak_idx] / n_mc_wc, 2),
        "diag_winners_curse_ratio": round((diag_wc_sel[weak_idx] / n_mc_wc) / fair_wc, 2),
        "cos_weak_model_top1_pct": round(100.0 * cos_wc_sel[weak_idx] / n_mc_wc, 2),
        "cos_winners_curse_ratio": round((cos_wc_sel[weak_idx] / n_mc_wc) / fair_wc, 2),
        "cos_shared_z_weak_model_top1_pct": round(100.0 * cosz_wc_sel[weak_idx] / n_mc_wc, 2),
        "cos_shared_z_winners_curse_ratio": round((cosz_wc_sel[weak_idx] / n_mc_wc) / fair_wc, 2),
        "lab_weak_model_top1_pct": round(100.0 * lab_wc_sel[weak_idx] / n_mc_wc, 2),
        "diag_mse_ratio_vs_lab": round(float(np.mean(diag_wc_mses) / np.mean(lab_wc_mses)), 2),
        "cos_mse_ratio_vs_lab": round(float(np.mean(cos_wc_mses) / np.mean(lab_wc_mses)), 2),
        "cos_shared_z_mse_ratio_vs_lab": round(float(np.mean(cosz_wc_mses) / np.mean(lab_wc_mses)), 2),
    }
    print(
        f"  [M=12 Winner's Curse Demo] Weak-proxy Top-1 share: Diag={wc_demo['diag_weak_model_top1_pct']}% "
        f"({wc_demo['diag_winners_curse_ratio']}x vs fair {wc_demo['fair_share_pct']}%) | "
        f"COS={wc_demo['cos_weak_model_top1_pct']}% ({wc_demo['cos_winners_curse_ratio']}x) | "
        f"SharedZ={wc_demo['cos_shared_z_weak_model_top1_pct']}% ({wc_demo['cos_shared_z_winners_curse_ratio']}x)",
        flush=True,
    )

    # Formal tier1_harness.verify_g27_null_calibration receipt
    def g27_sample_packed(g: np.random.Generator) -> np.ndarray:
        L_lab, F_lab, F_un = sample_null_batch(g, 10, 100, 1000, "gaussian")
        return np.vstack([L_lab, F_lab, F_un])

    def g27_pval_fn(arr: np.ndarray) -> float:
        L_lab, F_lab, F_un = arr[:100], arr[100:200], arr[200:]
        res = core.est_cos_ppi(L_lab, F_lab, F_un, do_infer=True, n_boot=500, rng=np.random.default_rng(7))
        return 0.01 if res["winner_set_allpairs_size"] < L_lab.shape[1] else 0.5

    g27_harness_receipt = th.verify_g27_null_calibration(
        g27_pval_fn, g27_sample_packed, n_trials=400, alpha=0.05, max_type1_slack=0.03, seed=202700
    )

    # Contract grid checks (standard gaussian + binary_01) AND sparse_3to5pct guard
    std_cells = [c for c in cells if c["loss_type"] in ("gaussian", "binary_01")]
    sparse_cells = [c for c in cells if c["loss_type"] == "binary_01_sparse_3to5pct"]
    cov_min = min(c["cos_pair_ci95_cov_mean"] for c in std_cells)
    cov_max = max(c["cos_pair_ci95_cov_mean"] for c in std_cells)
    fwer_ub_max = max(c["cos_sim_fwer_allpairs_ci95_ub"] for c in cells)
    fwer_z_ub_max = max(c["cos_shared_z_sim_fwer_allpairs_ci95_ub"] for c in cells)
    nans = sum(c["nan_count"] for c in cells)
    a1_pass = (
        (0.92 <= cov_min)
        and (cov_max <= 0.98)
        and (fwer_ub_max <= 0.08)
        and (nans == 0)
        and bool(g27_harness_receipt["g27_null_calibration_ok"])
    )

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "cells": cells,
        "winners_curse_m12_demo": wc_demo,
        "g27_harness_receipt": g27_harness_receipt,
        "summary": {
            "std_cov_min": cov_min,
            "std_cov_max": cov_max,
            "sparse_cov_min": min(c["cos_pair_ci95_cov_mean"] for c in sparse_cells),
            "sparse_cov_max": max(c["cos_pair_ci95_cov_mean"] for c in sparse_cells),
            "fwer_allpairs_max": max(c["cos_sim_fwer_allpairs"] for c in cells),
            "fwer_allpairs_ci95_ub_max": fwer_ub_max,
            "shared_z_fwer_allpairs_ci95_ub_max": fwer_z_ub_max,
            "total_nans": nans,
            "a1_pass": a1_pass,
        },
    }


# ---------------------------------------------------------------------------
# A2: Asymptotic Collapse & High-M Small-n Phase Transition vs All 15 Baselines
# ---------------------------------------------------------------------------
def sample_a2_scenario(
    rng: np.random.Generator, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = 2000
    if name == "S1_single_diff_asym":
        M, n = 10, 100
        tot = n + N
        mu_true = np.array([0.0, 0.16, 0.20, 0.24, 0.28, 0.14, 0.22, 0.26, 0.30, 0.35])
        family_ids = np.array([0] * 5 + [1] * 5)
        Z = rng.normal(0.0, 2.0, size=(tot, 1))
        eps = rng.normal(0.0, 0.5, size=(tot, M))
        L = Z + mu_true[None, :] + eps
        F = np.empty_like(L)
        F[:, :5] = L[:, :5] + rng.normal(0.0, 0.25, size=(tot, 5))
        F[:, 5:] = 0.20 * L[:, 5:] + rng.normal(0.0, 1.5, size=(tot, 5))
    elif name == "S2_two_family_M40_n50":
        M, n = 40, 50
        tot = n + N
        family_ids = np.array([0] * 20 + [1] * 20)
        mu_true = np.zeros(M)
        mu_true[0] = 0.12
        mu_true[1:20] = np.linspace(0.18, 0.55, 19)
        mu_true[20] = 0.00
        mu_true[21:] = np.linspace(0.14, 0.55, 19)

        Z_glob = rng.normal(0.0, 1.5, size=(tot, 1))
        Z_f0 = rng.normal(0.0, 1.4, size=(tot, 1))
        Z_f1 = rng.normal(0.0, 1.4, size=(tot, 1))
        eps = rng.normal(0.0, 0.30, size=(tot, M))
        L = Z_glob + mu_true[None, :] + eps
        L[:, :20] += Z_f0
        L[:, 20:] += Z_f1

        F = np.empty_like(L)
        F[:, :20] = L[:, :20] + rng.normal(0.0, 0.30, size=(tot, 20))
        F[:, 20:] = 0.60 * (Z_glob + Z_f1) + mu_true[None, 20:] + rng.normal(0.0, 1.30, size=(tot, 20))
    elif name == "S3_noisy15_M50_n60":
        M, n = 50, 60
        tot = n + N
        family_ids = np.array([0] * 15 + [1] * 20 + [2] * 15)
        mu_true = np.zeros(M)
        mu_true[0:15] = np.linspace(0.13, 0.55, 15)
        mu_true[15] = 0.00
        mu_true[16:35] = np.linspace(0.14, 0.55, 19)
        mu_true[35] = 0.11
        mu_true[36:50] = np.linspace(0.16, 0.55, 14)

        Z_glob = rng.normal(0.0, 1.5, size=(tot, 1))
        Z_f0 = rng.normal(0.0, 1.3, size=(tot, 1))
        Z_f1 = rng.normal(0.0, 1.3, size=(tot, 1))
        Z_f2 = rng.normal(0.0, 1.3, size=(tot, 1))
        eps = rng.normal(0.0, 0.30, size=(tot, M))
        L = Z_glob + mu_true[None, :] + eps
        L[:, 0:15] += Z_f0
        L[:, 15:35] += Z_f1
        L[:, 35:50] += Z_f2

        F = np.empty_like(L)
        F[:, 0:15] = L[:, 0:15] + rng.normal(0.0, 0.25, size=(tot, 15))
        F[:, 15:35] = 0.70 * (Z_glob + Z_f1) + mu_true[None, 15:35] + rng.normal(0.0, 1.10, size=(tot, 20))
        F[:, 35:50] = 0.50 * (Z_glob + Z_f2) + mu_true[None, 35:50] + rng.normal(0.0, 3.00, size=(tot, 15))
    elif name == "S4_homogeneous_guard":
        M, n = 20, 100
        tot = n + N
        family_ids = np.zeros(M, dtype=np.int64)
        mu_true = np.linspace(0.0, 0.45, M)
        Z = rng.normal(0.0, 1.5, size=(tot, 1))
        eps = rng.normal(0.0, 0.5, size=(tot, M))
        L = Z + mu_true[None, :] + eps
        F = L + rng.normal(0.0, 0.30, size=(tot, M))
    else:
        raise ValueError(name)

    return L[:n], F[:n], F[n:], mu_true, family_ids


def run_a2_phase_transition() -> dict[str, Any]:
    print("\n=== Running A2: Asymptotic Collapse & High-M Small-n Phase Transition (All 16 Arms) ===", flush=True)
    t0 = time.time()
    n_mc = 200
    n_boot = 1000
    scenarios = [
        "S1_single_diff_asym",
        "S2_two_family_M40_n50",
        "S3_noisy15_M50_n60",
        "S4_homogeneous_guard",
    ]
    infer_set = {
        "labeled_only", "diag_ppi", "hodge_pair_ppi", "gcv_ridge_reppi",
        "uncentered_svd_reppi", "cos_ppi_r0", "cos_ppi_shared_z", "cos_ppi",
    }
    out_scenarios: dict[str, Any] = {}

    for s_idx, s_name in enumerate(scenarios):
        rng = np.random.default_rng(PROBE_SEEDS[s_idx % 2] * 50000 + s_idx * 1000 + 77)
        acc: dict[str, dict[str, list[float]]] = {
            m: {"mse": [], "cross_mse": [], "top1": [], "regret": [], "ws_cov": [], "ws_size": [], "r_sel": []}
            for m in core.ALL_METHODS
        }
        svd_spec_sample: dict[str, Any] = {}
        for mc in range(n_mc):
            L_lab, F_lab, F_un, mu_true, fam_ids = sample_a2_scenario(rng, s_name)
            if mc == 0:
                # External Review A1: Compare standardized vs unstandardized singular spectra of P F_un
                Fp = F_un - F_un.mean(axis=1, keepdims=True)
                Fp_c = Fp - Fp.mean(axis=0, keepdims=True)
                f_std = np.sqrt(np.mean(Fp_c * Fp_c, axis=0))
                Fp_s = np.divide(Fp_c, np.maximum(f_std[None, :], 1e-10))
                M_cur = F_un.shape[1]
                _, _, _, meta_std_rect = core.select_gd_rank(Fp_s, M_cur - 1, L_lab.shape[0], use_square_2858=False)
                _, _, _, meta_std_2858 = core.select_gd_rank(Fp_s, M_cur - 1, L_lab.shape[0], use_square_2858=True)
                _, _, _, meta_raw_rect = core.select_gd_rank(Fp_c, M_cur - 1, L_lab.shape[0], use_square_2858=False)
                svd_spec_sample = {
                    "standardized_rect_omega": meta_std_rect,
                    "standardized_square_2858": meta_std_2858,
                    "unstandardized_rect_omega": meta_raw_rect,
                }
            true_best = int(np.argmin(mu_true))
            res_all = core.run_all_methods(
                L_lab, F_lab, F_un,
                methods=core.ALL_METHODS,
                infer_methods=infer_set,
                n_boot=n_boot,
                seed=int(rng.integers(0, 2**31 - 1)),
                is_binary=False,
                use_official_ppi_py=False,
            )
            for m_name, res in res_all.items():
                acc[m_name]["mse"].append(core.pairwise_mse_from_est(res, mu_true))
                acc[m_name]["cross_mse"].append(core.cross_family_pairwise_mse(res, mu_true, fam_ids))
                top1 = int(res["top1"])
                acc[m_name]["top1"].append(1.0 if top1 == true_best else 0.0)
                acc[m_name]["regret"].append(float(mu_true[top1] - mu_true[true_best]))
                if "winner_set" in res:
                    acc[m_name]["ws_cov"].append(1.0 if true_best in res["winner_set"] else 0.0)
                    acc[m_name]["ws_size"].append(float(res["winner_set_size"]))
                if "svd_meta" in res and "r_selected" in res["svd_meta"]:
                    acc[m_name]["r_sel"].append(float(res["svd_meta"]["r_selected"]))

        lab_mse = float(np.mean(acc["labeled_only"]["mse"]))
        lab_cross = float(np.mean(acc["labeled_only"]["cross_mse"]))
        summary_m: dict[str, Any] = {}
        print(f"\n  --- Scenario {s_name} (n_mc={n_mc}, lab_mse={lab_mse:.5f}) ---", flush=True)
        for m_name in core.ALL_METHODS:
            mse_mean = float(np.mean(acc[m_name]["mse"]))
            cross_mean = float(np.mean(acc[m_name]["cross_mse"]))
            top1_pct = 100.0 * float(np.mean(acc[m_name]["top1"]))
            regret_mean = float(np.mean(acc[m_name]["regret"]))
            entry: dict[str, Any] = {
                "mse": round(mse_mean, 6),
                "mse_ratio_vs_lab": round(mse_mean / max(1e-12, lab_mse), 4),
                "cross_mse_ratio_vs_lab": round(cross_mean / max(1e-12, lab_cross), 4),
                "top1_acc_pct": round(top1_pct, 2),
                "regret": round(regret_mean, 5),
            }
            if acc[m_name]["ws_cov"]:
                entry["ws95_cov_pct"] = round(100.0 * float(np.mean(acc[m_name]["ws_cov"])), 2)
                entry["ws95_size"] = round(float(np.mean(acc[m_name]["ws_size"])), 2)
            if acc[m_name]["r_sel"]:
                entry["mean_r_selected"] = round(float(np.mean(acc[m_name]["r_sel"])), 2)
            summary_m[m_name] = entry
            ws_str = (
                f" | WS95 cov={entry['ws95_cov_pct']:5.1f}% sz={entry['ws95_size']:4.1f}"
                if "ws95_cov_pct" in entry
                else ""
            )
            r_str = f" r={entry['mean_r_selected']:.1f}" if "mean_r_selected" in entry else ""
            print(
                f"    {m_name:24s}: MSE={entry['mse_ratio_vs_lab']:7.3f}x | "
                f"Top1={entry['top1_acc_pct']:5.1f}% | Reg={entry['regret']:.4f}{ws_str}{r_str}",
                flush=True,
            )

        out_scenarios[s_name] = {
            "n_mc": n_mc,
            "lab_mse_raw": round(lab_mse, 6),
            "svd_spectrum_comparison": svd_spec_sample,
            "methods": summary_m,
        }

    # Evaluate Stage-0a A2 Hard Gates
    s1 = out_scenarios["S1_single_diff_asym"]["methods"]
    s2 = out_scenarios["S2_two_family_M40_n50"]["methods"]
    s3 = out_scenarios["S3_noisy15_M50_n60"]["methods"]
    s4 = out_scenarios["S4_homogeneous_guard"]["methods"]

    s1_vs_diag = s1["diag_ppi"]["mse"] / max(1e-12, s1["cos_ppi"]["mse"])
    s1_vs_shared = s1["shared_ppi"]["mse"] / max(1e-12, s1["cos_ppi"]["mse"])
    s2_vs_diag = s2["diag_ppi"]["mse"] / max(1e-12, s2["cos_ppi"]["mse"])
    s2_vs_shared = s2["shared_ppi"]["mse"] / max(1e-12, s2["cos_ppi"]["mse"])
    s3_vs_diag = s3["diag_ppi"]["mse"] / max(1e-12, s3["cos_ppi"]["mse"])
    s3_vs_shared = s3["shared_ppi"]["mse"] / max(1e-12, s3["cos_ppi"]["mse"])

    s2_vs_hodge_mse = s2["hodge_pair_ppi"]["mse"] / max(1e-12, s2["cos_ppi"]["mse"])
    s2_vs_gcv_mse = s2["gcv_ridge_reppi"]["mse"] / max(1e-12, s2["cos_ppi"]["mse"])
    s2_vs_hodge_top1 = s2["cos_ppi"]["top1_acc_pct"] - s2["hodge_pair_ppi"]["top1_acc_pct"]
    s2_vs_gcv_top1 = s2["cos_ppi"]["top1_acc_pct"] - s2["gcv_ridge_reppi"]["top1_acc_pct"]

    s3_vs_hodge_mse = s3["hodge_pair_ppi"]["mse"] / max(1e-12, s3["cos_ppi"]["mse"])
    s3_vs_gcv_mse = s3["gcv_ridge_reppi"]["mse"] / max(1e-12, s3["cos_ppi"]["mse"])
    s3_vs_hodge_top1 = s3["cos_ppi"]["top1_acc_pct"] - s3["hodge_pair_ppi"]["top1_acc_pct"]
    s3_vs_gcv_top1 = s3["cos_ppi"]["top1_acc_pct"] - s3["gcv_ridge_reppi"]["top1_acc_pct"]

    s4_best_base_mse = min(
        s4[b]["mse"] for b in ("labeled_only", "diag_ppi", "shared_ppi", "hodge_pair_ppi", "gcv_ridge_reppi")
    )
    s4_cos_ratio_vs_best = s4["cos_ppi"]["mse"] / max(1e-12, s4_best_base_mse)

    gate_checks = {
        "s1_vs_diag_mse_x": round(s1_vs_diag, 2),
        "s1_vs_shared_mse_x": round(s1_vs_shared, 2),
        "s2_vs_diag_mse_x": round(s2_vs_diag, 2),
        "s2_vs_shared_mse_x": round(s2_vs_shared, 2),
        "s3_vs_diag_mse_x": round(s3_vs_diag, 2),
        "s3_vs_shared_mse_x": round(s3_vs_shared, 2),
        "s2_vs_hodge_mse_x": round(s2_vs_hodge_mse, 2),
        "s2_vs_gcv_mse_x": round(s2_vs_gcv_mse, 2),
        "s2_vs_hodge_top1_pp": round(s2_vs_hodge_top1, 2),
        "s2_vs_gcv_top1_pp": round(s2_vs_gcv_top1, 2),
        "s3_vs_hodge_mse_x": round(s3_vs_hodge_mse, 2),
        "s3_vs_gcv_mse_x": round(s3_vs_gcv_mse, 2),
        "s3_vs_hodge_top1_pp": round(s3_vs_hodge_top1, 2),
        "s3_vs_gcv_top1_pp": round(s3_vs_gcv_top1, 2),
        "s4_homogeneous_cos_vs_best_x": round(s4_cos_ratio_vs_best, 4),
        "beat_both_ppi_3x_ok": (
            min(s1_vs_diag, s1_vs_shared) >= 3.0
            and min(s2_vs_diag, s2_vs_shared) >= 3.0
            and min(s3_vs_diag, s3_vs_shared) >= 3.0
        ),
        "beat_hodge_gcv_s2_s3_ok": (
            min(s2_vs_hodge_mse, s2_vs_gcv_mse, s3_vs_hodge_mse, s3_vs_gcv_mse) >= 1.5
            and min(s2_vs_hodge_top1, s2_vs_gcv_top1, s3_vs_hodge_top1, s3_vs_gcv_top1) >= 6.0
        ),
        "homogeneous_guard_ok": s4_cos_ratio_vs_best <= 1.05,
    }
    gate_checks["a2_pass"] = (
        gate_checks["beat_both_ppi_3x_ok"]
        and gate_checks["beat_hodge_gcv_s2_s3_ok"]
        and gate_checks["homogeneous_guard_ok"]
    )
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "scenarios": out_scenarios,
        "gate_checks": gate_checks,
    }


# ---------------------------------------------------------------------------
# A3: G37 Finite-Sample Twin Positive Control (Exact tier1_harness receipt)
# ---------------------------------------------------------------------------
def run_a3_g37_twin() -> dict[str, Any]:
    print("\n=== Running A3: G37 Finite-Sample Twin Positive Control ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(PROBE_SEEDS[0] + 3737)
    K = 12
    M_total = 400
    Z = rng.normal(0.0, 1.5, size=(1, M_total))
    mu_models = np.linspace(0.0, 0.75, K)[:, None]
    eps = rng.normal(0.0, 0.35, size=(K, M_total))
    raw_panel = Z + mu_models + eps

    def cos_contrast_equivalence_reject(sub_p: np.ndarray, sub_r: np.ndarray) -> bool:
        Xp = sub_p.T
        Xr = sub_r.T
        Yp = Xp - Xp.mean(axis=1, keepdims=True)
        Yr = Xr - Xr.mean(axis=1, keepdims=True)
        np_n, _ = Yp.shape
        nr_n = Yr.shape[0]
        diff = Yp.mean(axis=0) - Yr.mean(axis=0)
        Ypc = Yp - Yp.mean(axis=0, keepdims=True)
        Yrc = Yr - Yr.mean(axis=0, keepdims=True)
        vp = np.sum(Ypc * Ypc, axis=0) / float(np_n * (np_n - 1))
        vr = np.sum(Yrc * Yrc, axis=0) / float(nr_n * (nr_n - 1))
        se = np.sqrt(np.maximum(vp + vr, 1e-12))
        t_obs = float(np.max(np.abs(diff) / se))

        from scipy.stats import norm as std_norm
        from scipy.stats import t as student_t

        b_rng = np.random.default_rng(202737)
        B = 1000
        xi_p = b_rng.standard_normal((B, np_n))
        xi_r = b_rng.standard_normal((B, nr_n))
        df_t = max(2, min(np_n, nr_n) - 1)
        Wp = (xi_p @ Ypc) / np.sqrt(float(np_n * (np_n - 1)))
        Wr = (xi_r @ Yrc) / np.sqrt(float(nr_n * (nr_n - 1)))
        W = Wp - Wr
        z_boot = np.max(np.abs(W) / se[None, :], axis=1)
        z_crit = float(np.quantile(z_boot, 1.0 - 0.015))
        c_crit = float(student_t.ppf(np.clip(std_norm.cdf(z_crit), 1e-15, 1.0 - 1e-15), df=df_t))
        return bool(t_obs > c_crit)

    bad_order = list(reversed(range(K)))
    g37_res = th.verify_g37_twin_positive_control(
        cos_contrast_equivalence_reject,
        raw_trials_matrix=raw_panel,
        n_real=150,
        n_proxy=150,
        n_reps=1000,
        alpha=0.015,
        max_type1_rate=0.04,
        pass_raw_submatrices=True,
        seed=202737,
        bad_order=bad_order,
        min_power=0.80,
    )
    receipt_check = th.verify_g37_receipt(g37_res, max_ceiling=0.04, min_required_power=0.80)
    print(
        f"  G37 result: calibration={g37_res['calibration']}, false_rejects={g37_res['false_rejects']}/{g37_res['n_reps']} "
        f"(CI95={g37_res['all_draw_ci95']}), bad_power={g37_res['bad_power']:.3f} "
        f"(CI95={g37_res['bad_power_ci95']}), g37_release_ok={g37_res['g37_release_ok']}, "
        f"receipt_ok={receipt_check['recomputed_release_ok']}",
        flush=True,
    )
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "g37_result": g37_res,
        "g37_receipt_verification": receipt_check,
        "g37_release_ok": bool(g37_res["g37_release_ok"] and receipt_check["recomputed_release_ok"]),
    }


def main() -> None:
    t_start = time.time()
    print(f"AR105-03 Stage-0a starting | GPU={GPU_NAME} | torch={TORCH_VER} | HAS_PPI_PY={core.HAS_PPI_PY}", flush=True)
    parity = verify_official_ppi_py_parity()
    print(f"Official ppi_py parity: {parity}", flush=True)

    a1 = run_a1_null_calibration()
    a2 = run_a2_phase_transition()
    a3 = run_a3_g37_twin()

    stage0a_pass = bool(a1["summary"]["a1_pass"] and a2["gate_checks"]["a2_pass"] and a3["g37_release_ok"])
    payload = {
        "experiment_id": "AR105-03",
        "stage": "Stage-0a",
        "probe_seeds": PROBE_SEEDS,
        "holdout_seeds_untouched": [101, 202, 303],
        "hardware": {
            "gpu_name": GPU_NAME,
            "torch_version": TORCH_VER,
            "platform": platform.platform(),
            "allow_tf32": False,
            "dtype": "float32_torch_float64_stats",
        },
        "official_ppi_py_parity": parity,
        "A1_g27_null_calibration": a1,
        "A2_phase_transition": a2,
        "A3_g37_twin_control": a3,
        "g37_release_ok": a3["g37_release_ok"],
        "stage0a_gate_summary": {
            "a1_pass": a1["summary"]["a1_pass"],
            "a2_pass": a2["gate_checks"]["a2_pass"],
            "a3_g37_pass": a3["g37_release_ok"],
            "stage0a_all_pass": stage0a_pass,
        },
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    atomic_write_json(OUT_PATH, payload)
    print(f"\n=== STAGE-0a COMPLETE in {payload['total_elapsed_sec']}s | ALL_PASS={stage0a_pass} ===", flush=True)


if __name__ == "__main__":
    main()
